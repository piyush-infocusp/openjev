"""Real-data speed check of the final-run SFT config: torch.compile off vs default, with GPU
power / energy (NVML), utilisation and one torch.profiler kernel table (Kaggle PROFILE=speedcheck).

  run     the arms one after the other (A: --torch-compile off, B: default), each a fresh
          train_prism.py run of --steps on the real data (final eval only, no periodic saves),
          under torchrun when --nproc > 1. nvidia-smi -l 2 logs to a CSV for the whole run
          (cross-check). Then `report`.
  worker  the torchrun target: train_prism.main() unchanged, with a hook on
          train_prism.optimizer_step (the step boundary) that records per step: wall time,
          the NVML energy delta (J), mean / peak W, utilisation and SM clock; peak memory at the
          last step (before the final eval); a torch.profiler window on rank 0
          (SPEEDCHECK_PROFILE="start,n": steps start..start+n-1). A background thread reads NVML
          every 100 ms into <arm>/nvml_gpu<i>.csv and prints a live line every ~10 s.
  report  per arm: steady s/step (median over the window), samples/s, compile / warm-up cost,
          recompiles, GradScaler skips, peak memory, loss, J/step and J/sample, GPU util;
          the paired B/A step-time ratio; the profiler categories. Writes summary.json / .md.

SPEEDCHECK_FAKE_NVML=1 uses a synthetic NVML (CPU tests). train_prism.py is not modified.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARMS = {"A": ["--torch-compile", "off"], "B": ["--torch-compile", "default"],
        "C": ["--torch-compile", "off", "--loader", "prefetch"]}


# ------------------------------------------------------------------ NVML

class Nvml:
    """One GPU through pynvml (nvidia-ml-py). Energy: the mJ counter (Volta+, so T4 too); if it
    raises NotSupported, energy() is None and the monitor integrates the power samples."""

    def __init__(self, index: int):
        import pynvml as n
        n.nvmlInit()
        self.n, self.index = n, index
        self.h = n.nvmlDeviceGetHandleByIndex(index)
        try:
            n.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.energy_ok = True
        except n.NVMLError:
            self.energy_ok = False

    def read(self) -> dict:
        n, h = self.n, self.h
        u = n.nvmlDeviceGetUtilizationRates(h)
        return {"power_w": n.nvmlDeviceGetPowerUsage(h) / 1000.0,
                "energy_j": n.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0 if self.energy_ok else None,
                "util_gpu": u.gpu, "util_mem": u.memory,
                "sm_mhz": n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM),
                "mem_mb": n.nvmlDeviceGetMemoryInfo(h).used / 2**20}

    def energy(self):
        return self.n.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0 if self.energy_ok else None


class FakeNvml:
    """Synthetic GPU for tests: power 50-70 W, the energy counter its exact integral."""
    energy_ok = True

    def __init__(self, index: int):
        self.index, self.t0 = index, time.time()

    def energy(self):
        t = time.time() - self.t0
        return 60.0 * t + 10.0 * (1 - math.cos(t))       # integral of 60 + 10 sin t

    def read(self) -> dict:
        t = time.time() - self.t0
        return {"power_w": 60.0 + 10.0 * math.sin(t), "energy_j": self.energy(), "util_gpu": 90,
                "util_mem": 40, "sm_mhz": 1500, "mem_mb": 1000.0 + self.index}


class Monitor(threading.Thread):
    """Samples one GPU every `period` s into a CSV; step() hands back the samples since the last
    step boundary; prints a live line every `live_every` s."""
    FIELDS = ("t", "step", "power_w", "energy_j", "util_gpu", "util_mem", "sm_mhz", "mem_mb")

    def __init__(self, reader, rank: int, csv_path: Path, period=0.1, live_every=10.0):
        super().__init__(daemon=True)
        self.reader, self.rank, self.period, self.live_every = reader, rank, period, live_every
        self.f = open(csv_path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(self.FIELDS)
        self.lock, self.stop_ev = threading.Lock(), threading.Event()
        self.buf, self.recent, self.cur_step = [], [], -1
        self.integrated_j, self.last_t, self.last_s = 0.0, None, None
        self.source = "counter" if reader.energy_ok else "integrated_power"

    def energy(self) -> float:
        e = self.reader.energy()
        if e is not None:
            return e
        with self.lock:
            return self.integrated_j

    def step(self, next_step: int) -> list:
        with self.lock:
            buf, self.buf, self.cur_step = self.buf, [], next_step
        return buf

    def run(self):
        last_live = time.time()
        while not self.stop_ev.is_set():
            t = time.time()
            try:
                s = self.reader.read()
            except Exception as e:                 # never take the training run down
                print(f"[nvml r{self.rank}] read failed: {type(e).__name__}: {e}", flush=True)
                self.stop_ev.wait(5)
                continue
            with self.lock:
                if self.last_t is not None:
                    self.integrated_j += 0.5 * (s["power_w"] + self.last_s["power_w"]) * (t - self.last_t)
                self.last_t, self.last_s = t, s
                step = self.cur_step
                self.buf.append((t, s["power_w"], s["util_gpu"], s["sm_mhz"]))
                self.recent.append((t, s["power_w"], s["util_gpu"]))
            self.w.writerow([round(t, 3), step] + [None if s[k] is None else round(s[k], 3)
                                                   for k in self.FIELDS[2:]])
            if t - last_live >= self.live_every:
                rec = [r for r in self.recent if r[0] >= t - self.live_every]
                self.recent = rec
                e = self.energy()
                print(f"[nvml r{self.rank} gpu{self.reader.index}] {time.strftime('%H:%M:%S')} "
                      f"step {step} {s['power_w']:.1f} W (10s mean "
                      f"{statistics.fmean(r[1] for r in rec):.1f}, peak {max(r[1] for r in rec):.1f}) "
                      f"util {statistics.fmean(r[2] for r in rec):.0f}% sm {s['sm_mhz']} MHz "
                      f"mem {s['mem_mb'] / 1024:.1f} GB energy {e / 1000:.2f} kJ", flush=True)
                self.f.flush()
                last_live = t
            self.stop_ev.wait(max(0.0, self.period - (time.time() - t)))

    def close(self):
        self.stop_ev.set()
        self.join(timeout=5)
        self.f.close()


# ------------------------------------------------------------------ profiler

def kernel_category(name: str) -> str:
    n = name.lower()
    rules = [("nccl", ("nccl",)),
             ("memcpy/copy", ("memcpy", "memset", "copy_kernel", "direct_copy", "copy_", "cat_")),
             ("attention", ("fmha", "flash", "attention", "sdpa", "mem_eff")),
             ("gemm", ("triton_tem",)),
             ("norm/reduce/softmax", ("triton_red", "triton_per")),
             ("elementwise", ("triton_poi",)),
             ("gemm", ("gemm", "cutlass", "xmma", "cublas", "turing_", "volta_", "s1688", "h1688",
                       "s884", "h884", "aten::mm", "aten::addmm", "aten::bmm", "matmul", "linear")),
             ("norm/reduce/softmax", ("reduce", "norm", "softmax", "rms", "sum", "mean")),
             ("elementwise", ("elementwise", "vectorized", "unrolled", "pointwise", "aten::add",
                              "aten::mul", "aten::sub", "aten::div", "aten::silu", "aten::gelu",
                              "aten::tanh", "aten::exp", "aten::where", "aten::fill"))]
    for cat, keys in rules:
        if any(k in n for k in keys):
            return cat
    return "other"


def write_profile(prof, d: Path, trace: bool) -> dict:
    """Top-15 CUDA kernels by self device time (CPU ops on a CPU run) and the time per category."""
    from torch.autograd import DeviceType
    avgs = list(prof.key_averages())

    def dev_t(e):
        return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0) or 0

    kernels = [(e.key, dev_t(e), e.count) for e in avgs
               if getattr(e, "device_type", None) == DeviceType.CUDA and dev_t(e) > 0]
    kind = "cuda_kernels"
    if not kernels:                                    # no kernel rows: ops by self device time
        kernels = [(e.key, dev_t(e), e.count) for e in avgs if dev_t(e) > 0]
        kind = "ops_by_device_time"
    if not kernels:                                    # CPU run: aten ops by self CPU time
        kind = "cpu_ops"
        kernels = [(e.key, e.self_cpu_time_total, e.count) for e in avgs if e.self_cpu_time_total > 0]
    total = sum(k[1] for k in kernels) or 1
    kernels.sort(key=lambda k: -k[1])
    cats: dict = {}
    for name, us, _ in kernels:
        c = kernel_category(name)
        cats[c] = cats.get(c, 0) + us
    res = {"kind": kind, "total_ms": round(total / 1000, 1),
           "categories": {c: {"ms": round(v / 1000, 1), "pct": round(100 * v / total, 1)}
                          for c, v in sorted(cats.items(), key=lambda x: -x[1])},
           "top15": [{"name": n[:160], "category": kernel_category(n), "ms": round(us / 1000, 2),
                      "count": c, "pct": round(100 * us / total, 1)} for n, us, c in kernels[:15]]}
    (d / "profile_kernels.json").write_text(json.dumps(res, indent=1))
    sort = "self_cpu_time_total" if kind == "cpu_ops" else "self_device_time_total"
    try:
        table = prof.key_averages().table(sort_by=sort, row_limit=15)
    except Exception:
        table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15)
    lines = [f"{r['pct']:5.1f}%  {r['ms']:10.2f} ms  x{r['count']:<6} {r['category']:<20} {r['name']}"
             for r in res["top15"]]
    (d / "profile_top15.txt").write_text(
        f"top-15 {kind} by self time ({res['total_ms']} ms total)\n" + "\n".join(lines)
        + "\n\ncategories: " + json.dumps(res["categories"]) + "\n\nkey_averages table:\n" + table)
    if trace:
        try:
            tmp = d / "profile_trace.json"
            prof.export_chrome_trace(str(tmp))
            with open(tmp, "rb") as fi, gzip.open(str(tmp) + ".gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            tmp.unlink()
        except Exception as e:
            print(f"[speedcheck] trace export failed: {e}", flush=True)
    return res


# ------------------------------------------------------------------ worker

def worker(argv: list) -> None:
    sys.path.insert(0, str(ROOT))
    import torch
    import train_prism as tp
    a = tp.parse(argv)
    rank, local = int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    d = Path(a.save_dir)
    d.mkdir(parents=True, exist_ok=True)
    cuda = torch.cuda.is_available() and not a.cpu
    reader = None
    if os.environ.get("SPEEDCHECK_FAKE_NVML") == "1":
        reader = FakeNvml(local)
    elif cuda:
        try:
            reader = Nvml(local)       # CUDA_DEVICE_ORDER=PCI_BUS_ID (run): cuda i == NVML i
        except Exception as e:
            print(f"[speedcheck r{rank}] NVML unavailable: {type(e).__name__}: {e}", flush=True)
    mon = None
    if reader is not None:
        mon = Monitor(reader, rank, d / f"nvml_gpu{local}.csv",
                      live_every=float(os.environ.get("SPEEDCHECK_LIVE_S", "10")))
        mon.start()
    prof_cfg = os.environ.get("SPEEDCHECK_PROFILE", "") if rank == 0 else ""
    p_start, p_n = (int(x) for x in prof_cfg.split(",")) if prof_cfg else (None, 0)
    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(Path(a.tb_dir) if a.tb_dir else d / "tb"), filename_suffix=f".nvml{rank}")
    except Exception as e:
        print(f"[speedcheck r{rank}] no TensorBoard writer: {e}", flush=True)
    gb = a.bs * a.grad_accum
    # Main-process CPU time of the data path per step (inline: take + step_micro_batches +
    # collate; prefetch: take + step_micro_batches + the wait for the worker's batch).
    cpu_t = {"take_s": 0.0, "split_s": 0.0, "collate_s": 0.0, "wait_s": 0.0}

    def timed(fn, key):
        def f(*x, **kw):
            t0 = time.perf_counter()
            try:
                return fn(*x, **kw)
            finally:
                cpu_t[key] += time.perf_counter() - t0
        return f
    collate_t = timed(tp.collate_train, "collate_s")
    fp_path = d / f"batch_fp_rank{rank}.jsonl"
    fp_path.write_text("")

    def collate_fp(*x, **kw):
        """Fingerprint of every training micro-batch (also in the --loader prefetch worker, which
        inherits this wrapper by fork): shape + blake2b of input_ids and flag_index."""
        b = collate_t(*x, **kw)
        import hashlib
        h = hashlib.blake2b(b.input_ids.numpy().tobytes(), digest_size=8)
        h.update(b.flag_index.numpy().tobytes())
        with open(fp_path, "a") as f:
            f.write(json.dumps([list(b.input_ids.shape), h.hexdigest()]) + "\n")
        return b
    tp.collate_train = collate_fp
    tp.step_micro_batches = timed(tp.step_micro_batches, "split_s")
    if hasattr(tp, "PrefetchLoader"):
        tp.PrefetchLoader.next = timed(tp.PrefetchLoader.next, "wait_s")
    orig_stream = tp.train_stream

    def train_stream(*x, **kw):
        s_ = orig_stream(*x, **kw)
        s_.take = timed(s_.take, "take_s")
        return s_
    tp.train_stream = train_stream
    st = {"step": 0, "t": time.time(), "e": mon.energy() if mon else None, "prof": None, "peak": None,
          "graphs_train_end": None}
    rows = open(d / f"energy_steps_rank{rank}.jsonl", "w")
    wall_start = time.time()
    orig = tp.optimizer_step

    def hooked(opt, scaler):
        g = orig(opt, scaler)
        s, now = st["step"], time.time()
        row = {"step": s, "wall": round(now, 3), "dt": round(now - st["t"], 3),
               **{k: round(v, 4) for k, v in cpu_t.items()}}
        for k in cpu_t:
            cpu_t[k] = 0.0
        if mon is not None:
            try:
                e = mon.energy()
            except Exception as ex:                    # NVML hiccup: skip this step's energy
                print(f"[speedcheck r{rank}] energy read failed: {ex}", flush=True)
                e = None
            buf = mon.step(s + 1)
        if mon is not None and e is not None and st["e"] is not None:
            j = e - st["e"]
            ps = [b[1] for b in buf] or [float("nan")]
            row.update(joules=round(j, 3), watts_mean=round(statistics.fmean(ps), 2),
                       watts_peak=round(max(ps), 2),
                       util_mean=round(statistics.fmean(b[2] for b in buf), 1) if buf else None,
                       sm_mhz_mean=round(statistics.fmean(b[3] for b in buf)) if buf else None,
                       joules_per_sample=round(j * world / gb, 4))   # this GPU, per sample it trained
            if tb is not None:
                try:
                    for k in ("joules", "watts_mean", "watts_peak", "joules_per_sample"):
                        tb.add_scalar(f"energy/gpu{local}_{k}", row[k], s)
                    if row["util_mean"] is not None:
                        tb.add_scalar(f"energy/gpu{local}_util", row["util_mean"], s)
                except Exception:
                    pass
        if mon is not None and e is not None:
            st["e"] = e
        if st["prof"] is not None:
            row["profiled"] = True
        try:                                                   # a profiler failure loses only the table
            if p_start is not None and s + 1 == p_start:       # profile steps p_start..p_start+n-1
                from torch.profiler import ProfilerActivity, profile
                acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
                st["prof"] = profile(activities=acts)
                st["prof"].start()
            elif st["prof"] is not None and s + 1 == p_start + p_n:
                if cuda:
                    torch.cuda.synchronize()
                prof, st["prof"] = st["prof"], None
                prof.stop()
                res = write_profile(prof, d, trace=os.environ.get("SPEEDCHECK_TRACE", "1") == "1")
                print(json.dumps({"speedcheck_profile": {"steps": [p_start, p_start + p_n - 1],
                                                         "categories": res["categories"]}}), flush=True)
        except Exception as e:
            st["prof"] = None
            print(f"[speedcheck] profiler failed: {type(e).__name__}: {e}", flush=True)
        if s == a.steps - 1 and "torch._dynamo" in sys.modules:
            from openjev import compile as tc
            st["graphs_train_end"] = (tc.stats() or {}).get("graphs")
        if s == a.steps - 1 and cuda:                          # before the final eval
            st["peak"] = {"alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                          "reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        rows.write(json.dumps(row) + "\n")
        rows.flush()
        st["step"], st["t"] = s + 1, time.time()
        return g

    tp.optimizer_step = hooked
    try:
        tp.main(argv)
    finally:
        if mon is not None:
            mon.close()
        rows.close()
        if tb is not None:
            tb.close()
        dyn = None
        if "torch._dynamo" in sys.modules:
            from torch._dynamo.utils import counters
            dyn = {k: {str(kk)[:200]: vv for kk, vv in v.items()} for k, v in counters.items() if v}
        (d / f"rank{rank}.json").write_text(json.dumps(
            {"rank": rank, "world": world, "local_rank": local, "wall_start": wall_start,
             "energy_source": mon.source if mon else None, "peak_mem_last_step": st["peak"],
             "graphs_train_end": st["graphs_train_end"],
             "peak_mem_end": ({"alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
                              if cuda else None),
             "dynamo_counters": dyn}, indent=1, default=str))


# ------------------------------------------------------------------ run

def run(args, train_args: list) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    smi = None
    if shutil.which("nvidia-smi"):
        smi = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,"
             "power.draw,clocks.sm", "--format=csv", "-l", "2"],
            stdout=open(out / "nvidia_smi.csv", "w"), stderr=subprocess.DEVNULL)
    launch = [sys.executable]
    if args.nproc > 1:
        launch += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(args.nproc)]
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONUNBUFFERED": "1"}
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--bs", type=int, default=4)
    pre.add_argument("--grad-accum", type=int, default=8)
    known, _ = pre.parse_known_args(train_args)
    meta = {"global_batch": known.bs * known.grad_accum, "window": args.window, "steps": args.steps,
            "nproc": args.nproc, "arms": {}}
    for arm in args.arms.split(","):
        cmd = [*launch, str(Path(__file__).resolve()), "worker", *train_args, "--steps", str(args.steps),
               "--eval-every", str(args.steps + 10_000), "--save-every", "0", "--resume", "off",
               "--save-dir", str(out / arm), "--max-minutes", str(args.arm_minutes), *ARMS[arm]]
        e = dict(env)
        if arm == "A" and args.profile:
            e["SPEEDCHECK_PROFILE"] = args.profile
        print(f"=== speedcheck arm {arm}: {' '.join(cmd)} ===", flush=True)
        t0 = time.time()
        (out / arm).mkdir(parents=True, exist_ok=True)
        with open(out / arm / "stdout.log", "w") as log:
            p = subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 bufsize=1, start_new_session=True)
            killed = threading.Event()

            def watchdog():
                # --max-minutes is checked only between steps: a hung step (a stuck loader worker,
                # an endless compile) would hold the GPU slot until Kaggle's 12 h limit.
                if p.wait_event.wait(args.arm_minutes * 60 + float(os.environ.get("SPEEDCHECK_GRACE_S", "600"))):
                    return
                killed.set()
                print(f"=== speedcheck arm {arm}: watchdog kill (hung past --arm-minutes + grace) ===",
                      flush=True)
                import signal
                for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 0)):
                    try:
                        os.killpg(p.pid, sig)
                    except ProcessLookupError:
                        return
                    if p.wait_event.wait(wait):
                        return
            p.wait_event = threading.Event()
            threading.Thread(target=watchdog, daemon=True).start()
            for line in p.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
            rc = p.wait()
            p.wait_event.set()
        meta["arms"][arm] = {"cmd": cmd, "start": t0, "end": time.time(), "rc": rc,
                             "watchdog_killed": killed.is_set()}
        print(f"=== speedcheck arm {arm}: rc {rc}, {(time.time() - t0) / 60:.1f} min ===", flush=True)
        (out / "arms.json").write_text(json.dumps(meta, indent=1))
    if smi is not None:
        smi.terminate()
    res = report(out)
    print("=== speedcheck summary ===\n" + (out / "summary.md").read_text(), flush=True)
    if any(m["rc"] for m in meta["arms"].values()):
        print(f"=== speedcheck: an arm failed: {json.dumps({a: m['rc'] for a, m in meta['arms'].items()})}",
              flush=True)
    return res


# ------------------------------------------------------------------ report

def _jsonl(p: Path) -> list:
    return [json.loads(x) for x in open(p)] if p.exists() else []


def _q(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))] if xs else None


def _num(s):
    m = re.match(r"\s*([-+0-9.]+)", s or "")
    return float(m.group(1)) if m else None


def smi_rows(p: Path) -> list:
    if not p.exists():
        return []
    out = []
    with open(p) as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 7 or row[0].startswith("timestamp"):
                continue
            try:
                t = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            except ValueError:
                continue
            out.append({"t": t, "gpu": int(row[1]), "util": _num(row[2]), "util_mem": _num(row[3]),
                        "mem_mb": _num(row[4]), "power_w": _num(row[5]), "sm_mhz": _num(row[6])})
    return out


def _stats(xs):
    xs = [x for x in xs if x is not None]
    return {"mean": round(statistics.fmean(xs), 1), "median": round(statistics.median(xs), 1),
            "n": len(xs)} if xs else None


def arm_report(d: Path, window, gb: int, steps: int) -> dict | None:
    rows = {r["step"]: r for r in _jsonl(d / "train_log.jsonl")}
    if not rows:
        return None
    ks = sorted(rows)
    t = {k: rows[k]["t"] for k in ks}
    dt = {k: t[k] - t[k - 1] for k in ks if k - 1 in t}
    w0, w1 = window
    win = [k for k in range(w0, w1) if k in dt]
    med = statistics.median(dt[k] for k in win) if win else None
    r = {"steps_logged": len(ks), "window_steps": [win[0], win[-1]] if win else None}
    if med:
        r.update(s_per_step_median=round(med, 3), s_per_step_mean=round(statistics.fmean(dt[k] for k in win), 3),
                 s_per_step_p10=round(_q([dt[k] for k in win], .1), 3),
                 s_per_step_p90=round(_q([dt[k] for k in win], .9), 3),
                 samples_per_s=round(gb / med, 2), startup_s=round(t[ks[0]] - med, 1))
        if w0 - 1 in t:
            r["warmup_excess_s"] = round((t[w0 - 1] - t[ks[0]]) - (w0 - 1 - ks[0]) * med, 1)
    sc = [(rows[k].get("scale"), k) for k in ks]
    skips = [k for (a, _), (b, k) in zip(sc, sc[1:]) if a and b and b < a]
    r["scaler_skips"] = len(skips)
    r["scaler_skips_in_window"] = sum(1 for k in skips if w0 <= k < w1)
    ce = [rows[k].get("ce") for k in ks if rows[k].get("ce") is not None]
    r["ce_all"] = ce
    if ce:
        r["ce_last"] = round(ce[-1], 4)
        r["ce_mean_last10"] = round(statistics.fmean(ce[-10:]), 4)
    r["seq_len"] = [rows[k]["seq_len"] for k in ks]
    r["dt"] = {k: round(v, 3) for k, v in dt.items()}
    # stdout: compile info, final eval
    for line in (d / "stdout.log").read_text().splitlines() if (d / "stdout.log").exists() else []:
        if not line.startswith("{"):
            continue
        try:
            j = json.loads(line)
        except ValueError:
            continue
        if "torch_compile" in j:
            r["compile"] = j["torch_compile"]
        if "torch_compile_end" in j:
            r["compile_end"] = j["torch_compile_end"]
        if "val" in j and j.get("step") == steps:
            r["val"] = {k: j["val"].get(k) for k in ("acc", "nll", "ece")}
    c, ce_ = r.get("compile"), r.get("compile_end")
    if c and ce_ and c.get("graphs") is not None and ce_.get("graphs") is not None:
        r["recompiles"] = ce_["graphs"] - c["graphs"]
    if c:
        r["compile_check_s"] = c.get("check_s")
        r["compile_fallback"] = c.get("fallback")
    # per rank: energy, memory, dynamo
    ranks = sorted(d.glob("rank*.json"))
    r["peak_mem"] = {}
    wall = {}
    tot_j, energy = 0.0, {}
    for rp in ranks:
        info = json.loads(rp.read_text())
        rk = info["rank"]
        r["peak_mem"][f"rank{rk}"] = info.get("peak_mem_last_step")
        if rk == 0 and info.get("graphs_train_end") is not None and (r.get("compile") or {}).get("graphs") is not None:
            r["recompiles_train"] = info["graphs_train_end"] - r["compile"]["graphs"]
        fp = d / f"batch_fp_rank{rk}.jsonl"
        if fp.exists():
            r.setdefault("batch_fp", {})[rk] = [tuple(map(str, json.loads(x))) for x in fp.read_text().splitlines()]
        dyn = info.get("dynamo_counters") or {}
        if dyn:
            r.setdefault("dynamo", {})[f"rank{rk}"] = {
                "unique_graphs": (dyn.get("stats") or {}).get("unique_graphs"),
                "graph_breaks": sum((dyn.get("graph_break") or {}).values()),
                "failures": {k: sum(v.values()) for k, v in dyn.items() if "fail" in k or "unimpl" in k}}
        er = [x for x in _jsonl(d / f"energy_steps_rank{rk}.jsonl")]
        wall[rk] = {x["step"]: x["wall"] for x in er}
        if rk == 0:
            cw = [x for x in er if w0 <= x["step"] < w1 and not x.get("profiled")]
            if cw:
                r["data_path_s_per_step"] = {k: round(statistics.fmean(x.get(k, 0) for x in cw), 4)
                                             for k in ("take_s", "split_s", "collate_s", "wait_s")}
        ew = [x for x in er if w0 <= x["step"] < w1 and "joules" in x and not x.get("profiled")]
        if ew:
            jm = statistics.fmean(x["joules"] for x in ew)
            tot_j += jm
            energy[f"gpu{info['local_rank']}"] = {
                "source": info.get("energy_source"), "j_per_step": round(jm, 1),
                "watts_mean": round(statistics.fmean(x["watts_mean"] for x in ew), 1),
                "watts_peak": round(max(x["watts_peak"] for x in ew), 1),
                "util_mean": round(statistics.fmean(x["util_mean"] for x in ew if x["util_mean"] is not None), 1)
                if any(x["util_mean"] is not None for x in ew) else None}
    if energy:
        r["energy"] = {"per_gpu": energy, "j_per_step_total": round(tot_j, 1),
                       "j_per_sample": round(tot_j / gb, 3)}
    # steady window in wall time (rank 0's step boundaries): nvidia-smi and NVML util
    w = wall.get(0, {})
    if w0 - 1 in w and max(w, default=-1) >= w0:
        r["window_wall"] = [w[w0 - 1], w[min(w1 - 1, max(w))]]
    return r


def pair(A: dict, X: dict, window) -> dict | None:
    """Arm X vs arm A on the same steps: per-step dt ratio (median, p10, p90), same data?"""
    if not (A.get("dt") and X.get("dt") and A.get("s_per_step_median") and X.get("s_per_step_median")):
        return None
    n = min(len(A["seq_len"]), len(X["seq_len"]))
    ks = [k for k in range(window[0], window[1]) if k in A["dt"] and k in X["dt"] and A["dt"][k] > 0]
    ratio = [X["dt"][k] / A["dt"][k] for k in ks]
    if not ratio:
        return None
    ce = [abs(a - b) for a, b in list(zip(A.get("ce_all", []), X.get("ce_all", [])))[:5]]
    dn = None
    if (A.get("val") or {}).get("nll") is not None and (X.get("val") or {}).get("nll") is not None:
        dn = round(X["val"]["nll"] - A["val"]["nll"], 4)
    fa, fx = A.get("batch_fp") or {}, X.get("batch_fp") or {}
    same_fp, n_fp = None, 0
    if fa and fx and fa.keys() == fx.keys():
        m = {rk: min(len(fa[rk]), len(fx[rk]), len(A["seq_len"]) * 64) for rk in fa}
        same_fp = all(fa[rk][:m[rk]] == fx[rk][:m[rk]] for rk in fa)
        n_fp = min(m.values())
    return {"same_seq_len_sequence": A["seq_len"][:n] == X["seq_len"][:n], "paired_steps": len(ks),
            "same_batches": same_fp, "micro_batches_compared_per_rank": n_fp,
            "ratio_median": round(statistics.median(ratio), 4), "ratio_p10": round(_q(ratio, .1), 4),
            "ratio_p90": round(_q(ratio, .9), 4), "speedup_pct": round(100 * (1 - statistics.median(ratio)), 1),
            "ce_first5_max_abs_diff": round(max(ce), 6) if ce else None, "val_nll_diff": dn,
            "ce_last10_diff": (round(X["ce_mean_last10"] - A["ce_mean_last10"], 4)
                               if "ce_mean_last10" in A and "ce_mean_last10" in X else None)}


def report(out: Path, window=None) -> dict:
    out = Path(out)
    meta = json.loads((out / "arms.json").read_text())
    window = window or meta["window"]
    gb, steps = meta["global_batch"], meta["steps"]
    res = {"global_batch": gb, "window": window, "steps": steps, "arms": {}}
    smi = smi_rows(out / "nvidia_smi.csv")
    for arm in meta["arms"]:
        r = arm_report(out / arm, window, gb, steps)
        if r is None:
            res["arms"][arm] = {"error": f"no train_log (rc {meta['arms'][arm]['rc']})"}
            continue
        r["rc"] = meta["arms"][arm]["rc"]
        r["loader"] = "prefetch" if "prefetch" in meta["arms"][arm]["cmd"] else "inline"
        if "window_wall" in r:
            a, b = r["window_wall"]
            nv = {}
            for p in sorted((out / arm).glob("nvml_gpu*.csv")):
                with open(p) as f:
                    xs = [x for x in csv.DictReader(f) if a <= float(x["t"]) <= b]
                nv[p.stem.replace("nvml_", "")] = {"util_gpu": _stats([float(x["util_gpu"]) for x in xs]),
                                                   "power_w": _stats([float(x["power_w"]) for x in xs]),
                                                   "mem_gb": _stats([float(x["mem_mb"]) / 1024 for x in xs]),
                                                   "sm_mhz": _stats([float(x["sm_mhz"]) for x in xs])}
            r["nvml_window"] = nv
            if smi or (out / "nvidia_smi.csv").exists():
                sm = {}
                for g in sorted({x["gpu"] for x in smi}):
                    xs = [x for x in smi if x["gpu"] == g and a <= x["t"] <= b]
                    sm[f"gpu{g}"] = ({"util_gpu": _stats([x["util"] for x in xs]),
                                      "util_mem": _stats([x["util_mem"] for x in xs]),
                                      "mem_gb": _stats([x["mem_mb"] / 1024 for x in xs]),
                                      "power_w": _stats([x["power_w"] for x in xs])}
                                     if xs else {"error": "no nvidia-smi rows in the steady window"})
                r["smi_window"] = sm or {"error": "nvidia_smi.csv has no rows"}
        prof = out / arm / "profile_kernels.json"
        if prof.exists():
            r["profile"] = json.loads(prof.read_text())
        res["arms"][arm] = r
    A = res["arms"].get("A", {})
    res["compare"] = {}
    for X in ("B", "C"):
        cmp = pair(A, res["arms"].get(X, {}), window)
        if not cmp:
            continue
        R = res["arms"][X]
        if X == "B":
            # B's own compile cost: its compile check + its warm-up excess over its own median
            ccost = (R.get("compile_check_s") or 0) + max(0.0, R.get("warmup_excess_s") or 0)
            cmp["compile_cost_s"] = round(ccost, 1)
            cmp["net_saving_2200_steps_min"] = round(
                (2200 * (A["s_per_step_median"] - R["s_per_step_median"]) - ccost) / 60, 1)
            compiled = not R.get("compile_fallback") and (R.get("compile") or {}).get("mode") == "default"
            dn = cmp["val_nll_diff"]
            cmp["compiled_ok"] = compiled
            cmp["adopt"] = bool(compiled and cmp["same_batches"] is not False and cmp["speedup_pct"] >= 5
                                and (dn is None or abs(dn) <= 0.03) and cmp["net_saving_2200_steps_min"] > 0)
        else:
            # identical batches = the micro-batch fingerprints (input_ids, flag_index) match per
            # rank; ce after step 0 is not a test (fp16 backward is not deterministic on GPU)
            cmp["adopt"] = bool(cmp["same_batches"] and cmp["speedup_pct"] >= 3)
        res["compare"][f"{X}_vs_A"] = cmp
    slim = json.loads(json.dumps(res))
    for r in slim["arms"].values():
        r.pop("dt", None)
        r.pop("seq_len", None)
        r.pop("ce_all", None)
        r.pop("batch_fp", None)
    (out / "summary.json").write_text(json.dumps(slim, indent=1))
    (out / "summary.md").write_text(markdown(slim))
    return slim


def markdown(res: dict) -> str:
    def g(r, *path):
        for p in path:
            r = (r or {}).get(p) if isinstance(r, dict) else None
        return "-" if r is None else r
    arms = res["arms"]
    head = "| metric | " + " | ".join(f"arm {a}" for a in arms) + " |\n|---|" + "---|" * len(arms) + "\n"
    lines = [("torch_compile", lambda r: g(r, "compile", "mode") if r.get("compile") else "off"),
             ("loader", lambda r: g(r, "loader")),
             ("rc", lambda r: g(r, "rc")),
             (f"median s/step (steps {res['window'][0]}-{res['window'][1] - 1})", lambda r: g(r, "s_per_step_median")),
             ("p10 / p90 s/step", lambda r: f"{g(r, 's_per_step_p10')} / {g(r, 's_per_step_p90')}"),
             ("samples/s", lambda r: g(r, "samples_per_s")),
             ("rank-0 data path s/step: take / split / collate / wait",
              lambda r: " / ".join(str(g(r, "data_path_s_per_step", k)) for k in ("take_s", "split_s", "collate_s", "wait_s"))),
             ("compile check s", lambda r: g(r, "compile_check_s")),
             ("startup s (load + check, to step 0)", lambda r: g(r, "startup_s")),
             (f"warm-up excess s (steps 0-{res['window'][0] - 1} vs median)", lambda r: g(r, "warmup_excess_s")),
             ("recompiles: train steps / incl. final eval", lambda r: f"{g(r, 'recompiles_train')} / {g(r, 'recompiles')}"),
             ("SM clock MHz mean gpu0 / gpu1 (NVML)", lambda r: f"{g(r, 'nvml_window', 'gpu0', 'sm_mhz', 'mean')} / {g(r, 'nvml_window', 'gpu1', 'sm_mhz', 'mean')}"),
             ("GradScaler skips (all / window)", lambda r: f"{g(r, 'scaler_skips')} / {g(r, 'scaler_skips_in_window')}"),
             ("peak mem alloc GB r0 / r1", lambda r: f"{g(r, 'peak_mem', 'rank0', 'alloc_gb')} / {g(r, 'peak_mem', 'rank1', 'alloc_gb')}"),
             ("ce last / mean last 10", lambda r: f"{g(r, 'ce_last')} / {g(r, 'ce_mean_last10')}"),
             ("val nll / acc at last step", lambda r: f"{g(r, 'val', 'nll')} / {g(r, 'val', 'acc')}"),
             ("J/step (all GPUs)", lambda r: g(r, "energy", "j_per_step_total")),
             ("J/sample", lambda r: g(r, "energy", "j_per_sample")),
             ("W mean gpu0 / gpu1 (NVML)", lambda r: f"{g(r, 'energy', 'per_gpu', 'gpu0', 'watts_mean')} / {g(r, 'energy', 'per_gpu', 'gpu1', 'watts_mean')}"),
             ("W peak gpu0 / gpu1", lambda r: f"{g(r, 'energy', 'per_gpu', 'gpu0', 'watts_peak')} / {g(r, 'energy', 'per_gpu', 'gpu1', 'watts_peak')}"),
             ("util % mean/median gpu0 (NVML 100 ms)", lambda r: f"{g(r, 'nvml_window', 'gpu0', 'util_gpu', 'mean')} / {g(r, 'nvml_window', 'gpu0', 'util_gpu', 'median')}"),
             ("util % mean/median gpu1 (NVML 100 ms)", lambda r: f"{g(r, 'nvml_window', 'gpu1', 'util_gpu', 'mean')} / {g(r, 'nvml_window', 'gpu1', 'util_gpu', 'median')}"),
             ("smi util % mean/median gpu0 / gpu1", lambda r: f"{g(r, 'smi_window', 'gpu0', 'util_gpu', 'mean')}/{g(r, 'smi_window', 'gpu0', 'util_gpu', 'median')} / {g(r, 'smi_window', 'gpu1', 'util_gpu', 'mean')}/{g(r, 'smi_window', 'gpu1', 'util_gpu', 'median')}"),
             ("smi mem GB gpu0 / gpu1", lambda r: f"{g(r, 'smi_window', 'gpu0', 'mem_gb', 'mean')} / {g(r, 'smi_window', 'gpu1', 'mem_gb', 'mean')}"),
             ("smi W mean gpu0 / gpu1", lambda r: f"{g(r, 'smi_window', 'gpu0', 'power_w', 'mean')} / {g(r, 'smi_window', 'gpu1', 'power_w', 'mean')}")]
    s = head + "".join(f"| {name} | " + " | ".join(str(f(r)) if "error" not in r else r["error"]
                                                   for r in arms.values()) + " |\n" for name, f in lines)
    for k, c in (res.get("compare") or {}).items():
        s += f"\ncompare {k}: " + json.dumps(c) + "\n"
    for a, r in arms.items():
        if r.get("profile"):
            p = r["profile"]
            s += f"\nprofile arm {a} ({p['kind']}, {p['total_ms']} ms over the window): " + \
                 ", ".join(f"{c} {v['pct']}%" for c, v in p["categories"].items()) + "\n\n"
            s += "| % | ms | count | category | kernel |\n|---|---|---|---|---|\n" + "".join(
                f"| {k['pct']} | {k['ms']} | {k['count']} | {k['category']} | `{k['name'][:90]}` |\n"
                for k in p["top15"])
    return s


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "worker":
        return worker(argv[1:])
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--arms", default="A,B,C")
    r.add_argument("--nproc", type=int, default=1)
    r.add_argument("--steps", type=int, default=60)
    r.add_argument("--window", default="20,60", help="steady-state steps [a, b)")
    r.add_argument("--profile", default="10,5", help="arm A rank 0: start,n ('' = off)")
    r.add_argument("--arm-minutes", type=float, default=50)
    rp = sub.add_parser("report")
    rp.add_argument("--out", required=True)
    rp.add_argument("--window", default="")
    if "--" in argv:
        i = argv.index("--")
        argv, train_args = argv[:i], argv[i + 1:]
    else:
        train_args = []
    a = ap.parse_args(argv)
    if a.cmd == "run":
        a.window = [int(x) for x in a.window.split(",")]
        run(a, train_args)
    else:
        report(Path(a.out), [int(x) for x in a.window.split(",")] if a.window else None)


if __name__ == "__main__":
    main()
