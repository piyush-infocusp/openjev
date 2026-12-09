"""Kaggle notebook body (piyushsar/openjev-decisionbench): OpenJev SFT-1 best on the
DecisionBench subsample. Scoring reuses eval_prism.load_prism and eval_prism.collect
(prism_collate + flag_logits). Time-boxed: tasks run smallest first, items are appended
per task, rows over CAP tokens run last (phase 2) only while time remains."""
import glob, json, os, subprocess, sys, time, zipfile

T0 = time.time()
DEADLINE_S = min(80 * 60, 1795670035 - T0)   # stop starting new work: 80 min or the agent's wall-clock budget
CAP = 8192                    # phase-1 token cap per request
CAP2 = 16384                  # phase-2 cap (longer rows are never run: unsupported)
OUT = "/kaggle/working/out"
os.makedirs(OUT, exist_ok=True)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.17",
                       "peft", "safetensors", "tensorboard", "optuna", "pyyaml"])
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])

inp = glob.glob("/kaggle/input/**", recursive=True)
mine = [p for p in inp if "decisionbench" in p]
data = [p for p in mine if p.endswith("decisionbench.sub.jsonl")][0]
meta = [p for p in mine if p.endswith("decisionbench.sub.meta.jsonl")][0]
work = "/kaggle/working/src"
z = [p for p in mine if p.endswith("openjev_src.zip") and os.path.isfile(p)]
if z:
    zipfile.ZipFile(z[0]).extractall(work)
else:                          # Kaggle unpacked the zip
    import shutil
    ep = [p for p in mine if p.endswith("/eval_prism.py")][0]
    shutil.copytree(os.path.dirname(ep), work, dirs_exist_ok=True)
ckpt = os.path.dirname([p for p in inp if p.endswith("best/prism_config.json")
                        and "decisionbench" not in p][0])
print("data", data, "ckpt", ckpt, flush=True)
os.chdir(work)
sys.path.insert(0, work)

import torch  # noqa: E402
from eval_prism import collect, load_prism  # noqa: E402
from openjev.data import read_jsonl  # noqa: E402
from openjev.packing import request_lengths  # noqa: E402

model, tok, margs = load_prism(ckpt, "cuda", "auto", 1)
MST = margs.max_state_tokens
print("loaded", round(time.time() - T0), "s; max_state_tokens", MST,
      "dtype", model.get_input_embeddings().weight.dtype, flush=True)

records = list(read_jsonl(data))
lens = request_lengths(tok, records, MST)
by, long_rows = {}, []
for r, n in zip(records, lens):
    if n <= CAP:
        by.setdefault(r.source, []).append((r, n))
    elif n <= CAP2:
        long_rows.append((r, n))
status = {"cap": CAP, "cap2": CAP2, "too_long": sum(n > CAP2 for n in lens), "tasks": {}}
itf = open(f"{OUT}/items.jsonl", "a")


def run(recs, tag):
    """collect() with an OOM fallback to smaller batches; None if it still fails."""
    for bs, mt in ((32, 16384), (4, 8192), (1, 0)):
        try:
            return collect(model, tok, recs, MST, "cuda", bs=bs, max_tokens=mt)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"OOM {tag} bs={bs} mt={mt}", flush=True)
    return None


for task, rs in sorted(by.items(), key=lambda kv: sum(n for _, n in kv[1])):
    if time.time() - T0 > DEADLINE_S:
        status["tasks"][task] = {"status": "deadline", "rows": len(rs)}
        continue
    t = time.time()
    items = run([r for r, _ in rs], task)
    dt = time.time() - t
    if items is None:
        status["tasks"][task] = {"status": "oom", "rows": len(rs)}
        continue
    for it in items:
        itf.write(json.dumps(it) + "\n")
    itf.flush()
    acc = sum(max(range(len(it["logits"])), key=it["logits"].__getitem__) == it["target"]
              for it in items) / max(len(items), 1)
    tokens = sum(n for _, n in rs)
    status["tasks"][task] = {"status": "ok", "rows": len(rs), "sec": round(dt, 1),
                             "samples_per_s": round(len(rs) / dt, 2), "tokens_per_s": round(tokens / dt)}
    print(json.dumps({"task": task, "n": len(rs), "acc": round(acc, 4),
                      "samples_per_s": round(len(rs) / dt, 2), "tokens_per_s": round(tokens / dt),
                      "elapsed_min": round((time.time() - T0) / 60, 1)}), flush=True)
    json.dump(status, open(f"{OUT}/status.json", "w"), indent=1)

# Phase 2: rows over CAP (shortest first, one per batch) while time remains.
long_rows.sort(key=lambda x: x[1])
done2 = 0
for r, n in long_rows:
    if time.time() - T0 > DEADLINE_S:
        break
    items = run([r], r.id)
    if items:
        for it in items:
            itf.write(json.dumps(it) + "\n")
        itf.flush()
        done2 += 1
status["phase2"] = {"rows": len(long_rows), "done": done2}
status["total_min"] = round((time.time() - T0) / 60, 1)
json.dump(status, open(f"{OUT}/status.json", "w"), indent=1)
print("DONE", json.dumps(status["phase2"]), "total_min", status["total_min"], flush=True)
