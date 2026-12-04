"""Kaggle GPU kernel: SFT and/or RL (exact policy gradient, Brier reward) for
OpenJev-Prism on Gemma 4 E2B (PROFILE=smoke or a run id of runs/registry.yaml), or (PROFILE=optuna*) a
batch of speed trials with bench_trials.py. Outputs go to /kaggle/working/out."""
import glob, os, shutil, subprocess, sys, time, zipfile

T0 = time.time()                       # kernel start: the session clock for --max-minutes
work = "/kaggle/working/src"


def dataset_glob(pattern):
    """Matches in the dataset only. An attached earlier kernel output (a resumed session)
    also holds src/ and out/; its old train_prism.py must never shadow the new code."""
    return [p for p in glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
            if "/out/" not in p and "/src/" not in p]


# Kaggle may unpack a .zip inside a dataset, so accept the zip or its unpacked folder.
zips = dataset_glob("openjev_src.zip")
if zips and os.path.isfile(zips[0]):
    zipfile.ZipFile(zips[0]).extractall(work)
else:
    script = dataset_glob("train_prism.py")
    if not script:
        raise SystemExit("openjev_src not found; inputs: "
                         + str(glob.glob("/kaggle/input/**", recursive=True)[:50]))
    shutil.copytree(os.path.dirname(script[0]), work, dirs_exist_ok=True)
data = os.path.dirname(dataset_glob("banking77.train.jsonl")[0])
UNSLOTH = "2026.11.9"                  # issue #6: the spike's pins (kaggle/unsloth_spike/entry.py)


def wants_unsloth():
    """backend_impl unsloth anywhere in this kernel's work: BACKEND_IMPL=unsloth (training
    profiles, baked by build.sh), or an optuna trial / validate config with it."""
    import json
    if os.environ.get("BACKEND_IMPL") == "unsloth":
        return True
    prof = os.environ.get("PROFILE", "smoke")
    src = (globals().get("OPTUNA_TRIALS") if prof in ("optuna", "optuna_length") else
           globals().get("OPTUNA_VALIDATE") if prof == "optuna_validate" else None)
    if not src:
        return False
    doc = json.loads(src)
    params = [t["params"] for t in doc] if isinstance(doc, list) else [c["params"] for c in doc["configs"]]
    return any(p.get("backend_impl") == "unsloth" for p in params)


NEED_UNSLOTH = wants_unsloth()
# Unsloth 2026.11.9 accepts transformers <= 5.17.0, so a kernel with an unsloth run pins it for
# EVERY run in it (hf trials too: a like-for-like comparison, not the 5.20.2 production pin).
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U",
                       "transformers==5.17.0" if NEED_UNSLOTH else "transformers>=5.17",
                       "peft", "safetensors", "tensorboard", "optuna", "pyyaml",
                       "bitsandbytes==0.50.2"])   # OJ-075 quant=int8|nf4 (openjev.prism.BNB_PIN); sm75 OK
# The Kaggle image ships torchao 0.10; new peft rejects torchao < 0.16 at LoRA
# injection. We do not use torchao, so remove it.
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
subprocess.check_call([sys.executable, "-c",
                       "import bitsandbytes, peft, torch, transformers; from peft.import_utils import "
                       "is_torchao_available as f; assert not f(); "
                       "print('env ok', torch.__version__, transformers.__version__, peft.__version__)"])
if NEED_UNSLOTH:
    # As the spike: Unsloth's deps under a constraint that keeps Kaggle's torch / torchvision /
    # torchaudio / triton, our transformers and numpy; unsloth, unsloth_zoo and torchao 0.18
    # (unsloth_zoo imports it; peft accepts >= 0.16) with --no-deps. torch is never replaced.
    fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
    keep = [l for l in fr if l.split("==")[0].lower() in ("torch", "torchvision", "torchaudio", "triton",
                                                          "transformers", "numpy")]
    open("/kaggle/working/unsloth_cons.txt", "w").write("\n".join(keep) + "\n")
    print("UNSLOTH constraints", keep, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-c", "/kaggle/working/unsloth_cons.txt",
                           "tyro", "hf_transfer", "cut_cross_entropy", "msgspec", "einops", "trl<=1.15.0",
                           "datasets<5", "sentencepiece", "structlog", "json5", "nest-asyncio", "typer<0.29",
                           "diffusers", "accelerate", "bitsandbytes==0.50.2", "certifi>=2026.10.19"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"unsloth=={UNSLOTH}",
                           f"unsloth_zoo=={UNSLOTH}", "torchao==0.18.0"])
    subprocess.check_call([sys.executable, "-c",
                           "import unsloth, unsloth_zoo, torch, transformers, peft; "
                           "print('unsloth ok', unsloth.__version__, torch.__version__, transformers.__version__, "
                           "peft.__version__)"])
os.chdir(work)
# build.sh bakes newer code than the dataset zip (PROFILE=sft_v2: train_prism.py with
# --source-weights, tools/eval_v2.py): written over the unpacked copy before anything runs.
for _path, _src in (("train_prism.py", globals().get("TRAIN_PRISM_PY")),
                    ("tools/eval_v2.py", globals().get("EVAL_V2_PY"))):
    if _src:
        os.makedirs(os.path.dirname(_path) or ".", exist_ok=True)
        with open(_path, "w") as _f:
            _f.write(_src)
OUT = "/kaggle/working/out"
os.makedirs(OUT, exist_ok=True)

# PROFILE "smoke" | "sft-d1-01" (legacy full_sft) | "rl-d1-01" (legacy full_rl): the final run's pre-flight and its
# two sessions (see STAGES below). PROFILE "sft-d2-01" (legacy sft_v2): SFT-2 on dataset v2 (sft_v2_init_check,
# sft_v2_final_eval). Every training profile is a run id of runs/registry.yaml; PROFILE_ALIASES maps the old names.
# PROFILE "optuna": speed trials from trials.json (tools/optuna_loop.py propose), no training run.
# PROFILE "optuna_length": speed trials like "optuna", on the frozen per-stage length streams
# (stage_streams.json, tools/length_curriculum.py freeze) instead of trial_stream.json.
# PROFILE "optuna_validate": a quality checkpoint from validate.json (optuna_loop.py validate-plan).
# PROFILE "speedcheck": real-data speed check, compile off / default / prefetch loader (see below).
# A pushed script kernel gets no env vars, so `PROFILE=optuna build.sh` bakes PROFILE (and
# the trials, as OPTUNA_TRIALS) into the staged copy of this file.
PROFILE = os.environ.get("PROFILE", "smoke")
# Run ids (runs/registry.yaml, docs/VERSIONING.md): <stage>-d<data version>-<NN>. A profile is named after the run it
# reproduces. Legacy names keep working: an old build, a resumed session or a typed old name resolves here. Output
# dirs (the first element of each STAGES tuple: out/sft2, out/sft3, out/sft_v2, ...) are NOT renamed, so attached
# earlier kernel outputs, restore() and the --init globs keep finding them.
PROFILE_ALIASES = {"full_sft": "sft-d1-01", "sft_hf": "sft-d1-02", "full_rl": "rl-d1-01", "sft_cont": "sft-d1-03",
                   "sft1_cont": "sft-d1-03", "sft3": "sft-d1-04", "sft_v2": "sft-d2-01", "sft_v2_probe": "probe-d2-01",
                   "rl_graded": "rl-d2-01"}
PROFILE = PROFILE_ALIASES.get(PROFILE, PROFILE)
# OJ-062: DDP=1 (baked by `DDP=1 build.sh`) runs the smoke/full_* training under torchrun, one
# process per GPU (2xT4); SYNC_MODE=local_sgd SYNC_EVERY=K for weight averaging instead of the
# per-step gradient all-reduce. Default DDP=0: one process, unchanged. Optuna ddp=on trials
# get their own torchrun launch from bench_trials.py (no env needed).
os.environ.setdefault("NCCL_IB_DISABLE", "1")          # PCIe T4 pair, no InfiniBand
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")   # a dead rank ends the job

if PROFILE in ("optuna", "optuna_length"):
    if globals().get("OPTUNA_TRIALS"):            # baked by build.sh: newer than the bundle copy
        with open("trials.json", "w") as f:
            f.write(OPTUNA_TRIALS)
    print("=== OPTUNA trials ===\n" + open("trials.json").read(), flush=True)
    # Round 3+: the frozen trial stream (record ids, bundled by build.sh); bench checks its sha.
    stream = ["--trial-stream", "trial_stream.json"] if os.path.exists("trial_stream.json") else []
    import json, torch
    # Study v3+: trials proposed with a bench_set_sha run on the fixed multi-length bench set.
    # bench_trials refuses them without the file (or with another set), so a missing file
    # fails the round instead of timing other data.
    if any((t.get("bench") or {}).get("bench_set_sha") for t in json.load(open("trials.json"))):
        stream = ["--bench-lengths", "bench_lengths.json"]
    if PROFILE == "optuna_length":
        stream = ["--stage-streams", "stage_streams.json"]
    # Dual-GPU (2xT4) is the default: shards run one per GPU, GPU1 staggered after GPU0's load.
    # DUAL_GPU=0 (or a single visible GPU) falls back to sequential trials on GPU 0.
    dual = (os.environ.get("DUAL_GPU", "1") != "0" and torch.cuda.device_count() >= 2
            and len(json.load(open("trials.json"))) > 1)
    print(f"=== OPTUNA dual_gpu={dual} (gpus={torch.cuda.device_count()}) ===", flush=True)
    subprocess.check_call([sys.executable, "bench_trials.py", *(["--dual-gpu"] if dual else []),
                           "--trials", "trials.json",
                           "--trial-seconds", os.environ.get("TRIAL_SECONDS", "50"),
                           "--out", f"{OUT}/optuna_results.json",
                           "--model", "google/gemma-4-E2B-it", "--train", f"{data}/*.train.jsonl",
                           "--bs", "4", "--max-state-tokens", "1024", "--grad-ckpt", *stream])
    print("=== OPTUNA DONE ===", flush=True)
    sys.exit(0)

if PROFILE == "optuna_validate":
    # Quality checkpoint (tools/optuna_loop.py validate-plan): best vs baseline config, real
    # training steps, eval on the frozen val set. Not a speed trial.
    if globals().get("OPTUNA_VALIDATE"):
        with open("validate.json", "w") as f:
            f.write(OPTUNA_VALIDATE)
    print("=== OPTUNA VALIDATE ===\n" + open("validate.json").read(), flush=True)
    subprocess.check_call([sys.executable, "bench_trials.py", "--validate", "validate.json",
                           "--val-set", "val_set.json", "--out", f"{OUT}/validate_results.json",
                           "--model", "google/gemma-4-E2B-it", "--train", f"{data}/*.train.jsonl",
                           "--val", f"{data}/*.val.jsonl", "--max-state-tokens", "1024", "--grad-ckpt"])
    print("=== OPTUNA VALIDATE DONE ===", flush=True)
    sys.exit(0)

# Training profiles (docs/FINAL_RUN_PLAN.md; user decisions 2026-11-24: two sessions, packing
# off, length grouping on, KL reference = the frozen SFT adapter):
#   smoke     pre-flight (~40 min est., 3 staggered loads): SFT 30 steps, then RL exact 10 steps
#             run as 5 + --resume auto + 5 (resume, frozen SFT reference and GradScaler state on
#             the real model and 2xT4).
#   sft-d1-01 (full_sft)  session 1: SFT 2,200 steps.
#   rl-d1-01 (full_rl)    session 2: RL exact 1,000 steps from the SFT best/ (build.sh attaches the
#             openjev-prism-sft kernel output).
# Every stage: mb 8 x accum 4 (global 32), max_state 2048, packing off, length grouping on, fp16
# (--dtype auto on the T4), ple_cpu 1, grad ckpt on, torch_compile off, eval every 200 steps on
# 800 val records, a resume checkpoint every 100 steps, --resume auto, and --max-minutes =
# SESSION_MINUTES (620) minus the time already used by this kernel. Checkpoints are written
# straight into /kaggle/working/out/<stage> (the kernel output), so every save is in
# /kaggle/working at once. After a kill: push a new version with the killed output attached
# (EXTRA_KERNEL_SOURCES, build.sh); restore() copies it back and --resume auto continues.
STAGES = {   # profile (= run id) -> [(stage = output dir under out/, steps, eval_every, save_every)]
    "smoke": [("sft", 30, 15, 10), ("rl", 10, 5, 5)],
    "sft-d1-01": [("sft", 2200, 200, 100)],     # SFT-1 (legacy full_sft), Unsloth backend (BACKEND_IMPL=unsloth baked)
    "sft-d1-02": [("sft", 2200, 200, 100)],     # SFT-HF: the same recipe on the plain HF backend
    "rl-d1-01": [("rl", 1000, 200, 100)],       # RL-1 (legacy full_rl): exact PG, Brier, from the sft-d1-01 best/
    "sft-d1-04": [("sft3", 2000, 200, 100)],    # legacy sft3: sft-d1-03 best (out/sft2/best of openjev-prism-sft1-cont) + 2,000 steps -> out/sft3
    "sft-d1-03": [("sft2", 1000, 200, 100)],    # legacy sft_cont / sft2 / sft1cont: SFT-1 best/ + 1,000 steps at a lower peak lr -> out/sft2
    # SFT-2 (legacy sft_v2) on dataset v2 (piyushsar/openjev-data-v2, data_v2/MIX.md): init = sft-d1-03 best/
    # (piyushsar/openjev-sft1cont-ckpts), 3,000 steps, eval every 300 on the v2 mix val file.
    "sft-d2-01": [("sft_v2", 3000, 300, 100)],
    # legacy rl_graded: RL on the sft-d2-01 best (attached openjev-prism-sft-v2 output, out/sft_v2/best): exact expected
    # graded reward (score questions 1-|i-y|/(K-1), others acc) + KL to the init + calibration, 600 steps, same v2 data.
    "rl-d2-01": [("rl_graded", 600, 100, 100)],
    # legacy sft_v2_probe: memory probe for sft-d2-01, 60 steps on the LONGEST micro-batches (--mem-probe), peak memory
    # per rank, no eval, no init check
    "probe-d2-01": [("sft_v2_probe", 60, 100000, 100000)],
    # sft-d2-02: tool-calling SFT from the sft-d2-01 best (attached openjev-prism-sft-v2 output) on data_v2 + openjev-data-d2-02
    # (converters/v2/mix_d2_02.py: tool-call sets 60%, replay 40%), 3,000 steps, eval every 300. SMOKE_STEPS=N (baked) runs N steps only.
    "sft-d2-02": [("sft-d2-02", 3000, 300, 100)],
}
if PROFILE not in STAGES and PROFILE != "speedcheck":
    raise SystemExit(f"PROFILE {PROFILE!r}: use one of {sorted(STAGES)}, speedcheck or optuna*")
SESSION_MINUTES = float(os.environ.get("SESSION_MINUTES", "620"))
EVAL_MAX = 160 if PROFILE in ("smoke", "speedcheck") else 800
import torch
sys.path.insert(0, work)
from openjev import resume as rs
N_GPU = torch.cuda.device_count()
NPROC = N_GPU if os.environ.get("DDP", "0") == "1" and N_GPU >= 2 else 1
LAUNCH, ENV = [sys.executable], dict(os.environ)
SYNC = []
if NPROC > 1:
    # --grad-accum stays global (must divide by NPROC): same global batch and lr schedule.
    LAUNCH = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(NPROC)]
    ENV.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) // NPROC)))
    SYNC = ["--sync-mode", os.environ.get("SYNC_MODE", "ddp"), "--sync-every", os.environ.get("SYNC_EVERY", "50")]
print(f"=== GPUs {N_GPU}, processes {NPROC} {SYNC} ===", flush=True)
common = ["--model", "google/gemma-4-E2B-it", "--train", f"{data}/*.train.jsonl",
          "--val", f"{data}/*.val.jsonl", "--bs", "8", "--grad-accum", "4",
          "--max-state-tokens", "2048", "--packing", "off", "--length-grouping", "on",
          "--dtype", "auto", "--ple-cpu", "1", "--grad-ckpt", "--torch-compile", "off",
          "--eval-max", str(EVAL_MAX), "--keep-resume", "2", *SYNC,
          *(["--backend-impl", "unsloth"] if os.environ.get("BACKEND_IMPL") == "unsloth" else [])]
ROOT = f"{OUT}/smoke" if PROFILE == "smoke" else OUT


def need_one(pattern, what):
    """The single dataset path matching `pattern`; a missing input fails here, never as a
    silent "?" argument."""
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"{what} not found ({pattern}); attach it to the kernel (build.sh does for its profile)")
    return hits[0]


# --max-tokens-per-micro for sft_v2 on a 14.56 GB T4 (fp16, grad ckpt, ple_cpu). Measured: the "8 x 1,024"
# point, 6.89 GB (optuna r5 trial 30), was PACKED at pack_len 1024 (<= 8 rows, chunked_math), so it holds
# <= 8,192 tokens and its slope is a lower bound. The conservative bound is the r7 fit on UNPACKED mb 8 (the
# sft_v2 layout; skill token-budget-batching): peak ~ 4.64 GB + 0.43 GB per 1k padded tokens, which
# underpredicts the 1,024 bucket by ~0.25 GB. At 12,288 tokens: ~8 GB (r5 slope) to ~10.2 GB (r7 fit).
# Per token, attention grows with the row length (v2 rows reach ~3,064 vs 1,024): the two fp16 additive
# masks (rows x L^2 x 2 B each) add ~0.15 GB at 4 x 3,072, and a math-SDPA fallback in one recomputed layer
# (8 heads x 4 rows x 3,072^2 scores / probs / grads) up to ~2 GB: ~12 GB worst case, still >= 2.5 GB
# (and ~4 GB in the expected case) under 14.56 GB for allocator fragmentation (reserved > allocated).
# Splitting costs ~no samples/s (r7 time model: no fixed cost per forward call). So 8 x <= 1,536 tokens
# runs in one pass and 8 x ~3,064 as 4 + 4 (12,256 tokens); sft_v2_probe measures the real peak per rank
# (and sub_passes / max_sub_tokens) on the longest micro-batches before the long run.
MAX_TOKENS_PER_MICRO = 12288
SFT_V2 = []
if PROFILE in ("sft-d2-01", "probe-d2-01", "rl-d2-01"):
    # data_v2 is packed flat (every file name is unique: decisionbench.train.jsonl, openjev_*.train.jsonl, ...)
    DV2 = os.path.dirname(need_one("/kaggle/input/**/openjev-data-v2/**/weights.json", "openjev-data-v2"))
    if PROFILE == "rl-d2-01":   # init = SFT-2 best of the attached kernel output (not the sft1cont dataset)
        SFT_V2_INIT = os.path.dirname(need_one("/kaggle/input/**/out/sft_v2/best/heads.pt",
                                               "openjev-prism-sft-v2 output out/sft_v2/best"))
    else:
        SFT_V2_INIT = os.path.dirname(need_one("/kaggle/input/**/openjev-sft1cont-ckpts/**/best/heads.pt",
                                               "openjev-sft1cont-ckpts best/"))
    SFT_V2 = ["--algo", "sft", "--lr", "5e-5", "--head-lr", "5e-4", "--warmup", "0.05", "--eval-first",
              "--init", SFT_V2_INIT, "--train", f"{DV2}/*.train.jsonl",
              # checkpoint selection on one val file drawn by the training mix (DecisionBench val 25%;
              # converters/v2/mixval.py), not the per-file even split of *.val.jsonl
              "--val", f"{DV2}/v2_mix.valmix.jsonl", "--eval-max", "2001",
              "--source-weights", f"{DV2}/weights.json", "--max-state-tokens", "2048",
              # global batch 32 = mb 8 x accum 4 (the user's default). v2 has micro-batches up to 8 x ~3,060
              # tokens (DecisionBench option blocks, clinc with descriptions), 3x the 8 x 1,024 that peaked
              # at 6.9 GB: those run as sub-micro-batches of <= MAX_TOKENS_PER_MICRO padded tokens with the
              # exact same gradient (train_prism micro_backward_split); short micro-batches stay one pass.
              # The stream is deterministic, so an OOM would recur at the same step after every resume.
              "--bs", "8", "--grad-accum", "4", "--max-tokens-per-micro", str(MAX_TOKENS_PER_MICRO)]
if PROFILE == "rl-d2-01":   # same data / batch / token args as sft_v2, RL algo and lrs instead
    _data = SFT_V2[SFT_V2.index("--train"):]   # --train ... --max-tokens-per-micro N (all data args, after --init)
    SFT_V2 = ["--algo", "exact", "--reward", "graded", "--lr", "2e-5", "--head-lr", "1e-4",
              "--lam-kl", "0.02", "--lam-cal", "0.5", "--eval-first", "--init", SFT_V2_INIT, *_data]
SFT_D2_02 = []
SMOKE_STEPS = int(os.environ.get("SMOKE_STEPS", "0"))
if PROFILE == "sft-d2-02":
    DV2 = os.path.dirname(need_one("/kaggle/input/**/openjev-data-v2/**/weights.json", "openjev-data-v2"))
    D202 = os.path.dirname(need_one("/kaggle/input/**/openjev-data-d2-02/**/weights_d2_02.json", "openjev-data-d2-02"))
    SFT_V2_INIT = os.path.dirname(need_one("/kaggle/input/**/out/sft_v2/best/heads.pt", "openjev-prism-sft-v2 output out/sft_v2/best"))
    # --train is one glob: link every train file of both datasets into one dir (outside /kaggle/working = not in the output)
    LINK = "/tmp/d2_02_data"
    os.makedirs(LINK, exist_ok=True)
    for _f in sorted(glob.glob(f"{DV2}/*train.jsonl") + glob.glob(f"{D202}/*train.jsonl")):
        if not os.path.lexists(f"{LINK}/{os.path.basename(_f)}"):
            os.symlink(_f, f"{LINK}/{os.path.basename(_f)}")
    SFT_D2_02 = ["--algo", "sft", "--lr", "5e-5", "--head-lr", "5e-4", "--warmup", "0.05", "--eval-first",
                 "--init", SFT_V2_INIT, "--train", f"{LINK}/*train.jsonl", "--val", f"{D202}/d2_02_valmix.jsonl",
                 "--eval-max", "160" if SMOKE_STEPS else "2001", "--source-weights", f"{D202}/weights_d2_02.json",
                 "--max-state-tokens", "2048", "--lam-brier", "0.5", "--lam-cal-sft", "0.1", "--lam-pair", "0.5",
                 "--pair-margin", "1.0", "--pair-group", "auto",
                 "--bs", "8", "--grad-accum", "4"] + (
        ["--token-budget", os.environ["TOKEN_BUDGET"]] if os.environ.get("TOKEN_BUDGET")   # baked by build.sh; replaces the split flag
        else ["--max-tokens-per-micro", str(MAX_TOKENS_PER_MICRO)])
SFT_V2_PROBE = []
if PROFILE == "probe-d2-01":
    # same flags as sft_v2 (mb PROBE_BS x accum 32/PROBE_BS, default 8 x 4; --max-tokens-per-micro
    # PROBE_MAX_TOKENS, default MAX_TOKENS_PER_MICRO; max-state-tokens 2048), but the longest micro-batches of a
    # 20,000-record pool, a 32-record end eval, and no first eval (it would blur the peak). Every step prints
    # mem_probe per rank: peak_alloc_gb / peak_reserved_gb, sub_passes, micro_batches, max_sub_tokens.
    _bs = int(os.environ.get("PROBE_BS", "8"))
    SFT_V2_PROBE = [a for a in SFT_V2 if a != "--eval-first"] + [
        "--mem-probe", "20000", "--eval-max", "32", "--bs", str(_bs), "--grad-accum", str(32 // _bs),
        "--max-tokens-per-micro", os.environ.get("PROBE_MAX_TOKENS", str(MAX_TOKENS_PER_MICRO))]
ALGO = {"sft": ["--algo", "sft", "--lr", "1e-4", "--head-lr", "1e-3"],
        "sft2": ["--algo", "sft", "--lr", "3e-5", "--head-lr", "3e-4", "--warmup", "0.05", "--eval-first",
                 "--init", (glob.glob("/kaggle/input/**/openjev-sft1-ckpts/best", recursive=True) or ["?"])[0]],
        "sft3": ["--algo", "sft", "--lr", "3e-5", "--head-lr", "3e-4", "--warmup", "0.03", "--eval-first",
                 "--init", (glob.glob("/kaggle/input/**/out/sft2/best", recursive=True) or ["?"])[0]],
        "sft_v2_probe": SFT_V2_PROBE,
        "sft_v2": SFT_V2,
        "sft-d2-02": SFT_D2_02,
        "rl_graded": SFT_V2,   # later flags win in argparse: --train/--val/--max-state-tokens override `common`
        "rl": ["--algo", "exact", "--reward", "brier", "--init", f"{ROOT}/sft/best",
               "--lr", "2e-5", "--head-lr", "1e-4", "--lam-kl", "0.02", "--lam-cal", "0.5"]}


if PROFILE == "speedcheck":
    # Real-data speed check (docs/speed/REALDATA_SPEEDCHECK.md, tools/speedcheck.py): the full_sft
    # settings above, 60 SFT steps per arm, final eval only (EVAL_MAX 160), no periodic saves.
    #   A compile off (+ torch.profiler steps 10-14 on rank 0)   B --torch-compile default
    #   C compile off, --loader prefetch
    # NVML energy per step + live watts in this log, nvidia-smi -l 2 cross-check; out/speedcheck/.
    # build.sh bakes tools/speedcheck.py (and train_prism.py: --loader is newer than the dataset).
    for path, src in (("tools/speedcheck.py", globals().get("SPEEDCHECK_PY")),
                      ("train_prism.py", globals().get("TRAIN_PRISM_PY"))):
        if src:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as f:
                f.write(src)
    subprocess.call([sys.executable, "-m", "pip", "install", "-q", "nvidia-ml-py"])
    rc = subprocess.call([sys.executable, "tools/speedcheck.py", "run", "--out", f"{OUT}/speedcheck",
                          "--nproc", str(NPROC), "--steps", "60", "--window", "20,60",
                          "--arms", os.environ.get("SPEEDCHECK_ARMS", "A,B,C"), "--profile", "10,5",
                          "--arm-minutes", "50", "--", *common, *ALGO["sft"]], env=ENV)
    print(f"=== SPEEDCHECK DONE rc {rc} ===", flush=True)
    sys.exit(rc)


def earlier_outputs(stage):
    """<stage> dirs of attached earlier kernel outputs (read-only under /kaggle/input)."""
    return [d for d in glob.glob(f"/kaggle/input/**/out/{stage}", recursive=True) if os.path.isdir(d)]


def restore(stage):
    """A new session of a killed stage: copy the newest attached output of `stage` (resume/,
    best/, last/, logs, DONE.json) into /kaggle/working/out/<stage>, unless one is there."""
    dst = f"{ROOT}/{stage}"
    if os.path.exists(f"{dst}/DONE.json") or rs.find_latest(f"{dst}/resume"):
        return
    cands = [(rs.read_meta(rs.find_latest(f"{d}/resume")) or {}, os.path.exists(f"{d}/DONE.json"), d)
             for d in earlier_outputs(stage)]
    if not cands:
        print(f"=== {stage}: no earlier output attached, fresh start ===", flush=True)
        return
    meta, done, src = max(cands, key=lambda c: (c[1], c[0].get("step", -1)))
    shutil.copytree(src, dst, dirs_exist_ok=True)
    print(f"=== {stage}: restored {src} (done={done}, resume step {meta.get('step')}) ===", flush=True)


def need_sft_best():
    best = f"{ROOT}/sft/best"
    if not os.path.exists(f"{best}/heads.pt"):
        srcs = [d for d in earlier_outputs("sft") if os.path.exists(f"{d}/best/heads.pt")]
        if not srcs:
            raise SystemExit("full_rl needs the SFT best/: attach the openjev-prism-sft output "
                             "(build.sh does) or run full_sft first")
        src = max(srcs, key=lambda d: os.path.exists(f"{d}/DONE.json"))
        for f in ("best", "DONE.json", "log.jsonl", "train_log.jsonl"):
            p = f"{src}/{f}"
            if os.path.isdir(p):
                shutil.copytree(p, f"{ROOT}/sft/{f}", dirs_exist_ok=True)
            elif os.path.exists(p):
                shutil.copy(p, f"{ROOT}/sft/{f}")
        print(f"=== SFT best from {src} ===", flush=True)
    if not os.path.exists(f"{ROOT}/sft/DONE.json"):
        if os.environ.get("ALLOW_UNFINISHED_SFT") != "1":
            raise SystemExit("the SFT stage has no DONE.json (stopped before its last step): resume "
                             "full_sft first, or bake ALLOW_UNFINISHED_SFT=1 to start RL from its best/")
        print("=== WARNING: SFT unfinished (ALLOW_UNFINISHED_SFT=1); RL starts from its best/ ===", flush=True)


def run(stage, steps, eval_every, save_every, *extra):
    left = SESSION_MINUTES - (time.time() - T0) / 60
    if left < 20:
        raise SystemExit(f"{stage}: only {left:.0f} min left of SESSION_MINUTES={SESSION_MINUTES:.0f}")
    cmd = [*LAUNCH, "train_prism.py", *common, *ALGO[stage], "--steps", str(steps),
           "--eval-every", str(eval_every), "--save-every", str(save_every),
           "--save-dir", f"{ROOT}/{stage}", "--save-evals", "--keep-resume", "0", "--resume", "auto", "--max-minutes", f"{left:.1f}", *extra]
    print(f"=== {stage}: {' '.join(cmd[len(LAUNCH):])} ===", flush=True)
    subprocess.check_call(cmd, env=ENV)


def report(stage):
    """samples/s (global batch 32 / step time, median) and GradScaler skips (the scale went down)
    from train_log.jsonl."""
    import json, statistics
    p = f"{ROOT}/{stage}/train_log.jsonl"
    if not os.path.exists(p):
        return
    rows = {r["step"]: r for r in map(json.loads, open(p))}
    rows = [rows[k] for k in sorted(rows)]
    dt = [b["t"] - a["t"] for a, b in zip(rows, rows[1:]) if b["t"] > a["t"]]
    skips = sum(1 for a, b in zip(rows, rows[1:]) if a["scale"] and b["scale"] and b["scale"] < a["scale"])
    print(json.dumps({"report": stage, "steps": len(rows), "samples_per_s_median":
                      round(32 / statistics.median(dt), 3) if dt else None, "scaler_skips": skips,
                      "done": os.path.exists(f"{ROOT}/{stage}/DONE.json")}), flush=True)


def sft_v2_init_check():
    """Step 0 of a fresh sft_v2 stage: the init (SFT-1-cont best/, trained with the Unsloth backend,
    a standard PEFT adapter) loaded by the HF backend must reproduce its own val nll (0.9595 on the
    OLD val set, eval_max 800, seed 0, max_state 2048) within 0.03, else stop before training."""
    if rs.find_latest(f"{ROOT}/sft_v2/resume") or os.path.exists(f"{ROOT}/sft_v2/DONE.json"):
        return
    cmd = [sys.executable, "tools/eval_v2.py", "old-val", "--ckpt", SFT_V2_INIT, "--val", f"{data}/*.val.jsonl",
           "--expect", "0.9595", "--tol", "0.03", "--eval-max", "800", "--out", f"{OUT}/sft_v2_init_check.json"]
    print(f"=== sft_v2 init check: {' '.join(cmd[1:])} ===", flush=True)
    if subprocess.call(cmd, env=ENV) != 0:
        raise SystemExit("sft_v2: the init checkpoint does not reproduce val nll ~0.96 on the old val set "
                         "(see out/sft_v2_init_check.json); not training")


def sft_v2_final_eval(stage="sft_v2"):
    """After the stage is DONE: DecisionBench HELD-OUT + When2Call test on <stage>/best (tools/eval_v2.py,
    runs/decisionbench/score.py logic, rows over 16,384 tokens count wrong). Labelled
    "in-family (DecisionBench train split used)"."""
    left = SESSION_MINUTES - (time.time() - T0) / 60
    if left < 75:
        print(f"=== sft_v2 final eval needs ~75 min, {left:.0f} left: push again with this output attached "
              f"(the stage is DONE, so the next session only evaluates) ===", flush=True)
        sys.exit(0)
    cmd = [sys.executable, "tools/eval_v2.py", "heldout", "--ckpt", f"{ROOT}/{stage}/best",
           "--db", f"{DV2}/decisionbench.heldout.jsonl", "--db-meta", f"{DV2}/decisionbench.heldout.meta.jsonl",
           "--w2c", f"{DV2}/when2call.test.jsonl", "--cap", "16384", "--out", f"{OUT}/eval_v2"]
    print(f"=== {stage} final eval: {' '.join(cmd[1:])} ===", flush=True)
    subprocess.check_call(cmd, env=ENV)


print(f"=== PROFILE {PROFILE}: {STAGES[PROFILE]}, session {SESSION_MINUTES:.0f} min ===", flush=True)
for stage, steps, eval_every, save_every in STAGES[PROFILE]:
    if SMOKE_STEPS and PROFILE == "sft-d2-02":
        steps, eval_every, save_every = SMOKE_STEPS, SMOKE_STEPS, SMOKE_STEPS
    if PROFILE != "smoke":
        restore(stage)
    if stage == "sft_v2":
        sft_v2_init_check()
    if stage == "rl":
        need_sft_best()
    if PROFILE == "smoke" and stage == "rl":
        run(stage, steps, eval_every, save_every, "--session-steps", str(steps // 2))
        assert not os.path.exists(f"{ROOT}/rl/DONE.json"), "smoke: RL should have stopped half way"
    run(stage, steps, eval_every, save_every)
    report(stage)
    if not os.path.exists(f"{ROOT}/{stage}/DONE.json"):
        print(f"=== {stage} STOPPED before the last step (time budget): push a new version with this "
              f"output attached to continue ===", flush=True)
        sys.exit(0)
if PROFILE in ("sft-d2-01", "rl-d2-01") or (PROFILE == "sft-d2-02" and not SMOKE_STEPS):
    sft_v2_final_eval(STAGES[PROFILE][-1][0])   # the stage (output dir), not the profile name
if PROFILE == "smoke":
    import json
    log = [json.loads(x) for x in open(f"{ROOT}/rl/train_log.jsonl")]
    assert sorted({r["step"] for r in log}) == list(range(10)), "smoke: RL steps missing after resume"
    print(json.dumps({"smoke_rl_kl_step0": log[0].get("kl")}), flush=True)
print("=== DONE ===", flush=True)
