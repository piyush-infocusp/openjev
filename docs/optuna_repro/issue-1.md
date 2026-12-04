## Reproduce

**Objective and metric.** Maximize training throughput of Gemma 4 E2B + Prism mask on Kaggle T4, as samples/s (global batch 32 = micro-batch 8 x accum 4). This round asks: does grad_ckpt=off fit at micro-batch 8 (with or without nf4 / int8 storage quantization of the LoRA-target base linears), which would remove the ~25-30% recompute. Quality guard: probe-loss drop after the warm-up step vs the round baseline.

**Search space / trial configs** (study `openjev-speed-v2`; trials 31-34, every trial a full effective config in `rounds/r6/out/src/trials.json`). `tools/search_space.yaml` @ `3af3900` (excerpt):
```yaml
round: 4
study_name: openjev-speed-v2
global_batch: 32
micro_batch: 8
warmup_steps: 1
timed_steps: 2
trial_stream_len: 640
probe_n: 8
dimensions:
  grad_ckpt:
    choices: ['on', 'off']
    default: 'on'
    requires_reload: false
  attn_backend:
    choices: [sdpa_default, sdpa_bool, chunked_math, flex]
    default: sdpa_default
    requires_reload: false
  packing:
    choices: ['off', 'on']
    default: 'on'
    requires_reload: false
    sample: false
  pack_len:
    choices: [1024, 2048]
    default: 1024
    requires_reload: false
    sample: false
  quant:
    choices: [none, int8, nf4]
    default: none
    requires_reload: true
    sample: false
```
Enqueued (equivalent `--enqueue-json`; other keys = yaml defaults, which include attn_backend `sdpa_default`, ple_cpu 1, fp16, packing on / pack_len 1024):
`[{"grad_ckpt":"on","quant":"none"},{"grad_ckpt":"off","quant":"none"},{"grad_ckpt":"off","quant":"nf4"},{"grad_ckpt":"off","quant":"int8"}]`

**Scripts and code.** Commit `3af3900` (also tagged in the trials as `git_commit`; QLoRA `04d5294`/`8f0065d`, frozen packing `3af3900`, dual-GPU shards `d20e227` are its ancestors). Paths: `bench_trials.py`, `train_prism.py`, `openjev/{prism,packing,quant_targets in prism.py}`, `tools/optuna_loop.py`, `tools/search_space.yaml`, `kaggle/prism/{build.sh,push.sh,entry.py}`. The python sources in the shipped kernel zip are byte-identical to this commit. HF code snapshot: `psar/openjev-code@f82fd21` path `code/3af3900.zip`.

**Inputs.** Frozen trial stream sha `8296cda54dcd650c` (640 record ids), packed layout sha `6ea00c4b2895d792` (packing on, pack_len 1024, frozen), max_state_tokens 1024, timed_steps 2, warm-up 1. (The fixed multi-length bench set `48758bf206de5268` started in r7 and is NOT used here.)
- Training data: data-v1 (Kaggle dataset `piyushsar/openjev-prism-data`, files `*.train.jsonl`). The 8 train files are byte-identical to `psar/openjev-data-v1@c7fbec5` (sha256 prefixes: banking77 `a422451e0783`, clinc150 `b87ff45051a0`, diplomacy_deception `804053e8cc29`, helpsteer3 `cdae2173463d`, lichess_puzzles `008eeb1e6a4a`, pokerbench `700deac10f16`, prm800k `ca81cacbd9b0`, support_tickets `d54794384d70`). Base model `google/gemma-4-E2B-it@4adf157` (card last modified 2026-11-03, before every round).
- Frozen, gitignored inputs (record ids only): `psar/openjev-optuna@d315c73` `inputs/` = `bench_lengths.json`, `val_set.json`, `trial_stream.json`, `packed_layout.json`, `stage_streams.json`. Copy them to `runs/optuna/` (stage_streams to `runs/length/`) before `build.sh` (it zips them into the kernel dataset).

**Commands.**
```bash
# 0. code + inputs (no git remote: use the snapshot)
hf download psar/openjev-code code/3af3900.zip --repo-type dataset --local-dir . && unzip -q code/3af3900.zip -d openjev-3af3900 && cd openjev-3af3900
hf download psar/openjev-data-v1 --repo-type dataset --revision c7fbec5 --local-dir data      # data-v1
hf download psar/openjev-optuna --repo-type dataset --include 'inputs/*' --local-dir /tmp/oj  # then cp /tmp/oj/inputs/{bench_lengths,val_set,trial_stream,packed_layout}.json runs/optuna/
mkdir -p runs/length && cp /tmp/oj/inputs/stage_streams.json runs/length/
# 1. propose: restore the pre-round db, then ask/enqueue (writes kaggle/prism/trials.json)
hf download psar/openjev-optuna --repo-type dataset --include 'studies/backups/study.db.bak-r6' --local-dir /tmp/oj && cp /tmp/oj/studies/backups/study.db.bak-r6 runs/optuna/study.db
python tools/optuna_loop.py propose --n 0 --enqueue-json '[{"grad_ckpt":"on","quant":"none"},{"grad_ckpt":"off","quant":"none"},{"grad_ckpt":"off","quant":"nf4"},{"grad_ckpt":"off","quant":"int8"}]'
# 2. build + push (trials are baked into entry.py; PROFILE=optuna = kernel openjev-prism-optuna)
PROFILE=optuna ./kaggle/prism/build.sh && ./kaggle/prism/push.sh
kaggle kernels push -p build/kaggle_prism/train   # kernel v8
# 3. fetch the output once the kernel ended
kaggle kernels status piyushsar/openjev-prism-optuna; kaggle kernels output piyushsar/openjev-prism-optuna -p runs/optuna/r6/out
# 4. ingest (study.tell) and report
python tools/optuna_loop.py ingest runs/optuna/r6/out/out/optuna_results.json --tag r6
python tools/optuna_loop.py report            # writes docs/speed/EXPERIMENTS.md
```
Inside the kernel (`kaggle/prism/entry.py`): `python bench_trials.py [--dual-gpu] --trials trials.json --trial-seconds 50 --out out/optuna_results.json --model google/gemma-4-E2B-it --train <data>/*.train.jsonl --bs 4 --max-state-tokens 1024 --grad-ckpt --bench-lengths bench_lengths.json` (trials with `bench_set_sha` use the bench set; the r6 trials use `--trial-stream trial_stream.json`).

**Kernel and hardware.** `piyushsar/openjev-prism-optuna` version 8 (COMPLETE, 804 s in-kernel). Kaggle script kernel, Tesla T4 (sm75, 14.56 GiB usable), Python 3.13, torch 2.11.0+cu130, peft 0.21.2, fp16 + GradScaler. transformers >=5.17 (5.20.2 on Kaggle at the time). Session: 2x T4 visible, dual-GPU trial mode: trials 31+32 on GPU 0, 33+34 on GPU 1 after a 286 s staggered model load. Each trial ran on one T4.

**Trial table** (samples/s only; no bucket split in this round).

| trial | config | state | samples/s | vs baseline | peak GB | GPUs | note |
|---|---|---|---|---|---|---|---|
| 31 | A: quant=none, grad_ckpt=on (baseline under dual-GPU) | complete | 1.383 | 1.000x | 6.94 | 1 (GPU 0) |  |
| 32 | B: quant=none, grad_ckpt=off | pruned (infeasible_at_mb8) | - | - | 14.00 | 1 (GPU 0) | CUDA OOM at micro-batch 8 |
| 33 | C: nf4, grad_ckpt=off | pruned (infeasible_at_mb8) | - | - | 14.08 | 1 (GPU 1) | CUDA OOM at micro-batch 8 |
| 34 | D: int8, grad_ckpt=off | pruned (infeasible_at_mb8) | - | - | 14.15 | 1 (GPU 1) | CUDA OOM at micro-batch 8 |

Reference: r5 trial 30 (packed 1024, chunked_math) 1.381 samples/s; the r6 baseline 1.383 samples/s reproduces it within 0.2% (different sessions, indicative only).

**Study and export.** Study `openjev-speed-v2` in `psar/openjev-optuna@d315c73`: `studies/openjev-speed-v2.csv`, `studies/openjev-speed-v2.attrs.json`, `studies/study.db` (pre-round state: `studies/backups/study.db.bak-r6`). Raw round output: `rounds/r6/` (`out/out/optuna_results*.json`, kernel log, `out/src/trials.json`, `issue.md`, `results.md`, `comment.md`).

**Verdict.** grad_ckpt=off is infeasible at micro-batch 8 under packing, with and without nf4 / int8 (all peaks ~14.0-14.15 GB of 14.56 GB). Activations, not weights, are the limit: the peak at OOM is always ~card size, so it does not measure the quantization saving. Decision: keep grad_ckpt on; quantization (OJ-075) is not useful for speed at micro-batch 8 (kept for E4B). Dual-GPU trial mode works (13.4 min round vs ~40 min sequential).

**Known gaps.**
- Only trial A produced a result, so no loss-trace comparison exists for B-D, and whether quantization was actually applied (peak with ckpt on) was not measured this round (done in r9, #5).
- Trial attrs label this round `round=4` (r4-r6 shared the yaml round). The original issue text says attn `sdpa_bool`; the trials actually ran `sdpa_default` (value in `trials.json`).
- Kaggle dataset version of `openjev-prism-data` used for v8 was not recorded (the data files are byte-identical to data-v1).
- Shell history was not kept: the commands above are the documented workflow (`tools/optuna_loop.py` docstring, `kaggle/prism/{build,push}.sh`) filled with this round's values, not a transcript. GPU driver / Kaggle host / session id were not recorded for this session, so absolute speed is only comparable inside this kernel run (DECISIONS 2026-12-04).
