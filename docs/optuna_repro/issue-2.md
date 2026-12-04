## Reproduce

**Objective and metric.** Maximize weighted training samples/s (harmonic over the 5 length buckets of the fixed bench set, weights = share of real training steps) of Gemma 4 E2B + Prism, global batch 32 = micro-batch 8 x accum 4, fp16, ple_cpu=1, grad_ckpt on, packing off. This round: does data parallel on 2x T4 (DDP vs local SGD) scale, on the first round of the new bench set.

**Search space / trial configs** (study `openjev-speed-v3`; full configs in `rounds/r7/out/src/trials.json`). `tools/search_space.yaml` @ `46b10e5` (excerpt):
```yaml
round: 7
study_name: openjev-speed-v3
global_batch: 32
micro_batch: 8
warmup_steps: 1
timed_steps: 1
bench_set: runs/optuna/bench_lengths.json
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
  ddp:
    choices: ['off', 'on']
    default: 'off'
    requires_reload: true
    sample: false
  sync_mode:
    choices: [ddp, local_sgd]
    default: ddp
    requires_reload: false
    sample: false
  sync_every:
    choices: [1, 10, 50, 200]
    default: 50
    requires_reload: false
    sample: false
```
`kaggle/prism/r7_enqueue.json` (trial 0 = the auto-added round baseline = yaml defaults, 1 GPU):
```json
[
 {
  "ddp": "on",
  "sync_mode": "ddp",
  "_idea": "r7 DDP on 2xT4 (OJ-062) on the fixed multi-length bench set: gradient all-reduce every optimizer step",
  "_hypothesis": "each rank runs 2 of the 4 micro-batches per step, so weighted samples/s ~1.8-1.9x the 1-GPU baseline minus the all-reduce of the LoRA grads",
  "_reference": "Li et al. 2020, PyTorch Distributed, arXiv:2006.15704"
 },
 {
  "ddp": "on",
  "sync_mode": "local_sgd",
  "sync_every": 50,
  "_idea": "r7 local SGD K=50 on 2xT4 (OJ-062) on the fixed multi-length bench set",
  "_hypothesis": "no per-step all-reduce. NOTE: a trial has only 6 optimizer steps (1 warm-up + 5 buckets x 1), so K=50 never averages inside the timed loop: this measures no-sync 2-rank speed (the upper bound for DDP)",
  "_reference": "Lin et al. 2020, Don't Use Large Mini-Batches, Use Local SGD, arXiv:1808.07217"
 }
]
```

**Scripts and code.** Commit `46b10e5` (bench set + length grouping; DDP `b71f4f0` is an ancestor). Paths: `bench_trials.py` (`run_ddp_split`, `--bench-lengths`), `train_prism.py`, `openjev/{packing,dist}.py`, `tools/optuna_loop.py`, `tools/search_space.yaml`, `tools/length_curriculum.py bench` (builds the bench set), `kaggle/prism/{build.sh,push.sh,entry.py,r7_enqueue.json}`. The shipped kernel python sources are byte-identical to this commit. HF code snapshot: `psar/openjev-code@f82fd21` path `code/46b10e5.zip`.

**Bench set** (fixed, all v3 rounds): `bench_lengths.json` sha `48758bf206de5268`: 32 uncut train records per bucket <=128/256/512/1024/2048 (max_state 2048), stratified by source; bucket weights (share of training steps) 2.2/16.3/55.2/19.7/6.6%. Trial protocol: probe loss, 1 shared warm-up optimizer step, probe loss (guard), then 1 timed optimizer step per bucket (32 records = 4 micro-batches of 8, length-grouped, unpacked). Objective = weighted samples/s = 1 / sum_b(w_b / samples_per_s_b). Val set sha `1de87bf50aa8cca1`.
Rebuild the set (needs data-v1 and the Gemma tokenizer): `python tools/length_curriculum.py bench --max-state 2048 --seed 0 --out runs/optuna/bench_lengths.json` (the exact file is also in `psar/openjev-optuna@d315c73` `inputs/`).
- Training data: data-v1 (Kaggle dataset `piyushsar/openjev-prism-data`, files `*.train.jsonl`). The 8 train files are byte-identical to `psar/openjev-data-v1@c7fbec5` (sha256 prefixes: banking77 `a422451e0783`, clinc150 `b87ff45051a0`, diplomacy_deception `804053e8cc29`, helpsteer3 `cdae2173463d`, lichess_puzzles `008eeb1e6a4a`, pokerbench `700deac10f16`, prm800k `ca81cacbd9b0`, support_tickets `d54794384d70`). Base model `google/gemma-4-E2B-it@4adf157` (card last modified 2026-11-03, before every round).
- Frozen, gitignored inputs (record ids only): `psar/openjev-optuna@d315c73` `inputs/` = `bench_lengths.json`, `val_set.json`, `trial_stream.json`, `packed_layout.json`, `stage_streams.json`. Copy them to `runs/optuna/` (stage_streams to `runs/length/`) before `build.sh` (it zips them into the kernel dataset).

**Commands.**
```bash
# 0. code + inputs (no git remote: use the snapshot)
hf download psar/openjev-code code/46b10e5.zip --repo-type dataset --local-dir . && unzip -q code/46b10e5.zip -d openjev-46b10e5 && cd openjev-46b10e5
hf download psar/openjev-data-v1 --repo-type dataset --revision c7fbec5 --local-dir data      # data-v1
hf download psar/openjev-optuna --repo-type dataset --include 'inputs/*' --local-dir /tmp/oj  # then cp /tmp/oj/inputs/{bench_lengths,val_set,trial_stream,packed_layout}.json runs/optuna/
mkdir -p runs/length && cp /tmp/oj/inputs/stage_streams.json runs/length/
# 1. propose: restore the pre-round db, then ask/enqueue (writes kaggle/prism/trials.json)
hf download psar/openjev-optuna --repo-type dataset --include 'studies/backups/study.db.bak-r7' --local-dir /tmp/oj && cp /tmp/oj/studies/backups/study.db.bak-r7 runs/optuna/study.db
python tools/optuna_loop.py propose --n 0 --enqueue-json "$(cat kaggle/prism/r7_enqueue.json)"
# 2. build + push (trials are baked into entry.py; PROFILE=optuna = kernel openjev-prism-optuna)
PROFILE=optuna ./kaggle/prism/build.sh && ./kaggle/prism/push.sh
kaggle kernels push -p build/kaggle_prism/train   # kernel v9
# 3. fetch the output once the kernel ended
kaggle kernels status piyushsar/openjev-prism-optuna; kaggle kernels output piyushsar/openjev-prism-optuna -p runs/optuna/r7/out
# 4. ingest (study.tell) and report
python tools/optuna_loop.py ingest runs/optuna/r7/out/out/optuna_results.json --tag r7
python tools/optuna_loop.py report            # writes docs/speed/EXPERIMENTS.md
```
Inside the kernel (`kaggle/prism/entry.py`): `python bench_trials.py [--dual-gpu] --trials trials.json --trial-seconds 50 --out out/optuna_results.json --model google/gemma-4-E2B-it --train <data>/*.train.jsonl --bs 4 --max-state-tokens 1024 --grad-ckpt --bench-lengths bench_lengths.json` (trials with `bench_set_sha` use the bench set; the r6 trials use `--trial-stream trial_stream.json`).

**Kernel and hardware.** `piyushsar/openjev-prism-optuna` version 9, COMPLETE, 1325 s push-to-complete (1-GPU baseline part ~9 min, one torchrun nproc=2 launch for both ddp trials ~11.5 min). Kaggle script kernel, Tesla T4 (sm75, 14.56 GiB usable), Python 3.13, torch 2.11.0+cu130, peft 0.21.2, fp16 + GradScaler. transformers >=5.17 (5.20.2). Trial 0 on 1 T4, trials 1-2 on 2x T4 (DDP, PCIe, no NVLink), same session.

**Trial table** (samples/s; per-bucket columns are the timed bucket steps; ratio vs trial 0 in the same session).

| trial | config | state | weighted samples/s | vs ref (same session) | <=128 | <=256 | <=512 | <=1024 | <=2048 | peak GB | GPUs | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline: 1 GPU (ddp=off) | complete | 1.366 | - | 6.65 | 3.37 | 1.67 | 0.85 | 0.55 | 8.81 | 1 | ref |
| 1 | ddp=on, sync_mode=ddp (all-reduce every step) | complete | 2.621 | 1.918x | 13.09 | 6.82 | 3.19 | 1.61 | 1.09 | 8.90 | 2 |  |
| 2 | ddp=on, sync_mode=local_sgd, sync_every=50 | complete | 2.643 | 1.934x | 13.27 | 6.74 | 3.24 | 1.61 | 1.09 | 8.90 | 2 | K=50 never averages inside 6 steps; syncs=2 |

DDP vs 1 GPU 1.92x; local SGD 1.93x; DDP is 99.2% of the no-sync speed, so the LoRA-grad all-reduce costs ~1%. Probe loss start/guard/end: baseline 2.230 / 2.095 / 2.068; DDP 2.230 / 2.095 / 2.070; local SGD 2.230 / 2.128 / 2.024.

**Study and export.** Study `openjev-speed-v3` trials 0-2 in `psar/openjev-optuna@d315c73`: `studies/openjev-speed-v3.csv`, `studies/openjev-speed-v3.attrs.json` (`search_space_round_7`, `fixed_conditions_round_7`), `studies/study.db` (pre-round: `studies/backups/study.db.bak-r7`). Raw round output: `rounds/r7/` (`out/out/optuna_results*.json`, kernel log, `results.md`, `comment.md`, `issue.md`).

**Verdict.** Adopt DDP on 2x T4 (gradient all-reduce): 2.62 weighted samples/s (~11.8x vs the 0.22 samples/s v7/v8 baseline). Local SGD gives no measurable extra inside a 6-step trial; DDP stays the MVP setting (local SGD kept as a flag).

**Known gaps.**
- `local_sgd` reports `syncs=2` although K=50 and only 6 optimizer steps (probably boundary syncs); not confirmed. local SGD also had 1 GradScaler skipped step in the 512 and 1024 buckets (baseline and DDP: 0).
- One timed step per bucket, so per-bucket numbers carry single-sample noise; no quality (150-step) check this round, only the probe-loss guard.
- The original issue text says attn `sdpa_bool`; `trials.json` / the study carry `attn_backend=sdpa_default`.
- Kaggle dataset version of `openjev-prism-data` for kernel v9 was not recorded.
- Shell history was not kept: the commands above are the documented workflow (`tools/optuna_loop.py` docstring, `kaggle/prism/{build,push}.sh`) filled with this round's values, not a transcript. GPU driver / Kaggle host / session id were not recorded for this session, so absolute speed is only comparable inside this kernel run (DECISIONS 2026-12-04).
