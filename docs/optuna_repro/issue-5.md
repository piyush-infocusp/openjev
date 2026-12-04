## Reproduce

**Objective and metric.** Maximize weighted training samples/s on the fixed bench set. This round: bitsandbytes QLoRA (nf4 / int8 storage of the LoRA-target base linears) with grad checkpointing ON on DDP 2x T4 (r6 only tested it with ckpt off, all OOM). Memory and speed end to end; accept only if the quality guard holds.

**Search space / trial configs** (study `openjev-speed-v3`, `rounds/r9/out/src/trials.json` = the 4 baked trials). `tools/search_space.yaml` @ `d7f2e6d` (excerpt):
```yaml
round: 9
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
  quant:
    choices: [none, int8, nf4]
    default: none
    requires_reload: true
    sample: false
  ddp:
    choices: ['off', 'on']
    default: 'off'
    requires_reload: true
    sample: false
```
Enqueued (other keys = yaml defaults; trial 7 = auto 1-GPU baseline): `[{"ddp":"on","sync_mode":"ddp"},{"ddp":"on","quant":"nf4"},{"ddp":"on","quant":"int8"}]` (ideas: "r9 baseline", "QLoRA nf4 ckpt on", "LLM.int8 ckpt on").

**Scripts and code.** The kernel ran code byte-identical to commit `d7f2e6d` (also `ea77a10`); the trials record `git_commit=cf85556` (the commit at propose time, 11:25:40; `d7f2e6d` at 11:25:51 added resume/time-limit to `train_prism.py` before the push, so snapshots for both are on HF). Paths: `bench_trials.py`, `train_prism.py`, `openjev/{prism (quant_targets, QLoRA),resume}.py`, `tools/optuna_loop.py`, `tools/search_space.yaml`, `kaggle/prism/{build.sh,push.sh,entry.py}`. HF code snapshots: `psar/openjev-code@f82fd21` paths `code/d7f2e6d.zip` (ran) and `code/cf85556.zip` (recorded).

**Bench set** (fixed, all v3 rounds): `bench_lengths.json` sha `48758bf206de5268`: 32 uncut train records per bucket <=128/256/512/1024/2048 (max_state 2048), stratified by source; bucket weights (share of training steps) 2.2/16.3/55.2/19.7/6.6%. Trial protocol: probe loss, 1 shared warm-up optimizer step, probe loss (guard), then 1 timed optimizer step per bucket (32 records = 4 micro-batches of 8, length-grouped, unpacked). Objective = weighted samples/s = 1 / sum_b(w_b / samples_per_s_b). Val set sha `1de87bf50aa8cca1`.
- Training data: data-v1 (Kaggle dataset `piyushsar/openjev-prism-data`, files `*.train.jsonl`). The 8 train files are byte-identical to `psar/openjev-data-v1@c7fbec5` (sha256 prefixes: banking77 `a422451e0783`, clinc150 `b87ff45051a0`, diplomacy_deception `804053e8cc29`, helpsteer3 `cdae2173463d`, lichess_puzzles `008eeb1e6a4a`, pokerbench `700deac10f16`, prm800k `ca81cacbd9b0`, support_tickets `d54794384d70`). Base model `google/gemma-4-E2B-it@4adf157` (card last modified 2026-11-03, before every round).
- Frozen, gitignored inputs (record ids only): `psar/openjev-optuna@d315c73` `inputs/` = `bench_lengths.json`, `val_set.json`, `trial_stream.json`, `packed_layout.json`, `stage_streams.json`. Copy them to `runs/optuna/` (stage_streams to `runs/length/`) before `build.sh` (it zips them into the kernel dataset).

**Commands.**
```bash
# 0. code + inputs (no git remote: use the snapshot)
hf download psar/openjev-code code/d7f2e6d.zip --repo-type dataset --local-dir . && unzip -q code/d7f2e6d.zip -d openjev-d7f2e6d && cd openjev-d7f2e6d
hf download psar/openjev-data-v1 --repo-type dataset --revision c7fbec5 --local-dir data      # data-v1
hf download psar/openjev-optuna --repo-type dataset --include 'inputs/*' --local-dir /tmp/oj  # then cp /tmp/oj/inputs/{bench_lengths,val_set,trial_stream,packed_layout}.json runs/optuna/
mkdir -p runs/length && cp /tmp/oj/inputs/stage_streams.json runs/length/
# 1. propose: restore the pre-round db, then ask/enqueue (writes kaggle/prism/trials.json)
hf download psar/openjev-optuna --repo-type dataset --include 'studies/backups/study.db.bak-r9' --local-dir /tmp/oj && cp /tmp/oj/studies/backups/study.db.bak-r9 runs/optuna/study.db
python tools/optuna_loop.py propose --n 0 --enqueue-json '{"ddp":"on","sync_mode":"ddp"}' --enqueue-json '{"ddp":"on","sync_mode":"ddp","quant":"nf4"}' --enqueue-json '{"ddp":"on","sync_mode":"ddp","quant":"int8"}'
# 2. build + push (trials are baked into entry.py; PROFILE=optuna = kernel openjev-prism-optuna)
PROFILE=optuna ./kaggle/prism/build.sh && ./kaggle/prism/push.sh
kaggle kernels push -p build/kaggle_prism/train   # kernel v11 (status ERROR after all results were written)
# 3. fetch the output once the kernel ended
kaggle kernels status piyushsar/openjev-prism-optuna; kaggle kernels output piyushsar/openjev-prism-optuna -p runs/optuna/r9/out
# 4. ingest (study.tell) and report
python tools/optuna_loop.py ingest runs/optuna/r9/out/out/optuna_results.json --tag r9
python tools/optuna_loop.py report            # writes docs/speed/EXPERIMENTS.md
```
Inside the kernel (`kaggle/prism/entry.py`): `python bench_trials.py [--dual-gpu] --trials trials.json --trial-seconds 50 --out out/optuna_results.json --model google/gemma-4-E2B-it --train <data>/*.train.jsonl --bs 4 --max-state-tokens 1024 --grad-ckpt --bench-lengths bench_lengths.json` (trials with `bench_set_sha` use the bench set; the r6 trials use `--trial-stream trial_stream.json`).

**Kernel and hardware.** `piyushsar/openjev-prism-optuna` version 11; status ERROR after all four results were written (rank 1 exit 1 after the DDP part); ~40 min (pushed 11:32 IST). Per-group model load: 271 s (1 GPU), 445 s (none), 505 s (nf4), 493 s (int8). Kaggle script kernel, Tesla T4 (sm75, 14.56 GiB usable), Python 3.13, torch 2.11.0+cu130, peft 0.21.2, fp16 + GradScaler. transformers 5.20.2, bitsandbytes 0.50.2. 1 T4 for trial 7, 2x T4 DDP for 8-10, same session.

**Trial table** (samples/s; ratios within this one session, the reference is named in the note column). DDP baseline trial 8 = 2.608; nf4 = 1.032x of it.

| trial | config | state | weighted samples/s | vs ref (same session) | <=128 | <=256 | <=512 | <=1024 | <=2048 | peak GB | GPUs | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | baseline: 1 GPU, quant none | complete | 1.375 | - | 6.53 | 3.37 | 1.69 | 0.86 | 0.55 | 8.81 | 1 | ref |
| 8 | ddp=on, quant=none (round baseline) | complete | 2.608 | 1.897x | 13.12 | 6.68 | 3.19 | 1.60 | 1.07 | 8.90 | 2 | ratio vs trial 7 (DDP scaling) |
| 9 | ddp=on, quant=nf4 (bitsandbytes, ckpt on) | pruned | 2.692 | 1.032x | 13.01 | 6.63 | 3.34 | 1.65 | 1.08 | 5.99 | 2 | ratio vs baseline trial 8; quality guard FAILED, speed not usable |
| 10 | ddp=on, quant=int8 (LLM.int8, ckpt on) | pruned (infeasible_at_mb8) | - | - | - | - | - | - | - | 13.51 | 2 | CUDA OOM, see verdict |

Peak GB per bucket (rank 0) 128/256/512/1024/2048: none 5.14 / 5.53 / 6.31 / 7.95 / 8.90; nf4 2.68 / 3.01 / 3.71 / 5.15 / 5.99 (nf4 saves 2.5-2.9 GB, 28-48%). Quality guard (probe loss start / guard / end): baseline 2.230 / 2.097 / 2.067; nf4 2.105 / 2.105 / 2.101 (ingest: `loss drop 0.000 < 0.033 (baseline 0.133)`; GradScaler 65536 -> 2048, 5 skipped steps vs 4096 / 4).

**Study and export.** `psar/openjev-optuna@d315c73`: `studies/openjev-speed-v3.csv` (trials 7-10), `studies/openjev-speed-v3.attrs.json` (`search_space_round_9`), `studies/study.db` (pre-round `studies/backups/study.db.bak-r9`). Raw output `rounds/r9/` (`out/out/optuna_results*.json`, log, `results.md`, `comment.md`).

**Verdict.** nf4 is not slower than fp16 per sample here (within noise) and saves 2.5-2.9 GB, but the quality guard failed: the nf4 model barely moves in the guard step (drop 0.0002), so its speed number is not usable until it is shown to learn. int8 ran OUT OF MEMORY at 13.51 GB, MORE than fp16 (8.9 GB) even with checkpointing (`OutOfMemoryError: CUDA out of memory. Tried to allocate 474.00 MiB ... 13.04 GiB is allocated by PyTorch`). Decision: quantization rejected for speed (see also #7 for int8 matmuls); fp16 + grad_ckpt stays.

**Known gaps.**
- Why the nf4 guard drop is ~0 (fp16 overflow in the dequant path vs LoRA gradients not flowing) and why int8 uses more memory were not investigated.
- Kernel ended ERROR after the results were written (same pattern as r8); no retry.
- Single timed step per bucket; no 150-step quality run for nf4.
- The cross-round comparison with r8 trial 4 (2.628) is cross-session (the baseline repeat gap was -0.8%), indicative only. A concurrent build of another profile clobbered `build/kaggle_prism` once; it was rebuilt with PROFILE=optuna and the kernel id checked before pushing v11.
- `tests/test_bench_lengths.py::test_real_yaml_is_study_v3_on_the_bench_set` was stale (asserted round == 7) at the time (fixed by `ea77a10`).
- Shell history was not kept: the commands above are the documented workflow (`tools/optuna_loop.py` docstring, `kaggle/prism/{build,push}.sh`) filled with this round's values, not a transcript. GPU driver / Kaggle host / session id were not recorded for this session, so absolute speed is only comparable inside this kernel run (DECISIONS 2026-12-04).
