## Reproduce

**Objective and metric.** Maximize weighted training samples/s on the fixed bench set (as #2). This round: `train_prism --backend-impl unsloth` (the Prism model on an Unsloth 16-bit FastModel backbone: compiled per-layer blocks, patched LoRA, fp32 residual/norms on T4, same LoRA r16/alpha32 targets via `get_peft_model`, HF-style grad ckpt) vs the hf backbone, on all 5 length buckets under DDP 2x T4, plus a 150-step paired quality check. Follow-up of the Unsloth spike (#6). Adoption bar: >= 10% samples/s with val acc / nll within +-2 SE.

**Search space / trial configs** (study `openjev-speed-v3`; `rounds/r10/out/src/trials.json`). `tools/search_space.yaml` @ `9308a41` (excerpt):
```yaml
round: 10
study_name: openjev-speed-v3
global_batch: 32
micro_batch: 8
warmup_steps: 1
timed_steps: 1
bench_set: runs/optuna/bench_lengths.json
trial_stream_len: 640
probe_n: 8
dimensions:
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
  backend_impl:
    choices: [hf, unsloth]
    default: hf
    requires_reload: true
    sample: false
```
Trials: 11 = auto round baseline (1 GPU, hf); 12 = `{"ddp":"on","sync_mode":"ddp","backend_impl":"hf"}` (control on the transformers 5.17.0 pin unsloth needs); 13 = `{"ddp":"on","sync_mode":"ddp","backend_impl":"unsloth"}`. Each `backend_impl` runs in its own launch (`import unsloth` patches transformers process-wide; hf trials first). Unsloth compiles per shape, so trial 13 runs a compile pre-pass (`compile_s`, `graphs_in_timed_loop` recorded apart from the timed numbers). Quality check (`validate.json`, `PROFILE=optuna_validate`, kernel `piyushsar/openjev-prism-validate` v1): 150 real SFT optimizer steps per config on 1 T4 each (both configs in parallel, one per GPU), same frozen train records and micro-batches (`train_refs_sha 453cbf46d49737d8`), frozen val set (400 records, sha `1de87bf50aa8cca1`): best = trial 13 (unsloth), baseline = trial 12 (hf); the unsloth adapter is then reloaded on the hf path (`eval_prism.load_prism`) in a fresh process (`val_reload_hf`).

**Scripts and code.** Speed kernel v13 ran code byte-identical to commit `9308a41` (loads the unsloth backbone on every rank at once); kernel v12 and the validate kernel ran `9f391da` (`--backend-impl hf|unsloth`, Optuna dim `backend_impl`, which is also the trials' `git_commit`). Paths: `train_prism.py` (`--backend-impl`), `openjev/{prism.py,dist.py}`, `bench_trials.py`, `tools/optuna_loop.py` (`propose`, `validate-plan`, `ingest`, `ingest-validate`), `tools/search_space.yaml`, `kaggle/prism/{build.sh,push.sh,entry.py}`. HF code snapshots: `psar/openjev-code@f82fd21` paths `code/9308a41.zip` (v13) and `code/9f391da.zip` (v12, validate).

**Bench set** (fixed, all v3 rounds): `bench_lengths.json` sha `48758bf206de5268`: 32 uncut train records per bucket <=128/256/512/1024/2048 (max_state 2048), stratified by source; bucket weights (share of training steps) 2.2/16.3/55.2/19.7/6.6%. Trial protocol: probe loss, 1 shared warm-up optimizer step, probe loss (guard), then 1 timed optimizer step per bucket (32 records = 4 micro-batches of 8, length-grouped, unpacked). Objective = weighted samples/s = 1 / sum_b(w_b / samples_per_s_b). Val set sha `1de87bf50aa8cca1`.
- Training data: data-v1 (Kaggle dataset `piyushsar/openjev-prism-data`, files `*.train.jsonl`). The 8 train files are byte-identical to `psar/openjev-data-v1@c7fbec5` (sha256 prefixes: banking77 `a422451e0783`, clinc150 `b87ff45051a0`, diplomacy_deception `804053e8cc29`, helpsteer3 `cdae2173463d`, lichess_puzzles `008eeb1e6a4a`, pokerbench `700deac10f16`, prm800k `ca81cacbd9b0`, support_tickets `d54794384d70`). Base model `google/gemma-4-E2B-it@4adf157` (card last modified 2026-11-03, before every round).
- Frozen, gitignored inputs (record ids only): `psar/openjev-optuna@d315c73` `inputs/` = `bench_lengths.json`, `val_set.json`, `trial_stream.json`, `packed_layout.json`, `stage_streams.json`. Copy them to `runs/optuna/` (stage_streams to `runs/length/`) before `build.sh` (it zips them into the kernel dataset).

**Commands.**
```bash
# 0. code + inputs (no git remote: use the snapshot)
hf download psar/openjev-code code/9308a41.zip --repo-type dataset --local-dir . && unzip -q code/9308a41.zip -d openjev-9308a41 && cd openjev-9308a41
hf download psar/openjev-data-v1 --repo-type dataset --revision c7fbec5 --local-dir data      # data-v1
hf download psar/openjev-optuna --repo-type dataset --include 'inputs/*' --local-dir /tmp/oj  # then cp /tmp/oj/inputs/{bench_lengths,val_set,trial_stream,packed_layout}.json runs/optuna/
mkdir -p runs/length && cp /tmp/oj/inputs/stage_streams.json runs/length/
# 1. propose: restore the pre-round db, then ask/enqueue (writes kaggle/prism/trials.json)
hf download psar/openjev-optuna --repo-type dataset --include 'studies/backups/study.db.bak-r10' --local-dir /tmp/oj && cp /tmp/oj/studies/backups/study.db.bak-r10 runs/optuna/study.db
python tools/optuna_loop.py propose --n 0 --enqueue-json '{"ddp":"on","sync_mode":"ddp","backend_impl":"hf"}' --enqueue-json '{"ddp":"on","sync_mode":"ddp","backend_impl":"unsloth"}'
# 2. build + push (trials are baked into entry.py; PROFILE=optuna = kernel openjev-prism-optuna)
PROFILE=optuna ./kaggle/prism/build.sh && ./kaggle/prism/push.sh
kaggle kernels push -p build/kaggle_prism/train   # speed kernel v13 (v12 = same push with 9f391da, failed, see gaps)
# 3. fetch the output once the kernel ended
kaggle kernels status piyushsar/openjev-prism-optuna; kaggle kernels output piyushsar/openjev-prism-optuna -p runs/optuna/r10/out
# 4. ingest (study.tell) and report
python tools/optuna_loop.py ingest runs/optuna/r10/out/out/optuna_results.json --tag r10
python tools/optuna_loop.py report            # writes docs/speed/EXPERIMENTS.md
```
Quality check (after ingest):
```bash
python tools/optuna_loop.py validate-plan --end-of-round --steps 150           # writes kaggle/prism/validate.json (the r10 plan was hand-set: best = trial 13, baseline = trial 12)
PROFILE=optuna_validate ./kaggle/prism/build.sh && ./kaggle/prism/push.sh      # kernel piyushsar/openjev-prism-validate (v1), commit 9f391da
kaggle kernels push -p build/kaggle_prism/train && kaggle kernels output piyushsar/openjev-prism-validate -p runs/optuna/r10/val_out
python tools/optuna_loop.py ingest-validate runs/optuna/r10/val_out/out/validate_results.json
```
Inside the kernel (`kaggle/prism/entry.py`): `python bench_trials.py [--dual-gpu] --trials trials.json --trial-seconds 50 --out out/optuna_results.json --model google/gemma-4-E2B-it --train <data>/*.train.jsonl --bs 4 --max-state-tokens 1024 --grad-ckpt --bench-lengths bench_lengths.json` (trials with `bench_set_sha` use the bench set; the r6 trials use `--trial-stream trial_stream.json`).

**Kernel and hardware.** Speed: `piyushsar/openjev-prism-optuna` version 13 (v12 failed, see gaps); validate: `piyushsar/openjev-prism-validate` version 1 (4190 s). Kaggle script kernel, Tesla T4 (sm75, 14.56 GiB usable), Python 3.13, torch 2.11.0+cu130, peft 0.21.2, fp16 + GradScaler. transformers PINNED to 5.17.0 for every trial in these kernels (the newest unsloth 2026.11.9 accepts; production pin 5.20.2), unsloth 2026.11.9 / unsloth_zoo 2026.11.9 installed with torch unchanged. Trial 11 on 1 T4, trials 12-13 on 2x T4 DDP, same session; the validate run used 1 T4 per config.

**Trial table** (samples/s; ratios within this one session, reference in the note column).

| trial | config | state | weighted samples/s | vs ref (same session) | <=128 | <=256 | <=512 | <=1024 | <=2048 | peak GB | GPUs | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11 | baseline: 1 GPU, hf backend | complete | 1.355 | - | 6.35 | 3.25 | 1.67 | 0.84 | 0.54 | 8.81 | 1 | ref |
| 12 | ddp=on, backend_impl=hf (control, transformers 5.17.0) | complete | 2.571 | 1.897x | 12.94 | 6.70 | 3.13 | 1.57 | 1.08 | 8.90 | 2 | ratio vs trial 11 (DDP scaling) |
| 13 | ddp=on, backend_impl=unsloth (16-bit FastModel) | complete | 2.820 | 1.097x | 14.00 | 7.42 | 3.52 | 1.68 | 1.15 | 11.20 | 2 | ratio vs control trial 12; compile_s - |

Peak GB: hf DDP 8.90, unsloth DDP 11.20 (+2.3 GB). Unsloth vs hf in the same session: 1.097x (+9.7%). Probe loss start / guard / end: hf 2.230 / 2.095 / 2.061; unsloth 2.239 / 2.130 / 2.160.

**150-step paired quality check** (val n = 549 scored items, acc +-2 SE = 0.0426):

| config | val acc | val nll | val ece | train loss first -> last | skipped steps |
|---|---|---|---|---|---|
| trial 13 unsloth (in-process val) | 0.4772 | 1.5907 | 0.0548 | 2.0882 -> 1.6439 | 4 |
| trial 12 hf | 0.4772 | 1.6034 | 0.0708 | 2.1257 -> 1.6552 | 5 |
| trial 13 adapter reloaded on hf path (`val_reload_hf`) | 0.4791 | 1.5896 | 0.0506 | - | - |

**Study and export.** Study `openjev-speed-v3` trials 11-13 (with `val_*` attrs on trial 13) in `psar/openjev-optuna@d315c73`: `studies/openjev-speed-v3.csv`, `studies/openjev-speed-v3.attrs.json` (`search_space_round_10`, `last_validation`), `studies/study.db` (pre-round `studies/backups/study.db.bak-r10`; later checkpoints `bak-spikes`, `bak-realdata` are not needed). Raw: `rounds/r10/` (`out/` = v13 speed, `out_v12/`, `val_out/` validate, `results.md`, `comment.md`, `issue.md`; `unsloth_compiled_cache` omitted).

**Verdict.** Quality gate passes (val acc identical, nll within +-2 SE, `val_reload_hf` matches the in-process val, so the adapter loads on the hf path). Speed +9.7% is just under the 10% bar, peak memory +2.3 GB, and unsloth forces transformers <= 5.17.0 (production 5.20.2). Recommendation: keep `--backend-impl unsloth` as an opt-in, not the default; revisit if a repeat shows >= 10% or the pin gap closes (r11 / #23 paired it with token-budget batching).

**Known gaps.**
- Kernel v12 failed: unsloth_zoo's `from_pretrained` broadcasts rank 0's compiled-cache decision and the staggered load paired that broadcast with the other rank's barrier (`too many values to unpack` on rank 1); fixed in `9308a41` (`jdist.staggered(together=True)`), pushed as v13.
- Only first/last train loss were recorded (no per-step series), so a mid-run rise cannot be excluded. LoRA A and the template rows start from different random draws (Unsloth reseeds in `get_peft_model`): the runs are paired on data, not on init. No SE for NLL in the results file.
- hf control on transformers 5.17.0 (2.571) vs r9's 5.20.2 baseline (2.608) is a cross-session comparison (-1.4%), indicative only.
- The trials' `git_commit` (`9f391da`) is the propose-time commit; the v13 kernel ran `9308a41`.
- Shell history was not kept: the commands above are the documented workflow (`tools/optuna_loop.py` docstring, `kaggle/prism/{build,push}.sh`) filled with this round's values, not a transcript. GPU driver / Kaggle host / session id were not recorded for this session, so absolute speed is only comparable inside this kernel run (DECISIONS 2026-12-04).
