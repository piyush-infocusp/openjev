## Reproduce

**Objective and metric.** Maximize weighted training samples/s on the fixed bench set (as #2). This round: does `torch.compile` of the decoder layers (OJ-079) speed up the r7 best config (DDP 2x T4)? Pairing: compile off (control) vs default vs reduce-overhead, same session.

**Search space / trial configs** (study `openjev-speed-v3`, `rounds/r8/out/src/trials.json`). `tools/search_space.yaml` @ `2add2c5` (excerpt):
```yaml
round: 8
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
  torch_compile:
    choices: ['off', default, reduce-overhead]
    default: 'off'
    requires_reload: false
    sample: false
```
`kaggle/prism/r8_enqueue.json` (trial 3 = auto round baseline, 1 GPU):
```json
[
 {
  "ddp": "on",
  "sync_mode": "ddp",
  "torch_compile": "off",
  "_idea": "r8 OJ-079 control: compile off on the r7 best real config (DDP 2xT4, gradient all-reduce; r7 trial 1, 2.621 samples/s; local SGD trial 2 was 0.8% faster but never averaged inside the timed loop)",
  "_hypothesis": "repeats r7 trial 1 within noise; the paired reference for the two compiled trials",
  "_reference": "Li et al. 2020, PyTorch Distributed, arXiv:2006.15704"
 },
 {
  "ddp": "on",
  "sync_mode": "ddp",
  "torch_compile": "default",
  "_idea": "r8 OJ-079: torch.compile (Inductor, dynamic shapes) of the decoder layers only, DDP 2xT4",
  "_hypothesis": "fuses the elementwise ops (mul 15%, copy_ 12.5% of T4 CUDA time) for ~10-20% weighted samples/s; compile_s (minutes, per rank) recorded apart; 'unsupported' if Triton needs > 64 KB smem on sm75 (head_dim 256/512)",
  "_reference": "Ansel et al. 2024, PyTorch 2, ASPLOS: https://pytorch.org/assets/pytorch2-2.pdf"
 },
 {
  "ddp": "on",
  "sync_mode": "ddp",
  "torch_compile": "reduce-overhead",
  "_idea": "r8 OJ-079: torch.compile mode=reduce-overhead (Inductor + CUDA graphs) of the decoder layers, DDP 2xT4",
  "_hypothesis": "adds launch-overhead removal on top of default; one CUDA graph recording per (rows, T) shape costs memory, and CUDA graphs + grad-checkpoint recompute may fail (then 'unsupported')",
  "_reference": "PyTorch torch.compile mode=reduce-overhead (CUDA graph trees) docs"
 }
]
```

**Scripts and code.** Commit `2add2c5` ("optuna: round 8", also the trials' `git_commit`; torch.compile `1529bc7`, DDP+compile test `2c324ec` are ancestors). Paths: `bench_trials.py` (compile pre-pass, `compile_s`, `graphs_in_timed_loop`), `train_prism.py --torch-compile`, `openjev/prism.py`, `tools/optuna_loop.py`, `tools/search_space.yaml`, `kaggle/prism/{build.sh,push.sh,entry.py,r8_enqueue.json}`. Shipped kernel python sources are byte-identical to `2add2c5`. HF code snapshot: `psar/openjev-code@f82fd21` path `code/2add2c5.zip`.

**Bench set** (fixed, all v3 rounds): `bench_lengths.json` sha `48758bf206de5268`: 32 uncut train records per bucket <=128/256/512/1024/2048 (max_state 2048), stratified by source; bucket weights (share of training steps) 2.2/16.3/55.2/19.7/6.6%. Trial protocol: probe loss, 1 shared warm-up optimizer step, probe loss (guard), then 1 timed optimizer step per bucket (32 records = 4 micro-batches of 8, length-grouped, unpacked). Objective = weighted samples/s = 1 / sum_b(w_b / samples_per_s_b). Val set sha `1de87bf50aa8cca1`.
- Training data: data-v1 (Kaggle dataset `piyushsar/openjev-prism-data`, files `*.train.jsonl`). The 8 train files are byte-identical to `psar/openjev-data-v1@c7fbec5` (sha256 prefixes: banking77 `a422451e0783`, clinc150 `b87ff45051a0`, diplomacy_deception `804053e8cc29`, helpsteer3 `cdae2173463d`, lichess_puzzles `008eeb1e6a4a`, pokerbench `700deac10f16`, prm800k `ca81cacbd9b0`, support_tickets `d54794384d70`). Base model `google/gemma-4-E2B-it@4adf157` (card last modified 2026-11-03, before every round).
- Frozen, gitignored inputs (record ids only): `psar/openjev-optuna@d315c73` `inputs/` = `bench_lengths.json`, `val_set.json`, `trial_stream.json`, `packed_layout.json`, `stage_streams.json`. Copy them to `runs/optuna/` (stage_streams to `runs/length/`) before `build.sh` (it zips them into the kernel dataset).

**Commands.**
```bash
# 0. code + inputs (no git remote: use the snapshot)
hf download psar/openjev-code code/2add2c5.zip --repo-type dataset --local-dir . && unzip -q code/2add2c5.zip -d openjev-2add2c5 && cd openjev-2add2c5
hf download psar/openjev-data-v1 --repo-type dataset --revision c7fbec5 --local-dir data      # data-v1
hf download psar/openjev-optuna --repo-type dataset --include 'inputs/*' --local-dir /tmp/oj  # then cp /tmp/oj/inputs/{bench_lengths,val_set,trial_stream,packed_layout}.json runs/optuna/
mkdir -p runs/length && cp /tmp/oj/inputs/stage_streams.json runs/length/
# 1. propose: restore the pre-round db, then ask/enqueue (writes kaggle/prism/trials.json)
hf download psar/openjev-optuna --repo-type dataset --include 'studies/backups/study.db.bak-r8' --local-dir /tmp/oj && cp /tmp/oj/studies/backups/study.db.bak-r8 runs/optuna/study.db
python tools/optuna_loop.py propose --n 0 --enqueue-json "$(cat kaggle/prism/r8_enqueue.json)"
# 2. build + push (trials are baked into entry.py; PROFILE=optuna = kernel openjev-prism-optuna)
PROFILE=optuna ./kaggle/prism/build.sh && ./kaggle/prism/push.sh
kaggle kernels push -p build/kaggle_prism/train   # kernel v10 (status ERROR after all results were written, see gaps)
# 3. fetch the output once the kernel ended
kaggle kernels status piyushsar/openjev-prism-optuna; kaggle kernels output piyushsar/openjev-prism-optuna -p runs/optuna/r8/out
# 4. ingest (study.tell) and report
python tools/optuna_loop.py ingest runs/optuna/r8/out/out/optuna_results.json --tag r8
python tools/optuna_loop.py report            # writes docs/speed/EXPERIMENTS.md
```
Inside the kernel (`kaggle/prism/entry.py`): `python bench_trials.py [--dual-gpu] --trials trials.json --trial-seconds 50 --out out/optuna_results.json --model google/gemma-4-E2B-it --train <data>/*.train.jsonl --bs 4 --max-state-tokens 1024 --grad-ckpt --bench-lengths bench_lengths.json` (trials with `bench_set_sha` use the bench set; the r6 trials use `--trial-stream trial_stream.json`).

**Kernel and hardware.** `piyushsar/openjev-prism-optuna` version 10; Kaggle status ERROR (not COMPLETE) but all four results were written; wall time ~26 min. Kaggle script kernel, Tesla T4 (sm75, 14.56 GiB usable), Python 3.13, torch 2.11.0+cu130, peft 0.21.2, fp16 + GradScaler. transformers >=5.17 (5.20.2). 1 T4 for trial 3, 2x T4 (DDP) for trials 4-6, same session.

**Trial table** (samples/s; ratios within this one session, reference named in the note column; DDP compile-off control trial 4 = 2.628).

| trial | config | state | weighted samples/s | vs ref (same session) | <=128 | <=256 | <=512 | <=1024 | <=2048 | peak GB | GPUs | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | baseline: 1 GPU, compile off | complete | 1.393 | - | 6.64 | 3.43 | 1.72 | 0.86 | 0.56 | 8.81 | 1 | ref |
| 4 | ddp=on, torch_compile=off (control) | complete | 2.628 | 1.887x | 13.13 | 6.63 | 3.24 | 1.62 | 1.06 | 8.90 | 2 | ratio vs trial 3 (DDP scaling) |
| 5 | ddp=on, torch_compile=default (Inductor, dynamic shapes, decoder layers) | complete | 2.666 | 1.014x | 13.04 | 6.47 | 3.32 | 1.67 | 1.04 | 8.90 | 2 | ratio vs control trial 4; compile_s 239 per rank, 9 graphs, 0 recompiles, 15 shapes |
| 6 | ddp=on, torch_compile=reduce-overhead | pruned (unsupported) | - | - | - | - | - | - | - | 8.90 | 2 | CUDA-graph error, see verdict |

Compile default vs the DDP control (same session): 1.014x (+1.4%), gaining only in the 512 (+2.4%) and 1024 (+2.8%) buckets; 128/256/2048 are slightly slower. The control reproduces r7 trial 1 (2.621 samples/s, another session) within 0.3%.

**Study and export.** `psar/openjev-optuna@d315c73`: `studies/openjev-speed-v3.csv` (trials 3-6), `studies/openjev-speed-v3.attrs.json` (`search_space_round_8`, `fixed_conditions_round_8`), `studies/study.db` (pre-round `studies/backups/study.db.bak-r8`). Raw output `rounds/r8/` (`out/out/optuna_results*.json`, log, `results.md`, `comment.md`, `issue.md`).

**Verdict.** Compile default is +1.4% (the original comment says +1.5% from rounded values), within the noise of the 0.3% repeat gap, for 239 s of compile per rank: not the 10-25% expected. Decision: torch_compile stays off. reduce-overhead is unsupported: `RuntimeError: Error: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run ... hidden_states *= self.layer_scalar` (CUDA-graph trees + grad-checkpoint recompute + the in-place scale in the Gemma 4 decoder layer; the study keeps the first 300 chars, the full traceback is in `results.md`).

**Known gaps.**
- Kernel ended ERROR: after trial 6 rank 1 exited with code 1 without a Python traceback and torchrun terminated rank 0; results were complete and ingested, no retry.
- Single timed step per bucket; no 150-step quality check (probe-loss guard only: control 2.230 / 2.097 / 2.066, compile 2.227 / 2.093 / 2.094).
- Original issue text says attn `sdpa_bool`; `trials.json` / study carry `sdpa_default`.
- Shell history was not kept: the commands above are the documented workflow (`tools/optuna_loop.py` docstring, `kaggle/prism/{build,push}.sh`) filled with this round's values, not a transcript. GPU driver / Kaggle host / session id were not recorded for this session, so absolute speed is only comparable inside this kernel run (DECISIONS 2026-12-04).
