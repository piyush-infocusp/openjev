## Reproduce

**Objective and metric.** Maximize weighted training samples/s on the fixed bench set (as #2) with token-budget batching (`train_prism --token-budget N`, 0 = off = the old path, bit-identical): each step's 4 micro-batches (segments) run as forward passes of rows x padded_len <= N; same-bucket segments merge, longer ones split; same 32 samples and the same gradient per optimizer step (per-segment losses; GradCache for soft ECE on splits; DDP ranks pad to equal pass counts). Hypothesis: the T4 profile is launch-bound (Command Buffer Full 47.6% of CPU time, cudaLaunchKernel 35%), so fewer, larger passes on the short buckets may pay. Also pairs token budget with the Unsloth backend (#6 x #9).

**Search space / trial configs** (the six enqueued configs below; the round baseline trial 0 is added by `propose`). New Optuna dim `token_budget` in `tools/search_space.yaml` @ `3e78440`: `choices [0, 2048, 4096, 6144, 8192], default 0, sample false` (enqueue only, bench set only). `kaggle/prism/token_budget_enqueue.json` @ `3e78440` holds the first 5 configs; the run used these 6 (`rounds/r11/r11_enqueue.json`):
```json
[
 {
  "ddp": "on",
  "sync_mode": "ddp",
  "token_budget": 0,
  "_idea": "token-budget control: off on the r7/r8 best real config (DDP 2xT4, gradient all-reduce; r8 trial 4, 2.628 samples/s)",
  "_hypothesis": "repeats r8 trial 4 within noise; the paired reference for the four budgets",
  "_reference": "Li et al. 2020, PyTorch Distributed, arXiv:2006.15704"
 },
 {
  "ddp": "on",
  "sync_mode": "ddp",
  "token_budget": 2048,
  "_idea": "train_prism --token-budget 2048 on the fixed multi-length bench set (DDP 2xT4): rows x padded_len <= 2048 per forward pass, same 32 samples and gradient per step",
  "_hypothesis": "splits every bucket >= 512 into more passes (8x256 whole, 4x512, 2x1024, 1x2048): more launches on the long buckets, expect slower overall; the lower bound; per-bucket samples/s and passes_per_rank_step in the result",
  "_reference": "fairseq --max-tokens (https://fairseq.readthedocs.io/en/latest/command_line_tools.html); HF gradient accumulation fix (https://huggingface.co/blog/gradient_accumulation)"
 },
 {
  "ddp": "on",
  "sync_mode": "ddp",
  "token_budget": 4096,
  "_idea": "train_prism --token-budget 4096 on the fixed multi-length bench set (DDP 2xT4): rows x padded_len <= 4096 per forward pass, same 32 samples and gradient per step",
  "_hypothesis": "DDP: each rank has 2 segments (16 records) per step, so <=128 and <=256 merge into one 16-row pass, 512 stays 8x512, 1024 splits to 4+4, 2048 to 2x4: short buckets fewer launches, long buckets extra passes; per-bucket samples/s and passes_per_rank_step in the result",
  "_reference": "fairseq --max-tokens (https://fairseq.readthedocs.io/en/latest/command_line_tools.html); HF gradient accumulation fix (https://huggingface.co/blog/gradient_accumulation)"
 },
 {
  "ddp": "on",
  "sync_mode": "ddp",
  "token_budget": 6144,
  "_idea": "train_prism --token-budget 6144 on the fixed multi-length bench set (DDP 2xT4): rows x padded_len <= 6144 per forward pass, same 32 samples and gradient per step",
  "_hypothesis": "merges like 4096 (16 rows per rank on <=256), 1024 -> 4+4, 2048 -> 3+3+2: fewer extra passes on the long buckets than 4096; per-bucket samples/s and passes_per_rank_step in the result",
  "_reference": "fairseq --max-tokens (https://fairseq.readthedocs.io/en/latest/command_line_tools.html); HF gradient accumulation fix (https://huggingface.co/blog/gradient_accumulation)"
 },
 {
  "ddp": "on",
  "sync_mode": "ddp",
  "token_budget": 8192,
  "_idea": "train_prism --token-budget 8192 on the fixed multi-length bench set (DDP 2xT4): rows x padded_len <= 8192 per forward pass, same 32 samples and gradient per step",
  "_hypothesis": "merges <=512 into one 16-row pass per rank, never splits <=1024, 2048 -> 4+4: largest passes; watch peak memory on <=512/<=2048; per-bucket samples/s and passes_per_rank_step in the result",
  "_reference": "fairseq --max-tokens (https://fairseq.readthedocs.io/en/latest/command_line_tools.html); HF gradient accumulation fix (https://huggingface.co/blog/gradient_accumulation)"
 },
 {
  "ddp": "on",
  "sync_mode": "ddp",
  "token_budget": 4096,
  "backend_impl": "unsloth",
  "_idea": "token budget 4096 on the Unsloth 16-bit backend (issue #6 x #23), same bench set and DDP 2xT4",
  "_hypothesis": "budget batching gain carries over to the unsloth backend; paired with the hf token_budget 4096 trial"
 }
]
```
Fixed conditions as #2 (micro-batch 8, global batch 32, fp16, ple_cpu 1, grad_ckpt on, `sdpa_default`, compile off, 1 warm-up step, 1 timed step per bucket).

**Scripts and code.** The shipped kernel python sources are byte-identical to commit `3e78440` (`train_prism --token-budget` is `c5c429c`, split-segment stats order fix `3e78440`). The pushed `build.sh` carried `OWNER=` support that was uncommitted at push time and committed right afterwards as `508268e` (snapshot also on HF). Paths: `train_prism.py` (`--token-budget`, token-budget planner), `openjev/` (batching), `bench_trials.py` (`token_budget` handler, per-bucket `passes_per_rank_step`), `tools/optuna_loop.py`, `tools/search_space.yaml`, `kaggle/prism/{build.sh,push.sh,entry.py,token_budget_enqueue.json}`, tests `tests/test_token_budget.py` (exact fp64 gradient vs the old path 1e-16 for SFT with brier/cal/pair extras and exact PG with KL + soft ECE). Skill / design note: `.claude/skills/token-budget-batching`. HF code snapshots: `psar/openjev-code@f82fd21` paths `code/3e78440.zip` (ran), `code/508268e.zip` (build.sh OWNER=).

**Bench set** (fixed, all v3 rounds): `bench_lengths.json` sha `48758bf206de5268`: 32 uncut train records per bucket <=128/256/512/1024/2048 (max_state 2048), stratified by source; bucket weights (share of training steps) 2.2/16.3/55.2/19.7/6.6%. Trial protocol: probe loss, 1 shared warm-up optimizer step, probe loss (guard), then 1 timed optimizer step per bucket (32 records = 4 micro-batches of 8, length-grouped, unpacked). Objective = weighted samples/s = 1 / sum_b(w_b / samples_per_s_b). Val set sha `1de87bf50aa8cca1`.
- Training data: data-v1 (Kaggle dataset `piyushsar/openjev-prism-data`, files `*.train.jsonl`). The 8 train files are byte-identical to `psar/openjev-data-v1@c7fbec5` (sha256 prefixes: banking77 `a422451e0783`, clinc150 `b87ff45051a0`, diplomacy_deception `804053e8cc29`, helpsteer3 `cdae2173463d`, lichess_puzzles `008eeb1e6a4a`, pokerbench `700deac10f16`, prm800k `ca81cacbd9b0`, support_tickets `d54794384d70`). Base model `google/gemma-4-E2B-it@4adf157` (card last modified 2026-11-03, before every round).
- Frozen, gitignored inputs (record ids only): `psar/openjev-optuna@d315c73` `inputs/` = `bench_lengths.json`, `val_set.json`, `trial_stream.json`, `packed_layout.json`, `stage_streams.json`. Copy them to `runs/optuna/` (stage_streams to `runs/length/`) before `build.sh` (it zips them into the kernel dataset).
This round ran on the contributor account's private copy of the same dataset (mirrored from the owner's copy; no hash was recorded inside the kernel). Every trial of this round started from the same probe loss 2.23011 (the unsloth trial 2.23872).

**Commands.**
```bash
hf download psar/openjev-code code/3e78440.zip --repo-type dataset --local-dir . && unzip -q code/3e78440.zip -d openjev-3e78440 && cd openjev-3e78440
# build.sh OWNER= support: take kaggle/prism/build.sh + push.sh from code/508268e.zip (the push happened with that uncommitted version)
hf download psar/openjev-data-v1 --repo-type dataset --revision c7fbec5 --local-dir data
hf download psar/openjev-optuna --repo-type dataset --include 'inputs/*' --include 'rounds/r11/*' --local-dir /tmp/oj && cp /tmp/oj/inputs/{bench_lengths,val_set,trial_stream,packed_layout}.json runs/optuna/
# propose into a fresh db (the r11 trials were never ingested: psar/openjev-optuna studies/worktree-r11/study.db holds the 7 proposed trials, all RUNNING)
rm -f runs/optuna/study.db     # fresh db: the r11 propose ran in the worktree on a NEW study.db (trial numbers 0-6), not on the main db with r7-r10
python tools/optuna_loop.py propose --n 0 --enqueue-json "$(cat /tmp/oj/rounds/r11/r11_enqueue.json)"
# build + push on the contributor Kaggle account (own private copy of the dataset openjev-prism-data = data-v1; KAGGLE_CONFIG_DIR of that account)
OWNER=<contributor Kaggle account> PROFILE=optuna ./kaggle/prism/build.sh && OWNER=<contributor Kaggle account> ./kaggle/prism/push.sh
# (the original push used a custom BUILD_OUT directory; default build/kaggle_prism is shown)
kaggle kernels push -p build/kaggle_prism/eda && kaggle kernels push -p build/kaggle_prism/train     # kernel openjev-prism-optuna, version 1 on the contributor Kaggle account
kaggle kernels output <contributor Kaggle account>/openjev-prism-optuna -p runs/optuna/r11/out
# ingest and report (NOT run for this round: results are only in the kernel log)
python tools/optuna_loop.py ingest runs/optuna/r11/out/out/optuna_results.json --tag r11
python tools/optuna_loop.py report            # not run for this round
```
Inside the kernel: the same `bench_trials.py --dual-gpu --trials trials.json ... --bench-lengths bench_lengths.json` as #2; the unsloth trial runs in its own launch (transformers 5.17.0 for the whole kernel).

**Kernel and hardware.** `openjev-prism-optuna` on the contributor Kaggle account, version 1, COMPLETE, 7/7 trials ok, ~1913 s in-kernel (model load 252 s 1 GPU, 399 s hf DDP, 29 s unsloth). 2x Tesla T4 (trial 0 on 1 T4, trials 1-6 on 2x T4 DDP), torch 2.11.0+cu130, Python 3.13, transformers 5.17.0 for ALL trials (the unsloth trial pins it kernel-wide; constraints numpy 2.1.3, torch/torchaudio/torchvision +cu130, triton 3.6.0), unsloth 2026.11.9. Driver / host not recorded. This is a different Kaggle account (and so a different hardware allocation) from r7-r10; only compare within this session.

**Trial table** (samples/s, one session; every ratio is vs the same-session DDP baseline trial 1 = 2.607):

| trial | config | weighted samples/s | vs DDP baseline (trial 1) | <=128 | <=256 | <=512 | <=1024 | <=2048 | peak GB (max bucket) | passes per rank step 128/256/512/1024/2048 | skipped steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | DDP off (1 GPU), token_budget 0 | 1.375 | 0.527x | 6.66 | 3.44 | 1.70 | 0.85 | 0.55 | 8.81 | -/-/-/-/- | 3 |
| 1 | DDP on, token_budget 0 (round baseline = paired reference) | 2.607 | 1.000x | 13.17 | 6.79 | 3.18 | 1.59 | 1.08 | 8.90 | -/-/-/-/- | 4 |
| 2 | DDP on, token_budget 2048 | 2.840 | 1.089x | 13.47 | 6.82 | 3.60 | 1.75 | 1.08 | 5.55 | 1/2/4/8/16 | 0 |
| 3 | DDP on, token_budget 4096 | 2.641 | 1.013x | 13.38 | 6.77 | 3.22 | 1.62 | 1.09 | 6.33 | 1/1/2/4/6 | 0 |
| 4 | DDP on, token_budget 6144 | 2.658 | 1.019x | 13.57 | 6.81 | 3.23 | 1.63 | 1.11 | 6.81 | 1/1/2/4/4 | 0 |
| 5 | DDP on, token_budget 8192 | 2.637 | 1.012x | 13.64 | 6.83 | 3.19 | 1.62 | 1.10 | 7.98 | 1/1/1/2/4 | 0 |
| 6 | DDP on, token_budget 4096 + backend_impl unsloth | 2.952 | 1.132x | 15.23 | 7.69 | 3.65 | 1.80 | 1.18 | 7.22 | 1/1/2/4/6 | 4 |

Reading: merging short rows brings nothing (<=128 and <=256 within ~2% of the baseline: with DDP each rank holds only 16 rows); the tb 2048 gain sits in the <=512 (+13%) and <=1024 (+10%) buckets, where it SPLITS the 8-row passes into smaller ones (4 rows at <=512 and 2 rows at <=1024 per pass instead of 8) and uses 3.3 GB less peak. Unsloth + tb 4096 is 1.132x of the baseline in the same session (1.118x of the paired hf tb 4096 trial 3).

**Study and export.** Not ingested into the main study: `studies/study.db` in `psar/openjev-optuna@d315c73` has no r11 trials. The proposed trials are in `studies/worktree-r11/` (`study.db`, `openjev-speed-v3.csv`, `.attrs.json`: study `openjev-speed-v3`, 7 trials all RUNNING, params only, `round=10`, `git_commit=a20620d`). The results are parsed from the kernel log into `rounds/r11/trials_from_log.json` (all 7 `optuna_trial` records with per-bucket samples/s, peaks, passes). Raw: `rounds/r11/{kernel_log.json,results_summary.md,r11_enqueue.json,stage/{entry.py,kernel-metadata.json,dataset-metadata.json,openjev_src.zip}}` (the staged files that were pushed).

**Verdict.** Not decided: no adoption yet. tb 2048 is the only budget with a visible gain (+8.9% weighted, 5.55 GB vs 8.9 GB peak) but it comes from splitting, with one timed step per bucket and no repeat, so noise of several percent is likely; tb 4096 / 6144 / 8192 are +1.2% to +2.0% (noise). Unsloth + tb 4096 is +13.2% of the baseline in this session (above the 10% bar, vs +9.7% for Unsloth alone in r10, which is a different session, so not comparable). Next: repeat tb 2048, tb 2048 + Unsloth, and the baseline with 3 timed steps per bucket.

**Known gaps.**
- r11 was never ingested into the main `study.db` (it has trials 0-13 only); the r11 trials (numbered 0-6) were proposed on a separate worktree db; the numbers come from the kernel log. The earlier summary (`rounds/r11/results_summary.md`) differs from the log values by <= 0.003 in the third decimal (e.g. baseline 2.605 vs 2.607); the table above uses the log.
- One timed step per bucket, no repeat, no quality (150-step) run for token budget. The bench loss is plain CE, so it does not time the GradCache pass that split segments need with `--lam-cal` / `--lam-cal-sft` > 0; a real step has 4 shuffled segments, so merges are rarer than on single-bucket bench steps. Probe loss after the timed steps differs slightly across budgets (2.063-2.089 vs baseline 2.065) and is not a quality test.
- GradScaler skipped steps: 0 in all token-budget trials vs 3-4 in the token_budget 0 trials and 4 in the unsloth trial; not investigated.
- The cause of the tb 2048 gain is not confirmed. The trials' yaml round was left at 10 (the db rows say round 10).
- Code: `build.sh` OWNER= support was uncommitted at push time (the version is `508268e`); the kernel dataset version on the contributor account was not recorded.
- Shell history was not kept: the commands above are the documented workflow (`tools/optuna_loop.py` docstring, `kaggle/prism/{build,push}.sh`) filled with this round's values, not a transcript. GPU driver / Kaggle host / session id were not recorded for this session, so absolute speed is only comparable inside this kernel run (DECISIONS 2026-12-04).
