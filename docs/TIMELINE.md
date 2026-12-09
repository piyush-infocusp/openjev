# OpenJev timeline (2026-11-19 to 2026-12-09)

OpenJev is a Jev-format decision model: it reads a TypeSafe-Jev request (`state` + typed `questions` with options) and returns calibrated probabilities in one forward pass. The model is **Gemma 4 E2B ("Prism")**: Gemma-4-E2B-it text decoder + LoRA r16 + the Prism attention mask (options isolated, a flag token per option, flag head). It is trained on Kaggle 2 x T4 (fp16, DDP). Speed is always in samples/s. The Jev request/answer JSON is copied exactly, with no extra types.

**Current best model: `sft-d2-02`, step 1800** (selected by val NLL): val-mix acc 0.853 (NLL 0.355, ECE 0.013), DecisionBench held-out 0.7705 +- 0.0088, When2Call test 0.590 (macro 0.608; call_tool recall 0.171, ask 0.894, cannot 0.761). Against its parent `sft-d2-01`: DecisionBench +0.0066 (inside 2 sigma, not significant), When2Call +0.022. The best checkpoint is NOT yet uploaded or hashed on HF (see gaps).

Sources: GitHub issues #1-#29 (piyush-infocusp/openjev, read 2026-12-09), `runs/registry.yaml`, `docs/{runs,kb,speed,optuna_repro,research}/`, `git log --all` (153 commits, first 2026-11-19, branch `repro-framework` @ 7ad0fbe). "?" = not in any source. No git remote exists: code lives in local git + HF snapshot `psar/openjev-code` (Optuna rounds only, see #1 reproduce block).

**REPRO column.** FULL = code sha + pinned inputs (HF revision/sha256) + commands recorded and the result can be regenerated or restored. PARTIAL = something specific is missing (named). NONE = result only, nothing to rebuild from. GPU training is never bitwise repeatable (2 x T4 DDP, fp16 GradScaler, Unsloth, session-dependent hardware); FULL means "same recipe, same inputs", not same bits.

## Run lineage (registry ids; legacy names in brackets)

```
base google/gemma-4-E2B-it (revision unpinned)
 |-- sft-d1-01 [SFT-1, sft1, full_sft; Unsloth]      acc 0.5998 nll 1.069      (HF branch sft1)
 |     |-- rl-d1-01 [RL-1, rl1, full_rl]             launched 11-25, result ?  (status unknown)
 |     `-- sft-d1-03 [SFT-1-cont, sft_cont, sft2 (stage dir), sft1cont]  acc 0.6381 nll 0.9595  (HF sft1-cont)
 |           |-- sft-d1-04 [SFT-3, sft3]             acc 0.645 nll 0.9338      (Kaggle output only)
 |           |-- probe-d2-01 [sft_v2_probe]          memory probe, no model
 |           `-- sft-d2-01 [SFT-2, sft_v2, sft-v2]   data d2; valmix_d2 acc 0.8039 nll 0.4866; DecisionBench 0.7639  (HF sft-d2-01)
 |                 |-- sft-d2-02  <== CURRENT BEST   tool-calling SFT, step 1800; DecisionBench 0.7705
 |                 |-- rl-d2-01 [rl_graded]          staged only, never pushed (issue #17)
 |                 `-- sft-d3-01 (planned; parent unconfirmed; data d3; issues #19, #28)
 `-- sft-d1-02 [SFT-HF, sft_hf; plain HF backend]    acc 0.6062 nll 1.0914     (HF branch sft-hf; no children)
```
Note: `sft-d1-03` is the SFT-1 continuation (stage dir `out/sft2`), NOT "SFT-2". "SFT-2" = `sft-d2-01`. Issue #13 first planned SFT-2 from SFT-HF best; the run actually started from `sft-d1-03` best.

## Phase 0: setup and format (to 2026-11-19)

| date | what | result | evidence | REPRO |
|---|---|---|---|---|
| 2026-09-24 | Backbone research; PLAN.md picks Qwen3-0.6B as primary, MoE upcycling as experiment | Plan only; later replaced by Gemma 4 E2B | PLAN.md header | NONE: no code or result |
| 2026-11-18 | OpenJev-Prism: Prism mask on Gemma 4 (`openjev/prism.py`) | Entry in TASKS.md; first git commit is 11-19, so earlier history is not in git (?) | TASKS.md 2026-11-18 | PARTIAL: pre-git work not recorded |
| 2026-11-19 | First commit: Jev-format decision model + Prism attention on Gemma 4; research notes; TensorBoard logging | Repo baseline | 1a19c1d, 726f231, eec502f | FULL (code) |
| 2026-11-19 | Kaggle preflight chain v3..v7: torchao clash, resume bug, embedding/PLE memory fixes (PLE table on CPU saves 4.7 GB) | v7 first error-free preflight at ~0.23 samples/s (4.4 s/sample); stopped by user at step ~70 | TASKS.md 11-19 lines; log `runs/prism-20261119-1657-v7` (local) | NONE: logs local only |
| 2026-11-19 | "v8 short" run: SFT 60 + RL 20 steps at ~0.22 samples/s | SFT60 acc 0.296 nll 2.126 ece 0.058; RL20 acc 0.299 nll 2.141; per-source acc frozen | TASKS.md, 8f08137 | NONE: INVALID, mask bug (next row) |
| 2026-11-19 | OJ-080: flag mask let a flag see all sibling option tokens, so predictions were near-uniform; fix = flag sees sibling FLAGS only | v7/v8 checkpoints invalid | 6df0efe | FULL (fix + test) |
| 2026-11-19 | OJ-081: `is_bf16_supported()` counts emulation, so the T4 ran emulated bf16; now fp16 + GradScaler | Rule: fp16 on T4, never bf16 | 452e438 | FULL |
| 2026-11-19 | Decision: 70% main CUDA MVP / 30% XLA-TPU fork (`~/openjev-xla`, ~50 h GPU+TPU plan) | Fork has its own repo; TPU quota only | 05a3370, 8221304 | NONE: fork not in this repo |

## Phase 1: data-v1 (d1)

| date | what | result | evidence | REPRO |
|---|---|---|---|---|
| ? (<= 2026-11-19) | data-v1: 8 sources (banking77, clinc150, diplomacy, helpsteer3, lichess puzzles, pokerbench, prm800k, support tickets); 403,008 train records, Mixture alpha 0.5 | Converters + `data/*.jsonl` | `converters/*.py`; registry `datasets.d1`; HF `psar/openjev-data-v1` tag d1 = c7fbec5; Kaggle `piyushsar/openjev-prism-data` | PARTIAL: helpsteer3/lichess/pokerbench stream from hub with no pinned revision; row limits only in TASKS OJ-013; restore from HF pin works |
| 2026-11-25 | #11 token-length distribution of the SFT data | Median request 343 tokens; 95% <= 1046; banking77/clinc150 all in 513-1024; 1025-2048 = helpsteer3 only; length-grouped batches pad 3.1% (random 50.3%) | issue #11, `docs/optuna_repro/issue-11.md` | PARTIAL: measuring script not committed; no data hash at measurement time |
| 2026-11-26 | License/credits table for all sources (read from HF cards) | Customer-support-tickets is CC-BY-NC; diplomacy, prm800k licences unverified | 89b4a47, `docs/HF_STORAGE.md` | FULL (doc) |

## Phase 2: SFT-1, RL-1, SFT-HF, continuation, first evals (2026-11-24 to 2026-12-01)

| date | what | result | evidence | REPRO |
|---|---|---|---|---|
| 2026-11-24..25 | `sft-d1-01` (SFT-1): 2,200 steps, lr 1e-4, Unsloth, DDP, global batch 32; 7.7 h | Best step 2000: acc 0.5998 nll 1.069 ece 0.0408 (val-d1, n=1,097); 2.90 samples/s (median step) | #10, `runs/sft1/summary.md`, kernel `piyushsar/openjev-prism-sft`, HF branch `sft1`, Kaggle `openjev-sft1-ckpts` | PARTIAL: `code_commit` null, no staged dir kept |
| 2026-11-25 | `rl-d1-01` (RL-1): exact PG, Brier reward, KL to frozen SFT-1, 1,000 steps, from sft-d1-01 best; launched ~07:40 UTC | Result ? (progress.csv stops at RUNNING) | #10, `runs/rl1/issue.md`, kernel `piyushsar/openjev-prism-rl` | NONE: no result, no code_commit |
| 2026-11-25..26 | `sft-d1-02` (SFT-HF): same recipe, plain HF backend | acc 0.6062 nll 1.0914 ece 0.0382; 2.57 samples/s (Unsloth is ~13% faster by this measure; the issue says HF ~8% slower on median-step basis) | #10 comment 11-26, HF branch `sft-hf` | PARTIAL: `code_commit` null |
| 2026-11-25 | #12 zero-shot DecisionBench (Hanno-Labs rev 071b7b2, 7,080-row stratified subsample, 43 tasks) of SFT-1 | 0.404 +- 0.013 (no-contam 0.389) vs Jev 1.13 0.720; binary `true` bias, ordinal collapse, option-wording sensitivity | #12, `runs/decisionbench/results.md`, notebook `piyushsar/openjev-decisionbench` v1 (49.7 min) | PARTIAL: no staging/push script for the eval kernel; `scores.json` overwritten by later runs (#20 open) |
| 2026-11-25 | Zero-shot real-image refund demo (SFT-1 + Gemma 4 vision tower) | Demo notebook; verdict states what was and was not verified | 3884640, e58a468 | NONE: demo only |
| 2026-11-26 | `sft-d1-03` (SFT-1 continuation): +1,000 steps from sft-d1-01 best, lr 3e-5 | acc 0.5998 -> 0.6381, nll 1.069 -> 0.9595, ece 0.0397; ~2.94 samples/s | #14, kernel `...-prism-sft1-cont`, HF `sft1-cont`, 7fd2ebf | PARTIAL: code_commit 7fd2ebf is a guess; hand-set KERNEL_ID/EXTRA_DATASET_SOURCES; ckpt dataset `openjev-sft1cont-ckpts` has no creation script |
| 2026-11-26 | `sft-d1-04` (SFT-3, 2,000 steps from sft-d1-03) blocked: "Maximum weekly GPU quota of 30.00 hours reached" | Launched later; done by 2026-12-01 (exact date ?) | #15 | n/a |
| <= 2026-12-01 | `sft-d1-04` result | acc 0.645 nll 0.9338 (2,000 steps); 2.95 samples/s; zero-shot DecisionBench 0.402 (user report 12-02): more steps on d1 give little | #15, cf95b32 | PARTIAL: build regenerates identical (verify-build); DecisionBench score from a user report only |
| 2026-11-26 | `latest_demo` generic decide() notebook on SFT-1-cont best | CPU Kaggle kernel | 32cf2aa | NONE: demo |

## Phase 3: speed work, Optuna rounds r1-r12 and spikes (2026-11-19 to 2026-12-04)

All speed numbers are samples/s. Baseline v7/v8 = ~0.22 samples/s (4.5 s/sample). Compare only inside one session (rule 2026-12-04). Studies: `openjev-speed-v2` (r3-r6), `openjev-speed-v3` (r7+, fixed multi-length bench set sha 48758bf206de5268); legacy r1-r2 not comparable. Export: `psar/openjev-optuna@d315c73`.

| date | what | result | evidence | REPRO |
|---|---|---|---|---|
| 2026-11-19 | Optuna ask/tell loop on ~50 s Kaggle trials (`tools/optuna_loop.py`, `bench_trials.py`) | Harness | e019f00, fbfeb8f | FULL (code) |
| 2026-11-19 | r1 (legacy, old mask, variable batch) | Best 0.234 samples/s; SDPA "efficient" kernel unavailable with the float mask (really emulated bf16) | kb/05, 04b9cc7 | NONE: no issue, old mask, not comparable |
| 2026-11-19 | r2 crashed twice (host-RAM SIGKILL at load); r3 big crashed (host fp16 convert 10.2 GB) | Fixes: load bf16 then convert on GPU (2cf488f, 9ed034a); `mean_resizing=False` (maxrss 28.9 -> 14.6 GB, 61234df) | commits | NONE: no result |
| 2026-11-20 | r3 small (kernel v5, fixed micro-batch 8 / global 32): only trial #14 ran | 0.808 samples/s (3.6x); ple_cpu=1 only config that fits mb 8; peak 12.3 GB; pad_frac 0.52 | 9d4d4c7, kb/01 | PARTIAL: no repro issue; trials in study v2 CSV on HF |
| 2026-11-20 | r4 (kernel v6): baseline vs chunked_math vs sdpa_bool; flex | 0.825 / 0.829 / 0.830 samples/s (noise); FlexAttention rejected on T4 (65536 B shared memory) | 28fbd3f, DECISIONS.md | PARTIAL: same |
| 2026-11-20 | r5 (kernel v7): packing | 1.36-1.38 samples/s packed 1024 (6.2x vs v7); pack_len 2048 only 1.00 | 0568044, DECISIONS | PARTIAL: same |
| 2026-11-21 | r6 (#1): QLoRA nf4/int8 + grad-ckpt off, first dual-GPU round, kernel v8 | Baseline 1.383 samples/s (1 T4); ckpt off OOM at mb 8 for none/nf4/int8; verdict: keep ckpt on | #1, `docs/optuna_repro/issue-1.md`, f26dad6, code 3af3900 | FULL (reproduce block; HF snapshot `psar/openjev-code@f82fd21`) |
| 2026-11-21 | DDP data parallel code (torchrun, ddp / local_sgd); length-curriculum code | Code only at this point | b71f4f0, 3df9694 | FULL (code) |
| 2026-11-23 | r7 (#2): DDP vs local SGD on 2 x T4, fixed multi-length bench set (kernel v9) | 1 GPU 1.366; DDP 2.621 (1.92x); local SGD 2.643 (1.93x, K=50 never averaged in 6 steps); adopt DDP | #2, 6898435 | FULL |
| 2026-11-23 | r8 (#3): torch.compile on DDP (kernel v10, ended ERROR after results) | control 2.628; compile default 2.666 (+1.4%, 239 s compile/rank); reduce-overhead unsupported; keep compile off | #3, 2add2c5 | FULL |
| 2026-11-23 | #4 spike: fused attention with the Prism mask on T4 (`openjev-attn-spike` v2) | No new backend: SDPA already uses cutlass mem-efficient; chunked_math ceiling ~2.5% end to end | #4, 18681b2 | PARTIAL: `bench_attn.py` source of v2 inferred; end-to-end figure is a model |
| 2026-11-23 | Token-budget batching calculation (r7 fit) | Parked: "not worth it" | 1dd1457, cad2882 | FULL (calc) |
| 2026-11-24 | r9 (#5): bitsandbytes QLoRA with ckpt on (kernel v11) | baseline 2.608; nf4 2.692 but quality guard FAILED (loss drop 0.000); int8 OOM 13.51 GB; quantization rejected | #5, 1c46b57 | FULL |
| 2026-11-24 | #6 spike: Unsloth on T4 (1 GPU, <=512 bucket) | +22.6% samples/s on <=512; PARTIAL verdict (forces transformers 5.17.0, rel L2 2.7%) | #6, ba72753 | PARTIAL: kernel/dataset versions not recorded; study rows from a one-off script not in repo |
| 2026-11-24 | #7 spike: int8 matmul training on T4 | Raw int8 GEMM 1.6-1.8x but quantize overhead cancels it; real model +0.4% +- ~5%; rejected | #7, e38dfc6 | PARTIAL: one-off script not in repo; gap cause not isolated |
| 2026-11-24 | #8 real-data speed check (60 steps, DDP) | compile +1.9% (< 5% bar), prefetch -0.5%; run is GPU-bound (98% util) | #8, 6e1059f, `docs/speed/REALDATA_SPEEDCHECK.md` | PARTIAL: kernel version, driver, host not recorded |
| 2026-11-24 | r10 (#9): Unsloth 16-bit vs HF on DDP + 150-step validate (kernel v13; v12 failed on a collective-load bug, fixed 9308a41) | hf 2.571; unsloth 2.820 (+9.7%, just under the 10% bar); val acc identical, NLL within 2 SE; verdict: keep `--backend-impl unsloth` opt-in | #9, 47e7795 | PARTIAL: kernel ran 9308a41 but trials tag 9f391da; LoRA init differs between arms |
| 2026-11-24 | Final-run setup: packing off, length grouping on, 2 sessions, RL KL to frozen SFT | See decisions log | FINAL_RUN_PLAN.md | FULL (doc) |
| 2026-12-03 | r11 (#23): token-budget batching on DDP (contributor account, kernel v1, 7/7 ok) | baseline 2.607; tb 2048 2.840 (+8.9%, 5.55 GB vs 8.90 GB peak); tb 4096/6144/8192 +1.3/+1.9/+1.2% (noise); tb 4096 + Unsloth 2.952 (+13.2%) | #23, c5c429c, 3e78440 | PARTIAL: never ingested into `study.db`; numbers from kernel log; no repeat, no 150-step quality run |
| 2026-12-04 | r12 prepared: `--unsloth-cast-fp16`, dtype census, study `openjev-r12-bf16` | Result ?, no issue | 0e49a0d, `runs/optuna/r12/trials.json` | NONE: no result recorded |
| 2026-12-04 | Reproduce comments written for Optuna issues #1-#9, #11, #23 | 11 docs under `docs/optuna_repro/` | f22bc1a, 4317a17 | FULL (docs) |

## Phase 4: data-v2 (d2) and the DecisionBench gap (2026-11-26 to 2026-12-03)

| date | what | result | evidence | REPRO |
|---|---|---|---|---|
| 2026-11-26 | #13 plan: close DecisionBench gap (0.40 vs Jev 1.13 0.72) and add tool calling | Plan: balanced binary, ordinal, tool calling, label augmentation | #13 | n/a |
| 2026-11-26 | Dataset v2 built: DecisionBench 70/30 task-stratified split (seed 20261126; held-out 7,172 rows never trained on), Open-Jev CC0, When2Call + ToolACE, FOLIO/MuSiQue/FinQA, d1 re-rendered, 240 Claude seeds x variants | 137,444 train / 8,334 val rows; mix DB 25%, Open-Jev 30%, tool calling 15%, ours 15%, synthetic 10%, reasoning 5%; xLAM-60k gated so ToolACE used | #16, 5219b30, 9ad92ed; HF `psar/openjev-data-v2` tag d2 = dea555c; Kaggle `openjev-data-v2` | PARTIAL: `toolace_select.*` and `v2_mix.valmix.jsonl` of the trained copy cannot be rebuilt (str-hash order draw, now deterministic but different); hand-written seeds are gitignored; raw-download commands not recorded |
| 2026-11-26 | Second personal Kaggle account tried for SFT-2: no internet in kernels even after phone verification | Moved back to `piyushsar` | #16 comment | n/a |
| 2026-11-27 | `--max-tokens-per-micro` (exact-gradient length-adaptive micro-batches); memory probe `probe-d2-01` | Peak 9.8 GB allocated / 11.8 GB reserved per T4 at 12,288 tokens | 00d4c95, 5bf51e6, #16 comment 12-01 | PARTIAL: probe status `unknown` in registry, result only in the issue |
| 2026-12-01 | data-v3 rows built on branches (in-distribution DecisionBench-task converters, canonical_entity, route re-render, MIRACL relevance, small synthetic tasks) | 83,831 rows, 14 sources, 54 tests; branch `data-v3` c5e20a5 | 4843f1b..c5e20a5, #19 | PARTIAL: 9 of 10 converters rebuild byte-identical offline; big_patent streams unpinned; raw parquet (Nemotron-PII, ESCI, civil_comments, MIRACL) has no download command; not on HF or Kaggle |
| 2026-12-02 | Backlog issues: #17 RL graded, #18 LLM rows for 24 small tasks, #19 data-v3 mix, #20 score.py --out, #21 Bosun eval, #22 distillation (blocked) | All open | #17-#22 | n/a |

## Phase 5: `sft-d2-01` (2026-12-01 to 2026-12-03)

| date | what | result | evidence | REPRO |
|---|---|---|---|---|
| ~2026-12-01 (reported; start date ?) | `sft-d2-01` starts on `piyushsar`: 3,000 steps, lr 5e-5 / head 5e-4, init sft-d1-03 best, HF backend, 2 sessions | Init check nll 0.9596 (ok); step-0 valmix_d2 acc 0.407 nll 1.208; 1.75 samples/s; step 1800 acc 0.787 | #16 comments 12-01, 12-02 | PARTIAL: session-1 staged dir not kept (code 5bf51e6 by blob match) |
| 2026-12-03 04:33 UTC | `sft-d2-01` complete (kernel v3, resume of session 2) | Best step 3000: valmix_d2 acc 0.8039 nll 0.4866; DecisionBench held-out 0.7639 +- 0.0089 (no-contam 0.7507, contam-only 0.8936); When2Call 0.5676 (call_tool 0.131) | #16, c212389, 31e04e0 (registry), HF `psar/openjev-gemma4-e2b-prism@sft-d2-01` (1583e6f), bucket `psar/openjev-ckpts/sft-d2-01/` with sha256 table | PARTIAL: session-2 build verified identical (verify-build); session 1 not; GPU nondeterminism |
| 2026-12-02 | Run registry + run-id scheme `<stage>-d<data>-<NN>`; legacy names still resolve; versioning doc | 9 registry entries | 28bd730, 904f457, f64016b | FULL |
| 2026-12-03 | Standalone HF export of sft-d2-01 (merged LoRA, remote code, `ask()`); Kaggle and Colab try notebooks | Card equivalence on 40 real rows (CPU fp32) | 4552b38, cab2ece, eab8dfc, 9b4e616 | PARTIAL: card numbers from 40 rows only |
| 2026-12-03 | Tool-calling data: counterfactual call/ask/cannot sets (800 sets, 760/40), When2Call + ToolACE extra (9,893 train / 534 val); pair-hinge + calibration losses | Data for sft-d2-02 | c28143e, 4e4d10a, 8cd8d1c, 15d3126 | PARTIAL: rebuilt files not verified against HF copy |
| 2026-12-03 | `weight_edit.py`: training-free checkpoint edits (temperature fold, soup, task vector, steer bias) | Tool only; result ? | c4fcdf8, 6526aba | NONE: no result |

## Phase 6: `sft-d2-02` (2026-12-03 to 2026-12-08)

| date | what | result | evidence | REPRO |
|---|---|---|---|---|
| 2026-12-03 | Profile + data package `openjev-data-d2-02`; 50-step smoke staged | Smoke on `piyushsar` queued; outcome ? | f329f94, 6c3b35d | PARTIAL: smoke result not recorded |
| 2026-12-04 | Full run pushed on the contributor Kaggle account: v1 (token budget 8192) replaced after ~5 min by v2 (token budget 2048 + Unsloth, code e3e935f). Inputs from private Kaggle copies (same sha256 as HF) because the account had no `HF_TOKEN` secret | No v1 steps kept; expected ~9.4 h in 2 sessions | e3e935f, `docs/runs/sft-d2-02.md` | PARTIAL: code_commit null in registry (doc cites e3e935f, not on `main`) |
| 2026-12-04 | Session 1 stopped at max-minutes, step 1,608 | Median 2.014 samples/s; step 0 acc 0.8479 nll 0.3797; step 1200 acc 0.8573 nll 0.3698; step 1500 acc 0.8539 ece 0.0308 | `docs/runs/sft-d2-02/session1_steps0-1500.log` | PARTIAL: kernel output lives on the contributor account |
| 2026-12-07 | Session 2 = kernel v3, `kernel_sources` = session-1 output, `--resume auto` from step 1,608 | Reached step 3000; speed ? | 49d3329, `session2_steps1800-3000.log` | PARTIAL: same |
| 2026-12-08 06:36 UTC | `sft-d2-02` complete (3000/3000). Best by NLL = step 1800 | valmix_d2_02 step 1800 acc 0.8529 nll 0.3550 ece 0.0128; step 3000 acc 0.8646 nll 0.3699 ece 0.0201 (acc up, NLL/ECE worse: over-confidence); DecisionBench held-out 0.7705 +- 0.0088 (no-contam 0.7573); When2Call 0.5901 macro 0.608 ECE 0.30 | #16 comment 12-08, 0dbde7f, registry | PARTIAL: best ckpt not uploaded/hashed; seed not passed (default 0); base model revision unpinned |
| 2026-12-08 | Findings: task interference steps 1200->1500 (ECE 0.016 -> 0.031); call_tool recall 0.171 (924/1,295 gold call rows go to ask; train/test shift + lexical shortcut); weakest DecisionBench tasks near chance | Drives issues #25-#28 | #25 diagnosis, `docs/kb/05-findings.md`, `docs/runs/sft-d2-02/per_source_val.md` | FULL (analysis) |
| 2026-12-08 | Demo Space `psar/openjev-prism-demo` (ZeroGPU) | Harness-type prompts expose gaps (code edit judged "not safe" at 0.99) | kb/05, #26 | NONE: Space code not in repo (?) |

## Phase 7: forkability and reproducibility (2026-11-30 to 2026-12-09)

| date | what | result | evidence | REPRO |
|---|---|---|---|---|
| 2026-11-30 | `reproduce.sh` single entry (env, data-v1/v2/v3, test, build, train, eval, upload) | Full suite 324 passed, 3 skipped (1031 s, CPU) | b2e56a6, `docs/REPRODUCE.md` | FULL |
| 2026-12-02 | Verification log: data-v1 5 of 8 sources byte-identical offline; data-v2 58 of 63 files = trained copy; data-v3 9 of 10; `verify-build` IDENTICAL for sft-d1-04, sft-d2-01 s2, probe-d2-01, rl-d2-01 | Determinism fix in `converters/v2/tool_calling.py` | `docs/REPRODUCE.md`, ed2dff7, e6e01da | FULL (for what was checked) |
| 2026-12-04 | HF is the default input source (`DATA_SOURCE=hf`, pins, `HF_TOKEN` fail-fast, `upload-artifacts`); sft-d2-02 itself still read Kaggle copies | Rule: runs read HF pins and push all artifacts to HF | f9dffe4, e2e737a | PARTIAL: no run yet executed in hf mode end to end |
| 2026-12-04 | Repro-issue rules (one chain issue per data version = #16; one Optuna issue per round) | 5 rules | 1af25f9, `docs/REPRO_ISSUE_RULES.md` | FULL |
| 2026-12-04 | Speed rule: compare samples/s only within one Kaggle session | Cross-session diffs under ~10% = noise | 32993c8 | FULL |
| 2026-12-08 | Forkable repo phase 1: `HF_OWNER`/`KAGGLE_OWNER` env, tokens from env only, smoke + optuna stages, Apache-2.0 LICENSE, data licence audit | Licence audit lists PUBLISH / CONDITIONS / EXCLUDE | 7ad0fbe, `docs/research/data-licenses-2026-12-08.md` | PARTIAL: only on branch `repro-framework`; not merged to `main` |
| 2026-12-09 | `docs/EXPERIMENT_FRAMEWORK.md` adopted (gated lifecycle plan -> pin -> smoke -> run -> close) | Committed 623e7b6 (with `docs/DECISIONS.md`) | `docs/DECISIONS.md` | FULL (doc) |

## Phase 8: next, data-v3 and sft-d3 (open as of 2026-12-09)

| date | what | status | evidence | REPRO |
|---|---|---|---|---|
| 2026-12-02/04 | #19 data-v3 mix + `sft-d3-01` | Mix, weights, valmix, HF upload, profile all not built; `psar/openjev-data-v3` does not exist | #19 comment 12-04, registry `d3` | NONE: planned |
| 2026-12-08 | #25 When2Call call_tool recall fix: value-swap cf pairs, BFCL-like tool lists, equal required-arg counts, per-row logits | Target recall > 0.7, macro > 0.75; nothing run | #25 | NONE |
| 2026-12-08 | #26 data-v3 augmentation: Stockfish context (depth 12: 99.5% = puzzle move, 0.180 s/position; depth 5: 84.5%), graph/retrieval, agent-harness, weak DecisionBench tasks. Found Themes leak in chess rows | Prototype `tools/build_chess_ctx.py` (branch `stockfish-ctx` 0baa921, local); chess/poker then dropped (#29, 12-08) | #26, #29 | PARTIAL: local branch only; chess parts now out of scope |
| 2026-12-08 | #27 ordinal EMD loss `--lam-emd` and `--lr-floor` | Implemented on branch `lam-emd` (f2808b3, local); unit tests 64/65 (the failure also fails on the base branch: needs HF Hub); HelpSteer3 ablation lambda in {0, 0.5, 1.0} not run | #27, #28 | PARTIAL: ablation missing; branch not merged |
| 2026-12-08 | #28 staged curriculum easy/medium/hard (`sft-d3-01..03`), 20% replay, cosine to 10% floor | Plan in `docs/research/curriculum_stages.md`; needs per-stage val files, replay weights, d3 builder | #28 | NONE |
| 2026-12-04 | #24 reasoning-then-decide spike (<=128 reasoning tokens + re-decide); teacher = a larger LLM | Brief written; no experiment | #24, 862bfed | NONE |
| 2026-12-02 | #17 `rl-d2-01` graded-reward RL from sft-d2-01 | Staged (`build/kaggle_rl_graded`, 365bbc7), never pushed; open question whether to start from sft-d2-02 | #17, registry | PARTIAL: staged build verified identical, never run |
| 2026-12-02 | #18 LLM rows for 24 small tasks; #20 `score.py --out`; #21 Bosun v3.1 on our held-out (+ shuffled options); #22 distillation from sarvamai/prism (blocked: API key/GPU) | All open, no result | #18, #20, #21, #22 | NONE |
| 2026-12-08 | #29 chess and poker parked (out of scope). Chess val acc 0.318 (step 1800) / 0.409 (steps 2100-3000), n ~ 22 rows, inflated by the Themes leak | Context kept in the issue | #29 | NONE |

## Decisions log (dated; "user" = the project owner)

| date | decision | by | source |
|---|---|---|---|
| 2026-11-19 | Optuna loop on short trials; fixed micro-batch 8 / global batch 32; frozen trial stream and val set; fp16 + GradScaler on T4 | user + Claude | docs/speed/DECISIONS.md |
| 2026-11-19 | XLA fork for a ~50 h GPU+TPU budget; two branches 70% main CUDA / 30% XLA fork (TPU quota only) | user | DECISIONS.md, 05a3370, 8221304 |
| 2026-11-19 | Multiple Kaggle accounts for one person: rejected (ban risk) | Claude | DECISIONS.md |
| 2026-11-20 | Packing on, pack_len 1024 (later reversed for training); DDP over ZeRO/FSDP; local SGD as A/B | user + Claude | DECISIONS.md |
| 2026-11-21 | Sequence-length curriculum idea (stages 128..2048, never cut) | user | DECISIONS.md |
| 2026-11-23 | Fixed multi-length bench set (study v3); length-grouped training batches; token-budget batching parked until speed phase ends | user | DECISIONS.md, cad2882 |
| 2026-11-24 | Metric fixed at samples/s; fp16 stays, fp8/fp4 rejected on T4 | user | DECISIONS.md |
| 2026-11-24 | Final-run setup: packing off + length grouping, two sessions (SFT 2,200 then RL 1,000), RL KL reference = frozen SFT policy | user | DECISIONS.md, FINAL_RUN_PLAN.md |
| 2026-11-24 | Unsloth stays opt-in (`--backend-impl unsloth`), not default (verdict of #9); in practice used by sft-d1-01/03/04 and sft-d2-02, not by sft-d1-02 or sft-d2-01 | Claude (verdict) | #9, registry build_env |
| 2026-11-26 | DecisionBench used in-family: 70/30 task-stratified split, 30% held-out; scores labelled in-family; user-approved for training | user | #16, `docs/HF_STORAGE.md` |
| 2026-12-03 | Token-budget batching adopted for the next run (r11: 2048 fastest, same gradient); sft-d2-02 uses `--token-budget 2048` | user + Claude | DECISIONS.md, #23, e3e935f |
| 2026-12-03 | Model repo public (non-commercial notice); datasets stay private | user | assistant memory note, date not in repo |
| 2026-12-04 | sft-d2-02 runs on the contributor Kaggle account (2 x T4); keep this run on Kaggle input copies; HF default source for all later runs; push all artifacts to HF at the end | user | `docs/runs/sft-d2-02.md` |
| 2026-12-04 | Speed compared only within one Kaggle session | user | DECISIONS.md |
| 2026-12-04 | Repro-issue rule set (chain issue #16 + separate Optuna issues) | user | `docs/REPRO_ISSUE_RULES.md` |
| 2026-12-04 | Reasoning-then-decide teacher = a larger LLM; curriculum in stages (plan doc dated 12-07) | user | #24, `docs/research/curriculum_stages.md` |
| 2026-12-08 | Chess (Lichess) and poker (PokerBench) out of scope for data-v3, metrics, Stockfish work | user | #29, `docs/DECISIONS.md` |
| 2026-12-08 | Toxicity severity is a target task (uses `--lam-emd`); next run targets real-life agent decisions (tool-call workflows, routing, coding-agent steps, robot skill choice) on the contributor account | user | `docs/DECISIONS.md` |
| 2026-12-08 | Highest priority: make the repo forkable and reproducible; training comes after | user | `docs/DECISIONS.md` |
| 2026-12-08 | Code licence Apache-2.0; training data in HF buckets under `psar`; public bundle licence-filtered: FOLIO in `sa/` (CC-BY-SA), customer-support-tickets in `nc/` (CC-BY-NC), reticle, blink, typesafe-mario excluded; sha256 manifest in git | user | `docs/DECISIONS.md`, 7ad0fbe, licence audit |
| 2026-12-08 | A forker runs a local CPU smoke test and the full run on their own Kaggle account | user | `docs/DECISIONS.md` |
| 2026-12-09 | Adopt `docs/EXPERIMENT_FRAMEWORK.md` (one home per fact, gated run lifecycle) | user | `docs/DECISIONS.md` |

## Gap table (every PARTIAL/NONE that matters), ranked by how much it blocks reproducing `sft-d2-02` exactly

| rank | gap | affects | missing piece | fix |
|---|---|---|---|---|
| 1 | ~~Best checkpoint (step 1800) not on HF, not hashed~~ CLOSED 2026-12-09 | sft-d2-02 | kernel v3 output in private bucket psar/openjev-ckpts/sft-d2-02/ (129 files), sha256 in the registry; code e3e935f, base google/gemma-4-E2B-it@4adf157, seed 0 pinned | public model branch waits for owner approval |
| 2 | `code_commit` null; e3e935f is not on `main` (only `lam-emd`, `repro-framework`, `stockfish-ctx`); no git remote | sft-d2-02 | exact code sha + off-machine copy of that commit (HF code snapshot for it: ?) | record e3e935f, push a code snapshot to HF |
| 3 | Session outputs only on the contributor Kaggle account (kernel v2, v3); resume state not in bucket | sft-d2-02 | HF bucket `psar/openjev-ckpts/sft-d2-02/` empty (registry: periodic upload only in hf mode) | upload both session outputs + logs |
| 4 | Val-set size inconsistent: registry 2,001 rows, issue 2,992, per_source_val 3,213 | sft-d2-02 | which file picked step 1800 | pin `d2_02_valmix.jsonl` sha256 (4c498c09 in registry) and re-count |
| 5 | Seed not passed (default 0), env versions not in the registry (Unsloth forces transformers 5.17.0 vs 5.20.2; torch 2.11.0+cu130, peft 0.21.2, unsloth 2026.11.9 only in Optuna docs) | sft-d2-02 | recorded seed and package pins | add to registry hyperparams/env |
| 6 | Base model `google/gemma-4-E2B-it` revision unpinned in registry (Optuna docs cite @4adf157) | every run | revision in registry and HF manifest | pin 4adf157 if confirmed |
| 7 | d2 data: `toolace_select.*`, `v2_mix.valmix.jsonl` not rebuildable; seeds/pilot/label descriptions gitignored; raw-download commands not recorded | sft-d2-01, sft-d2-02 | only restore from `psar/openjev-data-v2@dea555c` works | keep HF pin as the source of truth; commit seeds |
| 8 | d2-02 extra files (cf, extra, dbweak) rebuild not verified against HF copy; smoke result missing | sft-d2-02 | determinism check of `tool_calling_cf.py`, `tool_calling_extra.py`, `mix_d2_02.py` | run `tools/check_determinism.sh` for d2-02 |
| 9 | Parent chain: sft-d2-01 session-1 staging not kept; sft-d1-03 `code_commit` is a guess, ckpt dataset `openjev-sft1cont-ckpts` has no script | sft-d2-01 from scratch | only the hashed sft-d2-01 bucket copy is exact | start sft-d2-02 repro from the bucket copy |
| 10 | GPU nondeterminism and session-dependent speed (2 x T4, Unsloth, DDP, GradScaler skips, resume at 1,608) | all | bitwise equality impossible | accept metric tolerance (DecisionBench +- 2 SE 0.018) |
| 11 | No run executed end to end in `DATA_SOURCE=hf` mode | sft-d2-02 reproduce path | untested secret + pin flow on Kaggle | run smoke (`tools/smoke.py`) on a fork account first |
| 12 | Eval kernels: DecisionBench zero-shot has no staging/push script; `scores.json` overwrite (#20) | sft-d1-01, sft-d1-04 evals | script + per-run `--out` | fix #20 |
| 13 | data-v1: helpsteer3, lichess, pokerbench stream unpinned; row limits only in TASKS OJ-013; STATS tokenizer unrecorded | d1 runs | hub revisions | restore from `psar/openjev-data-v1@c7fbec5` |
| 14 | sft-d1-01, sft-d1-02: `code_commit` null, no staged dir; rl-d1-01 and probe-d2-01 results absent | d1 history | commit shas, results | record or mark abandoned |
| 15 | Speed spikes #6, #7, #8, #4, #11: kernel/dataset versions, one-off scripts, measuring script missing; r11 not ingested; r12 no result; r1-r5 no issue | speed claims only (not sft-d2-02) | scripts + versions | add to issue reproduce blocks |
| 16 | Branch state: `lam-emd`, `stockfish-ctx`, `data-v3*` local only; `repro-framework` (forkable phase 1, Apache-2.0) not merged | next runs, forkability | merge + push to a remote | user decision |
| 17 | Registry naming conflict: `sft-d3-01` = "SFT on data v3" (registry, #19) vs "easy stage" (#28, curriculum doc) vs "real-life agent decisions" (DECISIONS 12-08) | next run | one definition | decide before staging |
| 18 | Demo Space `psar/openjev-prism-demo`, refund/latest demos, HF repo READMEs not in repo | demos | sources | optional |
