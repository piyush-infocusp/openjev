# OpenJev board

Plan and design reasons: `PLAN.md`. Target: a Jev-compatible causal encoder under 1B total parameters.

How to use this board:
- An agent takes the **first unchecked ticket in "Todo"**, moves it to "In progress",
  finishes it, tests it, moves it to "Done", and adds one line to the progress log.
- A ticket is `OJ-xxx [phase] title`, then the acceptance criteria.
- The user can add, reorder, or remove tickets at any time.
- Tickets marked **(user)** need a human (credentials, spending GPU quota). Agents skip them.

Phases: P0 foundation · P1 dataset · P2 GPU · P3 SFT · P4 RLCD · P5 serve.

## In progress

(none)

## Todo

- [ ] OJ-026 [P2] **(user)** Install the Kaggle CLI, put `~/.kaggle/kaggle.json` in place, check the
      current weekly GPU quota and session limit, and write them in `PLAN.md`.
- [ ] OJ-027 [P3] **(user)** First real SFT run of Qwen3-0.6B on Kaggle (T4/P100, fp16). Record the
      metrics in the log.
- [ ] OJ-043 [P2] Backbone smoke checks: (a) max |hidden state| of Qwen3-0.6B under fp16 autocast on real batches
      (NaN/overflow risk on T4); (b) `Qwen/Qwen3.5-0.8B` loads as a causal encoder, flag gather works, 50 SFT steps on CPU tiny data.
- [ ] OJ-032 [P4] (Low priority: pokerbench and lichess give only the best action, not an EV for each action, so
      this reward is the same as correctness until a source with real utilities exists.) Outcome rewards: REINFORCE with a Brier-shaped reward for poker and chess, where a real
      utility exists. Behind a flag.
- [ ] OJ-033 [P4] Ablation report: SFT, SFT+T, +RLCD(cal), +RLCD(cal+contrast), +T on one test set.
- [ ] OJ-041 [P4] **(user)** Train the dense and the MoE (4×last 8) model with the same data, steps and active compute on Kaggle.
      Compare them with `eval.py`. The MoE ships only if it is better.
- [ ] OJ-051 [P5] Model card + eval tables. Release on the HF Hub **(user)**.

- [x] OJ-060 [P1] Prism v8 batching: hierarchical packing (source mix -> length bucket -> first-fit-decreasing rows of
  <= 2048 tokens). Doc-id block-diagonal mask, positions restart per request. Test: packed flag logits == unpacked.
- [ ] OJ-061 [P1] Time-budgeted Kaggle run: `--max-minutes` per stage (SFT ~65%, RL ~20%), eval+save every 100 steps
  on 300 samples, copy checkpoints to out/ after each stage; print measured s/step in the log.
- [x] OJ-062 [P2] DDP on 2x T4 (torchrun): sharded mixture with per-rank seed, eval/save on rank 0, PLE on CPU per rank.
  Local test with 2 CPU processes (gloo).
- [ ] OJ-063 [P2] Zero-shot eval with a pretrained head: `--head lmhead` (score = logit Yes - logit No at each option,
  softmax over options), `--template natural`, `--mask causal`. Report pass@1 / pass@k / ECE per source on val.
- [ ] OJ-064 [P2] Per-source curriculum (tokenbender rule): pass@k ~ 0 -> SFT; 0 < pass@k < 1 -> direct RL;
  near 1 -> calibration only. A/B: direct RL on "middle" sources vs SFT->RL, same val set. Needs OJ-063.
  Also ablate direct exact-PG from the random head at equal compute (avataRL: dense partial-credit reward
  makes RL-from-zero work; see docs/research/sft-vs-rl/notes/tokenbender.md). The rule itself is unverified.
- [ ] OJ-065 [P2] Flag-mode A/B: `--flag-mode isolated|siblings` (Prism-1 vs Sarvam). Add option-order flip-rate metric.
- [ ] OJ-066 [P3] Calibration baselines in eval.py: frozen-backbone + head, SFT + temperature/Platt scaling;
  report 15-bin ECE, Brier, selective accuracy at 50% coverage.
- [ ] OJ-067 [P3] `--max-state-tokens 2048` on E2B once packing lands (helpsteer3: 53% truncated at 1024).
- [ ] OJ-068 [P3] New data from docs/research/decision-models: typed-decisions (Apache-2.0), BEV (filter per source
  license), MASSIVE en-US, Bitext. Converters must follow the Jev format rules.
- [ ] OJ-069 [P3] `kaggle/prism/stop.sh` via SDK CancelKernelSession (needs scriptVersionId); watcher uses
  `kaggle kernels logs -f` (stdbuf) for live step/loss reports.
- [ ] OJ-070 [P4] E4B run (bs 2 x accum 16, 1024 tokens) after E2B is clean.
- [ ] OJ-071 [P4] Optional live metrics via W&B **(user: add WANDB_API_KEY secret first)**.

- [x] OJ-072 [P1] Speed: option sub-sampling in training only (keep the gold option + up to 24 random negatives per
  choice question; full option set at eval). clinc150 (150 options) and banking77 (77) templates shrink from
  ~1000 to ~200 tokens. Exact for isolated flags; check accuracy impact with the siblings mask.
- [ ] OJ-073 [P2] Speed: turn off gradient checkpointing when the measured peak memory allows (E2B uses ~7 of 15 GB);
  add `--grad-ckpt auto` that measures the first step and decides.
- [ ] OJ-074 [P3] Speed: log which SDPA kernel runs with the custom float mask on T4 (mem-efficient vs math);
  if math, test FlexAttention or a boolean mask.

- [ ] OJ-076 [P1] Input pipeline off the critical path: tokenize/collate/pack in DataLoader workers (prefetch_factor 2,
  pin_memory, .to(non_blocking=True)); measure collate time vs GPU step time first (Python encode per record may be
  a large share of the 4.5 s/sample). Set torch.set_num_threads per rank (Kaggle has ~4 CPU cores for 2 ranks).
- [ ] OJ-077 [P1] Remove per-micro-step GPU syncs: no .item()/float() on losses or stats inside accumulation; keep
  running sums on GPU, sync only at log steps (every 10 steps).
- [ ] OJ-078 [P2] DDP tuning checklist for OJ-062: no_sync() on accumulation micro-steps; static_graph=True +
  use_reentrant=False; gradient_as_bucket_view=True; bucket_cap_mb sweep (25/50); token-balanced shards per rank
  (equal packed tokens) to avoid stragglers; sharded eval + all_gather; fp16_compress_hook (bench, small grads);
  NCCL env for PCIe T4s (NCCL_IB_DISABLE=1; test NCCL_P2P_DISABLE 0/1); scale lr for the larger global batch;
  print per-rank step time to spot stragglers. Bench each knob ~1 min.
- [ ] OJ-079 [P3] torch.compile bench (mode=default) on T4 with PEFT + float mask; keep only if stable and faster.

- [ ] OJ-081 [P2] dtype auto on T4 picks bf16: torch.cuda.is_bf16_supported() defaults to including_emulation=True,
  so sm75 reports True and v8 ran Gemma in emulated bf16 (embeddings.pt is bf16). Bench fp16 + GradScaler vs bf16 on
  T4 (watch for Gemma fp16 overflow / skipped steps) before changing the default.

- [ ] OJ-084 [P2] Overlap the PLE CPU lookup with the previous step (prefetch in the input pipeline): with
  ple_cpu=1, look up the next micro-batch's PLE rows on CPU (pinned buffer) while the GPU runs the current step,
  copy them non_blocking on a side stream, and pass them in. Test: flag logits equal the inline lookup.
  Bench against the round-3 ple_cpu pair (EXPERIMENTS.md Idea 5).

- [ ] OJ-085 [P1] Compact PLE table: tokenize the whole train+val set once on CPU, collect the distinct token ids
  (+ pad + template tokens), keep only those rows of embed_tokens_per_layer (est. 30-60k of 262,144 -> ~1.1 GB
  fp16 vs 4.7 GB) and remap ids for the PLE lookup only. Exact: test that flag logits equal the full-table run.
  Gives PLE-on-GPU speed with PLE-on-CPU memory. Serving keeps the full table (unknown ids -> full table).
  MEASURED: 157,146 ids -> 2.82 GB (only -40%; helpsteer3 has 155k ids). OJ-085b: hot/cold split - GPU rows for the
  ids covering ~99% of token occurrences, CPU lookup for the rest; measure the coverage curve first.

## Done

- [x] OJ-080 [P1] Diagnose near-constant predictions: in v8 the per-source val accuracy was identical at SFT 30, SFT 60
  and RL 20 (clinc .4898, diplomacy .96 = majority "true", pokerbench .52, banking77 .00). Check prediction
  entropy, the argmax distribution per source, whether LoRA/head/template_delta weights change, the effective lr,
  and option-position bias. Fix before the final run.
      Root cause: the Prism mask let each flag see every option token of its question, so all flags of a question
      attended to the same keys; flags differed only by position (equal-length options tied exactly). Fixed: a flag
      sees shared + own option + sibling flags. Also fixed the per-source zip in evaluate().
- [x] OJ-013 [P1] Full conversion run on this machine: no limit for banking77, clinc150, support_tickets and helpsteer3;
      100k rows for lichess_puzzles and pokerbench.
      Record the row counts and any download failure in the log.
- [x] OJ-050 [P5] `serve.py`: FastAPI `POST /v1/systemone` with the exact Jev request and response
      body (`model`, `answers`, `usage`).
- [x] OJ-003 [P0] `pyproject.toml` (package `openjev`, deps torch, transformers) and a GitHub
      Actions workflow that runs `pytest` on CPU. (Needs `git init` first.)
- [x] OJ-042 [P4] `train.py --upcycle E,N`: call `moe.upcycle` after loading, add `λ_aux·moe.aux_loss` (default 0.01)
      to the loss, save the MoE config in the checkpoint, and teach `checkpoint.load` to rebuild it. CPU smoke test.
- [x] OJ-031 [P4] `rlcd_train.py`: start from the SFT checkpoint with a frozen reference copy. Loss =
      proper score + λ_cal·soft-ECE + λ_kl·KL(p‖p_ref) + λ_con·contrast consistency.
      CPU smoke test on the tiny model.
- [x] OJ-014 [P1] Converter `converters/prm800k.py` (GitHub `openai/prm800k`): score with 3 levels per step.
- [x] OJ-017 [P1] Long states: helpsteer3 median 1427 and p95 3658 tokens. `encode` cuts the end, so it cuts
      the second response. Add a truncation that keeps the head and the tail, or a per-part budget, in the converter.
- [x] OJ-015 [P1] Converter `converters/diplomacy_deception.py` (GitHub `DenisPeskoff/2020_acl_diplomacy`):
      noul "is the sender telling the truth?".
- [x] OJ-010 [P1] Splits: add `--split` handling to every converter so that each writes
      `data/<source>.{train,val,test}.jsonl`. Use real HF splits when they exist; otherwise split by a
      hash of the row id. No row may be in two splits (test).
- [x] OJ-016 [P1] Fix the pokerbench answer leak: the menu (facing bet or not, size grid) comes from the
      state only; sized labels snap to the nearest grid size (log space). Test: the same state with a
      different label gives the same option set.
- [x] OJ-023 [P3] Temperature per question type after training (`rlcd.fit_temperature` on `val`),
      stored in the checkpoint and applied in `answers()`. Report the ECE before and after.
- [x] OJ-024 [P3] `eval.py`: load a checkpoint and write a metrics table (markdown + JSON) for the
      `test` split. Add a TF-IDF + logistic-regression baseline for each source.
- [x] OJ-040 [P4] Experiment: sparse upcycling of Qwen3-0.6B into a MoE (4 experts, top-1, last 8
      layers, ≈0.83B total). Unit test for the parameter count < 1B. Ships only if it beats the dense model.
- [x] OJ-021 [P3] `train.py`: mixed JSONL, AdamW with 2 lr groups, warmup + cosine, fp16 autocast +
      GradScaler on CUDA (fp32 on CPU), gradient checkpointing, eval on `val` (accuracy, NLL,
      Brier, ECE per type and per source), checkpoints (safetensors + tokenizer + config).
      CPU smoke test on the tiny model only.
- [x] OJ-022 [P3] Ordinal loss for `score`: CE + squared EMD between the CDFs (option `--score-loss
      ce|ce+emd|corn`). Tests: a near miss costs less than a far miss.
- [x] OJ-020 [P2] `openjev/collate.py`: batch and pad records, and gather all flag positions with one
      tensor index. The outputs must equal the current loop in `OpenJev.forward` (test).
- [x] OJ-025 [P2] `kaggle/` folder: `kernel-metadata.json` (script, GPU, internet, dataset source),
      `kaggle/run.sh` (push → poll status → pull output), `kaggle/make_dataset.sh`
      (`kaggle datasets create/version`). Dry-run mode that only prints commands.
- [x] OJ-030 [P4] `openjev/contrast.py`: deterministic contrast transforms of real records (noul
      criteria swap, score order reverse, choice option drop, option shuffle) with the exact
      mapping of the target distribution. Tests for each transform.
- [x] OJ-001 [P0] `tests/` pytest suite: schema round trip, labels (good and bad), `bucket()`,
      forward + loss + `answers()` on `tiny-Qwen3ForCausalLM`, `rlcd.py` functions.
      Answer keys equal the Jev docs.
- [x] OJ-002 [P0] Tokenizer: map the template tokens onto the unused special tokens of the base
      tokenizer when they exist (Qwen3 has spare slots), else add them. Init new embeddings to the
      mean plus a small random offset. Keep the vocab size a multiple of 128. Test with the tiny model.
- [x] OJ-011 [P1] `scripts/data_stats.py`: rows, type counts, option-count histogram, label
      balance, state token length (Qwen3 tokenizer), leakage check (answer text inside `state`).
      Writes `data/STATS.md`.
- [x] OJ-012 [P1] `openjev/mix.py`: mixed sampler over JSONL files with per-source weights
      (`w ∝ n^alpha`, alpha 0.5 by default). Deterministic with a seed. Tests.
- [x] OJ-100 [P0] Jev-format schema, model, data format, toy training, 58 dataset samples with reviews.
- [x] OJ-101 [P1] Converters `banking77`, `clinc150`, `support_tickets`, `helpsteer3`,
      `lichess_puzzles`, `pokerbench`. Samples of 200 rows each validate with `read_jsonl`.
- [x] OJ-102 [P4] `openjev/rlcd.py`: soft ECE, ECE, Brier, `rlcd_loss`, `reinforce`, `fit_temperature`.
- [x] OJ-103 Backbone choice, GPU source, and RLCD proposal written in `PLAN.md`.

## Progress log

- 2026-09-18 — Initial code pushed: Jev-format schema, model, data format, toy training,
  58 dataset samples with reviews (see `samples/index.html`).
- 2026-09-21 — Six converters added. 200-row samples of each are in `data/` and pass `read_jsonl`.
- 2026-09-24 — Research: no pretrained MoE is under 1B total params, so the backbone is Qwen3-0.6B (dense),
  with a MoE via sparse upcycling (≈0.83B) as the OJ-040 experiment. The GPU source is Kaggle (fp16, because
  the T4/P100 have no bf16). The RLCD proposal combines the TypeSafe goal with the contrast pairs of Yang et al.
  `TASKS.md` is now a kanban board. The smoke test passes (loss 2.978 → 2.450).
- 2026-09-24 — OJ-001 done: 55 tests pass. The builder duplicate-name bug is fixed. OJ-002 done: the template tokens use
  the 267 spare embedding rows of Qwen3 (no resize), and each gets the mean + noise. OJ-011 and OJ-012 done. The stats found
  a pokerbench answer leak (the off-grid bet size marks the answer) → OJ-016. The `--limit` samples took the first rows
  (clinc150 had no out-of-scope rows) → handled in OJ-010. Smoke test (101 steps): loss 2.885 → 1.044.
- 2026-09-24 — OJ-030 done: `openjev/contrast.py` (swap, reverse, shuffle, drop twins with exact target maps), 13 tests.
- 2026-09-24 — OJ-020 done (one gather for all flags, 72 tests pass). OJ-025 done (`kaggle/run.sh` bundle|upload|push|status|wait|pull, dry-run checked; the fallback no longer gives `--fp16` to train_toy.py).
- 2026-09-24 — OJ-021 done: `train.py` (mixed JSONL via `Mixture`, AdamW 2 lr groups, warmup+cosine,
  fp16 autocast+GradScaler on CUDA only, grad checkpointing, eval on `val` with `openjev/metrics.py`
  Accumulator giving per-type/per-source acc/nll/brier/ece/mae, safetensors+tokenizer+heads.pt+config
  checkpoint keeping best val nll). `openjev/metrics.py` added (`Accumulator`, `ece_from_conf`).
  CPU smoke test on `trl-internal-testing/tiny-Qwen3ForCausalLM` passes (`tests/test_train_smoke.py`).
  99/99 new+existing tests pass except 2 pre-existing `tests/test_converters.py` failures
  (pokerbench leak, out of scope — being fixed under OJ-016).
- 2026-09-24 — OJ-022 done: `question_loss(score_loss="ce+emd")` is now the default for score (squared EMD, Hou et al. 2016). 81 tests pass.
- 2026-09-24 — OJ-040 done: `openjev/moe.py` (sparse upcycling, top-1, identity at init). Counts from the real Qwen3-0.6B config: dense 596.0M; MoE 4×last-8 822.6M total / 596.1M active; 8×last-4 860.3M / 596.1M. Both are under 1B.
- 2026-09-24 — OJ-023 + OJ-024 done: `calibrate.py` (one T per type; T is clamped to [0.05, 20] with a warning), `eval.py` (with and without T, TF-IDF+LR baseline), `openjev/checkpoint.py`. 111 tests pass.
- 2026-09-24 — OJ-010 + OJ-016 done. Converters write `<prefix>.{train,val,test}.jsonl` (real HF splits, else a sha1 split),
  and `--limit` takes a seeded sample. The pokerbench menu comes from the state only (facing_bet + pot grid), and sized
  labels snap to the grid (123/166 moved, mean rel. error 6.8%). Skipped: 12 unparseable, 11 label contradicts state.
  The remaining leak metric gap (0.30) is the verbs in the hand history, not a construction leak. 111 tests pass.
- 2026-09-24 — OJ-015 done: diplomacy_deception full data (GitHub `master` branch): train 13,132 / val 1,416 / test 2,741 messages; lie rate 4.5% / 4.0% / 8.8%. 8 tests.
- 2026-09-24 — OJ-017 done: helpsteer3 `fit_parts` budget (context 30%, each response 35%, head+tail cut). States are now ≤ 1012 tokens (before: median 1427, p95 3658). `data/helpsteer3.*` is regenerated in OJ-013.
- 2026-09-24 — OJ-042 done: `train.py --upcycle E,N` (aux loss, stops if total ≥ 1B, the MoE checkpoint round-trips).
  OJ-031 done: `rlcd_train.py` (proper + λ_cal·soft-ECE + λ_kl·KL(p‖p_ref) + λ_con·contrast consistency, frozen SFT reference;
  the temperatures are marked stale). Review change: the soft-ECE term is now computed per question type, then averaged.
  OJ-014 done: prm800k from the GitHub LFS media URL; one score question per rated step, each problem in one split;
  labels are skewed to "good" (~89%). Full run with a 100k limit started.
- 2026-09-24 — prm800k full run (limit 100k for each raw file): train 102,342 / val 4,445 / test 15,566.
- 2026-09-24 — OJ-003 done: `pyproject.toml` (extras data/eval/serve/dev) and `.github/workflows/tests.yml` (CPU torch, pytest, smoke test). `pip install -e .` works. The workflow runs only after `git init` and a push (the user decides).
- 2026-09-24 — OJ-050 done: `serve.py` `POST /v1/systemone`, response exactly {model, answers, usage{input_tokens, output_tokens}} per docs.typesafe.ai/api.md. Open point: `output_tokens` = the number of flag readouts (the docs do not say how Jev counts them). 8 tests.
- 2026-09-24 — OJ-013 done. Rows train/val/test: banking77 9,504/489/3,076; clinc150 15,250/3,100/5,500;
  support_tickets 47,494/2,600/2,673 (8,998 skipped); helpsteer3 36,570/2,017/1,889; lichess 90,175/4,987/4,838;
  pokerbench 88,541/4,620/10,471 (7,368 skipped); prm800k 102,342/4,445/15,566; diplomacy 13,132/1,416/2,741.
  About 403k train rows, `data/` is about 1.2 GB. The Kaggle default run args are now a real first SFT run
  (3000 steps, bs 8 × accum 4, fp16, grad-ckpt).
- 2026-11-18 — OpenJev-Prism: `openjev/prism.py` (Prism mask on Gemma 4: shared block bidirectional, options isolated
  with a shared start position, flags see sibling options; full + sliding masks; PLE-safe template tokens),
  `train_prism.py` (LoRA; `--algo sft|exact|grpo`, Brier/acc/graded reward, soft-ECE + KL to adapter-off ref),
  `tests/test_prism.py` (option-order invariance), `notebooks/explore_data.ipynb`, `kaggle/prism/{build,push}.sh`,
  `entry.py`. Smoke-tested on a tiny random Gemma 4; 149 tests pass. Not uploaded, no real training run.
- 2026-11-19 — prism-train v3 ERROR in preflight: peft LoRA injection rejected Kaggle's torchao 0.10 (model load OK). entry.py now uninstalls torchao and asserts the env; pushed v4.
- 2026-11-19 — prism-train v4: preflight SFT OK on real Gemma 4 E2B (train/eval/save); RL resume failed (template-token ids >= 262144 rows: saved tokenizer already had the tokens, so no resize). Fix: resize when len(tok) > rows; regression test tests/test_prism_resume.py; 150 tests pass; pushed dataset + v5.
- 2026-11-19 — Memory/stability fix: embedding matrix no longer trained (fp32 template_delta for the 7 template tokens), all trainable params fp32 (fp16 AdamW eps underflow), PLE table kept on CPU (--ple-cpu, saves 4.7 GB on E2B). Measured on meta: E2B 4.63B text (PLE 2.35B) -> 4.6 GB GPU fp16; E4B 7.46B (PLE 2.82B) -> 9.3 GB; LoRA r16 24M/35M. bs 4 x accum 8. Pushed v6 (v5 still running old code).
- 2026-11-19 — prism-train v6 ERROR in SFT preflight: PLE weight on CPU but its embed_scale buffer on cuda. place() now detaches the whole PLE module during model.to; regression test tests/test_prism_place.py (meta device); 151 tests pass; pushed v7.
- 2026-11-19 — prism-train v7: PREFLIGHT OK on real Gemma 4 E2B (first error-free run), but ~140 s/step (4.4 s/sample, bs4x8) -> 2000 steps would need ~78 h. Stopped by user at step ~70 (ce 2.7->~2.0-2.4). Log in runs/prism-20261119-1657-v7. Next: packed length-bucketed batching, DDP, time budget.
- 2026-11-19 — v8 short run: SFT 60 steps done, ~35 s/step (8 samples). val@30 acc .303 nll 2.162 ece .072; val@60 acc .296 nll 2.126 ece .058. banking77 0.00, prm800k 0.04 (below majority). RL started (reward .25, kl .018). Added speed todos OJ-072..074.
- 2026-11-19 — Optuna speed loop: `tools/optuna_loop.py` (propose/ingest/report, SQLite study in runs/optuna, TPE multivariate + constant liar, baseline enqueued as trial 0; OOM/NaN/no-kernel/quality-guard -> PRUNED), `tools/search_space.yaml` (6 implemented dims + 9 planned placeholders), `bench_trials.py` (one model load per reload group, per-trial weight/data/seed reset, probe loss, OOM-safe), `PROFILE=optuna` in entry.py/build.sh (bakes trials into the kernel; kernel id openjev-prism-optuna), train_prism helpers (parse(argv), set_grad_ckpt, make_optimizer, optimizer_step). tests/test_optuna_loop.py; 155 tests pass. Not run on Kaggle yet.
- 2026-11-19 — v8 short run COMPLETE: SFT60 acc .296 nll 2.126 ece .058; RL20 acc .299 nll 2.141 ece .067 (RL slightly worse NLL/ECE). ~35 s/step = 4.5 s/sample. Per-source accuracy did not change between evals -> OJ-080. Optuna round 1 (6 trials) pushed as kernel openjev-prism-optuna v1.
- 2026-11-19 — Optuna r1 (running): GPU count 2 x T4. Trial0 baseline 12 samples/63 s = ~5.3 s/sample (no accum). sdpa 'efficient' -> 'No available kernel' with our float mask (so default falls back to math: T^2 memory, slow) -> OJ-074 answered; grad_ckpt off + bs2 + math -> OOM. Model load 418 s. OJ-080 diagnosis delegated (opus).
- 2026-11-19 — OJ-080 done. Root cause of frozen per-source accuracy: openjev/prism.py prism_mask let a flag see all option tokens of its question -> every flag of a question attends to the same keys, so equal-length options get identical logits and others differ only via RoPE position (v8 val NLL 2.13 vs 2.31 uniform: near-uniform output, argmax never moved). Fix: flag sees shared + own option + sibling FLAGS. Also: evaluate() zipped labelled views against all questions (source shift after a None label) -> view_sources(). Ruled out: optimizer/GradScaler (bf16 run, scaler off; LoRA B, head, template_delta all changed; SFT->RL adapter diff 6.7), lr (warmup 1 step). New: tests/test_prism_learns.py (tiny Gemma learns toy choice to >=0.9 in 60 CPU steps, ~30 s; old mask stays 0.30), mask/tie/eval-alignment tests in tests/test_prism.py, tools/diag_predictions.py. v8 checkpoints are from the broken mask: retrain SFT from scratch.
- 2026-11-19 — Optuna round-2 harness (OJ-082, OJ-083): `openjev/attn_backends.py` swaps attention at runtime (no reload; Prism mask rules untouched): sdpa_default | sdpa_bool (bool mask to SDPA) | chunked_math (256-row query chunks, each checkpointed, GQA without K/V copies: O(chunk·T) attention memory) | flex (BlockMask from the Prism bool mask incl. sliding window; compiled on CUDA, small tiles for head_dim 256/512). `bench_trials.py`: attn_backend, profile=1 (torch.profiler CPU+CUDA over 2 steps after the timed loop: top-25 ops by self CUDA/CPU, shares of attention/matmul/masks/PLE/copies/collate), SDPA kernel eligibility per head dim (bool vs float mask), warmup_s, flex/Triton failures -> unsupported. `tools/optuna_loop.py`: `propose --enqueue-json` (exact configs, missing keys = yaml defaults), `sample: false` dims, "Profiles" in the report. Search space: ple_cpu default 0, + attn_backend, profile (round-1 study checked on a copy of study.db). tests/test_attn_backends.py (tiny Gemma 4 with GQA, KV sharing, 16/32 head dims, window < T, padding, 2 questions: logits and grads equal SDPA within 1e-4; flex CPU forward equal; flex CPU training -> unsupported) + 3 round-2 tests in tests/test_optuna_loop.py; 172 tests pass; tiny preflight sft/exact/grpo OK. Next: round 2 on Kaggle.
- 2026-11-19 — Optuna round-2 follow-up (OJ-081 + review): `train_prism.auto_dtype` picks bf16 only with native support (compute capability >= 8.0); `torch.cuda.is_bf16_supported()` counts emulated bf16, so T4 runs used EMULATED bf16 -> now fp16 + GradScaler. New yaml dim `dtype` [fp16, bf16_emulated, fp32] (reload, default fp16; skipped_steps recorded). Yaml `round: 2`: propose enqueues a round-2 baseline (round 1's ran under the pre-OJ-080 mask), the quality guard and `vs base` use only the current round's baseline. chunked_math folds GQA heads into GEMM rows (no K/V repeat); flex compiled with default dynamic shapes, `graphs_in_timed_loop` flags compiles inside the timed loop; report adds "SDPA kernel eligibility" (with torch's reason) and keeps the hand-written part of EXPERIMENTS.md after `<!-- manual: kept by report -->`. Dropped the grouped-TPE change (no benefit for params missing from old trials). 173 tests pass; tiny preflight sft/exact/grpo OK.
- 2026-11-19 — Optuna round-3 harness (Idea 5): new study `openjev-speed-v2` (yaml `study_name`; legacy r1-r2 study kept). Fixed `micro_batch: 8` x grad_accum 4 = `global_batch: 32` for every trial (one timed step = one optimizer step of 32 samples; `bs`, `dtype`, `ple_cpu` are `sample: false`; OOM at mb 8 = PRUNED `infeasible_at_mb8`, never retried smaller); round baseline records whether mb 16 WOULD fit (`mb16_fits_round_3`, info only). Bug found: propose never wrote sample:false dims into trials.json, so every r2 trial ran ple_cpu=1 (train_prism default) -> propose now writes the full effective config; dtype really `sample: false` now (TPE had drawn fp32); ingest uses each trial's own round baseline. Frozen trial data (`optuna_loop.py freeze`, openjev/trial_data.py): 640-record stream stratified by source with the mixture weights + 8-record probe set (sha 8296cda54dcd650c) and a 400-record val set stratified by type x option-count bucket (sha 1de87bf50aa8cca1), bundled by build.sh; every trial times the same records (1 warm-up + 4 timed optimizer steps). Quality checkpoints: `validate-plan` / PROFILE=optuna_validate / `ingest-validate` (best vs baseline, 150 steps, val acc/nll/ece, `quality_reject`). Fixed-conditions block in the study note + attrs (`fixed_conditions_version` per trial; ple_cpu PENDING a paired test). CPU-PLE copy pinned + non_blocking. Host RSS logged at load/convert/place; bench no longer loads the full Mixture (1.9 GB) in stream or validate mode. Includes the coordinator's in-place bf16->fp16 `_cast` (PLE SIGKILL fix). OJ-084 added.
- 2026-11-19 — Optuna r3 host-RAM SIGKILL fix: r3 died with host RSS 10.24 GB after the host bf16->fp16 conversion (CoW of the mmap-loaded weights; 1.61 GB right after load) and was killed before `after_place`. `gemma_text_backbone(convert=False)` on CUDA; `train_prism.build` converts with `convert_inplace(model.backbone, dtype)` AFTER `place()` (on the GPU; a CPU PLE table converts on the host, ~4.7 GB), logs `after_resize` / `after_device_convert`; `convert_inplace` skips trainable params and casts a tied param once. Small rounds (user): `timed_steps` 2, `propose --baseline-profile` (profile after timing on the baseline, no extra trial); r3 relaunched with 4 trials (baseline+profile, ple_cpu=1, chunked_math+grad_ckpt off, flex).
- 2026-11-20 — WS-A2.1 + A2.2 (OJ-072, OJ-060), code + tests, not benched on GPU. Option sub-sampling: `openjev.data.subsample_options` (choice questions keep the gold option + <= K random negatives in their original order, a new Record, noul/score untouched, unlabelled choice keeps K+1); `train_prism --option-subsample-k` (0 = off), training batches only: eval, probe and mb_diag keep all options. Packing: `openjev/packing.py` (power-of-two length buckets, longest first, first-fit-decreasing rows <= pack_len; a longer request gets its own row), `prism_collate(pack_len=)` packs each micro-batch (same records, source mix from the Mixture), `PrismBatch.doc` + `prism_mask(doc=)` block-diagonal mask (all backends inherit it via masks()), positions restart per request, flags/groups stay in record order; `--packing on --pack-len N`; `--causal` with packing is rejected. bench_trials: params option_subsample_k / packing / pack_len (per-record seeded sub-sampling, so retries and reruns match; `rows_per_mb` recorded and ingested). search_space.yaml: `option_subsample_k` int [0, 24] step 4, `packing`, `pack_len` implemented. Tests: tests/test_option_subsample.py, tests/test_packing.py (packed flag logits == unpacked within 1e-4 on a tiny Gemma 4, plus loss and grads; without the doc mask the logits change), a packed + sub-sampled bench trial in tests/test_optuna_loop.py.
- 2026-11-20 — Optuna r4 (kernel v6, 4 trials, ple_cpu=1 baseline): host-RAM fix confirmed (maxrss 14.6 GB, was 28.9; template resize with mean_resizing=False + chunked PLE row stats). Baseline 0.825 samples/s (1.21 s/sample, 8.3 GB), chunked_math 0.829, sdpa_bool 0.830 (noise), chunked_math + ckpt off infeasible_at_mb8. pad_frac 0.52; profile: mm 28%, mul 15%, eff-attn bwd 13%, copy_ 12.5%. mb 16 fits (13.1 GB). Ideas 6-8 in EXPERIMENTS.md (length grouping/packing, mb 16, fused elementwise).
- 2026-11-21 — OJ-075 quantized base weights, code + tests, not benched on GPU. `openjev.prism.quantize_linears` swaps the LoRA-target projections of the decoder layers (205 in E2B, 1.84B params, 3.4 GB fp16) for bitsandbytes 0.50.2 layers before the LoRA wrap: int8 = Linear8bitLt (LLM.int8(), threshold 6.0), nf4 = Linear4bit (no double quant, fp16 compute, which is bnb's sm75 path). Each layer is quantized straight onto the device, one tensor at a time (host RAM peak = one tensor). The shells are built on meta, so no RNG is used and the LoRA / flag-head init equals quant=none. Sets is_loaded_in_8bit/4bit so PEFT uses its bnb LoRA layers. Embedding, PLE table + projections, flag head stay unquantized; Prism mask path unchanged. `train_prism --quant none|int8|nf4` (needs LoRA); bench reload param `quant`; yaml `quant` [none, int8, nf4] implemented, sample false (8bit renamed to int8: never implemented or enqueued, so no trial carries it); Kaggle entry.py pins bitsandbytes==0.50.2. quant=none: logits and state dict bit-identical to before (checked against the pre-change code). Tiny Gemma on bnb's CPU backend: nf4 equals the dequantized-weight model exactly; per-layer error int8 1.4% / nf4 11.5%; LoRA gets gradients; sft + exact (--init) preflight OK with nf4. tests/test_quant.py (CUDA tests skip here). Expected saving ~1.7 GB (int8) / ~2.5 GB (nf4), so grad_ckpt off may fit at mb 8.
- 2026-11-21 — WS-A4.1 (OJ-062) data parallel, code + CPU tests, not benched on GPU. `openjev/dist.py`: torchrun init (NCCL/gloo, OJ_DIST_TIMEOUT_MIN 60), staggered rank loads (barrier), `assign` = token-balanced shares of WHOLE single-process micro-batches (so every per-micro-batch statistic and the summed gradient equal one process; no RL all-reduce needed), `DataParallel` (ddp: DDP over trainables only, frozen params + buffers ignored for the CPU PLE table, no_sync on non-final micro-steps, find_unused_parameters=False; local_sgd: weight average every K steps and before eval/save/probe). `train_prism --sync-mode ddp|local_sgd --sync-every K`; --grad-accum stays GLOBAL (must divide by ranks); per-record sub-sampling RNG and per-micro-batch GRPO generator (rank-independent); eval/save/log on rank 0. `bench_trials`: ddp=on trials split off to one torchrun launch and merged; yaml dims ddp/sync_mode/sync_every (enqueue only). entry.py: DDP=1 (baked by build.sh) runs full/short under torchrun, default unchanged. tests/test_ddp.py (2 gloo ranks, KV-shared tiny Gemma): ddp == 1 process (SFT packing+subsample, exact, grpo), local_sgd K=1 == ddp with SGD (AdamW local_sgd differs, by design).
- 2026-11-21 — Length curriculum (user idea), code + tests, not benched on GPU: `openjev/packing.py` (exact fast encoded length, stage buckets 128..2048 with no truncation, CurriculumStream = one epoch of the Mixture-drawn pool, every record once, short first; frozen per-stage bench streams with shas), `train_prism --length-curriculum on|off` (+ --curriculum-stages, --curriculum-pack-mult), `bench_trials --stage-streams` (params length_stage, stage_pack_mult), `tools/length_curriculum.py measure|freeze|space`, PROFILE=optuna_length. Buckets ~= sources (banking77/clinc150 100% in <=1024, helpsteer3 alone in <=2048); packing at stage max == unpacked. Rounds r1/r2 prepared (kaggle/prism/length_enqueue_r{1,2}.json), not pushed. tests/test_length_curriculum.py.
- 2026-11-23 — Fixed multi-length bench set (user decision) + length-grouped batches (user addition), code + CPU tests, not benched on GPU. Merged ws-length-curriculum onto main (DDP conflicts resolved: curriculum row length per step). `packing.freeze_bench_lengths` (freeze_stages uncut_only: 32 whole records per bucket 128..2048, stratified, probe disjoint, no duplicates, bucket weights = Mixture share of steps), `mix_objective` (weighted harmonic samples/s), `LengthGroupedStream` + `group_order` + `pad_frac`; `tools/length_curriculum.py bench|pad`; runs/optuna/bench_lengths.json sha 48758bf206de5268. `bench_trials --bench-lengths` (shared warm-up step, 1 timed step per bucket, per-bucket samples/s, tokens/s, pad_frac, peak GB; refuses trials proposed for another set; DDP path). optuna_loop: yaml `bench_set`, `bench_set_sha` in study attrs, trials.json and fixed conditions (packing/pack_len/trial stream dropped); yaml round 7, study openjev-speed-v3, timed_steps 1 per bucket, diag_mb off. `train_prism --length-grouping on|off` (default on) + `--group-chunk 50`. entry.py picks --bench-lengths from the trials; build.sh bundles the set. r7 enqueue: kaggle/prism/r7_enqueue.json. tests/test_bench_lengths.py.
- 2026-11-23 — OJ-079 torch.compile dim + validate batching, code + CPU tests, not benched on GPU. `openjev/compile.py`: per-decoder-layer `nn.Module.compile(dynamic=True)` (names/PEFT/state dict unchanged), modes off|default|reduce-overhead, recompile limit 64 (bench: a hit raises → unsupported), off touches nothing (no dynamo import); unset = drop compiled calls + dynamo reset. PLE (CPU), Prism masks, flag head, loss, GradScaler, DDP stay eager; HF grad ckpt wraps the compiled call. `bench_trials`: param `torch_compile` (no reload), compiled cold (FX graph cache off), compile pre-pass before loss_start (probe + every distinct micro-batch shape, no optimizer step) → `compile_s`, `compile_graphs`, `compile_recompiles`, `compile_shapes` apart from the timed numbers, `graphs_in_timed_loop` on the bench set too; Inductor/Triton/CUDA-graph/recompile-limit errors → unsupported; uncompiled after every trial. `train_prism --torch-compile` (default off): compile check on one micro-batch, eager fallback on a compiler error, then dynamo suppress_errors. yaml `torch_compile` choices [off, default, reduce-overhead] (was an unimplemented off/on), implemented, sample false. `bench --validate` now batches like train_prism defaults: LengthGroupedStream (plan micro_batch, --group-chunk, seed) over refs rounded up to whole mega-chunks, packing per data_params; meta/results carry length_grouping, group_chunk, pack_len_used. tests/test_torch_compile.py (off bit-identical, CPU Inductor logits within 1e-4, aot_eager training exact, bench off == no param, fallback, validate grouping). r8 enqueue: kaggle/prism/r8_enqueue.json (compile off/default/reduce-overhead on DDP 2xT4, sync ddp = r7 best real config).
- 2026-11-26 — Dataset v2 + SFT-2 staged (not launched). `converters/v2/` builds `data_v2/` (gitignored; Kaggle dataset piyushsar/openjev-data-v2): DecisionBench 70/30 task-stratified split (seed 20261126; HELD-OUT 7,172 rows never trained/tuned/selected on; train/val near-dups of HELD-OUT removed), Open-Jev CC0 configs, When2Call + ToolACE tool calling, FOLIO/MuSiQue/FinQA train splits, our 8 sources re-rendered (label styles, descriptions, balanced binaries), 240 Claude-written seeds x variants; 137k train rows, mix 25/30/15/15/10/5 via new `train_prism --source-weights` (data_v2/weights.json), checkpoint selection on `v2_mix.valmix.jsonl`. Kaggle profile `sft_v2` (init SFT-1-cont best = piyushsar/openjev-sft1cont-ckpts, step-0 old-val nll check, final HELD-OUT + When2Call test eval via `tools/eval_v2.py`). See data_v2/MIX.md.
