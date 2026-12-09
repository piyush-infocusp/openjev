# Key findings (with commits)

- **OJ-080 (6df0efe):** the old Prism mask let a flag see all sibling option tokens, so all flags of a
  question were identical → near-uniform predictions in v7/v8. Fix: a flag sees sibling FLAGS only.
  v7/v8 checkpoints are invalid.
- **Eval source shift (6df0efe):** per-source metrics were misaligned after null labels.
- **OJ-081 (452e438):** `is_bf16_supported()` counts emulation, so the T4 ran emulated bf16. Now fp16 + GradScaler.
- **Host RAM:** (a) the fp16 load doubled the model (2cf488f: bf16 load + per-tensor convert);
  (b) in-place chunked cast (_cast); (c) host convert made 10 GB anonymous → convert on GPU after
  place (9ed034a); (d) the HF mean_resizing on the resize also hit the 2.35B PLE table and peaked at
  28.9 GB → mean_resizing=False + chunked row stats (61234df).
- **Attention on T4:** the efficient SDPA kernel is unavailable for our mask (head dim 256/512);
  the math kernel is the fallback. FlexAttention REJECTED on T4 (Triton shared memory limit).
- **PLE on CPU** is what makes mb 8 fit (12.3 GB); PLE on GPU OOMs at mb 8 (13.9 GB).
- **Compact PLE:** 157,146 ids in the data → 2.82 GB (only −40%, because helpsteer3 has 155k ids).
  Next: hot/cold split (coverage curve not measured yet).
- **NOTA data:** 0 of 293,318 choice questions have a catch-all option. A7.4 adds elimination,
  control and inconclusive twins (Jev format unchanged; soft target internal).
- **Research:** SFT→RL with a short SFT is recommended at ~2B; direct RL is riskiest. tokenbender's rule
  is unverified; avataRL (RL from scratch with a dense reward) is verified. New competitors: Intern-Decision,
  decider-2b (docs/research/decision-models).

## 2026-11-26 .. 2026-12-08 (sft-d2-01, sft-d2-02)

- **sft-d2-02 (3000 steps, init sft-d2-01 best):** best val NLL 0.355 at step 1800 (acc 0.853, ECE 0.013).
  DecisionBench held-out 0.7705 ± 0.0088 vs 0.7639 (sft-d2-01): +0.0066, inside 2σ, so not significant.
  When2Call 0.590 vs 0.568. Detail: docs/runs/sft-d2-02.md, issue #16.
- **Over-confidence late in training:** after step 1800 val acc kept rising (0.853 → 0.865) while NLL
  and ECE got worse (0.355 → 0.370, 0.013 → 0.020). Select by NLL, not acc. Consider early stop or an LR floor.
- **Task interference (steps 1200 → 1500):** finqa, toxicity, HelpSteer3, workflow up; drone, browser,
  reasoning-control, vizdoom, PokerBench down; ECE 0.016 → 0.031. Motivates the staged curriculum (#28).
- **When2Call call_tool recall 0.171** (ask 0.894, cannot 0.761): the model avoids tool calls (#25).
- **Weak DecisionBench tasks:** document page classification, robot/game action selection, browser target
  selection, runtime-outcome verification, toxicity severity, FOLIO, MuSiQue sufficiency (#26).
- **No ordinal loss:** score questions use CE only, so near misses cost as much as far misses (#27).
- **Kaggle multi-session resume works:** stop at --max-minutes, push again with `kernel_sources` = the
  earlier kernel, `--resume auto` restores step, optimizer, scheduler, scaler, RNG and stream position.
  A run that is not re-pushed sits idle: re-push at once after a max-minutes stop.
- **Stockfish context idea:** give the engine eval (depth 12, not 5: horizon effect) in the state, so chess
  becomes a tool-output reading task; keep some rows with no context (#26).
- **Demo Space:** psar/openjev-prism-demo (ZeroGPU, free account allows 2). Harness-type prompts expose gaps,
  e.g. a plain code edit judged "not safe without asking" at 0.99 → add harness decision data (#26).
