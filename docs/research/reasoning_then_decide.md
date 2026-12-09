# Reasoning-then-decide for a one-pass option scorer (research brief, 2026-12-04)

Scope: web research only (about 15 searches plus page fetches). Items marked (snippet) were not verified on the full paper.

## 1. Methods

- **Rank1** (https://arxiv.org/abs/2502.18418, code https://github.com/orionw/rank1). Distils 635k DeepSeek-R1 reasoning traces on MS MARCO into 0.5B-32B rerankers, which "think" and then emit true/false. Reasoning helps a lot on reasoning-heavy sets (7B on BRIGHT: 17.5 nDCG without chains, 27.5 with). Budget-forcing gave no gains. (snippet, via secondary summary)
- **GenPRM** (https://arxiv.org/pdf/2504.00891). CoT plus code verification per step, then a Yes/No judgement. A 1.5B model trained on 23k MATH examples beats GPT-4o with test-time scaling. The reward is the P("Yes") token. Data: https://huggingface.co/datasets/GenPRM/GenPRM-MATH-Data.
- **ThinkPRM** (https://arxiv.org/abs/2504.16828). Long-CoT verifier trained on about 8K process labels. Argues short-rationale generative verifiers do not scale well.
- **Think-RM** (https://arxiv.org/abs/2505.16265). Long-horizon reasoning in generative reward models.
- **F/S-RM** (https://arxiv.org/abs/2603.20212). One model does a fast first-token scalar judgement and a slow CoT judgement. A dual-confidence gate decides when to think. Hybrid average 84.3 with 22.5% fewer tokens. This is the closest match to the proposal (pass 1, gate, reasoning, decide again). Loss and model size are not stated on the abstract page.
- **Adaptive compute / early exit.**
  - VideoAuto-R1 (https://arxiv.org/abs/2601.05175): answer first, stop if confidence is at least 0.97, else reason and answer again. This is the same "think once, answer twice" shape as the proposal.
  - HiPO (https://arxiv.org/abs/2509.23967): think-on / think-off modes.
  - DiffAdapt (https://arxiv.org/abs/2510.19669): small difficulty probe on hidden states.
  - Hidden-state probes for early exit (https://arxiv.org/abs/2504.05419).
  - Survey: https://arxiv.org/abs/2507.09662.
- **Budgeted or short CoT distillation.**
  - BARD (https://arxiv.org/abs/2511.01470): student conditioned on a thinking budget.
  - Skip-Thinking (https://arxiv.org/abs/2505.18642).
  - Difficulty-aware pruning (https://arxiv.org/abs/2505.19716).
  - https://arxiv.org/abs/2512.21002 (short vs long CoT).
  - All of these target math reasoning, not classification. I found no clean study of how a 128-token rationale affects a small classifier.
- **Joint LM + decision loss.** No paper found that studies it as the primary subject. GenPRM, F/S-RM and Rank1 all train on the LM loss over the whole [rationale + verdict] sequence. A classifier-head-plus-rationale joint objective is therefore novel and unproven for this setting.

## 2. Datasets

| name | link | task | has rationale text | size | license |
|---|---|---|---|---|---|
| C1-data (Master Distillation) | https://huggingface.co/datasets/UofTCSSLab/C1-data | chess puzzles (Lichess) | YES, 4-10 sentence CoT from Gemini-3-Flash, grounded by Stockfish d24 | 39.6k sft, 39.6k rl, 900 test | Apache-2.0 (underlying Lichess puzzles are CC0) |
| Lichess/chess-puzzles | https://huggingface.co/datasets/Lichess/chess-puzzles | chess puzzles | no (FEN, moves, themes, rating) | 5.4M | CC0 (mirrors tagged cc0-1.0; official card not directly confirmed) |
| ChessGPT chess_data (Waterhorse) | https://huggingface.co/datasets/Waterhorse/chess_data | chess commentary and annotated PGN | partial (annotated PGN commentary; books, forums and commercial annotations withheld) | annotated_pgn about 2x87MB | Apache-2.0 overall (partial snippet, check the subset) |
| MATE | https://arxiv.org/abs/2411.06655 | chess strategy and tactics | expert-annotated candidate moves; text format not verified | 1M positions | not verified |
| PokerBench | https://huggingface.co/datasets/RZ412/PokerBench | poker decisions | NO (instruction and output = action only; GTO labels from solvers) | 574k (563k train, 11k test) | Apache-2.0 |
| GenPRM-MATH-Data | https://huggingface.co/datasets/GenPRM/GenPRM-MATH-Data | math step verification | YES (analysis, code check, Yes/No) | 22.6k conversations | MIT |
| PRM800K | https://github.com/openai/prm800k | math step rating | no (human step labels only) | 800k step labels | MIT (per a mirror, verify the repo LICENSE) |
| Math-Shepherd | https://huggingface.co/datasets/peiyi9979/Math-Shepherd | math step rating | no (solutions with +/- labels) | 445k | none stated on the card |
| ProcessBench | https://huggingface.co/datasets/Qwen/ProcessBench | math step error finding (eval) | no | 3.4k | Apache-2.0 |
| HelpSteer3 (preference) | https://huggingface.co/datasets/nvidia/HelpSteer3 | preference | YES, human 1-2 sentence justification per annotator (up to 3) | 40.5k | CC-BY-4.0 |
| UltraFeedback | https://huggingface.co/datasets/openbmb/UltraFeedback | preference | YES, GPT-4 critique and "Rationale For Rating" | 64k | MIT (note GPT-4 output terms) |
| rank1 data | https://github.com/orionw/rank1 | retrieval | YES, R1 traces | 635k | not checked |

Not fetched or verified: Skywork preference sets, ThinkPRM traces. Poker has no teacher text anywhere, so poker needs a teacher LLM to rationalise solver actions. The rationale must be conditioned on the GTO label, so it is post-hoc.

## 3. Evidence on chess puzzles and short CoT

- Master Distillation (https://arxiv.org/abs/2603.20510): a 4B student (Qwen3-4B-Instruct) trained on 4-10 sentence rationales reaches 40.9% (SFT) and 48.1% (+RLVR) on 900 Lichess puzzles with about 180 tokens of output. The base model is near 0%. The teacher, Gemini-3-Flash at 6.4k tokens, scores 40.8%. Gemma3-4B reaches 36.2% / 41.0%. This shows short rationales can work in an absolute sense. **There is no direct-answer baseline**, so it does not show that CoT beats direct move prediction.
- "How Reasoning Evolves from Post-Training Data" (https://arxiv.org/abs/2604.05134): SFT on direct best-move prediction gave the strongest downstream results after RL, but the reasoning became unfaithful. Multi-move trajectory training was comparable and faithful. This is a hint that for chess, direct decision training is competitive.
- Strategic reasoning via RL (https://arxiv.org/abs/2507.00726): dense distillation-style rewards beat sparse rewards on Lichess puzzles.
- Caveat: puzzle accuracy is move generation, not option scoring. The gap between a rated-puzzle direct-answer baseline and a short-CoT model is still open.

## 4. Recommended spike design

1. Pick chess first (a ready teacher set exists: C1-data) and HelpSteer3 second (human justifications). Skip poker (no rationales) until the first two answer the question.
2. Three arms on the same data and the same eval, all measured in samples/s and accuracy:
   - A: current one-pass classifier (baseline).
   - B: one-pass classifier trained with an auxiliary LM loss on teacher rationale (no generation at inference). This isolates the training-signal gain from the inference compute.
   - C: pass 1, then generate at most 128 tokens, then re-decide (flag tokens again, conditioned on the rationale). Loss = decision loss on pass 1 + LM loss on rationale + decision loss on pass 2.
3. Gate (F/S-RM / VideoAuto-R1 style): skip generation when the pass-1 max-prob is at least tau. Sweep tau and report accuracy against the fraction of samples that think.
4. Rationale format: trim C1 rationales to at most 128 tokens (truncation at sentence boundaries, drop the FINAL_ANSWER line, or keep it as an oracle-leak check). For option-scoring, ban the rationale from naming the final option letter or index, to avoid permutation or label shortcuts and to preserve order invariance.
5. Risk: the rationale tokens appended to the context must stay permutation-equivariant with respect to option order. Use one rationale per sample, not per option, and re-run the flag pass with the same positional treatment of options.
6. Decision rule: ship C only if it beats B by more than the session-noise margin at acceptable samples/s. Otherwise keep B (cheap).
