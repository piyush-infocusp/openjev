# Curriculum in stages (easy -> medium -> hard), data-v3 plan

Status: plan (user decision 2026-12-04). Not run yet.

## Why

`sft-d2-02` mixes all sources in one run. Between the step-1200 and step-1500 evals the
hard judge tasks went up (workflow_decision, finqa, toxicity_severity, HelpSteer3) and
the control tasks went down (drone, browser, reasoning-control, vizdoom, PokerBench).
Overall acc stayed flat (0.8573 -> 0.8539) and ECE rose (0.0163 -> 0.0308): task
interference that a single overall number hides.

## Stages

Difficulty = per-source acc of the final `sft-d2-02` eval (re-check the lists then).

| Stage | Run id | Acc band | Sources (draft) |
|---|---|---|---|
| 1 easy | sft-d3-01 | > 0.85 | xlam, ToolACE, When2Call, hermes, banking77, clinc, safety binary |
| 2 medium | sft-d3-02 | 0.60-0.85 | customer service/control, finance, browser/drone/vizdoom control, relevance, graph navigation (+ Wikispeedia BFS) |
| 3 hard | sft-d3-03 | < 0.60 | HelpSteer3 (+EMD), PRM800K, Lichess (+Stockfish depth-12 context), PokerBench, MuSiQue |

- Each stage starts from the best checkpoint of the stage before.
- Replay: 80% new-stage rows, 20% rows from earlier stages.
- Eval every stage's val at every eval (one table per stage + overall + DecisionBench held-out).
- Stop rule: an earlier stage drops > 0.02 -> raise replay share.

## Learning rate

Now: LoRA lr 5e-5, head lr 5e-4, warmup 5%, cosine to 0 over the run (`train_prism.py:1803`).

| Stage | LoRA lr | Head lr | Warmup | Reason |
|---|---|---|---|---|
| 1 | 5e-5 | 5e-4 | 5% | model already strong here; short run |
| 2 | 3e-5 | 3e-4 | 5% | protect stage 1 |
| 3 | 2e-5 | 2e-4 | 5% | protect stages 1-2; more steps, not a higher lr |

- Before each stage: a short lr check (3 values, ~150 steps each, same session) and pick by val NLL.
- Cosine floor at 10% of peak instead of 0 (needs a `--lr-floor` flag).

## Code needed

- `--lam-emd` (EMD for `score` questions in `sft_loss`; `openjev/model.py:105` already has it).
- `--lr-floor`.
- Per-stage val files + replay sampler weights (data-v3 builder).
