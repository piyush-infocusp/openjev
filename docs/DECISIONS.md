# Decisions log (dated, one line each; newest last)

Earlier decisions are collected in `docs/TIMELINE.md` (decisions section).

- 2026-12-08: Chess (Lichess) and poker (PokerBench) are out of scope. They are parked in issue #29.
- 2026-12-08: Toxicity severity is a target task. It uses the `--lam-emd` ordinal loss and gets more graded data.
- 2026-12-08: The next run (sft-d3-01) targets real-life agent decisions: tool-call workflows, routing, coding-agent steps and robot skill choice. It runs on the contributor Kaggle account.
- 2026-12-08: The highest priority is to make the repo forkable and reproducible. Training comes after.
- 2026-12-08: Training data goes in HF buckets under psar. The public bundle is licence-filtered: FOLIO goes in `sa/` (CC-BY-SA), customer-support-tickets goes in `nc/` (CC-BY-NC), and reticle, blink and typesafe-mario are excluded.
- 2026-12-08: The code licence is Apache-2.0.
- 2026-12-08: A person who forks the repo runs a local CPU smoke test and the full run on their own Kaggle account.
- 2026-12-09: Adopted `docs/EXPERIMENT_FRAMEWORK.md` (one home per fact, and gated run lifecycle plan → pin → smoke → run → close).
- 2026-12-09: The staged curriculum (#28) stays the training plan for sft-d3-01/02/03. Chess and poker are removed from the hard stage. The new agent sets are placed by measured difficulty (see the #28 comment).
- 2026-12-09: The user allows direct read queries on the Optuna `study.db` files (SQLite) for this work.
