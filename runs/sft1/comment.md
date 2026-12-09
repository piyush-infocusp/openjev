**SFT session 1 complete** (kernel `piyushsar/openjev-prism-sft`, Unsloth 16-bit, DDP 2xT4, 2,200 steps, global batch 32)

- Val (1,097 samples): final acc 0.5989 / nll 1.0699 / ece 0.0378; best (step 2000) acc 0.5998 / nll 1.0690 / ece 0.0408.
- Per-source acc (step 2000): banking77 0.86, clinc_oos 0.96, diplomacy 0.97, HelpSteer3 0.28, chess-puzzles 0.16, PokerBench 0.59, prm800k 0.81, support-tickets 0.43.
- Curve: nll 1.401 (200) -> 1.234 (400) -> 1.143 (800) -> 1.108 (1200) -> 1.094 (1600) -> 1.069 (2000); plateau after ~1800.
- Throughput: 2.90 samples/s (median step 11.03 s, 32 samples/step); total 7.7 h; 6 GradScaler skips.
- Checkpoints: best/ (step 2000), last/ (2200) and evals/step_0200..2200 (1.6 GB total) backed up as private dataset `piyushsar/openjev-sft1-ckpts`. No optimizer resume state kept.

Details: runs/sft1/summary.md, runs/sft1/curve.csv.
