## Optuna round 9 results (kernel piyushsar/openjev-prism-optuna v11, study openjev-speed-v3, bench set 48758bf2)

mb 8, global batch 32, fp16, ple_cpu=1, grad_ckpt on, T4. Baseline = DDP 2xT4, quant none.

| # | config | weighted samples/s | vs baseline | peak GB (2048 bucket) | status |
|---|---|---|---|---|---|
| A (t8) | DDP none | 2.608 | 1.000x | 8.90 | ok (r8 repeat: 2.628, -0.8%) |
| B (t9) | DDP nf4 | 2.692 | 1.032x | 5.99 | quality guard failed |
| C (t10) | DDP int8 | - | - | 13.51 | OOM at mb 8 |
| auto | 1xT4 none | 1.375 | 0.53x | 8.81 | ok |

**Memory (peak GB per bucket 128/256/512/1024/2048):** none 5.14 / 5.53 / 6.31 / 7.95 / 8.90; nf4 2.68 / 3.01 / 3.71 / 5.15 / 5.99 (saves 2.5-2.9 GB, about 28-48%).

**nf4:** no slowdown (samples/s +3.2%, within noise), contradicting the expected 10-30% dequant cost. But the quality guard failed: `loss drop 0.000 < 0.033 (baseline 0.133)` (loss 2.1048 -> 2.1046 over the guard steps, GradScaler scale 65536 -> 2048, 5 skipped steps). The speed number is not usable until we know why nf4 does not learn here.

**int8:** `OutOfMemoryError: CUDA out of memory. Tried to allocate 474.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 180.75 MiB is free. ... 13.04 GiB is allocated by PyTorch, and 1.10 GiB is reserved by PyTorch but unallocated.` int8 used more memory than fp16 (13.5 vs 8.9 GB) even with checkpointing on.

Kernel ended ERROR after all results were written (rank 1 exit 1 after the DDP part, same as r8); results ingested as tag r9. Full details: runs/optuna/r9/results.md.

_Edited 2026-11-24: speed shown as samples/s (project rule)._
