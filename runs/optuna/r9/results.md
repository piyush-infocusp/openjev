# Optuna round 9 results (study openjev-speed-v3, kernel piyushsar/openjev-prism-optuna v11, tag r9)

Bench set sha 48758bf206de5268, mb 8, global batch 32, fp16 + GradScaler, ple_cpu=1, grad_ckpt on, sdpa_bool, compile off, Tesla T4. Weighted objective: samples/s weighted by bucket weights (128: 0.0224, 256: 0.1628, 512: 0.5524, 1024: 0.1970, 2048: 0.0655). Baseline = trial 8 (DDP 2xT4, quant none).

| # | config | weighted samples/s | s/sample | vs baseline (t8) | peak GB (max bucket) | status |
|---|---|---|---|---|---|---|
| 7 | 1xT4, quant none (auto baseline) | 1.375 | 0.727 | 0.53x | 8.81 | ok |
| 8 | DDP 2xT4, quant none (r9 baseline) | 2.608 | 0.383 | 1.000x | 8.90 | ok |
| 9 | DDP 2xT4, nf4 | 2.692 | 0.371 | 1.032x (+3.2%) | 5.99 | quality guard FAILED (pruned) |
| 10 | DDP 2xT4, int8 | - | - | - | 13.51 | infeasible_at_mb8 (OOM) |

Trial 8 vs r8 trial 4 (2.628): -0.8%. DDP vs 1xT4: 1.90x.

## Peak GB per bucket (rank 0)

| bucket | t7 1xT4 none | t8 DDP none | t9 DDP nf4 | nf4 saving vs t8 |
|---|---|---|---|---|
| 128 | 5.05 | 5.14 | 2.68 | -2.46 |
| 256 | 5.46 | 5.53 | 3.01 | -2.52 |
| 512 | 6.22 | 6.31 | 3.71 | -2.60 |
| 1024 | 7.85 | 7.95 | 5.15 | -2.80 |
| 2048 | 8.81 | 8.90 | 5.99 | -2.91 |

nf4 saves 2.5-2.9 GB (28-48%), as predicted (~2.5 GB of weights).

## Per-bucket samples/s

| bucket | t7 1xT4 none | t8 DDP none | t9 DDP nf4 |
|---|---|---|---|
| 128 | 6.532 | 13.118 | 13.009 |
| 256 | 3.370 | 6.684 | 6.635 |
| 512 | 1.688 | 3.190 | 3.344 |
| 1024 | 0.855 | 1.602 | 1.652 |
| 2048 | 0.555 | 1.068 | 1.077 |

## Trial 9 (nf4): speed is not trustworthy, quality guard failed
- Ingest verdict, verbatim: `trial 9: quality samples/s=2.69202 loss drop 0.000 < 0.033 (baseline 0.133)`.
- loss_start 2.10484, loss_guard 2.10462, loss_end 2.10075 (t8: 2.23011 -> 2.09662 -> 2.06691). The nf4 model starts at a different loss (quantization noise) and then barely moves in the guard steps (drop 0.0002).
- GradScaler: scale 65536 -> 2048, skipped_steps 5 (t8: 4096, 4). Skipped steps also in buckets 128 and 1024. Train loss first/last 0.990 / 1.919 (t8: 0.913 / 1.932).
- So nf4 is not slower than fp16 per sample here (+3.2%, within noise of the repeat gap), but this run does not show that it learns. Needs a follow-up on why the guard drop is ~0 (fp16 overflow in the dequant path vs LoRA gradients not flowing).

## Trial 10 (int8), verbatim
```
OutOfMemoryError: CUDA out of memory. Tried to allocate 474.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 180.75 MiB is free. Including non-PyTorch memory, this process has 14.38 GiB memory in use. Of the allocated memory 13.04 GiB is allocated by PyTorch, and 1.10 GiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF
```
peak_mem_gb 13.51. int8 used MORE memory than fp16 (8.9 GB) even with grad checkpointing on, contrary to the ~1.7 GB saving expected; the int8 path probably keeps fp16 copies or int8 activations for backward. Not investigated here.

## Notes
- Kernel status ERROR (not COMPLETE), same as r8: all four results were written (`optuna_results.json`, meta part_exit [0, 1]); after the DDP part rank 1 exited with code 1 (no Python traceback), torchrun reported ChildFailedError (rank 0 exit 1, pid 178 -15) and the entry script raised CalledProcessError. Results are complete, so they were ingested; no retry.
- Wall time: pushed 11:32 IST, ERROR seen by 12:38 IST (kernel log time 2386 s, about 40 min). Per-group load: 271 s (1xT4), 445 s (none), 505 s (nf4), 493 s (int8).
- Before the push: full pytest on main = 257 passed, 3 skipped, 1 failed: tests/test_bench_lengths.py::test_real_yaml_is_study_v3_on_the_bench_set asserts `raw["round"] == 7` (stale since r8; it fails on any later round). Not a code break; not fixed here.
- A concurrent build of another profile (smoke) clobbered build/kaggle_prism once; I rebuilt with PROFILE=optuna and verified the kernel id before pushing kernel v11. The dataset version was uploaded earlier from the same code (bench_trials.py unchanged; trials are baked into entry.py).
