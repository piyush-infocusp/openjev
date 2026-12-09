## Optuna round 9: bitsandbytes QLoRA with grad checkpointing ON (DDP 2×T4)

**Study:** openjev-speed-v3 · **Kernel:** piyushsar/openjev-prism-optuna · fixed bench set sha 48758bf2

### Why
Round 6 tested QLoRA only with grad checkpointing OFF (all OOM at mb 8). QLoRA with checkpointing ON was never measured. The int8 spike (kernel micro-bench, issue #4 follow-up) showed bitsandbytes int8 matmuls slower than fp16 on T4, so a speed gain is not expected; this round measures it end to end, plus the memory saving.

### Fixed conditions
mb 8, global batch 32, fp16 + GradScaler, ple_cpu=1, grad_ckpt on, sdpa_bool, torch_compile off, DDP 2×T4, bench set 48758bf2 (weighted samples/s objective).

### Trials
| # | Params | Hypothesis | Reference |
|---|---|---|---|
| A | quant=none | Baseline repeat (r8: 2.63 samples/s) | r8 trial 4 |
| B | quant=nf4 | ~2.5 GB less weight memory; dequant per matmul likely 10–30% slower | Dettmers et al. 2023, arXiv:2305.14314 |
| C | quant=int8 | LLM.int8() outlier decomposition; likely slower | Dettmers et al. 2022, arXiv:2208.07339 |

Results will be added as a comment after the round.
