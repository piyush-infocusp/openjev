# Speed check on the real data: torch.compile, prefetch loader, GPU power / utilisation (2xT4)

**Why.** The Optuna bench found no gain from `torch.compile` on the fixed bench set. The real
data has a different length mix, so compile might still help there. We also do not know how busy
the T4s are, how many watts they draw, or how much CPU time the inline collate costs per step.
This decides whether the final run (`full_sft`, 2,200 steps) turns compile and/or the prefetch
loader on.

**What.** One Kaggle kernel, `piyushsar/openjev-prism-speedcheck` (`PROFILE=speedcheck DDP=1`,
`tools/speedcheck.py`). It runs 3 arms one after the other. Each arm is a fresh `train_prism.py`
run with the `full_sft` settings: DDP 2xT4, mb 8 x accum 4, max_state 2048, packing off, length
grouping on, fp16, ple_cpu 1, grad ckpt on. Each does 60 SFT steps on the real train data, one
eval at step 60 (160 val records) and no periodic saves.

| arm | torch_compile | loader |
|---|---|---|
| A | off | inline (today) |
| B | default | inline |
| C | off | prefetch (new `--loader prefetch`: 1 DataLoader worker, pin_memory, prefetch 2) |

**Measured per arm.** The steady window is steps 20-59.
- Speed: median samples/s, with p10 and p90 of per-step samples/s.
- Pairing: the median per-step samples/s ratio vs A. The batch sequence is the same in every arm; the
  report checks this.
- Compile: check seconds, warm-up excess over steps 0-19, and recompiles. It also checks for
  fallbacks and graph breaks.
- GradScaler skips and peak memory.
- Loss: ce at step 60, mean ce over the last 10 steps, and val nll/acc at step 60.
- Data path: rank-0 CPU seconds per step spent in take, split, collate and the prefetch wait.
- Energy (NVML, 100 ms):
  - J per step from the GPU energy counter, J/sample, and mean and peak W per GPU.
  - Live watts in the kernel log every 10 s, also written to TensorBoard.
- Utilisation: per-GPU util from NVML, with nvidia-smi `-l 2` as a cross-check.
- Profiler: one torch.profiler window on arm A, rank 0, steps 10-14. It gives the top-15 CUDA
  kernels and the time per category (gemm, attention, elementwise, norm/reduce, memcpy, nccl).

**Decision rules.**
- Compile goes into the final run only if all of these hold:
  - B is at least 5% faster in steady state (paired median).
  - The batches are the same and the loss trend matches (|delta val nll| <= 0.03).
  - The compile cost pays back within 2,200 steps.
- The prefetch loader goes in only if C is at least 3% faster and its batches are identical: the
  same seq_len sequence and the same ce over the first steps. A CPU test already checks the first
  20 micro-batches per rank (inline vs prefetch) under 2 ranks.

**Code.**
- `tools/speedcheck.py` (new).
- `train_prism.py --loader inline|prefetch`. The default `inline` behaves exactly as before. With
  `prefetch`, resume stays exact because the main process still advances the stream every step.
- The `speedcheck` profile in `kaggle/prism/entry.py` and `build.sh`.
- Tests: `tests/test_loader_prefetch.py`.

**Expected cost.** About 1.5 h of 2xT4 time (3 model loads). Results will go to
`docs/speed/REALDATA_SPEEDCHECK.md`.

_Edited 2026-11-24: speed shown as samples/s (project rule)._
