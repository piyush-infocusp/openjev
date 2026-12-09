## Real-data speedcheck results (2 GPUs, global batch 32, steps 20-59)

| arm | median samples/s | ratio vs A | J/sample | mean W/GPU | val nll | ce last-10 |
|---|---|---|---|---|---|---|
| A compile off | 3.01 | 1.00 | 46.9 | 63.7 | 2.0048 | 1.717 |
| B torch.compile default | 3.05 | 1.019 | 46.2 | 63.6 | 1.9895 | 1.702 |
| C prefetch loader | 2.95 | 0.995 | 47.4 | 63.7 | 2.0010 | 1.701 |

- Batches are identical across arms (120 micro-batches per rank compared).
- Rank-0 data path is about 0.07 s per step (under 1% of a ~10.6 s step); GPUs are 98% busy at only ~64 W and ~850 MHz SM clock, so the run is GPU-bound and likely throttled.
- Arm A kernel mix: gemm 25%, elementwise 19%, NCCL all-reduce 13%, attention 10%, memcpy/copy 10%.
- Compile: 1.9% faster, 108 s compile cost, 0 train recompiles. Verdict: do NOT adopt (needs >= 5%).
- Prefetch: -0.5%. Verdict: do NOT adopt (needs >= 3%).
- Caveat: 60 steps, noisy; nvidia-smi cross-check had no rows in the window (NVML used).

Details: docs/speed/REALDATA_SPEEDCHECK.md
