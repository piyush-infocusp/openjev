# Real-data speedcheck (Kaggle piyushsar/openjev-prism-speedcheck)

Setup: Gemma-4-E2B-it, 2 GPUs (Turing, DDP), global batch 32 (bs 8 x accum 4 x 2 ranks), 60 steps, steady window = steps 20-59, grad-ckpt, ple-cpu, length grouping on. All three arms exited rc=0 (no errors, no traceback).
Arms: A = compile off, inline loader. B = torch.compile default, inline loader. C = compile off, prefetch loader.
All speeds are samples/s (= 32 / s_per_step). p10/p90 are the slow/fast tails of the per-step distribution (p10 = slowest 10% steps).

## Throughput

| metric | A | B | C |
|---|---|---|---|
| median samples/s | 3.01 | 3.05 | 2.95 |
| p10 samples/s | 1.89 | 1.85 | 1.79 |
| p90 samples/s | 4.73 | 4.91 | 4.80 |
| ratio vs A (paired median) | 1.00 | 1.019 | 0.995 |
| compile check s | - | 86.7 (cost 107.9 s incl. warm-up) | - |
| recompiles (train / incl. final eval) | - | 0 / 7 | - |
| GradScaler skips (all / window) | 6 / 2 | 5 / 1 | 4 / 0 |
| peak mem alloc GB (r0/r1) | 9.09 / 9.25 | 9.09 / 9.24 | 9.09 / 9.25 |
| ce @ step 60 | 1.8537 | 1.8411 | 1.8484 |
| ce mean last 10 | 1.7167 | 1.7022 | 1.7005 |
| val nll / acc | 2.0048 / 0.3927 | 1.9895 / 0.4338 | 2.0010 / 0.3927 |

Note: A's warm-up excess (steps 0-19) was 219 s vs about 21 s for B and C, so A paid a one-off cold-start penalty; it does not affect the steady window.

## Rank-0 CPU data path (s per step)

| arm | take | split | collate | prefetch wait | total |
|---|---|---|---|---|---|
| A | 0.0161 | 0.0004 | 0.0568 | 0 | 0.073 |
| B | 0.0174 | 0.0004 | 0.0591 | 0 | 0.077 |
| C | 0.0165 | 0.0004 | 0 (in worker) | 0.0017 | 0.019 |

Data path is about 0.7% of a ~10.6 s step in A, so a prefetch loader cannot help materially.

## Energy

| metric | A | B | C |
|---|---|---|---|
| J/sample (both GPUs) | 46.88 | 46.15 | 47.35 |
| J/step | 1500.1 | 1476.9 | 1515.2 |
| mean W gpu0 / gpu1 | 63.9 / 63.5 | 63.9 / 63.3 | 64.0 / 63.3 |
| peak W gpu0 / gpu1 | 102.3 / 104.5 | 121.3 / 123.7 | 98.9 / 100.5 |
| mean SM clock MHz gpu0 / gpu1 | 901 / 857 | 849 / 878 | 855 / 900 |
| NVML util mean % | 98.1 / 98.1 | 97.7 / 98.0 | 97.7 / 98.0 |

Low mean power (~64 W) with SM clocks of 740-900 MHz suggests the GPUs are power- or thermally throttled; the work is GPU-bound (98% util), not input-bound.

nvidia-smi cross-check: the nvidia_smi.csv sampler produced no rows inside the steady window for any arm, so the cross-check could not be done. NVML 100 ms samples (n=4712 per GPU in arm A) are the only source; energy came from the NVML energy counter.

## Batch fingerprints

B vs A and C vs A: same seq-len sequence, 40 paired steps, 120 micro-batches per rank compared, batches identical across arms (same_batches = true).
ce on first 5 steps: max abs diff 0.0035 (B), 0.0 (C).

## Arm A top-15 CUDA kernels (54,596 ms over window)

Categories: gemm 25.3%, other 21.5% (DDP.forward wrapper), elementwise 19.3%, nccl 13.3%, attention 9.7%, memcpy/copy 9.6%, norm/reduce/softmax 1.2%.

| % | ms | count | category | kernel |
|---|---|---|---|---|
| 21.0 | 11487.6 | 10 | other | DistributedDataParallel.forward (wrapper range) |
| 8.8 | 4790.7 | 2124 | gemm | turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_tn |
| 6.7 | 3635.5 | 31 | nccl | ncclDevKernel_AllReduce_f32_RING |
| 6.7 | 3635.5 | 31 | nccl | nccl:all_reduce (duplicate of the above) |
| 6.6 | 3592.8 | 1981 | gemm | turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn |
| 6.4 | 3485.6 | 350 | attention | fmha_cutlassB_f16_aligned_128x64 (mem-efficient attn backward) |
| 5.7 | 3104.8 | 2432 | gemm | turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_tn |
| 5.1 | 2776.5 | 22230 | memcpy/copy | direct_copy_kernel_cuda |
| 4.3 | 2349.5 | 12825 | elementwise | CUDAFunctor_add<Half> |
| 3.7 | 2014.8 | 14050 | elementwise | elementwise_kernel<128,2> (nocast) |
| 3.6 | 1972.4 | 21805 | memcpy/copy | float16_copy_kernel_cuda |
| 3.4 | 1832.4 | 700 | attention | fmha_cutlassF_f16_aligned_32x128 (mem-efficient attn forward) |
| 2.1 | 1167.7 | 6190 | elementwise | AUnaryFunctor<Half> |
| 1.8 | 989.9 | 7280 | elementwise | BinaryFunctor<float> |
| 1.6 | 882.5 | 2650 | elementwise | BinaryFunctor<Half> |

The DDP.forward row and the nccl duplicate inflate the percentages; real GPU compute is gemm + attention + elementwise/copy, with NCCL all-reduce about 6.7% of kernel time.

## Verdicts

- torch.compile (B): ADOPT = NO. Speedup 1.9% (< 5% threshold). Batches identical (pass); val nll gap -0.0153 (|gap| <= 0.03, pass); compile cost 107.9 s, net saving over 2,200 steps only 3.5 min (pays back, marginally); fails on the 5% speed criterion.
- Prefetch loader (C): ADOPT = NO. Speedup -0.5% (< 3% threshold). Batches identical (pass). Data path is under 1% of step time.

Caveat: 60 steps with high step variance (p10 to p90 spans 1.9 to 4.7 samples/s), so +/-2% differences are within noise.
