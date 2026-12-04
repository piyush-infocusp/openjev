## Reproduce

**Objective and metric.** Decide whether the final run (`full_sft`, 2,200 steps) should turn `torch.compile` and/or the prefetch loader on, on the REAL data (different length mix from the bench set), and measure how busy the T4s are. Metric: median steady-state samples/s over steps 20-59 of a 60-step real SFT run, DDP 2x T4, global batch 32 (bs 8 x accum 4 x 2 ranks), max_state 2048, packing off, length grouping on, fp16, ple_cpu 1, grad ckpt on. Not comparable to the v3 bench (`comparable_to_v3=False`).

**Trial configs (arms).** A = compile off, inline loader (today). B = `--torch-compile default`, inline loader. C = compile off, `--loader prefetch` (1 DataLoader worker, pin_memory, prefetch 2). Each arm is a fresh `train_prism.py` run with the `full_sft` settings via `tools/speedcheck.py` (arms.json holds the exact worker command), 60 SFT steps, one eval at step 60 (160 val records), no periodic saves; the batch sequence is the same in every arm. Decision rules: compile only if B >= 5% faster (paired median), batches identical, |delta val nll| <= 0.03, compile cost pays back within 2,200 steps; prefetch only if C >= 3% faster with identical batches. One torch.profiler window on arm A (rank 0, steps 10-14), NVML 100 ms energy/utilisation sampling.

**Scripts and code.** Commit `54bc0e1`; paths `tools/speedcheck.py`, `train_prism.py` (`--loader inline|prefetch`), `openjev/` (prefetch loader), `kaggle/prism/{entry.py,build.sh}` (profile `speedcheck`), `tests/test_loader_prefetch.py`. The shipped kernel python sources are byte-identical to this commit (also `69b22b5`). Doc `docs/speed/REALDATA_SPEEDCHECK.md`. HF code snapshot: `psar/openjev-code@f82fd21` path `code/54bc0e1.zip`.

**Inputs.** Real data-v1 `train` / `val` globs (not the bench set; bench hash n/a). The batch fingerprint is recorded in the results (same_batches = true across arms, 120 micro-batches per rank compared; ce on the first 5 steps differs <= 0.0035 for B).
- Training data: data-v1 (Kaggle dataset `piyushsar/openjev-prism-data`, files `*.train.jsonl`). The 8 train files are byte-identical to `psar/openjev-data-v1@c7fbec5` (sha256 prefixes: banking77 `a422451e0783`, clinc150 `b87ff45051a0`, diplomacy_deception `804053e8cc29`, helpsteer3 `cdae2173463d`, lichess_puzzles `008eeb1e6a4a`, pokerbench `700deac10f16`, prm800k `ca81cacbd9b0`, support_tickets `d54794384d70`). Base model `google/gemma-4-E2B-it@4adf157` (card last modified 2026-11-03, before every round).
- Frozen, gitignored inputs (record ids only): `psar/openjev-optuna@d315c73` `inputs/` = `bench_lengths.json`, `val_set.json`, `trial_stream.json`, `packed_layout.json`, `stage_streams.json`. Copy them to `runs/optuna/` (stage_streams to `runs/length/`) before `build.sh` (it zips them into the kernel dataset).

**Commands.**
```bash
hf download psar/openjev-code code/54bc0e1.zip --repo-type dataset --local-dir . && unzip -q code/54bc0e1.zip -d openjev-54bc0e1 && cd openjev-54bc0e1
hf download psar/openjev-data-v1 --repo-type dataset --revision c7fbec5 --local-dir data
PROFILE=speedcheck DDP=1 BUILD_OUT=build/kaggle_speedcheck ./kaggle/prism/build.sh     # kernel openjev-prism-speedcheck; bakes tools/speedcheck.py and train_prism.py into entry.py
SKIP_DATASET=1 BUILD_OUT=build/kaggle_speedcheck ./kaggle/prism/push.sh                # (dataset openjev/ must match; else drop SKIP_DATASET)
kaggle kernels push -p build/kaggle_speedcheck/train
kaggle kernels output piyushsar/openjev-prism-speedcheck -p runs/speedcheck/out
# in the kernel: python tools/speedcheck.py run --out out/speedcheck --nproc 2 --steps 60 --window 20,60 --arms A,B,C --profile 10,5 --arm-minutes 50 -- <common train_prism flags> <full_sft flags>
python tools/speedcheck.py report --out runs/speedcheck/out/out/speedcheck
```
propose / ingest / report: n/a (not an ask/tell round; the `openjev-realdata` rows were written by a one-off script that is not in the repo; the report step is `tools/speedcheck.py report`).

**Kernel and hardware.** `piyushsar/openjev-prism-speedcheck` (version number not recorded), 2x Tesla T4 (DDP), torch 2.11.0+cu130, kernel time 4237 s, all three arms rc=0. GPUs power/thermally throttled: mean ~64 W with SM clocks of 740-900 MHz, NVML utilisation 98%. Driver / host not recorded.

**Result table** (samples/s, steady window steps 20-59, one session; ratios within the session):

| metric | A (compile off, inline) | B (compile default) | C (prefetch) |
|---|---|---|---|
| median samples/s | 3.01 | 3.05 | 2.95 |
| p10 / p90 samples/s | 1.89 / 4.73 | 1.85 / 4.91 | 1.79 / 4.80 |
| ratio vs A (paired median) | 1.000x | 1.019x | 0.995x |
| compile check (s) | - | 86.7 (cost 107.9 incl. warm-up) | - |
| recompiles (train / incl. final eval) | - | 0 / 7 | - |
| GradScaler skips (all / window) | 6 / 2 | 5 / 1 | 4 / 0 |
| peak mem GB (r0 / r1) | 9.09 / 9.25 | 9.09 / 9.24 | 9.09 / 9.25 |
| ce @ step 60; mean last 10 | 1.8537; 1.7167 | 1.8411; 1.7022 | 1.8484; 1.7005 |
| val nll / acc | 2.0048 / 0.3927 | 1.9895 / 0.4338 | 2.0010 / 0.3927 |
| rank-0 CPU data path (CPU seconds per step, a duration, not a speed) | 0.073 | 0.077 | 0.019 |
| J/sample (both GPUs) | 46.88 | 46.15 | 47.35 |

Arm A GPU time split (share of kernel time over the profiled window): gemm 25.3%, other 21.5% (DDP.forward wrapper), elementwise 19.3%, nccl 13.3%, attention 9.7%, memcpy/copy 9.6%, norm/reduce/softmax 1.2%. Smoke pre-flights recorded in the same study (DDP=1 profile smoke, 30 SFT / 10 RL steps; samples/s from the median s/step; the RL numbers include exact-PG overhead):

| study row | run | stage | samples/s | note |
|---|---|---|---|---|
| 3 | smoke1 | sft | 2.955 | smoke #1 predates the PLE fix (no ple_rows check) |
| 4 | smoke1 | rl | 2.460 | smoke #1 predates the PLE fix (no ple_rows check) |
| 5 | smoke2 | sft | 2.880 | after template-PLE save/restore fix |
| 6 | smoke2 | rl | 2.437 | after template-PLE save/restore fix |

**Study and export.** Study `openjev-realdata` (7 rows: arms A-C + smoke pre-flights) in `psar/openjev-optuna@d315c73`: `studies/openjev-realdata.csv`, `studies/openjev-realdata.attrs.json`, `studies/study.db`. Raw: `rounds/speedcheck/` (`out/out/speedcheck/{arms.json,summary.json,summary.md,nvidia_smi.csv}`, per-arm logs/metrics, kernel log; weights and the 33 MB profile trace are omitted), `rounds/realdata_smoke/{smoke1,smoke2}_summary.md`.

**Verdict.** torch.compile (B): ADOPT = NO. +1.9% < 5% threshold; batches identical (pass), val nll gap -0.0153 (pass), compile cost 107.9 s (net saving over 2,200 steps only ~3.5 min), fails the 5% speed criterion. Prefetch loader (C): ADOPT = NO. -0.5% < 3%; the data path is under 1% of the step time. The run is GPU-bound (98% util), not input-bound. Final-run setup stays DDP 2x T4, compile off, inline loader, packing off + length grouping.

**Known gaps.**
- 60 steps with high step variance (p10-p90 spans 1.9 to 4.7 samples/s), so +-2% differences are within noise; one session, one repeat per arm.
- The nvidia-smi sampler produced no rows in the steady window, so the cross-check against NVML could not be done (NVML 100 ms samples, n=4712 per GPU, are the only source; energy from the NVML counter).
- Arm A paid a one-off cold-start penalty (warm-up excess 219 s vs ~21 s for B and C), outside the steady window.
- Smoke #1 predates the PLE fix (no `ple_rows` check); the smoke kernels' raw outputs (1.6 GB) are not exported, only their summaries.
- Kernel version / dataset version, driver and host were not recorded. Shell history was not kept; commands follow `kaggle/prism/build.sh` / `push.sh` and `kaggle/prism/entry.py`.
