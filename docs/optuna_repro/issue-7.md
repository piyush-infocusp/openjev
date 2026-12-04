## Reproduce

**Objective and metric.** The T4 has int8 tensor cores. Can int8 GEMMs run in training on sm75 for the frozen base linears of the LoRA model (each of the 205 LoRA-target decoder linears needs Y = X W^T forward, run twice because grad ckpt recomputes, and dX = dY W backward, no dW), do they speed up our step, and what do they cost in accuracy? Metrics: Part 1 = count-weighted speed ratio vs fp16 over the 205 linears (2 fwd + 1 dX) per tokens-per-micro-batch M (unit: ratio, same session); Part 2 = samples/s of the real E2B step on the <=512 bucket. Gate for Part 2: any path >= 1.2x on the count-weighted step at the dominant M.

**Trial configs.** Part 1 (kernel v1, no model load): random fp16 weights at the exact E2B shapes (205 linears, counted with `openjev.prism.quant_targets` on the HF config: q 2048x1536 x28 / 4096x1536 x7, k/v 256x1536 x24 / 512x1536 x6, o 1536x2048 x28 / 1536x4096 x7, gate/up 6144x1536 x30 / 12288x1536 x40 (kv-shared layers), down 1536x6144 x15 / 1536x12288 x20); M in {1024, 2048, 4096, 8192, 16384}; forward and dX timed separately (CUDA events, median of 10); error vs fp32 on Gaussian X and on X with 0.5% outlier channels at 30x. Candidates: a) fp16 `F.linear` (re-timed at the end of each shape to check drift), b) `torch._int_mm` with per-row dynamic scales (eager, per-tensor, `torch.compile`, inductor `force_fuse_int_mm_with_mul`, GEMM-only), c) torchao 0.18 int8 mixed-precision training and int8 dynamic-activation + int8-weight, d) bitsandbytes `Linear8bitLt` 0.50.2 (threshold 6.0 = our `quant=int8`, and 0). Part 2 (kernel v2, real model): int8 on the 105 frozen MLP base linears toggled in place on the same weights (`Int8ToggleLinear`, `kaggle/int8_spike/int8_model.py`), <=512 bucket (32 records, sha `48758bf206de5268`), mb 8 x 4, fp16 + GradScaler, grad ckpt, `ple_cpu=1`, LoRA r16 unchanged, 1 warm-up + 3 timed steps x 2 reps, arms fp16 / compiled / fused.

**Scripts and code.** Commit `e38dfc6`; paths `kaggle/int8_spike/{bench_int8.py,int8_model.py,part2_entry.py,build_part2.sh,kernel-metadata.json}`, `train_prism.py`, `bench_trials.py`. Doc `docs/speed/INT8_SPIKE.md`. The commit is taken from the spike's commit; the shipped source was not kept for these kernels, so it is not byte-verified. HF code snapshot: `psar/openjev-code@f82fd21` path `code/e38dfc6.zip`.
- Training data: data-v1 (Kaggle dataset `piyushsar/openjev-prism-data`, files `*.train.jsonl`). The 8 train files are byte-identical to `psar/openjev-data-v1@c7fbec5` (sha256 prefixes: banking77 `a422451e0783`, clinc150 `b87ff45051a0`, diplomacy_deception `804053e8cc29`, helpsteer3 `cdae2173463d`, lichess_puzzles `008eeb1e6a4a`, pokerbench `700deac10f16`, prm800k `ca81cacbd9b0`, support_tickets `d54794384d70`). Base model `google/gemma-4-E2B-it@4adf157` (card last modified 2026-11-03, before every round).
- Frozen, gitignored inputs (record ids only): `psar/openjev-optuna@d315c73` `inputs/` = `bench_lengths.json`, `val_set.json`, `trial_stream.json`, `packed_layout.json`, `stage_streams.json`. Copy them to `runs/optuna/` (stage_streams to `runs/length/`) before `build.sh` (it zips them into the kernel dataset).
Part 2 bench set hash: `48758bf206de5268` (<=512 bucket only).

**Commands.**
```bash
hf download psar/openjev-code code/e38dfc6.zip --repo-type dataset --local-dir . && unzip -q code/e38dfc6.zip -d openjev-e38dfc6 && cd openjev-e38dfc6
# Part 1 (v1): standalone script kernel
kaggle kernels push -p kaggle/int8_spike                 # piyushsar/openjev-int8-spike, code_file bench_int8.py, 1x T4
kaggle kernels output piyushsar/openjev-int8-spike -p runs/optuna/int8_spike/out
python kaggle/int8_spike/bench_int8.py --report runs/optuna/int8_spike/out/int8_spike.json
# Part 2 (v2): same kernel id, in-model run
hf download psar/openjev-optuna --repo-type dataset --include 'inputs/bench_lengths.json' --local-dir /tmp/oj
mkdir -p runs/optuna && cp /tmp/oj/inputs/bench_lengths.json runs/optuna/
bash kaggle/int8_spike/build_part2.sh                    # stages build/int8_spike (code + bench_lengths.json baked as base64 zip)
kaggle kernels push -p build/int8_spike
kaggle kernels output piyushsar/openjev-int8-spike -p runs/optuna/int8_spike/out_v2
```
propose / ingest / report: n/a (not an ask/tell round; the `openjev-spikes` rows were written by a one-off script that is not in the repo).

**Kernel and hardware.** `piyushsar/openjev-int8-spike` versions 1 (micro-bench) and 2 (real model); 1x Tesla T4 (sm75), NVIDIA driver 580.178.04 (v2 log), torch 2.11.0+cu130, CUDA 13.0, Triton 3.6.0, Python 3.13.16. In-kernel time: v1 271 s, v2 832 s.

**Result tables** (speed ratio vs fp16 for the count-weighted step, 2 fwd + 1 dX over the 205 linears, same session; >1 faster):

| M (tokens/micro-batch) | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| `_int_mm` GEMM only (ceiling) | 1.17 | 1.64 | 1.58 | 1.69 | 1.83 |
| int8 eager quantize/dequant | 0.28 | 0.45 | 0.54 | 0.61 | 0.68 |
| int8 + torch.compile | 0.78 | 1.26 | 1.33 | 1.38 | 1.52 |
| int8 MLP only (what v2 ran; bucket M ~ 3856) | 1.00 | 1.31 | 1.35 | 1.35 | 1.48 |
| bnb Linear8bitLt th 6.0 | 0.83 | 0.78 | 0.90 | 0.98 | 1.03 |

Part 2 (real E2B, <=512 bucket, 1x T4, samples/s per arm and rep; same kernel session):

| arm | rep | samples/s | peak GB | skipped steps |
|---|---|---|---|---|
| fp16 | 0 | 1.795 | 9.13 | 2 |
| compiled | 0 | 1.729 | 8.95 | 3 |
| fused | 0 | 1.730 | 8.95 | 3 |
| fp16 | 1 | 1.645 | 9.13 | 2 |
| compiled | 1 | 1.731 | 8.95 | 3 |
| fused | 1 | 1.717 | 9.13 | 2 |

Means: fp16 1.720, int8 1.727 samples/s (+0.4%: not detectable within the +-5% rep-to-rep noise; the micro-bench estimate was +7.8%). Probe loss on the same weights 2.2301 -> 2.2440 (+0.6%), first-step train loss 2.067 -> 2.114 (+2.3%); the int8 copies add 2.9 GB. Real-activation Y error per MLP GEMM 2.2-3.7% median, 8.4% max (down_proj inputs have outlier channels, absmax / median ~50, up to 322). Correctness: on the tiny Gemma 4 + PEFT LoRA with grad ckpt (CPU) the int8 path equals a float fake-quant reference exactly, compiled equals eager.

Library paths on sm75: torchao 0.18 int8 mixed-precision training (tensor-subclass path): int8 NOT engaged (output bit-identical to fp16, `F.linear` override not hit on torch 2.11); `module_swap=True`: Triton fails with `'arith.extf' op operand #0 must be floating-point-like, but got 'tensor<128x64xi8,...>'` -> `PassManager::run failed`; int8 dyn-act + int8-weight: forward only (no dX); bnb `Linear8bitLt` 0.8-1.1x (its backward dequantizes to fp16). `torch._int_mm` needs mat2 as a column-major `.t()` view (a contiguous mat2 is 3.2x slower).

**Study and export.** Study `openjev-spikes` trials 3-5 (unit samples/s, mean of 2 reps, `comparable_to_v3=False`) in `psar/openjev-optuna@d315c73`: `studies/openjev-spikes.csv`, `studies/openjev-spikes.attrs.json`, `studies/study.db`. Raw: `rounds/int8_spike/` (`out/int8_spike.json`, `bnb_rows.json`, `torchao_rows.json`, `out_v2/int8_model.json`, kernel logs, `issue.md`, `comment.md`).

**Verdict.** Reject for now; no `matmul_precision` Optuna dim; keep fp16. Raw int8 GEMMs are 1.6-1.8x faster than fp16 at M >= 2048, but eager quantize/dequant makes it 0.3-0.7x, and with torch.compile fused quantization it is 1.26-1.52x (gain all in the MLP); the real model shows no gain within noise. Reopen only if (1) an alternating-order, profiled paired run shows >= 5% in-model gain (first check whether inductor's `dynamic=True` graph re-lays the int8 weight out contiguous), (2) an outlier-aware variant (down_proj in fp16 or SmoothQuant-style) brings the real-activation error near 1%, (3) the 150-step quality check (val ECE/Brier/acc within +-2 SE of fp16) passes.

**Known gaps.**
- The cause of the gap between the micro-bench estimate (+8-10% end to end) and the in-model result (+0.4% +- ~5%) was not isolated (candidates listed in `docs/speed/INT8_SPIKE.md`: sustained-load clocks under the 70 W cap, dynamic-shape compiled kernels, per-call dynamic scales).
- "compiled" and "fused" are effectively one int8 arm in the model (identical losses; the fused probe took 2.7 s vs 8.5 s compiled, i.e. a cache hit).
- Only the 105 MLP linears and only the <=512 bucket were run in-model; no 150-step quality run (probe loss is not a calibration test).
- Kernel dataset/script version hashes were not recorded; the rows in the study were written by a one-off script not in the repo.
- Shell history was not kept; commands follow `kaggle/int8_spike/{kernel-metadata.json,build_part2.sh}`.
