## Reproduce

**Objective and metric.** Not a samples/s trial: a standalone attention micro-benchmark (no model load) answering whether a fused / memory-efficient attention kernel can take the Prism mask on a Kaggle T4 and how much faster it is than the current path. The metric is the speed RATIO of forward+backward throughput vs the current path (>1 = faster than current; batches of equal shape, so a ratio of time per fwd+bwd equals a ratio of samples/s); an end-to-end weighted samples/s ceiling is derived from the r7 fit (a model, not a measurement).

**Search space / trial configs.** Shapes of Gemma 4 E2B attention: 8 query heads, 1 KV head (repeated as transformers does when a mask is given), head_dim 256 on the 28 sliding layers (window 512) and head_dim 512 on the 7 global layers; batch 8; seq T in {128,256,512,1024,2048}; fp16, requires_grad; masks from a verbatim copy of `openjev.prism.layout` / `prism_mask` on synthetic Prism requests (shared state block, 1-3 questions, 2-10 options sharing a start position, length-grouped rows 0.85T-T, density 0.66-0.86). Candidates: a) SDPA math (forced), a0) SDPA default dispatch with bool and float mask, b) SDPA forced EFFICIENT float / bool, c) xformers 0.0.35 `memory_efficient_attention` with the mask as attn_bias (`--no-deps` wheel for torch 2.11 cu130), e) repo `chunked_math`. Per cell: 3 warm-up runs, median of 10 CUDA-event timings, peak MB, max abs diff of out/dq/dk/dv vs an fp32 math reference. Plus an eligibility check over fp16/bf16 x head_dim x mask type. The baseline "current" = median of the four SDPA variants that run the same mem-efficient kernel (a0 default/forced, bool/float).

**Scripts and code.** `kaggle/attn_spike/bench_attn.py` (+ `kernel-metadata.json`), commit `18681b2` (script as pushed, 2026-11-23 17:15); `6ea9046` (17:17) only changes the `report()` aggregation (median-of-4 baseline), not the measurements. These commits are inferred from the commit times and the kernel log (no source copy was kept for this kernel), not byte-verified. Doc: `docs/speed/ATTN_SPIKE.md`. HF code snapshots: `psar/openjev-code@f82fd21` paths `code/18681b2.zip`, `code/6ea9046.zip`.

**Inputs.** None beyond the script (synthetic data, no model, no dataset). Bench set hash: n/a (synthetic masks; the in-model reference is the r4 / r7 bench). No Hugging Face data.

**Commands.**
```bash
hf download psar/openjev-code code/6ea9046.zip --repo-type dataset --local-dir . && unzip -q code/6ea9046.zip -d openjev-6ea9046 && cd openjev-6ea9046
kaggle kernels push -p kaggle/attn_spike        # kernel piyushsar/openjev-attn-spike (script kernel, 1x T4, internet on, private); this report used v2
kaggle kernels output piyushsar/openjev-attn-spike -p runs/optuna/attn_spike/out
python kaggle/attn_spike/bench_attn.py --report runs/optuna/attn_spike/out/attn_spike.json     # renders the tables and the end-to-end estimate
```
propose / ingest / report: n/a (not an ask/tell round; the `openjev-spikes` rows were written by a one-off script that is not in the repo).
(`bench_attn.py` flags: `--smoke`, `--report`, `--cands`, `--json-out`; the kernel run writes `attn_spike.json`, `xf_rows.json`, and the log.)

**Kernel and hardware.** `piyushsar/openjev-attn-spike` version 2 (v1 sat in the Kaggle queue for 2 h and was replaced), Tesla T4 (sm75) x1, torch 2.11.0+cu130, CUDA 13.0, Python 3.13.16, xformers 0.0.35. Session length ~2.2 min of kernel time.

**Result table** (speed ratio of forward+backward vs "current" mem-efficient path; unit: ratio, same session; >1 faster):

| head_dim | candidate | T=128 | T=256 | T=512 | T=1024 | T=2048 |
|---|---|---|---|---|---|---|
| 256 | SDPA math (forced) | 0.78x | 0.56x | 0.63x | 0.66x | 0.68x |
| 256 | SDPA forced efficient, float mask | 0.98x | 1.03x | 1.00x | 1.00x | 0.99x |
| 256 | SDPA forced efficient, bool mask | 0.99x | 0.98x | 1.00x | 1.00x | 0.99x |
| 256 | xformers memory_efficient_attention | 0.88x | 0.54x | 0.96x | 0.95x | 0.95x |
| 256 | chunked_math (repo) | 1.05x | 1.29x | 1.16x | 1.15x | 1.03x |
| 512 | SDPA math (forced) | 0.72x | 0.68x | 0.71x | 0.75x | 0.76x |
| 512 | SDPA forced efficient, float mask | 1.05x | 0.98x | 0.99x | 1.00x | 0.99x |
| 512 | SDPA forced efficient, bool mask | 1.00x | 1.00x | 1.00x | 0.99x | 1.05x |
| 512 | xformers memory_efficient_attention | 0.87x | 0.96x | 0.98x | 1.00x | 1.12x |
| 512 | chunked_math (repo) | 1.14x | 2.36x | 1.77x | 1.80x | 1.91x |

Peak memory at T=2048 (MB): math 4544 / 4992, efficient 537 / 1009, chunked_math 604 / 756 (head_dim 256 / 512). Max abs diff vs fp32 out <= 5e-4 for the fused kernels and <= 2.1e-3 for chunked_math; grads 3.9e-3 for all (fp16 rounding). Eligibility: fp16 forced EFFICIENT runs fwd+bwd at head_dim 256 and 512 with float and bool masks; bf16 forced EFFICIENT gives exactly `RuntimeError: No available kernel. Aborting execution.` (warning: `Expected query, key and value to all be of dtype: {Half, Float}. Got Query dtype: c10::BFloat16`); fp16 forced EFFICIENT with `enable_gqa=True` + mask also fails (transformers repeats KV when a mask is given, so the real path does not hit it).

End-to-end estimate (r7 fit: attention share 2.5% -> 20% across buckets, bucket weights 2.2/16.3/55.2/19.7/6.6%; baseline = current efficient path): chunked_math on all layers +2.5% weighted samples/s, on global layers only +1.8%, xformers -0.4%, forced efficient 0%, math -4.7%.

**Study and export.** Study `openjev-spikes` trials 6-11 (rows record the T=512 ratio per candidate and head_dim, unit `ratio vs current`, not samples/s; `comparable_to_v3=False`) in `psar/openjev-optuna@d315c73`: `studies/openjev-spikes.csv`, `studies/openjev-spikes.attrs.json`, `studies/study.db`. Raw: `rounds/attn_spike/` (`out/attn_spike.json` with every cell's ms, `out/xf_rows.json`, kernel log, `issue.md`, `comment.md`).

**Verdict.** Do not integrate a new attention backend. SDPA's default dispatch already runs the cutlass mem-efficient kernel (`aten::_efficient_attention_forward/backward`, confirmed with the profiler) on every layer in fp16 with both mask types; the legacy "No available kernel" of round 1 was emulated bf16, not head_dim, GQA or the mask. xformers is the same kernel family and no faster (0.95-1.12x at T>=512). `chunked_math` is the fastest kernel in isolation (1.03-1.16x at head_dim 256, 1.77-1.91x at 512, for T>=512) but its end-to-end ceiling is ~2.5%, and in-model r4 measured parity (0.829 vs 0.830 samples/s). Keep fp16 (never bf16 on T4). Optional: one paired r7-style trial `attn_backend=chunked_math` vs `sdpa_bool` (<=2.5% ceiling); otherwise close this direction.

**Known gaps.**
- The masks are synthetic Prism structure, not real bench records; the end-to-end figure is a model built on the r7 fit's attention-share anchors (2.5% -> 20%), not a measurement.
- `bench_attn.py` source of the pushed v2 kernel is inferred (commits above); the kernel dataset / script hash was not recorded.
- No driver / host / session id recorded for this kernel; single session, medians of 10 runs per cell.
- The study rows hold only the T=512 ratios (the full grid is in `rounds/attn_spike/out/attn_spike.json`).
- Shell history was not kept; the commands above follow `kaggle/attn_spike/kernel-metadata.json` and the script's CLI.
