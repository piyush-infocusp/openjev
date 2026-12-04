## Reproduce

**Objective and metric.** Does Unsloth make our Prism training step faster on a Kaggle T4 (fp16, sm75), and can it keep the Prism model exactly (Gemma 4 E2B text decoder, PLE, the `{full_attention, sliding_attention}` mask dict with shared option start positions, flag head, template tokens, LoRA r16 / alpha32 on q/k/v/o/gate/up/down)? Metric: samples/s of one fwd+bwd step (32 samples = 4 micro-batches of 8, GradScaler, no optimizer step), median of 3 timed passes, 1 warm-up pass, plus flag-logit parity at LoRA init.

**Trial configs (arms).** a) `base`: our path (`train_prism.build`: fp16, ple_cpu, LoRA, HF grad ckpt, sdpa). b) `unsloth16`: `FastModel.from_pretrained(google/gemma-4-E2B-it, text_only=True, dtype=fp16)` + `FastModel.get_peft_model` (same targets/rank, `use_gradient_checkpointing="unsloth"`) wrapped in `PrismOpenJev`. c) `unsloth4`: the same with `load_in_4bit=True` (memory only). Per arm two modes: `causal_nopad` (rows cut to the shortest row, no mask, so Unsloth's fast causal path can engage) and `prism` (real step: mask dict + Prism position ids + `sft_loss`). Attribution runs: Unsloth without autocast, Unsloth with HF grad ckpt. Each arm runs in its own process (`import unsloth` patches transformers globally). Environment: unsloth 2026.11.9 / unsloth_zoo 2026.11.9 installed with `--no-deps` under a constraints file (numpy 2.1.3, torch/torchaudio/torchvision +cu130, transformers 5.17.0, triton 3.6.0), so Kaggle's torch is kept and transformers is DOWNGRADED from 5.20.2 to 5.17.0.

**Scripts and code.** Commit `d5fad21`; paths `kaggle/unsloth_spike/{bench_unsloth.py,entry.py,build.sh}`, `train_prism.py`, `bench_trials.py`, `openjev/`. The python sources in the shipped kernel zip are byte-identical to this commit. Doc: `docs/speed/UNSLOTH_SPIKE.md`. HF code snapshot: `psar/openjev-code@f82fd21` path `code/d5fad21.zip`.

**Inputs.** Micro-batches = the first 32 records of the <=512 bucket of the fixed bench set: `bench_lengths.json` sha `48758bf206de5268` (`psar/openjev-optuna@d315c73` `inputs/bench_lengths.json`); token batches identical across arms (`ids_sha db85262cb1d7d707`, `same_ids_as_base true`).
- Training data: data-v1 (Kaggle dataset `piyushsar/openjev-prism-data`, files `*.train.jsonl`). The 8 train files are byte-identical to `psar/openjev-data-v1@c7fbec5` (sha256 prefixes: banking77 `a422451e0783`, clinc150 `b87ff45051a0`, diplomacy_deception `804053e8cc29`, helpsteer3 `cdae2173463d`, lichess_puzzles `008eeb1e6a4a`, pokerbench `700deac10f16`, prm800k `ca81cacbd9b0`, support_tickets `d54794384d70`). Base model `google/gemma-4-E2B-it@4adf157` (card last modified 2026-11-03, before every round).
- Frozen, gitignored inputs (record ids only): `psar/openjev-optuna@d315c73` `inputs/` = `bench_lengths.json`, `val_set.json`, `trial_stream.json`, `packed_layout.json`, `stage_streams.json`. Copy them to `runs/optuna/` (stage_streams to `runs/length/`) before `build.sh` (it zips them into the kernel dataset).

**Commands.**
```bash
hf download psar/openjev-code code/d5fad21.zip --repo-type dataset --local-dir . && unzip -q code/d5fad21.zip -d openjev-d5fad21 && cd openjev-d5fad21
mkdir -p runs/optuna && hf download psar/openjev-optuna --repo-type dataset --include 'inputs/bench_lengths.json' --local-dir /tmp/oj && cp /tmp/oj/inputs/bench_lengths.json runs/optuna/
bash kaggle/unsloth_spike/build.sh                      # stages build/unsloth_spike (code + bench_lengths.json baked into entry.py as a base64 zip)
kaggle kernels push -p build/unsloth_spike              # kernel piyushsar/openjev-unsloth-spike (dataset_sources piyushsar/openjev-prism-data)
kaggle kernels output piyushsar/openjev-unsloth-spike -p runs/optuna/unsloth_spike/out
# inside the kernel, per stage: python bench_unsloth.py --stage {base|unsloth16|unsloth4|...} --data <data>
```
propose / ingest / report: n/a (not an ask/tell round; the `openjev-spikes` rows were written by a one-off script that is not in the repo).

**Kernel and hardware.** `piyushsar/openjev-unsloth-spike` (script kernel, kernel version number not recorded in the repo), 1x Tesla T4 (single GPU), NVIDIA driver 580.178.04 (the only session whose driver was recorded), torch 2.11.0+cu130, triton 3.6.0, transformers 5.17.0, peft 0.21.2; kernel time ~1117 s, all stages rc=0. Load: baseline 4.34 GB resident (257.7 s incl. download), Unsloth 16-bit 8.63 GB at load then 4.345 GB after PEFT/PLE offload, 4-bit 6.68 then 2.395 GB.

**Result table** (samples/s, one 32-sample step, same session, medians of 3; baseline is the same session's HF arm on transformers 5.17.0):

| variant | causal_nopad samples/s | Prism samples/s | Prism peak GB | Prism vs baseline |
|---|---|---|---|---|
| baseline (HF, fp16, ple_cpu) | 2.892 | 1.707 | 6.044 | 1.000x |
| Unsloth 16-bit | 3.474 | 2.094 | 6.213 | 1.226x |
| Unsloth 4-bit | 3.137 | 2.054 | 4.264 | 1.203x |

Attribution (Unsloth 16-bit, Prism samples/s): default (autocast, unsloth ckpt) 2.094; no autocast 2.009 (0.959x; 4-bit 1.982, 0.965x); HF grad ckpt instead of unsloth ckpt 2.152 (1.028x, same peak 6.213 GB). Parity of flag logits at LoRA init (B=0), batch 0, 139 flags (reference std 1.265): Unsloth 16-bit max abs 0.1660, mean abs 0.0661, rel L2 0.0270, argmax agree 10/11, loss 2.06382 vs ref 2.06484; Unsloth 4-bit max abs 1.2441, rel L2 0.1811, argmax 8/11, loss 2.23147. All outputs finite. Weighted end-to-end estimate (NOT measured: the 1.226x ratio applied uniformly to the r7 buckets): 1.36 -> 1.67 weighted samples/s.

**Study and export.** Study `openjev-spikes` trials 0-2 (unit samples/s on the <=512 bucket, 1x T4, `comparable_to_v3=False`) in `psar/openjev-optuna@d315c73`: `studies/openjev-spikes.csv`, `studies/openjev-spikes.attrs.json`, `studies/study.db`. Raw: `rounds/unsloth_spike/` (`out/unsloth_{base,16bit,4bit}.json`, `unsloth_env.json`, kernel log, `issue.md`, `comment.md`; the Prism head `unsloth_head.pt`).

**Verdict.** PARTIAL (do not integrate yet): +22.6% samples/s on the dominant <=512 bucket with real Prism masks, same trainable params, torch unchanged. Against: forces transformers 5.20.2 -> 5.17.0, not numerically identical (rel L2 2.7%, 1/11 argmax flips), per-shape compile warm-up ~20-50 s, 4-bit unusable for fidelity, Unsloth's own kernels/checkpointing add nothing, and in-repo per-layer compile (OJ-079, #3) gave only +1.4%. Follow-up: round 10 (#9) measured all 5 buckets under DDP plus a 150-step loss check.

**Known gaps.**
- Only the <=512 bucket (first 32 records) was measured; the 1024/2048 buckets (26% of samples) are an extrapolation.
- The Kaggle kernel version number and dataset version of this spike were not recorded; the study rows were written by a one-off script that is not in the repo.
- Gradient check with autocast reported `grads_finite false` for all stages at scale 65536 (first-step overflow, baseline identical); without autocast Unsloth reports `grads_finite true`.
- Non-fatal verbatim warnings (run rc=0): `Unsloth: Skipped SiglipEncoderLayer.forward`, `Failed to patch Gemma4Unified forced-float32 patches` (unified multimodal class, not used), `triton_kernels is not installed`, `Skipped Inductor config.cuda.compile_opt_level = -O1`.
- Shell history was not kept; commands follow `kaggle/unsloth_spike/build.sh`. Only this session's driver was recorded.
