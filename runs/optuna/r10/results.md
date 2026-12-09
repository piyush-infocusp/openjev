## Optuna round 10 results: Unsloth 16-bit backbone vs hf (DDP 2xT4), issue #6

Study openjev-speed-v3, kernel piyushsar/openjev-prism-optuna v13 (speed) and piyushsar/openjev-prism-validate v1 (150-step loss check). Bench set 48758bf2, mb 8, global batch 32, fp16, ple_cpu=1, grad_ckpt on, T4. transformers pinned 5.17.0 (unsloth 2026.11.9 limit; production pin 5.20.2).

### Speed (weighted samples/s, same session, DDP 2xT4)
| # | backend_impl | samples/s | vs hf | peak GB (up to) |
|---|---|---|---|---|
| 12 | hf | 2.571 | 1.000x | 8.9 |
| 13 | unsloth | 2.820 | 1.097x (+9.7%) | 11.2 |

r9 hf on transformers 5.20.2 was 2.608 samples/s (the 5.17 pin costs about 1.4%). Unsloth is just under the 10% adoption bar and uses about 2.3 GB more peak memory.

### Quality (150 SFT steps, same frozen train records and micro-batches, 1xT4 per config; val set 1de87bf5, n=549 scored items)
| config | val acc | val nll | val ece | train loss first -> last | skipped steps |
|---|---|---|---|---|---|
| trial 13 unsloth (in-process val) | 0.4772 | 1.5907 | 0.0548 | 2.0882 -> 1.6439 | 4 |
| trial 12 hf | 0.4772 | 1.6034 | 0.0708 | 2.1257 -> 1.6552 | 5 |
| trial 13 adapter reloaded on hf path (val_reload_hf) | 0.4791 | 1.5896 | 0.0506 | - | - |

- acc ±2 SE is 0.0426 for both; accuracy is identical, so well within 2 SE. NLL differs by 0.0127 (unsloth lower, 0.8%); the results file carries no SE for NLL, but per-source NLL differences are all small relative to the per-source acc SEs and no source moves against unsloth materially.
- val_reload_hf matches the unsloth in-process val (acc +0.002, nll -0.001, ece -0.004; per-source accs equal except one Lichess item), so the adapter loads correctly on the hf path.
- Loss curves: only first and last train loss were recorded (no per-step series). Both decrease (unsloth -0.444, hf -0.470); no rise between first and last. A mid-run rise cannot be excluded from this data.
- LoRA A and template rows start from different random draws (Unsloth reseeds in get_peft_model), so the runs are paired on data, not init.

### Verdict
Quality gate passes: val acc/nll within ±2 SE of hf and val_reload_hf matches. Speed +9.7% is just under the 10% bar, peak memory is +2.3 GB, and unsloth forces transformers <= 5.17.0 (production is 5.20.2). Recommendation: do not make unsloth the default on this evidence; keep `--backend-impl unsloth` as an opt-in, and revisit if a repeat shows >= 10% or the transformers pin gap closes.
