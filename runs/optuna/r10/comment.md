## Optuna round 10 results (kernels piyushsar/openjev-prism-optuna v13, piyushsar/openjev-prism-validate v1)

Bench set 48758bf2, DDP 2xT4, mb 8, global batch 32, fp16, same session, transformers 5.17.0.

| # | backend_impl | samples/s | vs hf | peak GB |
|---|---|---|---|---|
| 12 | hf | 2.571 | 1.000x | 8.9 |
| 13 | unsloth | 2.820 | 1.097x (+9.7%) | up to 11.2 |

r9 hf on transformers 5.20.2: 2.608 samples/s.

**150-step paired loss check (val n=549, acc ±2 SE 0.0426):**
- unsloth: acc 0.4772, nll 1.5907, ece 0.0548, train loss 2.088 -> 1.644
- hf: acc 0.4772, nll 1.6034, ece 0.0708, train loss 2.126 -> 1.655
- unsloth adapter reloaded on hf: acc 0.4791, nll 1.5896, ece 0.0506 (matches in-process val, so the adapter loads correctly)

Quality is within ±2 SE and the reload check matches. Speed is +9.7%, just under the 10% bar, with +2.3 GB peak memory and a transformers <= 5.17.0 requirement. Recommendation: keep unsloth opt-in, not default. Only first/last train loss were recorded, both fall.

Details: runs/optuna/r10/results.md.
