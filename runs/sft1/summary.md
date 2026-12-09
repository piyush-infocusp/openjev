# SFT session 1 (piyushsar/openjev-prism-sft)

Gemma-4-E2B-it, Unsloth 16-bit, DDP 2xT4, 2,200 steps, global batch 32 samples, lr 1e-4 (heads 1e-3). Val: 1,097 samples (eval-max 800 per eval cap).

- Total wall time: 27,800 s (7.7 h; train loop ~27,200 s). Median step time 11.03 s => **2.90 samples/s** (32 / 11.03); per-200-step windows 2.69-2.87 samples/s (see curve.csv).
- GradScaler skips: 6.
- Final (step 2200): acc 0.5989, nll 1.0699, ece 0.0378, brier 0.4625.
- Best (step 2000, nll): acc 0.5998, nll 1.0690, ece 0.0408, brier 0.4623 (saved as best/).

## Per-source val acc (final step 2200 / best step 2000)
| source | 2200 | 2000 |
|---|---|---|
| mteb/banking77 | 0.86 | 0.86 |
| clinc/clinc_oos | 0.9594 | 0.9594 |
| DenisPeskoff/2020_acl_diplomacy | 0.97 | 0.97 |
| nvidia/HelpSteer3 | 0.28 | 0.28 |
| Lichess/chess-puzzles | 0.16 | 0.16 |
| RZ412/PokerBench | 0.58 | 0.59 |
| openai/prm800k | 0.81 | 0.81 |
| Tobi-Bueck/customer-support-tickets | 0.43 | 0.43 |

## Curve
| step | val acc | nll | ece | brier | samples/s (200-step window) |
|---|---|---|---|---|---|
| 200 | 0.5132 | 1.4014 | 0.0521 | 0.5639 | 2.70 |
| 400 | 0.5442 | 1.2344 | 0.0424 | 0.5181 | 2.75 |
| 600 | 0.5752 | 1.1966 | 0.0425 | 0.5086 | 2.74 |
| 800 | 0.5852 | 1.1431 | 0.0301 | 0.4921 | 2.72 |
| 1000 | 0.5953 | 1.1278 | 0.0379 | 0.4797 | 2.70 |
| 1200 | 0.5889 | 1.1078 | 0.0317 | 0.4780 | 2.75 |
| 1400 | 0.5943 | 1.0906 | 0.0306 | 0.4723 | 2.77 |
| 1600 | 0.5989 | 1.0937 | 0.0385 | 0.4696 | 2.82 |
| 1800 | 0.5943 | 1.0725 | 0.0436 | 0.4638 | 2.75 |
| 2000 | 0.5998 | 1.0690 | 0.0408 | 0.4623 | 2.87 |
| 2200 | 0.5989 | 1.0699 | 0.0378 | 0.4625 | 2.69 |

Val nll plateaus from ~step 1800 (1.07); acc flat at ~0.60 since step 1000. Train ce (mean per 50 steps) is in curve.csv.

## Checkpoints (runs/sft1/out/out/sft, 1.6 GB; also Kaggle dataset piyushsar/openjev-sft1-ckpts)
- best/ (step 2000, nll 1.069): 124 MB; adapter_model.safetensors 97 MB, ple_rows.pt, embeddings.pt, heads.pt, template_delta.pt, prism_config.json, tokenizer files. All required files present.
- last/ (step 2200): 124 MB, same layout.
- evals/step_0200, 0400, ..., 2200 (11 dirs): 124 MB each, same layout (step_2000 == best).
- resume/step_0000100: 16 KB only (run used --keep-resume 0, so no later resume/optimizer state exists).
- log.jsonl (20 KB), DONE.json: {"stage":"sft","step":2200,"best":1.069}.
