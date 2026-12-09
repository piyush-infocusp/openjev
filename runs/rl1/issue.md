# Final run, RL session 2 (Gemma 4 E2B + Prism, exact policy gradient, hf backend)

Kernel: `piyushsar/openjev-prism-rl` (profile `full_rl`, kernel version 1). Starts from the SFT-1 `best/` of `piyushsar/openjev-prism-sft`. Speeds are in samples/s only.

## Config

| Setting | Value |
|---|---|
| Model, mask | `google/gemma-4-E2B-it`, Prism mask (same weights as `unsloth/gemma-4-E2B-it`: all safetensors sha256 identical) |
| Tokenizer | loaded from the SFT checkpoint (`--init .../sft/best`); token ids verified identical to google's tokenizer on 200 val records (all 8 sources) and the 7 template ids (262144-262150) |
| Init | SFT-1 `best/`: val acc 0.599, nll 1.070, ECE 0.038 |
| Algorithm | `--algo exact`: exact policy gradient, E_p[r] = sum_i p_i r_i over the option set, no sampling |
| Reward | `brier`: r(p) = 1 - sum_i (p_i - 1[i = y])^2 |
| Calibration term | `--lam-cal 0.5` x soft ECE (openjev.rlcd) |
| KL | `--lam-kl 0.02` x KL(p \|\| p_ref), ref = frozen copy of the SFT LoRA, flag head and template delta |
| Optimizer | lr 2e-5, head-lr 1e-4 |
| Steps | 1,000 |
| Eval | every 200 steps (800-record val subset) |
| Resume | save every 100 steps (`--keep-resume 2`) |
| Hardware, sync | Kaggle 2xT4, torchrun DDP |
| Backend | `backend_impl=hf` (default, transformers 5.20; no Unsloth) |
| Batch | micro-batch 8 x accum 4 = global 32, max_state_tokens 2048, fp16, grad-ckpt, packing off, length grouping on |

## Success criteria

- Completes 1,000 steps with no traceback; resume checkpoints and `DONE.json` in the output.
- KL at step 0 is about 0 (the policy equals the reference), then stays small.
- Final RL val accuracy within +-2 standard errors of SFT-1 (0.599) and ECE better than SFT-1 (0.038).
- Measured samples/s reported.

## Links

SFT-1: `runs/sft1/issue.md`.
