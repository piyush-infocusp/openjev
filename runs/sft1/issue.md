# Final run, SFT session 1 (Gemma 4 E2B + Prism, Unsloth 16-bit backend)

Kernel: `piyushsar/openjev-prism-sft` (profile `full_sft`). Plan: `docs/FINAL_RUN_PLAN.md`. Speeds are in samples/s only.

## Config

| Setting | Value |
|---|---|
| Model, mask | `google/gemma-4-E2B-it`, Prism mask |
| LoRA | r 16, alpha 32 (flag head and template delta also train) |
| Hardware, sync | Kaggle 2xT4, torchrun DDP (`--sync-mode ddp`) |
| Precision | fp16 + GradScaler, grad-ckpt on |
| Batch | micro-batch 8 x accum 4 = global 32 |
| max_state_tokens | 2048 |
| Packing | off |
| Length grouping | on (group-chunk 50) |
| torch.compile | off |
| Loader | inline |
| Backend | `backend_impl=unsloth` (transformers 5.17 pin; +9.7% samples/s vs hf, r10, issue #9) |
| Optimizer | SFT, lr 1e-4, head-lr 1e-3, warmup 3% then cosine |
| Steps | 2,200 (70,400 samples) |
| Eval | every 200 steps on the 800-record val subset; `best/` = lowest val nll |
| Resume | save every 100 steps; `--max-minutes` session limit (SESSION_MINUTES=620) |
| Eval checkpoints | every eval also saves adapter + heads + embeddings + ple_rows (no optimizer) to `out/sft/evals/step_XXXX` (`--save-evals`, all kept) |
| Resume checkpoints | all kept (`--keep-resume 0`, ~280 MB each, 22 x 100 steps ~6.2 GB; evals ~1.4 GB; total ~8 GB of the ~20 GB limit) |

## Expected

About 3.3 samples/s (estimate; the bench rate was 2.62 on hf, x1.097 for unsloth plus real-data gains). That is ~6 h of training plus load and evals (~9 evals x ~5 min).

## Success criteria

- Completes 2,200 steps (or stops cleanly at the session limit with a resume checkpoint) with no traceback.
- Fewer than 20 non-finite (GradScaler) steps in a row; no OOM.
- Val nll on `best/` decreases over the evals; `best/`, `last/`, `resume/step_*` and `DONE.json` are in the kernel output.
- Measured samples/s reported (target near 3.3).

## Links

Issues #1-#9 (prior design, speed and Unsloth work; #6 backend flag, #9 r10 Unsloth vs hf speed).
