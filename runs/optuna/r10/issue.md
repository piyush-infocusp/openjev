## Optuna round 10: Unsloth 16-bit backbone vs hf (DDP 2×T4), issue #6

**Study:** openjev-speed-v3 · **Kernel:** piyushsar/openjev-prism-optuna · fixed bench set sha 48758bf2 · code 9f391da

### Why
The Unsloth spike (docs/speed/UNSLOTH_SPIKE.md) measured +23% samples/s on the ≤512 bucket only, 1×T4 (2.09 vs 1.71 samples/s), with flag logits at LoRA init 2.7% rel-L2 off the hf model. `train_prism --backend-impl unsloth` now builds the same Prism model on an Unsloth FastModel backbone (text_only, fp16, `get_peft_model` with the same LoRA r16/α32 targets, HF-style grad checkpointing). This round measures it on the full bench set (all 5 length buckets, weighted) under DDP, plus a 150-step paired loss check.

### Fixed conditions
mb 8, global batch 32, fp16 + GradScaler, ple_cpu=1, grad_ckpt on, sdpa_default, torch_compile off, bench set 48758bf2 (weighted samples/s objective).
**Environment:** transformers is pinned to **5.17.0** for every trial in this kernel (the newest version unsloth 2026.11.9 accepts; production pin is 5.20.2). Unsloth 2026.11.9 / unsloth_zoo 2026.11.9 are installed as in the spike, and torch is not replaced.
**Isolation:** each backend_impl runs in its own launch, because `import unsloth` patches transformers for the whole process. The hf trials run first and never import unsloth.
**Compile:** Unsloth compiles per shape, so the unsloth trial runs a compile pre-pass before timing. `compile_s` and `graphs_in_timed_loop` are recorded separately from the timed numbers.

### Trials
| # | Params | Hypothesis | Reference |
|---|---|---|---|
| 11 | round baseline (1×T4, hf), auto-added by propose | re-anchors the quality guard for round 10 | — |
| 12 | ddp=on, sync_mode=ddp, backend_impl=hf | within noise of r9 trial 8 (2.608 samples/s on 5.20.2); any gap = the 5.17 pin | issue #6 |
| 13 | ddp=on, sync_mode=ddp, backend_impl=unsloth | spike +23% on ≤512; expect +15–25% weighted if the 1024/2048 buckets hold | issue #6, https://github.com/unslothai/unsloth |

### Loss / quality check (kernel piyushsar/openjev-prism-validate)
150 real SFT optimizer steps per config on 1×T4 each (the two configs run in parallel, one per GPU). Both use the same frozen training records and micro-batches, then the frozen val set (400 records, sha 1de87bf5): best = trial 13 (unsloth), baseline = trial 12 (hf). The unsloth checkpoint is then reloaded on the hf path (`eval_prism.load_prism`) in a fresh process and evaluated again, as a real-GPU test of cross-impl loading.
Caveat: LoRA A and the template rows start from different random draws (Unsloth reseeds in `get_peft_model`), so the two runs are paired on data, not on init.

Results will be added as a comment after the round.
