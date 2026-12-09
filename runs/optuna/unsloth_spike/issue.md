## Unsloth spike: does Unsloth make our Prism training step faster on a Kaggle T4?

**Kernel:** piyushsar/openjev-unsloth-spike (1×T4, own kernel id) · **Script:** `kaggle/unsloth_spike/bench_unsloth.py` (+ `entry.py`, `build.sh`) · **Doc:** `docs/speed/UNSLOTH_SPIKE.md`

### Question
Unsloth (unsloth.ai) is popular on free T4s. It advertises fused Triton kernels (RMSNorm, RoPE, SwiGLU/GEGLU, cross-entropy), a fused LoRA backward, and "unsloth" gradient checkpointing with activation offload. Two questions:
1. Does it make **our** step faster on a T4 (fp16, sm75)?
2. Can it keep the Prism model exactly? That means the Gemma 4 E2B text decoder, PLE, the `{full_attention, sliding_attention}` Prism mask dict with shared option start positions, the flag head, the template tokens, and LoRA r16/α32 on q/k/v/o/gate/up/down.

### What the source says (unsloth 2026.11.9 / unsloth_zoo 2026.11.9, released 2026-11-20 on PyPI)
- **Gemma 4 E2B is supported, but only through the generic `FastModel` path.** The docs list E2B/E4B/26B-A4B/31B (https://unsloth.ai/docs/models/gemma-4/train). There is no Gemma 4 kernel file in `unsloth/models/` (only `gemma.py` and `gemma2.py`). The hand-written Triton kernels (`kernels/geglu.py`, `rms_layernorm.py`, `fast_lora.py` fused LoRA MLP) are wired into the llama-family fast path, not into Gemma 4. For Gemma 4, Unsloth instead compiles each decoder layer as its own `torch.compile` region (`models/_block_compile.py`), patches PEFT's LoRA forward (`unsloth_zoo/compiler.py: patch_lora_forwards`), and uses its own gradient checkpointing.
- **On a T4, Gemma 4 does not run in plain fp16.** `gemma4` is on `FORCE_FLOAT32` ("float16 NaNs grad norms in the backward"). A fp16 request loads bf16, casts the weights to fp16, and keeps the **residual stream, RMSNorm math and q/k/v + RoPE in float32**. SDPA runs on fp16 operands (`UNSLOTH_GEMMA4_FP16_SDPA`, on by default on non-bf16 GPUs; source comment: "T4 578 -> 744 tok/s") (`unsloth_zoo/temporary_patches/gemma4_float32.py`).
- **Custom 4D masks pass through.** The patched attention hands any 4D mask to SDPA, repeating KV so the mem-efficient kernel takes the mask (`temporary_patches/sdpa_gqa.py`). Its fast banded sliding-window path engages only for an exact causal+sliding band with no padding (`gemma4_flash_sliding.py`, `gemma4_banded_attention.py`), so it can never engage for Prism masks.
- **PLE stays on the GPU** (no offload of `embed_tokens_per_layer`). We move it to CPU ourselves (`ple_cpu=1`).
- Our model has no LM head loss, so Unsloth's fused CE kernel is not part of our step.
- **Prior from our own runs:** per-layer `torch.compile` (OJ-079, r8) gave only +1.5% weighted samples/s.

### Bench
Each stage runs in its own process (`import unsloth` patches transformers globally). Transformers is pinned to 5.17.0, the newest that unsloth 2026.11.9 accepts. Unsloth is installed with `--no-deps` under a torch/triton constraint, so Kaggle's torch is kept.

Micro-batches: the first 32 records of the ≤512 bucket of `runs/optuna/bench_lengths.json`, as 4 micro-batches of 8 (`prism_collate`, pad to a multiple of 8).

- **a) base:** our path (`train_prism.build`: fp16, `ple_cpu`, LoRA r16/α32, HF grad ckpt, sdpa).
- **b) unsloth16:** `FastModel.from_pretrained(google/gemma-4-E2B-it, text_only=True, dtype=fp16)` plus `FastModel.get_peft_model` (same targets and rank, `use_gradient_checkpointing="unsloth"`), wrapped in `PrismOpenJev`. The template rows, flag head and token batches are the same as in (a).
- **unsloth4:** the same with `load_in_4bit=True` (memory only).

Per stage, 1 warm-up pass and then 3 timed passes of fwd+bwd (GradScaler, no optimizer step), recording samples/s (32 samples per step, 8 per micro-batch) and peak GB:
- `causal_nopad`: raw decoder cost. Rows are cut to the shortest row, with no mask, so Unsloth's fast causal path can engage.
- `prism`: the real step (mask dict + Prism position ids + `sft_loss`).
- **Parity:** batch-0 flag logits vs (a) at LoRA init (B = 0), reporting max/mean abs, rel L2 and per-question argmax agreement.
- **Attribution:** Unsloth without autocast, and Unsloth with HF grad ckpt instead of "unsloth".

Results will be added as a comment after the run.

_Edited 2026-11-24: speed shown as samples/s (project rule)._
