# Building OpenJev: a small decision model on Gemma 4 E2B

OpenJev is a decision model. It reads a request (a state and a question with several options) and scores each option. It is built on Gemma 4 E2B with a Prism-style attention mask, a flag head and LoRA rank 16. It uses the request and answer format of TypeSafe Jev, so the JSON in and out is the same. This post covers why we chose the base model and how we made training fast enough on Kaggle's 2x T4.

## 1. The preliminary idea: why Gemma 4 E2B

We wanted a small base model that is cheap to serve and easy to tune. Gemma 4 E2B fits for four reasons.

**Per-layer embeddings (PLE).** Of the 4.65B parameters in the model, 2.35B sit in the per-layer embedding table. That table is a lookup, not a matmul ([model card](../../hf_release/card/README.md)). The compute path is therefore much smaller than the parameter count suggests. It also lets us move the table off the GPU. Keeping PLE on the CPU (`ple_cpu`) cut the E2B weights on the GPU from 9.3 GB to 4.6 GB ([SPEED_LOG](../speed/SPEED_LOG.md)).

**Sliding-window attention.** Most layers attend only to a local window. Our Prism mask has to respect this. The mask code in [`openjev/attn_backends.py`](../../openjev/attn_backends.py) builds on the model's own sliding mask, which holds `|pos_q - pos_k| < window` on Prism position ids. Our attention spike used a window of 512 for the 28 sliding layers and full attention for the 7 global layers ([ATTN_SPIKE](../speed/ATTN_SPIKE.md)).

**One family for voice and vision.** Gemma 4 comes with voice and vision backbones in the same family. We use only the text decoder today. The family leaves a path open to physical AI work later. We have not built that part.

**Easy to serve and tune.** The base model, `google/gemma-4-E2B-it`, is Apache-2.0 per its model card. LoRA rank 16 trains a small adapter on top of frozen weights. The released weights merge the LoRA back in.

The Prism mask works like this. The state and question block is read in both directions. Each option sees that block and itself, never the other options. All options start at the same position. A `<|flag|>` token after each option acts as the answer token. A linear flag head turns each flag into one logit, and a softmax over a question's flags gives the probabilities. Option order must not change the result.

## 2. Optimising training on Kaggle 2x T4

Speed decided how much training we could afford. A Kaggle session lasts about 12 hours. We report every speed in samples per second. A sample is one request.

### The starting point

The first runs (v7 and v8) cost about 4.5 seconds per sample, which is about 0.22 samples/s ([SPEED_LOG](../speed/SPEED_LOG.md)). A full run did not fit in 12 hours. Model load alone took about 7 minutes, so we moved to short Optuna trials. Each trial runs about 50 seconds, with one model load per group ([DECISIONS](../speed/DECISIONS.md)). We kept the same data stream and a frozen validation set so trials stay comparable.

### Emulated bf16 on the T4

The T4 has no native bf16. `is_bf16_supported()` counts emulation, so the early runs used slow emulated bf16. We switched to fp16 with a GradScaler (OJ-081). Later we also ruled out fp8 and fp4: the T4 has no units for them. fp16 stays.

### Fixed micro-batch and global batch

Batch size changed both speed and optimisation, so it confused the comparison. We fixed the micro-batch at 8 and the global batch at 32 (accumulation 4) for every trial. We also moved `ple_cpu=1` into the base config. At micro-batch 8 it was the only setting that fit, at 0.808 samples/s and 12.32 GB. The alternatives ran out of memory.

### Attention was not the bottleneck

Our first guess was that attention fell back to the slow math kernel. It did not. In fp16, SDPA already runs the memory-efficient kernel for head dimensions 256 and 512 with the Prism mask. The old "No available kernel" error came from emulated bf16 ([ATTN_SPIKE](../speed/ATTN_SPIKE.md)). Round 4 measured the baseline at 0.825 samples/s. Two other backends landed within about 0.6% of it, which is noise. FlexAttention failed on the T4 because its Triton kernel needs 65,536 bytes of shared memory, the hardware limit. xformers and our chunked backend gave at most +2.5% end to end. We kept the default.

### Padding: packing, then length grouping

The same profile showed that 52% of tokens in each micro-batch were padding. We tried two fixes.

Packing at 1,024 tokens, with a block-diagonal mask, reached 1.38 samples/s against 0.82 unpacked. It is exact: packed logits match unpacked ones. A pack length of 2,048 gave only 1.00, because attention cost grows with length squared.

Length grouping sorts requests into chunks of similar length and shuffles the order of the micro-batches. On the full training set at micro-batch 8, padding fell from 50.3% (random) to 3.1% (grouped). Grouped and packed together padded 7.1%. For the final run we switched packing off and length grouping on. That matched the 2.62 samples/s bench below.

The two numbers are not from one bench. The 1.38 figure is a single-GPU run on an early stream. The bench set that followed holds 32 uncut records per length bucket and a weighted objective.

### Two GPUs with DDP

The model fits on one T4 at about 6.9 GB, and only LoRA weights train. Sharding such as FSDP or ZeRO would only add traffic over PCIe, so we rejected it. We used plain DDP instead. On the fixed multi-length bench set, one GPU ran at 1.366 samples/s and DDP on two GPUs at 2.621, a 1.92x gain ([EXPERIMENTS](../speed/EXPERIMENTS.md)). Local SGD gave 2.643, about the same. The GitHub discussion of the DDP result is in [issue #2](https://github.com/piyush-infocusp/openjev/issues/2).

### What we rejected

**int8.** Our spike showed that int8 GEMMs run on the T4 and are faster in isolation. In the real model the gain vanished. The micro-bench predicted +8%. The measured arms ran at 1.717 to 1.731 samples/s against 1.795 and 1.645 for fp16, which is +0.4% on the mean and inside the +-5% noise. The accuracy cost was real: 2.2% to 3.7% median error per MLP GEMM ([INT8_SPIKE](../speed/INT8_SPIKE.md)). The bitsandbytes `LLM.int8()` trial also ran out of memory at 13.51 GB.

**QLoRA (nf4).** The nf4 trial reached 2.692 samples/s, but the quality guard pruned it. The probe loss dropped by 0.000 against 0.133 for the baseline. A faster run is no use if the model does not learn, so we did not keep it ([EXPERIMENTS](../speed/EXPERIMENTS.md), [DECISIONS](../speed/DECISIONS.md)).

### Unsloth: small gain, kept opt-in

Round 10 compared Unsloth's 16-bit backbone with the Hugging Face path on DDP 2x T4 ([results](../../runs/optuna/r10/results.md), [issue #9](https://github.com/piyush-infocusp/openjev/issues/9); the first spike is [#6](https://github.com/piyush-infocusp/openjev/issues/6)).

| Backend | samples/s | vs hf | Peak GB |
|---|---|---|---|
| hf | 2.571 | 1.000x | 8.9 |
| unsloth | 2.820 | 1.097x (+9.7%) | 11.2 |

Validation accuracy was identical after 150 SFT steps (0.4772 for both). Unsloth is just under our 10% adoption bar. It also uses about 2.3 GB more peak memory and forces transformers 5.17.0, while production uses 5.20.2. We kept `--backend-impl unsloth` as an opt-in.

### Next: token-budget batching

The T4 profile is launch-bound. "Command Buffer Full" takes 47.6% of the time ([DECISIONS](../speed/DECISIONS.md)). Short buckets run many small passes. Token-budget batching merges short micro-batches into one forward and backward pass under a token budget. It keeps the same 32 samples and the same gradient (checked to 1e-16 in fp64). The code landed in commits c5c429c and 3e78440, tracked in [issue #23](https://github.com/piyush-infocusp/openjev/issues/23). It has not been benched on a GPU yet, so we claim no speedup.

### Tracking the work

We track each round on GitHub:

- [#1](https://github.com/piyush-infocusp/openjev/issues/1): r6: QLoRA nf4/int8 with grad-ckpt off, first dual-GPU round
- [#2](https://github.com/piyush-infocusp/openjev/issues/2): r7: DDP vs local SGD
- [#3](https://github.com/piyush-infocusp/openjev/issues/3): r8: torch.compile on DDP
- [#4](https://github.com/piyush-infocusp/openjev/issues/4): spike: fused attention with the Prism mask
- [#5](https://github.com/piyush-infocusp/openjev/issues/5): r9: bitsandbytes QLoRA with grad-ckpt on
- [#6](https://github.com/piyush-infocusp/openjev/issues/6): spike: Unsloth with the Prism model
- [#7](https://github.com/piyush-infocusp/openjev/issues/7): spike: int8 matmul training
- [#8](https://github.com/piyush-infocusp/openjev/issues/8): speed check on real data
- [#9](https://github.com/piyush-infocusp/openjev/issues/9): r10: Unsloth vs HF on the full bench
- [#11](https://github.com/piyush-infocusp/openjev/issues/11): token-length distribution of the SFT data
- [#23](https://github.com/piyush-infocusp/openjev/issues/23): r11: token-budget batching

### Milestones

| Step | Setup | samples/s |
|---|---|---|
| v8 baseline | 1 GPU, padded, bs 4 | about 0.22 |
| Fixed micro-batch 8, ple_cpu=1 | 1 GPU | 0.825 |
| Packing 1,024 | 1 GPU, early stream | 1.38 |
| Multi-length bench set, unpacked | 1 GPU | 1.366 |
| DDP | 2x T4, same bench set | 2.621 |
| Unsloth (opt-in) | 2x T4, r10 | 2.820 |
| Token-budget batching | 2x T4 | not benched |

The milestone rows come from different benches, so only compare neighbours that share a setup. The weighted bench set from round 7 on is the one we trust for comparisons.
