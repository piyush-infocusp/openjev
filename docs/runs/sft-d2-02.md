# Run `sft-d2-02`: exact steps

Tool-calling SFT, continued from `sft-d2-01` best. One page, in order. Every command runs from the repo root.
Registry entry: `runs/registry.yaml` id `sft-d2-02`. Issue chain: GitHub #16 (all d2 runs).

## 0. Parent run (done)
- `sft-d2-01`: 3,000 steps on data d2, best step 3000, val acc 0.8039, nll 0.4866, DecisionBench held-out 0.7639.
- Its best checkpoint: Kaggle kernel output `piyushsar/openjev-prism-sft-v2` v3, `out/sft_v2/best/` (11 files).

## 1. Data (commits 8cd8d1c, 15d3126)
```bash
./reproduce.sh data-v2                                   # builds data_v2/ from raw sources
.venv/bin/python converters/v2/tool_calling_cf.py        # 800 counterfactual call/ask/cannot sets (760 train / 40 val)
.venv/bin/python converters/v2/tool_calling_extra.py     # When2Call + ToolACE, synthetic rows removed: 9,893 train / 534 val
```
The d2-02 mix weights: `data_v2/d2_02/weights_d2_02.json` (60% tool calling, 40% replay incl. 6% weak DecisionBench tasks).

## 2. Inputs on Hugging Face (single source, all private; commit f9dffe4)
| item | repo / bucket | pin |
|---|---|---|
| data d1 | [`psar/openjev-data-v1`](https://huggingface.co/datasets/psar/openjev-data-v1/tree/d1) | tag `d1` = `c7fbec5a5625b5248f43d3481674ab8dad1e6d86` |
| data d2 | [`psar/openjev-data-v2`](https://huggingface.co/datasets/psar/openjev-data-v2/tree/d2) | tag `d2` = `dea555c7243e62961d27838eefb329a3ee9a76eb` |
| data d2-02 | [`psar/openjev-data-d2-02`](https://huggingface.co/datasets/psar/openjev-data-d2-02/tree/d2-02) | tag `d2-02` = `7af77aeb1613150d493d643e7b2c8454785e70f1` |
| init ckpt | HF bucket [`psar/openjev-ckpts`](https://huggingface.co/buckets/psar/openjev-ckpts), `sft-d2-01/out/sft_v2/best/` | sha256 table `docs/kaggle_mirror_{alt_kaggle_owner}.sha256` |
| base model | [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) | — |

Print the full manifest: `.venv/bin/python tools/registry.py hf-manifest sft-d2-02`.

## 3. Speed flags
- `--backend-impl unsloth` (checkpoints are saved in the HF layout and load in the HF path).
- `--token-budget 2048` (replaces `--max-tokens-per-micro 12288`; the trainer refuses both together). Same gradient as the unsplit path.
- Live kernel check (2026-12-04): its `entry.py` sets `BACKEND_IMPL=unsloth` and `TOKEN_BUDGET=2048`.

## 4. Recipe (registry hyperparams)
3,000 steps × global batch 32 = 96,000 samples; micro-batch 8, DDP 2× T4; lr 5e-5, head lr 5e-4, warmup 5%;
CE + Brier 0.5 + soft-ECE 0.1 + pair hinge 0.5 (margin 1.0, cf sets in one pass); eval every 300 steps on `valmix_d2`
(2,001 rows), best by val NLL; resume every 100 steps; 2 Kaggle sessions.

## 5. Build and push
Any Kaggle account works. Pick one of the two input modes.

A. Inputs from Hugging Face (preferred). The account needs one Kaggle secret `HF_TOKEN` (fine-grained: read `psar/openjev-*`, write bucket `psar/openjev-ckpts`).
```bash
KAGGLE_OWNER=<account> DATA_SOURCE=hf BACKEND_IMPL=unsloth TOKEN_BUDGET=2048 .venv/bin/python tools/registry.py build sft-d2-02
KAGGLE_CONFIG_DIR=<config dir of that account> kaggle kernels push -p build/repro/sft-d2-02/train-hf --accelerator NvidiaTeslaT4
```
B. Inputs as private Kaggle copies under the account (used for the current run; same sha256 as HF):
```bash
KAGGLE_OWNER=<account> INIT_FROM_DATASET=openjev-sft-d2-01-ckpt BACKEND_IMPL=unsloth TOKEN_BUDGET=2048 .venv/bin/python tools/registry.py build sft-d2-02
KAGGLE_CONFIG_DIR=<config dir of that account> kaggle kernels push -p build/repro/sft-d2-02/train-alt --accelerator NvidiaTeslaT4
```
Session 2: push the same dir again; `--resume auto` continues from the last resume checkpoint.

## 6. Outputs
- Checkpoints + resume state: bucket `psar/openjev-ckpts/sft-d2-02/` (mode A syncs every 120 s; mode B: upload from the kernel output after each session).
- Model: `psar/openjev-gemma4-e2b-prism@sft-d2-02`; merged release to `main` only if it beats `sft-d2-01` (ask first).
- Results: posted on #16; `tools/registry.py record sft-d2-02 --status complete ...`.

## 7. Log of what happened
- 2026-12-04: kernel v1 (budget 8192) started and was replaced after about 5 min by v2 (budget 2048 + Unsloth, code commit e3e935f); no v1 steps kept. Expected about 9.4 h (2 Kaggle sessions). First samples/s comes when the session log is readable.
- 2026-12-04: the live run reads private Kaggle copies of the HF inputs (same sha256), because the Kaggle account had no `HF_TOKEN` secret. User decision: keep this run; push all artifacts to HF at the end; HF is the default source for every later run.
- 2026-12-04: pushed with budget 8192 + Unsloth; replaced after a few minutes by budget 2048 + Unsloth (no steps kept).
- 2026-12-04: session 1 stopped at max_minutes, step 1,608 of 3,000 (median 2.014 samples/s). Evals: step 0 acc 0.8479 nll 0.3797; 1200 acc 0.8573 nll 0.3698 (best); 1500 acc 0.8539 nll 0.3823 ece 0.0308.
- 2026-12-07: session 2 = kernel v3, same dir with `kernel_sources: [<owner>/openjev-sft-d2-02]` so restore() copies the session-1 output and `--resume auto` continues from step 1,608.
