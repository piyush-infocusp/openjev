## Reproduce

**Objective and metric.** Not a speed trial and not an Optuna study (study: n/a; samples/s: n/a). Measure the token length of every SFT record exactly as training sees it: all tokens the model sees = `<|ctx|>state<|/ctx|>` + per question `<|q|>name<|instr|>instructions` + `<|opt|>label<|flag|>` per label + `<|/q|>` (no BOS, chat template or system prompt exists in this pipeline), all options kept. The result feeds the bench set (#2), length-grouped batches, the token-budget skill / #23, and sequence-length decisions.

**Method / configs.** Records: the `full_sft` mixture sources (`openjev/mix.py`), train and val splits of data-v1. Tokenizer: Gemma 4 E2B tokenizer (the SFT-1 checkpoint tokenizer, same ids as `google/gemma-4-E2B-it`) plus the Prism special tokens. Length = the non-pad count of `openjev.schema.encode`, equal to `prism_collate`. `max_state_tokens=2048` cuts only the state text and 0 records were truncated (one helpsteer3 record is 2,146 tokens in total with the template on top of its state).

**Scripts and code.** The per-record measurement was an ad hoc script that was NOT committed (gap below). Code it rests on: `openjev/schema.py` (`encode`), `openjev/prism.py` (`prism_collate`), `openjev/mix.py` at commit `3e78440` (HF snapshot `psar/openjev-code@f82fd21` path `code/3e78440.zip`). Cross-check that IS committed: `tools/length_curriculum.py measure --max-state 1024 2048` produces the same bucket counts (11,377 / 75,374 / 249,363 / 46,069 / 20,825 records in <=128 / <=256 / <=512 / <=1024 / <=2048; documented in `docs/speed/EXPERIMENTS.md`, "Length curriculum"; the 1 record above 2,048 here is the one over-length helpsteer3 record).

**Inputs.** Bench set hash: n/a.
- Training data: data-v1 (Kaggle dataset `piyushsar/openjev-prism-data`, files `*.train.jsonl`). The 8 train files are byte-identical to `psar/openjev-data-v1@c7fbec5` (sha256 prefixes: banking77 `a422451e0783`, clinc150 `b87ff45051a0`, diplomacy_deception `804053e8cc29`, helpsteer3 `cdae2173463d`, lichess_puzzles `008eeb1e6a4a`, pokerbench `700deac10f16`, prm800k `ca81cacbd9b0`, support_tickets `d54794384d70`). Base model `google/gemma-4-E2B-it@4adf157` (card last modified 2026-11-03, before every round).
- Frozen, gitignored inputs (record ids only): `psar/openjev-optuna@d315c73` `inputs/` = `bench_lengths.json`, `val_set.json`, `trial_stream.json`, `packed_layout.json`, `stage_streams.json`. Copy them to `runs/optuna/` (stage_streams to `runs/length/`) before `build.sh` (it zips them into the kernel dataset).

**Commands.**
```bash
hf download psar/openjev-code code/3e78440.zip --repo-type dataset --local-dir . && unzip -q code/3e78440.zip -d openjev-3e78440 && cd openjev-3e78440
hf download psar/openjev-data-v1 --repo-type dataset --revision c7fbec5 --local-dir data
python tools/length_curriculum.py measure --max-state 1024 2048          # bucket counts per source; CPU, needs the Gemma tokenizer (google/gemma-4-E2B-it)
# per-record lengths (split,source,length): the original script is not in the repo; the output is in psar/openjev-optuna rounds/lengths/lengths.csv.gz
```
propose / ingest / report: n/a (no Optuna study; not a Kaggle round).

**Kernel and hardware.** None (local CPU, no Kaggle kernel, no GPU).

**Result table** (train; val in the overall row), full model input, every token. Records: train 403,008, val 23,674 (800 used per eval); total train tokens 161.3M (val 10.5M).

| split | min | mean | p10 | p25 | p50 | p75 | p90 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 59 | 400 | 184 | 279 | 343 | 417 | 791 | 1046 | 1189 | 2146 |
| val | 62 | 443 | 206 | 298 | 357 | 508 | 796 | 1002 | 1186 | 1382 |

| bin | train count | train % | val % |
|---|---|---|---|
| <=128 | 11,377 | 2.8 | 2.0 |
| 129-256 | 75,374 | 18.7 | 16.3 |
| 257-512 | 249,363 | 61.9 | 57.0 |
| 513-1024 | 46,069 | 11.4 | 19.9 |
| 1025-2048 | 20,824 | 5.2 | 4.9 |
| >2048 | 1 | 0.0 | 0.0 |

| source (train) | n | mean | p50 | p95 | max |
|---|---|---|---|---|---|
| banking77 | 9,504 | 627 | 624 | 648 | 709 |
| clinc150 | 15,250 | 794 | 794 | 801 | 825 |
| diplomacy_deception | 13,132 | 298 | 269 | 516 | 1,228 |
| helpsteer3 | 36,570 | 947 | 1,088 | 1,232 | 2,146 |
| lichess_puzzles | 90,175 | 336 | 362 | 375 | 396 |
| pokerbench | 88,541 | 329 | 333 | 353 | 377 |
| prm800k | 102,342 | 229 | 212 | 403 | 1,128 |
| support_tickets | 47,494 | 459 | 453 | 544 | 737 |

`Mixture` samples sources by n^0.5, so trained frequency differs from these raw counts.

**Study and export.** No study. Raw data in `psar/openjev-optuna@d315c73` `rounds/lengths/`: `lengths.csv.gz` (426,682 rows: split,source,length), `results.md`, `issue.md`, `examples/` (one full median-length example per source: decoded input, every token id, raw record), `dataset_complexity.md` (source complexity baselines, separate analysis).

**Verdict.** Lengths are source-structured (banking77 / clinc150 sit entirely in 513-1024 because of their 77 / 150 options; 1025-2048 is helpsteer3 only; <=128 is 97% prm800k), which is why the bench set and bucket weights follow sources, and why length-grouped batches pad only 3.1%. Median request is 343 tokens; 95% are <= 1046.

**Known gaps.**
- The measuring script was not committed, so the CSV cannot be regenerated bit for bit from the repo; the committed `tools/length_curriculum.py measure` reproduces the bucket counts only.
- The data-v1 files were identical to the HF/Kaggle copies at export time, but no hash was recorded at measurement time (2026-11-25).
- No GPU session, driver or host (CPU-only analysis). Shell history was not kept.
