# Reproducing OpenJev end to end

Entry point: `./reproduce.sh <stage>`. `./reproduce.sh all` runs the stages in the order below. Training runs are
named by run id (`sft-d2-01`, ...; legacy names such as `sft_v2`, `sft3`, `sft_cont` still resolve) and recorded in
`runs/registry.yaml`; see `docs/VERSIONING.md` for the scheme and the old -> new table.
`--dry-run` prints every command and runs nothing; `--force` redoes a stage whose output already exists. Without
`--force` each step is skipped when its output file is there. `./reproduce.sh help` lists everything.

| # | stage | inputs | outputs (skip marker) | run time | account |
|---|---|---|---|---|---|
| 1 | `env` | `requirements-repro.txt` (pins from the working .venv, Python 3.13), `pyproject.toml` | `.venv/` (`.venv/.reproduce-env-stamp` = hash of the requirements file) | pip install, not measured | none |
| 2 | `data-v1` | public HF datasets (banking77, clinc150, helpsteer3, lichess puzzles, pokerbench, support tickets), GitHub raw files (diplomacy, prm800k) | `data/<src>.{train,val,test}.jsonl`, `data/STATS.md` (`data/<src>.train.jsonl`) | not measured | none (HF anonymous is enough; `HF_TOKEN` only raises rate limits) |
| 3 | `data-v2` | v1 data, raw downloads into `data_v2/raw/` (Open-Jev, When2Call, ToolACE, FOLIO, MuSiQue, FinQA, DecisionBench rev 071b7b2), hand-written seeds (see gaps), `data_v2/MIX.md`, `manifest.json`, `weights.json` | `data_v2/<source>/*.jsonl`, `build_report.json` per source, `data_v2/weights.json`, `data_v2/v2_mix.valmix.jsonl`, `build/kaggle_data_v2/` | not measured | none; `PUSH_DATA=1` also versions the Kaggle dataset `openjev-data-v2` (Kaggle credentials) |
| 3b | `data-v3` | v2 held-out split + bench parquet, raw parquet under `data_v3/raw/` (Nemotron-PII, ESCI, civil_comments, MIRACL: not downloaded by any script), LegalBench / banking77 / clinc (downloaded by the converters), BigPatent (streamed from the HF hub) | `data_v3/<slug>/{train,val}.jsonl`, `build_report.json` (`data_v3/<slug>/train.jsonl`) | about 1 min per converter offline | none |
| 4 | `test` | `tests/` | pytest report (always runs) | 17 min on CPU for the full suite (324 passed, 3 skipped in 1031 s, 2026-11-30) | none |
| 5 | `build [run...]` | `runs/registry.yaml` (profile, `build_env`), `kaggle/prism/build.sh`, `train_prism.py`, `openjev/`, `data/*.jsonl` | `build/repro/<run id>/{dataset,eda,train}` (`.../train/entry.py`) via `tools/registry.py build`; default every run id with a profile | about 10 s and 0.8 GB copied per run | none (stages only) |
| 6 | `train <run>` | staged `build/repro/<run id>`; the Kaggle datasets and kernel outputs it names must exist under `KAGGLE_OWNER` | a private Kaggle kernel run (`build/repro/<run id>/.pushed` marks the push) | one Kaggle session, at most 620 min (`SESSION_MINUTES`); DDP on 2xT4 measured **2.62 samples/s** on the fixed bench set (`docs/FINAL_RUN_PLAN.md`), real-mix speed differs | Kaggle account `KAGGLE_OWNER` (default `piyushsar`), GPU quota |
| 7 | `eval` | `EVAL_RUN=<run>`, `runs/decisionbench/convert.py` (parquet), `score.py --out` (needs `ITEMS`, default `kaggle_out/out/items.jsonl`), `tools/eval_v2.py heldout` (needs `CKPT`, a GPU) | `runs/decisionbench/decisionbench*.jsonl`, `build/repro/<run id>/eval/db_zeroshot_scores.json`, `.../eval/eval_v2/scores.json`; then `tools/registry.py record` | `eval_v2` runs in the `sft_v2` kernel at the end; locally it needs a GPU (`DEVICE`) | none locally; the kernel runs on `KAGGLE_OWNER` |
| 8 | `upload` | `data/`, `build/kaggle_data_v2/`, optional `CKPT_DIR` + `HF_BRANCH` | HF repos `psar/openjev-data-v1`, `psar/openjev-data-v2` (heldout and When2Call test under `eval_only/`), `psar/openjev-gemma4-e2b-prism` branch (`build/repro/.uploaded-*` markers) | upload bound | Hugging Face namespace `psar`, all repos private, `HF_TOKEN` |

Training is a chain of Kaggle sessions, so `all` only pushes `$TRAIN_RUN` (default `sft-d2-01`). Run the others one at a
time with `./reproduce.sh train <run>` once the parent run is COMPLETE and its output is attached as a dataset or kernel
source (`tools/registry.py show <run>` prints the lineage).

## One run end to end (framework)

```bash
.venv/bin/python tools/registry.py list                       # ids, legacy aliases, parents, status
./reproduce.sh run rl-d2-01                                   # data (dry-run) -> build (real) -> train, eval (dry-run)
.venv/bin/python tools/registry.py verify-build sft-d2-01 --commit recorded --session 2 --against <old staged dir>
.venv/bin/python tools/registry.py reproduce rl-d2-01 --push  # real Kaggle push; only on an explicit request
.venv/bin/python tools/registry.py record rl-d2-01 --status complete --db-heldout <kernel out>/eval_v2/scores.json
```

`build --commit recorded` regenerates a run's staged dir from its `code_commit` (git archive + the local `data/`) with
its legacy profile name, because old `entry.py` files do not know run ids. `verify-build` compares the regenerated dir
with a reference dir: jsonl and notebook by sha256, `openjev_src.zip` by member name + CRC (zips embed mtimes),
`kernel-metadata.json` as parsed JSON, `entry.py` exactly, else by part (baked env, baked `TRAIN_PRISM_PY` /
`EVAL_V2_PY`, body).

## Inputs come from Hugging Face by default

`tools/registry.py build <run>` and `kaggle/prism/build.sh` default to `DATA_SOURCE=hf`: the staged kernel attaches only the
code dataset `<owner>/openjev-prism-data` and downloads the pinned data repos and the parent checkpoint from Hugging Face at
start (manifest from `tools/registry.py hf-manifest <run>`, `kaggle/prism/hf_inputs.py`). `DATA_SOURCE=kaggle` is the explicit
opt-in for the old staging. Runs that are `complete` or `running` keep their recorded source, and `--commit recorded` builds the
recorded (Kaggle) way, so `verify-build` of `sft-d2-01` is unaffected.

- The kernel needs the Kaggle secret `HF_TOKEN` (notebook Add-ons > Secrets, attached to the kernel). Without it the kernel stops
  at start with a clear message; there is no fallback to Kaggle inputs.
- `push.sh` checks before pushing that every pinned revision resolves on HF (`HfApi().dataset_info(repo, revision=sha)`) and that
  the bucket checkpoint files exist (`tools/hf_preflight.py`, token from the environment only, `python -I`).
- After a finished run: `HF_TOKEN=... tools/registry.py upload-artifacts <run> --from <kernel output dir>` uploads best/, last/, evals/,
  the newest resume/ step, logs and metrics to the private bucket `<HF_OWNER>/openjev-ckpts/<run id>/` and records locations and
  sha256 tables in the run's `checkpoints:` block of `runs/registry.yaml` (only that block is rewritten; comments stay). Add
  `--scrub-env ALT_KAGGLE_OWNER` when the run used a second Kaggle account (its name is replaced in an upload copy), and
  `--model-repo` only when the owner approves pushing best/ to the public model repo branch `<run id>`
  (`--dry-run` lists and hashes only).

## Credentials

- Kaggle: only `KAGGLE_API_TOKEN` or `KAGGLE_CONFIG_DIR` from your own environment, read by the `kaggle` CLI. The script
  checks only that one of them is non-empty. It never reads, prints or writes the value and never touches `~/.kaggle`.
- Hugging Face: only `HF_TOKEN` from the environment (read by the `hf` CLI and the python helpers `hf_preflight.py`, `registry.py upload-artifacts`); in a kernel, the Kaggle secret `HF_TOKEN`. Never put it on a command line or in a file.
- `KAGGLE_OWNER` picks the account for kernels and datasets (default `piyushsar`, the default in `build.sh`).

## Verification log (2026-12-02, branch repro-framework)

Offline (`HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`), CPU, worktree with copies of the main checkout's `data/`,
`data_v2/` and the v3 raw parquet. Determinism: `tools/check_determinism.sh` builds each data stage twice; "A vs
reference" compares run A with the copy that was trained on, "B vs A" checks run-to-run determinism.

| stage | result | evidence |
|---|---|---|
| `env` | pass (dry-run) | `--dry-run` prints the two pip commands; all 21 pins in `requirements-repro.txt` equal `pip freeze` of the working `.venv`; `pip check` clean. A fresh venv needs network (torch CPU wheel) |
| `data-v1` | 5 of 8 sources pass; 3 need network | banking77, clinc150, diplomacy, prm800k, support_tickets: A = reference byte for byte (15 files), B = A. helpsteer3, lichess_puzzles, pokerbench call `load_dataset(..., streaming=True)`, which never uses the cache: needs network. lichess and pokerbench also failed to import as scripts (fixed) |
| DecisionBench convert | pass | `runs/decisionbench/convert.py` on the rev 071b7b2 parquet: 4 files = reference, B = A |
| `data-v2` | 58 of 63 files = trained copy; deterministic after a fix | every file = reference except `tool_calling/toolace_select.{train,val}.jsonl` and `v2_mix.valmix.jsonl` (draws from them), and `decisionbench/build_report.json` (the reference has `dropped_over_max_len` counts that no committed code writes). Before the fix B != A for toolace (set iteration in str-hash order; `python -I` ignores PYTHONHASHSEED); after the fix in `converters/v2/tool_calling.py` B = A for all 63 files (two runs with randomized hashing). The trained d2 is the uploaded copy; sha256 of its key files in `runs/registry.yaml` `datasets.d2` |
| `data-v3` | 9 of 10 converters pass; big_patent needs network | 27 rebuilt jsonl = reference (branch data-v3 build) byte for byte, B = A. `technical_patent_section` was not rebuilt (big_patent streams from the hub), so its 2 files are only untouched. Raw parquet for Nemotron-PII, ESCI, civil_comments, MIRACL has no download command |
| `test` | TEST_RESULT | `./reproduce.sh test` |
| `build` | pass | all 8 run ids stage (`tests/test_registry.py`, stub data); a real `./reproduce.sh build sft_cont` stages `sft-d1-03` with kernel `openjev-prism-sft1-cont` + `openjev-sft1-ckpts` |
| build regeneration | pass for every staged dir that was kept | `verify-build --commit recorded`: `sft-d1-04` @cf95b32 = `build/kaggle_prism` (the dir that was pushed for sft3), `sft-d2-01` session 2 @5bf51e6 = `build/kaggle_sft_v2_p`, `probe-d2-01` @5bf51e6 = `build/kaggle_sft_v2_probe_p`, `rl-d2-01` @365bbc7 = `build/kaggle_rl_graded`: all IDENTICAL (dataset jsonl sha256, zip members, notebook, kernel-metadata, entry.py bytes). From HEAD, the same four differ only in the entry.py body (the rename); kernel-metadata, dataset and baked `TRAIN_PRISM_PY`/`EVAL_V2_PY` are identical. `build/kaggle_sft3` = @5bf51e6 without `BACKEND_IMPL=unsloth` (a later re-stage, not what ran) |
| `train`, `upload` | pass (dry-run) | `./reproduce.sh all --dry-run`: one `kaggle kernels push -p build/repro/sft-d2-01/train`, the `hf` commands; nothing pushed |
| `eval` | pass | `EVAL_RUN=sft1 ITEMS=<SFT-1 items.jsonl> ./reproduce.sh eval`: `score.py --out build/repro/sft-d1-01/eval/db_zeroshot_scores.json` gives official_style_all 0.404 +- 0.0128, as in results.md. The main checkout's fixed `runs/decisionbench/scores.json` holds 0.4019 (written 2026-12-01): the sft3 score overwrote SFT-1's, which is issue #20 |

## Gaps (steps with no scripted command in the repo)

- `data_v2/synthetic/seeds/`, `data_v2/synthetic_pilot.jsonl` and `data_v2/ours_rerendered/label_descriptions.json` are
  hand/Claude-written inputs. `data_v2/` is gitignored, so a fresh clone does not have them. `data-v2` stops with a
  clear message; restore `synthetic_seeds.zip` and `label_descriptions.json` from `psar/openjev-data-v2`. The pilot file
  has no stored copy besides the 200 records inside `data_v2/synthetic/`.
- The raw-download commands were not recorded (`data_v2/raw/download.log` has only output). They are rebuilt from the file
  paths the converters read and from the repo ids in `docs/HF_STORAGE.md`; every URL answered on 2026-11-30, but a full
  fresh download was not run. FinQA is read from the `refs/convert/parquet` branch because the local path
  `default/train/0000.parquet` has that layout.
- The data-v1 row limits (none, and 100k for lichess, pokerbench, prm800k) come from `TASKS.md` OJ-013, and
  `scripts/data_stats.py` uses its default tokenizer, which is not recorded for the existing `STATS.md`.
- The Kaggle datasets `openjev-sft1-ckpts` and `openjev-sft1cont-ckpts` (checkpoints taken from kernel outputs) have no
  script. `build.sh` only names them as sources.
- data-v1: helpsteer3, lichess_puzzles and pokerbench stream from the hub (`streaming=True`), so they always need
  network and their exact rows depend on the hub revision at download time (no revision is pinned).
- data-v2: `toolace_select.{train,val}.jsonl` and `v2_mix.valmix.jsonl` of the trained d2 cannot be rebuilt (str-hash
  order in the original build; now fixed and deterministic, but a different draw). `decisionbench/build_report.json`
  of the trained copy was edited by uncommitted code. Use the uploaded `psar/openjev-data-v2`.
- data-v3: no download command for the raw parquet of Nemotron-PII, ESCI (train shard 3 of 11), civil_comments and
  MIRACL; big_patent streams from the hub (needs network, unpinned revision).
- `openjev_src.zip` includes untracked local files when present (`kaggle/prism/trials.json`, `runs/optuna/*.json`,
  `runs/length/stage_streams.json`). Training profiles do not read them, but a byte-identical regeneration needs them
  (`tools/registry.py` copies them in from the checkout).
- Runs with no kept staged dir cannot be verified: `sft-d1-01`, `sft-d1-02`, `rl-d1-01` (no `code_commit`),
  `sft-d1-03` (`code_commit` 7fd2ebf is a guess from history; it was pushed with a hand-set `KERNEL_ID` and
  `EXTRA_DATASET_SOURCES`, now in its `build_env`).
- Results of `rl-d1-01` and `probe-d2-01` are not in the repo (status `unknown`).
- `runs/decisionbench/{convert,score,run_kaggle}.py` were only in the main checkout (`runs/` is gitignored); now tracked.
- The DecisionBench zero-shot kernel (`runs/decisionbench/run_kaggle.py` is the notebook body) has no staging or push
  script, so `score.py` needs `items.jsonl` from a manual run (`build/kaggle_decisionbench*` were staged by hand).
- The README files of the HF repos are not in the repo.
