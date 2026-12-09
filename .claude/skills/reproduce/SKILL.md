---
name: reproduce
description: Reproduce, add, name or record an OpenJev training run. Covers reproduce.sh (env, data-v1/v2/v3, test, build, train, eval, upload), the run registry runs/registry.yaml with tools/registry.py, and the run-id scheme (sft-d2-01 ...; legacy names sft_v2, sft3, sft_cont, sft2, sft1cont, rl_graded still resolve). Use when the user asks to reproduce the pipeline or a run, rebuild datasets, stage or push a Kaggle kernel, add or name a new run, run evals, record results, or upload to Hugging Face.
---

# Reproducing OpenJev runs

Three pieces, all at the repo root:

- `runs/registry.yaml`: one entry per training run (id, legacy aliases, parent, data version, Kaggle kernel, profile,
  build_env, code_commit, hyperparams, checkpoints, evals by eval set, status). Scheme: `docs/VERSIONING.md`.
- `tools/registry.py`: `list`, `show <run>`, `resolve <run>`, `build <run>`, `verify-build <run> --against DIR`,
  `reproduce <run>`, `record <run>`. `<run>` is an id or any legacy alias.
- `./reproduce.sh <stage> [--dry-run] [--force]`: the stages. `docs/REPRODUCE.md` has the table, the verification
  log and the known gaps.

## Run ids

`<stage>-d<data>-<NN>`: stage `sft|rl|probe`, data version `d1|d2|d3`, `NN` = creation order within that pair. The
parent is a field, never part of the name. Current lineage:
`sft-d1-01` (SFT-1) -> `sft-d1-03` (SFT-1 continued, old `sft_cont`/`sft2`/`sft1cont`) -> `sft-d1-04` (old `sft3`)
and `sft-d2-01` (SFT-2, old `sft_v2`) -> `rl-d2-01` (old `rl_graded`). Also `sft-d1-02` (SFT-HF), `rl-d1-01` (RL-1),
`probe-d2-01` (old `sft_v2_probe`), `sft-d3-01` (planned, data v3). Always speak in ids; give the legacy name in
brackets once when the user used it.

## Reproduce a run

1. `.venv/bin/python tools/registry.py show <run>`: lineage, data, kernel, status. A parent must be `complete` (its
   `best/` attached on Kaggle) before the run can train.
2. `./reproduce.sh run <run>`: data (dry-run) -> `build` (real, local, safe) -> `train` (dry-run) -> `eval` (dry-run).
3. Regenerate the exact staged dir that was pushed:
   `tools/registry.py verify-build <run> --commit recorded --against <old staged dir>` (builds from `code_commit`; zip
   members are compared by CRC, kernel-metadata as JSON). Without `--commit` it builds HEAD; then only the entry.py
   body may differ (renames).
4. A real push only when the user asked for that exact push in this session:
   `tools/registry.py reproduce <run> --push`. Never push `sft-d2-01` while it is running.

## Add a run

Follow "Adding a run" in `docs/VERSIONING.md`: next free id, registry entry (`status: planned`), a `STAGES` profile
named after the id in `kaggle/prism/entry.py` (new runs use `out/<id>` and kernel `openjev-<id>`), what `build.sh`
attaches, then `pytest -q tests/test_registry.py` and `tools/registry.py build <id>`.
Never rename an existing output dir, kernel slug, Kaggle dataset or HF repo; add an alias instead
(`aliases:` in the registry, `PROFILE_ALIASES` in entry.py and the alias `case` in build.sh).

## Another Kaggle account (OWNER=)

`OWNER=<user>` (same as `KAGGLE_OWNER`) in `kaggle/prism/build.sh`, `push.sh` and `tools/registry.py` stages and pushes under
that account: kernel id `<user>/<slug>` and every dataset source rewritten. The account needs private copies of
`openjev-prism-data`, `openjev-data-v2`, `openjev-data-d2-02` (same slugs). `INIT_FROM_DATASET=openjev-sft-d2-01-ckpt` (sft-d2-02,
rl-d2-01) attaches the sft-d2-01 `best/` as a dataset holding `out/sft_v2/best/` instead of the kernel output; entry.py is
unchanged. The contributor account (`ALT_KAGGLE_OWNER`) has all four (sha256: `docs/kaggle_mirror_alt.sha256`; sft-d2-02 `accounts_alt`).
Default (no OWNER) output is byte-identical. Credentials stay with the user's `KAGGLE_CONFIG_DIR`; push the GPU bench with
`kaggle kernels push --accelerator NvidiaTeslaT4` (2 x T4). A dataset upload of a single folder drops that folder name
(keep a sibling file next to `out/`).

## Hugging Face is the default input source (DATA_SOURCE=hf)

Every new run takes its training inputs from Hugging Face. `tools/registry.py build <run>` (and `build.sh`) default to
`DATA_SOURCE=hf`; `DATA_SOURCE=kaggle` is the explicit opt-in (old staging, byte for byte; needed for profiles without
`hf_inputs`: optuna*, speedcheck, smoke). Runs that are `complete` or `running` keep their recorded source (`kaggle`, or the
registry field `data_source`), and `--commit recorded` always builds the recorded way, so `verify-build sft-d2-01` is unchanged.

The staged kernel's only Kaggle source is `<owner>/openjev-prism-data` (the code zip). Inputs, all private under `psar/`, are
pinned in `runs/registry.yaml`: `datasets.<d>.hf_pins` / `extra_hf_pins` (data repos at a commit sha), `checkpoints.hf_bucket`
of the parent (bucket `psar/openjev-ckpts`, sha256 table), and the run's `hf_inputs`. `tools/registry.py hf-manifest <run>` prints
the JSON that build.sh bakes into entry.py with `kaggle/prism/hf_inputs.py`.

**Kaggle secret HF_TOKEN** (once per Kaggle account that pushes): create an HF access token (read on the private psar repos,
read/write on the bucket `psar/openjev-ckpts`), then in the kernel's notebook editor open Add-ons > Secrets, add a secret named
exactly `HF_TOKEN` with that value, and tick it for the kernel (a pushed script kernel keeps the attachment; check it in the UI
before the first run). At start the kernel stops with a clear message if the secret is missing or empty; there is no fallback to
Kaggle inputs. The token is never printed or exported. The kernel syncs `out/<stage>/{resume,best,DONE.json,logs}` to
`psar/openjev-ckpts/<run id>/` every 120 s.

`push.sh` refuses to push an hf-source kernel unless every pinned revision resolves on HF and the bucket checkpoint files exist
(`tools/hf_preflight.py`; token only via `HF_TOKEN=<your HF token>` and `python -I`).

After a run: download the kernel output, then
`HF_TOKEN=<your HF token> .venv/bin/python -I tools/registry.py upload-artifacts <run> --from <output dir>` (add `--dry-run`
first). It uploads best/, last/, evals/, the newest resume/ step, logs and metrics to the private bucket `<HF_OWNER>/openjev-ckpts/<run id>/`
and writes locations plus sha256 tables to the run's `checkpoints:` block (comments stay). `--scrub-env ALT_KAGGLE_OWNER` replaces a
second account's name in an upload copy; `--model-repo` (public model repo branch `<run id>`) only with the owner's approval
(`checkpoints.hf`, `hf_commit`, `hf_bucket`, `hf_artifacts`). Only on an explicit request, when the run is finished.
To add a data version or checkpoint: upload privately, `create_tag`, put the commit sha in the registry (never a tag).

## Record results

- After a kernel finishes: download its output, then
  `tools/registry.py record <run> --status complete --db-heldout <out>/eval_v2/scores.json`
  (DecisionBench held-out + When2Call), or `--db-zeroshot <file>` from
  `runs/decisionbench/score.py --items items.jsonl --out build/repro/<run>/eval/db_zeroshot_scores.json`, or
  `--eval set=val_d1,acc=0.64,nll=0.93,step=2000,source=...`. Add `--dry-run` to preview.
- Every eval names its `set` (`eval_sets:` in the registry). Compare numbers only within one set.
- `record` rewrites the YAML: keep notes in `notes:` fields, not in comments.

## Hard rules

- Credentials: Kaggle only from the user's `KAGGLE_API_TOKEN` or `KAGGLE_CONFIG_DIR`, HF only from `HF_TOKEN`. Only
  the `kaggle` and `hf` CLIs read them. Never read, echo, log or pass a token; never touch `~/.kaggle*`.
- `train` pushes a Kaggle kernel and `upload` writes to HF: only on an explicit request in this session.
- Data stages download from the network. Offline (`HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`), a source that is not
  cached fails loudly; report it as "needs network".
- Speed only in samples/s.
- Do not edit `train_prism.py` or `tools/eval_v2.py` lightly: they are baked into the `sft-d2-01`/`rl-d2-01` kernels,
  so any change (even a comment) makes the next build differ from the pushed one.

## Extending reproduce.sh

- A stage = `stage_<name>()` + a line in the dispatch `case`, in `usage()` and in `all`.
- `run <cmd...>` for every external command (prints in `--dry-run`), `have <output>` for the skip check,
  `need_kaggle` / `need_hf` (presence only), `run_id <name>` to resolve a run.
- Commands come from existing code or docs. If none exists, write it under Gaps in `docs/REPRODUCE.md`.
- Keep `kaggle/prism/build.sh` free of unbound variables under `set -u`.
- Verify: `bash -n reproduce.sh`, `./reproduce.sh all --dry-run`, `pytest -q tests/test_registry.py`,
  `tools/check_determinism.sh` for data changes, `./reproduce.sh test` (about 17 min on CPU).
