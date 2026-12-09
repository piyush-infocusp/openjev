# Experiment framework: keep context crisp and every run reproducible

Status: adopted 2026-12-09. This file is the rule set. `docs/TIMELINE.md` is the history.

## 1. Principle

There is one source of truth for each kind of fact. Everything else links to it.

| Fact | Single home | Written by |
|---|---|---|
| What a run is, its inputs, hyperparams, results | `runs/registry.yaml` entry | `tools/registry.py` |
| Why we ran it, what we learned | `docs/runs/<run-id>.md` (one page per run) | human / agent |
| Cross-run learnings (true for more than one run) | `docs/kb/05-findings.md` | human / agent |
| Decisions (user choices, scope changes) | `docs/DECISIONS.md` (dated, one line each) | human / agent |
| Project history | `docs/TIMELINE.md` (one row per event, links only) | appended on each run close |
| Public discussion | GitHub issue (one chain per data generation, e.g. #16 for d2) | comment that links the files above |
| Data and checkpoints | HF buckets, versioned prefix, sha256 manifest in git | `reproduce.sh upload` |
| Speed experiments | Optuna study + `docs/optuna_repro/issue-<n>.md` | `reproduce.sh optuna` |

Rule: a number appears in exactly one home. The other places link to it. This prevents conflicting copies, such as the chess val size of 22 vs 66.

## 2. Run lifecycle (each step is a command and a gate)

1. **plan**: `tools/registry.py add <run-id>` creates the entry with `status: planned`, parent, data id, and hypothesis. Create `docs/runs/<run-id>.md` from the template (section 4).
2. **pin**: every input must be pinned before staging:
   - code: the git commit is pushed to origin (no local-only shas)
   - base model: the HF repo and revision sha
   - data: the HF bucket prefix and the sha256 manifest
   - parent checkpoint: the bucket path and sha256
   - seed: written explicitly (never a default)
   - environment: `requirements-repro.txt` plus the Kaggle image or Unsloth version

   Gate: `tools/registry.py check <run-id>` fails if any pin is missing.
3. **smoke**: `./reproduce.sh smoke` locally, then a 50-step kernel. Record the smoke kernel version.
4. **run**: `tools/registry.py reproduce <run-id> --push`. Set `status: running`, the kernel id and version, the account (written as "contributor account" in public text), and one `sessions:` item per Kaggle session (start step, end step, kernel version).
5. **close** (the same day the run ends):
   - Upload the logs, the best checkpoint and the evals to the HF bucket. Write their sha256 into the registry.
   - Fill the registry: `status: complete`, `best_step`, `evals`, `code_commit`.
   - Write the per-source val table and the per-task benchmark table into `docs/runs/<run-id>/`.
   - Add one row to `docs/TIMELINE.md`, add learnings to `docs/kb/05-findings.md`, and add one comment on the issue chain.

   Gate: `tools/registry.py check <run-id> --closed` passes.
6. **release** (optional, ask the user first): export to the public model repo. Record which run and step `main` points to.

A run that is not closed blocks the next run on the same chain.

## 3. Naming and versioning

- Runs: `<stage>-<data>-<nn>`, for example `sft-d3-01`. Never use free-form names. Legacy names are only aliases in the registry.
- Data: `d<gen>` plus the bucket prefix `data-<gen>/<yyyy-mm-dd>/`. A version folder is never changed after it is written.
- Optuna: one study per round, `openjev-r<nn>-<topic>`. The search-space YAML for each round is committed as `kaggle/prism/r<nn>_search_space.yaml`. The study export goes to the HF bucket and its sha256 goes in the issue doc.

## 4. `docs/runs/<run-id>.md` template (keep it to 1 page or less)

```
# <run-id>: <one-line goal>
Hypothesis: ...            Parent: <run-id>         Data: d<gen> @ <bucket prefix>
Pins: code <sha> · base <repo>@<rev> · seed <n> · env <req hash>
Command: tools/registry.py reproduce <run-id> --push
Sessions: v<k>: steps a-b (date)
Result: best step N · val acc · NLL · ECE · benchmark(s) ± se
Learned: 3 bullets max (each links to kb/05-findings.md if it is general)
Next: one line
```

## 5. Context hygiene for agents and humans

- Start each session from `docs/TIMELINE.md` (last 20 rows) + `docs/DECISIONS.md` + the open run page. Do not re-read old issues.
- Logs live in the repo (`docs/runs/<run-id>/`) or in the bucket, never only in a scratch or tmp folder. A scratch folder can be cleared at any time.
- Before a session ends or the context is compacted, finish the close step of section 2 for any run that has ended.
- The memory index (`MEMORY.md`) holds only pointers and user rules. Run state lives in the repo.
- Check before you state a number: the number must come from the registry, a run page or a log in the repo.

## 6. Done-definition for "reproducible"

A stranger can do these steps with their own HF and Kaggle accounts:
1. `git clone` + `./reproduce.sh env test smoke` succeeds on CPU.
2. `HF_OWNER=... KAGGLE_OWNER=... tools/registry.py reproduce sft-d2-02 --push` runs with public data from the bucket, and every sha256 matches.
3. The result is inside the recorded `± se` of the registry evals.

We prove this with a fresh-clone run in a clean environment once per data generation.
