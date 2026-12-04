# Run and data versioning

Every training run has one id, one entry in `runs/registry.yaml`, and one Kaggle profile in `kaggle/prism/entry.py`
with the same name. `tools/registry.py` reads and writes the registry. `tests/test_registry.py` keeps the registry,
`entry.py` and `build.sh` in sync.

## Run id: `<stage>-d<data>-<NN>`

| part | values | meaning |
|---|---|---|
| `stage` | `sft`, `rl`, `probe` | training algorithm. `probe` = a measurement run that produces no model (memory probe) |
| `d<data>` | `d1`, `d2`, `d3` | dataset version the run trains on (`datasets:` in the registry: local dir, build stage, Kaggle and HF slugs) |
| `NN` | `01`, `02`, ... | order of creation within one `(stage, data)` pair. It never changes once given out |

Everything else is a field, not part of the name: `parent` (the run whose `best/` is the init; `null` = base Gemma 4
E2B), hyperparameters, backend, kernel slug, checkpoint locations, eval results, status
(`planned | staged | running | complete | failed | unknown`).

Why this shape:

- **The old names encoded lineage, and lineage kept colliding.** "sft2" meant both the stage dir of the SFT-1
  continuation and, informally, SFT-2 on data v2. "sft1cont", "sft_cont", "sft2" and "SFT-1-cont" were one run. A name
  that tries to spell the parent chain grows with every continuation. The parent is a field, and
  `tools/registry.py show <id>` prints the lineage.
- **The data version and the stage are the two things that decide what a number means.** They cannot be read from the
  parent. Example: val acc on d1 val is not comparable with acc on the d2 val mix. Both are in the id, so
  `sft-d1-04` and `sft-d2-01` are not mixed up.
- **Short, sortable, and safe as a Kaggle slug and a directory name.** Lowercase letters, digits and hyphens only, so
  `openjev-<id>` is a valid kernel slug and `out/<id>` a valid output dir for new runs.
- **Eval results are keyed by eval set, not by run name.** `eval_sets:` in the registry says what each set is and what
  it compares with. The zero-shot DecisionBench subsample (`db_zeroshot_sub`: 0.404, 0.402) and the v2 held-out
  split (`db_heldout_v2`, in-family for d2 runs) are different metrics.

## Old name -> new id

| new id | title | legacy names (all still resolve) | parent | data | kernel (unchanged) | output dir (unchanged) | status |
|---|---|---|---|---|---|---|---|
| `sft-d1-01` | SFT-1 | `sft1`, `SFT-1`, profile `full_sft` | base | d1 | `piyushsar/openjev-prism-sft` | `out/sft` | complete |
| `sft-d1-02` | SFT-HF | `sft_hf`, `sft-hf`, `SFT-HF` (pushed as `full_sft`) | base | d1 | `piyushsar/openjev-prism-sft-hf` | `out/sft` | complete |
| `rl-d1-01` | RL-1 | `rl1`, `RL-1`, profile `full_rl` | sft-d1-01 | d1 | `piyushsar/openjev-prism-rl` | `out/rl` | unknown (no result in repo) |
| `sft-d1-03` | SFT-1 continued | `sft_cont` (profile), `sft2` (stage dir), `sft1cont`, `sft1-cont`, `sft1_cont`, `SFT-1-cont` | sft-d1-01 | d1 | `piyushsar/openjev-prism-sft1-cont` | `out/sft2` | complete |
| `sft-d1-04` | SFT-3 | `sft3`, `SFT-3` | sft-d1-03 | d1 | `piyushsar/openjev-prism-sft3` | `out/sft3` | complete |
| `sft-d2-01` | SFT-2 | `sft_v2`, `SFT-2`, `sft-v2` | sft-d1-03 | d2 | `piyushsar/openjev-prism-sft-v2` | `out/sft_v2` | running |
| `probe-d2-01` | SFT-2 memory probe | `sft_v2_probe` | sft-d1-03 | d2 | `piyushsar/openjev-sft-v2-probe` | `out/sft_v2_probe` | unknown |
| `rl-d2-01` | RL graded | `rl_graded`, `rl-graded` | sft-d2-01 | d2 | `piyushsar/openjev-rl-graded` (not pushed) | `out/rl_graded` | staged |
| `sft-d3-01` | SFT on data v3 (`sft_id`, issue 19) | `sft_id` | sft-d2-01 (to confirm) | d3 | `openjev-sft-d3-01` (new) | `out/sft-d3-01` | planned |

Unchanged on purpose: Kaggle kernel slugs, Kaggle dataset slugs (`openjev-prism-data`, `openjev-data-v2`,
`openjev-sft1-ckpts`, `openjev-sft1cont-ckpts`), the HF repos and branches (`sft1`, `sft-hf`, `sft1-cont`), and the
output dirs under `/kaggle/working/out/`. `restore()`, the `--init` globs (`out/sft2/best`, `out/sft_v2/best`) and
resumed sessions all depend on them. Only the profile names changed, and `PROFILE_ALIASES` in `entry.py` plus the
same `case` in `build.sh` map every old profile name to its id. A build staged before this change (it bakes
`PROFILE='sft_v2'`) still runs.

## Data versions

| id | local | build | Kaggle dataset | HF |
|---|---|---|---|---|
| d1 | `data/` | `./reproduce.sh data-v1` | `piyushsar/openjev-prism-data` | `psar/openjev-data-v1` |
| d2 | `data_v2/` | `./reproduce.sh data-v2` | `piyushsar/openjev-data-v2` (d1 stays attached) | `psar/openjev-data-v2` |
| d3 | `data_v3/` | `./reproduce.sh data-v3` | none yet | none yet |

A new dataset version gets the next `d<N>`, a `datasets:` entry, a `data-v<N>` stage in `reproduce.sh` and its own
Kaggle dataset slug. Changing the rows of an existing version is a new version, not an edit.

## Adding a run

1. Pick the id: the stage, the data version, and the next free `NN` for that pair (`tools/registry.py list`).
2. Add the registry entry: `status: planned`, `parent`, `data`, `kernel: <owner>/openjev-<id>`, `out_dir: out/<id>`,
   `build_env` (at least `DDP: '1'`), hyperparameters, `evals: []`.
3. Add the profile `"<id>": [("<id>", steps, eval_every, save_every)]` to `STAGES` in `kaggle/prism/entry.py`, its
   `ALGO` entry under the same stage name, and in `build.sh` whatever it attaches (the parent's checkpoint dataset or
   kernel output). New ids get the kernel slug `openjev-<id>` automatically.
4. `.venv/bin/python -m pytest -q tests/test_registry.py`, then `tools/registry.py build <id>`. After the push, record
   the `code_commit` and set `status: running`.
5. After the run: `tools/registry.py record <id> --status complete --eval set=...` (or `--db-heldout`,
   `--db-zeroshot` with the scores files).
