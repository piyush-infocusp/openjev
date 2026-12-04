# Reproducibility issue rules (run chain and Optuna issues)

Rule set for OpenJev reproducibility issues: the run chain (#16) and the separate Optuna issues must each hold everything needed to reproduce (code pointers, scripts, commands, study results).

Source: user instruction, 2026-12-04: "create a rule set to update the reproducibility issue (add pointer to codes) - add separately for optuna - add scripts and study results - each optuna github issue should have all the stuff to reproduce the results".

Rules:
1. Training runs: one chain issue per data version (d2 -> #16) + `docs/runs/<run-id>.md`. Each run comment has: code commit sha + file paths (train_prism.py, kaggle/prism/entry.py, build.sh, converters), HF code snapshot location, data pins (repo@revision), init checkpoint, exact build/push commands, flags, outputs, results.
2. Optuna: separate issue per round (label `optuna`), never mixed into the run chain. Each issue holds: objective + metric (weighted samples/s), search space/trial configs (tools/search_space.yaml, enqueue json), scripts with commit sha (bench_trials.py, tools/optuna_loop.py, kaggle/prism/*), bench set hash, exact propose/build/push/ingest/report commands, kernel version, hardware (GPU, count, session), the full trial table, the study export (study name + location of the exported db/CSV on HF), verdict.
3. Code is not on GitHub (no remote), so pointers = commit sha + path + a private HF code snapshot (`psar/openjev-code` or the dataset code zip) at that commit.
4. Update the issue whenever results or code change; edit the top comment's "Reproduce" block rather than scattering.
5. Never name the contributor; samples/s only; compare speed only within one session.
