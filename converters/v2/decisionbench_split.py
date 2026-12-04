"""DecisionBench (Hanno-Labs/decision-bench, rev 071b7b2) -> TRAIN 70% / HELD-OUT 30%.

Input: runs/decisionbench/decisionbench.jsonl + .meta.jsonl (all 23,900 rows, written by
runs/decisionbench/convert.py). Seeded, task-stratified split (seed 20261126): per task_id the
row indices are shuffled with a key "<seed>:heldout:<task_id>" and the first round(0.3 n)
are HELD-OUT. A 10% slice of each task's TRAIN is the val split (checkpoint selection only).

    .venv/bin/python -I converters/v2/decisionbench_split.py

Writes data_v2/decisionbench/:
    decisionbench.train.jsonl   option order shuffled (augmentation), weight 1
    decisionbench.val.jsonl     option order shuffled
    decisionbench.heldout.jsonl       byte-identical lines of convert.py (never trained on,
    decisionbench.heldout.meta.jsonl  never used for tuning or checkpoint selection)
The held-out names do not match *.train.jsonl / *.val.jsonl globs.
All DecisionBench scores after this are reported on HELD-OUT only, labelled
"in-family (DecisionBench train split used)".
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script dir
from common import OUT, ROOT, SEED, check, dedupe, NearDup, rng_for, save_report, shuffle_choices, write_jsonl

SRC = ROOT / "runs" / "decisionbench"


def main():
    lines = (SRC / "decisionbench.jsonl").read_text().splitlines()
    metas = (SRC / "decisionbench.meta.jsonl").read_text().splitlines()
    assert len(lines) == len(metas) == 23900, (len(lines), len(metas))
    by = collections.defaultdict(list)
    for i, m in enumerate(metas):
        mm = json.loads(m)
        assert json.loads(lines[i])["id"] == mm["row_id"]
        by[mm["task_id"]].append(i)
    held, train, val = [], [], []
    per_task = {}
    for t in sorted(by):
        idx = list(by[t])
        rng_for("heldout", t).shuffle(idx)
        nh = round(0.3 * len(idx))
        h, tr = sorted(idx[:nh]), idx[nh:]
        nv = max(1, round(0.1 * len(tr)))
        v, tr = sorted(tr[:nv]), sorted(tr[nv:])
        held += h
        train += tr
        val += v
        per_task[t] = {"rows": len(idx), "train": len(tr), "val": len(v), "heldout": len(h)}
    held.sort()
    d = OUT / "decisionbench"
    d.mkdir(parents=True, exist_ok=True)
    (d / "decisionbench.heldout.jsonl").write_text("".join(lines[i] + "\n" for i in held))
    (d / "decisionbench.heldout.meta.jsonl").write_text("".join(metas[i] + "\n" for i in held))
    for i in held:
        check(json.loads(lines[i]))
    # TRAIN/val vs HELD-OUT: drop exact and near-duplicate states (char-5gram Jaccard >= 0.8),
    # so no held-out row (or a near copy of it) is trained on.
    idx = NearDup([json.loads(lines[i])["state"] for i in held])
    out = {}
    for name, rows in (("train", train), ("val", val)):
        recs = []
        for i in rows:
            r = json.loads(lines[i])
            r["weight"] = 1.0
            recs.append(shuffle_choices(r, rng_for("db-shuffle", r["id"])))
        recs, rm = dedupe(recs, idx)
        out[name] = {"rows": write_jsonl(d / f"decisionbench.{name}.jsonl", recs), "removed": rm}
    save_report("decisionbench", {
        "source": "Hanno-Labs/decision-bench (rev 071b7b2), converted by runs/decisionbench/convert.py",
        "url": "https://huggingface.co/datasets/Hanno-Labs/decision-bench",
        "licence": "other (per-row source licence, see the dataset card); used for training with user approval, "
                   "70/30 task-stratified split, scores on HELD-OUT only",
        "split_seed": SEED, "train": out["train"]["rows"], "val": out["val"]["rows"], "heldout": len(held),
        "dedupe_vs_heldout": {"train": out["train"]["removed"], "val": out["val"]["removed"]},
        "per_task": per_task})
    print(json.dumps({"heldout": len(held), **out}, indent=1))


if __name__ == "__main__":
    main()
