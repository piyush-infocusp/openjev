"""data_v2/v2_mix.valmix.jsonl: one val file drawn from the v2 *.val.jsonl files by the training
mix (data_v2/weights.json, the same file stems with .val), for train_prism --val during SFT-2.

train_prism.load_val splits --eval-max evenly over the files it matches, so with 26 val files the
DecisionBench val slice would be ~4% of the checkpoint-selection set. This file gives each source
its mix share (DecisionBench val 25%, ...), so "best" is chosen on the same mixture we train on.
The name does not match *.val.jsonl (no double count). DecisionBench HELD-OUT is never in it.

    .venv/bin/python -I converters/v2/mixval.py [--n 2000]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script dir
from common import OUT, read_jsonl, rng_for, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    w = json.loads((OUT / "weights.json").read_text())["weights"]
    vals = {p.name[:-len(".val.jsonl")]: p for p in OUT.glob("*/*.val.jsonl")}
    out, counts = [], collections.Counter()
    for stem, wt in w.items():
        base = stem[:-len(".train")]
        rows = list(read_jsonl(vals[base]))
        rng_for("mixval", base).shuffle(rows)
        k = min(len(rows), max(1, round(wt * a.n)))
        out += rows[:k]
        counts[base] = k
    rng_for("mixval-order").shuffle(out)
    n = write_jsonl(OUT / "v2_mix.valmix.jsonl", out)
    print(json.dumps({"rows": n, "per_file": counts}, indent=1))


if __name__ == "__main__":
    main()
