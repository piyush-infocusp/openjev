"""Run sft-d2-02 data: data_v2/d2_02/{d2_02_dbweak_train.jsonl, d2_02_valmix.jsonl, weights_d2_02.json}
and the flat Kaggle dataset openjev-data-d2-02 (package_d2_02.sh).

Mix (sampling weight by source, sums to 1): tool-call group 0.60 = tool_calling_cf, tool_calling_extra,
tool_calling/when2call.train, tool_calling/toolace_select.train (n**0.5 split); replay 0.40 = the d2 groups of
data_v2/weights.json without tool_calling (DecisionBench, openjev_hf, ours_rerendered, synthetic, public_reasoning;
their relative weights kept) at 0.34, plus d2_02_dbweak (DecisionBench train rows of 4 weak tasks) at 0.06.
Train files are named *_train.jsonl so that one glob '*train.jsonl' matches old (*.train.jsonl) and new files.
Val: 654 tool-call val rows (cf + extra) + a seeded sample of v2_mix.valmix.jsonl, 2,001 rows.

    python3 -I converters/v2/mix_d2_02.py
"""
import json
import random
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data_v2"
OUT = D / "d2_02"
WEAK = ("toxicity_severity", "patent_section", "relevance_score", "musique-evidence-sufficiency")
TOOL, WEAK_SHARE = 0.60, 0.06


def rows(p):
    return [l for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    OUT.mkdir(exist_ok=True)
    weak = [l for l in rows(D / "decisionbench/decisionbench.train.jsonl")
            if json.loads(l)["source"].rsplit("/", 1)[-1] in WEAK]
    (OUT / "d2_02_dbweak_train.jsonl").write_text("\n".join(weak) + "\n")
    old = json.loads((D / "weights.json").read_text())["weights"]
    n = {"d2_02_cf_train": len(rows(D / "tool_calling_cf/train.jsonl")),
         "d2_02_extra_train": len(rows(D / "tool_calling_extra/train.jsonl")),
         "when2call.train": len(rows(D / "tool_calling/when2call.train.jsonl")),
         "toolace_select.train": len(rows(D / "tool_calling/toolace_select.train.jsonl"))}
    z = sum(v ** .5 for v in n.values())
    w = {k: TOOL * v ** .5 / z for k, v in n.items()}
    rest = {k: v for k, v in old.items() if k not in n}
    s = sum(rest.values())
    w.update({k: (1 - TOOL - WEAK_SHARE) * v / s for k, v in rest.items()})
    w["d2_02_dbweak_train"] = WEAK_SHARE
    w = {k: round(v, 6) for k, v in w.items()}
    (OUT / "weights_d2_02.json").write_text(json.dumps(
        {"groups": {"tool_call": TOOL, "replay": 1 - TOOL - WEAK_SHARE, "db_weak": WEAK_SHARE},
         "weak_tasks": WEAK, "rows": {**n, "d2_02_dbweak_train": len(weak)}, "weights": w}, indent=1))
    tool_val = rows(D / "tool_calling_cf/val.jsonl") + rows(D / "tool_calling_extra/val.jsonl")
    base = rows(D / "v2_mix.valmix.jsonl")
    random.Random(20261203).shuffle(base)
    val = tool_val + base[:2001 - len(tool_val)]
    random.Random(20261203).shuffle(val)
    (OUT / "d2_02_valmix.jsonl").write_text("\n".join(val) + "\n")
    print(json.dumps({"weak_rows": len(weak), "tool_val": len(tool_val), "val": len(val), "weights": w}, indent=1))


if __name__ == "__main__":
    main()
