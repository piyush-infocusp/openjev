"""Convert DecisionBench v1.0 (Hanno-Labs/decision-bench, rev 071b7b2) into the OpenJev /
TypeSafe Jev request format (openjev/schema.py). No new types or fields.

    python runs/decisionbench/convert.py --parquet eval.parquet --out runs/decisionbench

Mapping (one request per row, one question per request):
    binary_classification -> noul   criteria {"true": <candidate A>, "false": <candidate B>}
                                    answer true/false
    candidate_selection   -> choice criteria {<label>: <description or "">} in row order
                                    answer = gold label
    ordinal_scoring       -> score  criteria = labels sorted by ordinal_value
                                    answer = gold level index
State: the row's state_json dict rendered as "key: value" lines (nested values as JSON).
Question name: task_name with "-" -> "_". Instructions: the row's instruction.

Noul true side: candidate id "true" if present, else the affirmative candidate (approve,
match, retain, is an ad, yes; is_positive), else the first candidate in row order. The criteria name both sides, so the
meaning of true/false is explicit to the model either way.

Writes:
    decisionbench.jsonl      OpenJev JSONL (id, source=task_id, domain, state, questions, answers)
    decisionbench.meta.jsonl sidecar for scoring only (row_id, task_id, primitive,
                             gold_probs in flag order, candidate_count, contaminated)
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from openjev.data import record_from_dict  # noqa: E402  (validates every converted row)

CONTAMINATED = {   # DecisionBench tasks built from OpenJev training sources (see results.md)
    "financial/routing_triage/candidate_selection/route": "PolyAI/banking77",
    "general_assistant/routing_triage/candidate_selection/route": "clinc/clinc_oos",
}


NEG = re.compile(r"^(no\b|no_|not\b|does not|un|fail|violat|reject|deny|discard|block|summar|"
                 r"organic|editorial|false|the call is unsafe|functional|privacy|consent)", re.I)
POS = re.compile(r"^(yes|true|approve|allow|accept|permit|safe|match|satisf|retain|relevant|"
                 r"advert|sponsored|affiliate|the call is safe)", re.I)
STATS = collections.Counter()


def is_positive(label: str) -> bool:
    """The affirmative side of a binary decision (approve, match, retain, is an ad, yes),
    so the noul true side means the same thing on every row of a task."""
    s = label.strip()
    return bool(POS.match(s)) and not NEG.match(s)


def render_state(s: dict) -> str:
    return "\n".join(f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}"
                     for k, v in s.items())


def text(c: dict) -> str:
    return f"{c['label']}: {c['description']}" if c.get("description") else c["label"]


def convert_row(r) -> tuple[dict, dict]:
    cands = json.loads(r["candidates_json"])
    gold = r["gold_candidate_id"]
    gp = {c["id"]: float(p) for c, p in zip(cands, r["gold_probabilities"])}
    name = r["task_name"].replace("-", "_")
    prim = r["primitive"]
    if prim == "binary_classification":
        assert len(cands) == 2
        ids = [c["id"] for c in cands]
        if "true" in ids:
            t = ids.index("true")
        else:
            pos = [i for i, c in enumerate(cands) if is_positive(c["label"])]
            t = pos[0] if len(pos) == 1 else 0
            STATS["noul_fallback" if len(pos) != 1 else "noul_positive"] += 1
        ct, cf = cands[t], cands[1 - t]
        q = {"type": "noul", "instructions": r["instruction"],
             "criteria": {"true": text(ct), "false": text(cf)}}
        ans = gold == ct["id"]
        order = [ct["id"], cf["id"]]                    # flag order: true, false
    elif prim == "candidate_selection":
        q = {"type": "choice", "instructions": r["instruction"],
             "criteria": {c["label"]: (c.get("description") or "") for c in cands}}
        ans = next(c["label"] for c in cands if c["id"] == gold)
        order = [c["id"] for c in cands]
    elif prim == "ordinal_scoring":
        srt = sorted(cands, key=lambda c: c["ordinal_value"])
        q = {"type": "score", "instructions": r["instruction"], "criteria": [text(c) for c in srt]}
        ans = [c["id"] for c in srt].index(gold)
        order = [c["id"] for c in srt]
    else:
        raise ValueError(f"unsupported primitive {prim}")
    rec = {"id": r["row_id"], "source": r["task_id"], "domain": r["domain"],
           "state": render_state(json.loads(r["state_json"])),
           "questions": {name: q}, "answers": {name: ans}}
    meta = {"row_id": r["row_id"], "task_id": r["task_id"], "primitive": prim,
            "gold_probs": [gp[i] for i in order], "candidate_count": int(r["candidate_count"]),
            "reasoning_required": bool(r["reasoning_required"]),
            "contaminated": r["task_id"] in CONTAMINATED}
    return rec, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", default=str(Path(__file__).parent))
    ap.add_argument("--per-task", type=int, default=300,
                    help="also write decisionbench.sub.jsonl: a seeded subsample of at most N rows per task")
    a = ap.parse_args()
    import pandas as pd
    df = pd.read_parquet(a.parquet)
    out = Path(a.out)
    n, bad = 0, []
    with open(out / "decisionbench.jsonl", "w") as f, open(out / "decisionbench.meta.jsonl", "w") as g:
        for r in df.to_dict("records"):
            try:
                rec, meta = convert_row(r)
                record_from_dict(rec)                    # schema + label check
            except Exception as e:                       # unsupported row: scores 0 officially
                bad.append((r["row_id"], repr(e)))
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            g.write(json.dumps(meta) + "\n")
            n += 1
    (out / "unsupported.json").write_text(json.dumps(bad, indent=1))
    print(f"converted {n} / {len(df)} rows; unsupported {len(bad)}; {dict(STATS)}")
    # Seeded subsample per task (all rows of tasks with <= per_task rows).
    lines = open(out / "decisionbench.jsonl").read().splitlines()
    metas = open(out / "decisionbench.meta.jsonl").read().splitlines()
    by: dict = {}
    for i, m in enumerate(metas):
        by.setdefault(json.loads(m)["task_id"], []).append(i)
    keep = []
    for t, idx in sorted(by.items()):
        idx = list(idx)
        random.Random(f"0:{t}").shuffle(idx)
        keep += sorted(idx[:a.per_task])
    keep.sort()
    (out / "decisionbench.sub.jsonl").write_text("\n".join(lines[i] for i in keep) + "\n")
    (out / "decisionbench.sub.meta.jsonl").write_text("\n".join(metas[i] for i in keep) + "\n")
    print(f"subsample: {len(keep)} rows over {len(by)} tasks (<= {a.per_task} per task)")


if __name__ == "__main__":
    main()
