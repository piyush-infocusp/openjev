"""ZefanCai/Open-Jev (CC0-1.0 generated records) -> data_v2/openjev_hf/openjev_<config>.{train,val}.jsonl

Configs: browser-drone-expansion-v1-redistributable (contains release-v2, so release-v2 is not
read again) plus the control configs. Open-Jev rows are one question each; rows with the same
(source, state) are merged into one Jev request with up to MAXQ questions (Jev answers several
questions per request), question order seeded-shuffled.

Mapping (no new types or fields):
    noul   options ['no','yes'], target one-hot -> answer True iff target[yes] == 1
    choice options "name: description" (or a bare name) -> criteria {name: description}
    score  options in their given (ascending) order -> criteria [levels], answer = argmax
Soft targets (max < 1, e.g. tic-tac-toe ties) are skipped and counted. metadata_json and
record_json are never read into the request (privileged teacher labels).
Train = Open-Jev train split; val = a capped sample of Open-Jev validation. Every state is
checked against DecisionBench HELD-OUT (exact + char-5gram Jaccard >= 0.8).

    .venv/bin/python -I converters/v2/openjev_hf.py
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script dir
from common import OUT, RAW, dedupe, heldout_index, rng_for, save_report, shuffle_choices, write_jsonl  # noqa: E402

CONFIGS = ["browser-drone-expansion-v1-redistributable", "context-retention-control-v1", "citation-control-v1",
           "entity-alignment-control-v1", "ir-control-v1", "mailroom-control-v1", "amount-extraction-control-v1",
           "phone-extraction-control-v1", "email-selection-control-v1", "silent-failure-control-v1",
           "sponsor-segment-control-v1"]
MAXQ = 6                 # questions per merged request
CAP_TRAIN = 12000        # records per config (train)
CAP_SOURCE = 3000        # records per Open-Jev sub-source inside browser-drone (painting, snake, ...)
CAP_VAL = 300
NAME = re.compile(r"^([^\s:]{1,64}): (.*)$", re.S)
STATS = collections.Counter()


def state_text(s: str) -> str:
    try:
        v = json.loads(s)
    except (TypeError, ValueError):
        return s
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return "\n".join(f"{k}: {x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)}" for k, x in v.items())
    return json.dumps(v, ensure_ascii=False)


def question(row) -> tuple[dict, object] | None:
    t = [float(x) for x in row["target"]]
    opts = [str(o) for o in row["options"]]
    if max(t) < 1.0 or sum(t) > 1.0 + 1e-6:
        STATS["skip_soft"] += 1
        return None
    k = t.index(1.0)
    instr = str(row["question"])
    if row["kind"] == "noul":
        if sorted(o.lower() for o in opts) != ["no", "yes"]:
            STATS["skip_noul_opts"] += 1
            return None
        return {"type": "noul", "instructions": instr, "criteria": {"true": "Yes", "false": "No"}}, \
            opts[k].lower() == "yes"
    if row["kind"] == "choice":
        crit = {}
        for o in opts:
            m = NAME.match(o)
            n, d = (m.group(1), m.group(2)) if m else (o, "")
            crit[n] = d
        if len(crit) != len(opts) or not 2 <= len(crit) <= 255:
            STATS["skip_choice_collision"] += 1
            return None
        return {"type": "choice", "instructions": instr, "criteria": crit}, list(crit)[k]
    if row["kind"] == "score":
        return {"type": "score", "instructions": instr, "criteria": opts}, k
    STATS[f"skip_kind_{row['kind']}"] += 1
    return None


def qname(rid: str, used: set) -> str:
    base = re.sub(r"[^0-9a-zA-Z_]+", "_", rid.split(":")[-1]).strip("_").lower() or "q"
    base = base[:48]
    n, i = base, 2
    while n in used:
        n, i = f"{base}_{i}", i + 1
    used.add(n)
    return n


def build(config: str, split: str, cap: int) -> list[dict]:
    import pandas as pd
    p = RAW / "openjev_hf" / "data" / config / f"{split}-00000-of-00001.parquet"
    df = pd.read_parquet(p, columns=["id", "source", "kind", "question", "options", "target", "state_json"])
    groups = collections.defaultdict(list)
    for row in df.to_dict("records"):
        groups[(row["source"], row["state_json"])].append(row)
    del df
    recs = []
    for gi, ((src, st), rows) in enumerate(groups.items()):
        rng = rng_for("oj", config, split, gi)
        rng.shuffle(rows)
        qs = [(r["id"], question(r)) for r in rows]
        qs = [(i, q) for i, q in qs if q is not None]
        for c in range(0, len(qs), MAXQ):
            chunk, used, questions, answers = qs[c:c + MAXQ], set(), {}, {}
            for rid, (q, y) in chunk:
                n = qname(rid, used)
                questions[n], answers[n] = q, y
            rec = {"id": f"openjev-{chunk[0][0]}", "source": f"ZefanCai/Open-Jev/{config}/{src}",
                   "domain": src.split("/")[0], "state": state_text(st),
                   "questions": questions, "answers": answers, "weight": 1.0}
            recs.append(shuffle_choices(rec, rng))
    # caps: per sub-source first (browser-drone mixes many), then per config
    rng = rng_for("oj-cap", config, split)
    rng.shuffle(recs)
    per, kept = collections.Counter(), []
    for r in recs:
        s = r["source"]
        if per[s] < (CAP_SOURCE if "browser-drone" in config and split == "train" else cap):
            per[s] += 1
            kept.append(r)
    return kept[:cap]


def main():
    idx = heldout_index()
    out_dir = OUT / "openjev_hf"
    report = {"source": "ZefanCai/Open-Jev", "url": "https://huggingface.co/datasets/ZefanCai/Open-Jev",
              "licence": "CC0-1.0 (original generated records; see LICENSE-DATA / THIRD_PARTY_NOTICES.md)",
              "configs": {}}
    for cfg in CONFIGS:
        STATS.clear()
        tr = build(cfg, "train", CAP_TRAIN)
        va = build(cfg, "validation", CAP_VAL)
        tr, rm_tr = dedupe(tr, idx)
        va, rm_va = dedupe(va, idx)
        stem = "openjev_" + cfg.replace("-redistributable", "").replace("-control-v1", "").replace("-v1", "").replace("-", "_")
        n_tr = write_jsonl(out_dir / f"{stem}.train.jsonl", tr)
        n_va = write_jsonl(out_dir / f"{stem}.val.jsonl", va)
        nq = sum(len(r["questions"]) for r in tr)
        report["configs"][cfg] = {"file": stem, "train": n_tr, "val": n_va, "train_questions": nq,
                                  "dedupe_vs_heldout": {"train": rm_tr, "val": rm_va}, "skipped": dict(STATS)}
        print(cfg, json.dumps(report["configs"][cfg]), flush=True)
    report["train"] = sum(c["train"] for c in report["configs"].values())
    report["val"] = sum(c["val"] for c in report["configs"].values())
    report["dedupe_removed"] = {k: sum(c["dedupe_vs_heldout"][s][k] for c in report["configs"].values()
                                       for s in ("train", "val")) for k in ("exact", "near")}
    save_report("openjev_hf", report)


if __name__ == "__main__":
    main()
