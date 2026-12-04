"""Shared helpers for the v3 in-distribution DecisionBench-task converters (converters/v3/*.py -> data_v3/<slug>/).

Every row is built as a bench-shaped row and pushed through runs/decisionbench/convert.py::convert_row, so the
Jev request (question name, noul true side, criteria text, state "key: value" layout) is byte-for-byte the
format of the bench rows in data_v2/decisionbench. Only `id` and `source` differ ("v3:<repo>").

Run every script with `.venv/bin/python -I converters/v3/<x>.py` from the repo root. Raw downloads live
under data_v3/raw/ (gitignored). Held-out dedupe reuses the v2 MinHash (char-5gram Jaccard >= 0.8) code.

Env overrides (defaults are repo-relative; reproduce.sh data-v2 downloads the parquet to the default path):
    OJ_BENCH_PARQUET   Hanno-Labs/decision-bench eval parquet (23,900 rows, rev 071b7b2)
    OJ_HELDOUT         data_v2/decisionbench/decisionbench.heldout.jsonl
    OJ_CONVERT_PY      runs/decisionbench/convert.py
    OJ_V2_DIR          data_v2 (read-only: ids already used by public_reasoning)
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from openjev.data import record_from_dict  # noqa: E402,F401

_sp = importlib.util.spec_from_file_location("v2_common", ROOT / "converters" / "v2" / "common.py")
v2 = importlib.util.module_from_spec(_sp)
sys.modules["v2_common"] = v2     # NearDup is pickled by module name
_sp.loader.exec_module(v2)        # converters/v2/common.py: NearDup, norm, rng_for, check

OUT = ROOT / "data_v3"
RAW = OUT / "raw"
SEED = v2.SEED
BENCH = Path(os.environ.get("OJ_BENCH_PARQUET", ROOT / "data_v2/raw/decisionbench/data/eval-00000-of-00001.parquet"))
HELDOUT = Path(os.environ.get("OJ_HELDOUT", ROOT / "data_v2/decisionbench/decisionbench.heldout.jsonl"))
CONVERT_PY = Path(os.environ.get("OJ_CONVERT_PY", ROOT / "runs/decisionbench/convert.py"))
V2_DIR = Path(os.environ.get("OJ_V2_DIR", ROOT / "data_v2"))

rng_for = v2.rng_for
norm = v2.norm


def h(s: str) -> str:
    return hashlib.sha1(norm(str(s)).encode()).hexdigest()


# ------------------------------------------------------------------ bench

def bench_df():
    import pandas as pd
    return pd.read_parquet(BENCH)


def bench_task(df, suffix: str):
    """Bench rows whose task_id ends with `suffix` (e.g. 'candidate_selection/bounded_value')."""
    return df[df.task_id.str.endswith(suffix)]


def bench_exclusions(df) -> dict:
    """Everything that identifies an upstream unit used by ANY of the bench rows:
    ids   - every source_ids / source_id string (uid, example id, shard:row, config:index, question id)
    texts - sha1 of the normalised text of every string leaf of source.raw (query, text, abstract, ...) and raw_sha256
    """
    ids, texts = set(), set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str) and len(o) >= 3:
            texts.add(h(o))

    for sj in df.source_json:
        s = json.loads(sj)
        src = s.get("source", s)
        for i in src.get("source_ids", []) or []:
            ids.add(str(i))
        if "source_id" in s:
            ids.add(str(s["source_id"]))
        if "source_id" in src:
            ids.add(str(src["source_id"]))
        raw = src.get("raw")
        walk(raw)
        if isinstance(raw, dict) and "uid" in raw:
            ids.add(str(raw["uid"]))
        if src.get("raw_sha256"):
            ids.add(src["raw_sha256"])
    return {"ids": ids, "texts": texts}


def instr_pool(sub) -> tuple[list, list]:
    vc = sub.instruction.value_counts()
    return list(vc.index), list(vc.values)


def pick(rng: random.Random, pool: tuple[list, list]) -> str:
    return rng.choices(pool[0], weights=pool[1])[0]


# ------------------------------------------------------------------ rows

_convert = None


def convert_row():
    global _convert
    if _convert is None:
        spec = importlib.util.spec_from_file_location("bench_convert", CONVERT_PY)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _convert = m.convert_row
    return _convert


def make_row(bench_row, *, row_id: str, instruction: str, state: dict, cands: list, gold_id: str,
             repo: str, rng: random.Random, shuffle: bool = True, keep_order: bool = False) -> dict:
    """bench_row: one real bench row of the task (task_id/name/domain/primitive/reasoning_required).
    cands: list of {id,label,description,ordinal_value}. state keys are put in sorted order like the bench."""
    cands = [{**cd, "label": str(cd["label"])} for cd in cands]
    if shuffle and not keep_order:
        rng.shuffle(cands)
    row = {"row_id": row_id, "task_id": bench_row["task_id"], "task_name": bench_row["task_name"],
           "primitive": bench_row["primitive"], "domain": bench_row["domain"],
           "reasoning_required": bool(bench_row["reasoning_required"]),
           "candidate_count": len(cands), "instruction": instruction,
           "state_json": json.dumps({k: state[k] for k in sorted(state)}, ensure_ascii=False),
           "candidates_json": json.dumps(cands, ensure_ascii=False),
           "gold_candidate_id": gold_id,
           "gold_probabilities": [1.0 if c["id"] == gold_id else 0.0 for c in cands]}
    rec, _ = convert_row()(row)
    rec["id"] = row_id
    rec["source"] = f"v3:{repo}"
    rec["weight"] = 1.0
    return rec


# ------------------------------------------------------------------ dedupe / split / report

def heldout_index(thr: float = 0.8):
    return v2.NearDup([json.loads(l)["state"] for l in open(HELDOUT) if l.strip()], thr)   # ~7 s


def dist(rs: list) -> dict:
    cn = collections.Counter(str(label_of(r)) for r in rs)
    return dict(cn) if len(cn) <= 30 else {"n_distinct_answers": len(cn), "top": dict(cn.most_common(10))}


def label_of(rec: dict):
    q = next(iter(rec["questions"]))
    return rec["answers"][q]


def finalize(slug: str, recs: list, *, group, cap: int = 8000, target: dict | None = None, info: dict,
             val_frac: float = 0.05, extra_val: dict | None = None):
    """recs: candidate rows (oversampled, shuffled). Dedupe vs held-out, trim to `cap` label-balanced by
    `target` {label: fraction} (None = natural mix), split train/val by group hash (val ~ val_frac), write
    data_v3/<slug>/{train,val}.jsonl + build_report.json."""
    idx = heldout_index()
    keep, rm = [], collections.Counter()
    for r in recs:
        d = idx.is_dup(r["state"])
        if d:
            rm[d] += 1
        else:
            keep.append(r)
    if target:
        by = collections.defaultdict(list)
        for r in keep:
            by[str(label_of(r))].append(r)
        keep = []
        for lab, f in target.items():
            keep += by[str(lab)][: round(cap * f)]
        rng_for("final", slug).shuffle(keep)
    else:
        keep = keep[:cap]
    mod = round(1 / val_frac)
    tr, va = [], []
    for r in keep:
        (va if int(h(group(r))[:8], 16) % mod == 0 else tr).append(r)
    d = OUT / slug
    d.mkdir(parents=True, exist_ok=True)
    for name, rs in (("train", tr), ("val", va)):
        with open(d / f"{name}.jsonl", "w") as f:
            for r in rs:
                v2.check(r)
                assert len({*next(iter(r["questions"].values())).get("criteria", {})}) >= 2
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = {**info, "rows_train": len(tr), "rows_val": len(va), "rows_total": len(keep),
           "candidates_before_dedupe": len(recs), "removed_vs_heldout": dict(rm),
           "label_dist_train": dist(tr),
           "label_dist_val": dist(va),
           "cap": cap, "seed": SEED}
    (d / "build_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(slug, {k: rep[k] for k in ("rows_train", "rows_val", "removed_vs_heldout", "label_dist_train")})
    return tr, va, rep
