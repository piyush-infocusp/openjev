"""SFT-2 (dataset v2) eval steps for the Kaggle kernel (kaggle/prism/entry.py, PROFILE=sft_v2).

  old-val  step-0 check of the --init checkpoint on the OLD val set (data/*.val.jsonl, the
           settings of the run that saved it: eval_max 800, seed 0, its max_state_tokens).
           Exits 1 if |nll - expect| > tol, so a bad init (e.g. an Unsloth adapter that the HF
           backend does not load the same way) stops the kernel before training.
  heldout  final scores of a checkpoint on DecisionBench HELD-OUT (data_v2/decisionbench/
           decisionbench.heldout{,.meta}.jsonl) and the When2Call test MCQ split.
           DecisionBench is scored like runs/decisionbench/score.py: per task acc (official style:
           rows over --cap tokens count as wrong), soft-label NLL with the board's gold_probs,
           15-bin equal-width ECE, majority and chance; overall = micro accuracy over held-out
           rows (stratified 30% of every task, so the same task weights as the full board).
           Every DecisionBench number is labelled "in-family (DecisionBench train split used)".

    python tools/eval_v2.py old-val --ckpt C --val 'data/*.val.jsonl' --expect 0.9595 --tol 0.03
    python tools/eval_v2.py heldout --ckpt C --db D/decisionbench.heldout.jsonl \\
        --db-meta D/decisionbench.heldout.meta.jsonl --w2c T/when2call.test.jsonl --out OUT/eval_v2
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LABEL = "in-family (DecisionBench train split used)"


def softmax(x):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def ece(conf, corr, bins=15):
    if not conf:
        return float("nan")
    tot, n = 0.0, len(conf)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if (lo < c <= hi) or (b == 0 and c == 0)]
        if idx:
            tot += len(idx) / n * abs(sum(conf[i] for i in idx) / len(idx) - sum(corr[i] for i in idx) / len(idx))
    return tot


def score_db(items: dict, recs: dict, meta: dict) -> dict:
    """items: row id -> {logits, target}; rows with no item (over the cap / OOM) count wrong."""
    by = collections.defaultdict(list)
    for rid, m in meta.items():
        by[m["task_id"]].append(rid)
    tasks = {}
    for t, rids in sorted(by.items()):
        conf, corr, nll, gold = [], [], [], collections.Counter()
        for r in rids:
            gold[json.dumps(next(iter(recs[r]["answers"].values())))] += 1
            it = items.get(r)
            if it is None:
                continue
            p = softmax(it["logits"])
            k = max(range(len(p)), key=p.__getitem__)
            conf.append(p[k])
            corr.append(float(k == it["target"]))
            nll.append(-sum(g * math.log(max(pi, 1e-12)) for g, pi in zip(meta[r]["gold_probs"], p)))
        n, s = len(rids), len(corr)
        chance = sum(1 / meta[r]["candidate_count"] for r in rids) / n
        off = sum(corr) / n
        tasks[t] = {"n": n, "n_scored": s, "acc_official": round(off, 4),
                    "acc_supported": round(sum(corr) / s, 4) if s else None,
                    "nll": round(sum(nll) / s, 4) if s else None, "ece": round(ece(conf, corr), 4),
                    "majority": round(gold.most_common(1)[0][1] / n, 4), "chance": round(chance, 4),
                    "contaminated": meta[rids[0]]["contaminated"], "primitive": meta[rids[0]]["primitive"]}

    def view(sel):
        ts = [v for v in tasks.values() if sel(v)]
        N = sum(v["n"] for v in ts)
        if not N:
            return None
        acc = sum(v["n"] * v["acc_official"] for v in ts) / N
        var = sum((v["n"] / N) ** 2 * v["acc_official"] * (1 - v["acc_official"]) / v["n"] for v in ts)
        return {"acc": round(acc, 4), "se2": round(2 * math.sqrt(var), 4), "rows": N, "tasks": len(ts)}
    return {"label": LABEL, "split": "HELD-OUT (30%, seed 20261126, task-stratified)",
            "overall": view(lambda v: True), "no_contam": view(lambda v: not v["contaminated"]),
            "contam_only": view(lambda v: v["contaminated"]), "tasks": tasks}


def score_w2c(items: dict, recs: dict) -> dict:
    per = collections.defaultdict(lambda: [0, 0])
    conf, corr = [], []
    for rid, r in recs.items():
        g = r["answers"]["next_action"]
        it = items.get(rid)
        ok = False
        if it is not None:
            p = softmax(it["logits"])
            k = max(range(len(p)), key=p.__getitem__)
            ok = k == it["target"]
            conf.append(p[k])
            corr.append(float(ok))
        per[g][0] += ok
        per[g][1] += 1
    n = sum(v[1] for v in per.values())
    return {"acc": round(sum(v[0] for v in per.values()) / n, 4), "n": n, "ece": round(ece(conf, corr), 4),
            "per_class_acc": {g: round(a / b, 4) for g, (a, b) in per.items()},
            "macro_acc": round(sum(a / b for a, b in per.values()) / len(per), 4)}


def w2c_rows(items: dict, recs: dict) -> list[dict]:
    """Per-row When2Call dump: id, the next_action option labels in ROW order (the order of the
    record's criteria, which is the order of `logits`), logits and target (None: not scored,
    over the cap / OOM). labels[target] is the gold label."""
    out = []
    for rid, r in recs.items():
        labels = list(r["questions"]["next_action"]["criteria"])
        it = items.get(rid)
        row = {"id": rid, "labels": labels, "logits": None if it is None else it["logits"],
               "target": None if it is None else it["target"]}
        if it is not None:
            assert len(it["logits"]) == len(labels) and labels[it["target"]] == r["answers"]["next_action"], rid
        out.append(row)
    return out


def w2c_confusion(items: dict, recs: dict) -> dict:
    """next_action confusion matrix by LABEL NAME: {gold: {pred: count}}; rows with no item
    (over the cap / OOM) count under pred "<unscored>"."""
    conf = collections.defaultdict(collections.Counter)
    for row in w2c_rows(items, recs):
        gold = recs[row["id"]]["answers"]["next_action"]
        if row["logits"] is None:
            pred = "<unscored>"
        else:
            pred = row["labels"][max(range(len(row["logits"])), key=row["logits"].__getitem__)]
        conf[gold][pred] += 1
    return {g: dict(sorted(c.items())) for g, c in sorted(conf.items())}


def run_items(model, tok, records, mst, cap, device="cuda"):
    """eval_prism.collect over rows <= cap tokens (OOM: smaller batches); {id: item} of the
    request's first labelled question (every eval row here has exactly one scored question)."""
    import torch
    from eval_prism import collect
    from openjev.packing import request_lengths
    lens = request_lengths(tok, records, mst)
    keep = [r for r, n in zip(records, lens) if n <= cap]
    out = {}
    # short rows in big batches, long rows one at a time
    for lo, hi, bs, mt in ((0, 4096, 16, 16384), (4096, cap + 1, 1, 0)):
        part = [r for r, n in zip(records, lens) if lo < n <= hi]
        for i in range(0, len(part), 512):
            chunk = part[i:i + 512]
            for b, m in ((bs, mt), (max(1, bs // 4), mt // 2 if mt else 0), (1, 0)):
                try:
                    items = collect(model, tok, chunk, mst, device, bs=b, max_tokens=m)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            else:
                items = []
            for it in items:          # one scored question per eval row
                out[it["id"]] = it
    return out, {"rows": len(records), "over_cap": len(records) - len(keep), "cap": cap}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("old-val")
    a1.add_argument("--ckpt", required=True)
    a1.add_argument("--val", required=True)
    a1.add_argument("--expect", type=float, default=0.9595)
    a1.add_argument("--tol", type=float, default=0.03)
    a1.add_argument("--eval-max", type=int, default=800)
    a1.add_argument("--out", default="")
    a2 = sub.add_parser("heldout")
    a2.add_argument("--ckpt", required=True)
    a2.add_argument("--db", required=True)
    a2.add_argument("--db-meta", required=True)
    a2.add_argument("--w2c", required=True)
    a2.add_argument("--cap", type=int, default=16384)
    a2.add_argument("--out", required=True)
    for p_ in (a1, a2):
        p_.add_argument("--device", default="cuda", help="cpu only for a smoke test")
    a = ap.parse_args()
    import train_prism as tp
    from eval_prism import load_prism
    from openjev.data import read_jsonl
    model, tok, margs = load_prism(a.ckpt, a.device, "auto", int(a.device == "cuda"))
    if a.cmd == "old-val":
        val = tp.load_val(a.val, a.eval_max, margs.seed)
        m = tp.evaluate(model, tok, val, margs, a.device)
        res = {"ckpt": a.ckpt, "val": a.val, "acc": m["acc"], "nll": m["nll"], "n": m["n"],
               "expect": a.expect, "tol": a.tol, "ok": abs(m["nll"] - a.expect) <= a.tol}
        print(json.dumps({"old_val_check": res}), flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))
        sys.exit(0 if res["ok"] else 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"ckpt": a.ckpt}
    db = list(read_jsonl(a.db))
    raw = {json.loads(l)["id"]: json.loads(l) for l in open(a.db)}
    meta = {m["row_id"]: m for m in map(json.loads, open(a.db_meta))}
    items, st = run_items(model, tok, db, margs.max_state_tokens, a.cap, a.device)
    with open(out / "db_items.jsonl", "w") as f:
        for it in items.values():
            f.write(json.dumps(it) + "\n")
    res["decisionbench_heldout"] = {**score_db(items, raw, meta), "run": st}
    print(json.dumps({"decisionbench_heldout": res["decisionbench_heldout"]["overall"], "label": LABEL}), flush=True)
    w = list(read_jsonl(a.w2c))
    wraw = {json.loads(l)["id"]: json.loads(l) for l in open(a.w2c)}
    witems, wst = run_items(model, tok, w, margs.max_state_tokens, a.cap, a.device)
    with open(out / "w2c_items.jsonl", "w") as f:
        for row in w2c_rows(witems, wraw):
            f.write(json.dumps(row) + "\n")
    res["when2call_test"] = {**score_w2c(witems, wraw), "run": wst, "confusion": w2c_confusion(witems, wraw)}
    print(json.dumps({"when2call_test": res["when2call_test"]}), flush=True)
    (out / "scores.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
