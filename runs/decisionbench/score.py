"""Score OpenJev items.jsonl (from the Kaggle notebook) on the DecisionBench subsample.

    python runs/decisionbench/score.py --items runs/decisionbench/kaggle_out/out/items.jsonl [--out FILE]

Per task: n sampled, n scored, acc (supported-only), official acc (unsupported = wrong),
soft-label nll (-sum gold_p log p, as the board), 15-bin equal-width top-label ECE (as the
board), majority baseline, chance, chance-normalized score. Overall estimates weight
each task by its full row count (micro accuracy over 23,900 rows, the board's metric).
Writes --out (default runs/decisionbench/scores.json; one file per run/checkpoint, issue #20) and prints the views.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

D = Path(__file__).parent


def softmax(x):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def ece_equal_width(conf, correct, bins=15):
    if not conf:
        return float("nan")
    tot, n = 0.0, len(conf)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if (lo < c <= hi) or (b == 0 and c == 0)]
        if idx:
            tot += len(idx) / n * abs(sum(conf[i] for i in idx) / len(idx)
                                      - sum(correct[i] for i in idx) / len(idx))
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", default=str(D / "scores.json"),
                    help="scores file; give one per run (e.g. build/repro/<run id>/eval/db_zeroshot_scores.json)")
    a = ap.parse_args()
    full = collections.Counter(json.loads(l)["task_id"] for l in open(D / "decisionbench.meta.jsonl"))
    meta = {m["row_id"]: m for m in map(json.loads, open(D / "decisionbench.sub.meta.jsonl"))}
    recs = {r["id"]: r for r in map(json.loads, open(D / "decisionbench.sub.jsonl"))}
    items = {}
    for l in open(a.items):
        it = json.loads(l)
        items[it["id"]] = it                       # last write wins (no duplicates expected)
    by = collections.defaultdict(list)
    for rid, m in meta.items():
        by[m["task_id"]].append(rid)
    tasks = {}
    for t, rids in sorted(by.items()):
        n = len(rids)
        conf, corr, nll = [], [], []
        gold_vals = collections.Counter()
        chance = sum(1 / meta[r]["candidate_count"] for r in rids) / n
        for r in rids:
            ans = next(iter(recs[r]["answers"].values()))
            gold_vals[json.dumps(ans)] += 1
            it = items.get(r)
            if it is None:
                continue
            p = softmax(it["logits"])
            k = max(range(len(p)), key=p.__getitem__)
            conf.append(p[k])
            corr.append(float(k == it["target"]))
            nll.append(-sum(g * math.log(max(pi, 1e-12)) for g, pi in zip(meta[r]["gold_probs"], p)))
        s = len(corr)
        acc = sum(corr) / s if s else float("nan")
        off = sum(corr) / n
        maj = gold_vals.most_common(1)[0][1] / n
        tasks[t] = {"task_name": t.split("/")[-1], "primitive": meta[rids[0]]["primitive"],
                    "rows_full": full[t], "n_sampled": n, "n_scored": s, "acc": acc,
                    "acc_official": off, "nll": sum(nll) / s if s else float("nan"),
                    "ece": ece_equal_width(conf, corr), "majority": maj, "chance": chance,
                    "chance_norm": (off - chance) / (1 - chance),
                    "contaminated": meta[rids[0]]["contaminated"],
                    "reasoning": meta[rids[0]]["reasoning_required"]}

    def overall(sel, key="acc_official"):
        ts = [t for t in tasks.values() if sel(t) and not math.isnan(t[key])]
        N = sum(t["rows_full"] for t in ts)
        nk = "n_sampled" if key == "acc_official" else "n_scored"
        est = sum(t["rows_full"] * t[key] for t in ts) / N
        var = sum((t["rows_full"] / N) ** 2 * t[key] * (1 - t[key]) / max(t[nk], 1)
                  * (1 - t[nk] / t["rows_full"]) for t in ts)
        return {"acc": round(est, 4), "se2": round(2 * math.sqrt(var), 4), "rows": N, "tasks": len(ts)}

    views = {
        "official_style_all": overall(lambda t: True),
        "supported_only_all": overall(lambda t: True, "acc"),
        "official_style_no_contam": overall(lambda t: not t["contaminated"]),
        "supported_only_no_contam": overall(lambda t: not t["contaminated"], "acc"),
        "official_style_suite_no_reasoning": overall(lambda t: not t["reasoning"]),
        "official_style_contam_only": overall(lambda t: t["contaminated"]),
    }
    # Board comparison keyed by task_name (the two route and two workflow_decision tasks merge).
    ref = json.loads((D / "leaderboard_ref.json").read_text())
    by_name = collections.defaultdict(list)
    for t in tasks.values():
        by_name[t["task_name"]].append(t)
    ours_name = {k: sum(t["rows_full"] * t["acc_official"] for t in v) / sum(t["rows_full"] for t in v)
                 for k, v in by_name.items()}
    rows_name = {k: sum(t["rows_full"] for t in v) for k, v in by_name.items()}
    board = {}
    for m, r in ref.items():
        def micro(excl=()):
            ks = [k for k in rows_name if k not in excl]
            N = sum(rows_name[k] for k in ks)
            return sum(r["tasks"].get(k, {}).get("acc", 0) * (r["tasks"].get(k, {}).get("rows") or 0)
                       for k in ks) / N
        board[m] = {"overall": round(r["overall"]["primary_accuracy"], 4),
                    "recomputed": round(micro(), 4), "no_contam": round(micro(("route",)), 4),
                    "nll": r["overall"]["mean_negative_log_likelihood"],
                    "ece": r["overall"]["expected_calibration_error"]}
    out = {"tasks": tasks, "views": views, "by_task_name": ours_name, "board": board,
           "items_scored": len(items)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(views, indent=1))
    print(json.dumps(board, indent=1))


if __name__ == "__main__":
    main()
