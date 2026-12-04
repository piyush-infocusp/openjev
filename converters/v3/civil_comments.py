"""online_safety/contains_threat <- google/civil_comments TRAIN (CC0-1.0) -> data_v3/online_safety_contains_threat/.
Also documents why toxicity_severity is SKIPPED (data_v3/online_safety_toxicity_severity/build_report.json).

Bench recipe (bench rows' source_json): state {"text": <comment>}, candidates Yes/No copied from the bench rows,
gold = Yes iff the raw `threat` score >= 0.5 (bench: every No has threat <= 0.4, every Yes >= 0.6). Bench states are Qwen
paraphrases; we use the raw comment.

Label prior: the bench is 2 Yes / 1,122 No (0.18%). TRAIN is deliberately ~30% Yes (threat >= 0.5) so the
model sees enough positives. VAL follows the bench prior (val.jsonl, 400 rows, 1 Yes) and, because that
has almost no positives, a second file val_balanced.jsonl (400 rows, 30% Yes) is written for a usable signal.
train / val / val_balanced are disjoint. Exclusion: bench shard:row ids and normalised text hashes of BOTH civil
tasks (contains_threat + toxicity_severity).

toxicity_severity is skipped: its bench gold label is statistically independent of every civil_comments
score (see the report), so no label function exists to reproduce; bucketing `toxicity` would invent labels
that disagree with the bench.

    .venv/bin/python -I converters/v3/civil_comments.py
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

REPO = "google/civil_comments"
SHARDS = ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]
N_TRAIN, N_VAL, POS_TRAIN, POS_VAL_BAL = 7200, 400, 0.30, 0.30


def severity_report(df, up_text_to_scores):
    sub = c.bench_task(df, "ordinal_scoring/toxicity_severity")
    import numpy as np
    rows = []
    for r in sub.itertuples():
        raw = json.loads(r.source_json)["source"]["raw"]
        g = next(x["label"] for x in json.loads(r.candidates_json) if x["id"] == r.gold_candidate_id)
        rows.append((g, raw["toxicity"], raw["threat"]))
    by = collections.defaultdict(list)
    for g, t, th in rows:
        by[g].append(t)
    gm = {g: {"n": len(v), "mean_toxicity": round(float(np.mean(v)), 4), "frac_toxicity_0": round(float(np.mean(np.array(v) == 0)), 3)}
          for g, v in by.items()}
    allv = np.concatenate([np.array(v) for v in by.values()])
    labels = np.concatenate([[i] * len(v) for i, v in enumerate(by.values())])
    ss_b = sum(len(v) * (np.mean(v) - allv.mean()) ** 2 for v in by.values())
    ss_t = ((allv - allv.mean()) ** 2).sum()
    d = c.OUT / "online_safety_toxicity_severity"
    d.mkdir(parents=True, exist_ok=True)
    (d / "build_report.json").write_text(json.dumps({
        "task": sub.iloc[0].task_id, "status": "SKIPPED: bench gold labels are not a function of the upstream scores",
        "evidence": {"bench_rows": len(sub), "per_gold_label": gm,
                     "eta_squared_toxicity_vs_gold": round(float(ss_b / ss_t), 5),
                     "note": "Severe rows have the LOWEST mean toxicity; Not-toxic rows include toxicity up to 0.91; "
                             "all 1,098 bench texts matched upstream and toxicity equals the upstream value, "
                             "and no other column (severe_toxicity, obscene, threat, insult, identity_attack, "
                             "sexual_explicit) separates the labels either. Labels look class-balanced at random."},
        "licence": "cc0-1.0", "url": "https://huggingface.co/datasets/google/civil_comments", "rows_written": 0}, indent=1))


def main():
    import pandas as pd
    df = c.bench_df()
    sub = c.bench_task(df, "binary_classification/contains_threat")
    ex = c.bench_exclusions(df)       # covers both civil tasks (any bench row)
    brow = sub.iloc[0].to_dict()
    cands0 = json.loads(brow["candidates_json"])
    pool_i = c.instr_pool(sub)
    yes = next(cd for cd in cands0 if cd["label"] == "Yes")
    no = next(cd for cd in cands0 if cd["label"] == "No")
    bench_pos = int((sub.gold_candidate_id == yes["id"]).sum())
    stats = collections.Counter()
    pos, neg = [], []
    for sh in SHARDS:
        up = pd.read_parquet(c.RAW / "civil" / "data" / sh, columns=["text", "threat"])
        for i, (t, th) in enumerate(zip(up.text, up.threat)):
            stats["rows"] += 1
            uid = f"{sh}:{i}"
            if uid in ex["ids"] or c.h(t) in ex["texts"]:
                stats["excluded_bench"] += 1
            elif len(t.strip()) < 3:
                stats["too_short"] += 1
            else:
                (pos if th >= 0.5 else neg).append((uid, t.strip(), th))
    stats["pool_pos"], stats["pool_neg"] = len(pos), len(neg)
    rng = c.rng_for("civil")
    rng.shuffle(pos)
    rng.shuffle(neg)

    def mk(item, tag):
        uid, t, th = item
        r2 = c.rng_for("civil-row", uid)
        return c.make_row(brow, row_id=f"civil-{uid}", instruction=c.pick(r2, pool_i), state={"text": t},
                          cands=cands0, gold_id=(yes if th >= 0.5 else no)["id"], repo=REPO, rng=r2)

    n_vp = max(1, round(N_VAL * bench_pos / len(sub)))
    n_vb = round(N_VAL * POS_VAL_BAL)
    n_tp = round(N_TRAIN * POS_TRAIN)
    sizes = {"val": (n_vp, N_VAL - n_vp), "val_balanced": (n_vb, N_VAL - n_vb), "train": (n_tp, N_TRAIN - n_tp)}
    idx = c.heldout_index()
    out, ip, ineg, removed = {}, 0, 0, collections.Counter()
    for name, (a, b) in sizes.items():            # disjoint slices, oversampled 25% then deduped vs held-out
        rows = []
        for src, k, ptr in ((pos, a, "p"), (neg, b, "n")):
            got, start = [], ip if ptr == "p" else ineg
            j = start
            while len(got) < k and j < len(src):
                rec = mk(src[j], name)
                j += 1
                d = idx.is_dup(rec["state"])
                if d:
                    removed[d] += 1
                else:
                    got.append(rec)
            if ptr == "p":
                ip = j
            else:
                ineg = j
            rows += got
        rng.shuffle(rows)
        out[name] = rows
    d = c.OUT / "online_safety_contains_threat"
    d.mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        with open(d / f"{name}.jsonl", "w") as f:
            for r in rows:
                c.v2.check(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = {"task": brow["task_id"], "upstream": REPO, "split": "train (2 shards)", "licence": "cc0-1.0",
           "url": "https://huggingface.co/datasets/google/civil_comments",
           "label_rule": "Yes iff threat >= 0.5 (consistent with all 1,124 bench rows)",
           "bench_prior": {"yes": bench_pos, "no": len(sub) - bench_pos},
           "pool_after_exclusion": {"yes": len(pos), "no": len(neg)}, "excluded": dict(stats),
           "removed_vs_heldout": dict(removed),
           "rows_train": len(out["train"]), "rows_val": len(out["val"]), "rows_val_balanced": len(out["val_balanced"]),
           "label_dist_train": dict(collections.Counter(str(c.label_of(r)) for r in out["train"])),
           "label_dist_val": dict(collections.Counter(str(c.label_of(r)) for r in out["val"])),
           "label_dist_val_balanced": dict(collections.Counter(str(c.label_of(r)) for r in out["val_balanced"])),
           "choice": "train ~30% Yes (bench 0.18%); val at the bench prior; val_balanced ~30% Yes",
           "state": "raw comment (bench: Qwen paraphrase)"}
    (d / "build_report.json").write_text(json.dumps(rep, indent=1))
    print({k: rep[k] for k in rep if k.startswith(("rows", "label_dist", "pool", "removed"))})
    severity_report(df, None)


if __name__ == "__main__":
    main()
