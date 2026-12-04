"""multi_hop/musique-multihop-answer and musique-evidence-sufficiency <- dgslibisey/MuSiQue TRAIN (CC-BY-4.0).

Bench recipe (bench rows' source_json/state): all 20 paragraphs of the question are kept, in dataset order,
as state {"passages":[{"text","title"}], "question"}. answer: 4 candidates = gold + intermediate-hop answers
+ non-supporting paragraph titles (the bench sometimes also keeps gold aliases as distractors; we drop aliases so
the answer stays unique). sufficiency: 50/50, "complete supporting chain" (20 paragraphs) vs "one required
supporting paragraph removed" (19); the two candidates are copied from the bench rows.
Questions already rendered by data_v2/public_reasoning (musique.{train,val}.jsonl) are excluded so the
rows are new questions, not re-renders. The same remaining question pool feeds both tasks (different tasks,
different formats); train/val is grouped by question id.

    .venv/bin/python -I converters/v3/musique.py
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

REPO = "dgslibisey/MuSiQue"
URL = "https://huggingface.co/datasets/dgslibisey/MuSiQue"
LIC = "CC-BY-4.0 (https://github.com/stonybrooknlp/musique#data)"


def main():
    df = c.bench_df()
    ex = c.bench_exclusions(df)
    ans_sub = c.bench_task(df, "musique-multihop-answer")
    suf_sub = c.bench_task(df, "musique-evidence-sufficiency")
    ans_row, suf_row = ans_sub.iloc[0].to_dict(), suf_sub.iloc[0].to_dict()
    ans_instr, suf_instr = ans_row["instruction"], suf_row["instruction"]
    cand_by_label = {}
    for r in suf_sub.head(20).itertuples():
        for cd in json.loads(r.candidates_json):
            cand_by_label[cd["label"]] = cd
    yes = next(v for k, v in cand_by_label.items() if k.startswith("Yes"))
    no = next(v for k, v in cand_by_label.items() if k.startswith("No"))
    used_v2 = set()
    for f in ("musique.train.jsonl", "musique.val.jsonl"):
        for l in open(c.V2_DIR / "public_reasoning" / f):
            used_v2.add(json.loads(l)["id"].split("-", 2)[2])
    rows = [json.loads(l) for l in open(c.V2_DIR / "raw" / "musique" / "musique_ans_v1.0_train.jsonl")]
    stats = collections.Counter(total=len(rows))
    pool = []
    for r in rows:
        if not r.get("answerable", True):
            stats["unanswerable"] += 1
        elif r["id"] in ex["ids"]:
            stats["excluded_bench_id"] += 1
        elif r["id"] in used_v2:
            stats["excluded_already_in_data_v2"] += 1
        else:
            pool.append(r)
    stats["pool"] = len(pool)
    rng = c.rng_for("musique-v3")
    rng.shuffle(pool)

    def state(r, drop=None):
        ps = [p for p in r["paragraphs"] if p["idx"] != drop]
        return {"passages": [{"text": p["paragraph_text"], "title": p["title"]} for p in ps],
                "question": r["question"].strip()}

    ans, suf = [], []
    for r in pool:
        q = r["question"].strip()
        r2 = c.rng_for("musique-row", r["id"])
        gold = r["answer"].strip()
        alias = {gold.lower(), *(a.strip().lower() for a in (r.get("answer_aliases") or []))}
        inter = [d["answer"].strip() for d in r["question_decomposition"][:-1]]
        inter = [x for x in dict.fromkeys(inter) if x and x.lower() not in alias]
        sup = {p["idx"] for p in r["paragraphs"] if p["is_supporting"]}
        titles = [p["title"].strip() for p in r["paragraphs"] if not p["is_supporting"]]
        titles = [t for t in dict.fromkeys(titles) if t and t.lower() not in alias
                  and t.lower() not in {i.lower() for i in inter}]
        r2.shuffle(inter)
        r2.shuffle(titles)
        others = (inter[:3] + titles)[:3]
        if len(others) < 3:
            stats["skip_few_candidates"] += 1
        else:
            cands = [{"description": None, "id": f"c{i:03d}", "label": t, "ordinal_value": None}
                     for i, t in enumerate([gold, *others])]
            ans.append(c.make_row(ans_row, row_id=f"musique-answer-{r['id']}", instruction=ans_instr,
                                  state=state(r), cands=cands, gold_id="c000", repo=REPO, rng=r2))
        # sufficiency: alternate by hash so the mix is 50/50 whatever the pool order
        missing = int(c.h(r["id"])[:4], 16) % 2 == 0 and sup
        drop = r2.choice(sorted(sup)) if missing else None
        suf.append(c.make_row(suf_row, row_id=f"musique-suff-{r['id']}:{'missing-hop' if missing else 'complete'}",
                              instruction=suf_instr, state=state(r, drop), cands=[yes, no],
                              gold_id=no["id"] if missing else yes["id"], repo=REPO, rng=r2))
    base = {"upstream": REPO, "split": "train (musique_ans_v1.0_train.jsonl)", "licence": LIC, "url": URL,
            "pool_questions_after_exclusion": len(pool), "excluded": dict(stats),
            "state": "raw paragraphs, all kept, dataset order (bench rows: same structure)"}
    grp = lambda r: r["id"].split(":")[0].split("-", 2)[2]  # noqa: E731
    c.finalize("multi_hop_musique_answer", ans, group=grp, cap=8000,
               info={**base, "task": ans_row["task_id"], "candidates": "gold + intermediate answers + non-supporting titles; aliases dropped"})
    c.finalize("multi_hop_musique_evidence", suf, group=grp, cap=8000, target={"True": 0.5, "False": 0.5},
               info={**base, "task": suf_row["task_id"], "recipe": "50% one supporting paragraph removed"})


if __name__ == "__main__":
    main()
