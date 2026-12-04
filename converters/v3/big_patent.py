"""technical/patent_section <- NortheasternUniversity/big_patent TRAIN (CC-BY-4.0) -> data_v3/technical_patent_section/.

Bench recipe: state {"abstract": <abstract>}, 9 fixed candidates (CPC section names + descriptions, copied from
the bench rows), gold = the CPC letter config the patent belongs to (a..h, y). The letter -> label map is
derived from the bench rows' source_json (raw.section) and their gold labels. Bench abstracts are Qwen
paraphrases; we use the raw abstract. Instruction wording follows the bench's own distribution.
Reads only the `abstract` column of one train shard per letter (shard 1 when present; the bench drew from shard 0),
and still excludes bench shard:row pairs and bench abstract hashes. ~equal rows per letter.

    .venv/bin/python -I converters/v3/big_patent.py
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

REPO = "NortheasternUniversity/big_patent"
CAP, OVER = 8000, 9900


def main():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    df = c.bench_df()
    sub = c.bench_task(df, "candidate_selection/patent_section")
    ex = c.bench_exclusions(df)
    brow = sub.iloc[0].to_dict()
    cands0 = json.loads(brow["candidates_json"])
    pool_i = c.instr_pool(sub)
    lmap = {}
    for r in sub.itertuples():
        sec = json.loads(r.source_json)["source"]["raw"]["section"]
        g = next(cd for cd in json.loads(r.candidates_json) if cd["id"] == r.gold_candidate_id)
        assert lmap.setdefault(sec, g["id"]) == g["id"], sec
    assert len(lmap) == 9, lmap
    fs = HfFileSystem()
    recs, stats, pools = [], collections.Counter(), {}
    for letter, gid in sorted(lmap.items()):
        files = sorted(fs.glob(f"datasets/{REPO}/{letter}/train-*.parquet"))
        f = files[1] if len(files) > 1 else files[0]
        shard = f.rsplit("/", 1)[1]
        tbl = pq.ParquetFile(f, filesystem=fs).read(columns=["abstract"]).column("abstract").to_pylist()
        idx = list(range(len(tbl)))
        c.rng_for("patent", letter).shuffle(idx)
        kept = 0
        for i in idx:
            ab = (tbl[i] or "").strip()
            uid = f"{letter}/{shard}:{i}"
            if len(ab) < 80:
                stats["too_short"] += 1
            elif uid in ex["ids"] or c.h(ab) in ex["texts"]:
                stats["excluded_bench"] += 1
            elif kept < OVER // 9 + 1:
                kept += 1
                r2 = c.rng_for("patent-row", uid)
                recs.append(c.make_row(brow, row_id=f"patent-{uid}", instruction=c.pick(r2, pool_i),
                                       state={"abstract": ab[:3000]}, cands=cands0, gold_id=gid, repo=REPO, rng=r2))
        pools[letter] = {"shard": shard, "shard_rows": len(tbl)}
    c.rng_for("patent").shuffle(recs)
    labs = [cd["label"] for cd in cands0]
    c.finalize("technical_patent_section", recs, group=lambda r: r["id"], cap=CAP,
               target={l: 1 / 9 for l in labs},
               info={"task": brow["task_id"], "upstream": REPO, "split": "train (one shard per CPC letter, abstract column only)",
                     "licence": "cc-by-4.0", "url": "https://huggingface.co/datasets/NortheasternUniversity/big_patent",
                     "pool_full_train_split": 2414444, "shards_used": pools, "letter_to_label": lmap,
                     "excluded": dict(stats), "state": "raw abstract, <=3000 chars (bench: Qwen paraphrase)"})


if __name__ == "__main__":
    main()
