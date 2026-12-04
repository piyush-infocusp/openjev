"""ecommerce/relevance_score <- tasksource/esci TRAIN (apache-2.0) -> data_v3/ecommerce_relevance_score/.

Bench recipe: state {"product": {brand, bullet_points, color, description, title}, "query": q}, 4 fixed
candidates Exact / Substitute / Complement / Irrelevant (copied from the bench rows), gold = esci_label.
Bench states are Qwen paraphrases (queries become long sentences); we use the raw ESCI fields (raw queries
are short keyword strings: a style shift, noted in MIX_v3.md). Instruction wording follows the bench's own
distribution per locale (English / Spanish / Japanese pools). Labels balanced 25% each. At most 3 rows per query.
Bench source_ids are ESCI example_id; we also drop any query whose normalised text appears in a bench row.
Uses one train shard (shard 3 of 11, 184k rows); the full train split is 2.03M rows.

    .venv/bin/python -I converters/v3/esci.py
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

REPO = "tasksource/esci"
SHARD = "train-00003-of-00011-986bc53b83688d99.parquet"
CAP, OVER, PER_QUERY = 8000, 10400, 3  # per (query, label)
JP = re.compile(r"[぀-ヿ一-鿿]")
ES = re.compile(r"artículo|Evaluar|Evalú|solicitud de compra|búsqueda de compra|comprador")


def clip(s, n):
    if s is None or not str(s).strip():
        return None
    s = str(s).strip()
    return s if len(s) <= n else s[:n - 1].rstrip() + "…"


def main():
    import pandas as pd
    df = c.bench_df()
    sub = c.bench_task(df, "candidate_selection/relevance_score")
    ex = c.bench_exclusions(df)
    brow = sub.iloc[0].to_dict()
    cands0 = json.loads(brow["candidates_json"])
    cid = {cd["label"].lower(): cd for cd in cands0}
    pools = {"jp": ([], []), "es": ([], []), "us": ([], [])}
    for k, v in sub.instruction.value_counts().items():
        loc = "jp" if JP.search(k) else "es" if ES.search(k) else "us"
        pools[loc][0].append(k)
        pools[loc][1].append(v)
    share = {k: sum(v[1]) / len(sub) for k, v in pools.items()}
    up = pd.read_parquet(c.RAW / "esci" / "data" / SHARD, columns=[
        "example_id", "query", "query_id", "product_locale", "esci_label", "product_title",
        "product_description", "product_bullet_point", "product_brand", "product_color"])
    stats = collections.Counter(shard_rows=len(up))
    up = up.sample(frac=1.0, random_state=c.SEED)
    per_q, by_label = collections.Counter(), collections.defaultdict(list)
    loc_ct = collections.Counter(up.product_locale)
    seen = set()
    for r in up.itertuples():
        if r.example_id in seen:
            stats["duplicate_example_id"] += 1
        elif str(r.example_id) in ex["ids"]:
            stats["excluded_bench_example_id"] += 1
        elif c.h(r.query) in ex["texts"]:
            stats["excluded_bench_query_text"] += 1
        elif r.esci_label.lower() not in cid or not r.product_title:
            stats["skipped_label_or_title"] += 1
        elif per_q[(r.query_id, r.esci_label)] >= PER_QUERY:
            stats["skipped_query_cap"] += 1
        else:
            seen.add(r.example_id)
            per_q[(r.query_id, r.esci_label)] += 1
            by_label[(r.esci_label.lower(), r.product_locale)].append(r)
    pool = sum(len(v) for v in by_label.values())
    picks = []
    for lab in cid:                       # per label: locale mix follows the bench instruction-language share
        for loc, sh in share.items():
            picks += by_label[(lab, loc)][: round(OVER / 4 * sh)]
    c.rng_for("esci").shuffle(picks)
    recs = []
    for r in picks:
        r2 = c.rng_for("esci-row", r.example_id)
        loc = r.product_locale if r.product_locale in pools and pools[r.product_locale][0] else "us"
        state = {"product": {"brand": clip(r.product_brand, 200), "bullet_points": clip(r.product_bullet_point, 1200),
                             "color": clip(r.product_color, 200), "description": clip(r.product_description, 1200),
                             "title": clip(r.product_title, 250)}, "query": r.query.strip()}
        recs.append(c.make_row(brow, row_id=f"esci-{r.example_id}", instruction=c.pick(r2, pools[loc]),
                               state=state, cands=cands0, gold_id=cid[r.esci_label.lower()]["id"], repo=REPO, rng=r2))
    c.finalize("ecommerce_relevance_score", recs, group=lambda r: r["state"].rsplit("\nquery: ", 1)[1], cap=CAP,
        target={cd["label"]: 0.25 for cd in cands0},
        info={"task": brow["task_id"], "upstream": REPO, "split": f"train shard {SHARD}", "licence": "apache-2.0",
              "url": "https://huggingface.co/datasets/tasksource/esci",
              "pool_rows_in_shard_after_exclusion": pool, "pool_full_train_split": 2027874,
              "locale_counts_in_shard": dict(loc_ct), "bench_instruction_language_share": share,
              "excluded": dict(stats), "state": "raw ESCI fields (bench: Qwen paraphrase)"})


if __name__ == "__main__":
    main()
