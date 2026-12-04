"""privacy/bounded_value <- nvidia/Nemotron-PII train (CC-BY-4.0) -> data_v3/privacy_bounded_value/.

Bench recipe (inferred from the 2,223 bench rows' source_json): one row per document; stratum = one PII
span label (underscores -> spaces); candidates = the document's UNIQUE span texts (id value-<i>, description
"Candidate value copied from the document."); gold = the text of the stratum's span. State = {"text": <doc>}.
Bench states are Qwen paraphrases of the raw text; we use the raw text (small style shift).
Instruction: the bench's own instruction wordings, as templates {S} where the bench wording contains the
attribute verbatim; strata mix follows the bench.

    .venv/bin/python -I converters/v3/nemotron_pii.py
"""
import ast
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

SLUG, REPO = "privacy_bounded_value", "nvidia/Nemotron-PII"
CAP, OVER = 8000, 10000
MAX_CANDS, MAX_CHARS = 20, 8000
# bench wordings that are specific to one kind of attribute (a person's field) are not reusable for others
TAIL = re.compile(r"\{S\}'?s? (address|number|id|identifier|name|code)", re.I)   # attribute head noun left over
PERSONAL = re.compile(r"individual|person|employee|customer|patient|user|people|candidate's|company|organi|client|owner|worker|holder", re.I)


def main():
    import pandas as pd
    df = c.bench_df()
    sub = c.bench_task(df, "candidate_selection/bounded_value")
    ex = c.bench_exclusions(df)
    brow = sub.iloc[0].to_dict()
    mix, tmpl = collections.Counter(), collections.Counter()
    for r in sub.itertuples():
        S = json.loads(r.source_json)["source"]["raw"]["stratum"]
        mix[S] += 1
        pat = r"\b" + re.escape(S) + r"\b"
        if len(re.findall(pat, r.instruction)) == 1 and not PERSONAL.search(r.instruction):
            t_ = re.sub(pat, "{S}", r.instruction)
            if not TAIL.search(t_):
                tmpl[re.sub(pat, "{S}", r.instruction).replace("{S}", "\x00", 1).replace("{", "{{").replace("}", "}}").replace("\x00", "{S}")] += 1
    tpl = (list(tmpl), list(tmpl.values()))
    up = pd.read_parquet(c.RAW / "nemotron" / "data" / "train-00000-of-00001.parquet",
                         columns=["uid", "text", "spans"])
    stats = collections.Counter()
    elig = collections.defaultdict(list)          # stratum -> [(uid, text, cand texts, gold text)]
    for uid, text, spans in zip(up.uid, up.text, up.spans):
        stats["docs"] += 1
        if uid in ex["ids"] or c.h(text) in ex["texts"]:
            stats["excluded_bench_uid_or_text"] += 1
            continue
        if len(text) > MAX_CHARS:
            stats["too_long"] += 1
            continue
        sp = spans if isinstance(spans, list) else ast.literal_eval(spans)
        texts = list(dict.fromkeys(str(s["text"]) for s in sp))
        if not 2 <= len(texts) <= MAX_CANDS:
            stats["bad_candidate_count"] += 1
            continue
        by_label = collections.defaultdict(set)
        by_text = collections.defaultdict(set)
        for s in sp:
            by_label[s["label"]].add(str(s["text"]))
            by_text[str(s["text"])].add(s["label"])
        for lab, vals in by_label.items():
            (v,) = vals if len(vals) == 1 else (None,)
            if v is None or len(by_text[v]) != 1 or lab.replace("_", " ") not in mix:
                stats["ambiguous_gold_skipped"] += 1
                continue
            elig[lab.replace("_", " ")].append((uid, text, texts, v))
    pool = sum(len(v) for v in elig.values())
    # draw: bench strata mix, one row per doc
    rng = c.rng_for("nemotron")
    for v in elig.values():
        rng.shuffle(v)
    used, picks = set(), []
    tot = sum(mix.values())
    for S, n in mix.items():
        want = round(OVER * n / tot)
        got = 0
        for uid, text, texts, v in elig.get(S, []):
            if uid in used:
                continue
            used.add(uid)
            picks.append((S, uid, text, texts, v))
            got += 1
            if got >= want:
                break
    rng.shuffle(picks)
    recs = []
    for S, uid, text, texts, v in picks:
        r2 = c.rng_for("nemotron-row", uid)
        cands = [{"description": "Candidate value copied from the document.", "id": f"value-{i}", "label": t,
                  "ordinal_value": None} for i, t in enumerate(texts)]
        gid = f"value-{texts.index(v)}"
        recs.append(c.make_row(brow, row_id=f"nemotron-{uid}:{S.replace(' ', '_')}",
                               instruction=c.pick(r2, tpl).format(S=S), state={"text": text},
                               cands=cands, gold_id=gid, repo=REPO, rng=r2))
    c.finalize(SLUG, recs, group=lambda r: r["id"].split(":")[0], cap=CAP, info={
        "task": brow["task_id"], "upstream": REPO, "split": "train", "licence": "cc-by-4.0",
        "url": "https://huggingface.co/datasets/nvidia/Nemotron-PII",
        "pool_rows_eligible_doc_x_stratum": pool, "pool_docs": stats["docs"],
        "excluded": dict(stats), "state": "raw document text (bench used Qwen paraphrase)",
        "strata_in_bench": len(mix), "n_instruction_templates": len(tmpl)})


if __name__ == "__main__":
    main()
