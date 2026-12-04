"""web/relevance <- MIRACL English (miracl/miracl qrels + miracl/miracl-corpus, both Apache-2.0 on the HF cards)
-> data_v3/web_relevance/.

Bench recipe (2,222 rows, upstream Tevatron/msmarco-passage, skipped here for the NC MS MARCO terms): binary question,
state {"candidate_passage": {"docid", "text", "title"}, "query": q}, 2 fixed candidates (true "Relevant" / false
"Not relevant", copied from the bench rows), gold = relevant. Bench prior 1,090 true / 1,132 false (49.05%); the
bench's negatives are topically close passages that do not answer the query.

Here: one row per (query, judged passage). Positives = MIRACL judged relevant (label 1: the passage contains the
answer), hard negatives = MIRACL judged NON-relevant (label 0) passages of the same query (they were pooled from
BM25 / dense retrievers, so they are topical but do not answer). At most 2 positives and 2 negatives per query,
passages <= 900 chars (the bench 95th percentile is ~785 chars of state), labels 49% true. Queries come from the
English train + dev qrels; train/val are split by query (finalize()). Instruction wording is sampled from the
bench's own instruction distribution. Exclusions: any query or passage text that appears in a bench row, then the
v2 MinHash held-out dedupe.

Corpus download (5 GB, 66 shards of the Wikipedia passage corpus) goes to data_v3/raw/miracl/ (gitignored); only the
~38k judged passages are kept in memory.

    .venv/bin/python -I converters/v3/web_relevance.py
"""
import collections
import gzip
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

REPO = "miracl/miracl"
HF = "https://huggingface.co/datasets"
QR = c.RAW / "miracl" / "qrels"
CORPUS = c.RAW / "miracl" / "corpus"
CAP, PER_QUERY, MAXCH = 8400, 2, 900          # 8,000 train + 400 val
SHARDS = 66


def fetch(url, dst):
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, str(dst) + ".part")
    Path(str(dst) + ".part").rename(dst)


def download():
    jobs = []
    for s in ("train", "dev"):
        jobs.append((f"{HF}/miracl/miracl/resolve/main/miracl-v1.0-en/qrels/qrels.miracl-v1.0-en-{s}.tsv", QR / f"en-{s}.tsv"))
        jobs.append((f"{HF}/miracl/miracl/resolve/main/miracl-v1.0-en/topics/topics.miracl-v1.0-en-{s}.tsv", QR / f"topics-en-{s}.tsv"))
    for i in range(SHARDS):
        jobs.append((f"{HF}/miracl/miracl-corpus/resolve/main/miracl-corpus-v1.0-en/docs-{i}.jsonl.gz", CORPUS / f"docs-{i}.jsonl.gz"))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: fetch(*j), jobs))


def main():
    download()
    df = c.bench_df()
    sub = c.bench_task(df, "binary_classification/relevance")
    ex = c.bench_exclusions(df)
    brow = sub.iloc[0].to_dict()
    cands0 = json.loads(brow["candidates_json"])
    pool = c.instr_pool(sub)
    prior_true = float((sub.gold_candidate_id == "true").mean())

    topics, pairs = {}, collections.defaultdict(lambda: ([], []))
    for s in ("train", "dev"):
        for l in open(QR / f"topics-en-{s}.tsv", encoding="utf-8"):
            qid, q = l.rstrip("\n").split("\t", 1)
            topics[f"{s}:{qid}"] = q
        for l in open(QR / f"en-{s}.tsv"):
            qid, _, did, lab = l.split()
            pairs[f"{s}:{qid}"][int(lab)].append(did)
    need = {d for neg, pos in pairs.values() for d in neg + pos}
    psg = {}
    for i in range(SHARDS):
        with gzip.open(CORPUS / f"docs-{i}.jsonl.gz", "rt", encoding="utf-8") as f:
            for l in f:
                if '"docid": "' in l:
                    d = json.loads(l)
                    if d["docid"] in need:
                        psg[d["docid"]] = d
    stats = collections.Counter(judged_pairs=sum(len(a) + len(b) for a, b in pairs.values()), found=len(psg))
    cand = {True: [], False: []}
    for qk in sorted(pairs):
        q = topics[qk]
        if c.h(q) in ex["texts"]:
            stats["excluded_bench_query"] += 1
            continue
        r = c.rng_for("miracl-q", qk)
        for lab in (0, 1):
            ds = [d for d in pairs[qk][lab] if d in psg and len(psg[d]["text"]) <= MAXCH
                  and c.h(psg[d]["text"]) not in ex["texts"] and d not in ex["ids"]]
            stats[f"avail_{'pos' if lab else 'neg'}"] += len(ds)
            r.shuffle(ds)
            cand[bool(lab)] += [(qk, q, d) for d in ds[:PER_QUERY]]
    n_true = round(CAP * 1.06 * prior_true)       # oversample a little, finalize() trims to the target
    n_false = round(CAP * 1.06 * (1 - prior_true))
    rr = c.rng_for("miracl-pick")
    picks = []
    for lab, n in ((True, n_true), (False, n_false)):
        lst = cand[lab]
        rr.shuffle(lst)
        picks += [(lab,) + t for t in lst[:n]]
    rr.shuffle(picks)
    recs = []
    for lab, qk, q, d in picks:
        r2 = c.rng_for("miracl-row", qk, d)
        p = psg[d]
        state = {"candidate_passage": {"docid": d, "text": p["text"].strip(), "title": p["title"].strip()}, "query": q.strip()}
        recs.append(c.make_row(brow, row_id=f"miracl-{qk.replace(':', '_')}-{d}", instruction=c.pick(r2, pool), state=state,
                               cands=cands0, gold_id="true" if lab else "false", repo=REPO, rng=r2, keep_order=True))
    c.finalize("web_relevance", recs, group=lambda r: r["state"].rsplit("\nquery: ", 1)[-1], cap=CAP,
               target={True: prior_true, False: 1 - prior_true},
               info={"task": brow["task_id"], "upstream": REPO, "licence": "apache-2.0 (HF cards of miracl/miracl and miracl/miracl-corpus); "
                     "passages are Wikipedia text (CC BY-SA 3.0)", "url": "https://huggingface.co/datasets/miracl/miracl",
                     "bench_prior_true": prior_true, "per_query_cap": PER_QUERY, "max_passage_chars": MAXCH, "pool": dict(stats)})


if __name__ == "__main__":
    main()
