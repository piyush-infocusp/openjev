"""route (candidate_selection) <- banking77 TRAIN (CC-BY-4.0) and clinc_oos `plus` TRAIN (CC-BY-3.0), in the bench format.

Bench recipe (both variants): state {"text": utterance}, candidates = every intent of the dataset (77 banking77; 151 clinc =
150 intents + `oos`) with id = the upstream label name (banking77 keeps its odd capitals), label = Title Case, description
"Customer support requests about <intent>." (financial) / "Assistant requests about <intent>." (general_assistant),
candidate order shuffled per row, gold = the label name. The candidate dicts are copied from a real bench row; instructions are
sampled from the bench instruction distribution of the variant. Bench states are Qwen paraphrases of the raw utterance; we use
the raw upstream utterance (small style shift). The bench takes banking77 mostly from train and clinc `plus` from test (902) and
train (175); we use TRAIN only and drop every utterance whose normalised text appears in ANY of the 23,900 bench rows
(raw source text and every state string). Classes are sampled round-robin (the bench is ~uniform per class).

    .venv/bin/python -I converters/v3/route_intents.py
Download first (done by this script if missing): PolyAI/banking77, clinc/clinc_oos plus -> data_v3/raw/.
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

N_TRAIN, N_VAL = 6000, 300
VARIANTS = {
    "route_financial": dict(prefix="financial/routing_triage", repo="PolyAI/banking77", licence="cc-by-4.0",
                            idprefix="b77", file="banking77/data/train-00000-of-00001.parquet", col="label",
                            readme="banking77/README.md", cfg=None),
    "route_general_assistant": dict(prefix="general_assistant/routing_triage", repo="clinc/clinc_oos", licence="cc-by-3.0",
                                    idprefix="clinc", file="clinc/plus/train-00000-of-00001.parquet", col="intent",
                                    readme="clinc/README.md", cfg="plus"),
}


def class_names(readme: Path, cfg):
    import yaml
    txt = readme.read_text()
    meta = yaml.safe_load(txt.split("---")[1])
    info = meta["dataset_info"]
    if isinstance(info, list):
        info = next(i for i in info if i["config_name"] == cfg)
    feat = next(f for f in info["features"] if f["name"] in ("label", "intent"))
    names = feat["dtype"]["class_label"]["names"]
    return [names[k] if k in names else names[str(k)] for k in sorted(map(int, names))]


def ensure_raw():
    from huggingface_hub import snapshot_download
    if not (c.RAW / "banking77" / "data").exists():
        snapshot_download("PolyAI/banking77", repo_type="dataset", local_dir=str(c.RAW / "banking77"))
    if not (c.RAW / "clinc" / "plus").exists():
        snapshot_download("clinc/clinc_oos", repo_type="dataset", local_dir=str(c.RAW / "clinc"),
                          allow_patterns=["plus/*", "README.md"])


def main():
    import pandas as pd
    ensure_raw()
    df = c.bench_df()
    ex = c.bench_exclusions(df)
    texts = set(ex["texts"])
    for sj in df.state_json:                     # every state string of every bench row (paraphrases included)
        def walk(o):
            if isinstance(o, dict):
                [walk(v) for v in o.values()]
            elif isinstance(o, list):
                [walk(v) for v in o]
            elif isinstance(o, str) and len(o) >= 3:
                texts.add(c.h(o))
        walk(json.loads(sj))
    idx = c.heldout_index()
    for slug, v in VARIANTS.items():
        sub = df[df.task_id.str.startswith(v["prefix"]) & df.task_id.str.endswith("/route")]
        brow = sub.iloc[0].to_dict()
        cands0 = json.loads(brow["candidates_json"])
        names = class_names(c.RAW / v["readme"], v["cfg"])
        assert sorted(names) == sorted(cd["id"] for cd in cands0), (set(names) ^ {cd["id"] for cd in cands0})
        cid = {cd["id"]: cd for cd in cands0}
        pool = c.instr_pool(sub)
        up = pd.read_parquet(c.RAW / v["file"])
        stats = collections.Counter(upstream_rows=len(up))
        if v["cfg"] == "plus":                   # confirm the bench used clinc `plus` train: source_row -> same text
            chk = ok = 0
            for r in sub.itertuples():
                s = json.loads(r.source_json)["source"]
                if s["split"] == "train":
                    chk += 1
                    ok += up.text.iloc[s["raw"]["source_row"]] == s["raw"]["text"]
            stats["bench_train_rows_matching_plus_train"] = f"{ok}/{chk}"
            assert ok == chk, (ok, chk)
        by = collections.defaultdict(list)
        seen = set()
        for r in up.sample(frac=1.0, random_state=c.SEED).itertuples():
            t = r.text.strip()
            hh = c.h(t)
            if hh in texts:
                stats["excluded_bench_text"] += 1
            elif hh in seen:
                stats["duplicate_text"] += 1
            elif not t:
                stats["empty"] += 1
            else:
                seen.add(hh)
                by[names[getattr(r, v["col"])]].append(t)
        pool_n = sum(len(x) for x in by.values())
        want = N_TRAIN + N_VAL
        picks, k = [], 0
        order = sorted(by)
        while len(picks) < int(want * 1.06) and any(len(by[n]) > k for n in order):   # round-robin over classes
            for n in order:
                if len(by[n]) > k:
                    picks.append((n, by[n][k]))
            k += 1
        c.rng_for(slug, "order").shuffle(picks)
        keep = []
        for n, t in picks:
            if idx.is_dup(f"text: {t}"):
                stats["removed_vs_heldout"] += 1
                continue
            keep.append((n, t))
        keep = keep[:want]
        assert len(keep) == want, len(keep)
        recs = []
        for i, (n, t) in enumerate(keep):
            rng = c.rng_for(slug, "row", i)
            recs.append(c.make_row(brow, row_id=f"{v['idprefix']}-{c.h(t)[:16]}", instruction=c.pick(rng, pool),
                                   state={"text": t}, cands=cands0, gold_id=n, repo=v["repo"], rng=rng))
        val, train = recs[:N_VAL], recs[N_VAL:]
        d = c.OUT / slug
        d.mkdir(parents=True, exist_ok=True)
        for name, rs in (("train", train), ("val", val)):
            with open(d / f"{name}.jsonl", "w") as f:
                for r in rs:
                    c.v2.check(r)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        cls = collections.Counter(n for n, _ in keep)
        rep = {"task": brow["task_id"], "upstream": v["repo"], "split": "train" + (f" (config {v['cfg']})" if v["cfg"] else ""),
               "licence": v["licence"], "rows_train": len(train), "rows_val": len(val), "pool_after_exclusion": pool_n,
               "classes": len(names), "per_class_min_max": [min(cls.values()), max(cls.values())], "candidates": len(cands0),
               "stats": dict(stats), "label_dist_train": c.dist(train), "seed": c.SEED,
               "state": "raw upstream utterance (bench: Qwen paraphrase)"}
        (d / "build_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        print(slug, {k: rep[k] for k in ("rows_train", "rows_val", "pool_after_exclusion", "per_class_min_max", "stats")})


if __name__ == "__main__":
    main()
