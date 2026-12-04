"""legal/workflow_decision (binary) <- nguha/legalbench, permissive configs only -> data_v3/legal_workflow_decision/.

Bench recipe: instruction "Identify the result associated with <config>." (605 paraphrased variants, config name
verbatim), state = the raw legalbench row minus `answer` (keys sorted, `index` kept), noul Yes/No candidates copied
from the bench rows, gold = answer. Bench states are Qwen paraphrases of the same fields; we use the raw row.
Configs: only the ones the bench used for the binary task. Licences are checked per config against
HazyResearch/legalbench tasks/<config>/README.md (the `cc-by-4.0` in the bench source_json is a blanket claim):
  CC BY 4.0: cuad_*, contract_nli_*, contract_qa, citation_prediction_classification, corporate_lobbying
  CC BY-NC 4.0 (SKIPPED): consumer_contracts_qa, canada_tax_court_outcomes
Choice configs are skipped: canada_tax_court_outcomes is NC, abercrombie's licence could not be verified (README 404),
citation_prediction_open has a 53-case option set and a tiny pool.
Rows come from test + train splits of those configs minus every config:index in the bench (train rows get an id suffix '/train': test and train indexes overlap). Yes/No balanced 50/50.

    .venv/bin/python -I converters/v3/legalbench.py
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

REPO = "nguha/legalbench"
NC = {"consumer_contracts_qa", "canada_tax_court_outcomes"}
CAP = 8000


def main():
    import pandas as pd
    from huggingface_hub import snapshot_download
    df = c.bench_df()
    sub = c.bench_task(df, "binary_classification/workflow_decision")
    ex = c.bench_exclusions(df)
    brow = sub.iloc[0].to_dict()
    cands0 = json.loads(brow["candidates_json"])
    yes = next(cd for cd in cands0 if cd["label"] == "Yes")
    no = next(cd for cd in cands0 if cd["label"] == "No")
    cfgs = sorted({json.loads(s)["source"]["raw"]["stratum"] for s in sub.source_json})
    use = [x for x in cfgs if x not in NC]
    snapshot_download(REPO, repo_type="dataset", local_dir=str(c.RAW / "legalbench"),
                      allow_patterns=[f"data/{x}/{s}.tsv" for x in use for s in ("train", "test")])
    tmpl = collections.Counter()
    for r in sub.itertuples():
        cf = json.loads(r.source_json)["source"]["raw"]["stratum"]
        if r.instruction.count(cf) == 1:
            tmpl[r.instruction.replace(cf, "\x00").replace("{", "{{").replace("}", "}}").replace("\x00", "{C}")] += 1
    tp = (list(tmpl), list(tmpl.values()))
    stats = collections.Counter(skipped_nc_configs=len(NC & set(cfgs)))
    by = {"Yes": [], "No": []}
    per_cfg = collections.Counter()
    for cf in use:
        for split in ("test", "train"):
            p = c.RAW / "legalbench" / "data" / cf / f"{split}.tsv"
            if not p.exists():
                continue
            t = pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
            for row in t.to_dict("records"):
                stats["rows"] += 1
                if f"{cf}:{row.get('index')}" in ex["ids"]:
                    stats["excluded_bench_config_index"] += 1
                elif row.get("answer") not in by:
                    stats["skipped_non_yes_no"] += 1
                elif sum(len(v) for v in row.values()) > 8000:
                    stats["too_long"] += 1
                else:
                    by[row["answer"]].append((cf, split, row))
                    per_cfg[cf] += 1
    pool = {k: len(v) for k, v in by.items()}
    rng = c.rng_for("legalbench")
    n = min(CAP // 2 + 300, *pool.values())
    picks = []
    for k, v in by.items():
        rng.shuffle(v)
        picks += v[:n]
    rng.shuffle(picks)
    recs = []
    for cf, split, row in picks:
        r2 = c.rng_for("lb-row", cf, row["index"], split)
        state = {k: v for k, v in row.items() if k != "answer"}
        recs.append(c.make_row(brow, row_id=f"legalbench-{cf}:{row['index']}" + ("/train" if split == "train" else ""), instruction=c.pick(r2, tp).format(C=cf),
                               state=state, cands=cands0, gold_id=(yes if row["answer"] == "Yes" else no)["id"],
                               repo=REPO, rng=r2))
    c.finalize("legal_workflow_decision", recs, group=lambda r: r["id"], cap=CAP, target={"True": 0.5, "False": 0.5},
               info={"task": brow["task_id"], "upstream": REPO, "split": "test+train of the bench's permissive binary configs",
                     "licence": "CC BY 4.0 per config README (consumer_contracts_qa, canada_tax_court_outcomes are CC BY-NC: skipped)",
                     "url": "https://huggingface.co/datasets/nguha/legalbench",
                     "configs_used": use, "configs_skipped_nc": sorted(NC & set(cfgs)),
                     "pool_yes_no_after_exclusion": pool, "rows_per_config": dict(per_cfg), "excluded": dict(stats),
                     "choice_configs": "skipped (abercrombie licence unverifiable, canada_tax_court NC, citation_prediction_open tiny)",
                     "state": "raw legalbench row minus answer"})


if __name__ == "__main__":
    main()
