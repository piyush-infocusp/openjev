"""data_v2 manifest, length stats, length filter and mixture weights.

    .venv/bin/python -I converters/v2/manifest.py [--max-len 4096] [--tok google/gemma-4-E2B-it]

For every data_v2/<source>/*.jsonl: rows, questions per type, gold balance (noul true share),
Gemma-4 token lengths (state untruncated; encoded request = template + min(state, cap) exactly
as openjev.packing.request_parts / schema.encode) and counts above 1024/2048/3072/4096.
--max-len N: drop TRAIN/VAL rows whose encoded length at --cap state tokens is > N (the option
block is never cut by --max-state-tokens, so a 250-candidate JSON list can be 10k+ tokens on a
T4); HELD-OUT and test files are never filtered. Writes data_v2/manifest.json and
data_v2/weights.json ({file stem: sampling weight}, read by train_prism --source-weights):
group shares GROUPS, split inside a group by n**0.5 over its train files.
Also old data/*.train.jsonl lengths (reference for the T4 cost estimate).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script dir
from common import OUT, ROOT, read_jsonl, write_jsonl  # noqa: E402

GROUPS = {"decisionbench": 0.25, "openjev_hf": 0.30, "tool_calling": 0.15, "ours_rerendered": 0.15,
          "synthetic": 0.10, "public_reasoning": 0.05}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def file_stats(tok, path: Path, cap: int):
    from openjev.data import record_from_dict
    from openjev.packing import request_parts
    raw = list(read_jsonl(path))
    recs = [record_from_dict(r) for r in raw]
    parts = request_parts(tok, recs)
    enc = [t + min(s, cap) for t, s in parts]
    st = [s for _, s in parts]
    tmpl = [t for t, _ in parts]
    types, noul = collections.Counter(), collections.Counter()
    for r in raw:
        for n, q in r["questions"].items():
            types[q["type"]] += 1
            if q["type"] == "noul" and r["answers"].get(n) is not None:
                noul[bool(r["answers"][n])] += 1
    s = {"rows": len(raw), "questions": dict(types),
         "noul_true_share": round(noul[True] / max(1, sum(noul.values())), 3) if noul else None,
         "state_tokens": {"mean": round(statistics.mean(st), 1), "p50": pct(st, .5), "p90": pct(st, .9),
                          "p99": pct(st, .99), "max": max(st),
                          **{f"gt_{k}": sum(x > k for x in st) for k in (1024, 2048, 3072, 4096)}},
         "template_tokens": {"p50": pct(tmpl, .5), "p99": pct(tmpl, .99), "max": max(tmpl)},
         "encoded_mean_by_cap": {c: round(statistics.mean(t + min(x, c) for t, x in parts), 1)
                                 for c in (1024, 2048, 3072, 4096)},
         f"encoded_at_cap{cap}": {"mean": round(statistics.mean(enc), 1), "p50": pct(enc, .5), "p90": pct(enc, .9),
                                  "p99": pct(enc, .99), "max": max(enc),
                                  **{f"gt_{k}": sum(x > k for x in enc) for k in (2048, 3072, 4096)}}}
    return raw, enc, st, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="google/gemma-4-E2B-it")
    ap.add_argument("--cap", type=int, default=2048, help="--max-state-tokens used for encoded lengths")
    ap.add_argument("--max-len", type=int, default=0, help="drop train/val rows with encoded length > this")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    man = {"cap": a.cap, "max_len_filter": a.max_len, "sources": {}}
    train_counts = {}
    for src in GROUPS:
        d = OUT / src
        rep = json.loads((d / "build_report.json").read_text())
        files = {}
        for p in sorted(x for x in d.glob("*.jsonl") if not x.name.endswith(".meta.jsonl")):
            raw, enc, st, s = file_stats(tok, p, a.cap)
            split = p.name.split(".")[-2]
            if a.max_len and split in ("train", "val"):
                keep = [r for r, n in zip(raw, enc) if n <= a.max_len]
                if len(keep) < len(raw):
                    write_jsonl(p, keep)
                    s["dropped_over_max_len"] = len(raw) - len(keep)
                    raw, enc, st, s2 = file_stats(tok, p, a.cap)
                    s2["dropped_over_max_len"] = s["dropped_over_max_len"]
                    s = s2
            files[p.name] = s
            if split == "train":
                train_counts[(src, p.name[:-len(".jsonl")])] = s["rows"]
            print(src, p.name, s["rows"], s["state_tokens"]["gt_2048"], s[f"encoded_at_cap{a.cap}"], flush=True)
        man["sources"][src] = {"licence": rep.get("licence"), "url": rep.get("url"), "build": {
            k: v for k, v in rep.items() if k not in ("licence", "url", "per_task")},
            "files": files,
            "train": sum(f["rows"] for n, f in files.items() if n.endswith(".train.jsonl")),
            "val": sum(f["rows"] for n, f in files.items() if n.endswith(".val.jsonl")),
            "heldout_or_test": sum(f["rows"] for n, f in files.items() if not n.endswith((".train.jsonl", ".val.jsonl")))}
    weights = {}
    for src, share in GROUPS.items():
        fs = {stem: n for (s, stem), n in train_counts.items() if s == src}
        z = sum(n ** 0.5 for n in fs.values())
        for stem, n in fs.items():
            weights[stem] = round(share * n ** 0.5 / z, 6)
    man["weights"] = weights
    # old SFT-1 data (reference for the T4 cost estimate): a seeded 2,000-row sample per source
    old = {}
    import random
    for p in sorted((ROOT / "data").glob("*.train.jsonl")):
        lines = []
        for l in p.read_text().splitlines():
            try:
                json.loads(l)
                lines.append(l)
            except ValueError:
                pass
        random.Random(0).shuffle(lines)
        tmp = OUT / ".tmp_old.jsonl"
        tmp.write_text("\n".join(lines[:2000]) + "\n")
        _, enc, _, s = file_stats(tok, tmp, a.cap)
        old[p.name] = {"rows": len(lines), "encoded_mean_by_cap": s["encoded_mean_by_cap"]}
        tmp.unlink()
    man["old_data_reference"] = old
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    (OUT / "weights.json").write_text(json.dumps({"groups": GROUPS, "weights": weights}, indent=1))
    print(json.dumps(weights, indent=1))


if __name__ == "__main__":
    main()
