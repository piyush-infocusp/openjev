"""Synthetic v2: Claude-written seed scenarios multiplied by rendering variants -> data_v2/synthetic/

Inputs: data_v2/synthetic/seeds/seeds_*.json (240 seeds, ~1,080 cases, written by Claude for
OpenJev; schema in the seed files: kind noul|choice|score, instructions, labels/options/levels,
cases [{state, answer[, options]}]) and data_v2/synthetic_pilot.jsonl (200 pilot records, kept).

Variants per case (every one a plain Jev request, no new fields):
  noul   - polarity flip: the seed's own written inverse question with true/false descriptions
           swapped and the answer negated; criteria as the seed labels, generic Yes/No, or omitted.
  choice - option names in snake_case / Title Case / Sentence case / as written (answer mapped
           through the same rename; skipped on a collision), descriptions on or off, order shuffled.
  score  - levels always in their written ascending order; the number of variants per case is set
           so every level of a seed gets the same number of rows (ordinal levels spread evenly).
  ~10% of rows: context padding to ~2k-8k tokens with archived records from OTHER domains around a
           clearly marked current case; the case always ends within the first ~1,800 tokens, so a
           --max-state-tokens 2048 cut never removes it.
Split by seed: ~8% of seeds (all their rows) are val, so val measures new scenarios.

    .venv/bin/python -I converters/v2/synthetic_gen.py
"""
from __future__ import annotations

import collections
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script dir
from common import OUT, check, dedupe, heldout_index, read_jsonl, rng_for, save_report, shuffle_choices, style, \
    write_jsonl  # noqa: E402

D = OUT / "synthetic"
VARIANTS = 10           # rows per case (score: balanced per level around this)
PAD_FRAC = 0.10
CHARS_PER_TOK = 3.6


ITEM = re.compile(r"\bItem \d+\.\s*")


def load_seeds():
    """Seeds with case-numbering removed: batch-B states carry "Item <k>." where k follows the
    case order, which tracks the gold level (an answer leak), so it is stripped from every state."""
    seeds = []
    for f in sorted(glob.glob(str(D / "seeds" / "seeds_*.json"))):
        for i, s in enumerate(json.load(open(f))):
            s["_key"] = f"{Path(f).stem.split('_')[1]}-{i:02d}"
            for c in s["cases"]:
                c["state"] = ITEM.sub("", c["state"])
            seeds.append(s)
    return seeds


def noul_q(s, rng):
    inverse = rng.random() < 0.5
    instr = s["instructions_inverse"] if inverse else s["instructions"]
    t, f = (s["false_label"], s["true_label"]) if inverse else (s["true_label"], s["false_label"])
    u = rng.random()
    q = {"type": "noul", "instructions": instr}
    if u < 0.55:
        q["criteria"] = {"true": t, "false": f}
    elif u < 0.8:
        q["criteria"] = {"true": "Yes", "false": "No"}
    return q, inverse


def choice_q(s, case, rng):
    opts = dict(case.get("options") or s["options"])
    kind = rng.choice(["snake", "title", "sentence", "asis", "asis"])
    names = {k: (k if kind == "asis" else style(k, kind)) for k in opts}
    if len(set(names.values())) != len(names) or any(not v for v in names.values()):
        names = {k: k for k in opts}
    keep_desc = rng.random() < 0.6
    crit = {names[k]: (v if keep_desc else "") for k, v in opts.items()}
    return {"type": "choice", "instructions": s["instructions"], "criteria": crit}, names


def pad(state: str, filler: list[str], rng) -> str:
    target_tok = rng.randint(2000, 8000)
    head_budget = int(1800 * CHARS_PER_TOK) - len(state) - 200
    cur = f"=== CURRENT CASE (the question is about this one) ===\n{state}\n=== END OF CURRENT CASE ==="
    pre, post, n = [], [], 0
    pre_chars = rng.randint(0, max(0, head_budget))
    total = int(target_tok * CHARS_PER_TOK)
    size = len(cur)
    while size < total and filler:
        doc = f"--- Archived record R-{rng.randint(1000, 9999)} (unrelated to the current case) ---\n{rng.choice(filler)}"
        if sum(len(x) for x in pre) + len(doc) <= pre_chars:
            pre.append(doc)
        else:
            post.append(doc)
        size += len(doc) + 2
        n += 1
    return "\n\n".join(pre + [cur] + post)


def build_rows(seeds):
    by_domain = collections.defaultdict(list)
    for s in seeds:
        for c in s["cases"]:
            by_domain[s["domain"]].append(c["state"])
    rows = []
    for s in seeds:
        rng = rng_for("syn", s["_key"])
        filler = [x for d, xs in by_domain.items() if d != s["domain"] for x in xs]
        if s["kind"] == "score":
            lv = collections.Counter(c["answer"] for c in s["cases"])
            per = {k: max(1, round(VARIANTS * max(lv.values()) / n)) for k, n in lv.items()}
        for ci, c in enumerate(s["cases"]):
            nvar = per[c["answer"]] if s["kind"] == "score" else VARIANTS
            for v in range(nvar):
                r = rng_for("syn", s["_key"], ci, v)
                state = c["state"]
                padded = r.random() < PAD_FRAC
                if s["kind"] == "noul":
                    q, inv = noul_q(s, r)
                    ans = (not c["answer"]) if inv else bool(c["answer"])
                elif s["kind"] == "choice":
                    q, names = choice_q(s, c, r)
                    ans = names[c["answer"]]
                else:
                    q = {"type": "score", "instructions": s["instructions"], "criteria": list(s["levels"])}
                    ans = int(c["answer"])
                if padded:
                    state = pad(state, filler, r)
                    q["instructions"] = (q["instructions"] + " Answer about the current case only.").strip()
                rec = {"id": f"syn3-{s['_key']}-{ci}-{v}", "source": f"synthetic/claude-seeds/{s['kind']}",
                       "domain": s["domain"], "state": state, "questions": {"decision": q},
                       "answers": {"decision": ans}, "weight": 1.0}
                rows.append((s["_key"], shuffle_choices(rec, r)))
    return rows


def main():
    seeds = load_seeds()
    keys = [s["_key"] for s in seeds]
    rng_for("syn-val").shuffle(keys)
    val_keys = set(keys[:round(0.08 * len(keys))])
    rows = build_rows(seeds)
    tr = [r for k, r in rows if k not in val_keys]
    va = [r for k, r in rows if k in val_keys]
    pilot = [shuffle_choices(r, rng_for("pilot", r["id"])) for r in read_jsonl(OUT / "synthetic_pilot.jsonl")]
    for r in pilot:
        check(r)
    tr += pilot
    idx = heldout_index()
    tr, rm_tr = dedupe(tr, idx)
    va, rm_va = dedupe(va, idx)
    rng_for("syn-order").shuffle(tr)
    n_tr = write_jsonl(D / "synthetic.train.jsonl", tr)
    n_va = write_jsonl(D / "synthetic.val.jsonl", va)
    qa = [(q["type"], r["answers"][n]) for r in tr for n, q in r["questions"].items()]
    kinds = collections.Counter(t for t, _ in qa)
    noul = collections.Counter(y for t, y in qa if t == "noul")
    lvl = collections.Counter(y for t, y in qa if t == "score")
    info = {"seeds": len(seeds), "cases": sum(len(s["cases"]) for s in seeds), "val_seeds": len(val_keys),
            "train": n_tr, "val": n_va, "pilot_rows_in_train": len(pilot), "kinds_train": dict(kinds),
            "noul_true_false_train": {str(k): v for k, v in noul.items()}, "score_level_hist_train": dict(sorted(lvl.items())),
            "padded_train": sum("=== CURRENT CASE" in r["state"] for r in tr),
            "dedupe_vs_heldout": {k: rm_tr[k] + rm_va[k] for k in ("exact", "near")}}
    save_report("synthetic", {"source": "Claude-written seeds (data_v2/synthetic/seeds) + 200-record pilot, multiplied by converters/v2/synthetic_gen.py",
                              "url": "n/a (written for OpenJev)", "licence": "written for OpenJev (no third-party text)",
                              **info, "dedupe_removed": info["dedupe_vs_heldout"]})
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
