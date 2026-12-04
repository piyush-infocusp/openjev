"""Our 8 SFT-1 sources (data/*.{train,val}.jsonl) re-rendered for v2 -> data_v2/ours_rerendered/ours_<src>.*

Same rows, same labels; only the rendering changes (no new types or fields):
  * option order shuffled for every choice question;
  * banking77 / clinc150 intents and support_tickets queue: option names in a random surface
    style (snake_case / Title Case / Sentence case; support keeps its "Parent/Child" names and
    varies only case/underscores), the answer mapped through the same rename, and on ~half the
    rows short option descriptions (data_v2/ours_rerendered/label_descriptions.json, one
    sentence per label written from the label meaning) plus a varied instruction;
  * diplomacy sender_truthful balanced to 50/50 true/false (all false rows + as many true);
  * clinc out_of_scope balanced: all OOS rows (intent unlabelled, so only the noul question is
    kept) + as many in-scope rows that keep the noul question; other rows drop it;
  * prm800k step_quality: ~1/3 bad, neutral, good each;
  * per-source row caps (CAPS) so the 15% mix share is a few epochs, not 400k rows.
Rows are checked against DecisionBench HELD-OUT like every other source (the two DecisionBench
`route` tasks are paraphrases of banking77 / clinc rows).

    .venv/bin/python -I converters/v2/ours_rerendered.py
"""
from __future__ import annotations

import collections
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script dir
from common import OUT, ROOT, STYLES, dedupe, heldout_index, read_jsonl, restyle_choice, rng_for, save_report, \
    shuffle_choices, style, write_jsonl  # noqa: E402

D = OUT / "ours_rerendered"
SRC = ["banking77", "clinc150", "support_tickets", "diplomacy_deception", "helpsteer3", "lichess_puzzles",
       "pokerbench", "prm800k"]
CAPS = {"banking77": 4500, "clinc150": 4500, "support_tickets": 3000, "diplomacy_deception": 3000,
        "helpsteer3": 2000, "lichess_puzzles": 2000, "pokerbench": 2000, "prm800k": 2400}
VAL_CAP = 300
WORDING = {"banking77": ("intent", ["Which banking intent does the customer message express?",
                                    "Route this customer message to the matching intent.",
                                    "Classify the customer's request.", ""]),
           "clinc150": ("intent", ["Which assistant intent does this request match?",
                                   "Pick the intent of the user's utterance.", "Classify the request.", ""]),
           "support_tickets": ("queue", ["Which support queue should handle this ticket?",
                                         "Route the ticket to the right team.", ""])}


def support_style(name: str, rng) -> str:
    u = rng.random()
    return name if u < 0.5 else name.lower() if u < 0.75 else name.replace(" ", "_")


def rerender(src: str, r: dict, desc: dict, rng) -> dict | None:
    r = copy.deepcopy(r)
    if src in WORDING:
        qn, instrs = WORDING[src]
        q = r["questions"].get(qn)
        if q is not None:
            if rng.random() < 0.5:
                q["criteria"] = {k: desc.get(k, "") for k in q["criteria"]}
            if src == "support_tickets":
                m = {k: support_style(k, rng) for k in q["criteria"]}
                if len(set(m.values())) == len(m):
                    q["criteria"] = {m[k]: v for k, v in q["criteria"].items()}
                    if r["answers"].get(qn) is not None:
                        r["answers"][qn] = m[r["answers"][qn]]
            else:
                restyle_choice(r, qn, rng.choice(STYLES))
            q["instructions"] = rng.choice(instrs)
    return shuffle_choices(r, rng)


def select(src: str, rows: list, cap: int, key: str) -> list:
    rng = rng_for("ours-select", src, key)
    rng.shuffle(rows)
    if src == "diplomacy_deception":
        f = [r for r in rows if r["answers"]["sender_truthful"] is False]
        t = [r for r in rows if r["answers"]["sender_truthful"] is True][:len(f)]
        rows = f + t
    elif src == "clinc150":
        oos = [r for r in rows if r["answers"].get("out_of_scope") is True]
        ins = [r for r in rows if r["answers"].get("out_of_scope") is not True]
        for r in oos:                                     # intent is unlabelled on OOS rows
            r["questions"] = {"out_of_scope": r["questions"]["out_of_scope"]}
            r["answers"] = {"out_of_scope": True}
        keep_noul = set(range(len(oos)))
        for i, r in enumerate(ins):
            if i not in keep_noul:
                r["questions"].pop("out_of_scope", None)
                r["answers"].pop("out_of_scope", None)
        rows = oos + ins[:max(0, cap - len(oos))]
    elif src == "prm800k":
        by = collections.defaultdict(list)
        for r in rows:
            by[r["answers"]["step_quality"]].append(r)
        rows = by[0][:cap // 3] + by[1][:cap // 3] + by[2][:cap // 3]      # ~1/3 each
    rng.shuffle(rows)
    return rows[:cap]


def main():
    descs = json.loads((D / "label_descriptions.json").read_text())
    idx = heldout_index()
    info = {}
    for src in SRC:
        desc = descs.get(src, {})
        out = {}
        for split, cap in (("train", CAPS[src]), ("val", VAL_CAP)):
            rows = select(src, list(read_jsonl(ROOT / "data" / f"{src}.{split}.jsonl")), cap, split)
            recs = []
            for r in rows:
                rr = rerender(src, r, desc, rng_for("ours", src, r["id"]))
                rr["weight"] = 1.0
                recs.append(rr)
            recs, rm = dedupe(recs, idx)
            out[split] = (write_jsonl(D / f"ours_{src}.{split}.jsonl", recs), rm)
        info[src] = {"train": out["train"][0], "val": out["val"][0],
                     "dedupe_vs_heldout": {k: out["train"][1][k] + out["val"][1][k] for k in ("exact", "near")}}
        print(src, json.dumps(info[src]), flush=True)
    save_report("ours_rerendered", {
        "source": "OpenJev data/ (8 sources, SFT-1 training data), re-rendered",
        "url": "https://huggingface.co/datasets/" + ", ".join(["mteb/banking77", "clinc/clinc_oos", "Tobi-Bueck/customer-support-tickets",
                                                                "DenisPeskoff/2020_acl_diplomacy", "nvidia/HelpSteer3", "Lichess/chess-puzzles",
                                                                "RZ412/PokerBench", "openai/prm800k"]),
        "licence": "each source keeps its own licence (see data/STATS.md); label descriptions written for OpenJev",
        "sources": info, "train": sum(v["train"] for v in info.values()), "val": sum(v["val"] for v in info.values()),
        "dedupe_removed": {k: sum(v["dedupe_vs_heldout"][k] for v in info.values()) for k in ("exact", "near")}})


if __name__ == "__main__":
    main()
