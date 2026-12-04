"""Public reasoning TRAIN splits -> data_v2/public_reasoning/ (never their validation splits,
which DecisionBench's reasoning suite was built from).

    folio.*      tasksource/folio folio_v2_train (CC-BY-SA-4.0): choice over 3 verdicts
                 (premises -> conclusion True / False / Uncertain), label words varied per row.
    musique.*    dgslibisey/MuSiQue musique_ans_v1.0_train (CC-BY-4.0), two row kinds:
                 answer  - choice, 4 candidates: gold + intermediate-hop answers + same-shape
                           answers of other questions; passages = supporting + distractor paragraphs.
                 suffice - noul, 50/50: all supporting paragraphs present (true) or one dropped (false).
    finqa.*      dreamerdeo/finqa train (MIT): score over 4 numeric candidates in ascending order
                 (gold + scale/sign/period-style variants), gold level uniform over 0..3.

    .venv/bin/python -I converters/v2/public_reasoning.py
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script dir
from common import OUT, RAW, dedupe, heldout_index, rng_for, save_report, shuffle_choices, split_train_val, write_jsonl  # noqa: E402

D = OUT / "public_reasoning"

FOLIO_LABELS = [  # (True, False, Uncertain) wordings
    ("True", "False", "Uncertain"), ("Entailed", "Contradicted", "Unknown"),
    ("Follows from the premises", "Contradicts the premises", "Cannot be determined"),
    ("entailment", "contradiction", "neutral"), ("Proven true", "Proven false", "Not provable either way"),
]
FOLIO_INSTR = ["Using only the premises, is the conclusion true, false, or uncertain?",
               "Classify the conclusion against the premises. Do not use outside knowledge.",
               "Does the conclusion follow from the premises, contradict them, or neither?"]


def folio():
    recs = []
    for i, l in enumerate(open(RAW / "folio" / "folio_v2_train.jsonl")):
        r = json.loads(l)
        k = {"True": 0, "False": 1, "Uncertain": 2}.get(r["label"])
        if k is None:
            continue
        rng = rng_for("folio", i)
        lab = rng.choice(FOLIO_LABELS)
        prem = "\n".join(f"- {p.strip()}" for p in r["premises"].split("\n") if p.strip())
        state = f"Premises:\n{prem}\n\nConclusion: {r['conclusion'].strip()}"
        rec = {"id": f"folio-train-{r['example_id']}", "source": "tasksource/folio", "domain": "logic",
               "state": state, "questions": {"verdict": {"type": "choice", "instructions": rng.choice(FOLIO_INSTR),
                                                          "criteria": {x: "" for x in lab}}},
               "answers": {"verdict": lab[k]}, "weight": 1.0}
        recs.append(shuffle_choices(rec, rng))
    return recs


ANS_INSTR = ["Answer the multi-hop question using the passages. Pick the final answer, not an intermediate one.",
             "Which candidate answers the question? Combine facts across the passages.",
             "Select the correct final answer to the question from the candidates."]
SUF_INSTR = [("Do the passages contain every fact needed to answer the question?",
              {"true": "Yes, every hop is supported", "false": "No, at least one needed fact is missing"}),
             ("Is the evidence below sufficient to answer the question?",
              {"true": "Sufficient", "false": "Insufficient"}),
             ("Can the question be fully answered from these passages alone?", None)]


def shape(a: str) -> str:
    return "num" if re.fullmatch(r"[\d,.\s]+", a.strip()) else "text"


def musique(n_answer: int = 5000, n_suff: int = 5000):
    rows = [json.loads(l) for l in open(RAW / "musique" / "musique_ans_v1.0_train.jsonl")]
    rows = [r for r in rows if r.get("answerable", True)]
    pool = collections.defaultdict(list)
    for r in rows:
        pool[shape(r["answer"])].append(r["answer"].strip())
    order = list(range(len(rows)))
    rng_for("musique-order").shuffle(order)
    recs, stats = [], collections.Counter()

    def passages(r, rng, drop_one=False):
        sup = [p for p in r["paragraphs"] if p["is_supporting"]]
        dis = [p for p in r["paragraphs"] if not p["is_supporting"]]
        if drop_one:                                 # drop exactly one supporting paragraph
            k = rng.randrange(len(sup))
            sup = sup[:k] + sup[k + 1:]
        ps = sup + rng.sample(dis, min(len(dis), rng.randint(2, 6)))
        rng.shuffle(ps)
        return "\n\n".join(f"[{j + 1}] {p['title']}: {p['paragraph_text']}" for j, p in enumerate(ps))

    for c, i in enumerate(order[:n_answer + n_suff]):
        r = rows[i]
        rng = rng_for("musique", r["id"])
        q = r["question"].strip()
        if c < n_answer:
            gold = r["answer"].strip()
            alias = {gold.lower(), *(a.lower() for a in (r.get("answer_aliases") or []))}
            cands = [d["answer"].strip() for d in r["question_decomposition"][:-1]]
            cands = [x for x in cands if x and x.lower() not in alias]
            while len(set(cands)) < 3:
                x = rng.choice(pool[shape(gold)])
                if x.lower() not in alias:
                    cands.append(x)
            opts = [gold, *list(dict.fromkeys(cands))[:3]]
            if len({o.lower() for o in opts}) != 4:
                stats["skip_dup_candidates"] += 1
                continue
            rec = {"id": f"musique-answer-{r['id']}", "source": "dgslibisey/MuSiQue", "domain": "multi_hop",
                   "state": f"Question: {q}\n\nPassages:\n{passages(r, rng)}",
                   "questions": {"answer": {"type": "choice", "instructions": rng.choice(ANS_INSTR),
                                            "criteria": {o: "" for o in opts}}},
                   "answers": {"answer": gold}, "weight": 1.0}
        else:
            suff = c % 2 == 0
            instr, crit = rng.choice(SUF_INSTR)
            q_ = {"type": "noul", "instructions": instr}
            if crit:
                q_["criteria"] = crit
            rec = {"id": f"musique-suff-{r['id']}", "source": "dgslibisey/MuSiQue", "domain": "multi_hop",
                   "state": f"Question: {q}\n\nPassages:\n{passages(r, rng, drop_one=not suff)}",
                   "questions": {"evidence_sufficient": q_}, "answers": {"evidence_sufficient": suff}, "weight": 1.0}
        recs.append(shuffle_choices(rec, rng))
    return recs, dict(stats)


FIN_INSTR = ["Compute the value the question asks for from the report text and table. Pick the exact result.",
             "Which value correctly answers the financial question? Watch units, percentages and periods.",
             "Select the correct numeric answer."]
NUM = re.compile(r"^\s*(-)?\s*\$?\s*(\(?)([\d,]*\.?\d+)\)?\s*(%|million|billion|thousand|m|bn)?\s*$", re.I)


def fmt(v: float, dec: int, suffix: str, dollar: bool) -> str:
    s = f"{v:,.{dec}f}" if abs(v) >= 1000 and dec == 0 else f"{v:.{dec}f}"
    return f"{'$ ' if dollar else ''}{s}{suffix}"


def finqa():
    import pandas as pd
    df = pd.read_parquet(RAW / "finqa" / "default" / "train" / "0000.parquet")
    recs, stats = [], collections.Counter()
    for row in df.to_dict("records"):
        a = str(row["answer"]).strip()
        m = NUM.match(a)
        if not a or not m:
            stats["skip_non_numeric"] += 1
            continue
        g = float(m.group(3).replace(",", "")) * (-1 if m.group(1) else 1)
        if g == 0:
            stats["skip_zero"] += 1
            continue
        dec = len(m.group(3).split(".")[1]) if "." in m.group(3) else 0
        suffix = (" " + m.group(4) if m.group(4) and m.group(4) != "%" else m.group(4) or "")
        dollar = "$" in a
        rng = rng_for("finqa", row["id"])
        # the gold goes through the same formatter as the distractors (no surface tell)
        a = fmt(g, max(dec, 2 if abs(g) < 1 else dec), suffix, dollar)
        f = [100, 10, 1.1, 1.25, 2, 0.5, 0.8, 0.9, 0.1, 0.01, -1]
        vals = {}
        for x in f:
            v = g * x
            d = max(dec, 2 if abs(v) < 1 else dec)
            s = fmt(v, d, suffix, dollar)
            if s != a and v != g:
                vals[s] = v
        r = rng.randint(0, 3)                        # gold level, uniform
        below = [s for s, v in vals.items() if v < g]
        above = [s for s, v in vals.items() if v > g]
        if len(below) < r or len(above) < 3 - r:
            stats["skip_rank"] += 1
            continue
        pick = rng.sample(below, r) + rng.sample(above, 3 - r)
        levels = sorted([(g, a)] + [(vals[s], s) for s in pick])
        if len({s for _, s in levels}) != 4:
            stats["skip_dup"] += 1
            continue
        table = "\n".join(" | ".join(map(str, rr)) for rr in row["table"])
        ev = list(row["gold_evidence"])
        if rng.random() < 0.5 and ev:
            ctx = "Evidence:\n" + "\n".join(ev) + f"\n\nTable:\n{table}"
        else:
            ctx = " ".join(row["pre_text"]) + f"\n\nTable:\n{table}\n\n" + " ".join(row["post_text"])
        rec = {"id": f"finqa-train-{row['id']}", "source": "dreamerdeo/finqa", "domain": "finance",
               "state": f"Question: {row['question'].strip()}\n\n{ctx}",
               "questions": {"value": {"type": "score", "instructions": rng.choice(FIN_INSTR),
                                       "criteria": [s for _, s in levels]}},
               "answers": {"value": [s for _, s in levels].index(a)}, "weight": 1.0}
        recs.append(rec)
    return recs, dict(stats)


def main():
    idx = heldout_index()
    info = {}
    m_recs, m_stats = musique()
    f_recs, f_stats = finqa()
    for name, recs, extra in (("folio", folio(), {}), ("musique", m_recs, m_stats), ("finqa", f_recs, f_stats)):
        recs, rm = dedupe(recs, idx)
        tr, va = split_train_val(recs, 0.05, name)
        info[name] = {"train": write_jsonl(D / f"{name}.train.jsonl", tr), "val": write_jsonl(D / f"{name}.val.jsonl", va),
                      "dedupe_vs_heldout": rm, "skipped": extra}
        if name == "finqa":
            info[name]["gold_level_hist"] = dict(collections.Counter(r["answers"]["value"] for r in tr))
        print(name, json.dumps(info[name]), flush=True)
    save_report("public_reasoning", {
        "source": "tasksource/folio (train) + dgslibisey/MuSiQue (musique_ans_v1.0_train) + dreamerdeo/finqa (train)",
        "url": "https://huggingface.co/datasets/tasksource/folio ; https://huggingface.co/datasets/dgslibisey/MuSiQue ; "
               "https://huggingface.co/datasets/dreamerdeo/finqa",
        "licence": "FOLIO CC-BY-SA-4.0 (card says 'cc'); MuSiQue CC-BY-4.0; FinQA MIT",
        **info, "train": sum(v["train"] for v in info.values()), "val": sum(v["val"] for v in info.values()),
        "dedupe_removed": {k: sum(v["dedupe_vs_heldout"][k] for v in info.values()) for k in ("exact", "near")}})


if __name__ == "__main__":
    main()
