"""data_v3 checks (needs data_v3/<slug>/*.jsonl built by converters/v3/*.py and the DecisionBench parquet).

    OJ_BENCH_PARQUET=<eval parquet> OJ_HELDOUT=<decisionbench.heldout.jsonl> .venv/bin/python -m pytest -q tests/test_data_v3.py
Skips with a message when the data, the bench parquet or the held-out file is missing.
"""
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "data_v3"
sys.path.insert(0, str(ROOT))
from openjev.data import record_from_dict  # noqa: E402

SLUGS = ["privacy_bounded_value", "multi_hop_musique_answer", "multi_hop_musique_evidence",
         "ecommerce_relevance_score", "technical_patent_section", "online_safety_contains_threat",
         "legal_workflow_decision", "canonical_entity", "route_financial", "route_general_assistant",
         "web_relevance",
         "synth_dom_ad_detection", "synth_tool_safety_gate", "synth_semantic_line_match"]
FILES = ("train", "val", "val_balanced")


def _common():
    spec = importlib.util.spec_from_file_location("v3_common", ROOT / "converters" / "v3" / "common.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["v3_common"] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def cm():
    m = _common()
    if not m.BENCH.exists():
        pytest.skip(f"bench parquet missing: {m.BENCH} (set OJ_BENCH_PARQUET)")
    if not m.HELDOUT.exists():
        pytest.skip(f"held-out file missing: {m.HELDOUT} (set OJ_HELDOUT)")
    return m


@pytest.fixture(scope="module")
def bench(cm):
    return cm.bench_exclusions(cm.bench_df())


@pytest.fixture(scope="module")
def heldout(cm):
    return cm.heldout_index()


def rows(slug):
    out = []
    for f in FILES:
        p = V3 / slug / f"{f}.jsonl"
        if p.exists():
            out += [json.loads(l) for l in open(p) if l.strip()]
    if not out:
        pytest.skip(f"{slug}: no jsonl built")
    return out


def unit(slug, rid):
    """Upstream unit encoded in the id (the same string the bench keeps in source_ids / raw)."""
    if slug == "privacy_bounded_value":
        return rid[len("nemotron-"):].split(":")[0]
    if slug.startswith("multi_hop"):
        return rid.split("-", 2)[2].split(":")[0]
    if slug == "ecommerce_relevance_score":
        return rid[len("esci-"):]
    if slug == "technical_patent_section":
        return rid[len("patent-"):]
    if slug == "online_safety_contains_threat":
        return rid[len("civil-"):]
    if slug == "legal_workflow_decision":
        return rid[len("legalbench-"):].removesuffix("/train")
    if slug == "canonical_entity":
        return rid                                            # synthetic: no upstream unit (record level test below)
    if slug.startswith("route_"):
        return rid.split("-", 1)[1]
    if slug == "web_relevance":
        return rid.split("-", 2)[2]                            # MIRACL docid "<article>#<passage>"
    if slug.startswith("synth_"):
        return rid
    raise KeyError(slug)


def main_text(slug, state):
    if slug == "ecommerce_relevance_score":
        return state.rsplit("\nquery: ", 1)[1]
    if slug == "privacy_bounded_value" or slug == "online_safety_contains_threat":
        return state.split("text: ", 1)[1]
    if slug == "technical_patent_section":
        return state.split("abstract: ", 1)[1]
    if slug.startswith("route_"):
        return state.split("text: ", 1)[1]
    if slug == "web_relevance":
        return state.rsplit("\nquery: ", 1)[1]
    return None


@pytest.mark.parametrize("slug", SLUGS)
def test_valid_rows(slug):
    rs = rows(slug)
    ids = set()
    for r in rs:
        record_from_dict(r)                                   # repo validation (schema + labels)
        assert r["id"] not in ids, r["id"]
        ids.add(r["id"])
        assert r["source"].startswith("v3:")
        for name, q in r["questions"].items():
            y = r["answers"][name]
            if q["type"] == "choice":
                opts = list(q["criteria"])
                assert 2 <= len(opts) == len({o.strip() for o in opts}), (r["id"], opts)
                assert y in q["criteria"], (r["id"], y)
            elif q["type"] == "noul":
                assert isinstance(y, bool) and set(q["criteria"]) == {"true", "false"}
            else:
                raise AssertionError(q["type"])


@pytest.mark.parametrize("slug", SLUGS)
def test_no_bench_overlap(slug, bench, cm):
    rs = rows(slug)
    for r in rs:
        u = unit(slug, r["id"])
        assert u not in bench["ids"], (slug, u)
        t = main_text(slug, r["state"])
        if t is not None:
            assert cm.h(t) not in bench["texts"], (slug, r["id"])


@pytest.mark.parametrize("slug", SLUGS)
def test_no_heldout_neardup(slug, heldout):
    rs = rows(slug)
    sample = random.Random(0).sample(rs, min(200, len(rs)))
    bad = [r["id"] for r in sample if heldout.is_dup(r["state"])]
    assert not bad, bad


def _synth():
    spec = importlib.util.spec_from_file_location("v3_synth", ROOT / "converters" / "v3" / "synth_small_tasks.py")
    m = importlib.util.module_from_spec(spec)
    # synth_small_tasks does `import common`; test_data_v2 may already have put converters/v2/common there
    prev = sys.modules.pop("common", None)
    try:
        spec.loader.exec_module(m)
    finally:
        sys.modules.pop("common", None)
        if prev is not None:
            sys.modules["common"] = prev
    return m


SYNTH = ["synth_dom_ad_detection", "synth_tool_safety_gate", "synth_semantic_line_match"]


@pytest.mark.parametrize("slug", SYNTH)
def test_synth_no_bench_field_text(slug, bench, cm):
    """No generated field value (>= 25 chars) hash-matches any string of the bench rows."""
    for r in rows(slug):
        for line in r["state"].split("\n"):
            v = line.split(": ", 1)[-1]
            if len(v) >= 25:
                assert cm.h(v) not in bench["texts"], (r["id"], line[:80])


@pytest.mark.parametrize("slug,task", [("synth_dom_ad_detection", "dom-ad-detection"), ("synth_tool_safety_gate", "tool-safety-gate"),
                                       ("synth_semantic_line_match", "semantic-line-match")])
def test_synth_balanced_and_rule_consistent(slug, task):
    m = _synth()
    rule = m.TASKS[task][0]
    rs = rows(slug)
    n_true = sum(next(iter(r["answers"].values())) for r in rs)
    assert 0.4 < n_true / len(rs) < 0.6
    for r in rs:
        gold = next(iter(r["answers"].values()))
        pred = rule(m.fields(r["state"]))
        # the comment-only semantic-line proxy cannot flag near-miss Falses, but a True must always pass it
        assert pred == gold or (task == "semantic-line-match" and pred and not gold), r["id"]


def test_web_relevance_prior_and_hard_negatives():
    rs = rows("web_relevance")
    n_true = sum(next(iter(r["answers"].values())) for r in rs)
    assert 0.45 < n_true / len(rs) < 0.53                      # bench prior 1,090 / 2,222 = 0.49
    assert len({r["id"] for r in rs}) == len(rs)
    assert all(r["source"] == "v3:miracl/miracl" for r in rs)


def test_dedupe_detector_works(heldout, cm):
    first = json.loads(open(cm.HELDOUT).readline())["state"]
    assert heldout.is_dup(first) == "exact"
    assert heldout.is_dup(first + " extra") in ("near", "exact")


# ------------------------------------------------------------------ canonical_entity (synthetic) and route re-render
def _entity_parts(r):
    q = json.loads(r["state"].split("query_record: ", 1)[1])
    crit = next(iter(r["questions"].values()))["criteria"]
    recs = {k: json.loads(v) for k, v in crit.items()}
    gold = r["answers"][next(iter(r["questions"]))]
    return q, recs, gold


def test_entity_record_level_no_bench_overlap(cm):
    df = cm.bench_df()
    sub = cm.bench_task(df, "canonical_entity")
    rids, keys = set(), set()
    for r in sub.itertuples():
        for d in [json.loads(r.state_json)["query_record"]] + [json.loads(c["description"]) for c in json.loads(r.candidates_json)]:
            rids.add(d["record_id"])
            keys.add((d["voornamen"], d["achternaam"], d["geboortedatum"], d["geboorteplaats"]))
    for r in rows("canonical_entity"):
        q, recs, gold = _entity_parts(r)
        for d in [q, *recs.values()]:
            assert d["record_id"] not in rids, r["id"]
            assert (d["voornamen"], d["achternaam"], d["geboortedatum"], d["geboorteplaats"]) not in keys, r["id"]


def test_entity_structure_and_difficulty():
    rs = rows("canonical_entity")[:600]
    plain_ok = n_plain = 0
    counts = set()
    for r in rs:
        q, recs, gold = _entity_parts(r)
        assert gold in recs and len(recs) in (2, 4, 8, 16, 32, 64, 128, 255)
        counts.add(len(recs))
        rids = {d["record_id"] for d in recs.values()}
        assert len(rids) == len(recs) and q["record_id"] not in rids
        assert all(k == f"Entity {d['record_id']}" for k, d in recs.items())
        if "-hn-" not in r["id"]:                             # the gold is the unique best field-vote match on plain rows
            n_plain += 1
            sc = {k: sum(d[f] == q[f] for f in q if f != "record_id") for k, d in recs.items()}
            top = sorted(sc.values())
            plain_ok += max(sc, key=sc.get) == gold and top[-1] > top[-2]
    assert counts == {2, 4, 8, 16, 32, 64, 128, 255}
    assert plain_ok / n_plain > 0.95


@pytest.mark.parametrize("slug", ["route_financial", "route_general_assistant"])
def test_route_no_bench_state_text(slug, cm):
    df = cm.bench_df()
    texts = set()
    for sj in df.state_json:
        for v in json.loads(sj).values():
            if isinstance(v, str):
                texts.add(cm.h(v))
    n_cands = {"route_financial": 77, "route_general_assistant": 151}[slug]
    for r in rows(slug):
        assert cm.h(r["state"].split("text: ", 1)[1]) not in texts, r["id"]
        assert len(next(iter(r["questions"].values()))["criteria"]) == n_cands
