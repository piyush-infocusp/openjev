"""data_v2/tool_calling_extra (converters/v2/tool_calling_extra.py): format, labels, ask rows, leakage.
Built-data tests skip when the dataset has not been built (data_v2/ is not in git)."""
import collections
import json
import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "converters" / "v2"))
sys.path.insert(0, str(ROOT))

import tool_calling_extra as T  # noqa: E402
from tool_calling import ACTIONS  # noqa: E402
from openjev.data import record_from_dict  # noqa: E402

D = ROOT / "data_v2" / "tool_calling_extra"
TEST = ROOT / "data_v2" / "raw" / "when2call" / "test" / "when2call_test_mcq.jsonl"
built = pytest.mark.skipif(not (D / "train.jsonl").exists() or not TEST.exists(), reason="dataset not built")


def rows(name):
    return [json.loads(l) for l in open(D / name)]


# ---------------------------------------------------------------- unit tests (no data needed)

def test_remove_value_clean():
    assert T.remove_value("What is the weather in Paris?", "Paris") == "What is the weather?"
    assert T.remove_value("What is the weather in Paris today?", "Paris") is None   # 'weather today': cut joins to a word
    assert T.remove_value("Compute the area for a radius of 12.34 units.", "12.34") is None   # 'a radius units'
    assert T.remove_value("Invest $30000 at 5%", "30000") is None                   # 'Invest at 5%'
    assert T.remove_value("Weather in Paris and Paris", "Paris") is None          # two occurrences
    assert T.remove_value("Number 12345 here", "123") is None                       # inside another number
    assert T.remove_value("Look up IP 8.8.8.8", "8.8.8.8") == "Look up IP"          # label word before an IP is left
    assert T.remove_value("Translate hello to", "hello") is None                    # too short after removal / dangling


def test_remove_value_rejects_ungrammatical_cuts():
    assert T.remove_value("Compute the GCD of 56 and 48.", "56") is None            # 'the GCD and 48'
    assert T.remove_value("Check if 371 is an Armstrong number.", "371") is None    # 'Check if is'
    assert T.remove_value("Find the density of a block with a mass of 500 grams and a volume of 50 cc.", "500") is None
    assert T.remove_value("I want to know if the Royal Hotel in Paris is available.", "Royal Hotel") is None
    assert T.remove_value("Assess a person weighing 180 lbs, 6 feet tall, and moderately active.", "moderately active") is None
    assert T.remove_value("I am 5 feet 10 inches tall. I am very active. What is my risk?", "very active") is None
    assert T.remove_value("Predict the change in the Amazon rainforest area, forest loss.", "Amazon rainforest") is None   # same stem stays
    assert T.remove_value("Check if the IP address '192.168.0.1' is valid.", "192.168.0.1") == "Check if the IP address is valid."
    assert T.remove_value("Please reverse the phrase 'Programming is fun!'", "Programming is fun!") == "Please reverse the phrase"


def test_extension_dot_kept():
    out = T.remove_value("Find all .py files in the directory '/home/user/projects'.", "/home/user/projects")
    assert out is None or ".py" in out and "all.py" not in out


def test_needs_external():
    assert T.needs_external(T.norm_tool({"name": "get_weather", "description": "Fetches the weather for a city", "parameters": {"city": {"type": "str"}}}))
    assert not T.needs_external(T.norm_tool({"name": "sort_numbers", "description": "Sorts a list of numbers in ascending or descending order.", "parameters": {"n": {"type": "list"}}}))


def test_norm_tool_required():
    x = T.norm_tool({"name": "f", "description": "d", "parameters": {"a": {"type": "str"}, "b": {"type": "int, optional", "default": 1}}})
    assert x["parameters"]["required"] == ["a"]
    o = T.norm_tool({"type": "function", "function": {"name": "g", "parameters": {"type": "object", "properties": {"q": {}}, "required": ["q"]}}})
    assert o["parameters"]["required"] == ["q"]
    assert "q (required)" in T.render_tools([o])


# ---------------------------------------------------------------- built-data tests

@built
def test_records_parse_and_labels():
    for name in ("train.jsonl", "val.jsonl"):
        rs = rows(name)
        assert rs
        for r in rs:
            record_from_dict(r)
            assert set(r) == {"id", "source", "domain", "state", "questions", "answers", "weight"}
            q = r["questions"]["next_action"]
            assert q["criteria"].keys() == ACTIONS.keys()                           # incl. answer_directly, never gold
            assert r["answers"]["next_action"] in T.CLASSES
            if "tool" in r["answers"]:
                assert r["answers"]["tool"] in r["questions"]["tool"]["criteria"]
    c = collections.Counter(r["answers"]["next_action"] for r in rows("train.jsonl"))
    assert set(c) == set(T.CLASSES)
    assert max(c.values()) <= T.MAX_RATIO * min(c.values()) * 1.05                  # largest class trimmed, small ones never padded
    assert 5000 <= sum(c.values()) <= 30000


@built
def test_no_synthetic_or_distilabel_cannot_rows():
    srcs = collections.Counter((r["source"], r["answers"]["next_action"]) for n in ("train.jsonl", "val.jsonl") for r in rows(n))
    assert not any("synth" in s for s, _ in srcs)
    assert ("apigen_distilabel", "cannot_answer") not in srcs                         # audit: >50% answerable directly
    assert ("hermes", "ask_for_missing_info") not in srcs                             # audit: derived hermes asks ungrammatical
    assert srcs[("toolace", "ask_for_missing_info")] > 0 and srcs[("toolace", "cannot_answer")] > 0


@built
def test_derived_ask_text_is_clean():
    aud = {a["id"]: a for a in map(json.loads, open(D / "audit.meta.jsonl"))}
    for n in ("train.jsonl", "val.jsonl"):
        for r in rows(n):
            if r["answers"]["next_action"] != "ask_for_missing_info" or aud[r["id"]]["source"] != "apigen_xlam":
                continue
            u = r["state"].split("\n\nUser: ", 1)[1]
            assert not re.search(r"[,;:]\s*[.?!]|\b(if|of|and|the|a|an|is|am) *[.?!]?$", u, re.I), u
            assert "all.py" not in u


@built
def test_val_groups_disjoint_from_train():
    tr = {r["state"].split("\n\nUser: ", 1)[1] for r in rows("train.jsonl")}
    va = [r["state"].split("\n\nUser: ", 1)[1] for r in rows("val.jsonl")]
    assert sum(u in tr for u in va) <= 0.02 * len(va)


@built
def test_ask_rows_miss_removed_value():
    aud = {a["id"]: a for a in map(json.loads, open(D / "audit.meta.jsonl"))}
    asks = [r for n in ("train.jsonl", "val.jsonl") for r in rows(n) if r["answers"]["next_action"] == "ask_for_missing_info"]
    assert asks
    n_checked = 0
    for r in asks:
        a = aud[r["id"]]
        user = r["state"].split("\n\nUser: ", 1)[1]
        assert a["arg"]
        if a["source"] == "toolace":                     # real reply asked for it: nothing was removed
            assert a["removed"] is None
        elif a["source"] == "glaive":                    # asked-first rows: value absent from the first user turn
            assert a["removed"] and a["removed"].lower() not in a["orig_user"].lower()
        else:                                            # derived rows: value was in the original text and is gone now
            assert a["removed"].lower() in a["orig_user"].lower()
            assert a["removed"].lower() not in user.lower(), (user, a)
        # the tool that needs it is listed and marks that arg required
        assert f"{a['arg']} (required)" in r["state"], (a, r["state"][:400])
        n_checked += 1
    assert n_checked == len(asks)


@built
def test_call_rows_list_the_called_tool_and_cannot_rows_do_not():
    rs = [r for r in rows("train.jsonl") if "tool" in r["answers"]]
    assert rs and all(r["answers"]["tool"] in r["state"] for r in rs)
    zero = [r for r in rows("train.jsonl") if r["answers"]["next_action"] == "cannot_answer" and r["state"].startswith("Available tools: none")]
    assert zero                                                                       # zero-tool cannot rows exist (as in the test)


@built
def test_no_leakage_sample():
    test = T.W2CTest(0.8)
    pool = [r for n in ("train.jsonl", "val.jsonl") for r in rows(n)]
    random.Random(0).shuffle(pool)
    for r in pool[:3000]:
        assert not test.hit(r["state"].split("\n\nUser: ", 1)[1])
    # independent brute-force check on a small sample
    sets = []
    for l in open(TEST):
        t = json.loads(l)
        sets += [T.tokset(t["question"])] + ([T.tokset(t["orig_question"])] if t.get("orig_question") else [])
    for r in pool[:150]:
        s = T.tokset(r["state"].split("\n\nUser: ", 1)[1])
        assert all(len(s & o) / max(1, len(s | o)) < 0.8 for o in sets)


@built
def test_stats_json():
    s = json.load(open(D / "stats.json"))
    assert 2.5 <= s["summary"]["tool_count_mean"] <= 3.6
    assert set(s["per_class"]) == set(T.CLASSES)


def test_leak_filter_catches_test_question():
    if not TEST.exists():
        pytest.skip("no When2Call test")
    t = json.loads(open(TEST).readline())
    w = T.W2CTest(0.8)
    assert w.hit(t["question"]) and not w.hit("A completely unrelated sentence about chess openings.")
