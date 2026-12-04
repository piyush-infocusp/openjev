"""converters/v2/tool_calling_cf.py: counterfactual minimal pairs (pos / ask / cannot)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "converters" / "v2"))

import common  # noqa: E402
import tool_calling_cf as cf  # noqa: E402
from tool_calling import ACTIONS  # noqa: E402


def _t(name, desc, req, props=None):
    props = props or {a: {"type": "string", "description": a} for a in req}
    return {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}


WEATHER = _t("get_weather", "Current weather for a city.", ["city"], {"city": {"type": "string"}, "unit": {"type": "string"}})
POOL_TOOLS = [_t("get_stock_price", "Stock quote for a ticker.", ["ticker"]),
              _t("weather_alerts_feed", "Severe storm warnings for a region code.", ["region"]),
              _t("translate_text", "Translate text between languages.", ["text", "target"]),
              _t("search_flights", "Search flights between two airports.", ["origin", "destination"]),
              _t("get_weather", "Duplicate name of the called tool.", ["city"])]


def _pool(extra=()):
    rows = [("x", "s", "u", POOL_TOOLS + list(extra), "get_stock_price", {})]
    return cf.build_pool(rows)


def test_remove_value_drops_value_quotes_and_lead_words():
    assert cf.remove_value("What's the weather in 'Paris' today?", "Paris") == "What's the weather today?"
    assert cf.remove_value("Weather for Paris, please.", "Paris") == "Weather, please."
    assert cf.remove_value("Paris then Paris", "Paris") is None          # not unique
    assert cf.remove_value("Parisian food", "Paris") is None             # word-bounded only


def test_pair_members_well_formed_and_ask_removes_value():
    user = "I am planning a long walk this afternoon, so what is the weather in Paris right now?"
    tools = [WEATHER, _t("get_time", "Current local time in a timezone.", ["tz"])]
    pool, words, inv = _pool()
    recs, why = cf.build_pair("tccf-test-00001", "nvidia/When2Call", user, tools, "get_weather",
                              {"city": "Paris"}, pool, words, inv)
    assert why == "ok", why
    pos, ask, cannot = recs
    assert [r["cf_role"] for r in recs] == ["pos", "ask", "cannot"]
    assert {r["pair_id"] for r in recs} == {"tccf-test-00001"}
    assert [r["id"] for r in recs] == [f"tccf-test-00001#{k}" for k in ("pos", "ask", "cannot")]
    assert [r["answers"]["next_action"] for r in recs] == ["call_tool", "ask_for_missing_info", "cannot_answer"]
    for r in recs:
        common.check(r)
        assert set(r["questions"]["next_action"]["criteria"]) == set(ACTIONS)
        assert r["state"].count("\n\nUser: ") == 1
    # (ii) the required value is gone from the ask member, everything else equal
    assert "Paris" in pos["state"] and "paris" not in ask["state"].lower()
    assert ask["removed_arg"] == "city"
    tl = lambda r: r["state"].split("\n\nUser: ")[0]   # noqa: E731
    assert tl(pos) == tl(ask)
    # (iii) cannot: the called tool is replaced in place by a different pool tool; same count
    assert "- get_weather:" in tl(pos) and "- get_weather:" not in tl(cannot)
    pl, cl = tl(pos).splitlines(), tl(cannot).splitlines()
    assert len(pl) == len(cl)
    diff = [i for i, (x, y) in enumerate(zip(pl, cl)) if x != y]
    assert len(diff) == 1 and pl[diff[0]].startswith("- get_weather:")
    assert cannot["needed_tool"] == "get_weather" and cannot["substitute_tool"] != "get_weather"
    assert cl[diff[0]].startswith(f"- {cannot['substitute_tool']}:")
    assert pos["state"].split("\n\nUser: ")[1] == cannot["state"].split("\n\nUser: ")[1] == user
    # same instructions; distractors added (1-3) and none is a near-equivalent of the called tool
    assert len({r["questions"]["next_action"]["instructions"] for r in recs}) == 1
    names = [l[2:].split(":")[0] for l in tl(pos).splitlines() if l.startswith("- ")]
    assert len(names) >= 2 and names.count("get_weather") == 1 and len(set(names)) == len(names)


def _n_tools(r):
    return r["state"].split("\n\nUser: ")[0].count("\n- ")


def test_substitute_cannot_serve_and_tool_count_equal_over_many_pairs():
    pool, words, inv = _pool()
    user = "I am planning a long walk this afternoon, so what is the weather in Paris right now?"
    for i in range(30):
        tools = [WEATHER, _t("get_time", "Current local time in a timezone.", ["tz"])]
        recs, why = cf.build_pair(f"tccf-m-{i}", "s", user, tools, "get_weather", {"city": "Paris"}, pool, words, inv)
        assert why == "ok", why
        pos, ask, cannot = recs
        assert _n_tools(pos) == _n_tools(ask) == _n_tools(cannot)
        sub = cannot["substitute_tool"]
        assert sub != "get_weather" and sub in {t["name"] for t in POOL_TOOLS + tools}
        # no keyword overlap with the needed tool, none of its name words in the user text
        st = pool[cf.nname(sub)] if cf.nname(sub) in pool else next(t for t in tools if t["name"] == sub)
        need = cf.toks(WEATHER["name"] + " " + WEATHER["description"])
        assert not (cf.toks(st["name"] + " " + st["description"]) & need)
        assert not (cf.toks(st["name"]) & cf.toks(user))
        assert cannot["state"].count(f"- {sub}:") == 1


def test_substitute_none_when_pool_has_only_related_tools():
    only_related = {"weatherfeed": _t("weather_feed", "Current weather for a city.", ["city"])}
    t = cf.pick_substitute(WEATHER, "Weather in Paris?", {"getweather"}, only_related, {}, common.rng_for("x"))
    assert t is None


def test_ask_edit_is_natural_and_leak_free():
    assert cf.remove_value("Fetch details of the event with ID 12345.", "12345") == "Fetch details of the event."
    # unnatural cuts are refused: no preposition taken, orphaned noun, hanging participle, comma+place
    assert cf.remove_value("The ad ID is AD202145.", "AD202145") is None
    assert cf.remove_value("Find a couple of Italian restaurants in Rome.", "Italian") is None
    assert cf.remove_value("Fetch recipes related to 'Italian cuisine'.", "Italian cuisine") is None
    assert cf.remove_value("List schools in Los Angeles, California?", "Los Angeles") is None
    pool, words, inv = _pool()
    for i in range(20):
        recs, why = cf.build_pair(f"tccf-l-{i}", "s", "I am organising a team outing next week, so please fetch details of the event with ID 'E-12345' for me.",
                                  [_t("get_event", "Event details by id.", ["event_id"]), WEATHER], "get_event",
                                  {"event_id": "E-12345"}, pool, words, inv)
        assert why == "ok", why
        ask = recs[1]["state"].split("\n\nUser: ")[1]
        assert "12345" not in ask and recs[1]["removed_arg"] == "event_id"
        assert len(ask) >= (1 - cf.MAX_CUT_FRAC) * len(recs[0]["state"].split("\n\nUser: ")[1])


def test_pair_dropped_when_value_not_in_user_text_or_in_tools():
    pool, words, inv = _pool()
    recs, why = cf.build_pair("p2", "s", "Weather here?", [WEATHER], "get_weather", {"city": "Paris"}, pool, words, inv)
    assert recs is None and why == "no_verbatim_required_value"
    leaky = _t("get_weather", "Current weather; e.g. Paris.", ["city"])
    recs, why = cf.build_pair("p3", "s", "Weather in Paris?", [leaky], "get_weather", {"city": "Paris"}, pool, words, inv)
    assert recs is None and why == "no_verbatim_required_value"
    norq = _t("get_weather", "Current weather.", [])
    recs, why = cf.build_pair("p4", "s", "Weather in Paris?", [norq], "get_weather", {"city": "Paris"}, pool, words, inv)
    assert recs is None and why == "no_required_args"


def test_toolace_call_parses_spaced_names():
    assert cf.toolace_call('[Market Trends API(trend_type="MARKET_INDEXES", country="us")]',
                           ["Market Trends API", "Other"]) == ("Market Trends API", {"trend_type": "MARKET_INDEXES", "country": "us"})
    assert cf.toolace_call("[/madlibs-diceware(nphrase=2)]", ["/madlibs-diceware"]) == ("/madlibs-diceware", {"nphrase": 2})
    assert cf.toolace_call("[A(x=1), B(y=2)]", ["A", "B"]) is None       # two calls
