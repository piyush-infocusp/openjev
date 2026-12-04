"""Tool-calling decisions -> data_v2/tool_calling/

1. nvidia/When2Call (CC-BY-4.0). Train = train_sft (assistant reply) + train_pref (chosen reply);
   the reply class is the label of a `next_action` choice:
       <TOOLCALL>...           -> call_tool
       apology / "unable"      -> cannot_answer
       question / "please provide" -> ask_for_missing_info
       (answer_directly is the MCQ's hallucination option, never gold)
   Replies that match no rule are skipped. A call_tool row with >= 2 tools also gets a `tool`
   choice over the listed tools (gold = the called tool). User messages that occur in the test
   split are dropped. The test MCQ split (3,652 rows) is written as when2call.test.jsonl for
   eval only (never matched by the *.train / *.val globs).
2. Team-ACE/ToolACE (Apache-2.0) -> tool selection: state = the user turn, one `tool` choice
   over 4-50 tools (the row's own tools + same-domain hard distractors from the pooled tool set,
   ranked by name/description word overlap), ~10% of rows with 100-250 tools (names only, so the
   option block stays ~2k tokens). Only rows that call exactly one distinct tool; user turns that
   are When2Call test questions are dropped. Distractors whose
   normalized name equals the gold's or whose description words overlap it >= 0.5 (Jaccard) are
   dropped: they could be equally correct. The tool list is not repeated in the state.
(Salesforce/xlam-function-calling-60k is gated and our token has no access: not used.)

    .venv/bin/python -I converters/v2/tool_calling.py
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script dir
from common import OUT, RAW, dedupe, heldout_index, rng_for, save_report, shuffle_choices, split_train_val, write_jsonl  # noqa: E402

D = OUT / "tool_calling"
ACTIONS = {
    "call_tool": "Call one of the available tools: it can do the task and the user gave every required argument",
    "ask_for_missing_info": "Ask the user for a required detail that is missing before any tool can be called",
    "cannot_answer": "Tell the user this cannot be done: no available tool can do it",
    "answer_directly": "Answer from general knowledge without calling a tool",
}
INSTR = ["Decide what the assistant should do next, given only the tools listed.",
         "Which response should the assistant give to the user's last message?",
         "Choose the assistant's next step for this request and these tools."]
TOOL_INSTR = ["Which tool should be called to handle the user's request?",
              "Select the single tool that best serves this request.",
              "Pick the function the assistant should call next."]


def cls(c: str) -> str | None:
    c = c.strip()
    if c.startswith("<TOOLCALL>"):
        return "call_tool"
    if re.match(r"(i apologi|apolog|sorry|i'm sorry|unfortunately|i'm unable|i am unable|i can't|i cannot)", c, re.I):
        return "cannot_answer"
    if "?" in c or re.search(r"\b(need|provide|specify|could you|please)\b", c, re.I):
        return "ask_for_missing_info"
    return None


def parse_tools(ts) -> list[dict]:
    out = []
    for t in ts:
        try:
            out.append(json.loads(t) if isinstance(t, str) else t)
        except ValueError:
            pass
    return [t for t in out if isinstance(t, dict) and t.get("name")]


def render_tools(tools: list[dict]) -> str:
    if not tools:
        return "Available tools: none"
    lines = ["Available tools:"]
    for t in tools:
        p = (t.get("parameters") or {})
        props = list((p.get("properties") or {}).keys())
        req = set(t.get("required") or p.get("required") or [])
        args = ", ".join(f"{a}{' (required)' if a in req else ''}" for a in props[:12])
        lines.append(f"- {t['name']}: {str(t.get('description', ''))[:300]}" + (f" Arguments: {args}." if args else ""))
    return "\n".join(lines)


def w2c_record(rid: str, tools: list[dict], user: str, gold: str, called: str | None, rng) -> dict:
    qs = {"next_action": {"type": "choice", "instructions": rng.choice(INSTR), "criteria": dict(ACTIONS)}}
    ans = {"next_action": gold}
    names = [t["name"] for t in tools]
    if gold == "call_tool" and called in names and len(set(names)) == len(names) >= 2:
        qs["tool"] = {"type": "choice", "instructions": rng.choice(TOOL_INSTR),
                      "criteria": {t["name"]: str(t.get("description", ""))[:200] for t in tools}}
        ans["tool"] = called
    return {"id": rid, "source": "nvidia/When2Call", "domain": "agent_control",
            "state": f"{render_tools(tools)}\n\nUser: {user}", "questions": qs, "answers": ans, "weight": 1.0}


def when2call(idx):
    w = RAW / "when2call"
    test = [json.loads(l) for l in open(w / "test" / "when2call_test_mcq.jsonl")]
    test_q = {t["question"].strip() for t in test}
    rows, seen, skipped = [], set(), collections.Counter()
    src = [("sft", json.loads(l), None) for l in open(w / "train" / "when2call_train_sft.jsonl")]
    src += [("pref", json.loads(l), None) for l in open(w / "train" / "when2call_train_pref.jsonl")]
    for i, (kind, r, _) in enumerate(src):
        user = r["messages"][0]["content"].strip()
        reply = r["messages"][-1]["content"] if kind == "sft" else r["chosen_response"]["content"]
        if user in test_q:
            skipped["in_test"] += 1
            continue
        if user in seen:
            skipped["dup_user"] += 1
            continue
        g = cls(reply)
        if g is None:
            skipped["unclassified"] += 1
            continue
        called = None
        if g == "call_tool":
            try:
                calls = json.loads(reply.strip()[len("<TOOLCALL>"):].split("</TOOLCALL>")[0])
                names = {c["name"] for c in calls}
            except (ValueError, KeyError, TypeError):
                skipped["bad_toolcall"] += 1
                continue
            if len(names) != 1:
                skipped["multi_tool_call"] += 1
                continue
            called = names.pop()
        seen.add(user)
        rows.append((f"when2call-{kind}-{i:05d}", parse_tools(r["tools"]), user, g, called))
    # balance the three gold classes (call_tool is the rarest, ~2.9k)
    by = collections.defaultdict(list)
    for r in rows:
        by[r[3]].append(r)
    n = min(len(v) for v in by.values())
    recs = []
    for g, v in sorted(by.items()):
        rng_for("w2c-bal", g).shuffle(v)
        for rid, tools, user, gg, called in v[:n]:
            rng = rng_for("w2c", rid)
            recs.append(shuffle_choices(w2c_record(rid, tools, user, gg, called, rng), rng))
    recs, rm = dedupe(recs, idx)
    tr, va = split_train_val(recs, 0.05, "when2call")
    t_recs = []
    MAP = {"tool_call": "call_tool", "request_for_info": "ask_for_missing_info", "cannot_answer": "cannot_answer"}
    for t in test:
        rng = rng_for("w2c-test", t["uuid"])
        tools = parse_tools(t["tools"])
        rec = w2c_record(f"when2call-test-{t['uuid']}", tools, t["question"].strip(), MAP[t["correct_answer"]], None, rng)
        rec["questions"]["next_action"]["instructions"] = INSTR[0]
        t_recs.append(shuffle_choices(rec, rng))
    info = {"train": write_jsonl(D / "when2call.train.jsonl", tr), "val": write_jsonl(D / "when2call.val.jsonl", va),
            "test_eval_only": write_jsonl(D / "when2call.test.jsonl", t_recs), "per_class_before_split": n,
            "classes_available": {g: len(v) for g, v in by.items()}, "skipped": dict(skipped),
            "dedupe_vs_heldout": rm, "tool_question_rows": sum("tool" in r["questions"] for r in tr)}
    print("when2call", json.dumps(info), flush=True)
    return info


STOP = set("a an the of to for and or in on by with from is are be this that given get list api data "
           "information returns return retrieve fetch fetches specified specific based using".split())


def toks(s: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", s).lower())
            if w not in STOP and len(w) > 2}


def nname(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def toolace(idx):
    data = json.load(open(RAW / "toolace" / "data.json"))
    norm = lambda x: re.sub(r"[^0-9a-z]+", " ", x.lower()).strip()   # noqa: E731
    test_q = {norm(json.loads(l)["question"]) for l in open(RAW / "when2call" / "test" / "when2call_test_mcq.jsonl")}
    pool, rows, skipped = {}, [], collections.Counter()
    dec = json.JSONDecoder()
    for i, x in enumerate(data):
        try:
            tools, _ = dec.raw_decode(x["system"][x["system"].index("["):])
        except (ValueError, KeyError):
            skipped["bad_tools"] += 1
            continue
        tools = [t for t in tools if isinstance(t, dict) and t.get("name")]
        for t in tools:
            pool.setdefault(nname(t["name"]), t)
        conv = x["conversations"]
        if len(conv) < 2 or conv[0]["from"] != "user" or conv[1]["from"] != "assistant":
            skipped["shape"] += 1
            continue
        a = conv[1]["value"].strip()
        names = {t["name"] for t in tools}
        called = {n for n in names if a.startswith("[") and (f"[{n}(" in a or f", {n}(" in a)}
        if not a.startswith("[") or len(called) != 1:
            skipped["not_single_call"] += 1
            continue
        if norm(conv[0]["value"]) in test_q:          # When2Call test (BFCL) question: eval only
            skipped["in_when2call_test"] += 1
            continue
        rows.append((i, conv[0]["value"].strip(), tools, called.pop()))
    keys = list(pool)
    words = {k: toks(pool[k]["name"] + " " + str(pool[k].get("description", ""))) for k in keys}
    inv = collections.defaultdict(list)
    for k, ws in words.items():
        for w in ws:
            inv[w].append(k)
    recs = []
    for i, user, tools, gold in rows:
        rng = rng_for("toolace", i)
        gk = nname(gold)
        gw = toks(gold + " " + str(next(t for t in tools if t["name"] == gold).get("description", "")))
        u = rng.random()
        k = rng.randint(100, 250) if u < 0.1 else rng.randint(21, 50) if u < 0.3 else rng.randint(4, 20)
        long_list = k >= 100
        opts = {t["name"]: t for t in tools}
        # hard distractors: most word overlap with the gold tool (common words skipped)
        cnt = collections.Counter()
        for w in sorted(gw):       # sorted: set order follows the per-process str hash seed (python -I ignores
            if len(inv[w]) < 2000:  # PYTHONHASHSEED), and most_common() breaks ties by insertion order
                cnt.update(inv[w])
        ranked = [c for c, _ in cnt.most_common(4 * k)]
        rest = [c for c in rng.sample(keys, min(len(keys), 3 * k))]
        for c in ranked[:2 * k] + rest:
            if len(opts) >= k:
                break
            t = pool[c]
            if c == gk or t["name"] in opts:
                continue
            tw = words[c]
            if gw and tw and len(gw & tw) / len(gw | tw) >= 0.5:     # near-equivalent: could be right
                skipped["distractor_near_equivalent"] += 1
                continue
            opts[t["name"]] = t
        if len(opts) < 4:
            skipped["too_few_options"] += 1
            continue
        crit = {n: ("" if long_list else str(t.get("description", ""))[:150]) for n, t in opts.items()}
        rec = {"id": f"toolace-{i:05d}", "source": "Team-ACE/ToolACE", "domain": "agent_control",
               "state": f"User: {user}", "questions": {"tool": {"type": "choice", "instructions": rng.choice(TOOL_INSTR),
                                                                 "criteria": crit}},
               "answers": {"tool": gold}, "weight": 1.0}
        recs.append(shuffle_choices(rec, rng))
    recs, rm = dedupe(recs, idx)
    tr, va = split_train_val(recs, 0.05, "toolace")
    ks = sorted(len(r["questions"]["tool"]["criteria"]) for r in tr)
    info = {"train": write_jsonl(D / "toolace_select.train.jsonl", tr), "val": write_jsonl(D / "toolace_select.val.jsonl", va),
            "pool_tools": len(pool), "skipped": dict(skipped), "dedupe_vs_heldout": rm,
            "options_min_med_max": [ks[0], ks[len(ks) // 2], ks[-1]], "rows_ge_100_options": sum(x >= 100 for x in ks)}
    print("toolace", json.dumps(info), flush=True)
    return info


def main():
    idx = heldout_index()
    w = when2call(idx)
    t = toolace(idx)
    save_report("tool_calling", {
        "source": "nvidia/When2Call (train_sft + train_pref; test MCQ eval only) + Team-ACE/ToolACE",
        "url": "https://huggingface.co/datasets/nvidia/When2Call ; https://huggingface.co/datasets/Team-ACE/ToolACE",
        "licence": "When2Call CC-BY-4.0; ToolACE Apache-2.0 (from the dataset cards)",
        "note": "Salesforce/xlam-function-calling-60k is gated (access denied), not used",
        "when2call": w, "toolace": t, "train": w["train"] + t["train"], "val": w["val"] + t["val"],
        "dedupe_removed": {k: w["dedupe_vs_heldout"][k] + t["dedupe_vs_heldout"][k] for k in ("exact", "near")}})


if __name__ == "__main__":
    main()
