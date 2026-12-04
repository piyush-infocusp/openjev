"""Counterfactual minimal pairs for the When2Call decision -> data_v2/tool_calling_cf/

The skill: "every required argument is in the request -> call_tool" versus "a required
argument is missing -> ask_for_missing_info" (and "the tool is not listed -> cannot_answer").
Each pair is built from ONE real call_tool row of the TRAIN raw data (nvidia/When2Call
train_pref chosen replies; Team-ACE/ToolACE single-call rows) with exactly one tool call
whose tool has a non-empty `required` list:

  pos     the row as is (+ distractor tools)                         -> call_tool
  ask     the same row with the value of ONE required argument
          removed from the user text (only values that occur once,
          verbatim, word-bounded, in the user text and nowhere in the
          tool list, together with the preposition that introduces it;
          only edits that stay grammatical and remove <= 25% of the text
          are kept, see `remove_value`, MAX_CUT_FRAC)                                                 -> ask_for_missing_info
  cannot  the same row with the called tool REPLACED, in place, by a real
          pool tool that cannot serve the request (no shared name /
          description keyword with the called tool, no name word in the
          user text, not otherwise listed)                           -> cannot_answer

Members share `pair_id` and differ only by the edit (same tool count and order, same
instructions); every member is a plain When2Call-style `next_action` record (w2c_record,
ACTIONS; option order shuffled per row). The record id is `<pair_id>#<cf_role>` (the
training Record keeps only the id), and `pair_id` / `cf_role` are also kept as JSON keys.

Distractors: 1-3 extra tools from the pooled train tool set, about half "near-name decoys"
(they share a name word with the called tool). The row's own tools are subsampled so the
mean list length is ~3.4 (the When2Call test mean). No listed tool may be near-equivalent
to the called one (same normalized name, or name+description word Jaccard >= 0.5), so the
`cannot` member stays correct.

Test exclusion as converters/v2/tool_calling.py: user turns equal (stripped) to a When2Call
test question, or equal after norm(), are dropped; a pair is dropped whole if any member is a
DecisionBench held-out duplicate. Train/val split by pair. Existing outputs are not touched.

    .venv/bin/python -I converters/v2/tool_calling_cf.py
"""
from __future__ import annotations

import ast
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script dir
from common import OUT, RAW, dedupe, heldout_index, norm, rng_for, save_report, shuffle_choices, split_train_val, write_jsonl  # noqa: E402
from tool_calling import cls, nname, parse_tools, render_tools, toks, w2c_record  # noqa: E402

D = OUT / "tool_calling_cf"
ROLES = {"pos": "call_tool", "ask": "ask_for_missing_info", "cannot": "cannot_answer"}
TARGET_MEAN_TOOLS = 3.4
MAX_CUT_FRAC = 0.25   # an ask edit may remove at most this share of the user text (length-cue cap)
# function words that only introduce the removed value ("in Paris", "for user 42")
LEAD = {"in", "at", "for", "of", "on", "to", "from", "with", "named", "called", "titled", "the", "a", "an",
        "is", "as", "by", "number", "id", "code", "about", "near", "into"}
# "of" is not counted: "size of 100", "composed of X" leave the head noun / participle orphaned
PREPS = {"in", "at", "for", "on", "to", "from", "with", "by", "about", "near", "into"}
# the edit is natural only if the cut stays a closed phrase: the text after it must start with
# punctuation, the end, or one of these (a bare noun would be left orphaned: "a couple restaurants")
TAIL_OK = {"from", "in", "at", "for", "on", "with", "by", "using", "via", "so", "then", "that", "which",
           "because", "as", "when", "while", "if", "please", "today", "tomorrow", "tonight", "now", "here",
           "there", "right", "again", "too", "later", "soon", "yesterday", "thanks", "thank"}
# the text before the cut must not end on one of these (the cut would leave a hanging function word)
HEAD_BAD = LEAD | {"up", "out", "off", "down", "and", "or", "but", "nor", "plus", "between", "than", "like", "my", "our", "your", "its",
                   "their", "this", "that", "these", "those", "some", "any", "each", "every", "per", "via",
                   "using", "if", "when", "where", "which", "who", "whose", "what", "how", "that's", "is", "are",
                   "was", "were", "be", "being", "been", "has", "have", "had", "do", "does", "can", "will"}


def required(t: dict) -> list:
    p = t.get("parameters") or {}
    r = t.get("required") or p.get("required") or []
    return [a for a in r if isinstance(a, str)]


def near_equivalent(a: dict, b: dict) -> bool:
    """Could `b` do `a`'s job? Same normalized name, or name+description word Jaccard >= 0.5."""
    if nname(a["name"]) == nname(b["name"]):
        return True
    wa = toks(a["name"] + " " + str(a.get("description", "")))
    wb = toks(b["name"] + " " + str(b.get("description", "")))
    return bool(wa and wb and len(wa & wb) / len(wa | wb) >= 0.5)


def _vpat(v: str) -> re.Pattern:
    return re.compile(r"(?<![0-9A-Za-z])" + re.escape(v) + r"(?![0-9A-Za-z])", re.I)


def remove_value(user: str, value: str) -> str | None:
    """`user` with the single word-bounded occurrence of `value` removed together with its
    surrounding quotes and up to three leading function words, whitespace / punctuation tidied.
    None if the value does not occur exactly once, or if the result would not read naturally:
    the cut must take a preposition with it ("in Paris", "for user 42"), must not leave a
    hanging function word / participle ("related", "based") before the cut, an orphaned noun after it, a dangling `_` / quote /
    bracket, or a repeated word."""
    m = list(_vpat(value).finditer(user))
    if len(m) != 1:
        return None
    s, e = m[0].span()
    if s > 0 and e < len(user) and user[s - 1] in "'\"`" and user[e] == user[s - 1]:
        s, e = s - 1, e + 1
    head = user[:s]
    preps = 0
    for _ in range(3):
        w = re.search(r"(?<![A-Za-z0-9_'-])([A-Za-z]+)\s*$", head)
        if not w or w.group(1).lower() not in LEAD:
            break
        preps += w.group(1).lower() in PREPS
        head = head[:w.start()]
    tail = user[e:].lstrip()
    out = head.rstrip() + " " + tail
    out = re.sub(r"\s+([,.;:?!)])", r"\1", out)
    out = re.sub(r"\(\s*\)", "", out)
    out = re.sub(r"([,;:])\s*([,.;:?!])", r"\2", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    out = re.sub(r"^[,.;:]\s*", "", out)
    if not out or out == user or not preps:
        return None
    hw = re.findall(r"[A-Za-z_']+", head)
    if not hw or hw[-1].lower() in HEAD_BAD or re.search(r"(ed|ing)$", hw[-1].lower()) or head.rstrip()[-1:] in "_-/(\"'`":
        return None
    tw = re.match(r"[A-Za-z']+", tail)
    if tw and tw.group(0).lower() not in TAIL_OK:
        return None
    if tail and (tail[0] in "_-/)'\"`" or re.match(r",\s*[A-Z]", tail)):
        return None
    if re.search(r"\b(\w+)\s+\1\b", out, re.I) and not re.search(r"\b(\w+)\s+\1\b", user, re.I):
        return None
    if any(out.count(c) % 2 for c in "\"`") or out.count("(") != out.count(")") or out.count("'") % 2 != user.count("'") % 2:
        return None
    return out


def ask_candidates(user: str, tool: dict, args: dict, tools_text: str) -> list:
    """Required args whose value (str / number, >= 2 chars) occurs once, verbatim, in the user
    text and nowhere in the rendered tool list (it would stay inferable from there)."""
    out = []
    for a in required(tool):
        v = args.get(a)
        if isinstance(v, bool) or not isinstance(v, (str, int, float)):
            continue
        v = str(v).strip()
        if len(v) < 2 or _vpat(v).search(tools_text):
            continue
        if len(_vpat(v).findall(user)) == 1:
            out.append((a, v))
    return out


def pick_distractors(called: dict, base: list, pool: dict, pool_words: dict, inv: dict, k: int, rng) -> list:
    """k pool tools for the list: ~half near-name decoys (share a name word with the called
    tool), the rest random; none near-equivalent to the called tool or duplicating a name."""
    taken = {nname(t["name"]) for t in base}
    cw = toks(called["name"])
    near = sorted({c for w in sorted(cw) for c in inv.get(w, ()) if len(inv[w]) < 5000})
    rng.shuffle(near)
    keys = list(pool)
    out = []
    n_near = (k + 1) // 2 if rng.random() < 0.5 else k // 2
    for want, src in ((n_near, near), (k, [keys[rng.randrange(len(keys))] for _ in range(20 * k + 20)])):
        for c in src:
            if len(out) >= want:
                break
            t = pool[c]
            if c in taken or near_equivalent(called, t):
                continue
            taken.add(c)
            out.append(t)
    return out


def pick_substitute(called: dict, user: str, listed: set, pool: dict, pool_words: dict, rng):
    """A real pool tool that cannot serve the request: not listed in the row, different name,
    no shared name / description keyword with the called tool, no name word in the user text."""
    cw = toks(called["name"] + " " + str(called.get("description", "")))
    uw = toks(user)
    keys = sorted(pool)
    for _ in range(400):
        k = keys[rng.randrange(len(keys))]
        t = pool[k]
        if k in listed or toks(t["name"]) & uw or toks(t["name"] + " " + str(t.get("description", ""))) & cw:
            continue
        return t
    return None


def build_pair(pair_id: str, source: str, user: str, tools: list, called: str, args: dict,
               pool: dict, pool_words: dict, inv: dict) -> tuple[list | None, str]:
    """The three members of one pair (records, checked) or (None, drop reason)."""
    rng = rng_for("tccf", pair_id)
    by = {t["name"]: t for t in tools}
    tool = by.get(called)
    if tool is None:
        return None, "called_not_listed"
    if not required(tool):
        return None, "no_required_args"
    others = [t for t in tools if t["name"] != called and not near_equivalent(tool, t)]
    if len({nname(t["name"]) for t in others + [tool]}) != len(others) + 1:
        return None, "duplicate_tool_names"
    # list length: total T in 2..5 (mean ~3.4), 1-3 pool distractors, the rest the row's own tools
    total = rng.choices([2, 3, 4, 5], weights=[0.1, 0.3, 0.35, 0.25])[0]
    k = rng.randint(1, 3)
    k = min(k, total - 1)
    rng.shuffle(others)
    own = others[:max(0, total - 1 - k)]
    extra = pick_distractors(tool, [tool] + own, pool, pool_words, inv, k, rng)
    if not extra:
        return None, "no_distractor"
    full = [tool] + own + extra
    rng.shuffle(full)
    cands = ask_candidates(user, tool, args, render_tools(full))
    if not cands:
        return None, "no_verbatim_required_value"
    # natural edits only; of those, the one that removes the fewest characters (smallest length cue)
    edits = [(len(user) - len(u), i, a, v, u) for i, (a, v) in enumerate(cands) if (u := remove_value(user, v))]
    if not edits:
        return None, "ask_unnatural"
    if min(edits)[0] > MAX_CUT_FRAC * len(user):
        return None, "ask_cut_too_long"
    _, _, arg, val, user_ask = min(edits)
    sub = pick_substitute(tool, user, {nname(t["name"]) for t in tools + full}, pool, pool_words, rng)
    if sub is None:
        return None, "no_substitute"
    rest = [sub if t["name"] == called else t for t in full]   # same count, same slot
    instr_rng = rng_for("tccf-instr", pair_id)
    instr = None
    recs = []
    for role, tl, u in (("pos", full, user), ("ask", full, user_ask), ("cannot", rest, user)):
        r = w2c_record(f"{pair_id}#{role}", tl, u, ROLES[role], called if role == "pos" else None, instr_rng)
        if instr is None:
            instr = r["questions"]["next_action"]["instructions"]
        r["questions"]["next_action"]["instructions"] = instr
        r.update(source=source, pair_id=pair_id, cf_role=role)
        shuffle_choices(r, rng_for("tccf-shuf", pair_id, role))
        recs.append(r)
    pos, ask, cannot = recs
    assert not _vpat(val).search(ask["state"]), (pair_id, val)
    assert ask["state"] != pos["state"] and called not in [t["name"] for t in rest] and len(rest) == len(full)
    for r in recs:
        assert r["state"].count("\n\nUser: ") == 1 and r["state"].startswith("Available tools:")
    pos["removed_arg"] = None
    ask["removed_arg"] = arg
    cannot["removed_arg"] = None
    cannot["needed_tool"], cannot["substitute_tool"] = called, sub["name"]
    return recs, "ok"


# ------------------------------------------------------------------ raw sources (TRAIN only)

def test_questions() -> tuple[set, set]:
    t = [json.loads(l)["question"] for l in open(RAW / "when2call" / "test" / "when2call_test_mcq.jsonl")]
    return {q.strip() for q in t}, {norm(q) for q in t}


def when2call_rows(skipped):
    for i, l in enumerate(open(RAW / "when2call" / "train" / "when2call_train_pref.jsonl")):
        r = json.loads(l)
        reply = r["chosen_response"]["content"]
        if cls(reply) != "call_tool":
            continue
        try:
            calls = json.loads(reply.strip()[len("<TOOLCALL>"):].split("</TOOLCALL>")[0])
            assert isinstance(calls, list) and len(calls) == 1 and isinstance(calls[0], dict)
            name, args = calls[0]["name"], calls[0].get("arguments") or {}
            assert isinstance(args, dict)
        except (ValueError, KeyError, TypeError, AssertionError):
            skipped["w2c_not_single_call"] += 1
            continue
        yield f"tccf-w2c-{i:05d}", "nvidia/When2Call", r["messages"][0]["content"].strip(), parse_tools(r["tools"]), name, args


def toolace_call(a: str, names: list) -> tuple[str, dict] | None:
    """'[Tool Name(k=v, ...)]' -> (name, args) for exactly one call; tool names may hold spaces
    or slashes, so the listed name is swapped for an identifier before ast parsing."""
    hit = [n for n in names if a.startswith(f"[{n}(")]
    if len(hit) != 1:
        return None
    try:
        e = ast.parse("[__T__(" + a[len(hit[0]) + 2:], mode="eval").body
        if not (isinstance(e, ast.List) and len(e.elts) == 1 and isinstance(e.elts[0], ast.Call)) or e.elts[0].args:
            return None
        return hit[0], {kw.arg: ast.literal_eval(kw.value) for kw in e.elts[0].keywords}
    except (SyntaxError, ValueError):
        return None


def toolace_rows(skipped):
    dec = json.JSONDecoder()
    for i, x in enumerate(json.load(open(RAW / "toolace" / "data.json"))):
        try:
            tools, _ = dec.raw_decode(x["system"][x["system"].index("["):])
        except (ValueError, KeyError):
            skipped["toolace_bad_tools"] += 1
            continue
        tools = [t for t in tools if isinstance(t, dict) and t.get("name")]
        conv = x["conversations"]
        if len(conv) < 2 or conv[0]["from"] != "user" or conv[1]["from"] != "assistant":
            continue
        c = toolace_call(conv[1]["value"].strip(), [t["name"] for t in tools])
        if c is None:
            skipped["toolace_not_single_call"] += 1
            continue
        yield f"tccf-tace-{i:05d}", "Team-ACE/ToolACE", conv[0]["value"].strip(), tools, c[0], c[1]


def build_pool(rows) -> tuple[dict, dict, dict]:
    pool = {}
    for _, _, _, tools, _, _ in rows:
        for t in tools:
            pool.setdefault(nname(t["name"]), t)
    pool_words = {k: toks(t["name"]) for k, t in pool.items()}
    inv = collections.defaultdict(list)
    for k in sorted(pool_words):
        for w in sorted(pool_words[k]):
            inv[w].append(k)
    return pool, pool_words, inv


def main():
    skipped = collections.Counter()
    rows = list(when2call_rows(skipped)) + list(toolace_rows(skipped))
    test_exact, test_norm = test_questions()
    pool, pool_words, inv = build_pool(rows)
    pairs, seen = [], set()
    for pid, src, user, tools, called, args in rows:
        if user in test_exact or norm(user) in test_norm:
            skipped["in_when2call_test"] += 1
            continue
        if norm(user) in seen:
            skipped["dup_user"] += 1
            continue
        seen.add(norm(user))
        recs, why = build_pair(pid, src, user, tools, called, args, pool, pool_words, inv)
        if recs is None:
            skipped[why] += 1
            continue
        pairs.append(recs)
    idx = heldout_index()
    keep, rm = [], {"exact": 0, "near": 0, "pairs": 0}
    for p in pairs:
        k, r = dedupe(p, idx)
        if len(k) != len(p):
            rm["exact"] += r["exact"]
            rm["near"] += r["near"]
            rm["pairs"] += 1
            continue
        keep.append(p)
    tr, va = split_train_val(keep, 0.05, "tool_calling_cf")
    flat = lambda ps: [r for p in ps for r in p]   # noqa: E731
    ntools = collections.defaultdict(list)
    for r in flat(keep):
        ntools[r["cf_role"]].append(r["state"].split("\n\nUser: ")[0].count("\n- "))
    allt = [n for v in ntools.values() for n in v]
    uchars = collections.defaultdict(list)
    for r in flat(keep):
        uchars[r["cf_role"]].append(len(r["state"].split("\n\nUser: ", 1)[1]))
    info = {
        "source": "nvidia/When2Call train_pref (chosen) + Team-ACE/ToolACE (train raw only); counterfactual pairs",
        "url": "https://huggingface.co/datasets/nvidia/When2Call ; https://huggingface.co/datasets/Team-ACE/ToolACE",
        "licence": "When2Call CC-BY-4.0; ToolACE Apache-2.0 (from the dataset cards)",
        "train": write_jsonl(D / "train.jsonl", flat(tr)), "val": write_jsonl(D / "val.jsonl", flat(va)),
        "pairs": {"train": len(tr), "val": len(va)},
        "per_class": {s: dict(collections.Counter(r["answers"]["next_action"] for r in flat(ps)))
                      for s, ps in (("train", tr), ("val", va))},
        "pairs_by_source": dict(collections.Counter(p[0]["source"] for p in keep)),
        "mean_tools": {"all": round(sum(allt) / max(1, len(allt)), 3),
                       **{k: round(sum(v) / len(v), 3) for k, v in sorted(ntools.items())}},
        "mean_user_chars": {k: round(sum(v) / len(v), 1) for k, v in sorted(uchars.items())},
        "source_rows": len(rows), "skipped": dict(sorted(skipped.items())), "dedupe_vs_heldout": rm,
    }
    save_report("tool_calling_cf", info)
    print("tool_calling_cf", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
