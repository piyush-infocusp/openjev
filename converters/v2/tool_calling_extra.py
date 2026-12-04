"""Extra When2Call-format `next_action` data -> data_v2/tool_calling_extra/{train,val}.jsonl

Goal: more training signal for call_tool / ask_for_missing_info / cannot_answer (the model's call_tool
recall on When2Call test is low). Record format, question text and criteria are the When2Call ones
(imported from tool_calling.py); answer_directly is listed but never gold.

Every row is built from a real dataset row. There is no template/synthetic generator any more (removed after the
2026-12-03 audit: invented sentences + values).
Sources (raw downloads under data_v2/raw/<name>/, all permissive):
  apigen   argilla/apigen-function-calling (CC-BY-4.0; contains the xLAM-60k rows (origin xLAM) plus
           distilabel rows). Salesforce/xlam-function-calling-60k itself is gated (no access).
  glaive   glaiveai/glaive-function-calling-v2 (Apache-2.0)
  hermes   NousResearch/hermes-function-calling-v1, func-calling-singleturn (Apache-2.0)
  toolace  Team-ACE/ToolACE (Apache-2.0): first assistant replies that are text, not a call
Skipped on purpose: BFCL (gorilla-llm/Berkeley-Function-Calling-Leaderboard): the When2Call test set
is built from BFCL v2 Live Simple/Multiple, so it is the eval set here.

Labels
  call   : exactly one distinct tool called, every required arg present in the call.
  ask    : real asks: glaive rows where the assistant asked first and the later call's values are absent from the first
           user turn; ToolACE replies that name a listed tool, say a required argument is missing and ask for it.
           Derived asks (xLAM, hermes): delete one required (no default) arg value that occurs exactly once, with
           word boundaries, in the user text; the edited text is kept only if the cut is grammatical (junction_ok)
           and neither the value nor any content word of it remains.
  cannot : real: glaive refusals, ToolACE "no listed function can do this" replies (own, often empty, tool list).
           Derived: xLAM call rows with the called tool and every listed tool that could still do it removed, only
           when the tool needs external data (otherwise the model could answer directly). distilabel "cannot be
           answered" rows are NOT used (audit: >50% are directly answerable computations).
Shortcut control: tool-count distribution is sampled per class from the When2Call test; decoys pass the
same filter in every class.
Leakage: rows whose user text has token-Jaccard >= 0.8 with any When2Call test `question` or
`orig_question` are dropped (counted in stats.json), then common.dedupe vs the DecisionBench held-out set.
Classes are NOT forced equal (that would throw real rows away): stats.json has suggested_loss_weights.

    .venv/bin/python -I converters/v2/tool_calling_extra.py
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script dir
from common import OUT, RAW, dedupe, heldout_index, norm, rng_for, save_report, shuffle_choices, write_jsonl  # noqa: E402
from tool_calling import ACTIONS, INSTR, TOOL_INSTR, STOP, render_tools, toks  # noqa: E402

D = OUT / "tool_calling_extra"
CLASSES = ("call_tool", "ask_for_missing_info", "cannot_answer")
MAX_SAME_USER = 2         # per (class, normalised user text)
MAX_RATIO = 1.5           # largest class <= 1.5 x smallest (rows are never invented to fill the small ones)
PREP = r"(?:in|for|at|of|from|to|on|with|about|named|called|by|using|as|near|around|within|into|between|and|the|a|an)"
DANGLING = {"in", "for", "at", "of", "from", "to", "on", "with", "about", "named", "called", "by", "using", "as",
            "near", "around", "within", "into", "between", "and", "the", "a", "an", "or"}

# per-source, per-class caps (rows before balancing)
CAPS = {
    "apigen_xlam": {"call_tool": 2600, "ask_for_missing_info": 3200, "cannot_answer": 2600},
    "apigen_distilabel": {"call_tool": 500, "ask_for_missing_info": 0, "cannot_answer": 0},
    "glaive": {"call_tool": 900, "ask_for_missing_info": 1600, "cannot_answer": 900},
    "hermes": {"call_tool": 800, "ask_for_missing_info": 0, "cannot_answer": 400},   # derived asks audited out (~60% ungrammatical)
    "toolace": {"ask_for_missing_info": 1000, "cannot_answer": 1000},
}


# ------------------------------------------------------------------ tool normalisation / pool

def norm_tool(t) -> dict | None:
    """-> {name, description, parameters: {type, properties, required}} (what render_tools reads)."""
    if isinstance(t, str):
        try:
            t = json.loads(t)
        except ValueError:
            return None
    if not isinstance(t, dict):
        return None
    if isinstance(t.get("function"), dict):
        t = t["function"]
    name = t.get("name")
    if not name or not isinstance(name, str):
        return None
    p = t.get("parameters") or {}
    if not isinstance(p, dict):
        return None
    if isinstance(p.get("properties"), dict):                       # OpenAI / glaive / hermes
        props = {k: (v if isinstance(v, dict) else {}) for k, v in p["properties"].items()}
        rq = p.get("required") if isinstance(p.get("required"), list) else t.get("required")
        req = [r for r in (rq if isinstance(rq, list) else []) if r in props]
    else:                                                           # xLAM style: args directly under parameters
        props = {k: (v if isinstance(v, dict) else {}) for k, v in p.items() if k not in ("type", "required")}
        req = [k for k, v in props.items() if "default" not in v and "optional" not in str(v.get("type", "")).lower()]
    return {"name": name, "description": str(t.get("description") or ""),
            "parameters": {"type": "object", "properties": props, "required": req}}


def req_args(t: dict) -> list[str]:
    return list(t["parameters"]["required"])


def nname(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def ttoks(t: dict) -> set:
    return toks(t["name"].replace("_", " ") + " " + t["description"])


def jac(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def qtoks(s: str) -> set:
    return toks(s)


class Pool:
    """All distinct tools seen (by normalised name) for decoys."""

    def __init__(self):
        self.tools, self.tok, self.seen, self.kind = [], [], set(), []
        self.api = []                      # indices of API-style tools (xLAM / glaive / hermes), not python helpers

    def add(self, t: dict, api: bool = True):
        k = nname(t["name"])
        if k in self.seen:
            return
        self.seen.add(k)
        if api:
            self.api.append(len(self.tools))
        self.tools.append(t)
        self.tok.append(ttoks(t))

    def decoys(self, rng, k: int, gold: list[dict], user: str, taken: list[dict], tries: int = 400,
               py: bool = False) -> list[dict]:
        """k tools that cannot do the user's request: description Jaccard < 0.3 with every gold tool, a
        different required-arg set, different name, and <= 1-2 content tokens shared with the user text.
        Same filter for every class, so decoys never reveal the label."""
        out, names = [], {nname(t["name"]) for t in gold + taken}
        gt = [ttoks(t) for t in gold]
        gr = [frozenset(req_args(t)) for t in gold]
        q = qtoks(user)
        lim = 1 if rng.random() < 0.6 else 2
        for _ in range(tries):
            if len(out) >= k:
                break
            i = rng.choice(self.api) if (self.api and not py and rng.random() < 0.85) else rng.randrange(len(self.tools))
            c = self.tools[i]
            if nname(c["name"]) in names:
                continue
            if any(jac(self.tok[i], g) >= 0.3 for g in gt):
                continue
            if frozenset(req_args(c)) in gr and gr[0]:
                continue
            if len(self.tok[i] & q) > lim:
                continue
            names.add(nname(c["name"]))
            out.append(c)
        return out


def ok_extra(t: dict, gold: list[dict], user: str, lim: int = 1) -> bool:
    """Is a row-own non-gold tool safe to keep (same filter as Pool.decoys)?"""
    tt = ttoks(t)
    return (all(jac(tt, ttoks(g)) < 0.3 for g in gold) and frozenset(req_args(t)) not in {frozenset(req_args(g)) for g in gold}
            and len(tt & qtoks(user)) <= lim and nname(t["name"]) not in {nname(g["name"]) for g in gold})


# ------------------------------------------------------------------ record construction

def tool_counts() -> dict:
    """Per-class tool-count distribution of the When2Call test MCQ (clipped to <= 10)."""
    c = {k: collections.Counter() for k in CLASSES}
    m = {"tool_call": "call_tool", "request_for_info": "ask_for_missing_info", "cannot_answer": "cannot_answer"}
    for l in open(RAW / "when2call" / "test" / "when2call_test_mcq.jsonl"):
        t = json.loads(l)
        n = len(t["tools"])
        if n <= 10:
            c[m[t["correct_answer"]]][n] += 1
    out = {}
    for k, v in c.items():
        if k != "cannot_answer":
            v.pop(0, None)
        ks = sorted(v)
        out[k] = (ks, [v[i] for i in ks])
    return out


def build_state(rng, label: str, user: str, gold: list[dict], extras: list[dict], pool: Pool, counts: dict, py: bool = False):
    """Tool list of class-specific size k: gold (kept for call/ask) + safe own extras + decoys."""
    ks, ws = counts[label]
    k = rng.choices(ks, ws)[0]
    keep = list(gold) if label != "cannot_answer" else []
    if label == "call_tool" and gold:
        keep = gold[:1]
    k = max(k, len(keep))
    rest = [t for t in extras if ok_extra(t, gold, user)]
    rng.shuffle(rest)
    tools = keep + rest[:max(0, k - len(keep))]
    if len(tools) < k:
        tools += pool.decoys(rng, k - len(tools), gold, user, tools, py=py)
    rng.shuffle(tools)
    return tools


def make_record(rid: str, source: str, tools: list[dict], user: str, label: str, called: str | None, rng) -> dict:
    qs = {"next_action": {"type": "choice", "instructions": rng.choice(INSTR), "criteria": dict(ACTIONS)}}
    ans = {"next_action": label}
    names = [t["name"] for t in tools]
    if label == "call_tool" and called in names and len(set(names)) == len(names) >= 2:
        qs["tool"] = {"type": "choice", "instructions": rng.choice(TOOL_INSTR),
                      "criteria": {t["name"]: str(t.get("description", ""))[:200] for t in tools}}
        ans["tool"] = called
    rec = {"id": rid, "source": source, "domain": "agent_control",
           "state": f"{render_tools(tools)}\n\nUser: {user}", "questions": qs, "answers": ans, "weight": 1.0}
    return shuffle_choices(rec, rng)


# ------------------------------------------------------------------ ask: value removal

def find_value(user: str, val) -> re.Match | None:
    """The single, boundary-delimited occurrence of `val` in `user` (else None)."""
    v = str(val).strip()
    if len(v) < 3 or len(v) > 40 or len(v.split()) > 5 or '"' in v:
        return None
    pat = r"(?<![\w.,\-])" + re.escape(v) + r"(?![\w\-]|[.,]\d)"
    ms = list(re.finditer(pat, user, re.I))
    return ms[0] if len(ms) == 1 else None


# words that cannot end the text before a cut (they need an object) ...
NEEDS_OBJ = DANGLING | {"if", "whether", "that", "which", "who", "is", "are", "was", "were", "be", "been", "my", "your", "our",
                        "their", "his", "her", "its", "this", "these", "those", "some", "any", "each", "every", "than", "then",
                        "so", "but", "also", "please", "set", "located", "titled", "named", "called", "ending", "starting",
                        "identified", "labeled", "labelled", "namely", "like", "such", "including", "e.g", "id", "am", "i'm",
                        "born", "worth", "equal", "equals", "made", "known", "given", "taken", "seen", "done", "based", "situated"}
# ... and the only words that may follow it (the cut was an apposition: "the IP address 1.2.3.4 is valid")
AUX_AFTER = {"is", "are", "was", "were", "has", "have", "had", "can", "will", "would", "should", "does", "do", "did",
             "then", "so", "because", "which", "that", "if", "when", "while", "before", "after"}   # not and/or/but: "the GCD and 42"
STOPW = {"the", "and", "for", "with", "that", "this", "from", "your", "have", "will", "are", "was", "not", "all", "any"}


def junction_ok(left: str, right: str) -> bool:
    """Is `left + ' ' + right` (the text around a deleted value) a grammatical join?  left/right are the texts
    before and after the cut.  Conservative on purpose: unknown shapes are rejected."""
    lw = re.findall(r"[A-Za-z']+|\d+|[^\sA-Za-z\d]", left.rstrip())
    last = lw[-1] if lw else ""
    if not last or not re.match(r"[A-Za-z\d']", last) or last.lower() in NEEDS_OBJ:   # '', ',', ':', 'of' ...
        return False
    if re.search(r"(?:ed|ing)$", last.lower()) and not last.lower() in {"string", "thing", "king", "ring", "spring", "morning",
                                                                           "evening", "building", "meeting", "listing", "ping"}:
        return False
    r = right.lstrip()
    if not r:
        return True
    if r[0] in ".?!":
        return True
    if r[0] in ",;:)":
        return not re.search(r"[,;:(]$", left.rstrip())
    m = re.match(r"[A-Za-z']+", r)
    return bool(m and m.group(0).lower() in AUX_AFTER)


def content_words(v: str) -> set:
    return {w for w in re.findall(r"[a-z]+|\d+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(v)).lower())
            if (len(w) >= 4 and w not in STOPW) or w.isdigit()}


def remove_value(user: str, val) -> str | None:
    """Delete `val` (with quotes and one preceding preposition); None if the rewrite looks unclean: the value or
    one of its content words stays in the text, the cut leaves a dangling/ungrammatical join, an empty `Label:`
    field or a stray comma."""
    m = find_value(user, val)
    if not m:
        return None
    s, e = m.start(), m.end()
    if s > 0 and user[s - 1] in "'\"`“‘" and e < len(user) and user[e] in "'\"`”’":
        s, e = s - 1, e + 1
    for _ in range(3):                       # dangling "for the ID " / "of $" before the value
        pre = re.search(r"(?:\b(?:" + PREP + r"|id|number|code|name|key|symbol|value)\s+|[$€£₹¥#]\s?)$", user[:s], re.I)
        if not pre:
            break
        s = pre.start()
    if not junction_ok(user[:s], user[e:]):
        return None
    out = (user[:s] + " " + user[e:])
    out = re.sub(r"\s+([,;:!?]|\.(?=\s|$))", r"\1", out)          # not ' .py': keep the dot of an extension
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    out = re.sub(r"\(\s*\)|''|\"\"|,\s*,", "", out).strip()
    if len(out.split()) < 3 or str(val).strip().lower() in out.lower():
        return None
    low = out.lower()
    words = content_words(val)
    if words and sum(bool(re.search(r"(?<![a-z\d])" + re.escape(w) + r"(?![a-z\d])", low)) for w in words) * 2 >= len(words):
        return None                           # half of the value's content words are still there: paraphrase leak
    left_words = {w for w in re.findall(r"[a-z]{4,}", low)}
    if any(not v.isdigit() and (v in w or w in v) for v in words for w in left_words):
        return None                           # 'weekly' vs 'week', 'rainforest' vs 'forest': same stem still in the text
    if re.search(r"[,;:]\s*(?:\n|$)|[,;:]\s*[.?!]|:\s*[\n,]", out):
        return None
    last = re.sub(r"[.?!\s]+$", "", out)
    lw = re.findall(r"[A-Za-z]+$", last)
    if lw and lw[0].lower() in DANGLING:
        return None
    return out


PLURAL = re.compile(r"\b(anagrams|numbers|strings|phrases|words|lists|points|both|two)\b|\b(?:an|the) (?:end|start|initial)\s*[,.]", re.I)


def ask_candidate(user: str, tool: dict, args: dict, rng) -> tuple[str, str, str] | None:
    """-> (new_user, arg, removed value) for one required arg whose value can be removed cleanly."""
    props = tool["parameters"]["properties"]
    cand = [a for a in req_args(tool) if a in args and "default" not in props.get(a, {})
            and isinstance(args[a], (str, int, float)) and not isinstance(args[a], bool)]
    rng.shuffle(cand)
    for a in cand:
        v = args[a]
        # other args' values must not contain/cover this value (removing it would hide them too)
        if any(str(v).lower() in str(w).lower() for b, w in args.items() if b != a and isinstance(w, (str, int, float))):
            continue
        new = remove_value(user, v)
        if new and PLURAL.search(new) and sum(str(w).lower() in user.lower() for w in args.values() if isinstance(w, (str, int, float))) >= 2:
            continue                      # one of several parallel values cut: 'are anagrams', 'two binary numbers 101'
        if new:
            return new, a, str(v)
    return None


# ------------------------------------------------------------------ item sources

class Item:
    """One call example: user text, normalised tools (own), the called tool, its args."""

    def __init__(self, src, uid, user, tools, called, args):
        self.src, self.uid, self.user, self.tools, self.called, self.args = src, uid, user, tools, called, args


def calls_ok(tools: list[dict], calls: list[tuple[str, dict]]) -> tuple[dict, dict] | None:
    """Exactly one distinct tool called and every required arg present -> (tool, args of first call)."""
    names = {n for n, _ in calls}
    if len(names) != 1 or not calls:
        return None
    t = {x["name"]: x for x in tools}.get(calls[0][0])
    if not t:
        return None
    for _, a in calls:
        if not isinstance(a, dict) or any(r not in a or a[r] in (None, "") for r in req_args(t)):
            return None
    if len(calls) > 1:       # parallel calls of one tool: ask/cannot derivation uses only single-call rows
        return t, {**calls[0][1], "__multi__": True}
    return t, calls[0][1]


def load_apigen(pool: Pool, skipped):
    import pandas as pd
    df = pd.read_parquet(RAW / "apigen" / "data" / "train-00000-of-00001.parquet")
    items, neg = [], []
    for i, r in enumerate(df.itertuples(index=False)):
        src = "apigen_xlam" if r.origin == "xLAM" else "apigen_distilabel"
        try:
            tools = [x for x in (norm_tool(t) for t in json.loads(r.tools)) if x]
        except ValueError:
            skipped[src + ":bad_tools"] += 1
            continue
        for t in tools:
            pool.add(t, api=(src == "apigen_xlam"))
        user = str(r.query).strip()
        a = str(r.answers).strip()
        if a.startswith("["):
            try:
                calls = [(c["name"], c.get("arguments")) for c in json.loads(a)]
            except (ValueError, KeyError, TypeError, AttributeError):
                skipped[src + ":bad_answer"] += 1
                continue
            ok = calls_ok(tools, calls)
            if not ok:
                skipped[src + ":call_not_ok"] += 1
                continue
            items.append(Item(src, f"{src}-{i}", user, tools, ok[0]["name"], ok[1]))
        elif "cannot be answered" in a.lower():
            neg.append(Item(src, f"{src}-{i}", user, tools, None, {}))
        else:
            skipped[src + ":other_text"] += 1
    return items, neg


def split_glaive_system(s: str) -> list[dict]:
    out, dec, i = [], json.JSONDecoder(), 0
    while True:
        i = s.find("{", i)
        if i < 0:
            return out
        try:
            o, j = dec.raw_decode(s[i:])
        except ValueError:
            i += 1
            continue
        t = norm_tool(o)
        if t:
            out.append(t)
        i += j


GL_TURN = re.compile(r"(?:^|\n\n\n)(USER|ASSISTANT|FUNCTION RESPONSE): ")


def glaive_call(txt: str) -> tuple[str, dict] | None:
    m = re.search(r'"name":\s*"([^"]+)"', txt)
    if not m:
        return None
    a = re.search(r"\"arguments\":\s*'(.*)'\s*}\s*$", txt.strip().replace("<|endoftext|>", "").strip(), re.S)
    try:
        args = json.loads(a.group(1)) if a else {}
    except ValueError:
        return None
    return m.group(1), args if isinstance(args, dict) else {}


def load_glaive(pool: Pool, skipped):
    data = json.load(open(RAW / "glaive" / "glaive-function-calling-v2.json"))
    call_items, ask_items, cannot_items = [], [], []
    uc = collections.Counter()
    refusal = re.compile(r"^(i'm sorry|i am sorry|sorry|i apologi[sz]e|unfortunately|i'm afraid|i am afraid|i'm unable|i am unable)", re.I)
    need = re.compile(r"\b(provide|specify|could you|can you|please|what is|what's|which|tell me|let me know)\b", re.I)
    for i, x in enumerate(data):
        tools = split_glaive_system(x["system"])
        if not tools:
            skipped["glaive:no_tools"] += 1
            continue
        for t in tools:
            pool.add(t)
        parts = GL_TURN.split(x["chat"])
        turns = [(parts[j], parts[j + 1].replace("<|endoftext|>", "").strip()) for j in range(1, len(parts) - 1, 2)]
        if len(turns) < 2 or turns[0][0] != "USER" or turns[1][0] != "ASSISTANT":
            skipped["glaive:shape"] += 1
            continue
        user, reply = turns[0][1], turns[1][1]
        if reply.startswith("<functioncall>"):
            c = glaive_call(reply[len("<functioncall>"):])
            ok = c and calls_ok(tools, [c])
            if ok:
                call_items.append(Item("glaive", f"glaive-{i}", user, tools, ok[0]["name"], ok[1]))
            else:
                skipped["glaive:call_not_ok"] += 1
            continue
        later = [glaive_call(v[len("<functioncall>"):]) for r, v in turns[2:] if r == "ASSISTANT" and v.startswith("<functioncall>")]
        later = [c for c in later if c]
        if later:                                              # asked first, then called
            c = later[0]
            t = {y["name"]: y for y in tools}.get(c[0])
            miss = [a for a in (req_args(t) if t else []) if a in c[1] and str(c[1][a]).lower() not in user.lower()]
            if (t and "?" in reply and need.search(reply) and len(reply) < 400 and miss and not refusal.match(reply)
                    and not re.search(r"\b(i can't|i cannot|unable)\b", reply, re.I)):
                ask_items.append(Item("glaive", f"glaive-{i}", user, tools, t["name"], {"__ask__": (miss[0], str(c[1][miss[0]]))}))
            else:
                skipped["glaive:ask_unclear"] += 1
            continue
        if refusal.match(reply) and not need.search(reply.split(".")[0]) and "?" not in reply[:120]:
            cannot_items.append(Item("glaive", f"glaive-{i}", user, tools, None, {}))
        else:
            skipped["glaive:skip_text"] += 1
    # cap repeats of the same user text (thousands of 'book a flight' / 'order a pizza')
    def cap(items, kind):
        out, seen = [], collections.Counter()
        for it in items:
            k = norm(it.user)
            seen[k] += 1
            if seen[k] <= 2:
                out.append(it)
            else:
                skipped[f"glaive:repeat_{kind}"] += 1
        return out
    return cap(call_items, "call"), cap(ask_items, "ask"), cap(cannot_items, "cannot")


def load_hermes(pool: Pool, skipped):
    data = json.load(open(RAW / "hermes" / "func-calling-singleturn.json"))
    items = []
    for i, x in enumerate(data):
        cv = x["conversations"]
        if len(cv) < 3 or cv[0]["from"] != "system" or cv[1]["from"] != "human" or cv[2]["from"] != "gpt":
            skipped["hermes:shape"] += 1
            continue
        s = cv[0]["value"]
        m = re.search(r"<tools>\s*(\[.*?\])\s*</tools>", s, re.S)
        try:
            tools = [t for t in (norm_tool(o) for o in json.loads(m.group(1))) if t]
        except (ValueError, AttributeError):
            skipped["hermes:bad_tools"] += 1
            continue
        for t in tools:
            pool.add(t)
        calls = []
        for b in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", cv[2]["value"], re.S):
            try:
                o = json.loads(b)
            except ValueError:
                try:
                    import ast
                    o = ast.literal_eval(b)
                except (ValueError, SyntaxError):
                    o = None
            if isinstance(o, dict) and "name" in o:
                calls.append((o["name"], o.get("arguments")))
        ok = calls_ok(tools, calls) if calls else None
        if not ok:
            skipped["hermes:call_not_ok"] += 1
            continue
        items.append(Item("hermes", f"hermes-{i}", cv[1]["value"].strip(), tools, ok[0]["name"], ok[1]))
    return items


EXTERNAL = re.compile(r"\b(api|fetch\w*|retriev\w*|search\w*|look ?up|database|service|current|latest|real[- ]time|live|download\w*|"
                      r"upload\w*|send\w*|book\w*|reserve\w*|place[sd]? (an? )?order|schedul\w*|stream\w*|track\w*|endpoint|"
                      r"server|website|url|account|profile|weather|stock|news|flight|hotel|video|social)\b", re.I)


def needs_external(t: dict) -> bool:
    """Does the tool fetch/act on outside data? Derived `cannot` rows are only valid for those: dropping a pure
    computation helper (gcd, sort, palindrome) leaves a request the model can just answer."""
    return bool(EXTERNAL.search(t["name"].replace("_", " ") + " " + t["description"]))


TA_ASK = re.compile(r"\b(please (provide|specify|tell|share|let me know|give)|could you (please )?(provide|specify|tell|share)|"
                    r"can you (please )?(provide|specify|tell|share)|may i have|what is the)\b", re.I)
TA_MISSING = re.compile(r"\b(lacks?|missing|not (provided|specified|given|mentioned)|require[sd]?|need|does not (provide|include|specify))\b", re.I)
TA_NONE = re.compile(r"(\bno (relevant |suitable |available |appropriate |matching )?(function|tool)|\bnone of the (provided |given |available |listed )?"
                     r"(functions|tools)|(function|tool)s? (list |set )?(provided )?(is|are) empty|\bnot (include|provide|support|offer) any|"
                     r"no available functions|(does|do) not include any|no (function|tool)s? (is|are|available))", re.I)


def load_toolace(skipped):
    """Real replies of ToolACE whose first assistant turn is text.
    ask   : the reply names a listed tool, says a required argument is missing and asks the user for it.
    cannot: the reply says no listed tool can do it (the row's own tool list, often empty); it does not ask."""
    data = json.load(open(RAW / "toolace" / "data.json"))
    dec = json.JSONDecoder()
    ask, cannot = [], []
    for i, x in enumerate(data):
        cv = x["conversations"]
        if len(cv) < 2 or cv[0]["from"] != "user" or cv[1]["from"] != "assistant":
            skipped["toolace:shape"] += 1
            continue
        a = cv[1]["value"].strip()
        if not a or a[0] in "[<{":
            continue
        try:
            raw, _ = dec.raw_decode(x["system"][x["system"].index("["):])
        except (ValueError, KeyError):
            skipped["toolace:bad_tools"] += 1
            continue
        tools = [t for t in (norm_tool(o) for o in raw if isinstance(o, dict)) if t]
        user = cv[0]["value"].strip()
        if user.startswith("Role definition") or len(user) > 600:
            skipped["toolace:role_prompt_or_long"] += 1
            continue
        names = [t for t in tools if t["name"] in a]
        none, askd = bool(TA_NONE.search(a)), bool(TA_ASK.search(a))
        if askd and names and not none and len(a) < 500 and TA_MISSING.search(a):
            gold = [t for t in names if any(r in a for r in req_args(t))]
            if gold:
                ask.append(Item("toolace", f"toolace-{i}", user, tools, gold[0]["name"], {"__ask__": ("?", "?"), "__gold__": [g["name"] for g in gold]}))
                continue
        if none and not askd and not names and len(a) < 500:
            cannot.append(Item("toolace", f"toolace-{i}", user, tools, None, {}))
        else:
            skipped["toolace:unclear_text_reply"] += 1
    return ask, cannot


# ------------------------------------------------------------------ leakage / dedupe

def tokset(s: str) -> frozenset:
    return frozenset(re.findall(r"\w+", s.lower()))


class W2CTest:
    """Token-Jaccard >= thr against every When2Call test `question` and `orig_question`."""

    def __init__(self, thr: float = 0.8):
        self.thr, self.sets, self.idx = thr, [], collections.defaultdict(list)
        for l in open(RAW / "when2call" / "test" / "when2call_test_mcq.jsonl"):
            t = json.loads(l)
            for k in ("question", "orig_question"):
                if t.get(k):
                    self.sets.append(tokset(t[k]))
        for j, s in enumerate(self.sets):
            for w in s:
                self.idx[w].append(j)
        self.common = {w for w, v in self.idx.items() if len(v) > 400}

    def hit(self, user: str) -> bool:
        s = tokset(user)
        if not s:
            return False
        c = collections.Counter()
        for w in s - self.common:
            for j in self.idx.get(w, ()):
                c[j] += 1
        for j, n in c.items():
            o = self.sets[j]
            if n >= self.thr * max(1, min(len(s), len(o))) * 0.9 and len(s & o) / max(1, len(s | o)) >= self.thr:
                return True
        return False


# ------------------------------------------------------------------ main build

def build():
    skipped = collections.Counter()
    pool = Pool()
    ax, neg = load_apigen(pool, skipped)           # neg (distilabel "cannot be answered") is audited out, see docstring
    gc, ga, gn = load_glaive(pool, skipped)
    hm = load_hermes(pool, skipped)
    ta_ask, ta_can = load_toolace(skipped)
    counts = tool_counts()
    print("pool", len(pool.tools), "xlam", sum(i.src == "apigen_xlam" for i in ax), "distilabel_call",
          sum(i.src == "apigen_distilabel" for i in ax), "glaive", len(gc), len(ga), len(gn), "hermes", len(hm),
          "toolace", len(ta_ask), len(ta_can), flush=True)

    cands = collections.defaultdict(list)       # (source, class) -> [(rec, group, audit)]
    used = set()

    def emit(src, label, uid, user, gold, extras, called, group, audit=None, srcname=None):
        rng = rng_for("tcx", src, label, uid)
        tools = build_state(rng, label, user, gold, extras, pool, counts, py=(src == "apigen_distilabel"))
        rec = make_record(f"tcx-{uid}-{label[:4]}", srcname or src, tools, user, label, called, rng)
        cands[(src, label)].append((rec, group, audit))

    def derive(src, items, order_key):
        rng = rng_for("derive", src)
        items = [i for i in items if "__multi__" not in i.args]
        rng.shuffle(items)
        caps = CAPS[src]
        n_ask = 0
        for it in items:                                                  # pass 1: ask where a value can be removed
            if n_ask >= caps["ask_for_missing_info"]:
                break
            t = {x["name"]: x for x in it.tools}[it.called]
            c = ask_candidate(it.user, t, it.args, rng)
            if c:
                new, arg, val = c
                emit(src, "ask_for_missing_info", it.uid, new, [t], [x for x in it.tools if x is not t], it.called,
                     norm(it.user), {"arg": arg, "removed": val, "orig_user": it.user, "tool": it.called})
                used.add(it.uid)
                n_ask += 1
        rest = [i for i in items if i.uid not in used]
        n_call = n_can = 0
        for k, it in enumerate(rest):                                     # pass 2: alternate call / cannot
            t = {x["name"]: x for x in it.tools}[it.called]
            extras = [x for x in it.tools if x is not t]
            if (k % 2 == 0 or not needs_external(t)) and n_call < caps["call_tool"]:
                emit(src, "call_tool", it.uid, it.user, [t], extras, it.called, norm(it.user))
                n_call += 1
            elif k % 2 == 1 and n_can < caps["cannot_answer"] and needs_external(t):
                emit(src, "cannot_answer", it.uid, it.user, [t], extras, None, norm(it.user))
                n_can += 1
            if n_call >= caps["call_tool"] and n_can >= caps["cannot_answer"]:
                break

    derive("apigen_xlam", [i for i in ax if i.src == "apigen_xlam"], "x")
    derive("apigen_distilabel", [i for i in ax if i.src == "apigen_distilabel"], "d")
    derive("hermes", hm, "h")
    # glaive: native call / ask / cannot, plus derived ask / cannot from glaive call rows
    rng = rng_for("glaive-pick")
    for lab, items in (("call_tool", gc), ("ask_for_missing_info", ga), ("cannot_answer", gn)):
        items = list(items)
        rng.shuffle(items)
        for it in items[:CAPS["glaive"][lab]]:
            t = {x["name"]: x for x in it.tools}.get(it.called) if it.called else None
            gold = [t] if t else list(it.tools)
            audit = ({"arg": it.args["__ask__"][0], "removed": it.args["__ask__"][1], "orig_user": it.user, "tool": it.called}
                     if lab == "ask_for_missing_info" else None)
            emit("glaive", lab, it.uid, it.user, gold, [x for x in it.tools if x not in gold], it.called, norm(it.user), audit)
    # toolace: real text replies (own tool lists; the zero-tool cannot rows keep their empty list)
    rng = rng_for("toolace-pick")
    for lab, items in (("ask_for_missing_info", ta_ask), ("cannot_answer", ta_can)):
        items = list(items)
        rng.shuffle(items)
        for it in items[:CAPS["toolace"][lab]]:
            if lab == "ask_for_missing_info":
                gold = [x for x in it.tools if x["name"] in it.args["__gold__"]]
                t0 = gold[0]
                arg = next(r for r in req_args(t0))
                audit = {"arg": arg, "removed": None, "orig_user": it.user, "tool": t0["name"]}
                emit("toolace", lab, it.uid, it.user, gold, [x for x in it.tools if x not in gold], None, norm(it.user), audit)
            elif not it.tools:
                r = rng_for("toolace0", it.uid)
                rec = make_record(f"tcx-{it.uid}-cann", "toolace", [], it.user, lab, None, r)
                cands[("toolace", lab)].append((rec, norm(it.user), None))
            else:
                emit("toolace", lab, it.uid, it.user, [], list(it.tools), None, norm(it.user))
    return cands, skipped, pool


def main():
    cands, skipped, pool = build()
    test = W2CTest()
    idx = heldout_index()
    kept = collections.defaultdict(list)
    drops = collections.Counter()
    seen, reps = set(), collections.Counter()
    for (src, lab), rows in sorted(cands.items()):
        for rec, group, audit in rows:
            user = rec["state"].split("\n\nUser: ", 1)[1]
            if test.hit(user):
                drops["w2c_test_jaccard"] += 1
                drops[f"w2c_test_jaccard:{src}"] += 1
                continue
            if rec["state"] in seen:
                drops["exact_dup_state"] += 1
                continue
            seen.add(rec["state"])
            tk = (lab, norm(user))
            reps[tk] += 1
            if reps[tk] > MAX_SAME_USER:                        # templated xLAM prompts: 'What city is associated with the ZIP?'
                drops["same_user_text_repeat"] += 1
                continue
            kept[lab].append((src, rec, group, audit))
    # held-out near-dup (common.dedupe) on what is left
    for lab in CLASSES:
        recs = [r for _, r, _, _ in kept[lab]]
        keep, rm = dedupe(recs, idx)
        ids = {r["id"] for r in keep}
        drops["heldout_exact"] += rm["exact"]
        drops["heldout_near"] += rm["near"]
        kept[lab] = [x for x in kept[lab] if x[1]["id"] in ids]
    avail = {lab: len(v) for lab, v in kept.items()}
    n = min(avail.values())
    cap = int(MAX_RATIO * n)                               # real rows are kept; only the largest class is trimmed
    print("available per class", avail, "-> cap", cap, flush=True)
    final = []
    for lab in CLASSES:
        v = kept[lab]
        rng_for("balance", lab).shuffle(v)
        final += v[:cap]
    train, val, audit_rows = [], [], []
    for src, rec, group, audit in final:
        h = int(hashlib.sha256(f"tcx-split:{norm(rec['state'].split(chr(10) * 2 + 'User: ', 1)[1])}".encode()).hexdigest()[:8], 16) % 1000
        (val if h < 50 else train).append(rec)
        if audit is not None:
            audit_rows.append({"id": rec["id"], **audit, "source": src})
    rng_for("order").shuffle(train)
    rng_for("order-val").shuffle(val)
    nt, nv = write_jsonl(D / "train.jsonl", train), write_jsonl(D / "val.jsonl", val)
    with open(D / "audit.meta.jsonl", "w") as f:        # sidecar: removed value per ask row (tests)
        for a in audit_rows:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    stats = make_stats(train + val, nt, nv, avail, n, drops, skipped, src_of={r["id"]: s for s, r, _, _ in final})
    (D / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    save_report("tool_calling_extra", {
        "source": "argilla/apigen-function-calling (xLAM-60k + distilabel call rows) + glaive-function-calling-v2 + "
                  "hermes-function-calling-v1 (singleturn) + Team-ACE/ToolACE (text replies)",
        "url": "https://huggingface.co/datasets/argilla/apigen-function-calling ; "
               "https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2 ; "
               "https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1 ; "
               "https://huggingface.co/datasets/Team-ACE/ToolACE",
        "licence": "apigen/xLAM CC-BY-4.0; glaive Apache-2.0; hermes Apache-2.0; ToolACE Apache-2.0",
        "note": "Salesforce/xlam-function-calling-60k gated (no access); BFCL skipped (When2Call test is built from it)",
        "train": nt, "val": nv, "dedupe_removed": {"exact": drops["heldout_exact"], "near": drops["heldout_near"]},
        "w2c_test_leak_dropped": drops["w2c_test_jaccard"]})
    print(json.dumps(stats["summary"], indent=1))


def make_stats(recs, nt, nv, avail, n, drops, skipped, src_of):
    by = collections.defaultdict(list)
    for r in recs:
        by[r["answers"]["next_action"]].append(r)

    def ntools(r):
        st = r["state"].split("\n\nUser:", 1)[0]
        return 0 if st.endswith("none") else st.count("\n- ")

    def userlen(r):
        return len(r["state"].split("\n\nUser: ", 1)[1])

    per_class = {}
    for lab, rs in by.items():
        nts = [ntools(r) for r in rs]
        per_class[lab] = {"rows": len(rs), "tool_count_mean": round(sum(nts) / len(nts), 3),
                          "zero_tool_share": round(sum(x == 0 for x in nts) / len(nts), 3),
                          "state_chars_mean": round(sum(len(r["state"]) for r in rs) / len(rs)),
                          "user_chars_mean": round(sum(map(userlen, rs)) / len(rs)),
                          "non_ascii_user_share": round(sum(bool(re.search(r"[^\x00-\x7f]", r["state"].split("\n\nUser: ", 1)[1])) for r in rs) / len(rs), 4),
                          "source_mix": dict(collections.Counter(r["source"] for r in rs)),
                          "gen_source_mix": dict(collections.Counter(src_of[r["id"]] for r in rs))}
    allt = [ntools(r) for r in recs]
    cnt = {lab: len(rs) for lab, rs in by.items()}
    tot = sum(cnt.values())
    return {"summary": {"train": nt, "val": nv, "available_per_class_before_balance": avail, "min_class_available": n,
                        "class_rows": cnt,
                        "suggested_loss_weights": {lab: round(tot / (len(cnt) * c), 3) for lab, c in cnt.items()},
                        "tool_count_mean": round(sum(allt) / len(allt), 3), "dropped": dict(drops)},
            "per_class": per_class,
            "per_source_class": {s: dict(collections.Counter(r["answers"]["next_action"] for r in recs if src_of[r["id"]] == s))
                                 for s in sorted(set(src_of.values()))},
            "skipped_during_load": dict(skipped)}


if __name__ == "__main__":
    main()
