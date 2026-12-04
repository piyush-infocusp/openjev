"""Shared helpers for the dataset v2 build (converters/v2/*.py -> data_v2/<source>/).

Every record is a plain Jev request + answers dict (openjev/data.py). Nothing here adds a
type or a field: helpers only reorder options, restyle option names (with the answer mapped
through the same function) and validate with openjev.data.record_from_dict.

Downloaded data is untrusted: run these scripts with `python -I` from the repo root, and keep
raw downloads under data_v2/raw/<source>/ (never next to code).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from openjev.data import record_from_dict  # noqa: E402

OUT = ROOT / "data_v2"
RAW = OUT / "raw"
SEED = 20261126


# ------------------------------------------------------------------ validation / io

def check(rec: dict) -> dict:
    """Repo validation (schema + labels) plus the checks record_from_dict cannot see:
    unique option names after restyling, answer present, criteria types."""
    record_from_dict(rec)
    for name, q in rec["questions"].items():
        y = rec["answers"].get(name)
        if q["type"] == "choice":
            assert isinstance(q["criteria"], dict) and 2 <= len(q["criteria"]) <= 255, name
            assert y is None or y in q["criteria"], (name, y)
        elif q["type"] == "score":
            assert isinstance(q["criteria"], list) and len(q["criteria"]) >= 2, name
        elif q["type"] == "noul":
            assert y is None or isinstance(y, bool), (name, y)
    return rec


def write_jsonl(path: Path, recs) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in recs:
            check(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def rng_for(*key) -> random.Random:
    """A Random seeded from a stable string key (python's hash() is salted per process)."""
    h = hashlib.sha256(":".join(map(str, (SEED, *key))).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def split_train_val(recs: list, val_frac: float, key: str) -> tuple[list, list]:
    """Seeded split; val is a `val_frac` slice."""
    idx = list(range(len(recs)))
    rng_for("split", key).shuffle(idx)
    nv = max(1, round(val_frac * len(recs))) if len(recs) > 20 else 0
    v = set(idx[:nv])
    return [r for i, r in enumerate(recs) if i not in v], [r for i, r in enumerate(recs) if i in v]


# ------------------------------------------------------------------ augmentation

def shuffle_choices(rec: dict, rng: random.Random) -> dict:
    """Shuffle the option order of every choice question (score levels stay ordered)."""
    for q in rec["questions"].values():
        if q["type"] == "choice":
            items = list(q["criteria"].items())
            rng.shuffle(items)
            q["criteria"] = dict(items)
    return rec


_SPLIT = re.compile(r"[_\-\s]+")


def words(name: str) -> list[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name.strip())
    return [w for w in _SPLIT.split(s) if w]


def style(name: str, kind: str) -> str:
    """snake_case | Title Case | Sentence case of an option name."""
    w = words(name)
    if not w:
        return name
    if kind == "snake":
        return "_".join(x.lower() for x in w)
    if kind == "title":
        return " ".join(x if x.isupper() and len(x) > 1 else x.capitalize() for x in w)
    if kind == "sentence":
        return " ".join([w[0].capitalize(), *[x if x.isupper() and len(x) > 1 else x.lower() for x in w[1:]]])
    return name


STYLES = ("snake", "title", "sentence")


def restyle_choice(rec: dict, qname: str, kind: str) -> bool:
    """Rename the options of one choice question with `style`, mapping the answer too.
    Returns False (record unchanged) if two options would collide."""
    q = rec["questions"][qname]
    new = {style(k, kind): v for k, v in q["criteria"].items()}
    if len(new) != len(q["criteria"]):
        return False
    m = {k: style(k, kind) for k in q["criteria"]}
    q["criteria"] = new
    y = rec["answers"].get(qname)
    if y is not None:
        rec["answers"][qname] = m[y]
    return True


# ------------------------------------------------------------------ dedupe vs held-out

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z]+", " ", s.lower())).strip()


def shingles(s: str, k: int = 5) -> set:
    s = norm(s)
    if len(s) < k:
        return {zlib.crc32(s.encode())}
    return {zlib.crc32(s[i:i + k].encode()) for i in range(len(s) - k + 1)}


class NearDup:
    """Exact (normalized-text sha1) + near-duplicate (char-5gram Jaccard >= thr) index over
    a reference set (DecisionBench HELD-OUT states). MinHash 64 perms, LSH 16 bands x 4 rows
    to find candidates, then the exact Jaccard on the candidates decides."""

    PERMS, BANDS = 64, 16

    def __init__(self, texts: list[str], thr: float = 0.8):
        import numpy as np
        self.np, self.thr = np, thr
        r = np.random.RandomState(SEED)
        self.p = np.uint64((1 << 61) - 1)
        self.a = r.randint(1, 1 << 31, self.PERMS).astype(np.uint64)
        self.b = r.randint(0, 1 << 31, self.PERMS).astype(np.uint64)
        self.exact = {hashlib.sha1(norm(t).encode()).hexdigest() for t in texts}
        self.sh, self.buckets = [], {}
        for i, t in enumerate(texts):
            s = shingles(t)
            self.sh.append(s)
            for key in self._bands(s):
                self.buckets.setdefault(key, []).append(i)

    def _bands(self, s: set):
        np = self.np
        x = np.fromiter(s, dtype=np.uint64, count=len(s))
        mh = ((np.outer(x, self.a) + self.b) % self.p).min(axis=0)
        rows = self.PERMS // self.BANDS
        return [(b, mh[b * rows:(b + 1) * rows].tobytes()) for b in range(self.BANDS)]

    def is_dup(self, text: str) -> str | None:
        """'exact' | 'near' | None."""
        if hashlib.sha1(norm(text).encode()).hexdigest() in self.exact:
            return "exact"
        s = shingles(text)
        seen = set()
        for key in self._bands(s):
            for i in self.buckets.get(key, ()):
                if i in seen:
                    continue
                seen.add(i)
                o = self.sh[i]
                if min(len(s), len(o)) < self.thr * max(len(s), len(o)):   # J <= min/max
                    continue
                if len(s & o) / max(1, len(s | o)) >= self.thr:
                    return "near"
        return None


def heldout_index(thr: float = 0.8) -> NearDup:
    p = OUT / "decisionbench" / "decisionbench.heldout.jsonl"
    return NearDup([r["state"] for r in read_jsonl(p)], thr)


def dedupe(recs: list, idx: NearDup) -> tuple[list, dict]:
    keep, rm = [], {"exact": 0, "near": 0}
    for r in recs:
        d = idx.is_dup(r["state"])
        if d:
            rm[d] += 1
        else:
            keep.append(r)
    return keep, rm


def save_report(source: str, info: dict) -> None:
    """data_v2/<source>/build_report.json: counts, removals, licence, url (manifest.py reads it)."""
    p = OUT / source / "build_report.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, indent=1, ensure_ascii=False))
