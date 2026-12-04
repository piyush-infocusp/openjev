"""Real-model check: the HF release gives the same probabilities as the eval_v2 scoring path
(eval_prism.load_prism + collect) of the original checkpoint. CPU, fp32 compute.

Run as three steps, each its own process (RAM: one Gemma 4 E2B at a time, ~14 GB):

    python hf_release/check_equivalence.py rows    --ckpt C --w2c W2C_VAL --db DB_HELDOUT --out D
    python hf_release/check_equivalence.py ref     --ckpt C --out D
    python hf_release/check_equivalence.py release --release R --out D
    python hf_release/check_equivalence.py compare --out D

RAM: a full fp32 Gemma 4 E2B text decoder is ~18.6 GB. Both sides therefore keep the
2.35B-element Per-Layer-Embedding (PLE) table in bf16 and everything else in fp32. The PLE
table is only a lookup (bf16 -> fp32 is exact, and its scale sqrt(256) = 16 is exact in
bf16), so this equals a full fp32 run. On the reference side the template tokens' PLE rows
are fp16 values that bf16 cannot hold; they are read from ple_rows.pt in fp32 instead, which
is what an fp32 table would hold. The reference is otherwise load_prism(ckpt, "cpu", "fp32").
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rss() -> float:
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def cmd_rows(a):
    from transformers import AutoTokenizer
    from openjev.data import read_jsonl
    from openjev.packing import request_lengths
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w2c = [json.loads(l) for l in open(a.w2c) if l.strip()][:a.n]
    db_raw = [json.loads(l) for l in open(a.db) if l.strip()]
    db_rec = list(read_jsonl(a.db))
    lens = request_lengths(tok, db_rec, 2048)
    ok = [i for i, n in enumerate(lens) if n <= a.cap]
    random.Random(a.seed).shuffle(ok)
    db = [db_raw[i] for i in sorted(ok[:a.n])]
    rows = [{"set": "when2call_val", **r} for r in w2c] + [{"set": "decisionbench_heldout", **r} for r in db]
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"rows": len(rows), "db_cap_tokens": a.cap, "db_eligible": len(ok)}))


def load_rows(out: Path):
    from openjev.data import record_from_dict
    raw = [json.loads(l) for l in open(out / "rows.jsonl")]
    return raw, [record_from_dict({k: v for k, v in r.items() if k != "set"}) for r in raw]


def fp32_except_ple(module: torch.nn.Module) -> None:
    """Every floating parameter / buffer to fp32, except the PLE table (stays bf16)."""
    with torch.no_grad():
        for name, sub in module.named_modules():
            if name.endswith("embed_tokens_per_layer"):
                continue
            for pn, p in list(sub.named_parameters(recurse=False)):
                if p.is_floating_point() and p.dtype != torch.float32:
                    sub._parameters[pn] = torch.nn.Parameter(p.data.float(), requires_grad=p.requires_grad)
            for bn, b in list(sub.named_buffers(recurse=False)):
                if b is not None and b.is_floating_point() and b.dtype != torch.float32 \
                        and not name.endswith("embed_tokens_per_layer"):
                    sub._buffers[bn] = b.float()


def cmd_ref(a):
    import eval_prism as ep
    import openjev.prism as prism
    from openjev.prism import PLE_ROWS
    out = Path(a.out)
    raw, recs = load_rows(out)
    real_convert = prism.convert_inplace
    prism.convert_inplace = lambda m, *x, **k: m          # build stays bf16 (RAM), see doc
    t0 = time.time()
    model, tok, margs = ep.load_prism(a.ckpt, "cpu", "fp32", 0)
    prism.convert_inplace = real_convert
    text = model._text_backbone()
    fp32_except_ple(model)
    assert model.get_input_embeddings().weight.dtype == torch.float32
    assert text.embed_tokens_per_layer.weight.dtype == torch.bfloat16
    rows = torch.load(Path(a.ckpt) / PLE_ROWS, map_location="cpu")
    tid = torch.tensor([int(i) for i in rows])
    tval = torch.stack([rows[str(int(i))].float() for i in tid])     # (n, L*P) fp32
    orig = text.get_per_layer_inputs
    L, P = text.config.num_hidden_layers, text.config.hidden_size_per_layer_input

    def ple_fp32(ids, embeds):
        p = orig(ids, embeds).float()                                  # bf16 * 16: exact
        m = ids[..., None] == tid.to(ids.device)
        hit = m.any(-1)
        if hit.any():
            k = m.long().argmax(-1)
            t = (tval.to(ids.device)[k] * 16.0).reshape(*ids.shape, L, P)
            p = torch.where(hit[..., None, None], t, p)
        return p
    assert float(text.embed_tokens_per_layer.embed_scale) == 16.0
    text.get_per_layer_inputs = ple_fp32
    load_s = time.time() - t0
    t1 = time.time()
    items = ep.collect(model, tok, recs, margs.max_state_tokens, "cpu", bs=1, max_tokens=0)
    res = {"load_s": round(load_s), "eval_s": round(time.time() - t1), "maxrss_gb": rss(),
           "embed_scale": float(text.embed_tokens.embed_scale),
           "items": [{"id": it["id"], "logits": it["logits"], "target": it["target"]} for it in items]}
    (out / "ref.json").write_text(json.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if k != "items"}))


def cmd_release(a):
    from transformers import AutoModel
    out = Path(a.out)
    raw, recs = load_rows(out)
    t0 = time.time()
    kw = {"revision": a.revision} if a.revision else {}
    m, li = AutoModel.from_pretrained(a.release, trust_remote_code=True, dtype=torch.bfloat16,
                                      output_loading_info=True, **kw)
    assert not li["missing_keys"] and not li["unexpected_keys"], li
    if a.compute == "fp32":
        fp32_except_ple(m)
    m.eval()
    load_s = time.time() - t0
    reqs = [{"state": r["state"], "questions": r["questions"]} for r in raw]
    t1 = time.time()
    logits = m.flag_logits(reqs, batch_size=1)
    answers = m.ask(reqs[:a.shuffle_n], batch_size=1)
    # shuffle check: the choice options of every request in a seeded random order
    rng = random.Random(0)
    shuf = []
    for r in reqs[:a.shuffle_n]:
        s = json.loads(json.dumps(r))
        for q in s["questions"].values():
            if q["type"] == "choice":
                it = list(q["criteria"].items())
                rng.shuffle(it)
                q["criteria"] = dict(it)
        shuf.append(s)
    shuffled = m.ask(shuf, batch_size=1)
    res = {"load_s": round(load_s), "eval_s": round(time.time() - t1), "maxrss_gb": rss(),
           "compute": a.compute, "logits": [[l.tolist() for l in per] for per in logits],
           "answers": answers, "shuffled": shuffled}
    (out / f"release_{a.compute}.json").write_text(json.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if k in ("load_s", "eval_s", "maxrss_gb")}))


def cmd_compare(a):
    from openjev.model import answers as oj_answers
    out = Path(a.out)
    raw, recs = load_rows(out)
    ref = json.loads((out / "ref.json").read_text())["items"]
    rel = json.loads((out / f"release_{a.compute}.json").read_text())
    report = {}
    by_set: dict = {}
    ans_all = rel["answers"] + [None] * (len(raw) - len(rel["answers"]))
    for r, item, per_q, ans, rec in zip(raw, ref, rel["logits"], ans_all, recs):
        assert item["id"] == r["id"]
        a_ = torch.tensor(per_q[0], dtype=torch.float64)
        b_ = torch.tensor(item["logits"], dtype=torch.float64)
        pa, pb = a_.softmax(-1), b_.softmax(-1)
        s = by_set.setdefault(r["set"], {"n": 0, "max_abs_prob": 0.0, "max_abs_logit": 0.0,
                                         "argmax_agree": 0, "release_correct": 0, "ref_correct": 0})
        s["n"] += 1
        s["max_abs_prob"] = max(s["max_abs_prob"], (pa - pb).abs().max().item())
        s["max_abs_logit"] = max(s["max_abs_logit"], (a_ - b_).abs().max().item())
        s["argmax_agree"] += int(pa.argmax() == pb.argmax())
        s["release_correct"] += int(pa.argmax().item() == item["target"])
        s["ref_correct"] += int(pb.argmax().item() == item["target"])
        # ask() == openjev.model.answers on the reference logits (shape + values)
        if ans is None:
            continue
        want = oj_answers([{"logits": b_.float()}], rec.schema)
        q = rec.schema.questions[0].name
        g, w = ans[q], want[q]
        assert g.keys() == w.keys() and g["type"] == w["type"], (g, w)
        assert g.get("choice") == w.get("choice") and g.get("legend") == w.get("legend")
        if "probabilities" in w:
            assert g["probabilities"].keys() == w["probabilities"].keys()
    shuf = {"n": len(rel["shuffled"]), "max_abs_prob": 0.0, "same_choice": 0}
    for orig, sh in zip(rel["answers"], rel["shuffled"]):
        for q, o in orig.items():
            if o["type"] != "choice":
                continue
            s2 = sh[q]
            shuf["same_choice"] += int(o["choice"] == s2["choice"])
            shuf["max_abs_prob"] = max(shuf["max_abs_prob"], max(
                abs(o["probabilities"][k] - s2["probabilities"][k]) for k in o["probabilities"]))
    report = {"compute": a.compute, "sets": by_set, "shuffle": shuf,
              "ask_matches_openjev_answers": True,
              "pass": all(v["max_abs_prob"] <= 1e-3 and v["argmax_agree"] == v["n"]
                          for v in by_set.values())}
    (out / f"compare_{a.compute}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--w2c", required=True)
    p.add_argument("--db", required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--cap", type=int, default=1536, help="max encoded tokens of a DecisionBench row")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("ref")
    p.add_argument("--ckpt", required=True)
    p = sub.add_parser("release")
    p.add_argument("--release", required=True, help="release dir or repo id")
    p.add_argument("--revision", default=None)
    p.add_argument("--compute", default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--shuffle-n", type=int, default=5, help="rows checked through ask() and shuffled")
    p = sub.add_parser("compare")
    p.add_argument("--compute", default="fp32", choices=["fp32", "bf16"])
    for p in sub.choices.values():
        p.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    {"rows": cmd_rows, "ref": cmd_ref, "release": cmd_release, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
