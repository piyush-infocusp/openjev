"""Weight-space programming: edit a train_prism.py checkpoint WITHOUT training.

Every edit is a pure function  checkpoint dir(s) -> NEW checkpoint dir  that loads with
eval_prism.load_prism / train_prism.build (--init) unchanged. Each output holds an
`edit.json`: the edit, its params, and the sha256 of every input file (and of the val /
train file a fit read), so the edit can be replayed.

  temperature  fold a scalar T into the flag head (weight / T, bias / T)  ==  logits / T.
               T is fitted by NLL on cached VAL logits (paths with "test"/"heldout" are
               refused). The head is ONE nn.Linear(H, 1) shared by every option of every
               question type: there is no per-primitive path, so no per-primitive variant.
  interp       weighted soup of N checkpoints (WiSE-FT): LoRA adapters, flag head, template
               delta and template embedding rows. space "delta" (default) sums the merged
               updates sum_i w_i s_i B_i A_i exactly (factors concatenated: rank sum r_i,
               optional --rank re-factor by QR + SVD); space "factors" averages A and B
               separately (classic LoRA soup; needs equal r / alpha). Weights (1, 0, ...)
               copy the first checkpoint bit-exact. --avg-steps RUN averages RUN/evals/step_*.
  task_vector  out = base + alpha * (B - A) in merged-delta space (base defaults to A, then
               = interp([A, B], [1 - alpha, alpha]), alpha outside [0, 1] extrapolates).
  steer        v = mean(module output at the gold option's <|flag|> | rows with gold == pos)
                   - mean(... | gold == neg) on TRAIN rows, at the output of one LoRA-wrapped
               linear module (default layers.L.mlp.down_proj); alpha * v is stored as the
               lora_B bias of that module (adapter_config lora_bias = true, PEFT multiplies the
               bias by the LoRA scaling, so bias = alpha * v / scaling; every other module gets
               an explicit zero bias). The bias is added at EVERY token, the same vector for
               every option: permutation-equivariant. Measured and added at the same place,
               so Gemma's post-norms after o_proj / down_proj see exactly what was measured.
               At the LAST layer it would be a no-op on choices (the linear head shifts every
               option's logit equally): steer a middle layer.

  python tools/weight_edit.py fold-temp --ckpt C --T 1.3 --out O
  python tools/weight_edit.py fit-temp --ckpt C --val V.val.jsonl --rows 2000 --out O
  python tools/weight_edit.py interp --ckpts A B --weights 0.3 0.7 --out O [--space factors] [--rank R]
  python tools/weight_edit.py interp --avg-steps RUN [--last-k 3] --out O
  python tools/weight_edit.py task-vector --a A --b B --alpha 1.5 [--base C] [--rank R] --out O
  python tools/weight_edit.py steer --ckpt C --train T.train.jsonl --layer 20 --alpha 2 --out O
  python tools/weight_edit.py sweep --edit temperature|interp|task_vector|steer --ckpt C \\
        [--ref A] --values 0,0.5,1 --val V.val.jsonl --rows 500 --out DIR
Sweep prints acc, NLL, ECE, samples/s and When2Call next_action per-class acc per value.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

ADAPTER = "adapter_model.safetensors"
ADAPTER_CFG = "adapter_config.json"
TENSOR_FILES = ("heads.pt", "template_delta.pt", "embeddings.pt")   # combined by every weight edit
PLE = "ple_rows.pt"            # frozen template PLE rows: must be identical to combine
EDIT = "edit.json"
W2C_Q = "next_action"


# ---------------------------------------------------------------- provenance

def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def ckpt_hashes(ckpt) -> dict:
    """{file: sha256} of every file of a checkpoint dir (its own edit.json excluded)."""
    return {p.name: sha256_file(p) for p in sorted(Path(ckpt).iterdir()) if p.is_file() and p.name != EDIT}


def _input(ckpt) -> dict:
    c = Path(ckpt)
    d = {"path": str(c), "sha256": ckpt_hashes(c)}
    if (c / EDIT).exists():
        d["parent_edit"] = json.loads((c / EDIT).read_text())
    return d


def _data_input(pattern: str) -> dict:
    return {"path": pattern, "sha256": {p: sha256_file(p) for p in sorted(glob.glob(pattern))}}


def _start(src, out) -> Path:
    """A fresh output dir holding a copy of every file of `src` (its edit.json dropped)."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists: an edit never overwrites a checkpoint")
    out.mkdir(parents=True)
    for p in Path(src).iterdir():
        if p.is_file() and p.name != EDIT:
            shutil.copy2(p, out / p.name)
    return out


def _finish(out: Path, edit: str, inputs: list, params: dict, **extra) -> Path:
    rec = {"edit": edit, "params": params, "inputs": inputs, **extra,
           "tool": "tools/weight_edit.py", "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (out / EDIT).write_text(json.dumps(rec, indent=1))
    return out


def check_val_path(path: str) -> None:
    """Fits read validation data only, never a test / held-out split."""
    name = Path(path).name.lower()
    if "test" in name or "heldout" in name:
        raise ValueError(f"{path}: refusing to fit on a test / held-out file; use a val split")


# ---------------------------------------------------------------- adapter io

def load_adapter(ckpt) -> tuple[dict, dict]:
    from peft.utils import load_peft_weights
    cfg = json.loads((Path(ckpt) / ADAPTER_CFG).read_text())
    sd = {k: v.float() for k, v in load_peft_weights(str(ckpt), device="cpu").items()}
    return sd, cfg


def save_adapter(out: Path, sd: dict, cfg: dict) -> None:
    from safetensors.torch import save_file
    for old in ("adapter_model.bin", ADAPTER):
        (out / old).unlink(missing_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(out / ADAPTER), metadata={"format": "pt"})
    (out / ADAPTER_CFG).write_text(json.dumps(cfg, indent=2, sort_keys=True))


def lora_scaling(cfg: dict) -> float:
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("rank_pattern / alpha_pattern adapters are not supported")
    r, a = cfg["r"], cfg["lora_alpha"]
    return a / math.sqrt(r) if cfg.get("use_rslora") else a / r


def lora_modules(sd: dict) -> list[str]:
    """Key prefixes of the LoRA modules: '<prefix>.lora_A.weight' / '<prefix>.lora_B.weight'."""
    return sorted(k[: -len(".lora_A.weight")] for k in sd if k.endswith(".lora_A.weight"))


def _set_lora_cfg(cfg: dict, r: int, bias: bool) -> dict:
    """A config whose scaling is 1 (scaling folded into B): lora_alpha = r, no rslora."""
    cfg = dict(cfg)
    cfg.update(r=r, lora_alpha=r, use_rslora=False, rank_pattern={}, alpha_pattern={}, lora_bias=bias)
    return cfg


def _refactor(Bc: torch.Tensor, Ac: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, A) of rank `rank` with B @ A = the best rank-`rank` approximation of Bc @ Ac, without
    forming the (out x in) product: QR of both factors, SVD of the small core. Zero-padded when
    rank > the concatenated rank (PEFT needs one r for every module)."""
    Qb, Rb = torch.linalg.qr(Bc.double())
    Qa, Ra = torch.linalg.qr(Ac.double().T)
    U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
    k = min(rank, S.numel())
    s = S[:k].sqrt()
    B = (Qb @ U[:, :k]) * s
    A = s[:, None] * (Vh[:k] @ Qa.T)
    if k < rank:
        B = torch.cat([B, B.new_zeros(B.shape[0], rank - k)], 1)
        A = torch.cat([A, A.new_zeros(rank - k, A.shape[1])], 0)
    return B.float(), A.float()


def combine_adapters(adapters: list, weights: list, space: str = "delta", rank: int | None = None):
    """(sd, cfg) of sum_i w_i * adapter_i. adapters: [(sd, cfg)], zero weights already dropped."""
    keys = [set(sd) for sd, _ in adapters]
    if any(k != keys[0] for k in keys):
        raise ValueError("adapters have different key sets (different LoRA targets)")
    if space == "factors":
        sig = {(c["r"], lora_scaling(c), bool(c.get("lora_bias"))) for _, c in adapters}
        if len(sig) > 1:
            raise ValueError(f"space=factors needs equal r / scaling / lora_bias, got {sig}; use space=delta")
        sd = _wsum([a for a, _ in adapters], weights)
        return sd, dict(adapters[0][1])
    if space != "delta":
        raise ValueError(f"space {space!r} not in (delta, factors)")
    scal = [lora_scaling(c) for _, c in adapters]
    r_cat = sum(c["r"] for _, c in adapters)
    r_out = rank or r_cat
    bias = any(c.get("lora_bias") for _, c in adapters)
    sd = {}
    for m in lora_modules(adapters[0][0]):
        Bc = torch.cat([w * s * a[0][f"{m}.lora_B.weight"] for w, s, a in zip(weights, scal, adapters)], 1)
        Ac = torch.cat([a[0][f"{m}.lora_A.weight"] for a in adapters], 0)
        if r_out == r_cat:
            B, A = Bc, Ac                         # exact: the concatenation IS the sum
        else:
            B, A = _refactor(Bc, Ac, r_out)
        sd[f"{m}.lora_A.weight"], sd[f"{m}.lora_B.weight"] = A.contiguous(), B.contiguous()
        if bias:
            sd[f"{m}.lora_B.bias"] = sum(w * s * a[0].get(f"{m}.lora_B.bias", torch.zeros(B.shape[0]))
                                         for w, s, a in zip(weights, scal, adapters))
    other = [k for k in adapters[0][0] if ".lora_A." not in k and ".lora_B." not in k]
    if other:
        raise ValueError(f"non-LoRA adapter tensors are not supported: {other[:3]}")
    return sd, _set_lora_cfg(adapters[0][1], r_out, bias)


def _wsum(ts: list, weights: list):
    """sum_i w_i t_i of tensors or {key: tensor} dicts, in the first tensor's dtype."""
    if isinstance(ts[0], dict):
        if any(set(t) != set(ts[0]) for t in ts):
            raise ValueError("tensor dicts have different keys")
        return {k: _wsum([t[k] for t in ts], weights) for k in ts[0]}
    acc = weights[0] * ts[0].float()
    for w, t in zip(weights[1:], ts[1:]):
        acc = acc + w * t.float()
    return acc.to(ts[0].dtype)


# ---------------------------------------------------------------- edits

def fold_temperature(ckpt, out, T: float, **extra) -> Path:
    """heads.pt weight / T and bias / T: the flag logits become logits / T exactly."""
    if not T > 0:
        raise ValueError(f"T must be > 0, got {T}")
    head = torch.load(Path(ckpt) / "heads.pt", map_location="cpu")
    if set(head) != {"weight", "bias"} or head["weight"].shape[0] != 1:
        raise ValueError(f"heads.pt is not one Linear(H, 1): {[(k, tuple(v.shape)) for k, v in head.items()]}")
    o = _start(ckpt, out)
    torch.save({k: v / T for k, v in head.items()}, o / "heads.pt")
    return _finish(o, "temperature", [_input(ckpt)], {"T": T, "per_primitive": "skipped: one shared "
                   "Linear(H, 1) flag head, no per-primitive path"}, **extra)


def _pad_logits(items: list):
    K = max(len(it["logits"]) for it in items)
    L = torch.full((len(items), K), float("-inf"), dtype=torch.float64)
    for i, it in enumerate(items):
        L[i, : len(it["logits"])] = torch.tensor(it["logits"], dtype=torch.float64)
    return L, torch.tensor([it["target"] for it in items])


def nll_at(items: list, T: float) -> float:
    L, t = _pad_logits(items)
    return float(-(L / T).log_softmax(-1).gather(1, t[:, None]).mean())


def fit_temperature(items: list, lo: float = 0.05, hi: float = 20.0, iters: int = 80) -> dict:
    """T minimising the mean NLL of softmax(logits / T) (golden section on log T; NLL(T) is
    convex in 1 / T)."""
    L, t = _pad_logits(items)
    f = lambda lt: float(-(L / math.exp(lt)).log_softmax(-1).gather(1, t[:, None]).mean())  # noqa: E731
    a, b = math.log(lo), math.log(hi)
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    T = math.exp((a + b) / 2)
    return {"T": T, "nll_T1": f(0.0), "nll_T": f(math.log(T)), "n": len(items)}


def _combine_ckpts(ckpts: list, weights: list, out, edit: str, params: dict,
                   space: str = "delta", rank: int | None = None) -> Path:
    if len(ckpts) != len(weights):
        raise ValueError("one weight per checkpoint")
    inputs = [_input(c) for c in ckpts]
    keep = [(Path(c), float(w)) for c, w in zip(ckpts, weights) if w != 0]
    if not keep:
        raise ValueError("every weight is 0")
    cs, ws = [c for c, _ in keep], [w for _, w in keep]
    bases = {json.loads((c / "prism_config.json").read_text())["base"] for c in cs}
    if len(bases) > 1:
        raise ValueError(f"checkpoints of different base models: {bases}")
    # Frozen template PLE rows: every checkpoint that has them must agree. A member saved before
    # the PLE fix (no file; load_prism replays the seeded build) is allowed: a run --init'ed from it
    # pasted / redrew the same rows, so the rows present are used (recorded in edit.json).
    with_ple = [c for c in cs if (c / PLE).exists()]
    if with_ple:
        p0 = torch.load(with_ple[0] / PLE, map_location="cpu")
        for c in with_ple[1:]:
            p = torch.load(c / PLE, map_location="cpu")
            if set(p) != set(p0) or any(not torch.equal(p[k], p0[k]) for k in p0):
                raise ValueError(f"{c}: {PLE} differs from {with_ple[0]} (frozen template rows of another build)")
        if len(with_ple) < len(cs):
            params = {**params, "ple_rows_from": str(with_ple[0]),
                      "ple_rows_missing": [str(c) for c in cs if c not in with_ple]}
    o = _start(cs[0], out)
    if with_ple and not (o / PLE).exists():
        shutil.copy2(with_ple[0] / PLE, o / PLE)
    if len(cs) == 1 and ws[0] == 1.0 and rank is None:     # bit-exact copy
        return _finish(o, edit, inputs, {**params, "space": space, "rank": rank})
    for f in TENSOR_FILES:
        if (cs[0] / f).exists():
            torch.save(_wsum([torch.load(c / f, map_location="cpu") for c in cs], ws), o / f)
    if (cs[0] / ADAPTER_CFG).exists():
        sd, cfg = combine_adapters([load_adapter(c) for c in cs], ws, space, rank)
        save_adapter(o, sd, cfg)
        pc = json.loads((o / "prism_config.json").read_text())
        pc.setdefault("args", {}).update(lora_r=cfg["r"], lora_alpha=cfg["lora_alpha"])
        (o / "prism_config.json").write_text(json.dumps(pc, indent=2))
    return _finish(o, edit, inputs, {**params, "space": space, "rank": rank})


def interp(ckpts: list, weights: list, out, space: str = "delta", rank: int | None = None) -> Path:
    """sum_i w_i ckpt_i (weights as given: pass ones that sum to 1 for a soup)."""
    return _combine_ckpts(ckpts, weights, out, "interp",
                          {"ckpts": [str(c) for c in ckpts], "weights": list(weights)}, space, rank)


def step_ckpts(run_dir, last_k: int = 0) -> list[Path]:
    """The intermediate checkpoints of a run (train_prism --save-evals: RUN/evals/step_NNNN)."""
    cs = sorted(p.parent for p in Path(run_dir).glob("evals/step_*/heads.pt"))
    return cs[-last_k:] if last_k else cs


def task_vector(a, b, out, alpha: float, base=None, rank: int | None = None) -> Path:
    """base + alpha * (b - a); base = a by default (then = (1 - alpha) a + alpha b)."""
    params = {"a": str(a), "b": str(b), "base": str(base or a), "alpha": alpha}
    if base is None or Path(base) == Path(a):
        return _combine_ckpts([a, b], [1.0 - alpha, alpha], out, "task_vector", params, "delta", rank)
    return _combine_ckpts([base, b, a], [1.0, alpha, -alpha], out, "task_vector", params, "delta", rank)


def find_module(model, layer: int, module: str):
    """(name, LoRA-wrapped module) of decoder layer `layer`'s `module` (e.g. mlp.down_proj)."""
    suf = f"layers.{layer}.{module}"
    hits = [(n, m) for n, m in model.named_modules() if n.endswith(suf) and hasattr(m, "lora_B")]
    if len(hits) != 1:
        raise ValueError(f"{suf}: {len(hits)} LoRA modules match (needs a LoRA target module)")
    return hits[0]


@torch.no_grad()
def steer_vector(model, tok, records, layer: int, module: str, q: str = W2C_Q, pos: str = "call_tool",
                 neg: str = "ask_for_missing_info", which: str = "gold", correct_only: bool = True,
                 max_state_tokens: int = 2048, bs: int = 8, cap: int = 4096, device: str = "cpu") -> tuple:
    """(v, stats): mean output of `module` at the flag tokens of question `q` on rows whose gold is
    `pos` (only correctly predicted ones if correct_only) minus the same on rows whose gold is
    `neg`. which = gold: the gold option's flag; all: every option's flag of the question."""
    import train_prism as tp
    from openjev.model import target_index
    from openjev.packing import request_lengths
    from openjev.prism import prism_collate
    if which not in ("gold", "all"):
        raise ValueError(which)
    _, mod = find_module(model, layer, module)
    grab = {}
    h = mod.register_forward_hook(lambda m, i, o: grab.__setitem__("o", o))
    lens = request_lengths(tok, records, max_state_tokens)
    recs = [records[i] for n, i in sorted((n, i) for i, n in enumerate(lens)) if n <= cap]
    sums = {pos: None, neg: None}
    cnt = {pos: 0, neg: 0}
    model.eval()
    try:
        for s in range(0, len(recs), bs):
            chunk = recs[s:s + bs]
            b = prism_collate(tok, chunk, max_state_tokens).to(device)
            with tp.autocast(device, model):
                logits = model.flag_logits(b).float()
            hs = grab["o"].float()[b.flag_index[:, 0], b.flag_index[:, 1]]       # (n_flags, H)
            for r, groups, schema in zip(chunk, b.groups, b.schemas):
                for g, y, qq in zip(groups, r.answers, schema.questions):
                    if qq.name != q or y not in (pos, neg):
                        continue
                    t = target_index(qq, y)
                    lo, hi = g["start"], g["end"]
                    if y == pos and correct_only and int(logits[lo:hi].argmax()) != t:
                        continue
                    v = hs[lo + t] if which == "gold" else hs[lo:hi].mean(0)
                    sums[y] = v.cpu() if sums[y] is None else sums[y] + v.cpu()
                    cnt[y] += 1
    finally:
        h.remove()
    if not cnt[pos] or not cnt[neg]:
        raise ValueError(f"steer: no rows in a group: {cnt}")
    v = sums[pos] / cnt[pos] - sums[neg] / cnt[neg]
    return v, {"n_pos": cnt[pos], "n_neg": cnt[neg], "norm": float(v.norm()), "rows_scanned": len(recs)}


def apply_steer(ckpt, out, layer: int, module: str, alpha: float, vector: torch.Tensor, **extra) -> Path:
    """Add alpha * vector to the output of layers.<layer>.<module> at every token, stored as that
    module's lora_B bias (PEFT lora_bias; bias = alpha * vector / scaling)."""
    sd, cfg = load_adapter(ckpt)
    suf = f"layers.{layer}.{module}"
    hits = [m for m in lora_modules(sd) if m.endswith(suf)]
    if len(hits) != 1:
        raise ValueError(f"{suf}: {len(hits)} adapter modules match")
    for m in lora_modules(sd):
        sd.setdefault(f"{m}.lora_B.bias", torch.zeros(sd[f"{m}.lora_B.weight"].shape[0]))
    key = f"{hits[0]}.lora_B.bias"
    if vector.shape != sd[key].shape:
        raise ValueError(f"vector {tuple(vector.shape)} != module output {tuple(sd[key].shape)}")
    sd[key] = sd[key] + alpha * vector.float().cpu() / lora_scaling(cfg)
    cfg = dict(cfg, lora_bias=True)
    o = _start(ckpt, out)
    save_adapter(o, sd, cfg)
    torch.save(vector.float().cpu(), o / "steer_vector.pt")
    return _finish(o, "steer", [_input(ckpt)], {"layer": layer, "module": module, "alpha": alpha,
                   "added_at": "every token (fixed bias), same vector for every option",
                   "vector_sha256": sha256_file(o / "steer_vector.pt")}, **extra)


# ---------------------------------------------------------------- eval

def load(ckpt, device: str):
    from eval_prism import load_prism
    return load_prism(ckpt, device, "auto", int(device == "cuda"))


def load_rows(pattern: str, rows: int, seed: int = 0) -> list:
    """train_prism.load_val: a fixed seeded subset of `rows`, split evenly over the files."""
    import train_prism as tp
    return tp.load_val(pattern, rows, seed)


def run_eval(model, tok, recs, mst: int, cap: int, device: str) -> tuple[list, dict]:
    """[item] (id, name, target, logits) of the rows <= cap tokens, plus timing (samples/s)."""
    from eval_v2 import run_items
    t0 = time.time()
    items, st = run_items(model, tok, recs, mst, cap, device)
    sec = time.time() - t0
    return list(items.values()), {**st, "scored": len(items), "sec": round(sec, 2),
                                  "samples_per_s": round(len(items) / sec, 3) if sec > 0 else None}


def score(items: list, recs: list, T: float = 1.0) -> dict:
    """acc, NLL, 15-bin ECE over the scored items (logits / T), and next_action per-class acc."""
    from eval_v2 import ece
    if not items:
        return {"n": 0}
    L, t = _pad_logits(items)
    lp = (L / T).log_softmax(-1)
    conf, pred = lp.exp().max(-1)
    corr = (pred == t).double()
    res = {"n": len(items), "acc": round(float(corr.mean()), 4),
           "nll": round(float(-lp.gather(1, t[:, None]).mean()), 4),
           "ece": round(ece(conf.tolist(), corr.tolist()), 4)}
    qs = {r.id: {q.name: q for q in r.schema.questions} for r in recs}
    per = {}
    for i, it in enumerate(items):
        if it.get("name") == W2C_Q:
            g = qs[it["id"]][W2C_Q].options[it["target"]]
            a = per.setdefault(g, [0, 0])
            a[0] += int(corr[i])
            a[1] += 1
    if per:
        res["w2c_per_class_acc"] = {g: round(a / b, 4) for g, (a, b) in sorted(per.items())}
    return res


def cache_items(ckpt, val: str, rows: int, cap: int, device: str, path) -> tuple[list, dict]:
    """Val logits of `ckpt`, cached in `path` (jsonl; first line = run info)."""
    check_val_path(val)
    p = Path(path)
    if p.exists():
        lines = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        return lines[1:], lines[0]
    model, tok, margs = load(ckpt, device)
    items, st = run_eval(model, tok, load_rows(val, rows), margs.max_state_tokens, cap, device)
    st = {**st, "ckpt": str(ckpt), "val": val, "rows": rows}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(x) for x in [st, *items]) + "\n")
    return items, st


def print_table(rows: list) -> None:
    cls = sorted({c for r in rows for c in r.get("w2c_per_class_acc", {})})
    head = ["edit", "value", "n", "acc", "nll", "ece", "samples/s"] + [f"w2c:{c}" for c in cls]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        vals = [r["edit"], r["value"], r.get("n"), r.get("acc"), r.get("nll"), r.get("ece"),
                r.get("samples_per_s")] + [r.get("w2c_per_class_acc", {}).get(c) for c in cls]
        print("| " + " | ".join("" if v is None else str(v) for v in vals) + " |", flush=True)


def _free() -> None:
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sweep(a) -> list:
    check_val_path(a.val)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vals = [float(v) for v in a.values.split(",")]
    recs = load_rows(a.val, a.rows)
    rows = []
    if a.edit == "temperature":
        items, st = cache_items(a.ckpt, a.val, a.rows, a.cap, a.device, out / "val_items.jsonl")
        fit = fit_temperature(items)
        print(json.dumps({"fit_temperature": fit}), flush=True)
        for T in vals + [round(fit["T"], 4)]:
            rows.append({"edit": "temperature", "value": T, **score(items, recs, T),
                         "samples_per_s": st.get("samples_per_s")})
    else:
        vec = None
        if a.edit == "steer":
            model, tok, margs = load(a.ckpt, a.device)
            vec, vst = steer_vector(model, tok, load_rows(a.train, a.train_rows), a.layer, a.module, a.q,
                                    a.pos, a.neg, a.which, not a.all_pos, margs.max_state_tokens,
                                    cap=a.cap, device=a.device)
            print(json.dumps({"steer_vector": vst}), flush=True)
            del model
            _free()
        for v in vals:
            d = out / f"{a.edit}_{v:g}"
            if not d.exists():
                if a.edit == "interp":
                    interp([a.ref, a.ckpt], [1 - v, v], d, a.space, a.rank)
                elif a.edit == "task_vector":
                    task_vector(a.ref, a.ckpt, d, v, rank=a.rank)
                else:
                    apply_steer(a.ckpt, d, a.layer, a.module, v, vec, train=_data_input(a.train), vector_stats=vst)
            model, tok, margs = load(d, a.device)
            items, st = run_eval(model, tok, recs, margs.max_state_tokens, a.cap, a.device)
            del model
            _free()
            rows.append({"edit": a.edit, "value": v, **score(items, recs), "samples_per_s": st["samples_per_s"],
                         "ckpt": str(d)})
    print_table(rows)
    (out / f"sweep_{a.edit}.json").write_text(json.dumps({"val": _data_input(a.val), "rows_cap": a.rows,
                                                          "token_cap": a.cap, "results": rows}, indent=1))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = sub.add_parser("fold-temp")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--T", type=float, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("fit-temp")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--cap", type=int, default=8192)
    p.add_argument("--cache", default="", help="val logits jsonl (default <out>.val_items.jsonl)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("interp")
    p.add_argument("--ckpts", nargs="*", default=[])
    p.add_argument("--weights", nargs="*", type=float, default=[])
    p.add_argument("--avg-steps", default="", help="run dir: uniform average of its evals/step_* ckpts")
    p.add_argument("--last-k", type=int, default=0)
    p.add_argument("--space", default="delta", choices=["delta", "factors"])
    p.add_argument("--rank", type=int, default=None)
    p.add_argument("--out", required=True)
    p = sub.add_parser("task-vector")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--base", default=None)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--rank", type=int, default=None)
    p.add_argument("--out", required=True)
    for name in ("steer", "sweep"):
        p = sub.add_parser(name)
        p.add_argument("--ckpt", required=True)
        p.add_argument("--train", default="", help="steer: TRAIN rows the vector is measured on")
        p.add_argument("--train-rows", type=int, default=600)
        p.add_argument("--layer", type=int, default=20)
        p.add_argument("--module", default="mlp.down_proj")
        p.add_argument("--q", default=W2C_Q)
        p.add_argument("--pos", default="call_tool")
        p.add_argument("--neg", default="ask_for_missing_info")
        p.add_argument("--which", default="gold", choices=["gold", "all"])
        p.add_argument("--all-pos", action="store_true", help="pos group: every gold==pos row, not only correct")
        p.add_argument("--cap", type=int, default=8192)
        p.add_argument("--out", required=True)
    sub.choices["steer"].add_argument("--alpha", type=float, required=True)
    p = sub.choices["sweep"]
    p.add_argument("--edit", required=True, choices=["temperature", "interp", "task_vector", "steer"])
    p.add_argument("--ref", default="", help="interp / task_vector: checkpoint A (out = A + v (ckpt - A))")
    p.add_argument("--values", required=True, help="comma list of T / weights / alphas")
    p.add_argument("--val", required=True)
    p.add_argument("--rows", type=int, default=500)
    p.add_argument("--space", default="delta", choices=["delta", "factors"])
    p.add_argument("--rank", type=int, default=None)
    for p in sub.choices.values():
        p.add_argument("--device", default=dev)
    a = ap.parse_args(argv)
    if a.cmd == "fold-temp":
        print(fold_temperature(a.ckpt, a.out, a.T))
    elif a.cmd == "fit-temp":
        items, st = cache_items(a.ckpt, a.val, a.rows, a.cap, a.device, a.cache or f"{a.out}.val_items.jsonl")
        fit = fit_temperature(items)
        print(json.dumps({"fit_temperature": fit, "eval": st}), flush=True)
        print(fold_temperature(a.ckpt, a.out, fit["T"], fit=fit, val=_data_input(a.val), val_rows=a.rows))
    elif a.cmd == "interp":
        cs = step_ckpts(a.avg_steps, a.last_k) if a.avg_steps else a.ckpts
        ws = a.weights or [1 / len(cs)] * len(cs)
        print(interp(cs, ws, a.out, a.space, a.rank))
    elif a.cmd == "task-vector":
        print(task_vector(a.a, a.b, a.out, a.alpha, a.base, a.rank))
    elif a.cmd == "steer":
        if not a.train:
            ap.error("steer needs --train")
        model, tok, margs = load(a.ckpt, a.device)
        v, st = steer_vector(model, tok, load_rows(a.train, a.train_rows), a.layer, a.module, a.q, a.pos,
                             a.neg, a.which, not a.all_pos, margs.max_state_tokens, cap=a.cap, device=a.device)
        print(json.dumps({"steer_vector": st}), flush=True)
        print(apply_steer(a.ckpt, a.out, a.layer, a.module, a.alpha, v, train=_data_input(a.train),
                          vector_stats=st))
    else:
        if a.edit in ("interp", "task_vector") and not a.ref:
            ap.error("--ref (checkpoint A) is needed")
        if a.edit == "steer" and not a.train:
            ap.error("steer needs --train")
        sweep(a)


if __name__ == "__main__":
    main()
