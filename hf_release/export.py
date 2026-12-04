"""Build a standalone Hugging Face release folder from a train_prism.py checkpoint.

    python hf_release/export.py --ckpt out/sft_v2/best --out /tmp/release --run sft-d2-01

The folder loads with only torch + transformers:
    AutoModel.from_pretrained(folder_or_repo, trust_remote_code=True).ask({...})

What it writes:
  config.json             OpenJevConfig (Gemma 4 text config + template ids) with auto_map
  model*.safetensors      the base Gemma 4 text decoder with the LoRA adapter MERGED in
                          (W + alpha/r * B @ A, computed in fp32, stored in --dtype), the base
                          embedding / PLE tables unchanged (base vocab size, no resize), and in
                          fp32: template.embed / template.ple (the template tokens' rows),
                          template.delta and flag_head. Sharded above --shard-gb.
  tokenizer.json, tokenizer_config.json   the checkpoint tokenizer (template tokens added)
  configuration_openjev.py, modeling_openjev.py, README.md, notebook.ipynb
  openjev_release.json    provenance: checkpoint file hashes, merge settings

No vision/audio towers, no generation config, no peft needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from hf_release.configuration_openjev import SPECIAL_TOKENS, OpenJevConfig  # noqa: E402

AUTO_MAP = {"AutoConfig": "configuration_openjev.OpenJevConfig",
            "AutoModel": "modeling_openjev.OpenJevForDecision"}
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
TEXT_PREFIXES = ("model.language_model.", "language_model.model.", "model.")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def base_dir(base: str) -> Path:
    if Path(base).is_dir():
        return Path(base)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(base, allow_patterns=["config.json", "*.safetensors",
                                                         "*.safetensors.index.json"]))


def base_tensors(bdir: Path) -> dict:
    """{text-decoder key (no prefix): (file, key in file)} of the base checkpoint."""
    out = {}
    for f in sorted(bdir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as s:
            for k in s.keys():
                if any(t in k for t in ("vision", "audio")):
                    continue
                name = k
                for p in TEXT_PREFIXES:
                    if k.startswith(p):
                        name = k[len(p):]
                        break
                out[name] = (f, k)
    return out


def lora_pairs(ckpt: Path) -> tuple[dict, float]:
    """({module name: (A, B)} in fp32, scale) of the PEFT adapter."""
    acfg = json.loads((ckpt / "adapter_config.json").read_text())
    if acfg.get("use_dora") or acfg.get("peft_type", "LORA") != "LORA":
        raise ValueError("only plain LoRA adapters can be merged")
    if acfg.get("rank_pattern") or acfg.get("alpha_pattern"):
        raise ValueError("rank_pattern / alpha_pattern adapters are not supported")
    r, alpha = acfg["r"], acfg["lora_alpha"]
    scale = alpha / (r ** 0.5) if acfg.get("use_rslora") else alpha / r
    pairs: dict = {}
    with safe_open(str(ckpt / "adapter_model.safetensors"), "pt") as s:
        for k in s.keys():
            if ".lora_A." in k or ".lora_B." in k:
                mod, ab = (k.split(".lora_A.")[0], "A") if ".lora_A." in k else (k.split(".lora_B.")[0], "B")
                mod = mod.removeprefix("base_model.model.")
                pairs.setdefault(mod, {})[ab] = s.get_tensor(k).float()
            else:
                raise ValueError(f"adapter key {k!r} is not a LoRA factor (modules_to_save?)")
    return {m: (v["A"], v["B"]) for m, v in pairs.items()}, scale


def expected_keys(cfg: OpenJevConfig) -> dict:
    from hf_release.modeling_openjev import OpenJevForDecision
    with torch.device("meta"):
        m = OpenJevForDecision(cfg)
    return {k: tuple(v.shape) for k, v in m.state_dict().items()}


def build_config(ckpt: Path, bdir: Path, base: str, tok, run: str) -> OpenJevConfig:
    from transformers import AutoConfig
    text = AutoConfig.from_pretrained(bdir).get_text_config()
    d = text.to_dict()
    for k in ("model_type", "transformers_version", "architectures", "_name_or_path", "auto_map",
              "dtype", "torch_dtype"):
        d.pop(k, None)
    pc = json.loads((ckpt / "prism_config.json").read_text())
    if pc.get("causal"):
        raise ValueError("causal (non-Prism) checkpoints are not supported")
    ids = tok.convert_tokens_to_ids(SPECIAL_TOKENS)
    if tok.unk_token_id is not None and tok.unk_token_id in ids:
        raise ValueError("the checkpoint tokenizer lacks the template tokens")
    d.update(tie_word_embeddings=False, use_cache=False, template_token_ids=ids,
             special_tokens=list(SPECIAL_TOKENS),
             max_state_tokens=int(pc.get("args", {}).get("max_state_tokens", 2048)),
             base_model=base, attention="prism", openjev_run=run)
    cfg = OpenJevConfig(**d)
    cfg.architectures = ["OpenJevForDecision"]
    cfg.auto_map = dict(AUTO_MAP)
    return cfg


def template_tensors(ckpt: Path, cfg: OpenJevConfig, base: dict) -> dict:
    ids = cfg.template_token_ids
    rows = torch.load(ckpt / "embeddings.pt", map_location="cpu")
    out = {"template.embed": torch.stack([rows[str(i)].float() for i in ids]),
           "template.delta": torch.load(ckpt / "template_delta.pt", map_location="cpu").float()}
    if cfg.hidden_size_per_layer_input:
        if (ckpt / "ple_rows.pt").exists():
            pr = torch.load(ckpt / "ple_rows.pt", map_location="cpu")
            out["template.ple"] = torch.stack([pr[str(i)].float() for i in ids])
        else:   # the template ids fit in the base PLE table (no resize at training time)
            f, k = base["embed_tokens_per_layer.weight"]
            with safe_open(str(f), "pt") as s:
                t = s.get_slice(k)
                if max(ids) >= t.get_shape()[0]:
                    raise ValueError("no ple_rows.pt and the template ids are past the base PLE table")
                out["template.ple"] = torch.stack([t[i:i + 1][0].float() for i in ids])
    heads = torch.load(ckpt / "heads.pt", map_location="cpu")
    if set(heads) != {"weight", "bias"}:
        raise ValueError(f"heads.pt holds {sorted(heads)}, expected the flag head only")
    out["flag_head.weight"], out["flag_head.bias"] = heads["weight"].float(), heads["bias"].float()
    return out


def export(ckpt, out, base=None, dtype="bf16", shard_gb=5.0, run="", readme=True) -> dict:
    from transformers import AutoTokenizer
    ckpt, out = Path(ckpt), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pc = json.loads((ckpt / "prism_config.json").read_text())
    base = base or pc["base"]
    bdir = base_dir(base)
    tok = AutoTokenizer.from_pretrained(ckpt)
    cfg = build_config(ckpt, bdir, pc["base"], tok, run)
    want = expected_keys(cfg)
    btens = base_tensors(bdir)
    lora, scale = lora_pairs(ckpt)
    extra = template_tensors(ckpt, cfg, btens)
    sdt = DTYPES[dtype]

    plan = {}   # dest key -> ("base", base name) | ("extra", key)
    for k in want:
        if k in extra:
            plan[k] = ("extra", k)
        elif k.startswith("model.") and k[len("model."):] in btens:
            plan[k] = ("base", k[len("model."):])
        else:
            raise KeyError(f"no source for {k}")
    unmerged = [m for m in lora if f"model.{m}.weight" not in plan]
    if unmerged:
        raise KeyError(f"LoRA modules with no target weight: {unmerged[:5]}")

    def tensor(k):
        kind, src = plan[k]
        if kind == "extra":
            return extra[src].contiguous()
        f, key = btens[src]
        with safe_open(str(f), "pt") as s:
            w = s.get_tensor(key)
        mod = src.removesuffix(".weight")
        if mod in lora:
            a, b = lora[mod]
            w = (w.float() + scale * (b @ a)).to(sdt)
        elif w.is_floating_point():
            w = w.to(sdt)
        if tuple(w.shape) != want[k]:
            raise ValueError(f"{k}: shape {tuple(w.shape)} != {want[k]}")
        return w.contiguous()

    def nbytes(k):
        kind, src = plan[k]
        n = 1
        for d in want[k]:
            n *= d
        return n * (4 if kind == "extra" else torch.empty((), dtype=sdt).element_size())

    limit = int(shard_gb * 2**30)
    shards, cur, size = [], [], 0
    for k in sorted(plan):
        if cur and size + nbytes(k) > limit:
            shards.append(cur)
            cur, size = [], 0
        cur.append(k)
        size += nbytes(k)
    shards.append(cur)
    for old in out.glob("model*.safetensors*"):
        old.unlink()
    names = (["model.safetensors"] if len(shards) == 1 else
             [f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors" for i in range(len(shards))])
    weight_map, total = {}, 0
    for name, keys in zip(names, shards):
        sd = {k: tensor(k) for k in keys}
        total += sum(v.numel() * v.element_size() for v in sd.values())
        save_file(sd, str(out / name), metadata={"format": "pt"})
        weight_map.update({k: name for k in keys})
        del sd
    if len(shards) > 1:
        (out / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))

    cfg.dtype = sdt
    cfg.save_pretrained(out)
    c = json.loads((out / "config.json").read_text())
    c.pop("_name_or_path", None)
    c["auto_map"] = dict(AUTO_MAP)
    (out / "config.json").write_text(json.dumps(c, indent=2, sort_keys=True) + "\n")

    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(ckpt / f, out / f)
    tc = json.loads((out / "tokenizer_config.json").read_text())
    for k in ("is_local", "processor_class", "name_or_path", "_name_or_path"):
        tc.pop(k, None)
    (out / "tokenizer_config.json").write_text(json.dumps(tc, indent=2) + "\n")
    for f in ("configuration_openjev.py", "modeling_openjev.py"):
        shutil.copy(HERE / f, out / f)
    if readme:
        for f in ("README.md", "notebook.ipynb"):
            if (HERE / "card" / f).exists():
                shutil.copy(HERE / "card" / f, out / f)

    prov = {"openjev_run": run, "base_model": pc["base"], "merge": {
        "lora_r": json.loads((ckpt / "adapter_config.json").read_text())["r"],
        "lora_scale": scale, "merged_modules": len(lora), "merge_compute": "fp32",
        "stored_dtype": dtype}, "template_token_ids": cfg.template_token_ids,
        "max_state_tokens": cfg.max_state_tokens,
        "checkpoint_sha256": {f: sha256(ckpt / f) for f in (
            "adapter_model.safetensors", "adapter_config.json", "heads.pt", "embeddings.pt",
            "ple_rows.pt", "template_delta.pt", "tokenizer.json") if (ckpt / f).exists()}}
    (out / "openjev_release.json").write_text(json.dumps(prov, indent=2) + "\n")
    return {"shards": names, "bytes": total, "keys": len(plan), "lora_modules": len(lora)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="train_prism.py checkpoint dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=None, help="base model id or dir (default: prism_config.json)")
    ap.add_argument("--dtype", default="bf16", choices=sorted(DTYPES))
    ap.add_argument("--shard-gb", type=float, default=5.0)
    ap.add_argument("--run", default="", help="run id, e.g. sft-d2-01 (metadata)")
    a = ap.parse_args(argv)
    print(json.dumps(export(a.ckpt, a.out, a.base, a.dtype, a.shard_gb, a.run)))


if __name__ == "__main__":
    main()
