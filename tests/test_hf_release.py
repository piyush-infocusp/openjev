"""hf_release: the standalone Hugging Face export (merged LoRA, remote code) gives the same
flag logits and Jev answers as eval_prism.load_prism + collect (the eval_v2 scoring path) on
the original checkpoint. Tiny Gemma 4 with PLE, CPU, fp32."""
import json
import random
from pathlib import Path

import pytest
import torch

import eval_prism as ep
import train_prism as tp
from hf_release.export import export
from openjev.data import read_jsonl, record_to_dict
from openjev.model import answers

ROOT = Path(__file__).resolve().parent.parent
FIX = sorted(str(p) for p in (ROOT / "tests" / "fixtures").glob("*.jsonl"))
MST = 32


def _records():
    return [r for p in FIX for r in read_jsonl(p)][:8]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from transformers import AutoTokenizer, Gemma4TextConfig, Gemma4TextModel
    tok = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM")
    root = tmp_path_factory.mktemp("hfrel")
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=16, sliding_window=16, vocab_size_per_layer_input=len(tok),
                           hidden_size_per_layer_input=4, num_kv_shared_layers=0,
                           pad_token_id=tok.pad_token_id or 0,
                           layer_types=["sliding_attention", "full_attention"])
    base = root / "base"
    # bf16 like the real Gemma 4 release: gemma_text_backbone always loads the base in bf16
    Gemma4TextModel(cfg).to(torch.bfloat16).save_pretrained(base)
    tok.save_pretrained(base)
    args = tp.parse(["--model", str(base), "--cpu", "--max-state-tokens", str(MST),
                     "--lora-r", "4", "--lora-alpha", "8"])
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, t, _ = tp.build(args, "cpu")
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n or n.startswith("flag_head") or n == "template_delta":
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    out = root / "sft"
    tp.save(model, t, args, out)
    return base, out, root


@pytest.fixture(scope="module")
def reference(ckpt):
    _, c, _ = ckpt
    model, tok, margs = ep.load_prism(c, "cpu", "fp32", 0)
    return ep.collect(model, tok, _records(), margs.max_state_tokens, "cpu", bs=4)


def _release(ckpt, dtype):
    from transformers import AutoModel
    base, c, root = ckpt
    out = root / f"release_{dtype}"
    info = export(c, out, base=str(base), dtype=dtype, run="tiny")
    m, li = AutoModel.from_pretrained(out, trust_remote_code=True, dtype=torch.float32,
                                      output_loading_info=True)
    assert not li["missing_keys"] and not li["unexpected_keys"], li
    return m.eval(), out, info


def _requests():
    return [record_to_dict(r) for r in _records()]


def test_release_folder_is_standalone(ckpt):
    m, out, info = _release(ckpt, "fp32")
    names = {p.name for p in out.iterdir()}
    assert {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
            "configuration_openjev.py", "modeling_openjev.py"} <= names
    assert not any(n.startswith("adapter") or n.endswith(".pt") for n in names)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["auto_map"]["AutoModel"] == "modeling_openjev.OpenJevForDecision"
    assert cfg["model_type"] == "openjev" and "_name_or_path" not in cfg
    assert info["lora_modules"] > 0
    assert m.flag_head.weight.dtype == torch.float32
    emb = m.model.embed_tokens
    assert emb.embed_scale.item() == pytest.approx(32 ** 0.5)
    for src in (out / "modeling_openjev.py", out / "configuration_openjev.py"):
        assert "import openjev" not in src.read_text() and "from openjev" not in src.read_text()


def test_release_logits_match_eval_path(ckpt, reference):
    m, _, _ = _release(ckpt, "fp32")
    got = m.flag_logits(_requests(), batch_size=3)
    flat = [l for per in got for l in per]
    ref = [torch.tensor(it["logits"]) for it in reference]
    assert len(flat) == len(ref)
    for a, b in zip(flat, ref):
        # merged W + s*B@A vs W x + s*B(A x): fp32 reassociation only
        assert (a - b).abs().max() <= 2e-4
        assert (a.softmax(-1) - b.softmax(-1)).abs().max() <= 1e-4
        assert a.argmax() == b.argmax()


def test_ask_equals_openjev_answers(ckpt, reference):
    m, _, _ = _release(ckpt, "fp32")
    recs = _records()
    got = m.ask(_requests())
    i = 0
    for r, g in zip(recs, got):
        preds = []
        for _ in r.schema.questions:
            preds.append({"logits": torch.tensor(reference[i]["logits"])})
            i += 1
        want = answers(preds, r.schema)
        assert g.keys() == want.keys()
        for k in want:
            assert g[k].keys() == want[k].keys() and g[k]["type"] == want[k]["type"]
            for f in ("choice", "legend"):
                assert g[k].get(f) == want[k].get(f)
            for f in ("noul", "score", "confidence"):
                if f in want[k]:
                    assert g[k][f] == pytest.approx(want[k][f], abs=1e-4)
            if "probabilities" in want[k]:
                assert g[k]["probabilities"].keys() == want[k]["probabilities"].keys()
                for o in want[k]["probabilities"]:
                    assert g[k]["probabilities"][o] == pytest.approx(want[k]["probabilities"][o], abs=1e-4)


def test_option_shuffle_invariance(ckpt):
    m, _, _ = _release(ckpt, "fp32")
    rng = random.Random(0)
    for req in _requests():
        a = m.ask(req)
        sh = json.loads(json.dumps(req))
        for name, q in sh["questions"].items():
            if q["type"] == "choice":
                items = list(q["criteria"].items())
                rng.shuffle(items)
                q["criteria"] = dict(items)
        b = m.ask(sh)
        for name in a:
            if a[name]["type"] == "choice":
                assert a[name]["choice"] == b[name]["choice"]
                for o, p in a[name]["probabilities"].items():
                    assert b[name]["probabilities"][o] == pytest.approx(p, abs=1e-5)


def test_bf16_release_close(ckpt, reference):
    m, _, _ = _release(ckpt, "bf16")
    flat = [l for per in m.flag_logits(_requests()) for l in per]
    for a, it in zip(flat, reference):
        pa, pb = a.softmax(-1), torch.tensor(it["logits"]).softmax(-1)
        assert (pa - pb).abs().max() <= 0.05
