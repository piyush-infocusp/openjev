"""tools/weight_edit.py on a tiny Gemma 4 (CPU): every edit is a new checkpoint that loads with
eval_prism.load_prism, reproduces its endpoints, and keeps option-shuffle equivariance."""
import json
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import weight_edit as we  # noqa: E402
from openjev import Schema  # noqa: E402
from openjev.data import Record  # noqa: E402

OPTS = {"call_tool": "Call one of the tools", "ask_for_missing_info": "Ask the user for a missing argument",
        "cannot_answer": "No tool can do it", "answer_directly": "Answer from knowledge"}


def rec(rid, order, gold, state="User: weather in Paris? Tools: get_weather(city)."):
    s = Schema().choice("next_action", {k: OPTS[k] for k in order}, "What next?")
    return Record(rid, "w2c", "agent_control", state, s, [gold])


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory, tok):
    """Checkpoints A and B of one tiny build (same frozen PLE rows), with random LoRA, head and delta."""
    import train_prism as tp
    from transformers import Gemma4TextConfig, Gemma4TextModel
    d = tmp_path_factory.mktemp("we")
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                           num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=16, sliding_window=16, vocab_size_per_layer_input=len(tok),
                           hidden_size_per_layer_input=4, num_kv_shared_layers=0,
                           pad_token_id=tok.pad_token_id or 0,
                           layer_types=["sliding_attention", "full_attention", "sliding_attention"])
    Gemma4TextModel(cfg).save_pretrained(d / "base")
    tok.save_pretrained(d / "base")
    args = tp.parse(["--model", str(d / "base"), "--cpu", "--max-state-tokens", "64", "--lora-r", "4",
                     "--lora-alpha", "8"])
    model, tk, _ = tp.build(args, "cpu")
    for name, seed in (("A", 1), ("B", 2)):
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_" in n or n.startswith("flag_head") or n == "template_delta":
                    p.copy_(torch.randn(p.shape, generator=g) * 0.3)
        tp.save(model, tk, args, d / name)
    return d


def logits_by_option(ckpt, recs):
    """{(row id, option): logit} of a checkpoint over records (load_prism, the eval path)."""
    from eval_prism import collect, load_prism
    model, tok, margs = load_prism(ckpt, "cpu", "auto", 0)
    out = {}
    for it, r in zip(collect(model, tok, recs, margs.max_state_tokens, "cpu", bs=4), recs):
        for o, v in zip(r.schema.questions[0].options, it["logits"]):
            out[(r.id, o)] = v
    return out


ORDER = list(OPTS)
RECS = [rec("r0", ORDER, "call_tool"), rec("r1", ORDER, "ask_for_missing_info", "User: book a flight.")]


def shuffled(recs, seed=3):
    rng = random.Random(seed)
    out = []
    for r in recs:
        o = ORDER[:]
        rng.shuffle(o)
        out.append(rec(r.id, o, r.answers[0], r.state))
    return out


def assert_equivariant(ckpt):
    a, b = logits_by_option(ckpt, RECS), logits_by_option(ckpt, shuffled(RECS))
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == pytest.approx(b[k], abs=1e-4), k


def close(x, y, tol=1e-4):
    return all(abs(x[k] - y[k]) <= tol for k in x)


def test_base_checkpoints_differ_and_are_equivariant(ckpts):
    la, lb = logits_by_option(ckpts / "A", RECS), logits_by_option(ckpts / "B", RECS)
    assert not close(la, lb, 1e-2)          # otherwise the endpoint tests are vacuous
    assert_equivariant(ckpts / "A")


def test_temperature_fold_equals_logits_over_T(ckpts):
    o = we.fold_temperature(ckpts / "A", ckpts / "tA", 2.5)
    la, lt = logits_by_option(ckpts / "A", RECS), logits_by_option(o, RECS)
    assert all(lt[k] == pytest.approx(la[k] / 2.5, abs=1e-5) for k in la)
    e = json.loads((o / "edit.json").read_text())
    assert e["edit"] == "temperature" and e["params"]["T"] == 2.5
    assert e["inputs"][0]["sha256"]["heads.pt"] == we.sha256_file(ckpts / "A" / "heads.pt")
    assert_equivariant(o)


def test_fit_temperature_recovers_scale():
    torch.manual_seed(0)
    items = []
    for _ in range(4000):
        z = torch.randn(4) * 2
        t = int(torch.distributions.Categorical(logits=z).sample())
        items.append({"logits": (z * 3).tolist(), "target": t})   # over-confident by 3x
    fit = we.fit_temperature(items)
    assert fit["T"] == pytest.approx(3.0, rel=0.1) and fit["nll_T"] < fit["nll_T1"]
    with pytest.raises(ValueError):
        we.check_val_path("data_v2/when2call.test.jsonl")
    with pytest.raises(ValueError):
        we.check_val_path("decisionbench.heldout.jsonl")


def files_equal(a, b):
    names = [p.name for p in Path(a).iterdir() if p.name != "edit.json"]
    return all((Path(a) / n).read_bytes() == (Path(b) / n).read_bytes() for n in names)


def test_interp_one_zero_is_bit_exact(ckpts):
    for space in ("delta", "factors"):
        o = we.interp([ckpts / "A", ckpts / "B"], [1.0, 0.0], ckpts / f"i10_{space}", space)
        assert files_equal(ckpts / "A", o)
    la = logits_by_option(ckpts / "A", RECS)
    assert logits_by_option(ckpts / "i10_delta", RECS) == la


def test_interp_half_is_delta_average_and_equivariant(ckpts):
    o = we.interp([ckpts / "A", ckpts / "B"], [0.5, 0.5], ckpts / "i55", "delta")
    sa, ca = we.load_adapter(ckpts / "A")
    sb, cb = we.load_adapter(ckpts / "B")
    so, co = we.load_adapter(o)
    assert co["r"] == 8 and co["lora_alpha"] == 8
    m = we.lora_modules(sa)[0]
    s = we.lora_scaling(ca)

    def dw(sd, sc):
        return sc * sd[f"{m}.lora_B.weight"] @ sd[f"{m}.lora_A.weight"]
    assert torch.allclose(dw(so, 1.0), 0.5 * dw(sa, s) + 0.5 * dw(sb, s), atol=1e-6)
    ha, hb = torch.load(ckpts / "A" / "heads.pt"), torch.load(ckpts / "B" / "heads.pt")
    assert torch.allclose(torch.load(o / "heads.pt")["weight"], 0.5 * (ha["weight"] + hb["weight"]))
    assert json.loads((o / "prism_config.json").read_text())["args"]["lora_r"] == 8
    assert_equivariant(o)


def test_task_vector_endpoints(ckpts):
    la, lb = logits_by_option(ckpts / "A", RECS), logits_by_option(ckpts / "B", RECS)
    o0 = we.task_vector(ckpts / "A", ckpts / "B", ckpts / "tv0", 0.0)
    o1 = we.task_vector(ckpts / "A", ckpts / "B", ckpts / "tv1", 1.0)
    assert close(logits_by_option(o0, RECS), la, 1e-5)
    assert close(logits_by_option(o1, RECS), lb, 1e-5)
    # QR + SVD re-factor above the true rank (zero-padded): exact up to fp
    oe = we.task_vector(ckpts / "A", ckpts / "B", ckpts / "tv1r", 1.0, rank=10)
    assert close(logits_by_option(oe, RECS), lb, 1e-4)
    on = we.task_vector(ckpts / "A", ckpts / "B", ckpts / "tv15", 1.5, rank=4)
    assert we.load_adapter(on)[1]["r"] == 4
    assert_equivariant(on)


def test_refactor_is_exact_at_full_rank():
    torch.manual_seed(0)
    B, A = torch.randn(20, 6), torch.randn(6, 30)
    B2, A2 = we._refactor(B, A, 8)                # rank 6 product, padded to 8
    assert torch.allclose(B2 @ A2, B @ A, atol=1e-4)
    B3, A3 = we._refactor(B, A, 3)
    U, S, Vh = torch.linalg.svd(B @ A)
    assert torch.allclose(B3 @ A3, (U[:, :3] * S[:3]) @ Vh[:3], atol=1e-3)


def _vec(ckpts):
    from eval_prism import load_prism
    model, tok, margs = load_prism(ckpts / "A", "cpu", "auto", 0)
    recs = [rec(f"t{i}", sorted(ORDER, key=lambda _: random.random()), g, f"User: request {i}.")
            for i, g in enumerate(["call_tool", "ask_for_missing_info"] * 6)]
    return we.steer_vector(model, tok, recs, 1, "mlp.down_proj", correct_only=False,
                           max_state_tokens=margs.max_state_tokens)


def test_steer_alpha_zero_is_identity_and_bias_adds_alpha_v(ckpts):
    from eval_prism import load_prism
    from openjev.prism import prism_collate
    v, st = _vec(ckpts)
    assert st["n_pos"] == 6 and st["n_neg"] == 6 and v.shape == (32,)
    o0 = we.apply_steer(ckpts / "A", ckpts / "s0", 1, "mlp.down_proj", 0.0, v)
    assert close(logits_by_option(o0, RECS), logits_by_option(ckpts / "A", RECS), 1e-6)
    o2 = we.apply_steer(ckpts / "A", ckpts / "s2", 1, "mlp.down_proj", 2.0, v)
    assert json.loads((o2 / "adapter_config.json").read_text())["lora_bias"] is True
    outs = []
    for c in (ckpts / "A", o2):
        model, tok, margs = load_prism(c, "cpu", "auto", 0)
        _, mod = we.find_module(model, 1, "mlp.down_proj")
        got = {}
        h = mod.register_forward_hook(lambda m, i, out: got.__setitem__("o", out))
        with torch.no_grad():
            model.flag_logits(prism_collate(tok, RECS[:1], margs.max_state_tokens))
        h.remove()
        outs.append(got["o"])
    diff = outs[1] - outs[0]                      # same input to layer 1 (layers 0 unchanged)
    assert torch.allclose(diff, (2.0 * v).expand_as(diff), atol=1e-4)
    assert not close(logits_by_option(o2, RECS), logits_by_option(ckpts / "A", RECS), 1e-4)
    assert_equivariant(o2)


def test_edits_compose_and_record_provenance(ckpts):
    o = we.fold_temperature(ckpts / "i55", ckpts / "i55_T", 1.7)
    e = json.loads((o / "edit.json").read_text())
    assert e["inputs"][0]["parent_edit"]["edit"] == "interp"
    with pytest.raises(FileExistsError):
        we.fold_temperature(ckpts / "A", o, 1.1)


def test_score_w2c_per_class():
    recs = [rec("a", ORDER, "call_tool"), rec("b", ORDER, "ask_for_missing_info")]
    items = [{"id": "a", "name": "next_action", "target": 0, "logits": [3.0, 0, 0, 0]},
             {"id": "b", "name": "next_action", "target": 1, "logits": [3.0, 0, 0, 0]}]
    s = we.score(items, recs)
    assert s["acc"] == 0.5 and s["w2c_per_class_acc"] == {"ask_for_missing_info": 0.0, "call_tool": 1.0}


def test_sweep_cli(ckpts, capsys):
    val = ckpts / "w2c.val.jsonl"
    rows = [{"id": f"v{i}", "source": "w2c", "domain": "agent_control", "state": f"User: task {i}.",
             "questions": {"next_action": {"type": "choice", "instructions": "", "criteria": OPTS}},
             "answers": {"next_action": g}} for i, g in enumerate(["call_tool", "ask_for_missing_info"] * 3)]
    val.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    common = ["--ckpt", str(ckpts / "B"), "--val", str(val), "--rows", "6", "--cap", "512", "--device", "cpu"]
    we.main(["sweep", "--edit", "temperature", "--values", "1,2", "--out", str(ckpts / "sw_t"), *common])
    we.main(["sweep", "--edit", "interp", "--ref", str(ckpts / "A"), "--values", "0,1",
             "--out", str(ckpts / "sw_i"), *common])
    we.main(["sweep", "--edit", "steer", "--train", str(val), "--layer", "1", "--all-pos", "--values", "0,1",
             "--out", str(ckpts / "sw_s"), *common])
    out = capsys.readouterr().out
    assert "samples/s" in out and "w2c:call_tool" in out
    r = json.loads((ckpts / "sw_i" / "sweep_interp.json").read_text())["results"]
    assert r[0]["n"] == 6 and r[0]["nll"] != r[1]["nll"]        # value 0 = A, value 1 = B
    with pytest.raises(ValueError):
        we.main(["sweep", "--edit", "temperature", "--values", "1", "--out", str(ckpts / "x"),
                 "--ckpt", str(ckpts / "B"), "--val", str(ckpts / "w2c.test.jsonl")])


def test_interp_member_without_ple_rows_uses_present_rows(ckpts):
    import shutil
    old = ckpts / "A_old"
    shutil.copytree(ckpts / "A", old)
    (old / "ple_rows.pt").unlink()
    o = we.interp([old, ckpts / "B"], [0.5, 0.5], ckpts / "i_old", "delta")
    assert (o / "ple_rows.pt").read_bytes() == (ckpts / "B" / "ple_rows.pt").read_bytes()
    assert json.loads((o / "edit.json").read_text())["params"]["ple_rows_missing"] == [str(old)]
