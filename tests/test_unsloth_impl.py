"""train_prism --backend-impl unsloth (issue #6), on CPU with a fake `unsloth` package
(tests/fixtures/fake_unsloth: FastModel.from_pretrained -> Gemma4ForCausalLM around the hf text
decoder, get_peft_model -> PEFT on the OUTER model after reseeding, like Unsloth). Real Unsloth
needs a GPU; these tests cover the plumbing around it:

- the flag, its parse checks, and the hf path never touching unsloth;
- flag parity: the unsloth build with the hf build's trainables gives the hf logits;
- save -> load across impls: an unsloth checkpoint is written in the hf adapter layout (same keys
  and config) and eval_prism.load_prism (hf) reproduces its logits; an hf checkpoint loads into an
  unsloth --init build (KL 0 to the frozen reference at step 0); a mismatched adapter is refused;
- torchrun 2 gloo ranks: 6 steps == 3 + --resume auto + 3, and the result loads on hf;
- bench_trials: hf and unsloth trials run in separate child launches (OJ_BACKEND_IMPL), the
  unsloth trial with the compile pre-pass and its build info."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FAKE = ROOT / "tests" / "fixtures" / "fake_unsloth"
FIX = sorted(str(p) for p in (ROOT / "tests" / "fixtures").glob("*.jsonl"))
DATA = str(ROOT / "tests" / "fixtures" / "*.jsonl")
MST = 32
TORCHRUN = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2"]

import eval_prism as ep  # noqa: E402
import train_prism as tp  # noqa: E402
from openjev.data import read_jsonl  # noqa: E402
from openjev.prism import PLE_ROWS, prism_collate  # noqa: E402
from openjev.schema import SPECIAL_TOKENS  # noqa: E402


def fake_env(**kw):
    pp = os.environ.get("PYTHONPATH", "")
    return {**os.environ, "PYTHONPATH": f"{FAKE}{os.pathsep}{pp}" if pp else str(FAKE),
            "OMP_NUM_THREADS": "1", **kw}


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(scope="module")
def fake():
    """The fake unsloth module, importable in this process."""
    sys.path.insert(0, str(FAKE))
    import unsloth
    assert unsloth.__version__ == "fake"
    yield unsloth
    sys.path.remove(str(FAKE))


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """Tiny Gemma 4 with PLE and a KV-shared last layer (no k/v projections, like E2B); its own
    tokenizer without the template tokens, so every build takes the PLE resize path."""
    from transformers import AutoTokenizer
    from test_ddp import tiny_gemma
    tok = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM")
    return tiny_gemma(tmp_path_factory.mktemp("uns") / "base", tok, kv_shared=True)


def records():
    return [r for p in FIX for r in read_jsonl(p)][:6]


def args_of(base, impl, *extra):
    return tp.parse(["--model", str(base), "--cpu", "--max-state-tokens", str(MST), "--lora-r", "4",
                     "--lora-alpha", "8", "--backend-impl", impl, *extra])


def seeded_build(args):
    import random
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tok, _ = tp.build(args, "cpu")
    return model, tok


def logits(model, tok):
    model.eval()
    with torch.no_grad():
        return model.flag_logits(prism_collate(tok, records(), MST)).float()


def randomize(model, seed=1):
    """Random LoRA B, flag head and template delta (else LoRA is a no-op at init)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n or n.startswith("flag_head") or n == "template_delta":
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)


def adapter_keys(ckpt):
    with safe_open(str(Path(ckpt) / "adapter_model.safetensors"), "pt") as f:
        return sorted(f.keys())


def test_flag_and_parse_checks():
    assert tp.parse([]).backend_impl == "hf"
    assert tp.parse(["--backend-impl", "unsloth"]).backend_impl == "unsloth"
    for bad in (["--quant", "nf4"], ["--lora-r", "0"]):
        with pytest.raises(SystemExit):
            tp.parse(["--backend-impl", "unsloth", *bad])
    assert tp._argv_impl(["--x", "--backend-impl", "unsloth"]) == "unsloth"
    assert tp._argv_impl(["--backend-impl=hf"]) == "hf" and tp._argv_impl(["--steps", "3"]) is None
    from openjev import resume as rs
    a = tp.parse([])
    assert "backend_impl" not in rs.config_of(a, [])          # old resume checkpoints still match
    a.backend_impl = "unsloth"
    assert rs.config_of(a, [])["backend_impl"] == "unsloth"


def test_hf_path_never_calls_unsloth(base, fake):
    n = len(fake.CALLS)
    m1, t1 = seeded_build(tp.parse(["--model", str(base), "--cpu", "--max-state-tokens", str(MST),
                                    "--lora-r", "4", "--lora-alpha", "8"]))
    m2, t2 = seeded_build(args_of(base, "hf"))
    assert len(fake.CALLS) == n
    assert getattr(m1, "unsloth_peft", None) is None and getattr(m1, "backend_impl", "hf") == "hf"
    assert hasattr(m1.backbone, "peft_config")
    assert torch.equal(logits(m1, t1), logits(m2, t2))


def test_flag_parity_with_the_hf_trainables(base, fake):
    """Same base weights: the unsloth build given the hf build's trainables (and template PLE
    rows) gives the hf logits; same LoRA layers, same trainable count, Unsloth called with the
    hf LoRA config and HF-style checkpointing."""
    hf, tok = seeded_build(args_of(base, "hf", "--grad-ckpt"))
    n = len(fake.CALLS)
    un, tok_u = seeded_build(args_of(base, "unsloth", "--grad-ckpt"))
    calls = dict(fake.CALLS[n:])
    assert calls["from_pretrained"]["text_only"] and not calls["from_pretrained"]["load_in_4bit"]
    assert "device_map" not in calls["from_pretrained"]                    # CPU
    g = calls["get_peft_model"]
    assert (g["r"], g["lora_alpha"], g["target_modules"]) == (4, 8, tp.LORA_TARGETS)
    assert g["use_gradient_checkpointing"] == "unsloth" and g["random_state"] == 0
    assert un.backend_impl == "unsloth" and un.unsloth_peft is not None
    assert un._text_backbone().is_gradient_checkpointing                  # set_grad_ckpt after peft
    assert tok.convert_tokens_to_ids(SPECIAL_TOKENS) == tok_u.convert_tokens_to_ids(SPECIAL_TOKENS)
    hp = tp._lora_params(hf._text_backbone())
    up = tp._lora_params(un.backbone)
    assert sorted(hp) == sorted(up) and up
    count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)  # noqa: E731
    assert count(hf) == count(un)
    info = tp.unsloth_info(un, tok_u)
    assert info["lora_modules"] == len(up) // 2 and info["ple_rows_ok"] and info["grad_ckpt"]
    ids = tok.convert_tokens_to_ids(SPECIAL_TOKENS)
    randomize(hf)
    with torch.no_grad():
        for k, p in up.items():
            p.copy_(hp[k])
        un.flag_head.load_state_dict(hf.flag_head.state_dict())
        un.template_delta.copy_(hf.template_delta)
        for get in (lambda m: m.get_input_embeddings().weight, lambda m: m.get_per_layer_input_embeddings().weight):
            get(un)[ids] = get(hf)[ids]
    assert (logits(un, tok_u) - logits(hf, tok)).abs().max() <= 1e-6


@pytest.fixture(scope="module")
def hf_ckpt(base, tmp_path_factory):
    model, tok = seeded_build(args_of(base, "hf"))
    randomize(model, 2)
    out = tmp_path_factory.mktemp("hfck") / "sft"
    tp.save(model, tok, args_of(base, "hf"), out)
    return out, logits(model, tok)


def test_unsloth_checkpoint_loads_on_hf(base, fake, hf_ckpt, tmp_path):
    args = args_of(base, "unsloth")
    model, tok = seeded_build(args)
    randomize(model, 3)
    want = logits(model, tok)
    ck = tmp_path / "uns"
    tp.save(model, tok, args, ck)
    assert adapter_keys(ck) == adapter_keys(hf_ckpt[0])                  # the hf adapter layout
    cfg_u, cfg_h = (json.loads((d / "adapter_config.json").read_text()) for d in (ck, hf_ckpt[0]))
    for k in ("r", "lora_alpha", "lora_dropout", "bias", "task_type", "target_modules"):
        assert (sorted(cfg_u[k]) if k == "target_modules" else cfg_u[k]) == \
               (sorted(cfg_h[k]) if k == "target_modules" else cfg_h[k]), k
    assert (ck / PLE_ROWS).exists() and (ck / "embeddings.pt").exists()
    assert json.loads((ck / "prism_config.json").read_text())["args"]["backend_impl"] == "unsloth"
    n = len(fake.CALLS)
    m2, t2, a2 = ep.load_prism(ck, "cpu")
    assert len(fake.CALLS) == n and a2.backend_impl == "hf" and hasattr(m2.backbone, "peft_config")
    assert (logits(m2, t2) - want).abs().max() <= 1e-6
    # and back into an unsloth --init build (RL from an unsloth SFT checkpoint)
    m3, t3 = seeded_build(args_of(base, "unsloth", "--algo", "exact", "--init", str(ck), "--seed", "5"))
    assert (logits(m3, t3) - want).abs().max() <= 1e-6


def test_hf_checkpoint_into_unsloth_init_kl0(base, fake, hf_ckpt):
    ck, want = hf_ckpt
    args = args_of(base, "unsloth", "--algo", "exact", "--init", str(ck), "--seed", "7")
    model, tok = seeded_build(args)
    assert (logits(model, tok) - want).abs().max() <= 1e-6
    b = prism_collate(tok, records(), MST)
    ref = tp.FrozenRef(model)
    with torch.no_grad():
        l0 = model.flag_logits(b)
    _, st = tp.exact_pg_loss(l0, ref.logits(b, "cpu"), b, args)
    assert st["kl"] == pytest.approx(0.0, abs=1e-7)


def test_mismatched_adapter_is_refused(base, fake, hf_ckpt, tmp_path):
    import shutil
    from safetensors.torch import load_file, save_file
    bad = tmp_path / "bad"
    shutil.copytree(hf_ckpt[0], bad)
    sd = load_file(str(bad / "adapter_model.safetensors"))
    sd.pop(sorted(sd)[0])
    save_file(sd, str(bad / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="does not match"):
        seeded_build(args_of(base, "unsloth", "--init", str(bad)))


def run(cmd, env):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-3000:])
    return r.stdout


def train(base, save, *extra, steps=6):
    return run([*TORCHRUN, str(ROOT / "train_prism.py"), "--backend-impl", "unsloth", "--model", str(base),
                "--cpu", "--train", DATA, "--val", DATA, "--bs", "2", "--grad-accum", "2", "--steps",
                str(steps), "--eval-every", "4", "--eval-max", "6", "--max-state-tokens", "48",
                "--group-chunk", "3", "--save-every", "2", "--lora-r", "4", "--lora-alpha", "8",
                "--lr", "1e-2", "--head-lr", "1e-2", "--grad-ckpt", "--save-dir", str(save), *extra],
               fake_env())


def test_ddp_two_ranks_resume_and_hf_reload(base, tmp_path):
    from openjev import resume as rs
    out = train(base, tmp_path / "a")
    assert '"backend_impl": {"impl": "unsloth"' in out and '"world": 2' in out
    train(base, tmp_path / "b", "--session-steps", "3")
    out2 = train(base, tmp_path / "b", "--resume", "auto")
    assert '"resumed"' in out2 and (tmp_path / "b" / "DONE.json").exists()
    la, lb = ({r["step"]: r for r in map(json.loads, (tmp_path / d / "train_log.jsonl").read_text().splitlines())}
              for d in ("a", "b"))
    assert sorted(la) == sorted(lb) == list(range(6))
    for s in range(6):
        assert abs(la[s]["ce"] - lb[s]["ce"]) < 1e-5, (s, la[s], lb[s])
    sa, sb = (torch.load(rs.find_latest(tmp_path / d / "resume") / "state.pt", map_location="cpu",
                         weights_only=False) for d in ("a", "b"))
    assert sa["config"]["backend_impl"] == "unsloth"
    assert any("lora_A" in n for n in sa["trainable"]) and any(".layers." in n for n in sa["trainable"])
    for n, v in sa["trainable"].items():
        assert torch.allclose(v, sb["trainable"][n], atol=1e-6), n
    # The trained (DDP) checkpoint loads on hf: its LoRA equals the final trainables.
    m, tok, _ = ep.load_prism(tmp_path / "a" / "last", "cpu")
    hp = tp._lora_params(m._text_backbone())
    final = {k.removeprefix("backbone."): v for k, v in sa["trainable"].items()}
    lora_final = tp._lora_params(_Named(final))
    assert sorted(hp) == sorted(lora_final)
    for k, p in hp.items():
        assert torch.equal(p.detach().float(), lora_final[k].float()), k


class _Named:
    """named_parameters() over a {name: tensor} dict (for tp._lora_params)."""

    def __init__(self, d):
        self.d = d

    def named_parameters(self):
        return iter(self.d.items())


def test_bench_runs_each_impl_in_its_own_launch(base, tmp_path):
    from test_bench_lengths import tiny_bench_set
    bl = tiny_bench_set(tmp_path, base)
    frozen = json.loads(bl.read_text())
    bench = {"global_batch": 2, "micro_batch": 1, "warmup_steps": 1, "timed_steps": 1,
             "bench_set_sha": frozen["sha"]}
    keys = ["backend_impl", "ddp", "dtype"]
    trials = [{"trial_number": i, "params": {"dtype": "fp32", **p}, "bench": bench,
               "reload_keys": keys} for i, p in enumerate([{"ddp": "on", "backend_impl": "hf"},
                                                          {"ddp": "on", "backend_impl": "unsloth"}])]
    tf, res = tmp_path / "trials.json", tmp_path / "res.json"
    tf.write_text(json.dumps(trials))
    out = run([sys.executable, str(ROOT / "bench_trials.py"), "--trials", str(tf), "--out", str(res),
               "--model", str(base), "--cpu", "--train", DATA, "--max-state-tokens", "48",
               "--lora-r", "4", "--lora-alpha", "8", "--grad-ckpt", "--bench-lengths", str(bl)],
              fake_env(OJ_DDP_NPROC="2", OJ_BACKEND_IMPL=""))
    assert '"bench_impl": "hf"' in out and '"bench_impl": "unsloth"' in out
    doc = json.loads(res.read_text())
    assert doc["meta"]["impl_split"] and doc["meta"]["impl_exit"] == [0, 0]
    r = {x["trial_number"]: x for x in doc["results"]}
    for x in r.values():
        assert x["status"] == "ok", x
        assert x["world"] == 2
    hf, un = r[0], r[1]
    assert hf["backend_impl"] == "hf" and "unsloth" not in hf and "compile_s" not in hf
    assert un["backend_impl"] == "unsloth" and un["unsloth"]["impl"] == "unsloth"
    assert un["unsloth"]["grad_ckpt"] and un["compile_shapes"] >= 1 and "compile_s" in un
    assert un["data_ids_sha"] == hf["data_ids_sha"]
    for k in hf["buckets"]:
        assert un["buckets"][k]["real_tokens"] == hf["buckets"][k]["real_tokens"]


def test_bench_refuses_unsloth_in_a_shared_process(base):
    """build_args refuses unsloth unless the launch was made for it (OJ_BACKEND_IMPL)."""
    import bench_trials as bt
    old = os.environ.pop("OJ_BACKEND_IMPL", None)
    try:
        with pytest.raises(ValueError, match="own launch"):
            bt.build_args(tp.parse([]), {"backend_impl": "unsloth"})
        assert bt.build_args(tp.parse([]), {"backend_impl": "hf"}).backend_impl == "hf"
        assert bt.needs_impl_split([{"backend_impl": "unsloth"}])
        assert bt.needs_impl_split([{}, {"backend_impl": "unsloth"}])
        assert not bt.needs_impl_split([{}, {"backend_impl": "hf"}])
        os.environ["OJ_BACKEND_IMPL"] = "unsloth"
        assert not bt.needs_impl_split([{"backend_impl": "unsloth"}])
    finally:
        os.environ.pop("OJ_BACKEND_IMPL", None)
        if old is not None:
            os.environ["OJ_BACKEND_IMPL"] = old


def test_validate_runs_each_config_alone_and_reloads_unsloth_on_hf(base, tmp_path):
    """--validate with an unsloth config: one process per config (OJ_BACKEND_IMPL), the unsloth
    checkpoint saved, reloaded on hf in a fresh process and evaluated on the same val set; with
    the fake (same numerics) the reloaded val nll equals the in-process one."""
    pytest.importorskip("optuna")
    import test_optuna_loop as tol
    g = tol.space(tmp_path)
    vset = g[g.index("--val-set") + 1]
    p = {"dtype": "fp32", "attn_backend": "sdpa_default", "grad_ckpt": "on"}
    plan = {"settings": {"steps": 2, "global_batch": 2, "micro_batch": 1,
                         "val_set_sha": json.loads(Path(vset).read_text())["sha"]},
            "configs": [{"name": "best", "trial_number": 1, "params": {**p, "backend_impl": "unsloth"}},
                        {"name": "baseline", "trial_number": 0, "params": {**p, "backend_impl": "hf"}}]}
    vj, rj = tmp_path / "v.json", tmp_path / "vr.json"
    vj.write_text(json.dumps(plan))
    out = run([sys.executable, str(ROOT / "bench_trials.py"), "--validate", str(vj), "--val-set", vset,
               "--out", str(rj), "--model", str(base), "--cpu", "--train", DATA, "--val", DATA,
               "--max-state-tokens", "48", "--lora-r", "4", "--lora-alpha", "8"],
              fake_env(OJ_BACKEND_IMPL=""))
    assert '"impl": "unsloth"' in out and '"impl": "hf"' in out
    doc = json.loads(rj.read_text())
    assert doc["meta"]["validate_split"] and doc["meta"]["exit"] == [0, 0]
    best, baseline = doc["results"]
    assert (best["name"], baseline["name"]) == ("best", "baseline")
    for r in (best, baseline):
        assert r["status"] == "ok", r
        assert r["steps"] == 2 and {"acc", "nll"} <= set(r["val"])
    assert best["unsloth"]["impl"] == "unsloth" and "unsloth" not in baseline
    assert "val_reload_hf" in best and "val_reload_hf" not in baseline
    assert best["val_reload_hf"]["nll"] == pytest.approx(best["val"]["nll"], abs=1e-4)
    assert best["val_reload_hf"]["acc"] == best["val"]["acc"]
    assert not (tmp_path / "validate_ckpt" / "best").exists()        # removed after the reload
