"""--loader prefetch (train_prism.PrefetchMicroBatches / PrefetchLoader): a DataLoader worker
builds each rank's collated micro-batches ahead. The batches must be the inline ones (per rank,
under the 2-rank token-balanced sharding), training must give the same losses, and a session
stop + --resume auto must give the same run as one session. Also: tools/speedcheck.py run on a
tiny Gemma (fake NVML) produces its summary."""
import json
import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import train_prism as tp  # noqa: E402
from openjev import dist as jdist  # noqa: E402
from openjev.schema import SPECIAL_TOKENS  # noqa: E402

DATA = str(ROOT / "tests" / "fixtures" / "*.jsonl")
TORCHRUN = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2"]


@pytest.fixture(scope="module")
def ttok():
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM")
    t.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    return t


def tensors(b):
    return {f.name: getattr(b, f.name) for f in fields(b) if isinstance(getattr(b, f.name), torch.Tensor)}


@pytest.mark.parametrize("rank", [0, 1])
def test_first_20_micro_batches_equal_inline(ttok, rank):
    """2 ranks, length grouping on: the worker's first 20 micro-batches of this rank equal the
    inline loop's (same step / index, same tensors, same labels)."""
    import glob
    args = tp.parse(["--bs", "2", "--grad-accum", "4", "--steps", "20", "--max-state-tokens", "48",
                     "--length-grouping", "on", "--group-chunk", "3"])
    paths = sorted(glob.glob(DATA))
    dp = SimpleNamespace(rank=rank, world=2, mine=lambda c: jdist.assign(c, 2, rank))
    inline, s = [], tp.train_stream(ttok, paths, args)
    for step in range(args.steps):
        for k, recs in tp.step_micro_batches(s.take(args.bs * args.grad_accum), args, step, dp):
            inline.append((step, k, tp.collate_train(ttok, recs, args)))
        if len(inline) >= 20:
            break
    loader = tp.PrefetchLoader(ttok, tp.train_stream(ttok, paths, args), args, 0, dp, "cpu")
    for step, k, b in inline[:20]:
        p = loader.next(step, k)                   # raises if (step, k) differ
        ti, tq = tensors(b), tensors(p)
        assert ti.keys() == tq.keys()
        for n in ti:
            assert torch.equal(ti[n], tq[n]), (step, k, n)
        assert p.labels == b.labels and p.groups == b.groups
    loader.close()


def test_out_of_sync_raises(ttok):
    import glob
    args = tp.parse(["--bs", "2", "--grad-accum", "2", "--steps", "3", "--max-state-tokens", "48"])
    dp = SimpleNamespace(rank=0, world=1)
    loader = tp.PrefetchLoader(ttok, tp.train_stream(ttok, sorted(glob.glob(DATA)), args), args, 0, dp, "cpu")
    with pytest.raises(RuntimeError, match="out of sync"):
        loader.next(1, 0)
    loader.close()


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory, ttok):
    from transformers import Gemma4TextConfig, Gemma4TextModel
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(vocab_size=len(ttok), hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=16, sliding_window=16, vocab_size_per_layer_input=len(ttok),
                           hidden_size_per_layer_input=4, num_kv_shared_layers=0,
                           pad_token_id=ttok.pad_token_id or 0,
                           layer_types=["sliding_attention", "full_attention"])
    base = tmp_path_factory.mktemp("tiny") / "base"
    Gemma4TextModel(cfg).save_pretrained(base)
    ttok.save_pretrained(base)
    return base


def run(base, save, *extra, ranks=1, steps=4):
    cmd = [*(TORCHRUN if ranks == 2 else [sys.executable]), str(ROOT / "train_prism.py"),
           "--model", str(base), "--cpu", "--train", DATA, "--val", DATA, "--bs", "2",
           "--grad-accum", "2", "--steps", str(steps), "--eval-every", "4", "--eval-max", "4",
           "--max-state-tokens", "48", "--length-grouping", "on", "--group-chunk", "3",
           "--save-every", "2", "--save-dir", str(save), *extra]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-3000:])
    return r.stdout


def ce(save):
    rows = [json.loads(x) for x in (Path(save) / "train_log.jsonl").read_text().splitlines()]
    return {r["step"]: r["ce"] for r in rows}


@pytest.mark.parametrize("ranks", [1, 2])
def test_prefetch_trains_like_inline_and_resumes(tmp_path, tiny_base, ranks):
    """Same per-step losses inline vs prefetch; prefetch 2 steps + --resume auto 2 steps == 4."""
    run(tiny_base, tmp_path / "inline", ranks=ranks)
    run(tiny_base, tmp_path / "pre", "--loader", "prefetch", ranks=ranks)
    run(tiny_base, tmp_path / "res", "--loader", "prefetch", "--session-steps", "2", ranks=ranks)
    out = run(tiny_base, tmp_path / "res", "--loader", "prefetch", "--resume", "auto", ranks=ranks)
    assert '"resumed"' in out
    a, b, c = ce(tmp_path / "inline"), ce(tmp_path / "pre"), ce(tmp_path / "res")
    assert sorted(a) == sorted(b) == sorted(c) == [0, 1, 2, 3]
    for s in a:
        assert abs(a[s] - b[s]) < 1e-6 and abs(a[s] - c[s]) < 1e-5, (s, a[s], b[s], c[s])


def test_speedcheck_run_tiny(tmp_path, tiny_base):
    """tools/speedcheck.py run: arms A/B/C on 1 CPU process (aot_eager, fake NVML), 3 steps."""
    out = tmp_path / "sc"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "SPEEDCHECK_FAKE_NVML": "1",
           "OJ_COMPILE_BACKEND": "aot_eager", "SPEEDCHECK_LIVE_S": "0.5"}
    r = subprocess.run([sys.executable, str(ROOT / "tools/speedcheck.py"), "run", "--out", str(out),
                        "--steps", "3", "--window", "2,3", "--profile", "1,1", "--", "--model", str(tiny_base),
                        "--cpu", "--train", DATA, "--val", DATA, "--bs", "2", "--grad-accum", "2",
                        "--max-state-tokens", "48", "--length-grouping", "on", "--group-chunk", "3",
                        "--eval-max", "4", "--grad-ckpt"],
                       cwd=ROOT, capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    assert "[nvml r0 gpu0]" in r.stdout
    s = json.loads((out / "summary.json").read_text())
    for arm in "ABC":
        a = s["arms"][arm]
        assert a["rc"] == 0 and a["s_per_step_median"] > 0 and a["energy"]["j_per_sample"] > 0
        assert a["data_path_s_per_step"]["take_s"] >= 0
    assert s["arms"]["B"]["compile"]["mode"] == "default" and s["arms"]["C"]["loader"] == "prefetch"
    assert s["compare"]["C_vs_A"]["same_seq_len_sequence"]
    assert s["compare"]["C_vs_A"]["same_batches"] and s["compare"]["B_vs_A"]["same_batches"]
    assert s["compare"]["C_vs_A"]["micro_batches_compared_per_rank"] == 6
    assert (out / "A" / "profile_kernels.json").exists() and (out / "summary.md").exists()


def test_speedcheck_watchdog_kills_a_hung_arm(tmp_path, tiny_base):
    """An arm that outlives --arm-minutes + SPEEDCHECK_GRACE_S is killed (process group) and the
    run goes on to the report instead of holding the GPU."""
    out = tmp_path / "wd"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "SPEEDCHECK_FAKE_NVML": "1", "SPEEDCHECK_GRACE_S": "2"}
    r = subprocess.run([sys.executable, str(ROOT / "tools/speedcheck.py"), "run", "--out", str(out),
                        "--arms", "A", "--steps", "100000", "--arm-minutes", "0", "--", "--model",
                        str(tiny_base), "--cpu", "--train", DATA, "--val", DATA, "--bs", "2",
                        "--grad-accum", "2", "--max-state-tokens", "48"],
                       cwd=ROOT, capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    meta = json.loads((out / "arms.json").read_text())
    assert meta["arms"]["A"]["watchdog_killed"] and meta["arms"]["A"]["rc"] != 0
