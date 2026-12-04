"""--max-tokens-per-micro (length-adaptive micro-batching): a long micro-batch runs as smaller
sub-micro-batches with the SAME gradient as the unsplit one (SFT and exact PG, soft ECE by the
GradCache two-pass), the flag off is the old path, and under DDP every rank syncs once per step
even when the ranks run different numbers of sub-passes."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import train_prism as tp  # noqa: E402
from openjev import dist as jdist  # noqa: E402
from openjev.data import read_jsonl  # noqa: E402
from test_ddp import FIX, TORCHRUN, assert_close, run, tiny_gemma, train_args, trained, weights  # noqa: E402


# ---------------------------------------------------------------- the split rule

def test_micro_split_rule():
    assert tp.micro_split(8, 3040, 12288) == [4, 4]            # 8 x 3040 = 24320 > N; 4 x 3040 = 12160
    assert tp.micro_split(8, 1024, 12288) == [8]               # 8 x 1024 = 8192 <= N: no split
    assert tp.micro_split(8, 1536, 12288) == [8]               # exactly N
    assert tp.micro_split(8, 1544, 12288) == [4, 4]
    assert tp.micro_split(8, 4000, 12288) == [3, 3, 2]         # fewest parts: 3 x 4000 <= N
    assert tp.micro_split(8, 5000, 12288) == [2, 2, 2, 2]
    assert tp.micro_split(8, 13000, 12288) == [1] * 8          # a record over N runs alone
    assert tp.micro_split(1, 13000, 12288) == [1]
    assert tp.micro_split(7, 3040, 12288) == [4, 3]
    assert tp.micro_split(8, 3040, 0) == [8]                   # off
    assert tp.micro_split(8, 3040, 12288, rows=4) == [8]       # rows x padded_len decides the trigger


def test_flag_validation():
    assert tp.parse([]).max_tokens_per_micro == 0
    for bad in (["--max-tokens-per-micro", "-1"], ["--max-tokens-per-micro", "64", "--algo", "grpo"],
                ["--max-tokens-per-micro", "64", "--packing", "on"]):
        with pytest.raises(SystemExit):
            tp.parse(bad)


# ---------------------------------------------------------------- gradients: split == unsplit

@pytest.fixture(scope="module")
def base(tmp_path_factory):
    from transformers import AutoTokenizer
    from conftest import MODEL_NAME
    return tiny_gemma(tmp_path_factory.mktemp("split") / "base", AutoTokenizer.from_pretrained(MODEL_NAME))


def mixed_records():
    """8 records with 1 (banking77) or 2 (clinc150, lichess) labelled questions: unequal q_s per
    sub-batch, so a 1/k weighting would be wrong."""
    fx = ROOT / "tests/fixtures"
    take = lambda f, n: list(read_jsonl(fx / f))[:n]
    recs = take("banking77.jsonl", 3) + take("clinc150.jsonl", 3) + take("lichess.jsonl", 2)
    return [recs[i] for i in (0, 3, 1, 6, 4, 2, 7, 5)]


def grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def rel_err(a: dict, b: dict) -> float:
    assert a.keys() == b.keys()
    num = sum(float((a[k] - b[k]).pow(2).sum()) for k in a)
    den = sum(float(a[k].pow(2).sum()) for k in a)
    return (num / den) ** 0.5


def split_case(model, tk, recs, args, algo, accum=2):
    """(unsplit grads, unsplit stats, {sizes: (split grads, split stats, largest sub tokens)},
    naive-split grads) of one model."""
    def ref_logits(b):                       # a reference that differs from the policy: KL grad != 0
        with torch.no_grad():
            return model.flag_logits(b) * 0.5 + 0.1

    b = tp.collate_train(tk, recs, args)
    model.zero_grad(set_to_none=True)
    if algo == "sft":
        loss = tp.sft_loss(model(b), b)
        want_stats = {"ce": loss.item()}
    else:
        loss, want_stats = tp.exact_pg_loss(model(b), ref_logits(b), b, args)
    (loss / accum).backward()
    want = grads(model)
    T = b.input_ids.shape[1]
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    dp = jdist.DataParallel("cpu")
    out = {}
    for n_tok, sizes in ((4 * T, [4, 4]), (3 * T, [3, 3, 2]), (T, [1] * 8)):
        assert tp.micro_split(len(recs), T, n_tok) == sizes
        model.zero_grad(set_to_none=True)
        stats, sub_max = tp.micro_backward_split(model, model, tk, recs, sizes, args, ref_logits, scaler,
                                                 accum, dp, last_micro=True)
        assert sub_max <= n_tok
        out[tuple(sizes)] = (grads(model), stats)
    # the naive split: each sub-batch's own mean and own soft ECE, weight 1/k
    model.zero_grad(set_to_none=True)
    for i in range(0, 8, 4):
        sb = tp.collate_train(tk, recs[i:i + 4], args)
        loss = tp.sft_loss(model(sb), sb) if algo == "sft" else tp.exact_pg_loss(model(sb), ref_logits(sb), sb, args)[0]
        (loss / (2 * accum)).backward()
    return want, want_stats, out, grads(model)


@pytest.mark.parametrize("algo", ["sft", "exact"])
def test_split_gradient_equals_unsplit(base, algo):
    """Sub-batches [4,4], [3,3,2] and [1]*8 vs the unsplit micro-batch (SFT CE; exact PG with KL
    and soft ECE, lam_kl 0.1, lam_cal 0.5, accum 2).
    fp64 (the same weights): equal to < 1e-7 (1e-16 except where flag_logits' fp32 cast of the hidden
    states rounds one element the other way), 1000x below the fp32 noise: the split is exact.
    fp32: this tiny random model is ill-conditioned (|grad template_delta| ~ 500); the UNSPLIT fp32
    gradient itself is ~1e-4 (relative) from the fp64 one. The split fp32 gradient must be as
    close to the fp64 truth as the unsplit one is (and within 5e-4 of the unsplit fp32 one).
    The naive split (per-sub-batch mean and soft ECE) must be clearly off."""
    import copy
    args = tp.parse(["--model", str(base), "--cpu", "--max-state-tokens", "48", "--grad-ckpt", "--algo", algo,
                     "--lam-kl", "0.1", "--lam-cal", "0.5", "--option-subsample-k", "4"])
    m32, tk, _ = tp.build(args, "cpu")
    torch.manual_seed(1)
    with torch.no_grad():                    # LoRA B starts at 0: the LoRA A grads would be 0
        for n, p in m32.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    m64 = copy.deepcopy(m32).double()        # flag_logits casts the hidden states to fp32: back to fp64
    m64.flag_head.register_forward_pre_hook(lambda m, a: (a[0].double(),))
    recs = tp.subsample_all(mixed_records(), args, "0:0")

    truth, truth_stats, split64, naive64 = split_case(m64, tk, recs, args, algo)
    assert all(truth[n].abs().max() > 0 for n in truth if "lora_A" in n)
    for sizes, (g, st) in split64.items():
        assert rel_err(truth, g) < 1e-7, (sizes, rel_err(truth, g))
        assert st.keys() == truth_stats.keys()
        assert all(abs(st[k] - truth_stats[k]) < 1e-8 for k in st), (sizes, st, truth_stats)
    assert rel_err(truth, naive64) > 1e-3

    want, want_stats, split32, _ = split_case(m32, tk, recs, args, algo)
    as64 = lambda d: {k: v.double() for k, v in d.items()}
    base_err = rel_err(truth, as64(want))
    for sizes, (g, st) in split32.items():
        assert rel_err(truth, as64(g)) <= 1.5 * base_err + 1e-6, (sizes, rel_err(truth, as64(g)), base_err)
        assert rel_err(want, g) < 5e-4, (sizes, rel_err(want, g))
        assert all(abs(st[k] - want_stats[k]) < 1e-5 for k in st), (sizes, st, want_stats)


def test_split_eval_equals_unsplit(base):
    """evaluate() with --max-tokens-per-micro: chunks of --bs split by micro_split ([3,3,2], every
    record alone) give the same per-question probabilities and metrics as the unsplit chunk; off it
    is one forward per chunk."""
    off = tp.parse(["--model", str(base), "--cpu", "--max-state-tokens", "48", "--bs", "8"])
    model, tk, _ = tp.build(off, "cpu")
    torch.manual_seed(1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    recs = mixed_records()
    b = tp.prism_collate(tk, recs, off.max_state_tokens)
    T = b.input_ids.shape[1]
    want = [(l.softmax(-1), t) for l, t, _ in tp.eval_views(model, tk, recs, b, off, "cpu")]
    m_off = tp.evaluate(model, tk, recs + recs[:5], off, "cpu")
    for n_tok, sizes in ((3 * T, [3, 3, 2]), (1, [1] * 8)):
        on = tp.parse(["--model", str(base), "--cpu", "--max-state-tokens", "48", "--bs", "8",
                       "--max-tokens-per-micro", str(n_tok)])
        assert tp.micro_split(len(recs), T, n_tok) == sizes
        got = [(l.softmax(-1), t) for l, t, _ in tp.eval_views(model, tk, recs, b, on, "cpu")]
        assert len(got) == len(want) == len(tp.view_sources(recs))
        for (p1, t1), (p2, t2) in zip(want, got):
            assert t1 == t2 and torch.allclose(p1, p2, atol=1e-6), (p1, p2)
        m_on = tp.evaluate(model, tk, recs + recs[:5], on, "cpu")
        for k in ("acc", "nll", "ece", "brier", "n", "seq_p95", "seq_max"):
            assert abs(m_on[k] - m_off[k]) < 1e-5, (k, m_on[k], m_off[k])
        assert m_on["per_source"] == m_off["per_source"]


# ---------------------------------------------------------------- training runs

def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()]


def plain_args(base, out, *extra):
    """test_ddp's tiny run, unpacked (the flag needs --packing off)."""
    return train_args(base, out, "--packing", "off", *extra)


def test_flag_off_is_the_old_path(base, tmp_path):
    """Off: no new log key. On with an N no micro-batch reaches: bitwise the same weights and step
    log (the unsplit branch is the old code). On with N = 1 (every record alone): the same
    training within float noise."""
    run([sys.executable] + plain_args(base, tmp_path / "off"))
    run([sys.executable] + plain_args(base, tmp_path / "big", "--max-tokens-per-micro", "1000000"))
    run([sys.executable] + plain_args(base, tmp_path / "one", "--max-tokens-per-micro", "1"))
    off, big, one = (weights(tmp_path / d / "last") for d in ("off", "big", "one"))
    trained(off)
    assert all(torch.equal(off[k], big[k]) for k in off)
    assert_close(off, one)
    new = {"t", "sub_passes", "micro_batches", "samples_per_s"}
    r_off, r_big, r_one = (rows(tmp_path / d / "train_log.jsonl") for d in ("off", "big", "one"))
    assert not any(k in r for r in r_off for k in new - {"t"})
    assert [{k: v for k, v in r.items() if k not in new} for r in r_off] == \
        [{k: v for k, v in r.items() if k not in new} for r in r_big]
    assert all(r["sub_passes"] == 4 and r["micro_batches"] == 4 and r["samples_per_s"] > 0 for r in r_big)
    assert all(r["sub_passes"] == 8 for r in r_one)            # bs 2 x accum 4, every record alone
    for a, b in zip(r_off, r_one):
        assert abs(a["ce"] - b["ce"]) < 1e-4, (a, b)


def sub_counts(base, n_tok: int, steps: int = 3) -> list[list[int]]:
    """Per step, the sub-passes each of 2 DDP ranks runs (the training loop's own stream, shares
    and collate, replayed in process)."""
    args = tp.parse(plain_args(base, "unused", "--max-tokens-per-micro", str(n_tok))[1:])
    _, tk, _ = tp.build(args, "cpu")
    import glob
    stream = tp.train_stream(tk, sorted(glob.glob(args.train)), args)
    out = []
    for step in range(steps):
        recs = stream.take(args.bs * args.grad_accum)
        per = []
        for r in range(2):
            shard = SimpleNamespace(world=2, mine=lambda c, r=r: jdist.assign(c, 2, r))
            n = 0
            for _, mb in tp.step_micro_batches(recs, args, step, shard):
                b = tp.collate_train(tk, mb, args)
                n += len(tp.micro_split(len(mb), b.input_ids.shape[1], n_tok, rows=b.input_ids.shape[0]))
            per.append(n)
        out.append(per)
    return out


def test_ddp_unequal_sub_passes_equal_one_process(base, tmp_path):
    """2 ranks whose sub-pass counts differ within a step (no_sync on all but the last sub-pass of
    the last micro-batch): no deadlock, and the same weights as one process with the flag off."""
    pick = None
    for n_tok in (96, 112, 128, 144, 160, 176, 192, 224, 256):
        counts = sub_counts(base, n_tok)
        if any(a != b for a, b in counts) and any(a > 2 or b > 2 for a, b in counts):
            pick = n_tok
            break
    assert pick is not None, "no N gives unequal sub-pass counts on this fixture"
    run([sys.executable] + plain_args(base, tmp_path / "off"))
    out = run(TORCHRUN + plain_args(base, tmp_path / "ddp", "--max-tokens-per-micro", str(pick)))
    assert '"dist": {"world": 2' in out
    assert_close(weights(tmp_path / "off" / "last"), weights(tmp_path / "ddp" / "last"))
    logged = [r["sub_passes"] for r in rows(tmp_path / "ddp" / "train_log.jsonl")]
    assert logged == [a + b for a, b in counts], (logged, counts)
