"""--token-budget (token-budget batching): each optimizer step's --bs micro-batches (segments) run
as forward passes of rows x padded_len <= N, merging same-bucket segments and splitting long ones,
with the SAME records per step and the SAME gradient as the old path (every segment keeps its own
loss, soft ECE and pair mean, / accum). Pairs are never split, DDP ranks run equal pass counts,
resume is exact, the flag off is the old path, and bench_trials measures it on the bench set."""
import copy
import glob
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import train_prism as tp  # noqa: E402
from openjev import dist as jdist  # noqa: E402
from openjev.data import read_jsonl, record_from_dict  # noqa: E402
from test_ddp import TORCHRUN, assert_close, run, tiny_gemma, train_args, trained, weights  # noqa: E402
from test_micro_split import grads, rel_err, rows  # noqa: E402


# ---------------------------------------------------------------- the plan (pure)

def test_bucket_table_at_4096():
    assert tp.budget_table(4096, 8) == {128: 32, 256: 16, 512: 8, 1024: 4, 2048: 2}
    assert tp.length_bucket(128) == 128 and tp.length_bucket(129) == 256 and tp.length_bucket(1) == 1


def test_plan_merges_splits_and_keeps_buckets_apart():
    none = [[None] * 8] * 4
    # 4 x 8 records <= 128: one pass of 32 rows
    assert tp.budget_plan([[120] * 8] * 4, none, 4096) == [[(s, list(range(8))) for s in range(4)]]
    # 128 and 256 buckets never merge (padding to the longer row); two 256s do
    p = tp.budget_plan([[100] * 8, [250] * 8, [120] * 8, [200] * 8], none, 4096)
    assert p == [[(0, list(range(8))), (2, list(range(8)))], [(1, list(range(8))), (3, list(range(8)))]]
    # 8 x 1000 -> 4 + 4; 8 x 2048 -> 2 x 4; 8 x 1100 -> 3 + 3 + 2 (fewest parts, equal-ish)
    assert [i for (_, i), in tp.budget_plan([[1000] * 8], none[:1], 4096)] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert [len(i) for (_, i), in tp.budget_plan([[2048] * 8], none[:1], 4096)] == [2, 2, 2, 2]
    assert [len(i) for (_, i), in tp.budget_plan([[1100] * 8], none[:1], 4096)] == [3, 3, 2]
    # a record over the budget runs alone; a lone segment of it is whole
    assert tp.budget_plan([[5000]], [[None]], 4096) == [[(0, [0])]]
    assert [len(i) for (_, i), in tp.budget_plan([[5000, 10]], [[None, None]], 4096)] == [1, 1]
    # padded length is rounded up to pad_mult like prism_collate (8 x 513 -> 520 > 512)
    assert len(tp.budget_plan([[513] * 8], none[:1], 4096)) == 2
    assert len(tp.budget_plan([[512] * 8], none[:1], 4096)) == 1


def test_pair_over_the_cap_stays_in_one_pass():
    """A 2048-bucket segment has cap 2 rows at 4096: the 3 members of a pair still share a pass."""
    keys = [["a", "a", "a", None, None, "b", "b", "b"]]
    plan = tp.budget_plan([[2048] * 8], keys, 4096)
    parts = [i for (_, i), in plan]
    assert [0, 1, 2] in parts and [5, 6, 7] in parts and sorted(sum(parts, [])) == list(range(8))
    # non-contiguous members of one pair (any order) are gathered too
    parts = [i for (_, i), in tp.budget_plan([[1500] * 6], [["a", None, "a", None, "a", None]], 4096)]
    assert [0, 2, 4] in parts


def check_plan(seg_lens, seg_keys, budget, plan, pad_mult=8):
    L = [-(-max(l) // pad_mult) * pad_mult for l in seg_lens]
    seen = sorted((s, i) for p in plan for s, idx in p for i in idx)
    assert seen == sorted((s, i) for s in range(len(seg_lens)) for i in range(len(seg_lens[s])))  # once each
    split = {}
    for j, p in enumerate(plan):
        if len(p) > 1 or len(p[0][1]) == len(seg_lens[p[0][0]]):               # whole segments
            assert all(len(idx) == len(seg_lens[s]) for s, idx in p)
            assert len({tp.length_bucket(L[s]) for s, _ in p}) == 1
            if len(p) > 1:
                assert sum(len(idx) for _, idx in p) * max(L[s] for s, _ in p) <= budget
        else:
            s, idx = p[0]
            split.setdefault(s, []).append(j)
            atoms = [a for a in tp.pair_atoms(seg_keys[s]) if set(a) & set(idx)]
            assert all(set(a) <= set(idx) for a in atoms)                        # pairs never split
            assert len(idx) * L[s] <= budget or len(atoms) == 1                   # or one atom alone
    for s, js in split.items():                                                  # consecutive parts
        assert js == list(range(js[0], js[0] + len(js)))


def test_plan_fuzz_every_record_once_pairs_whole():
    rng = random.Random(0)
    for _ in range(400):
        n_seg, bs = rng.randint(1, 6), rng.randint(1, 9)
        budget = rng.choice([256, 1024, 2048, 4096, 8192])
        seg_lens = [[rng.randint(20, 2100) for _ in range(bs)] for _ in range(n_seg)]
        if rng.random() < 0.5:                                  # length-grouped segments
            seg_lens = [[min(2100, max(20, int(base * rng.uniform(0.9, 1.0)))) for _ in range(bs)]
                        for base in (rng.choice([100, 250, 500, 1000, 2000]) for _ in range(n_seg))]
        seg_keys = []
        for s in range(n_seg):
            ks, i = [None] * bs, 0
            while i + 3 <= bs:
                if rng.random() < 0.4:
                    ks[i:i + 3] = [f"p{s}_{i}"] * 3
                    i += 3
                else:
                    i += 1
            seg_keys.append(ks)
        plan = tp.budget_plan(seg_lens, seg_keys, budget)
        check_plan(seg_lens, seg_keys, budget, plan)


def test_flag_validation():
    assert tp.parse([]).token_budget == 0
    assert tp.parse(["--token-budget", "4096"]).token_budget == 4096
    for bad in (["--token-budget", "-1"], ["--token-budget", "64", "--algo", "grpo"],
                ["--token-budget", "64", "--packing", "on"],
                ["--token-budget", "64", "--max-tokens-per-micro", "64"],
                ["--token-budget", "64", "--loader", "prefetch"]):
        with pytest.raises(SystemExit):
            tp.parse(bad)


# ---------------------------------------------------------------- gradients: budget == old path

@pytest.fixture(scope="module")
def base(tmp_path_factory):
    from transformers import AutoTokenizer
    from conftest import MODEL_NAME
    return tiny_gemma(tmp_path_factory.mktemp("budget") / "base", AutoTokenizer.from_pretrained(MODEL_NAME))


ACTIONS = ["call_tool", "ask_for_missing_info", "cannot_answer", "answer_directly"]
GOLD = {"pos": "call_tool", "ask": "ask_for_missing_info", "cannot": "cannot_answer"}


def cf_rec(pid, role, state="x"):
    qs = {"next_action": {"type": "choice", "instructions": "i", "criteria": {k: k for k in ACTIONS}}}
    return record_from_dict({"id": f"{pid}#{role}", "source": "s", "state": state, "questions": qs,
                             "answers": {"next_action": GOLD[role]}})


def pair(pid, long_ask=False):
    return [cf_rec(pid, "pos"), cf_rec(pid, "ask", "x " * 60 if long_ask else "y"), cf_rec(pid, "cannot", "z")]


def segments():
    """5 segments of 4 (bs 4): two short ones with a cf pair each (bucket 128: merge), lichess
    (2 questions each, bucket 512: whole), banking77 + clinc150 (bucket 1024: split 2 + 2), and a
    long segment whose cf pair is over the cap (split: the pair alone, the clinc record alone)."""
    fx = ROOT / "tests/fixtures"
    take = lambda f, a, b: list(read_jsonl(fx / f))[a:b]
    short = cf_rec("solo", "pos", "w " * 60)             # ~90 tokens: segments 0 and 1 share bucket 128
    return [pair("A") + [short], pair("B", long_ask=True) + [cf_rec("C", "pos")],
            take("lichess.jsonl", 0, 4), take("banking77.jsonl", 0, 2) + take("clinc150.jsonl", 0, 2),
            pair("D") + take("clinc150.jsonl", 2, 3)]


BUDGET = 1400


def budget_case(model, tk, segs, args, n_pad=0, accum=5):
    """(old-path grads, old last-segment stats, budget grads, budget stats, plan)."""
    def ref_logits(b):                       # a reference that differs from the policy: KL grad != 0
        if args.algo == "sft":
            return None
        with torch.no_grad():
            return model.flag_logits(b) * 0.5 + 0.1

    model.zero_grad(set_to_none=True)
    for seg in segs:                         # the old path: one forward per segment
        b = tp.collate_train(tk, seg, args)
        if args.algo == "sft":
            extra = {} if tp.sft_extras_on(args) else None
            loss = tp.sft_loss(model(b), b, seg, args, extra)
            want_stats = {"ce": loss.item(), **(extra or {})}
        else:
            loss, want_stats = tp.exact_pg_loss(model(b), ref_logits(b), b, args)
        (loss / accum).backward()
    want = grads(model)
    _, passes, _, pad = tp.budget_mb_plan(tk, segs, args.max_state_tokens, BUDGET, 1, 0)
    model.zero_grad(set_to_none=True)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    stats, total, _, max_tok = tp.budget_backward(
        model, model, dict(enumerate(segs)), passes, n_pad, pad, args, ref_logits, scaler, accum,
        jdist.DataParallel("cpu"), lambda rs: tp.collate_train(tk, rs, args), "cpu")
    return want, want_stats, grads(model), stats, passes


def build_models(base, algo, *extra):
    args = tp.parse(["--model", str(base), "--cpu", "--max-state-tokens", "48", "--algo", algo, "--bs", "4",
                     "--token-budget", str(BUDGET), *extra])
    m32, tk, _ = tp.build(args, "cpu")
    torch.manual_seed(1)
    with torch.no_grad():                    # LoRA B starts at 0: the LoRA A grads would be 0
        for n, p in m32.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    m64 = copy.deepcopy(m32).double()        # flag_logits casts the hidden states to fp32: back to fp64
    m64.flag_head.register_forward_pre_hook(lambda m, a: (a[0].double(),))
    return args, m32, m64, tk


@pytest.mark.parametrize("algo,extra", [
    ("sft", []),
    ("sft", ["--lam-brier", "0.5", "--lam-cal-sft", "0.5", "--lam-pair", "0.5", "--label-smooth-noncall", "0.1"]),
    ("exact", ["--lam-kl", "0.1", "--lam-cal", "0.5"]),
])
def test_budget_gradient_equals_old_path(base, algo, extra):
    """Mixed lengths: a merged pass of 2 segments (each with a cf pair), a whole segment, a split
    segment (2 + 2) and a split segment whose pair is over the cap. fp64: the gradient equals the
    old path's within 1e-5 (in practice ~1e-7 or less), the stats too, and a zero-weight padding
    pass changes nothing. fp32 (this tiny model is ill-conditioned, see test_micro_split): as close
    to the fp64 truth as the old fp32 path is. A naive merge (one loss over the whole pass) is off."""
    args, m32, m64, tk = build_models(base, algo, *extra)
    segs = segments()
    truth, truth_stats, got, stats, passes = budget_case(m64, tk, segs, args)
    kinds = [("merged" if len(p) > 1 else "split" if len(p[0][1]) < len(segs[p[0][0]]) else "whole") for p in passes]
    assert kinds.count("merged") == 1 and kinds.count("whole") == 1 and kinds.count("split") == 4, (kinds, passes)
    assert [(0, [0, 1, 2, 3]), (1, [0, 1, 2, 3])] in passes and [(4, [0, 1, 2])] in passes   # pair D whole
    assert all(truth[n].abs().max() > 0 for n in truth if "lora_A" in n)
    assert rel_err(truth, got) < 1e-5, rel_err(truth, got)
    # Brier and pair terms cast logits to fp32 (sft_loss), so their values agree to fp32 rounding
    assert list(stats) == list(truth_stats) and all(abs(stats[k] - truth_stats[k]) < 1e-6 for k in stats), \
        (stats, truth_stats)
    _, _, padded, _, _ = budget_case(m64, tk, segs, args, n_pad=2)
    assert rel_err(truth, padded) < 1e-7          # fp64 noise (flag_logits' fp32 cast), as test_micro_split
    if algo == "sft":                        # sensitivity: one mean over each merged pass is wrong
        m64.zero_grad(set_to_none=True)
        for p in passes:
            recs = [segs[k][i] for k, idx in p for i in idx]
            b = tp.collate_train(tk, recs, args)
            (tp.sft_loss(m64(b), b, recs, args) / 5).backward()
        assert rel_err(truth, grads(m64)) > 1e-3

    want, want_stats, got32, stats32, _ = budget_case(m32, tk, segs, args)
    as64 = lambda d: {k: v.double() for k, v in d.items()}
    base_err = rel_err(truth, as64(want))
    assert rel_err(truth, as64(got32)) <= 1.5 * base_err + 1e-6, (rel_err(truth, as64(got32)), base_err)
    assert all(abs(stats32[k] - want_stats[k]) < 1e-5 for k in stats32), (stats32, want_stats)


# ---------------------------------------------------------------- DDP: equal pass counts

def rank_counts(base, budget: int, steps: int = 4, world: int = 2):
    """Per step, (passes before padding, passes after padding) of each rank, replayed in process
    from the training loop's own stream, sub-sampling and rank shares."""
    args = tp.parse(plain_args(base, "unused", "--token-budget", str(budget))[1:])
    _, tk, _ = tp.build(args, "cpu")
    stream = tp.train_stream(tk, sorted(glob.glob(args.train)), args)
    out = []
    for step in range(steps):
        recs = stream.take(args.bs * args.grad_accum)
        per = []
        for r in range(world):
            segs, passes, n_pad, _ = tp.budget_step_plan(tk, recs, args, step, world, r)
            want = [k for k, _ in tp.step_micro_batches(
                recs, args, step, type("S", (), {"world": world, "mine": staticmethod(
                    lambda c, r=r: jdist.assign(c, world, r))})())]
            assert sorted(segs) == want                      # the old path's rank share
            per.append((len(passes), len(passes) + n_pad))
        out.append(per)
    return out


def plain_args(base, out, *extra):
    return train_args(base, out, "--packing", "off", *extra)


def test_ddp_ranks_run_equal_pass_counts_simulated(base):
    """Every rank pads to the largest pass count of the step (computed locally from the same step
    records, no collective), so the counts are equal even where the raw plans differ."""
    hit = None
    for budget in (96, 128, 192, 256, 384, 512, 768, 1024):
        counts = rank_counts(base, budget)
        for per in counts:
            assert len({after for _, after in per}) == 1, (budget, counts)
            assert all(after == max(before for before, _ in per) for _, after in per)
        if hit is None and any(len({before for before, _ in per}) > 1 for per in counts):
            hit = budget
    assert hit is not None, "no budget gives unequal raw pass counts on this fixture"
    # and directly: rank 0 gets segments 1, 2 (the 600s split: 3 passes), rank 1 segments 0, 3
    # (two short ones that do not fit one pass: 2 passes) -> rank 1 runs 1 padding pass
    plans = tp.budget_rank_plans([[100] * 2, [100] * 2, [600] * 2, [100] * 2], [[None] * 2] * 4,
                                 [1, 1, 5, 4], 2, 256)
    assert [m for m, _ in plans] == [[1, 2], [0, 3]] and [len(p) for _, p in plans] == [3, 2]


def test_ddp_token_budget_equals_one_process(base, tmp_path):
    """torchrun, 2 gloo ranks with unequal raw pass counts: no hang, the same weights as one
    process with the flag off, and the logged passes equal on every step."""
    pick = None
    for budget in (96, 128, 192, 256, 384, 512, 768, 1024):
        counts = rank_counts(base, budget, steps=3)
        if any(len({b for b, _ in per}) > 1 for per in counts):
            pick = budget
            break
    assert pick is not None
    run([sys.executable] + plain_args(base, tmp_path / "off"))
    out = run(TORCHRUN + plain_args(base, tmp_path / "ddp", "--token-budget", str(pick)))
    assert '"dist": {"world": 2' in out
    assert_close(weights(tmp_path / "off" / "last"), weights(tmp_path / "ddp" / "last"))
    logged = rows(tmp_path / "ddp" / "train_log.jsonl")
    assert [r["passes"] for r in logged] == [per[0][1] for per in counts], (logged, counts)


# ---------------------------------------------------------------- training runs

def test_training_stream_plans_give_the_old_gradient_fp64(base):
    """The training loop's own plans (stream, sub-sampling, --bs 2 segments, budget 512: merges of
    2-3 segments with different padded lengths, whole segments) at fixed fp64 weights: the same
    gradient as one backward per segment, to ~1e-16."""
    args = tp.parse(plain_args(base, "unused", "--token-budget", "512")[1:])
    m32, tk, _ = tp.build(args, "cpu")
    torch.manual_seed(1)
    with torch.no_grad():
        for n, p in m32.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    m = copy.deepcopy(m32).double()
    m.flag_head.register_forward_pre_hook(lambda mod, a: (a[0].double(),))
    stream = tp.train_stream(tk, sorted(glob.glob(args.train)), args)
    merged = 0
    for step in range(4):
        segs, passes, n_pad, pad = tp.budget_step_plan(tk, stream.take(args.bs * args.grad_accum), args, step, 1, 0)
        merged += sum(len(p) > 1 for p in passes)
        m.zero_grad(set_to_none=True)
        for seg in segs.values():
            b = tp.collate_train(tk, seg, args)
            (tp.sft_loss(m(b), b) / args.grad_accum).backward()
        want = grads(m)
        m.zero_grad(set_to_none=True)
        tp.budget_backward(m, m, segs, passes, n_pad, pad, args, None, torch.amp.GradScaler("cpu", enabled=False),
                           args.grad_accum, jdist.DataParallel("cpu"), lambda rs: tp.collate_train(tk, rs, args), "cpu")
        assert rel_err(want, grads(m)) < 1e-7, (step, passes, rel_err(want, grads(m)))
    assert merged > 0


def test_flag_off_is_the_old_path_and_on_trains_the_same(base, tmp_path):
    """Off (absent) and --token-budget 0: bitwise the same weights and step log, no new log key.
    On (merges and splits): the same first step (loss, grad norm: fp32 summation order only), and
    the passes are logged. Later steps are not compared bitwise: on this ill-conditioned tiny model
    (grad norm ~1500) Adam turns the ~1e-5 fp32 noise of near-zero gradient elements into lr-sized
    steps (sign flips), as any change of summation order does; the gradient itself is exact (fp64
    tests above)."""
    run([sys.executable] + plain_args(base, tmp_path / "off"))
    run([sys.executable] + plain_args(base, tmp_path / "zero", "--token-budget", "0"))
    out = run([sys.executable] + plain_args(base, tmp_path / "on", "--token-budget", "512"))
    off, zero, on = (weights(tmp_path / d / "last") for d in ("off", "zero", "on"))
    trained(off)
    trained(on)
    assert all(torch.equal(off[k], zero[k]) for k in off)
    r_off, r_zero, r_on = (rows(tmp_path / d / "train_log.jsonl") for d in ("off", "zero", "on"))
    strip = lambda rs: [{k: v for k, v in r.items() if k != "t"} for r in rs]
    assert strip(r_off) == strip(r_zero)
    new = {"passes", "pad_passes", "micro_batches", "max_pass_tokens", "samples_per_s"}
    assert not any(k in r for r in r_off for k in new)
    assert all(new <= r.keys() and r["pad_passes"] == 0 and r["max_pass_tokens"] > 0 for r in r_on)
    assert any(r["passes"] != 4 for r in r_on)                 # bs 2 x accum 4: merged or split
    assert abs(r_off[0]["ce"] - r_on[0]["ce"]) < 1e-6
    assert abs(r_off[0]["grad_norm"] - r_on[0]["grad_norm"]) < 1e-4 * r_off[0]["grad_norm"]
    for a, b in zip(r_off, r_on):
        assert abs(a["ce"] - b["ce"]) < 1e-2, (a, b)
    assert '"token_budget": {"budget": 512' in out


def test_resume_round_trips(base, tmp_path):
    """4 steps in one session == 2 + 2 sessions (--session-steps, --resume auto) with the flag on:
    the plan is a pure function of the step's records, so the stream state is all resume needs."""
    run([sys.executable] + plain_args(base, tmp_path / "a", "--token-budget", "512", "--steps", "4",
                                      "--save-every", "2"))
    out1 = run([sys.executable] + plain_args(base, tmp_path / "b", "--token-budget", "512", "--steps", "4",
                                             "--save-every", "2", "--session-steps", "2"))
    assert '"stopped": "session_steps"' in out1
    out2 = run([sys.executable] + plain_args(base, tmp_path / "b", "--token-budget", "512", "--steps", "4",
                                             "--save-every", "2", "--resume", "auto"))
    assert '"resumed"' in out2 and (tmp_path / "b" / "DONE.json").exists()
    la = {r["step"]: r for r in rows(tmp_path / "a" / "train_log.jsonl")}
    lb = {r["step"]: r for r in rows(tmp_path / "b" / "train_log.jsonl")}
    assert sorted(la) == sorted(lb) == [0, 1, 2, 3]
    for s in la:
        assert abs(la[s]["ce"] - lb[s]["ce"]) < 1e-6 and la[s]["passes"] == lb[s]["passes"], (la[s], lb[s])
    wa, wb = weights(tmp_path / "a" / "last"), weights(tmp_path / "b" / "last")
    assert all(torch.allclose(wa[k], wb[k], atol=1e-6) for k in wa)


# ---------------------------------------------------------------- bench harness

def test_bench_lengths_token_budget(tmp_path, tok):
    """bench_trials token_budget on the bench set: the same records and the same probe losses
    as off (same gradient), passes per step recorded per bucket, rows_per_pass logged; also under
    DDP (OJ_DDP_NPROC=2). Refused outside --bench-lengths."""
    from test_bench_lengths import tiny_bench_set
    base_ = tiny_gemma(tmp_path / "base", tok, kv_shared=False)
    bl = tiny_bench_set(tmp_path, base_)
    frozen = json.loads(bl.read_text())
    bench = {"global_batch": 4, "micro_batch": 2, "warmup_steps": 1, "timed_steps": 1,
             "bench_set_sha": frozen["sha"]}
    ps = [{}, {"token_budget": 512}, {"token_budget": 4096}, {"ddp": "on", "token_budget": 512}]
    trials = [{"trial_number": i, "params": {"dtype": "fp32", **p}, "bench": bench,
               "reload_keys": ["ddp", "dtype"]} for i, p in enumerate(ps)]
    tf, res = tmp_path / "trials.json", tmp_path / "res.json"
    tf.write_text(json.dumps(trials))
    cmd = [sys.executable, str(ROOT / "bench_trials.py"), "--trials", str(tf), "--out", str(res),
           "--model", str(base_), "--cpu", "--train", str(ROOT / "tests/fixtures/*.jsonl"),
           "--max-state-tokens", "48"]
    r = subprocess.run(cmd + ["--bench-lengths", str(bl)], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "OJ_DDP_NPROC": "2", "OMP_NUM_THREADS": "1"})
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-3000:])
    out = {x["trial_number"]: x for x in json.loads(res.read_text())["results"]}
    off = out[0]
    assert all(x["status"] == "ok" for x in out.values()), out
    assert off["token_budget"] == 0 and "passes_per_rank_step" not in off["buckets"]["256"]
    for i in (1, 2, 3):
        x = out[i]
        assert x["data_ids_sha"] == off["data_ids_sha"]
        assert abs(x["loss_guard"] - off["loss_guard"]) < 1e-4 and abs(x["loss_end"] - off["loss_end"]) < 1e-4
        assert x["rows_per_pass"] and all("passes_per_rank_step" in b for b in x["buckets"].values())
    # 512 splits the long buckets (more passes than the 2 segments), 4096 merges (fewer)
    assert out[1]["buckets"]["1024"]["passes_per_rank_step"] > 2
    assert all(b["passes_per_rank_step"] == 1 for b in out[2]["buckets"].values())
    assert out[3]["world"] == 2
    # fail closed outside the bench set (before touching anything)
    import bench_trials as bt
    with pytest.raises(ValueError, match="bench set only"):
        bt._run_trial(*[None] * 7, {"token_budget": 512}, *[None] * 7)
