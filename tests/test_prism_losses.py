"""train_prism SFT extras (--lam-brier, --lam-cal-sft, --lam-pair, --label-smooth-noncall) and
--pair-group: (a) every term is invariant to option order and its gradient is permuted the same
way, (b) with every flag off the loss is bit-identical to the old expression, (c) pair grouping
keeps the 3 members of a counterfactual pair in one micro-batch (also on the split path)."""
import copy
import itertools
import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train_prism as tp  # noqa: E402
from openjev.data import record_from_dict  # noqa: E402

ACTIONS = ["call_tool", "ask_for_missing_info", "cannot_answer", "answer_directly"]
GOLD = {"pos": "call_tool", "ask": "ask_for_missing_info", "cannot": "cannot_answer"}


def _rec(rid, order, gold, extra_q=False):
    qs = {"next_action": {"type": "choice", "instructions": "i", "criteria": {k: k for k in order}}}
    ans = {"next_action": gold}
    if extra_q:
        qs["ok"] = {"type": "noul", "instructions": "j", "criteria": {"true": "t", "false": "f"}}
        ans["ok"] = True
    return record_from_dict({"id": rid, "source": "s", "state": "x", "questions": qs, "answers": ans})


def _batch(recs, logit_by_name):
    """Fake collated batch + flat flag logits: logit_by_name[(rec_idx, q_name)][option] -> value,
    laid out in each record's option order."""
    groups, flat, pos = [], [], 0
    for i, r in enumerate(recs):
        gs = []
        for q in r.schema.questions:
            names = q.options if q.type == "choice" else ["true", "false"]
            vals = [logit_by_name[(i, q.name)][n] for n in names]
            gs.append({"start": pos, "end": pos + len(vals), "type": q.type})
            flat += vals
            pos += len(vals)
        groups.append(gs)
    b = SimpleNamespace(groups=groups, labels=[r.answers for r in recs], schemas=[r.schema for r in recs])
    return b, torch.tensor(flat, dtype=torch.float32, requires_grad=True)


def _named_grad(recs, b, logits):
    """{(rec_idx, q_name, option): grad} so two layouts compare by label name."""
    out = {}
    for i, (r, gs) in enumerate(zip(recs, b.groups)):
        for q, g in zip(r.schema.questions, gs):
            names = q.options if q.type == "choice" else ["true", "false"]
            for n, v in zip(names, logits.grad[g["start"]:g["end"]].tolist()):
                out[(i, q.name, n)] = v
    return out


def _setup(seed):
    """Two cf pairs + one plain record (with a noul question) and per-name logits."""
    g = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    spec = [(f"p{k}#{role}", GOLD[role]) for k in (1, 2) for role in tp.CF_ROLES] + [("plain-1", "answer_directly")]
    vals = {}
    for i, (rid, _) in enumerate(spec):
        vals[(i, "next_action")] = dict(zip(ACTIONS, (torch.randn(4, generator=g) * 2).tolist()))
        vals[(i, "ok")] = dict(zip(["true", "false"], torch.randn(2, generator=g).tolist()))

    def records(shuffle):
        out = []
        for rid, gold in spec:
            order = list(ACTIONS)
            if shuffle:
                rng.shuffle(order)
            out.append(_rec(rid, order, gold, extra_q=rid.startswith("plain")))
        return out
    return records, vals


TERMS = {"ce": {}, "smooth": {"label_smooth_noncall": 0.2}, "brier": {"lam_brier": 0.7},
         "cal_sft": {"lam_cal_sft": 0.5}, "pair": {"lam_pair": 1.3, "pair_margin": 1.0},
         "all": {"lam_brier": 0.7, "lam_cal_sft": 0.5, "lam_pair": 1.3, "pair_margin": 1.0,
                 "label_smooth_noncall": 0.2}}


def _args(**kw):
    a = tp.parse([])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


@pytest.mark.parametrize("term", list(TERMS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_term_permutation_invariant_with_permuted_grad(term, seed):
    records, vals = _setup(seed)
    args = _args(**TERMS[term])
    ref = None
    for trial in range(4):
        recs = records(shuffle=trial > 0)
        if trial:
            assert any(r.schema.questions[0].options != ACTIONS for r in recs)
        b, logits = _batch(recs, vals)
        out = {}
        loss = tp.sft_loss(logits, b, recs, args if TERMS[term] else _args(lam_brier=0.0), out)
        loss.backward()
        got = (loss.item(), _named_grad(recs, b, logits), out)
        if ref is None:
            ref = got
            continue
        assert got[0] == pytest.approx(ref[0], rel=1e-6, abs=1e-7)
        assert got[1].keys() == ref[1].keys()
        for k in ref[1]:
            assert got[1][k] == pytest.approx(ref[1][k], rel=1e-5, abs=1e-7), k
        for k in out:
            assert out[k] == pytest.approx(ref[2][k], rel=1e-5, abs=1e-7), k
    if term in ("pair", "all"):
        assert ref[2]["pairs"] == 2 and ref[2]["pair"] >= 0


def test_label_smoothing_only_on_cannot_member():
    records, vals = _setup(5)
    recs = records(shuffle=True)
    b, logits = _batch(recs, vals)
    out = {}
    tp.sft_loss(logits, b, recs, _args(label_smooth_noncall=0.3), out)
    views = list(tp.question_views(logits.detach(), b))
    # question_views order: per record, per labelled question
    ids = [r.id for r in recs for q, y in zip(r.schema.questions, r.answers) if y is not None]
    terms = []
    for rid, (l, t, _) in zip(ids, views):
        eps = 0.3 if rid.endswith("#cannot") else 0.0
        terms.append(F.cross_entropy(l[None], torch.tensor([t]), label_smoothing=eps))
    assert out["ce_only"] == pytest.approx(torch.stack(terms).mean().item(), rel=1e-6)
    plain = torch.stack([F.cross_entropy(l[None], torch.tensor([t])) for l, t, _ in views]).mean().item()
    assert out["ce_only"] != pytest.approx(plain, rel=1e-6)
    # a plain record whose gold is cannot_answer is not smoothed
    r = [_rec("plain-c", ACTIONS, "cannot_answer")]
    b2, l2 = _batch(r, {(0, "next_action"): dict(zip(ACTIONS, [0.5, -1.0, 2.0, 0.1]))})
    o2 = {}
    tp.sft_loss(l2, b2, r, _args(label_smooth_noncall=0.3), o2)
    assert o2["ce_only"] == pytest.approx(F.cross_entropy(l2.detach()[None], torch.tensor([2])).item(), rel=1e-6)


def test_pair_hinge_value():
    z = {"pos": [3.0, 0.0, 0.0, 9.0], "ask": [1.0, 2.0, -1.0, 0.0], "cannot": [0.5, -2.0, 0.5, 0.0]}
    order = ["answer_directly", "cannot_answer", "call_tool", "ask_for_missing_info"]
    recs = [_rec(f"q#{role}", order, GOLD[role]) for role in tp.CF_ROLES]
    vals = {(i, "next_action"): dict(zip(ACTIONS, z[role])) for i, role in enumerate(tp.CF_ROLES)}
    b, logits = _batch(recs, vals)
    out = {}
    tp.sft_loss(logits, b, recs, _args(lam_pair=1.0, pair_margin=1.0), out)
    d = {k: v[0] - torch.logsumexp(torch.tensor(v[1:3]), 0).item() for k, v in z.items()}
    want = max(0.0, 1.0 - (d["pos"] - d["ask"])) + max(0.0, 1.0 - (d["pos"] - d["cannot"]))
    assert out["pairs"] == 1 and out["pair"] == pytest.approx(want, rel=1e-5)
    # answer_directly's logit (9.0 on pos) does not enter d
    assert d["pos"] == pytest.approx(3.0 - torch.logsumexp(torch.tensor([0.0, 0.0]), 0).item())


def test_incomplete_pair_skipped_in_pair_loss():
    recs = [_rec("q#pos", ACTIONS, "call_tool"), _rec("q#ask", ACTIONS, "ask_for_missing_info")]
    vals = {(i, "next_action"): dict(zip(ACTIONS, [0.0, 0.0, 0.0, 0.0])) for i in range(2)}
    b, logits = _batch(recs, vals)
    out = {}
    tp.sft_loss(logits, b, recs, _args(lam_pair=1.0), out)
    assert out["pairs"] == 0 and out["pair"] == 0.0


@pytest.mark.parametrize("use_args", [False, True])
def test_flags_off_bit_identical(use_args):
    records, vals = _setup(3)
    recs = records(shuffle=True)
    b, logits = _batch(recs, vals)
    old = torch.stack([F.cross_entropy(l[None], torch.tensor([t], device=l.device))
                       for l, t, _ in tp.question_views(logits, b)]).mean()
    args = tp.parse([]) if use_args else None
    assert not tp.sft_extras_on(args)
    new = tp.sft_loss(logits, b, recs, args) if use_args else tp.sft_loss(logits, b)
    assert torch.equal(old, new)
    (gn,) = torch.autograd.grad(new, logits)
    (go,) = torch.autograd.grad(old, logits)
    assert torch.equal(gn, go)
    empty = SimpleNamespace(groups=[], labels=[], schemas=[])
    assert torch.equal(tp.sft_loss(logits, empty, [], args), logits.sum() * 0)


# ---------------------------------------------------------------- (c) pair grouping

class ListStream:
    """Minimal stream over a fixed record cycle with the take/get_state/set_state interface."""

    def __init__(self, recs, seed=0):
        self.recs, self.rng, self.i = list(recs), random.Random(seed), 0
        self.rng.shuffle(self.recs)

    def take(self, n):
        out = []
        for _ in range(n):
            out.append(self.recs[self.i % len(self.recs)])
            self.i += 1
            if self.i % len(self.recs) == 0:
                self.rng.shuffle(self.recs)
        return out

    def get_state(self):
        return (self.i, list(self.recs), self.rng.getstate())

    def set_state(self, s):
        self.i, recs, st = s
        self.recs = list(recs)
        self.rng.setstate(st)


def _pool(n_pairs=12, n_plain=20):
    recs = [_rec(f"pp{k}#{role}", ACTIONS, GOLD[role]) for k in range(n_pairs) for role in tp.CF_ROLES]
    recs += [_rec(f"plain{k}", ACTIONS, "answer_directly") for k in range(n_plain)]
    return recs


def _pairs_whole(chunk):
    seen = {}
    for r in chunk:
        cf = tp.parse_cf(r.id)
        if cf:
            seen.setdefault(cf[0], []).append(cf[1])
    return seen


@pytest.mark.parametrize("bs,accum", [(3, 2), (4, 3), (8, 2), (5, 1)])
def test_pair_group_stream_keeps_pairs_in_one_micro_batch(bs, accum):
    pool = _pool()
    s = tp.PairGroupStream(ListStream(pool, seed=bs), bs, tp.cf_groups(pool))
    args = SimpleNamespace(option_subsample_k=0, seed=0, bs=bs, max_state_tokens=64, packing="off")
    dp = SimpleNamespace(world=1, mine=lambda c: range(len(c)))
    n_pairs = 0
    straddle = 0
    for step in range(40):
        mbs = tp.step_micro_batches(s.take(bs * accum), args, step, dp)
        assert len(mbs) == accum
        for _, mb in mbs:
            assert len(mb) == bs
            for pid, roles in _pairs_whole(mb).items():
                if sorted(roles) == sorted(tp.CF_ROLES):
                    n_pairs += 1
                else:
                    straddle += 1
    assert n_pairs > 0
    # with plain records available a group only straddles after max_draws; that is rare
    assert straddle <= 2


def test_pair_group_stream_cf_only_terminates_and_resumes():
    pool = [_rec(f"pp{k}#{role}", ACTIONS, GOLD[role]) for k in range(5) for role in tp.CF_ROLES]
    s = tp.PairGroupStream(ListStream(pool), 4, tp.cf_groups(pool))
    got = s.take(40)
    assert len(got) == 40
    ids = [r.id for r in got]
    assert {i.split("#")[1] for i in ids} == set(tp.CF_ROLES)
    st = s.get_state()
    a = [r.id for r in s.take(17)]
    s.set_state(st)
    assert [r.id for r in s.take(17)] == a
    s.set_state(st)
    for clone in (copy.deepcopy(s), pickle.loads(pickle.dumps(s))):
        assert [r.id for r in clone.take(17)] == a


def test_pair_group_stream_preserves_source_rates():
    pool = _pool(n_pairs=10, n_plain=30)
    base = ListStream(pool, seed=1)
    s = tp.PairGroupStream(base, 6, tp.cf_groups(pool))
    got = s.take(6 * 300)
    frac_cf = sum(tp.parse_cf(r.id) is not None for r in got) / len(got)
    assert frac_cf == pytest.approx(30 / 60, abs=0.05)


def test_pair_aware_sizes_never_cuts_a_pair():
    recs = [_rec("a", ACTIONS, "answer_directly")] + \
           [_rec(f"p1#{r}", ACTIONS, GOLD[r]) for r in tp.CF_ROLES] + \
           [_rec("b", ACTIONS, "answer_directly")] + \
           [_rec(f"p2#{r}", ACTIONS, GOLD[r]) for r in tp.CF_ROLES]
    sizes = tp.pair_aware_sizes(recs, [3, 3, 2])
    assert sizes == [1, 3, 1, 3] and sum(sizes) == len(recs) and max(sizes) <= 3
    bounds = list(itertools.accumulate(sizes))
    for start in (1, 5):          # each pair occupies [start, start+3)
        assert not any(start < b_ < start + 3 for b_ in bounds)
    plain = [_rec(f"x{k}", ACTIONS, "answer_directly") for k in range(7)]
    assert tp.pair_aware_sizes(plain, [3, 3, 1]) == [3, 3, 1]
    assert tp.pair_aware_sizes(recs[1:4], [2, 1]) == [2, 1]    # a run longer than the cap is cut


def test_parse_pair_group_flags():
    assert tp.parse([]).pair_group == "off" and not tp.sft_extras_on(tp.parse([]))
    a = tp.parse(["--lam-pair", "1"])
    assert a.pair_group == "on" and a.pair_margin == 1.0
    assert tp.parse(["--lam-pair", "1", "--pair-group", "off"]).pair_group == "off"
    assert tp.parse(["--pair-group", "on"]).pair_group == "on"
    with pytest.raises(SystemExit):
        tp.parse(["--lam-pair", "1", "--bs", "2"])
    with pytest.raises(SystemExit):
        tp.parse(["--lam-brier", "-1"])
    with pytest.raises(SystemExit):
        tp.parse(["--label-smooth-noncall", "1.0"])


def test_train_stream_wires_pair_group(tmp_path):
    """train_stream wraps the Mixture in PairGroupStream when --pair-group on (default with --lam-pair)."""
    import json
    from openjev.data import record_to_dict
    paths = []
    for name, recs in (("cf.train.jsonl", _pool(n_pairs=8, n_plain=0)),
                       ("plain.train.jsonl", [_rec(f"pl{k}", ACTIONS, "answer_directly") for k in range(30)])):
        p = tmp_path / name
        p.write_text("".join(json.dumps(record_to_dict(r)) + "\n" for r in recs))
        paths.append(str(p))
    args = tp.parse(["--lam-pair", "1", "--bs", "6", "--length-grouping", "off"])
    assert args.pair_group == "on"
    s = tp.train_stream(None, paths, args)
    assert isinstance(s, tp.PairGroupStream)
    whole = 0
    for _ in range(20):
        for pid, roles in _pairs_whole(s.take(6)).items():
            whole += sorted(roles) == sorted(tp.CF_ROLES)
    assert whole > 0
    off = tp.train_stream(None, paths, tp.parse(["--bs", "6", "--length-grouping", "off"]))
    assert not isinstance(off, tp.PairGroupStream)


# ---------------------------------------------------------------- --lam-emd / --lr-floor

LEVELS = ["-3", "-2", "-1", "0", "1", "2", "3"]


def _score_batch(peak, label=0):
    r = record_from_dict({"id": "sc", "source": "s", "state": "x", "answers": {"s": label},
                          "questions": {"s": {"type": "score", "instructions": "i", "criteria": LEVELS}}})
    l = torch.full((7,), -10.0)
    l[peak] = 10.0
    b = SimpleNamespace(groups=[[{"start": 0, "end": 7, "type": "score"}]], labels=[r.answers],
                        schemas=[r.schema])
    return [r], b, l.requires_grad_(True)


def _emd(peak):
    _, b, l = _score_batch(peak)
    return torch.stack(tp.emd_terms(list(tp.question_views(l, b)))).mean()


def test_emd_near_miss_cheaper_than_far_miss():
    assert _emd(1) < _emd(6)          # peaked at -2 vs +3, label -3


def test_emd_term_zero_when_lam_zero():
    recs, b, l = _score_batch(6)
    args = tp.parse(["--lam-emd", "0"])
    assert torch.equal(tp.sft_loss(l, b, recs, args), tp.sft_loss(l, b))
    args = tp.parse(["--lam-emd", "0.5"])
    assert tp.sft_loss(l, b, recs, args) > tp.sft_loss(l, b)


def test_emd_ignores_choice_and_noul():
    records, vals = _setup(5)
    recs = records(shuffle=False)
    b, logits = _batch(recs, vals)
    assert not tp.emd_terms(list(tp.question_views(logits, b)))
    on = tp.sft_loss(logits, b, recs, tp.parse(["--lam-emd", "2.0"]))
    off = tp.sft_loss(logits, b, recs, tp.parse([]))
    assert torch.equal(on, off)


def _old_lr(warm, steps):
    import math
    return lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))


def test_lr_floor_last_step_equals_floor():
    f = tp.lr_lambda(5, 100, 0.1)
    assert f(100) == pytest.approx(0.1)
    assert f(1000) == pytest.approx(0.1)


def test_lr_floor_zero_equals_old_schedule():
    f, old = tp.lr_lambda(5, 100, 0.0), _old_lr(5, 100)
    assert all(f(s) == old(s) for s in (0, 1, 4, 5, 30, 50, 99, 100))
    assert tp.parse([]).lr_floor == 0.0 and tp.parse([]).lam_emd == 0.0
