"""Train an OpenJev decision model on Gemma 4 E2B with Prism-style attention.

Two stages, same script:

  1. SFT   (--algo sft):   cross-entropy over the flags of each question.
  2. RL    (--algo exact | grpo), started from the SFT adapter (--init):

     exact  Exact policy gradient. A decision has a small, known action set (the
            options), so the expected reward  E_p[r] = sum_i p_i r_i  is computed
            without sampling. Zero-variance gradient; this is the best choice
            when every option's reward is known.
     grpo   GRPO (Shao et al. 2024) with Dr. GRPO details (Liu et al. 2025):
            sample G options per question, group-mean baseline, no std
            normalisation, PPO clip over --ppo-epochs inner steps, k3 KL to the
            frozen reference. Use it when the reward needs a sampled action
            (a simulator, a cost table, a downstream outcome).

     Rewards (--reward):
       acc     1 for the correct option, else 0
       graded  score questions: 1 - |i - y| / (K - 1); others like acc
       brier   proper scoring rule on the whole distribution (exact only):
               r(p) = 1 - sum_i (p_i - 1[i = y])^2. It keeps calibration, so
               RL does not push every answer to probability 1.
     Plus --lam-cal * soft ECE (openjev.rlcd) and --lam-kl * KL(p || p_ref).

The reference policy for KL: with --init (RL from SFT) a FROZEN copy of every trainable
tensor as loaded from --init (SFT LoRA, flag head, template delta), swapped in under no_grad
for the reference forward (FrozenRef; a few hundred MB at most). Without --init: the backbone
with the LoRA adapter turned off.

Sessions (openjev/resume.py): --save-every N writes <save-dir>/resume/step_* every N steps
(trainables, optimizer, scheduler, GradScaler, data-stream position, RNG, step, best nll);
--max-minutes stops cleanly (resume checkpoint + last/, exit 0); --resume auto continues from
the latest one, and a finished stage (DONE.json) exits at once. Under DDP rank 0 writes and
every rank loads.

Example (Kaggle T4, fp16):
  python train_prism.py --algo sft  --steps 3000 --save-dir ckpt/sft
  python train_prism.py --algo exact --reward brier --init ckpt/sft --steps 1000 --save-dir ckpt/rl

Two GPUs (OJ-062): the same flags under torchrun, one process per GPU:
  python -m torch.distributed.run --standalone --nproc_per_node 2 train_prism.py ...
--grad-accum stays the GLOBAL number of micro-batches per optimizer step (it must divide by
the number of ranks), so the global batch, the records of each step and the lr schedule do
not change. Every rank reads the same stream and runs a token-balanced share of whole
micro-batches (openjev/dist.py). --sync-mode ddp (default): one gradient all-reduce per
step (no_sync on the other micro-steps). --sync-mode local_sgd --sync-every K: no gradient
all-reduce, the trainable weights are averaged every K steps (and before every eval/save).
Models load one rank at a time (host RAM); eval, save, log and TensorBoard run on rank 0.

--backend-impl unsloth (issue #6, docs/speed/UNSLOTH_SPIKE.md): the same Prism model on an Unsloth
16-bit FastModel backbone (text_only, fp16; Unsloth's compiled per-layer blocks and patched LoRA
forward, fp32 residual / norms on a T4) with FastModel.get_peft_model at the SAME LoRA targets /
rank / alpha and HF-style gradient checkpointing. Everything above the backbone (template tokens,
PLE rows, flag head, ple_cpu, FrozenRef, DDP, resume) is the hf path's. Checkpoints are written in
the hf layout, so eval_prism.load_prism (hf) loads them; unsloth is imported only on this path
(before transformers when the flag is on the command line or OJ_BACKEND_IMPL=unsloth).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _argv_impl(argv) -> str | None:
    """The --backend-impl value on a command line (None if absent)."""
    for i, a in enumerate(argv):
        if a.startswith("--backend-impl="):
            return a.split("=", 1)[1]
        if a == "--backend-impl" and i + 1 < len(argv):
            return argv[i + 1]
    return None


# `import unsloth` patches transformers / peft at import time and must come before them (the
# openjev package imports transformers). Only on the unsloth path: the flag on this script's
# command line, or OJ_BACKEND_IMPL=unsloth (bench_trials sets it for its unsloth-only children).
if (os.environ.get("OJ_BACKEND_IMPL") == "unsloth"
        or (__name__ == "__main__" and _argv_impl(sys.argv[1:]) == "unsloth")):
    import unsloth  # noqa: F401,E402

from openjev import add_special_tokens, target_index
from openjev import dist as jdist
from openjev import resume as rs
from openjev.data import read_jsonl, subsample_options
from openjev.mix import Mixture
from openjev.prism import PrismOpenJev, gemma_text_backbone, log_rss, prism_collate
from openjev.rlcd import ece, soft_ece

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
BACKEND_IMPLS = ("hf", "unsloth")
UNSLOTH_MAX_SEQ = 2048     # FastModel max_seq_length as in the spike (memory planner only; no cut)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--train", default="data/*.train.jsonl")
    ap.add_argument("--val", default="data/*.val.jsonl")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--source-weights", default="",
                    help="JSON file {source: sampling weight} for the train Mixture instead of the n**alpha "
                         "weights. A source is a train file's stem (\"decisionbench.train\") or that stem "
                         "without \".train\"; every train file must have a weight (data_v2/weights.json)")
    ap.add_argument("--algo", default="sft", choices=["sft", "exact", "grpo"])
    ap.add_argument("--reward", default="brier", choices=["acc", "graded", "brier"])
    ap.add_argument("--init", default=None, help="checkpoint dir to start from (RL)")
    ap.add_argument("--causal", action="store_true", help="plain causal mask (ablation)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA lr")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--lr-floor", type=float, default=0.0,
                    help="cosine decays to this fraction of the peak lr (0 = to zero, the old schedule)")
    ap.add_argument("--lora-r", type=int, default=16, help="0 = full fine-tune")
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--group", type=int, default=8, help="GRPO samples per question")
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lam-kl", type=float, default=0.02)
    ap.add_argument("--lam-cal", type=float, default=0.5)
    # SFT tool-calling extras (all off by default: the SFT loss is then bit-identical to plain CE).
    # Every term reads options by LABEL NAME, so option order never changes the loss.
    ap.add_argument("--lam-emd", type=float, default=0.0,
                    help="SFT: weight of the squared EMD between softmax and one-hot label on score "
                         "questions only (ordinal; choice/noul untouched). 0 = off")
    ap.add_argument("--lam-brier", type=float, default=0.0,
                    help="SFT: + lam x mean Brier score sum((softmax - onehot)^2) over the questions")
    ap.add_argument("--lam-cal-sft", type=float, default=0.0,
                    help="SFT: + lam x soft ECE (calib_term) over the micro-batch's questions")
    ap.add_argument("--lam-pair", type=float, default=0.0,
                    help="SFT: + lam x counterfactual pair hinge (data_v2/tool_calling_cf, ids pair#pos|ask|cannot); "
                         "d = z_call - logsumexp(z_ask, z_cannot), hinge relu(m - (d_pos - d_ask)) + "
                         "relu(m - (d_pos - d_cannot)), mean over complete pairs in the micro-batch")
    ap.add_argument("--pair-margin", type=float, default=1.0, help="m of --lam-pair")
    ap.add_argument("--pair-group", choices=["auto", "on", "off"], default="auto",
                    help="keep the pos/ask/cannot members of a cf pair in one micro-batch "
                         "(auto: on iff --lam-pair > 0)")
    ap.add_argument("--label-smooth-noncall", type=float, default=0.0,
                    help="SFT: CE label smoothing on templated cannot_answer rows only (cf role 'cannot')")
    ap.add_argument("--max-state-tokens", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-max", type=int, default=1000)
    ap.add_argument("--eval-first", action="store_true",
                    help="also evaluate once before step 0 of a fresh run (checks --init; never saves best)")
    ap.add_argument("--save-dir", default="checkpoints/prism")
    ap.add_argument("--tb-dir", default="", help="TensorBoard dir (default <save-dir>/tb)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--ple-cpu", type=int, default=1, help="keep the PLE table on CPU (CUDA only)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--option-subsample-k", type=int, default=0,
                    help="training only: each choice question keeps its gold option + <= K random "
                         "negatives (0 = off); eval always uses all options (OJ-072)")
    ap.add_argument("--packing", default="off", choices=["off", "on"],
                    help="training only: pack each micro-batch into rows of <= --pack-len tokens, "
                         "doc-id block-diagonal mask, positions restart per request (OJ-060)")
    ap.add_argument("--pack-len", type=int, default=1024, help="row length with --packing on")
    ap.add_argument("--quant", default="none", choices=["none", "int8", "nf4"],
                    help="bitsandbytes base weights for the LoRA-target projections of the decoder "
                         "layers (int8 = LLM.int8(), nf4 = QLoRA 4-bit); LoRA, flag head, "
                         "embeddings and PLE stay unquantized (OJ-075)")
    ap.add_argument("--sync-mode", default="ddp", choices=list(jdist.SYNC_MODES),
                    help="under torchrun with >1 process: ddp = gradient all-reduce every step; "
                         "local_sgd = average the trainable weights every --sync-every steps (OJ-062)")
    ap.add_argument("--sync-every", type=int, default=50, help="local_sgd: steps between weight averages")
    ap.add_argument("--backend-impl", default="hf", choices=list(BACKEND_IMPLS),
                    help="hf (default): transformers backbone (gemma_text_backbone). unsloth: Unsloth "
                         "16-bit FastModel backbone + FastModel.get_peft_model, same LoRA targets / "
                         "rank / alpha, HF-style grad checkpointing; checkpoints load on hf too "
                         "(issue #6, docs/speed/UNSLOTH_SPIKE.md)")
    ap.add_argument("--unsloth-cast-fp16", action="store_true",
                    help="--backend-impl unsloth only (Optuna r12): after the build, cast every frozen non-LoRA "
                         "floating bf16 tensor (parameters and buffers) to fp16 (fp32 norms stay); Unsloth warns "
                         "that the model has bfloat16 layers on a T4. Default off = the build is unchanged. "
                         "A dtype census of the build is logged as one {\"dtype_census\": ...} JSON line either way")
    ap.add_argument("--length-curriculum", default="off", choices=["off", "on"],
                    help="training only: short requests first. The run's steps x global-batch records "
                         "(drawn like the Mixture) are bucketed by encoded length into "
                         "--curriculum-stages, never cut; one epoch = every record once, stages in "
                         "increasing length (openjev.packing.CurriculumStream)")
    ap.add_argument("--curriculum-stages", default="128,256,512,1024,2048",
                    help="stage upper bounds in tokens; longer requests train in the last stage")
    ap.add_argument("--length-grouping", default=None, choices=["off", "on"],
                    help="training only (default on; off with --length-curriculum on, which already "
                         "groups by length): length-grouped micro-batches in a random order. "
                         "--group-chunk x --bs records of the Mixture are sorted by encoded length, "
                         "cut into micro-batches of --bs, and the micro-batch order is shuffled "
                         "(seeded; same on every DDP rank). Not a curriculum (openjev.packing."
                         "LengthGroupedStream)")
    ap.add_argument("--group-chunk", type=int, default=50,
                    help="--length-grouping: micro-batches per sorted mega-chunk")
    ap.add_argument("--torch-compile", default="off", choices=["off", "default", "reduce-overhead"],
                    help="torch.compile the decoder layers only (OJ-079; openjev/compile.py): "
                         "dynamic shapes, Inductor (default) or Inductor + CUDA graphs "
                         "(reduce-overhead). PLE, masks, flag head and loss stay eager. A compile "
                         "failure on the first micro-batch falls back to eager (logged)")
    ap.add_argument("--loader", default="inline", choices=["inline", "prefetch"],
                    help="inline (default): collate each micro-batch in the training loop. "
                         "prefetch: one DataLoader worker (pin_memory, prefetch_factor 2, "
                         "persistent) collates this rank's micro-batches ahead "
                         "(PrefetchMicroBatches); the batches are identical and resume stays exact")
    ap.add_argument("--curriculum-pack-mult", type=int, default=1,
                    help="with --length-curriculum on and --packing on: pack_len = this x the "
                         "stage max of the micro-batch (replaces --pack-len)")
    # Resumable sessions (openjev/resume.py).
    ap.add_argument("--resume", default="off",
                    help="off | auto (latest <save-dir>/resume/step_*, fresh start if none; exit at "
                         "once if <save-dir>/DONE.json exists) | a resume checkpoint dir")
    ap.add_argument("--resume-ignore-config", action="store_true",
                    help="resume even if the trajectory config differs (prints the diff)")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop cleanly (resume checkpoint + last/, exit 0) once this many minutes have "
                         "passed since main() started, model load included (0 = no limit)")
    ap.add_argument("--mem-probe", type=int, default=0, metavar="POOL",
                    help="memory probe (kaggle sft_v2_probe): train on the LONGEST micro-batches of POOL "
                         "records drawn from the Mixture (longest first; needs --length-grouping on), and "
                         "print torch.cuda.max_memory_allocated / reserved per rank every step")
    ap.add_argument("--max-tokens-per-micro", type=int, default=0, metavar="N",
                    help="length-adaptive micro-batching (0 = off, the old path): a collated micro-batch "
                         "of --bs records with rows x padded_len > N runs as the fewest equal-ish "
                         "sub-micro-batches of <= N padded tokens each (a record longer than N runs "
                         "alone), with exact gradients (micro_split, micro_backward_split); eval chunks of "
                         "--bs split the same way (eval_views). Same records, same --bs / --grad-accum / "
                         "global batch; only memory changes. "
                         "sft and exact only, --packing off")
    ap.add_argument("--token-budget", type=int, default=0, metavar="N",
                    help="token-budget batching (0 = off, the old path): each optimizer step's --bs-record "
                         "micro-batches (segments) run as forward passes of rows x padded_len <= N. Segments "
                         "in one power-of-two length bucket MERGE into one pass (budget 4096, bs 8: 32x128, "
                         "16x256, 8x512); a segment over N SPLITS (4x1024, 2x2048; a record or a cf pair over "
                         "N runs alone). Same records, same --bs / --grad-accum / global batch and the same "
                         "gradient: every segment keeps its own loss (mean, soft ECE, pair mean) / accum "
                         "(budget_plan, budget_backward). DDP: every rank runs the same number of passes "
                         "(zero-weight padding passes). sft and exact only; --packing off, --loader inline, "
                         "no --max-tokens-per-micro")
    ap.add_argument("--save-every", type=int, default=100,
                    help="write a resume checkpoint every N optimizer steps (0 = only at stop/end)")
    ap.add_argument("--save-evals", action="store_true",
                    help="also save the trainable checkpoint (no optimizer) at every eval to "
                         "<save-dir>/evals/step_XXXX (all kept)")
    ap.add_argument("--keep-resume", type=int, default=2, help="resume checkpoints to keep")
    ap.add_argument("--session-steps", type=int, default=0,
                    help="stop (like --max-minutes) after N optimizer steps in this session (tests)")
    args = ap.parse_args(argv)
    if args.save_every < 0 or args.session_steps < 0 or args.max_minutes < 0:
        ap.error("--save-every, --session-steps and --max-minutes must be >= 0")
    if args.option_subsample_k < 0:
        ap.error("--option-subsample-k must be >= 0")
    if args.pack_len <= 0:
        ap.error("--pack-len must be > 0")
    if args.max_tokens_per_micro < 0:
        ap.error("--max-tokens-per-micro must be >= 0")
    if args.max_tokens_per_micro and args.algo == "grpo":
        ap.error("--max-tokens-per-micro supports --algo sft and exact (GRPO samples per micro-batch)")
    if args.max_tokens_per_micro and args.packing == "on":
        ap.error("--max-tokens-per-micro needs --packing off (the split bound is rows x padded length)")
    if args.token_budget < 0:
        ap.error("--token-budget must be >= 0")
    if args.token_budget:
        for bad, why in ((args.algo == "grpo", "--algo grpo (GRPO samples per micro-batch)"),
                         (args.packing == "on", "--packing on (the budget is rows x padded length)"),
                         (args.max_tokens_per_micro, "--max-tokens-per-micro (it only splits; use one)"),
                         (args.loader == "prefetch", "--loader prefetch (it collates per micro-batch)")):
            if bad:
                ap.error(f"--token-budget does not work with {why}")
    if args.sync_every < 1:
        ap.error("--sync-every must be >= 1")
    if args.packing == "on" and args.causal:
        ap.error("--causal ignores the doc mask and per-request positions; it cannot use --packing on")
    if args.quant != "none" and args.lora_r == 0:
        ap.error("--quant needs LoRA (--lora-r > 0): quantized base weights cannot train")
    if args.backend_impl == "unsloth" and (args.quant != "none" or args.lora_r == 0):
        ap.error("--backend-impl unsloth is the 16-bit LoRA path: it needs --quant none and --lora-r > 0")
    if args.unsloth_cast_fp16 and args.backend_impl != "unsloth":
        ap.error("--unsloth-cast-fp16 needs --backend-impl unsloth")
    if args.source_weights and args.length_curriculum == "on":
        ap.error("--source-weights is not supported with --length-curriculum on (its pool uses --alpha)")
    if args.length_grouping == "on" and args.length_curriculum == "on":
        ap.error("--length-grouping on and --length-curriculum on exclude each other (the curriculum "
                 "already groups by length)")
    if args.length_grouping is None:
        args.length_grouping = "off" if args.length_curriculum == "on" else "on"
    if args.group_chunk < 1:
        ap.error("--group-chunk must be >= 1")
    if args.curriculum_pack_mult < 1:
        ap.error("--curriculum-pack-mult must be >= 1 (unpacked: --packing off)")
    if args.length_curriculum == "on":
        from openjev.packing import parse_stages
        try:
            parse_stages(args.curriculum_stages)
        except ValueError as e:
            ap.error(str(e))
    for k in ("lam_brier", "lam_cal_sft", "lam_pair", "pair_margin", "lam_emd", "lr_floor"):
        if getattr(args, k) < 0:
            ap.error(f"--{k.replace('_', '-')} must be >= 0")
    if args.lr_floor > 1:
        ap.error("--lr-floor must be in [0, 1]")
    if not 0 <= args.label_smooth_noncall < 1:
        ap.error("--label-smooth-noncall must be in [0, 1)")
    if args.pair_group == "auto":
        args.pair_group = "on" if args.lam_pair > 0 else "off"
    if args.pair_group == "on":
        if args.length_curriculum == "on":
            ap.error("--pair-group on is not supported with --length-curriculum on")
        if args.bs < 3:
            ap.error("--pair-group on needs --bs >= 3 (a pair has 3 members)")
    return args


def subsample_all(records, args, rng):
    """Option sub-sampling (--option-subsample-k) of training records. rng: a Random (one
    shared stream) or a str key: then record i draws from Random(f"{key}:{i}:{id}"), so the
    options of a record do not depend on which rank or micro-step collates it (DDP)."""
    k = args.option_subsample_k
    if not k:
        return list(records)
    if isinstance(rng, str):
        return [subsample_options(r, k, random.Random(f"{rng}:{i}:{r.id}")) for i, r in enumerate(records)]
    return [subsample_options(r, k, rng) for r in records]


def collate_train(tok, records, args, pack_len=None):
    """Training collate: packing (--packing / --pack-len; `pack_len` overrides --pack-len,
    the length curriculum's per-stage row length); records already sub-sampled."""
    return prism_collate(tok, records, args.max_state_tokens,
                         pack_len=(pack_len or args.pack_len) if args.packing == "on" else 0)


def train_batch(tok, records, args, rng, pack_len=None):
    """One TRAINING micro-batch: option sub-sampling (--option-subsample-k, with `rng`)
    and packing (--packing / --pack-len; `pack_len` overrides --pack-len, the length
    curriculum's per-stage row length). Eval and the probe use prism_collate directly
    (all options, unpacked)."""
    return collate_train(tok, subsample_all(records, args, rng), args, pack_len)


def step_micro_batches(records, args, step: int, dp) -> list[tuple[int, list]]:
    """The micro-batches of one optimizer step that this rank runs: (global index, records).
    `records` = the whole step (bs x grad_accum). The cut into micro-batches is the
    single-process one; dp.mine keeps a token-balanced share of whole micro-batches."""
    recs = subsample_all(records, args, f"{args.seed}:{step}")
    mbs = [recs[i:i + args.bs] for i in range(0, len(recs), args.bs)]
    costs = [jdist.mb_cost(m, args.max_state_tokens, args.packing == "on") for m in mbs] \
        if dp.world > 1 else [0] * len(mbs)
    return [(k, mbs[k]) for k in dp.mine(costs)]


class PrefetchMicroBatches(torch.utils.data.IterableDataset):
    """--loader prefetch: this rank's collated training micro-batches, built in a DataLoader
    worker. The worker holds a snapshot of the stream taken when the loader starts (fork / pickle
    at iter(), after the resume load) and replays exactly what the inline loop does: take the
    step, step_micro_batches (same sub-sampling, same token-balanced rank share), collate_train.

    Resume stays exact: the main process still calls stream.take() and step_micro_batches every
    step, so the stream position saved in a resume checkpoint is the inline one. Micro-batches
    prefetched but not used when a session stops are dropped with the worker; the next session
    starts a new worker from the restored stream state, so they are rebuilt from the same
    position. Every yield carries (step, k); PrefetchLoader.next checks them against the main
    process's own micro-batch indices, so a desync fails loudly instead of training on other data.
    """

    def __init__(self, tok, stream, args, start: int, rank: int, world: int):
        super().__init__()
        self.tok, self.stream, self.args = tok, stream, args
        self.start, self.rank, self.world = start, rank, world

    def __iter__(self):
        from dataclasses import fields
        from types import SimpleNamespace
        a = self.args
        shard = SimpleNamespace(world=self.world, mine=lambda c: jdist.assign(c, self.world, self.rank)
                                if self.world > 1 else list(range(len(c))))
        for step in range(self.start, a.steps):
            mine = step_micro_batches(self.stream.take(a.bs * a.grad_accum), a, step, shard)
            pack_len = getattr(self.stream, "pack_len", None)
            for k, recs in mine:
                b = collate_train(self.tok, recs, a, pack_len)
                tensors = {f.name: getattr(b, f.name) for f in fields(b)
                           if isinstance(getattr(b, f.name), torch.Tensor)}
                for name in tensors:          # tensors travel in a dict, so pin_memory pins them
                    setattr(b, name, None)
                yield step, k, tensors, b


class PrefetchLoader:
    """DataLoader(num_workers=1, pin_memory on CUDA, prefetch_factor=2, persistent_workers)
    over PrefetchMicroBatches; next() moves a batch with non_blocking copies."""

    def __init__(self, tok, stream, args, start: int, dp, device: str):
        ds = PrefetchMicroBatches(tok, stream, args, start, dp.rank, dp.world)
        self.loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=1,
                                                  pin_memory=device == "cuda", prefetch_factor=2,
                                                  persistent_workers=True, timeout=600,
                                                  multiprocessing_context="fork")   # the stream holds a lambda
        self.it, self.device = iter(self.loader), device   # the worker snapshots the stream now

    def next(self, step: int, k: int):
        s, kk, tensors, b = next(self.it)
        if (s, kk) != (step, k):
            raise RuntimeError(f"--loader prefetch out of sync: worker (step {s}, mb {kk}) "
                               f"!= loop (step {step}, mb {k})")
        for name, t in tensors.items():
            setattr(b, name, t.to(self.device, non_blocking=True))
        return b

    def close(self):
        self.it = None
        self.loader = None


def load_source_weights(path: str, train_paths) -> dict | None:
    """--source-weights: {Mixture source name (file stem): weight}. Keys may drop the ".train"
    suffix of the stem. Raises if a train file has no weight (no silent zero)."""
    if not path:
        return None
    w = json.loads(Path(path).read_text())
    w = w.get("weights", w)
    out = {}
    for p in train_paths:
        stem = Path(p).stem
        key = stem if stem in w else stem.removesuffix(".train")
        if key not in w:
            raise SystemExit(f"--source-weights {path}: no weight for train file {p} (source {stem!r})")
        out[stem] = float(w[key])
    return out


class LongestFirstStream:
    """--mem-probe: `pool` records of `base`, longest encoded length first (so every micro-batch
    of --bs is a run of the longest rows left), then the next pool. Worst-case memory, not training."""

    def __init__(self, base, lengths_of, pool: int):
        self.base, self.lengths_of, self.pool = base, lengths_of, pool
        self.buf, self.pos = [], 0

    def take(self, n: int) -> list:
        out = []
        for _ in range(n):
            if self.pos >= len(self.buf):
                recs = self.base.take(self.pool)
                lens = self.lengths_of(recs)
                order = sorted(range(len(recs)), key=lambda i: (-lens[i], i))
                self.buf, self.pos = [recs[i] for i in order], 0
                print(json.dumps({"mem_probe_pool": {"records": len(recs), "longest": lens[order[0]],
                                                     "p50": sorted(lens)[len(lens) // 2]}}), flush=True)
            out.append(self.buf[self.pos])
            self.pos += 1
        return out

    def get_state(self):
        return (self.base.get_state(), list(self.buf), self.pos)

    def set_state(self, state) -> None:
        base, buf, self.pos = state
        self.base.set_state(base)
        self.buf = list(buf)


def cf_groups(records) -> dict:
    """{pair_id: [pos, ask, cannot] records} of the COMPLETE counterfactual pairs among `records`
    (ids "<pair_id>#<role>", parse_cf). Incomplete pairs are left out (they stream as plain rows)."""
    by = {}
    for r in records:
        cf = parse_cf(r.id)
        if cf is not None:
            by.setdefault(cf[0], {})[cf[1]] = r
    return {pid: [g[k] for k in CF_ROLES] for pid, g in by.items() if all(k in g for k in CF_ROLES)}


class PairGroupStream:
    """--pair-group on: the stream of `base`, but the 3 members of a counterfactual pair (cf_groups)
    land in the SAME --bs slot, so in the same micro-batch (step_micro_batches cuts contiguous bs
    slices of each step and dp.mine shares whole micro-batches, so this holds under DDP too).

    Built one bs slot at a time: first the members of a group that straddled the last slot, then
    deferred groups that fit, then draws from `base`: a plain record is appended; a pair's ask /
    cannot draw is dropped and its pos draw appends the whole group (deferred if it does not fit
    the slot). Each pair's 3 draws give its 3 records, so source rates are kept. After
    4 x bs + 8 draws in one slot, the first deferred group straddles (the rest goes to the next
    slot), so a stream of pairs only (or bs % 3 leaving no room) still terminates.
    Must be the OUTER wrapper (a LengthGroupedStream inside it would reorder the members)."""

    def __init__(self, base, bs: int, groups: dict):
        self.base, self.bs, self.groups = base, bs, groups
        self.max_draws = 4 * bs + 8
        self.deferred, self.pending, self.buf, self.pos = [], [], [], 0

    def _slot(self) -> list:
        bs, slot = self.bs, self.pending[:self.bs]
        self.pending = self.pending[self.bs:]
        keep = []
        for pid in self.deferred:
            g = self.groups[pid]
            if len(slot) + len(g) <= bs:
                slot += g
            else:
                keep.append(pid)
        self.deferred, draws = keep, 0
        while len(slot) < bs:
            if draws >= self.max_draws and self.deferred:
                g, room = self.groups[self.deferred.pop(0)], bs - len(slot)
                slot += g[:room]
                self.pending = g[room:] + self.pending
                continue
            r = self.base.take(1)[0]
            draws += 1
            cf = parse_cf(r.id)
            if cf is None or cf[0] not in self.groups:
                slot.append(r)
            elif cf[1] == "pos":
                g = self.groups[cf[0]]
                if len(slot) + len(g) <= bs:
                    slot += g
                else:
                    self.deferred.append(cf[0])
        return slot

    def take(self, n: int) -> list:
        out = []
        while len(out) < n:
            if self.pos >= len(self.buf):
                self.buf, self.pos = self._slot(), 0
            k = min(n - len(out), len(self.buf) - self.pos)
            out += self.buf[self.pos:self.pos + k]
            self.pos += k
        return out

    def get_state(self):
        return (self.base.get_state(), list(self.deferred), list(self.pending), list(self.buf), self.pos)

    def set_state(self, state) -> None:
        base, deferred, pending, buf, self.pos = state
        self.base.set_state(base)
        self.deferred, self.pending, self.buf = list(deferred), list(pending), list(buf)


def pair_aware_sizes(recs, sizes: list[int]) -> list[int]:
    """--pair-group on + --max-tokens-per-micro: re-cut micro_split's `sizes` so no
    counterfactual pair (a run of consecutive records with one pair_id) is split across
    sub-micro-batches. Greedy over runs with cap = max(sizes) records per part (so a part is no
    longer than micro_split allowed); a run longer than the cap is cut (it cannot fit anyway).
    Returns contiguous sizes summing to len(recs)."""
    cap = max(sizes)
    keys = [(parse_cf(r.id) or (None,))[0] for r in recs]
    runs, i = [], 0
    while i < len(recs):
        j = i + 1
        while keys[i] is not None and j < len(recs) and keys[j] == keys[i]:
            j += 1
        runs.append(j - i)
        i = j
    out, cur = [], 0
    for n in runs:
        if cur + n > cap and cur:
            out.append(cur)
            cur = 0
        while n > cap:
            out.append(cap)
            n -= cap
        cur += n
    if cur:
        out.append(cur)
    return out


def train_stream(tok, train_paths, args):
    """The training stream: the temperature Mixture (--length-grouping on: wrapped in a
    LengthGroupedStream), or (--length-curriculum on) a CurriculumStream over
    steps x bs x grad_accum records drawn like the Mixture."""
    if args.length_curriculum != "on":
        mix = Mixture(train_paths, alpha=args.alpha, seed=args.seed,
                      weights=load_source_weights(args.source_weights, train_paths))
        s = mix
        if args.length_grouping == "on":
            from openjev.packing import LengthGroupedStream, request_lengths
            if args.mem_probe:
                return LongestFirstStream(mix, lambda recs: request_lengths(tok, recs, args.max_state_tokens),
                                          args.mem_probe)
            print(json.dumps({"length_grouping": {"bs": args.bs, "chunk_mbs": args.group_chunk}}), flush=True)
            s = LengthGroupedStream(mix, lambda recs: request_lengths(tok, recs, args.max_state_tokens),
                                    args.bs, args.group_chunk, args.seed)
        if getattr(args, "pair_group", "off") == "on":
            groups = cf_groups(r for rs in mix._records.values() for r in rs)
            print(json.dumps({"pair_group": {"bs": args.bs, "pairs": len(groups)}}), flush=True)
            s = PairGroupStream(s, args.bs, groups)
        return s
    from openjev.packing import build_curriculum
    s = build_curriculum(tok, train_paths, args.steps * args.bs * args.grad_accum, args.max_state_tokens,
                         args.curriculum_stages, args.alpha, args.seed, args.curriculum_pack_mult)
    print(json.dumps({"length_curriculum": {"stages": list(s.stages), "records": len(s.records),
                                            "per_stage": s.stage_counts(), "pool_sha": s.pool_sha,
                                            "pack_mult": s.pack_mult if args.packing == "on" else 0}}),
          flush=True)
    return s


# ---------------------------------------------------------------- questions

def question_views(logits, batch):
    """Yield (logits_k, target, type) for every labelled question in the batch."""
    for ex_groups, labels, schema in zip(batch.groups, batch.labels, batch.schemas):
        for g, y, q in zip(ex_groups, labels, schema.questions):
            if y is None:
                continue
            t = target_index(q, y)
            if t is not None:
                yield logits[g["start"]:g["end"]], t, g["type"]


def view_sources(records) -> list[str]:
    """The source of every question that question_views yields, in the same
    order (labelled questions only). Zipping question_views against one source
    per question, labelled or not, shifted the sources after a None label."""
    return [r.source for r in records
            for q, y in zip(r.schema.questions, r.answers)
            if y is not None and target_index(q, y) is not None]


def reward_vector(k: int, t: int, kind: str, mode: str, device) -> torch.Tensor:
    r = torch.zeros(k, device=device)
    if mode == "graded" and kind == "score" and k > 1:
        r = 1 - (torch.arange(k, device=device) - t).abs().float() / (k - 1)
    else:
        r[t] = 1.0
    return r


CF_ROLES = ("pos", "ask", "cannot")
CF_CALL, CF_ASK, CF_CANNOT = "call_tool", "ask_for_missing_info", "cannot_answer"
SFT_EXTRAS = ("lam_emd", "lam_brier", "lam_cal_sft", "lam_pair", "label_smooth_noncall")


def parse_cf(rid):
    """(pair_id, role) of a counterfactual-pair record id "<pair_id>#<role>" (role pos|ask|cannot,
    converters/v2/tool_calling_cf.py), else None."""
    if not isinstance(rid, str) or "#" not in rid:
        return None
    pid, role = rid.rsplit("#", 1)
    return (pid, role) if pid and role in CF_ROLES else None


def sft_extras_on(args) -> bool:
    return args is not None and any(getattr(args, k, 0) for k in SFT_EXTRAS)


def cf_eligible(cf, q) -> bool:
    """A labelled question of a counterfactual record that enters the pair hinge (sft_parts)."""
    opts = getattr(q, "options", None) if q.type == "choice" else None
    return bool(cf is not None and opts and all(o in opts for o in (CF_CALL, CF_ASK, CF_CANNOT)))


def sft_parts(logits, batch, recs, eps: float = 0.0):
    """The per-question pieces of the SFT extras: (views, CE terms, d) with d = {pair_id: {role:
    z_call - logsumexp(z_ask, z_cannot)}} (first eligible question of each role). eps: label
    smoothing on templated cannot_answer rows. batch: anything with groups / labels / schemas
    (offsets into the flat `logits`)."""
    views, ces, d = [], [], {}
    for rec, ex_groups, labels, schema in zip(recs, batch.groups, batch.labels, batch.schemas):
        cf = parse_cf(rec.id)
        for g, y, q in zip(ex_groups, labels, schema.questions):
            if y is None:
                continue
            t = target_index(q, y)
            if t is None:
                continue
            l = logits[g["start"]:g["end"]]
            views.append((l, t, g["type"]))
            tgt = torch.tensor([t], device=l.device)
            if eps and cf is not None and cf[1] == "cannot" and y == CF_CANNOT:
                ces.append(F.cross_entropy(l[None], tgt, label_smoothing=eps))
            else:
                ces.append(F.cross_entropy(l[None], tgt))
            if cf_eligible(cf, q) and cf[1] not in d.get(cf[0], {}):
                opts = q.options
                z = l.float()
                dx = z[opts.index(CF_CALL)] - torch.logsumexp(
                    torch.stack([z[opts.index(CF_ASK)], z[opts.index(CF_CANNOT)]]), 0)
                d.setdefault(cf[0], {})[cf[1]] = dx
    return views, ces, d


def brier_terms(views) -> list:
    return [((l.float().softmax(-1) - F.one_hot(torch.tensor(t, device=l.device), l.numel())) ** 2).sum()
            for l, t, _ in views]


def emd_terms(views) -> list:
    """Squared EMD (squared CDF difference, mean over levels) between softmax and one-hot label,
    for score questions only: choice/noul are left out so they stay permutation-equivariant."""
    out = []
    for l, t, ty in views:
        if ty != "score":
            continue
        p = l.float().softmax(-1)
        oh = F.one_hot(torch.tensor(t, device=l.device), l.numel()).to(p.dtype)
        out.append(((p.cumsum(-1) - oh.cumsum(-1)) ** 2).mean())
    return out


def lr_lambda(warm: int, steps: int, floor: float = 0.0):
    """Linear warmup, then cosine from 1 to `floor` (fraction of peak lr). floor=0 is the old schedule."""
    if not floor:
        return lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))
    return lambda s: min(1.0, (s + 1) / warm) * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))


def pair_hinges(d: dict, m: float) -> list:
    """The pair hinge of every COMPLETE pair in d (sft_parts)."""
    return [F.relu(m - (r["pos"] - r["ask"])) + F.relu(m - (r["pos"] - r["cannot"]))
            for r in d.values() if all(k in r for k in CF_ROLES)]


def cf_pair_count(recs) -> int:
    """How many pair hinges sft_parts + pair_hinges give for `recs` (no logits needed)."""
    roles = {}
    for r in recs:
        cf = parse_cf(r.id)
        for q, y in zip(r.schema.questions, r.answers):
            if y is not None and target_index(q, y) is not None and cf_eligible(cf, q):
                roles.setdefault(cf[0], set()).add(cf[1])
    return sum(all(k in s for k in CF_ROLES) for s in roles.values())


def sft_loss(logits, batch, recs=None, args=None, out=None):
    """Mean CE over the batch's labelled questions. With every SFT extra off (or args None) this
    is exactly the old expression. Extras (train_prism --lam-brier, --lam-cal-sft, --lam-pair,
    --label-smooth-noncall) read options by LABEL NAME only, so a permutation of a question's
    options (and its logits) permutes the gradient and leaves the loss unchanged.
    recs: the micro-batch's records, in batch order (batch.schemas[i] is recs[i]'s, after option
    subsampling). out: a dict, filled with the term values (floats) when extras are on."""
    if not sft_extras_on(args):
        terms = [F.cross_entropy(l[None], torch.tensor([t], device=l.device))
                 for l, t, _ in question_views(logits, batch)]
        return torch.stack(terms).mean() if terms else logits.sum() * 0
    assert recs is not None and len(recs) == len(batch.schemas), "sft_loss extras need the batch's records"
    views, ces, d = sft_parts(logits, batch, recs, getattr(args, "label_smooth_noncall", 0.0))
    if not views:
        if out is not None:
            out.update(ce_only=0.0, brier=0.0, cal_sft=0.0, pair=0.0, pairs=0)
        return logits.sum() * 0
    ce = torch.stack(ces).mean()
    loss = ce
    vals = {"ce_only": ce.item(), "brier": 0.0, "cal_sft": 0.0, "pair": 0.0, "pairs": 0}
    if getattr(args, "lam_emd", 0):
        em = emd_terms(views)
        if em:
            loss = loss + args.lam_emd * torch.stack(em).sum() / len(views)
    if getattr(args, "lam_brier", 0):
        br = torch.stack(brier_terms(views)).mean()
        loss = loss + args.lam_brier * br
        vals["brier"] = br.item()
    if getattr(args, "lam_cal_sft", 0):
        cal = calib_term(views)
        loss = loss + args.lam_cal_sft * cal
        vals["cal_sft"] = float(cal.detach()) if torch.is_tensor(cal) else float(cal)
    if getattr(args, "lam_pair", 0):
        hinges = pair_hinges(d, getattr(args, "pair_margin", 1.0))
        if hinges:
            pl = torch.stack(hinges).mean()
            loss = loss + args.lam_pair * pl
            vals["pair"], vals["pairs"] = pl.item(), len(hinges)
    if out is not None:
        out.update(vals)
    return loss


def calib_term(views):
    """Soft ECE over all questions of the batch, using top-prob confidence."""
    conf, correct = [], []
    for l, t, _ in views:
        p = l.softmax(-1)
        c, i = p.max(-1)
        conf.append(c)
        correct.append((i == t).float())
    if len(conf) < 2:
        return torch.zeros((), device=views[0][0].device) if views else 0.0
    from openjev.rlcd import soft_ece_from_conf
    return soft_ece_from_conf(torch.stack(conf), torch.stack(correct))


def exact_pg_loss(logits, ref_logits, batch, args):
    views = list(question_views(logits, batch))
    refs = list(question_views(ref_logits, batch)) if ref_logits is not None else None
    terms, kls, rewards = exact_pg_terms(views, refs, args)
    loss = torch.stack(terms).mean()
    kl = torch.stack(kls).mean() if kls else torch.zeros((), device=logits.device)
    cal = calib_term(views)
    return loss + args.lam_kl * kl + args.lam_cal * cal, {
        "reward": torch.stack(rewards).mean().item(), "kl": kl.item(), "soft_ece": float(cal)}


def exact_pg_terms(views, refs, args):
    """Per question: -reward (the exact PG term), KL(p || p_ref) (if refs) and the reward."""
    terms, kls, rewards = [], [], []
    for j, (l, t, kind) in enumerate(views):
        logp = l.log_softmax(-1)
        p = logp.exp()
        if args.reward == "brier":
            onehot = F.one_hot(torch.tensor(t, device=l.device), l.numel()).float()
            r = 1 - ((p - onehot) ** 2).sum()
            terms.append(-r)
            rewards.append(r.detach())
        else:
            rv = reward_vector(l.numel(), t, kind, args.reward, l.device)
            exp_r = (p * rv).sum()
            terms.append(-exp_r)  # gradient = sum_i p_i (r_i - E r) grad log p_i
            rewards.append(exp_r.detach())
        if refs is not None:
            rl = refs[j][0].log_softmax(-1)
            kls.append((p * (logp - rl)).sum())
    return terms, kls, rewards


# ---------------------------------------------------------------- length-adaptive micro-batches

def micro_split(n: int, padded_len: int, max_tokens: int, rows: int | None = None) -> list[int]:
    """--max-tokens-per-micro: the sub-micro-batch sizes of one micro-batch of n records padded to
    padded_len (rows = its collated rows; = n unpacked). [n] (no split) when the flag is off or
    rows x padded_len <= max_tokens. Else the FEWEST k parts, sizes as equal as possible
    (contiguous, larger first), with ceil(n / k) x padded_len <= max_tokens: 8 x 3040 at 12288 ->
    [4, 4]; 3 parts are [3, 3, 2] (fewer passes than 4 x 2). A record longer than max_tokens runs
    alone (k = n). padded_len is the FULL micro-batch's, so each part's real padded size (it is
    padded to its own longest record) can only be smaller."""
    if max_tokens <= 0 or n <= 1 or (n if rows is None else rows) * padded_len <= max_tokens:
        return [n]
    k = next((k for k in range(2, n + 1) if -(-n // k) * padded_len <= max_tokens), n)
    q, r = divmod(n, k)
    return [q + 1] * r + [q] * (k - r)


def soft_ece_logit_grads(model, subs, device):
    """GradCache pass 1 for the exact-PG soft ECE of a split micro-batch (Gao et al. 2021,
    arXiv:2101.06983). Soft ECE is a statistic of ALL the questions of the micro-batch, so it does
    not add over sub-batches. A no-grad forward of every sub-batch (the raw module: no DDP hook)
    gives the logits; calib_term over all their views, backpropagated to fp32 copies of those
    logits (>= fp32), gives d soft_ece / d logits_s for each sub-batch. Pass 2 (micro_backward_split) adds
    (logits_s * g_s).sum(), whose gradient through the network is the exact soft-ECE gradient (the
    forward is deterministic: same logits in both passes). Returns ([g_s], soft_ece value).
    Costs one extra no-grad forward per sub-batch, only for split micro-batches with --lam-cal > 0."""
    with torch.no_grad():
        outs = []
        for sb in subs:
            with autocast(device, model):
                outs.append(model.flag_logits(sb))
    leaves = [o.detach().to(torch.promote_types(o.dtype, torch.float32)).requires_grad_(True) for o in outs]
    with torch.enable_grad():
        with autocast(device, model):
            cal = calib_term([v for leaf, sb in zip(leaves, subs) for v in question_views(leaf, sb)])
        if not (torch.is_tensor(cal) and cal.requires_grad):     # < 2 questions: 0, no gradient
            return [torch.zeros_like(l) for l in leaves], float(cal)
        grads = torch.autograd.grad(cal, leaves, allow_unused=True)
    return [torch.zeros_like(l) if g is None else g for g, l in zip(grads, leaves)], float(cal)


def micro_backward_split(net, model, tok, recs, sizes, args, ref_logits, scaler, accum_local, dp,
                         last_micro: bool, pack_len=None, device="cpu"):
    """Forward + backward of ONE micro-batch (`recs`, already option-subsampled) as contiguous
    sub-micro-batches of `sizes` records (micro_split), with the gradient of the unsplit micro-batch.

    The unsplit loss is a mean over the micro-batch's Q labelled questions (SFT CE; exact PG's
    -reward and KL) plus, for exact PG, lam_cal x soft ECE over all Q. Sub-batch s with q_s of
    them gets weight q_s / Q on its means (sum_s q_s/Q x mean_s = mean over Q) and the soft-ECE
    gradient from soft_ece_logit_grads. Each loss is then / accum_local and GradScaler-scaled like
    an unsplit micro-batch (the scale is fixed within a step).

    DDP: only the last sub-pass of the rank's last micro-batch runs synced (dp.sync); every other
    sub-pass runs under no_sync, which only accumulates local grads and runs no collective. So each
    rank does exactly one synced forward/backward per step, whatever its number of sub-passes.
    A sub-batch without a labelled question still runs forward/backward (loss logits.sum() x 0),
    so every trainable gets a grad in the synced pass. Returns (stats like the unsplit micro-batch,
    largest sub-batch padded tokens)."""
    parts, i = [], 0
    for s in sizes:
        parts.append(recs[i:i + s])
        i += s
    subs = [collate_train(tok, p, args, pack_len).to(device) for p in parts]
    qs = [len(view_sources(p)) for p in parts]
    Q = sum(qs)
    cal_g, cal = None, None
    if args.algo == "exact" and args.lam_cal > 0:
        cal_g, cal = soft_ece_logit_grads(model, subs, device)
    sft = args.algo == "sft"
    extras = sft and sft_extras_on(args)
    stats = {"ce": 0.0} if sft else {"reward": 0.0, "kl": 0.0}
    if extras:
        stats.update(ce_only=0.0, brier=0.0, cal_sft=0.0, pair=0.0, pairs=0)
    detached = []                           # soft-ECE stat when lam_cal == 0 (no pass 1)
    for s, (sb, q) in enumerate(zip(subs, qs)):
        w = q / Q if Q else 0.0
        ref = ref_logits(sb) if not sft else None           # before the training autocast
        with dp.sync(last_micro and s == len(subs) - 1):
            with autocast(device, model):
                logits = net(sb)
                if q == 0:
                    loss = logits.sum() * 0
                elif sft:
                    parts_out = {} if extras else None
                    ce = sft_loss(logits, sb, parts[s], args, parts_out)
                    loss = ce * w
                    stats["ce"] += w * ce.item()
                    for k_, v_ in (parts_out or {}).items():
                        stats[k_] += v_ if k_ == "pairs" else w * v_
                else:
                    views = list(question_views(logits, sb))
                    refs = list(question_views(ref, sb)) if ref is not None else None
                    terms, kls, rewards = exact_pg_terms(views, refs, args)
                    kl = torch.stack(kls).mean() if kls else torch.zeros((), device=logits.device)
                    loss = (torch.stack(terms).mean() + args.lam_kl * kl) * w
                    if cal_g is not None:
                        loss = loss + args.lam_cal * (logits.to(cal_g[s].dtype) * cal_g[s]).sum()
                    elif cal is None:
                        detached += [(l.detach().float(), t, k) for l, t, k in views]
                    stats["reward"] += w * torch.stack(rewards).mean().item()
                    stats["kl"] += w * kl.item()
            scaler.scale(loss / accum_local).backward()
    if not sft:
        stats["soft_ece"] = cal if cal is not None else float(calib_term(detached))
    return stats, max(sb.input_ids.numel() for sb in subs)


# ---------------------------------------------------------------- token-budget batching

def length_bucket(n: int) -> int:
    """The power-of-two length bucket of a padded length (128 -> 128, 129 -> 256)."""
    return 1 << max(n - 1, 0).bit_length()


def pair_atoms(keys: list) -> list[list[int]]:
    """Record indices grouped so the members of one cf pair (same key, not None) form ONE atom,
    placed at the first member; every other record is an atom of its own. In record order."""
    atoms, at = [], {}
    for i, k in enumerate(keys):
        if k is None:
            atoms.append([i])
        elif k in at:
            atoms[at[k]].append(i)
        else:
            at[k] = len(atoms)
            atoms.append([i])
    return atoms


def budget_plan(seg_lens: list[list[int]], seg_keys: list[list], budget: int,
                pad_mult: int = 8) -> list[list[tuple[int, list[int]]]]:
    """--token-budget: the forward passes of one rank's optimizer step. A pure function of the
    segments' encoded record lengths (seg_lens[s][i]; a segment = one --bs micro-batch of the old
    path) and cf pair keys (seg_keys[s][i], None = not a pair member).

    A segment of n records padded to L (max length rounded up to pad_mult, as prism_collate does)
    with n x L <= budget is WHOLE: whole segments of one length_bucket(L) merge, first-fit over
    decreasing L, while rows x max L <= budget (32x128, 16x256, 8x512 at 4096 and bs 8). A segment
    with n x L > budget SPLITS into the fewest parts of <= budget // L rows, as equal as possible
    (8x1024 -> 4+4, 8x2048 -> 2+2+2+2); the members of a cf pair stay in one part, and a pair or
    record over the budget gets a part of its own.

    Returns passes in a fixed order (by segment, then part): each pass is a list of (segment,
    record indices). A merged pass holds whole segments only; a split segment's parts are
    consecutive passes of their own. Every record of every segment is in exactly one pass."""
    if budget <= 0:
        raise ValueError("budget_plan needs a token budget > 0")
    L = [-(-max(lens) // pad_mult) * pad_mult for lens in seg_lens]
    passes, whole = [], []
    for s, lens in enumerate(seg_lens):
        n, cap = len(lens), max(1, budget // L[s])
        if n <= cap:
            whole.append(s)
            continue
        cap = -(-n // -(-n // cap))           # fewest parts, then as equal as possible
        cur = []
        for a in pair_atoms(seg_keys[s]):
            if cur and len(cur) + len(a) > cap:
                passes.append([(s, cur)])
                cur = []
            cur = cur + a
        passes.append([(s, cur)])
    groups = []                               # [bucket, rows, max L, segments]
    for s in sorted(whole, key=lambda s: (length_bucket(L[s]), -L[s], s)):
        n, bk = len(seg_lens[s]), length_bucket(L[s])
        for g in groups:
            if g[0] == bk and (g[1] + n) * max(g[2], L[s]) <= budget:
                g[1], g[2] = g[1] + n, max(g[2], L[s])
                g[3].append(s)
                break
        else:
            groups.append([bk, n, L[s], [s]])
    passes += [[(s, list(range(len(seg_lens[s])))) for s in sorted(g[3])] for g in groups]
    return sorted(passes, key=lambda p: (p[0][0], p[0][1][0]))


def budget_table(budget: int, bs: int, buckets=(128, 256, 512, 1024, 2048), segs: int = 64) -> dict:
    """{bucket: rows of its largest pass} when every segment of a step is bs records at the bucket
    max (the startup log and the docs table)."""
    out = {}
    for b in buckets:
        plan = budget_plan([[b] * bs] * segs, [[None] * bs] * segs, budget)
        out[b] = max(sum(len(i) for _, i in p) for p in plan)
    return out


def budget_rank_plans(seg_lens, seg_keys, costs, world: int, budget: int, pad_mult: int = 8):
    """Every rank's (segments it runs, its passes in GLOBAL segment indices) for one step: the
    rank share is dp.mine's (jdist.assign over `costs`), so each rank can compute all ranks' plans
    from the same step records without a collective. The caller pads to max(len(passes))."""
    out = []
    for r in range(world):
        mine = jdist.assign(costs, world, r) if world > 1 else list(range(len(seg_lens)))
        plan = budget_plan([seg_lens[k] for k in mine], [seg_keys[k] for k in mine], budget, pad_mult)
        out.append((mine, [[(mine[s], idx) for s, idx in p] for p in plan]))
    return out


def budget_step_plan(tok, records, args, step: int, world: int, rank: int, pad_mult: int = 8):
    """--token-budget: this rank's step. The old cut (step_micro_batches: the same sub-sampling,
    the same --bs segments, the same token-balanced share), planned by budget_rank_plans. Returns
    ({segment: records}, passes, padding passes, (segment, record index) of the padding record =
    this rank's shortest record)."""
    recs = subsample_all(records, args, f"{args.seed}:{step}")
    mbs = [recs[i:i + args.bs] for i in range(0, len(recs), args.bs)]
    return budget_mb_plan(tok, mbs, args.max_state_tokens, args.token_budget, world, rank, pad_mult)


def budget_mb_plan(tok, mbs, max_state_tokens: int, budget: int, world: int, rank: int, pad_mult: int = 8):
    """budget_step_plan from the step's (sub-sampled) segments `mbs`; also bench_trials'."""
    from openjev.packing import request_lengths
    seg_lens = [request_lengths(tok, m, max_state_tokens) for m in mbs]
    seg_keys = [[(parse_cf(r.id) or (None,))[0] for r in m] for m in mbs]
    costs = [jdist.mb_cost(m, max_state_tokens, False) for m in mbs] if world > 1 else [0] * len(mbs)
    plans = budget_rank_plans(seg_lens, seg_keys, costs, world, budget, pad_mult)
    mine, passes = plans[rank]
    n_pad = max(len(p) for _, p in plans) - len(passes)
    pad = min(((k, i) for k in mine for i in range(len(mbs[k]))), key=lambda ki: (seg_lens[ki[0]][ki[1]], ki))
    return {k: mbs[k] for k in mine}, passes, n_pad, pad


def budget_pass_records(segs: dict, passes) -> list[list]:
    """The records of each pass (in pass order), e.g. to collate them ahead (compile pre-pass)."""
    return [[segs[k][i] for k, idx in p for i in idx] for p in passes]


def seg_view(b, lo: int, hi: int):
    """Records lo:hi of a collated batch, for question_views / sft_loss / exact_pg_loss on the
    batch's flat logits (group offsets stay absolute)."""
    from types import SimpleNamespace
    return SimpleNamespace(groups=b.groups[lo:hi], labels=b.labels[lo:hi], schemas=b.schemas[lo:hi])


def split_segment_backward(net, model, parts, args, ref_logits, scaler, accum_local, dp, sync_last: bool,
                           collate, device, want_stats: bool = True):
    """--token-budget: forward + backward of ONE segment run as `parts` (lists of records, one
    pass each), with the gradient of the whole segment's loss / accum_local. Additive terms get the
    WHOLE segment's denominators: CE, Brier, -reward and KL sums / Q (its labelled questions), the
    pair hinge sum / P (its complete pairs; a pair is never cut, budget_plan). The soft ECE (exact
    --lam-cal, SFT --lam-cal-sft) is a statistic of all Q questions: its exact gradient comes from
    soft_ece_logit_grads (GradCache, one extra no-grad forward per part, only when that lam > 0).
    Unlike micro_backward_split, SFT extras are exact here. Returns (stats like the unsplit
    segment, detached segment loss, last batch, largest part padded tokens)."""
    subs = [collate(p) for p in parts]
    qs = [len(view_sources(p)) for p in parts]
    Q = sum(qs)
    sft = args.algo == "sft"
    extras = sft and sft_extras_on(args)
    lam_c = (args.lam_cal_sft if extras else 0.0) if sft else args.lam_cal
    cal_g, cal = None, None
    if lam_c > 0 and Q:
        cal_g, cal = soft_ece_logit_grads(model, subs, device)
    P = sum(cf_pair_count(p) for p in parts) if extras and args.lam_pair else 0
    eps = args.label_smooth_noncall if extras else 0.0
    acc = {"ce_only": 0.0, "brier": 0.0, "pair": 0.0} if sft else {"reward": 0.0, "kl": 0.0}
    detached, total = [], None
    for s, (sb, part) in enumerate(zip(subs, parts)):
        ref = ref_logits(sb) if not sft else None
        with dp.sync(sync_last and s == len(subs) - 1):
            with autocast(device, model):
                logits = net(sb)
                loss = logits.sum() * 0
                if qs[s] and sft:
                    views, ces, d = sft_parts(logits, sb, part, eps)
                    ce = torch.stack(ces).sum() / Q
                    loss = loss + ce
                    if want_stats:
                        acc["ce_only"] += ce.item()
                    if extras and args.lam_emd:
                        em = emd_terms(views)
                        if em:
                            loss = loss + args.lam_emd * torch.stack(em).sum() / Q
                    if extras and args.lam_brier:
                        br = torch.stack(brier_terms(views)).sum() / Q
                        loss = loss + args.lam_brier * br
                        if want_stats:
                            acc["brier"] += br.item()
                    hinges = pair_hinges(d, args.pair_margin) if P else []
                    if hinges:
                        pl = torch.stack(hinges).sum() / P
                        loss = loss + args.lam_pair * pl
                        if want_stats:
                            acc["pair"] += pl.item()
                elif qs[s]:
                    views = list(question_views(logits, sb))
                    refs = list(question_views(ref, sb)) if ref is not None else None
                    terms, kls, rewards = exact_pg_terms(views, refs, args)
                    kl = torch.stack(kls).sum() / Q if kls else torch.zeros((), device=logits.device)
                    loss = loss + torch.stack(terms).sum() / Q + args.lam_kl * kl
                    acc["reward"] += torch.stack(rewards).sum().item() / Q
                    acc["kl"] += kl.item()
                    if cal_g is None:
                        detached += [(l.detach().float(), t, k) for l, t, k in views]
                lin = loss.detach()
                if cal_g is not None:
                    loss = loss + lam_c * (logits.to(cal_g[s].dtype) * cal_g[s]).sum()
            scaler.scale(loss / accum_local).backward()
        total = lin if total is None else total + lin
    if sft:
        if cal is not None:
            total = total + lam_c * cal
        stats = {"ce": float(total)} if want_stats else {}
        if extras and want_stats:          # sft_loss's key order (DDP stats are averaged by position)
            stats.update(ce_only=acc["ce_only"], brier=acc["brier"],
                         cal_sft=float(cal) if cal is not None else 0.0, pair=acc["pair"], pairs=P)
    else:
        if cal is None:
            cal = float(calib_term(detached)) if detached else 0.0
        total = total + args.lam_cal * cal
        stats = {**acc, "soft_ece": float(cal)}
    return stats, total, subs[-1], max(sb.input_ids.numel() for sb in subs)


def budget_backward(net, model, segs: dict, passes, n_pad: int, pad, args, ref_logits, scaler, accum_local,
                    dp, collate, device, want_stats: bool = True):
    """--token-budget: forward + backward of one rank's step (budget_step_plan): n_pad zero-weight
    passes on the `pad` record first (DDP: every rank runs the same number of passes), then the
    passes, the last one synced (dp.sync), every other under no_sync. A merged pass is ONE forward
    of its whole segments; each segment's loss is the old path's (sft_loss / exact_pg_loss on its
    slice of the logits, so its own mean, soft ECE and pair mean), summed, / accum_local. A split
    segment runs split_segment_backward. Returns (stats of the highest segment = the old path's last
    micro-batch, detached sum of the segment losses, last batch, largest pass padded tokens)."""
    for _ in range(n_pad):
        b = collate([segs[pad[0]][pad[1]]])
        with dp.sync(False):
            with autocast(device, model):
                loss = net(b).sum() * 0
            scaler.scale(loss).backward()
    sft = args.algo == "sft"
    seg_stats, total, max_tok, i = {}, None, 0, 0
    while i < len(passes):
        k, idx = passes[i][0]
        if len(passes[i]) == 1 and len(idx) < len(segs[k]):          # a split segment
            j = i
            while j < len(passes) and passes[j][0][0] == k:
                j += 1
            parts = [[segs[k][t] for t in passes[q][0][1]] for q in range(i, j)]
            st, ls, b, tk = split_segment_backward(net, model, parts, args, ref_logits, scaler, accum_local,
                                                   dp, j == len(passes), collate, device, want_stats)
            seg_stats[k], total, max_tok, i = st, ls if total is None else total + ls, max(max_tok, tk), j
            continue
        recs = [r for k_, _ in passes[i] for r in segs[k_]]
        b = collate(recs)
        max_tok = max(max_tok, b.input_ids.numel())
        ref = ref_logits(b) if not sft else None                     # before the training autocast
        with dp.sync(i == len(passes) - 1):
            with autocast(device, model):
                logits = net(b)
                loss, lo = None, 0
                for k_, _ in passes[i]:
                    n = len(segs[k_])
                    v = seg_view(b, lo, lo + n)
                    if sft:
                        extra = {} if sft_extras_on(args) else None
                        l_ = sft_loss(logits, v, segs[k_], args, extra)
                        if want_stats:
                            seg_stats[k_] = {"ce": l_.item(), **(extra or {})}
                    else:
                        l_, seg_stats[k_] = exact_pg_loss(logits, ref, v, args)
                    loss = l_ if loss is None else loss + l_
                    lo += n
            scaler.scale(loss / accum_local).backward()
        total = loss.detach() if total is None else total + loss.detach()
        i += 1
    return seg_stats.get(max(segs), {}), total, b, max_tok


def grpo_sample(logits, batch, args, generator=None):
    """Sample G actions per question with the current (old) policy. generator: seeded per
    (step, micro-batch) by main, so the samples do not depend on the rank."""
    out = []
    for l, t, kind in question_views(logits.detach(), batch):
        logp = l.log_softmax(-1)
        a = torch.multinomial(logp.exp(), args.group, replacement=True, generator=generator)
        r = reward_vector(l.numel(), t, kind, "graded" if args.reward == "graded" else "acc",
                          l.device)[a]
        out.append({"a": a, "old": logp[a], "adv": r - r.mean(), "r": r.mean()})
    return out


def grpo_loss(logits, ref_logits, batch, samples, args):
    views = list(question_views(logits, batch))
    refs = list(question_views(ref_logits, batch))
    terms, kls = [], []
    for (l, _, _), (rl, _, _), s in zip(views, refs, samples):
        logp = l.log_softmax(-1)[s["a"]]
        ratio = (logp - s["old"]).exp()
        pg = -torch.min(ratio * s["adv"], ratio.clamp(1 - args.clip, 1 + args.clip) * s["adv"])
        terms.append(pg.sum() / args.group)              # Dr. GRPO: no std norm, no length norm
        lr = rl.log_softmax(-1)[s["a"]]
        kls.append(((lr - logp).exp() - (lr - logp) - 1).mean())  # k3 estimator
    loss = torch.stack(terms).mean()
    kl = torch.stack(kls).mean()
    cal = calib_term(views)
    return loss + args.lam_kl * kl + args.lam_cal * cal, {
        "reward": torch.stack([s["r"] for s in samples]).mean().item(),
        "kl": kl.item(), "soft_ece": float(cal)}


# ---------------------------------------------------------------- model

def auto_dtype(device: str) -> torch.dtype:
    """--dtype auto: bf16 only where the GPU has native bf16 (compute capability >= 8.0).
    torch.cuda.is_bf16_supported() also counts EMULATED bf16 by default
    (including_emulation=True), so on a T4 (sm75) it picked slow emulated bf16 (OJ-081).
    T4 gets fp16 (+ GradScaler); CPU gets fp32."""
    if device != "cuda":
        return torch.float32
    major, _minor = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16


def build(args, device, base: str | None = None):
    """base: load this backbone instead of the one named in --init's
    prism_config.json (tools/diag_predictions.py --model)."""
    from transformers import AutoTokenizer

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(args.dtype)
    if dtype is None:
        dtype = auto_dtype(device)
    impl = getattr(args, "backend_impl", "hf")
    if impl not in BACKEND_IMPLS:
        raise ValueError(f"backend_impl {impl!r} not in {BACKEND_IMPLS}")
    src = args.init or args.model
    tok = AutoTokenizer.from_pretrained(src)
    base_name = args.model
    if args.init and (Path(args.init) / "prism_config.json").exists():
        base_name = json.loads((Path(args.init) / "prism_config.json").read_text())["base"]
    base_name = base or base_name
    # On CUDA, load bf16 and convert AFTER moving to the GPU: converting on the host
    # turned the mmap-backed weights into ~10 GB of anonymous RAM and Kaggle
    # SIGKILLed the r3 bench right after "after_convert" (host RSS 10.24 GB).
    host_convert = device == "cpu"
    outer = None
    if impl == "unsloth":
        # Unsloth loads the text decoder straight onto this rank's GPU in its own dtypes (fp16
        # weights, fp32 norms on a T4): no host convert, and no convert_inplace below.
        outer, text = unsloth_backbone(base_name, dtype, device)
        census = {"after_backbone": log_dtype_census(text, "after_backbone")}
        model = PrismOpenJev(text, causal=args.causal)
    else:
        model = PrismOpenJev(gemma_text_backbone(base_name, dtype=dtype, convert=host_convert),
                             causal=args.causal)
    add_special_tokens(tok, model)
    log_rss("after_resize")          # mean_resizing holds two fp32 copies of the embedding
    # A tokenizer saved by a checkpoint already holds the template tokens, so
    # add_special_tokens adds nothing and does not resize. Gemma has no spare
    # rows, so make sure every token id has an embedding row.
    rows = model.get_input_embeddings().weight.shape[0]
    if len(tok) > rows:
        model.resize_token_embeddings(-(-len(tok) // 128) * 128)

    quant = getattr(args, "quant", "none")
    if quant != "none":
        # Before the LoRA wrap, so PEFT wraps the bnb layers. Each layer lands quantized on
        # `device`; place() below moves the rest. fp16 compute on the T4 (bnb's sm75 path).
        from openjev.prism import quantize_linears
        quantize_linears(model._text_backbone(), quant, device, compute_dtype=dtype)
        log_rss("after_quantize")

    if args.grad_ckpt and impl == "hf":
        set_grad_ckpt(model, True)

    if args.lora_r > 0 and impl == "unsloth":
        unsloth_lora(outer, model, args)
        if args.init:
            load_lora_weights(model.backbone, Path(args.init))
    elif args.lora_r > 0:
        from peft import LoraConfig, PeftModel, get_peft_model
        if args.init:
            model.backbone = PeftModel.from_pretrained(model.backbone, args.init, is_trainable=True)
        else:
            cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                             target_modules=LORA_TARGETS, bias="none")
            model.backbone = get_peft_model(model.backbone, cfg)
    from openjev.schema import SPECIAL_TOKENS
    model.set_template_ids(tok.convert_tokens_to_ids(SPECIAL_TOKENS))
    if args.init:
        init = Path(args.init)
        model.flag_head.load_state_dict(torch.load(init / "heads.pt", map_location="cpu"))
        if (init / "embeddings.pt").exists():
            rows = torch.load(init / "embeddings.pt", map_location="cpu")
            with torch.no_grad():
                for i, v in rows.items():
                    model.get_input_embeddings().weight[int(i)] = v
        if (init / "template_delta.pt").exists():
            model.template_delta.data.copy_(torch.load(init / "template_delta.pt", map_location="cpu"))
    # Every trainable tensor in fp32: AdamW on fp16 params underflows (eps=1e-8
    # is 0 in fp16) and loses small updates. Frozen weights stay fp16/bf16.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model = place(model, device, args.ple_cpu)
    log_rss("after_place")
    if not host_convert and impl == "hf":
        from openjev.prism import convert_inplace
        convert_inplace(model.backbone, dtype)   # frozen weights only; in place, per tensor
        log_rss("after_device_convert")
    if args.init:
        # A backbone loaded from the checkpoint itself (full fine-tune) holds its PLE table.
        restore_ple_rows(model, Path(args.init), tok, warn=Path(base_name) != Path(args.init))
    if impl == "unsloth":
        census["after_build"] = log_dtype_census(model, "after_build")
        if getattr(args, "unsloth_cast_fp16", False):
            census["cast"] = cast_frozen_bf16_fp16(model)
            census["after_cast"] = log_dtype_census(model, "after_cast", cast=census["cast"])
        model.dtype_census = census          # bench_trials stores it per trial (unsloth_info)
        print(json.dumps({"backend_impl": unsloth_info(model, tok)}), flush=True)
    return model, tok, dtype


# ---------------------------------------------------------------- unsloth backbone (issue #6)

def unsloth_backbone(name: str, dtype, device: str):
    """(outer, text): Unsloth FastModel.from_pretrained(text_only, 16-bit) on this rank's GPU
    (an explicit device_map: under torchrun every rank loads on its own card), and its text
    decoder, which PrismOpenJev wraps like gemma_text_backbone's."""
    import unsloth  # noqa: F401  (patches transformers / peft; train_prism imports it early)
    from unsloth import FastModel
    kw = {"device_map": {"": torch.cuda.current_device()}} if device == "cuda" else {}
    outer, _proc = FastModel.from_pretrained(name, max_seq_length=UNSLOTH_MAX_SEQ, dtype=dtype,
                                             load_in_4bit=False, full_finetuning=False,
                                             text_only=True, **kw)
    log_rss("after_unsloth_load")
    text = getattr(outer, "model", outer)
    if not hasattr(text, "get_input_embeddings") or not hasattr(text, "layers"):
        raise TypeError(f"unsloth: no text decoder in {type(outer).__name__}")
    return outer, text


def unsloth_lora(outer, model, args) -> None:
    """FastModel.get_peft_model on the outer model (LoRA lands inside the text decoder that
    PrismOpenJev holds) at --lora-r / --lora-alpha / LORA_TARGETS, dropout 0, no bias.
    Gradient checkpointing as the spike's faster "HF grad ckpt" run (prism_gc_true, 2.7% faster
    than Unsloth's own): get_peft_model(use_gradient_checkpointing="unsloth"), then the text
    decoder's gradient_checkpointing_disable / _enable (set_grad_ckpt). unsloth_info logs which
    checkpoint function that leaves. A handle to the PeftModel is kept outside the module tree."""
    from unsloth import FastModel
    peft = FastModel.get_peft_model(outer, r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0,
                                    target_modules=list(LORA_TARGETS), bias="none",
                                    use_gradient_checkpointing="unsloth" if args.grad_ckpt else False,
                                    random_state=args.seed)
    if not any(m is model.backbone for m in peft.modules()):
        raise RuntimeError("unsloth get_peft_model replaced the text decoder PrismOpenJev holds")
    object.__setattr__(model, "unsloth_peft", peft)     # not a submodule (state_dict, DDP)
    model.backend_impl = "unsloth"
    inner = peft.get_base_model() if hasattr(peft, "get_base_model") else peft
    if isinstance(getattr(inner, "lm_head", None), torch.nn.Module):
        # Never called (flag head only). It still holds the pre-resize (tied) embedding matrix.
        inner.lm_head = torch.nn.Identity()
    set_grad_ckpt(model, False)
    if args.grad_ckpt:
        set_grad_ckpt(model, True)


def _lora_params(text) -> dict:
    """{hf adapter key: parameter} of the LoRA weights inside a text decoder (adapter
    'default'), keyed as PEFT saves a PeftModel around that decoder (the hf path)."""
    out = {}
    for n, p in text.named_parameters():
        for part in (".lora_A.default.", ".lora_B.default."):
            if part in n:
                out["base_model.model." + n.replace(part, part.replace("default.", ""))] = p
    return out


def save_lora_adapter(model, args, out: Path) -> None:
    """The unsloth path's adapter in the hf layout: adapter_model.safetensors keyed as PEFT
    saves PeftModel(text decoder) and the hf path's LoraConfig, so PeftModel.from_pretrained on
    the hf path (eval_prism.load_prism) and load_lora_weights read it alike."""
    from peft import LoraConfig
    from safetensors.torch import save_file
    params = _lora_params(model.backbone)
    if not params:
        raise RuntimeError("unsloth save: no LoRA weights in the text decoder")
    save_file({k: p.detach().cpu().contiguous() for k, p in params.items()},
              str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                     target_modules=LORA_TARGETS, bias="none")
    cfg.base_model_name_or_path = base_of(args)
    cfg.inference_mode = True             # as PeftModel.save_pretrained writes it
    cfg.save_pretrained(str(out))


def load_lora_weights(text, ckpt: Path) -> None:
    """Copy an hf-layout adapter (hf or unsloth checkpoint) into the LoRA layers of a text
    decoder. Every LoRA weight must be covered and every adapter key used: PEFT only warns on
    a mismatch, which would silently train / evaluate an untrained adapter."""
    from peft.utils import load_peft_weights
    sd = {k: v for k, v in load_peft_weights(str(ckpt), device="cpu").items() if "lora_" in k}
    params = _lora_params(text)
    missing, unused = sorted(set(params) - set(sd)), sorted(set(sd) - set(params))
    if missing or unused:
        raise ValueError(f"{ckpt}: adapter does not match the LoRA layers: missing {missing[:3]} "
                         f"({len(missing)}), unused {unused[:3]} ({len(unused)})")
    with torch.no_grad():
        for k, p in params.items():
            if sd[k].shape != p.shape:
                raise ValueError(f"{ckpt}: {k} shape {tuple(sd[k].shape)} != {tuple(p.shape)}")
            p.copy_(sd[k].to(p.device, p.dtype))


# ---------------------------------------------------------------- dtype census / fp16 cast (Optuna r12)

FP16_MAX = 65504.0


def dtype_census(module: torch.nn.Module, top: int = 20) -> dict:
    """Counts and bytes per dtype@device for the parameters and the buffers of `module` (shared
    tensors once), the number of trainable parameters per dtype, and the `top` largest bf16
    tensors by bytes ([name, bytes, device, requires_grad])."""
    def table(items):
        out: dict = {}
        for _n, t in items:
            e = out.setdefault(f"{str(t.dtype).replace('torch.', '')}@{t.device.type}",
                               {"tensors": 0, "numel": 0, "bytes": 0})
            e["tensors"] += 1
            e["numel"] += t.numel()
            e["bytes"] += t.numel() * t.element_size()
        return out
    params, bufs = list(module.named_parameters()), list(module.named_buffers())
    bf16 = [(n, t) for n, t in params + bufs if t.dtype == torch.bfloat16]
    bf16.sort(key=lambda nt: -nt[1].numel())
    return {"params": table(params), "buffers": table(bufs),
            "trainable_by_dtype": table((n, p) for n, p in params if p.requires_grad),
            "bf16_tensors": len(bf16),
            "top_bf16": [[n, t.numel() * t.element_size(), t.device.type,
                          bool(getattr(t, "requires_grad", False))] for n, t in bf16[:top]]}


def log_dtype_census(module: torch.nn.Module, stage: str, **extra) -> dict:
    c = {"stage": stage, **dtype_census(module), **extra}
    print(json.dumps({"dtype_census": c}), flush=True)
    return c


@torch.no_grad()
def cast_frozen_bf16_fp16(module: torch.nn.Module) -> dict:
    """In place: every frozen (requires_grad False), non-LoRA, floating bf16 parameter and buffer
    -> fp16. fp32 tensors (norms, the trainable LoRA / heads) are not touched. A tensor with a
    value beyond the fp16 range (65504) stays bf16 and is listed in `skipped_out_of_range`."""
    done: dict = {"params": 0, "buffers": 0, "bytes_before": 0, "bytes_after": 0,
                  "names": [], "skipped_out_of_range": []}

    def cast(name, t):
        if float(t.amax()) > FP16_MAX or float(t.amin()) < -FP16_MAX:
            done["skipped_out_of_range"].append(name)
            return None
        done["bytes_before"] += t.numel() * t.element_size()
        h = t.to(torch.float16)
        done["bytes_after"] += h.numel() * h.element_size()
        done["names"].append(name)
        return h
    for n, p in module.named_parameters():
        if p.dtype == torch.bfloat16 and not p.requires_grad and "lora" not in n.lower():
            h = cast(n, p.data)
            if h is not None:
                p.data = h
                done["params"] += 1
    for mn, m in module.named_modules():
        for bn, b in list(m._buffers.items()):
            if b is not None and b.dtype == torch.bfloat16:
                h = cast(f"{mn}.{bn}" if mn else bn, b)
                if h is not None:
                    m._buffers[bn] = h
                    done["buffers"] += 1
    done["names"] = done["names"][:20]
    return done


def unsloth_info(model, tok) -> dict:
    """What the unsloth build produced (logged once; bench_trials stores it per trial)."""
    text = model._text_backbone()
    f = getattr(text, "_gradient_checkpointing_func", None)
    ple = model.get_per_layer_input_embeddings()
    norm = getattr(getattr(text, "norm", None), "weight", None)
    try:
        import unsloth
        ver = getattr(unsloth, "__version__", None)
    except Exception:                    # noqa: BLE001  (diagnostics only)
        ver = None
    return {"impl": "unsloth", "unsloth": ver,
            "lora_modules": sum(1 for n, _ in text.named_modules() if n.endswith("lora_A")),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "grad_ckpt": bool(getattr(text, "is_gradient_checkpointing", False)),
            "gc_func": getattr(f, "__qualname__", None) or (repr(f)[:120] if f is not None else None),
            "embed_dtype": str(model.get_input_embeddings().weight.dtype),
            "norm_dtype": str(norm.dtype) if norm is not None else None,
            "attn_impl": getattr(text.config, "_attn_implementation", None),
            "ple_device": str(ple.weight.device) if ple is not None else None,
            "ple_rows_ok": ple is None or ple.weight.shape[0] >= len(tok),
            "forced_float32": os.environ.get("UNSLOTH_FORCE_FLOAT32"),
            "cast_fp16": bool(getattr(model, "dtype_census", {}).get("cast")),
            "dtype_census": getattr(model, "dtype_census", None)}


def restore_ple_rows(model, init: Path, tok, warn: bool = True) -> None:
    """Gemma 4: the --init build resizes the PLE table again, and the resize fills the
    template rows with its own random init. Paste the rows the checkpoint trained with
    (ple_rows.pt), after place() and the dtype convert so they land bit-exact. A checkpoint
    saved before ple_rows.pt existed gets a warning: its template PLE rows differ from the
    ones it trained with (eval_prism.load_prism replays the seeded build for those)."""
    from openjev.prism import PLE_ROWS, paste_ple_rows, template_ple_rows
    from openjev.schema import SPECIAL_TOKENS
    if (init / PLE_ROWS).exists():
        paste_ple_rows(model, torch.load(init / PLE_ROWS, map_location="cpu"), str(init))
    elif warn and template_ple_rows(model, tok.convert_tokens_to_ids(SPECIAL_TOKENS)) is not None:
        warnings.warn(f"{init} has no {PLE_ROWS} (saved before the PLE persistence fix): the "
                      "template tokens' PLE rows are the resize's random init, NOT the rows "
                      "this checkpoint trained with", stacklevel=2)


def set_grad_ckpt(model, on: bool) -> None:
    """Turn gradient checkpointing on or off on the text decoder. Works before
    and after the LoRA wrap (the PeftModel is unwrapped first)."""
    text = model._text_backbone()
    if on:
        text.gradient_checkpointing_enable()
        if hasattr(text, "enable_input_require_grads"):
            text.enable_input_require_grads()
    elif getattr(text, "is_gradient_checkpointing", False):
        text.gradient_checkpointing_disable()


def make_optimizer(model, args):
    """AdamW with two lr groups: the flag head (--head-lr) and everything else
    that trains (LoRA, template delta) at --lr."""
    head = list(model.flag_head.parameters())
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("flag_head")]
    return torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.head_lr}],
                             weight_decay=0.0)


class FrozenRef:
    """The RL KL reference = the policy as loaded from --init (SFT), frozen. A snapshot of
    every trainable tensor (LoRA, flag head, template delta) is taken at construction: build
    it after build() loads --init and BEFORE a resume restores the RL weights. logits() swaps
    the snapshot in under no_grad, runs the forward in its own autocast block and swaps the
    live tensors back. The autocast cast cache is keyed on the parameter, so it is cleared
    around the swap: a stale fp16 cast of the live weights would otherwise be reused for the
    reference (KL ~ 0 on the T4) or vice versa. Call it outside the training autocast block."""

    def __init__(self, model):
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.snap = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def logits(self, b, device):
        live = [p.data for p in self.params]
        torch.clear_autocast_cache()
        try:
            for p, s in zip(self.params, self.snap):
                p.data = s
            with autocast(device, self.model):
                return self.model.flag_logits(b)
        finally:
            for p, d in zip(self.params, live):
                p.data = d
            torch.clear_autocast_cache()


MAX_GRAD_NORM = 1.0


def optimizer_step(opt, scaler):
    """Unscale, clip to MAX_GRAD_NORM, step, update the scaler, zero the grads. Returns the
    grad norm."""
    scaler.unscale_(opt)
    gnorm = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],
                                           MAX_GRAD_NORM)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    return gnorm


def pick_device(args) -> str:
    return "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"


def place(model, device, ple_cpu: bool):
    """Move to device; optionally keep Gemma's Per-Layer Embedding table on CPU.
    The table (262144 x layers*256: 2.35B params in E2B, 2.82B in E4B) is only
    a lookup, so a CPU copy costs a small per-batch transfer and frees 4.7-5.6 GB."""
    found = None
    if ple_cpu and device != "cpu":
        for name, mod in model.named_modules():
            if name.endswith("embed_tokens_per_layer"):
                parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
                found = (parent, name.rsplit(".", 1)[-1], mod)
                break
    if found is None:
        return model.to(device)
    # Detach the whole module (weight AND buffers such as embed_scale) while
    # the rest moves, so it never touches the GPU and never mixes devices.
    parent, attr, ple = found
    setattr(parent, attr, torch.nn.Identity())
    model.to(device)
    setattr(parent, attr, ple.to("cpu"))
    return model


def save(model, tok, args, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if getattr(model, "unsloth_peft", None) is not None:
        save_lora_adapter(model, args, out)      # unsloth: LoRA inside the text decoder, hf layout
    elif hasattr(model.backbone, "peft_config"):
        # LoRA adapter only. Without save_embedding_layers=False PEFT sees the resized
        # vocab and also stores the whole embedding matrix; embeddings.pt (template rows)
        # and ple_rows.pt carry everything that differs from the base.
        model.backbone.save_pretrained(out, save_embedding_layers=False)
    else:
        model.backbone.save_pretrained(out)      # full fine-tune: the whole backbone
    tok.save_pretrained(out)
    torch.save(model.flag_head.state_dict(), out / "heads.pt")
    from openjev.prism import PLE_ROWS, template_ple_rows
    from openjev.schema import SPECIAL_TOKENS
    ids = tok.convert_tokens_to_ids(SPECIAL_TOKENS)
    w = model.get_input_embeddings().weight
    # clone: a view of a CPU tensor would serialize the whole matrix
    torch.save({str(i): w[i].detach().cpu().clone() for i in ids}, out / "embeddings.pt")
    ple_rows = template_ple_rows(model, ids)
    if ple_rows is not None:      # Gemma 4: the template tokens' own (frozen) PLE rows
        torch.save(ple_rows, out / PLE_ROWS)
    torch.save(model.template_delta.detach().cpu(), out / "template_delta.pt")
    (out / "prism_config.json").write_text(json.dumps(
        {"base": base_of(args), "causal": args.causal, "args": vars(args)}, indent=2))


def base_of(args) -> str:
    """The base model of a run: --model, or the base of the --init checkpoint."""
    return args.model if not args.init else json.loads(
        (Path(args.init) / "prism_config.json").read_text())["base"]


# ---------------------------------------------------------------- eval

@torch.no_grad()
def eval_views(model, tok, chunk, b, args, device) -> list:
    """question_views of one eval chunk (`b` = its collated batch). --max-tokens-per-micro: a chunk
    over N padded tokens runs as micro_split sub-chunks (each collated alone), and their views are
    concatenated in record order. The flag head reads each record's own tokens, so the outputs are
    those of the whole chunk; off (or under N) it is the single forward it always was."""
    sizes = micro_split(len(chunk), b.input_ids.shape[1], getattr(args, "max_tokens_per_micro", 0),
                        rows=b.input_ids.shape[0])
    if len(sizes) == 1:
        with autocast(device, model):
            logits = model.flag_logits(b)
        return list(question_views(logits, b))
    views, i = [], 0
    for n in sizes:
        sb = prism_collate(tok, chunk[i:i + n], args.max_state_tokens).to(device)
        with autocast(device, model):
            logits = model.flag_logits(sb)
        views += list(question_views(logits, sb))
        i += n
    return views


@torch.no_grad()
def evaluate(model, tok, records, args, device):
    model.eval()
    per = {}
    lens = []
    for i in range(0, len(records), args.bs):
        chunk = records[i:i + args.bs]
        b = prism_collate(tok, chunk, args.max_state_tokens).to(device)
        lens += b.attention_mask.sum(-1).tolist()
        views = eval_views(model, tok, chunk, b, args, device)
        srcs = view_sources(chunk)
        assert len(views) == len(srcs), (len(views), len(srcs))
        for (l, t, kind), src in zip(views, srcs):
            per.setdefault(src, []).append((l.softmax(-1).cpu(), t))
    model.train()
    # acc (+ 2 SE), nll, 15-bin ECE and Brier per source and overall (openjev.metrics).
    # per_source stays {source: acc} (TensorBoard, tools/optuna_loop.py); "sources" has the rows.
    from openjev.metrics import source_metrics
    m = source_metrics([(p, t, src) for src, items in per.items() for p, t in items], nd=4)
    o = m["overall"]
    return {"acc": o["acc"], "nll": o["nll"], "ece": o["ece"], "brier": o["brier"],
            "n": o["n"], "acc_se2": o["acc_se2"],
            "per_source": {s: r["acc"] for s, r in m["sources"].items()}, "sources": m["sources"],
            "seq_p95": round(float(np.percentile(lens, 95)), 1) if lens else 0.0,
            "seq_max": int(max(lens)) if lens else 0}


def load_val(pattern: str, eval_max: int, seed: int) -> list:
    """A fixed seeded subset: eval_max split evenly over the files of `pattern`."""
    paths = sorted(glob.glob(pattern))
    val = []
    for p in paths:
        recs = list(read_jsonl(p))
        random.Random(seed).shuffle(recs)
        val += recs[: max(1, eval_max // max(1, len(paths)))]
    return val


def make_writer(args):
    """TensorBoard SummaryWriter, or None if unavailable. Never raises."""
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(args.tb_dir or str(Path(args.save_dir) / "tb"))
    except Exception as e:
        print(f"warning: TensorBoard logging disabled ({type(e).__name__}: {e})", flush=True)
        return None


def autocast(device, model):
    dt = model.get_input_embeddings().weight.dtype
    if device == "cuda" and dt in (torch.float16, torch.bfloat16):
        return torch.autocast("cuda", dtype=dt)
    return torch.autocast("cpu", enabled=False)


# ---------------------------------------------------------------- main

def compile_or_fallback(model, net, tok, records, args, device, dp) -> dict:
    """--torch-compile: compile the decoder layers, then one forward + backward on `records`
    (no optimizer step, grads dropped; no_sync under DDP) so a kernel Inductor cannot build fails
    HERE, not hours into the run. On a compiler error: back to eager on every rank, logged.
    After a good check, dynamo's suppress_errors is set: a later frame that fails to compile
    (a new shape) runs eager instead of ending the run."""
    from openjev import compile as tc
    info = {"mode": args.torch_compile, "fallback": None}
    tc.set_torch_compile(model, args.torch_compile, fail_on_limit=False)
    failed = None
    with tc.Timer() as t:
        try:
            b = prism_collate(tok, records[: args.bs], args.max_state_tokens).to(device)
            with dp.sync(False):
                with autocast(device, model):
                    loss = sft_loss(net(b), b, records[: args.bs], args)
                loss.backward()
            del b, loss
        except Exception as e:
            if not tc.is_compile_error(e):
                raise
            failed = f"{type(e).__name__}: {e}"[:300]
    model.zero_grad(set_to_none=True)
    if dp.world > 1 and dp.any(failed is not None) and failed is None:
        failed = "another rank failed to compile"
    if failed:
        tc.unset_torch_compile(model)
        info.update(mode="off", fallback=failed)
    else:
        import torch._dynamo
        torch._dynamo.config.suppress_errors = True
    info.update(check_s=round(t.s, 1), **(tc.stats() or {}))
    return info


def grpo_generator(device, seed: int, step: int, k: int) -> torch.Generator:
    """GRPO sampling RNG of micro-batch k of `step`: the same on any rank / world size."""
    return torch.Generator(device=device).manual_seed(seed * 1_000_003 + step * 1009 + k)


def main(argv=None):
    args = parse(argv)
    t_start = time.time()                     # --max-minutes clock (model load included)
    save_dir = Path(args.save_dir)
    done_file = save_dir / "DONE.json"
    if args.resume == "auto" and done_file.exists():   # every rank sees it: no collective yet
        print(json.dumps({"resume": "stage already complete", **json.loads(done_file.read_text())}),
              flush=True)
        return
    device = pick_device(args)
    jdist.init(device)
    dp = jdist.DataParallel(device, args.sync_mode, args.sync_every)
    if dp.local_sgd and args.resume != "off":
        raise SystemExit("--resume needs --sync-mode ddp: local_sgd keeps per-rank optimizer state, "
                         "which a rank-0 checkpoint does not hold")
    if args.grad_accum % dp.world:
        raise SystemExit(f"--grad-accum {args.grad_accum} (global micro-batches per step) "
                         f"must divide by the {dp.world} ranks")
    main_rank = dp.rank == 0

    def load():
        # The same seed on every rank: equal LoRA A, flag head and new embedding rows.
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        return build(args, device)
    # one rank at a time (host RAM peak); unsloth: all at once (its loader is collective)
    model, tok, dtype = jdist.staggered(load, together=args.backend_impl == "unsloth")
    model.train()
    net = dp.attach(model)    # training forward; eval, sampling, KL ref and save use `model`
    accum_local = args.grad_accum // dp.world
    if dp.world > 1 and main_rank:
        print(json.dumps({"dist": {"world": dp.world, "sync_mode": args.sync_mode,
                                   "sync_every": args.sync_every if dp.local_sgd else None,
                                   "global_batch": args.bs * args.grad_accum,
                                   "accum_per_rank": accum_local}}), flush=True)

    train_paths = sorted(glob.glob(args.train))
    if not train_paths:
        raise SystemExit(f"no train files match {args.train}")
    # The same seeded stream on every rank; step_micro_batches keeps this rank's share.
    mixture = train_stream(tok, train_paths, args)
    val = load_val(args.val, args.eval_max, args.seed)
    if args.torch_compile != "off":
        info = compile_or_fallback(model, net, tok, val, args, device, dp)
        if main_rank:
            print(json.dumps({"torch_compile": info}), flush=True)

    opt = make_optimizer(model, args)
    warm = max(1, int(args.warmup * args.steps))
    floor = args.lr_floor
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(warm, args.steps, floor))
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))
    use_ref = args.algo != "sft" and args.lam_kl > 0 or args.algo == "grpo"
    # Snapshot BEFORE the resume load below: the reference stays the --init (SFT) policy.
    frozen_ref = FrozenRef(model) if use_ref and args.init and args.lora_r > 0 else None

    def ref_logits(b):
        """Reference logits; call outside the training autocast block (FrozenRef)."""
        if not use_ref:
            return None
        if frozen_ref is not None:
            return frozen_ref.logits(b, device)
        with torch.no_grad(), autocast(device, model):
            # unsloth: the PeftModel is outside the module tree; its disable_adapter turns off
            # the LoRA layers inside the text decoder all the same.
            peft = getattr(model, "unsloth_peft", None) or model.backbone
            if hasattr(peft, "disable_adapter"):
                with peft.disable_adapter():
                    return model.flag_logits(b)
            return model.flag_logits(b)  # full fine-tune: KL vs self (no-op), use LoRA instead

    stage = rs.stage_of(args.algo)
    cfg = rs.config_of(args, train_paths)
    start, best = 0, float("inf")
    if args.resume != "off":
        # Every rank loads the same checkpoint (in place: DDP and AdamW keep their references).
        path = rs.find_latest(save_dir / "resume") if args.resume == "auto" else Path(args.resume)
        if path is not None:
            r = rs.load(path, model=model, opt=opt, sched=sched, scaler=scaler, mixture=mixture,
                        device=device, cfg=cfg, ignore_config=args.resume_ignore_config)
            if r["stage"] != stage:
                raise SystemExit(f"resume: checkpoint stage {r['stage']} != {stage} ({path})")
            start, best = r["step"], r["best"]
            dp.steps = start
            if main_rank:
                print(json.dumps({"resumed": str(path), "step": start, "best": best,
                                  "notes": r["notes"]}), flush=True)
        elif main_rank:
            print(json.dumps({"resume": "no checkpoint, fresh start", "dir": str(save_dir)}), flush=True)
        jdist.barrier()

    def checkpoint(step_done):
        """Collective: every rank calls it; rank 0 writes, the others wait."""
        dp.average()
        if main_rank:
            p = rs.save(save_dir, step=step_done, stage=stage, model=model, opt=opt, sched=sched,
                        scaler=scaler, mixture=mixture, best=best, cfg=cfg, device=device,
                        dtype=dtype, keep=args.keep_resume)
            print(json.dumps({"checkpoint": str(p), "step": step_done,
                              "min": round((time.time() - t_start) / 60, 1)}), flush=True)
        jdist.barrier()

    if args.token_budget and main_rank:
        print(json.dumps({"token_budget": {"budget": args.token_budget, "bs": args.bs,
                                           "rows_per_pass": budget_table(args.token_budget, args.bs)}}), flush=True)
    tb = make_writer(args) if main_rank else None

    def tb_log(fn):
        if tb is None:
            return
        try:
            fn()
        except Exception as e:
            print(f"warning: TensorBoard logging failed ({type(e).__name__}: {e})", flush=True)

    log = save_dir / "log.jsonl"
    step_log = save_dir / "train_log.jsonl"   # one row per optimizer step (rank 0's stats)
    if main_rank:
        log.parent.mkdir(parents=True, exist_ok=True)
    t0, bad, stop_reason = time.time(), 0, None
    step = start - 1
    prefetch = PrefetchLoader(tok, mixture, args, start, dp, device) if args.loader == "prefetch" else None
    if args.eval_first and start == 0 and main_rank:
        m = evaluate(model, tok, val, args, device)
        print(json.dumps({"step": 0, "val": m}), flush=True)
        with open(log, "a") as f:
            f.write(json.dumps({"step": 0, **m}) + "\n")
    jdist.barrier()
    for step in range(start, args.steps):
        stats = {}
        t_step, n_sub, max_sub = time.time(), 0, 0   # --max-tokens-per-micro: sub-passes this step (rank)
        if args.token_budget:                  # same records and gradient, other forward passes
            segs, passes, n_pad, pad = budget_step_plan(tok, mixture.take(args.bs * args.grad_accum), args,
                                                        step, dp.world, dp.rank)
            mine = list(segs.items())
            stats, _, b, max_sub = budget_backward(
                net, model, segs, passes, n_pad, pad, args, ref_logits, scaler, accum_local, dp,
                lambda rs: collate_train(tok, rs, args).to(device), device)
            n_sub = len(passes) + n_pad
        else:
            mine = step_micro_batches(mixture.take(args.bs * args.grad_accum), args, step, dp)
        pack_len = getattr(mixture, "pack_len", None)   # length curriculum: per-step stage row
        for j, (k, recs) in enumerate(mine if not args.token_budget else []):   # budget: done above
            last_micro = j == len(mine) - 1
            if prefetch is not None:
                b = prefetch.next(step, k)
            else:
                b = collate_train(tok, recs, args, pack_len).to(device)
            if args.algo == "grpo":
                with autocast(device, model):
                    with torch.no_grad():
                        samples = grpo_sample(model.flag_logits(b), b, args,
                                              grpo_generator(device, args.seed, step, k))
                ref = ref_logits(b)
                for e in range(args.ppo_epochs):
                    with dp.sync(last_micro and e == args.ppo_epochs - 1):
                        with autocast(device, model):
                            loss, stats = grpo_loss(net(b), ref, b, samples, args)
                        scaler.scale(loss / (accum_local * args.ppo_epochs)).backward()
                continue
            if args.max_tokens_per_micro:
                sizes = micro_split(len(recs), b.input_ids.shape[1], args.max_tokens_per_micro,
                                    rows=b.input_ids.shape[0])
                if args.pair_group == "on" and len(sizes) > 1:
                    sizes = pair_aware_sizes(recs, sizes)
                n_sub += len(sizes)
                if len(sizes) > 1:
                    stats, sub_tokens = micro_backward_split(
                        net, model, tok, recs, sizes, args, ref_logits, scaler, accum_local, dp,
                        last_micro, pack_len, device)
                    max_sub = max(max_sub, sub_tokens)
                    continue
                max_sub = max(max_sub, b.input_ids.numel())   # unsplit: the old code below
            ref = ref_logits(b) if args.algo != "sft" else None   # before the training autocast
            with dp.sync(last_micro):
                with autocast(device, model):
                    logits = net(b)
                    if args.algo == "sft":
                        extra = {} if sft_extras_on(args) else None
                        loss = sft_loss(logits, b, recs, args, extra)
                        stats = {"ce": loss.item(), **(extra or {})}
                    else:
                        loss, stats = exact_pg_loss(logits, ref, b, args)
                scaler.scale(loss / accum_local).backward()
        gnorm = optimizer_step(opt, scaler)
        sched.step()
        dp.after_step()                        # local_sgd: average every --sync-every steps

        last = stats.get("ce", stats.get("reward", 0.0))
        if dp.world > 1:                       # every rank takes the same exit decision
            last = dp.mean([last])[0]
        split_log = {}
        if args.token_budget:                  # equal on every rank (padding passes): no collective
            split_log = {"passes": n_sub, "pad_passes": n_pad, "micro_batches": args.grad_accum,
                         "max_pass_tokens": max_sub,
                         "samples_per_s": round(args.bs * args.grad_accum / max(time.time() - t_step, 1e-9), 3)}
        if args.max_tokens_per_micro:          # every rank (collective under DDP)
            n_all = int(round(dp.sum([n_sub])[0])) if dp.world > 1 else n_sub
            split_log = {"sub_passes": n_all, "micro_batches": args.grad_accum,
                         "samples_per_s": round(args.bs * args.grad_accum / max(time.time() - t_step, 1e-9), 3)}
        bad = bad + 1 if not math.isfinite(last) else 0
        if bad >= 20:
            raise SystemExit(f"loss not finite for 20 steps (step {step}): {stats}. "
                             "Likely fp16 overflow; try --dtype fp32 or a bf16 GPU.")
        if main_rank:
            with open(step_log, "a") as f:
                f.write(json.dumps({"step": step, "t": round(time.time() - t_start, 2),
                                    "seq_len": int(b.input_ids.shape[1]), "grad_norm": float(gnorm),
                                    "scale": scaler.get_scale() if scaler.is_enabled() else None,
                                    **{k: float(v) for k, v in stats.items()}, **split_log}) + "\n")
        if args.mem_probe and device == "cuda":
            print(json.dumps({"mem_probe": {"rank": dp.rank, "step": step,
                              "seq_len": int(b.input_ids.shape[1]), "t": round(time.time() - t_start, 1),
                              "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                              "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                              **({"sub_passes": n_sub, "micro_batches": len(mine), "max_sub_tokens": max_sub,
                                  "max_tokens_per_micro": args.max_tokens_per_micro}
                                 if args.max_tokens_per_micro else {}),
                              **({"passes": n_sub, "max_pass_tokens": max_sub, "token_budget": args.token_budget}
                                 if args.token_budget else {})}}),
                  flush=True)
        if step % 10 == 0:
            if dp.world > 1 and stats:         # mean over the ranks (collective: every rank)
                stats = dict(zip(stats, dp.mean(list(stats.values()))))
            cur = {"stage": mixture.stages[mixture.stage]} if hasattr(mixture, "stage") else {}
            if main_rank:
                print(json.dumps({"step": step, "sec": round(time.time() - t0), **stats, **cur}), flush=True)

            def _log_train():
                for k, v in stats.items():
                    tb.add_scalar(f"train/{k}", v, step)
                for name, g in zip(("lr_body", "lr_head"), opt.param_groups):
                    tb.add_scalar(f"train/{name}", g["lr"], step)
                tb.add_scalar("train/grad_norm", float(gnorm), step)
                if device == "cuda":
                    tb.add_scalar("sys/peak_mem_gb", torch.cuda.max_memory_allocated() / 2**30, step)
                tb.add_scalar("data/seq_len", b.input_ids.shape[1], step)
            tb_log(_log_train)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            dp.average()                       # local_sgd: eval / save the averaged weights
            if main_rank:
                m = evaluate(model, tok, val, args, device)
                print(json.dumps({"step": step + 1, "val": m}), flush=True)
                with open(log, "a") as f:
                    f.write(json.dumps({"step": step + 1, **m}) + "\n")

                def _log_val():
                    for k in ("acc", "nll", "ece"):
                        tb.add_scalar(f"val/{k}", m[k], step + 1)
                    for src, v in m["per_source"].items():
                        tb.add_scalar(f"val_source/{src}", v, step + 1)
                    tb.flush()
                tb_log(_log_val)
                if m["nll"] < best:
                    best = m["nll"]
                    save(model, tok, args, Path(args.save_dir) / "best")
                if args.save_evals:
                    save(model, tok, args, Path(args.save_dir) / "evals" / f"step_{step + 1:04d}")
            jdist.barrier()                    # the other ranks wait for rank 0's eval / save
        # Session control: step budget (tests), time budget, periodic resume checkpoints.
        if step + 1 < args.steps:
            if args.session_steps and step + 1 - start >= args.session_steps:
                stop_reason = "session_steps"
            elif args.max_minutes and dp.any(main_rank and time.time() - t_start >= args.max_minutes * 60):
                stop_reason = "max_minutes"    # rank 0's clock decides for every rank (collective)
            if stop_reason:
                break
            if args.save_every and (step + 1) % args.save_every == 0:
                checkpoint(step + 1)
    if prefetch is not None:
        prefetch.close()                       # drops the batches prefetched past the stop
    end = step + 1
    if end > start:
        checkpoint(end)
    if main_rank:
        save(model, tok, args, save_dir / "last")
        if stop_reason:
            print(json.dumps({"stopped": stop_reason, "step": end, "of": args.steps,
                              "resume": f"--resume auto --save-dir {save_dir}"}), flush=True)
        else:
            done_file.write_text(json.dumps({"stage": stage, "step": end, "best": best,
                                             "time": time.time()}))
            print(json.dumps({"done": stage, "step": end, "best": best}), flush=True)
        if args.torch_compile != "off":
            from openjev import compile as tc
            print(json.dumps({"torch_compile_end": tc.stats()}), flush=True)
    tb_log(lambda: tb.close())
    jdist.cleanup()


if __name__ == "__main__":
    main()
