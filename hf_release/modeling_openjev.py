"""OpenJev: Jev-format decisions from one forward pass of a Gemma 4 text decoder.

Self-contained remote code for

    from transformers import AutoModel
    m = AutoModel.from_pretrained("psar/openjev-gemma4-e2b-prism", trust_remote_code=True)
    m.ask({"state": "...", "questions": {"next_action": {"type": "choice",
           "instructions": "...", "criteria": {"a": "...", "b": "..."}}}})

Depends only on torch and transformers (>= 5.5, Gemma 4). Copied (not imported) from the
OpenJev repo: openjev/schema.py (request format, encode), openjev/prism.py (layout, mask)
and openjev/model.py (answers). The weights are standalone: the LoRA adapter is merged into
the Gemma 4 weights, and the template tokens' input embeddings, Per-Layer Embedding rows,
template delta and flag head are stored next to them in model.safetensors.

Request (Jev format):
    {"state": "...", "questions": {"<name>": {"type": "noul"|"choice"|"score",
                                              "instructions": "...", "criteria": ...}}}
Answer (Jev format), one object per question:
    noul   {"type": "noul", "noul": p_true}
    choice {"type": "choice", "choice": best, "probabilities": {...}, "confidence": c}
    score  {"type": "score", "score": E[level], "legend": {...}, "probabilities": {...},
            "confidence": c}

Prism attention: the state and question block is read in both directions, each option
sees that block and itself (never the other options), all options of a question start at
the same position, and each option's <|flag|> also sees the sibling flags. So the answer
does not depend on the order of the options (permutation-equivariant).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gemma4.modeling_gemma4 import Gemma4PreTrainedModel, Gemma4TextModel

from .configuration_openjev import OpenJevConfig

# ---------------------------------------------------------------- schema (openjev/schema.py)

CTX, CTX_END = "<|ctx|>", "<|/ctx|>"
Q, Q_END = "<|q|>", "<|/q|>"
INSTR, OPT, FLAG = "<|instr|>", "<|opt|>", "<|flag|>"
SPECIAL_TOKENS = [CTX, CTX_END, Q, Q_END, INSTR, OPT, FLAG]
MAX_OPTIONS = 255


@dataclass
class Noul:
    name: str
    instructions: str = ""
    criteria: dict | None = None
    type = "noul"

    @property
    def labels(self) -> list[str]:
        c = self.criteria or {}
        return [f"true: {c['true']}" if c.get("true") else "true",
                f"false: {c['false']}" if c.get("false") else "false"]


@dataclass
class Choice:
    name: str
    criteria: dict
    instructions: str = ""
    type = "choice"

    def __post_init__(self):
        if not isinstance(self.criteria, dict) or not 2 <= len(self.criteria) <= MAX_OPTIONS:
            raise ValueError(f"choice '{self.name}' needs a criteria object with 2..{MAX_OPTIONS} options")

    @property
    def options(self) -> list[str]:
        return list(self.criteria)

    @property
    def labels(self) -> list[str]:
        return [f"{k}: {v}" if v else k for k, v in self.criteria.items()]


@dataclass
class Score:
    name: str
    criteria: list
    instructions: str = ""
    type = "score"

    def __post_init__(self):
        if len(self.criteria) < 2:
            raise ValueError(f"score '{self.name}' needs at least two levels")

    @property
    def levels(self) -> list[str]:
        return list(self.criteria)

    @property
    def labels(self) -> list[str]:
        return [f"{i}: {lv}" for i, lv in enumerate(self.criteria)]


def parse_questions(d: dict) -> list:
    """The `questions` object of a request -> question objects, in request order."""
    if not isinstance(d, dict) or not d:
        raise ValueError("a request needs a non-empty `questions` object")
    qs = []
    for name, q in d.items():
        kind, instr, crit = q["type"], q.get("instructions", "") or "", q.get("criteria")
        if kind == "noul":
            qs.append(Noul(name, instr, crit))
        elif kind == "choice":
            qs.append(Choice(name, crit, instr))
        elif kind == "score":
            qs.append(Score(name, list(crit), instr))
        else:
            raise ValueError(f"unknown question type {kind!r}")
    return qs


def encode(tokenizer, state: str, questions: list, max_state_tokens: int = 2048):
    """(input_ids, readouts): the token template, built piece by piece so that the flag
    positions are exact. readouts: one {"type", "name", "flags": [pos, ...]} per question."""
    ids: list[int] = []

    def special(tok: str) -> int:
        ids.append(tokenizer.convert_tokens_to_ids(tok))
        return len(ids) - 1

    def text(s: str, limit: int | None = None) -> None:
        t = tokenizer(s, add_special_tokens=False)["input_ids"]
        ids.extend(t[:limit] if limit else t)

    special(CTX); text(state, max_state_tokens); special(CTX_END)
    readouts = []
    for q in questions:
        special(Q); text(q.name)
        special(INSTR); text(q.instructions or "")
        flags = []
        for label in q.labels:
            special(OPT); text(label); flags.append(special(FLAG))
        special(Q_END)
        readouts.append({"type": q.type, "name": q.name, "flags": flags})
    return ids, readouts


# ---------------------------------------------------------------- Prism layout and mask (openjev/prism.py)

SHARED = 0  # segment id of the shared (bidirectional) block


def layout(ids: list[int], readouts: list[dict], opt_id: int):
    """Segment, question, is-flag and position ids for one encoded request."""
    T = len(ids)
    seg = [SHARED] * T
    qix = [-1] * T
    flag = [False] * T
    spans = []
    for qi, q in enumerate(readouts):
        for f in q["flags"]:
            s = f
            while ids[s] != opt_id:
                s -= 1
            spans.append((qi, s, f))
    for n, (qi, s, f) in enumerate(spans, start=1):
        for t in range(s, f + 1):
            seg[t], qix[t] = n, qi
        flag[f] = True
    # Shared tokens count up. All options of one question restart at the position after
    # the shared prefix; the next shared token continues after the longest option.
    pos = [0] * T
    starts = {}
    p, t = 0, 0
    while t < T:
        if seg[t] == SHARED:
            pos[t] = p
            p += 1
            t += 1
            continue
        qi = qix[t]
        base = starts.setdefault(qi, p)
        longest = 0
        while t < T and seg[t] != SHARED and qix[t] == qi:
            s0, k = t, seg[t]
            while t < T and seg[t] == k:
                pos[t] = base + (t - s0)
                t += 1
            longest = max(longest, t - s0)
        p = base + longest
    return seg, qix, flag, pos


def prism_mask(segment, question, is_flag, position_ids, window=None, doc=None):
    """(B, 1, T, T) bool mask, True = may attend."""
    sq, sk = segment[:, :, None], segment[:, None, :]
    qq, qk = question[:, :, None], question[:, None, :]
    real_k = sk >= 0
    m = (sk == SHARED)
    m = m & (sq != SHARED) | (sq == SHARED) & (sk == SHARED)   # shared sees only shared
    m = m | ((sq == sk) & (sq > 0))                            # an option sees itself
    m = m | (is_flag[:, :, None] & is_flag[:, None, :] & (qq == qk) & (qk >= 0))  # sibling flags
    m = m & real_k
    if doc is not None:
        m = m & (doc[:, :, None] == doc[:, None, :])
    if window is not None:
        d = (position_ids[:, :, None] - position_ids[:, None, :]).abs()
        m = m & (d < window)
    eye = torch.eye(segment.shape[1], dtype=torch.bool, device=segment.device)
    m = m | eye[None]                                          # pad rows: no empty row
    return m[:, None]


def to_additive(mask: torch.Tensor, dtype) -> torch.Tensor:
    out = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
    return out.masked_fill(~mask, torch.finfo(dtype).min)


def collate(tokenizer, encoded: list, pad_to_multiple_of: int = 8) -> dict:
    """Right-padded batch of encoded requests (one request per row)."""
    opt_id = tokenizer.convert_tokens_to_ids(OPT)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    n = max(len(ids) for ids, _ in encoded)
    if pad_to_multiple_of:
        n = -(-n // pad_to_multiple_of) * pad_to_multiple_of
    B = len(encoded)
    input_ids = torch.full((B, n), pad_id, dtype=torch.long)
    pos = torch.zeros((B, n), dtype=torch.long)
    seg = torch.full((B, n), -1, dtype=torch.long)
    qix = torch.full((B, n), -1, dtype=torch.long)
    isf = torch.zeros((B, n), dtype=torch.bool)
    doc = torch.full((B, n), -1, dtype=torch.long)
    rows, cols, sizes = [], [], []
    for r, (ids, readouts) in enumerate(encoded):
        L = len(ids)
        s, q, f, p = layout(ids, readouts, opt_id)
        input_ids[r, :L] = torch.tensor(ids)
        seg[r, :L], qix[r, :L] = torch.tensor(s), torch.tensor(q)
        isf[r, :L], pos[r, :L] = torch.tensor(f), torch.tensor(p)
        doc[r, :L] = 0
        last = max(p)
        pos[r, L:] = torch.arange(last + 1, last + 1 + n - L)
        for rq in readouts:
            rows += [r] * len(rq["flags"])
            cols += rq["flags"]
            sizes.append(len(rq["flags"]))
    flag_index = torch.tensor(list(zip(rows, cols)), dtype=torch.long).reshape(-1, 2)
    return {"input_ids": input_ids, "position_ids": pos, "segment": seg, "question": qix,
            "is_flag": isf, "doc": doc, "flag_index": flag_index, "sizes": sizes}


# ---------------------------------------------------------------- answers (openjev/model.py)

def confidence(p: torch.Tensor) -> float:
    """Jev's confidence: (n * p_max - 1) / (n - 1)."""
    n = p.numel()
    return ((n * p.max() - 1) / (n - 1)).item()


def answer(logits: torch.Tensor, question) -> dict:
    p = torch.softmax(logits.float(), -1)
    if question.type == "noul":
        return {"type": "noul", "noul": p[0].item()}
    if question.type == "choice":
        probs = dict(zip(question.options, p.tolist()))
        return {"type": "choice", "choice": max(probs, key=probs.get),
                "probabilities": probs, "confidence": confidence(p)}
    levels = torch.arange(len(question.levels), device=p.device, dtype=p.dtype)
    return {"type": "score", "score": (p * levels).sum().item(),
            "legend": {str(i): lv for i, lv in enumerate(question.levels)},
            "probabilities": {str(i): v for i, v in enumerate(p.tolist())},
            "confidence": confidence(p)}


# ---------------------------------------------------------------- model

class OpenJevTemplate(nn.Module):
    """What the template tokens need beyond the base Gemma 4 tables (all fp32):
    embed (n, H): their input-embedding rows (before Gemma's embed scale),
    delta (n, H): the trained template delta, added after the scale,
    ple   (n, L * P): their Per-Layer-Embedding rows (before the PLE scale)."""

    def __init__(self, n: int, hidden: int, ple_dim: int):
        super().__init__()
        self.embed = nn.Parameter(torch.zeros(n, hidden))
        self.delta = nn.Parameter(torch.zeros(n, hidden))
        self.ple = nn.Parameter(torch.zeros(n, ple_dim)) if ple_dim else None


class OpenJevForDecision(Gemma4PreTrainedModel):
    """Gemma 4 text decoder with the Prism mask + one flag head. `ask()` answers Jev requests."""

    config_class = OpenJevConfig
    config: OpenJevConfig
    base_model_prefix = "model"
    input_modalities = ("text",)
    _no_split_modules = ["Gemma4TextDecoderLayer"]
    _keep_in_fp32_modules = ["flag_head", "template"]
    _tied_weights_keys = {}

    def __init__(self, config: OpenJevConfig):
        super().__init__(config)
        if config.attention != "prism":
            raise ValueError(f"attention {config.attention!r}: only 'prism' is supported")
        self.model = Gemma4TextModel(config)
        n = len(config.template_token_ids or SPECIAL_TOKENS)
        ple_dim = (config.num_hidden_layers * config.hidden_size_per_layer_input
                   if config.hidden_size_per_layer_input else 0)
        self.template = OpenJevTemplate(n, config.hidden_size, ple_dim)
        self.flag_head = nn.Linear(config.hidden_size, 1)  # one true/false logit per <|flag|>
        self.tokenizer = None
        self.post_init()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        """Also loads the tokenizer from the same repo and revision, so `ask()` needs nothing else."""
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        if isinstance(model, tuple):          # output_loading_info=True
            model[0].tokenizer = cls._load_tokenizer(pretrained_model_name_or_path, kwargs)
        else:
            model.tokenizer = cls._load_tokenizer(pretrained_model_name_or_path, kwargs)
        return model

    @staticmethod
    def _load_tokenizer(name, kwargs):
        from transformers import AutoTokenizer
        keep = ("revision", "token", "cache_dir", "local_files_only", "subfolder", "force_download",
                "proxies")
        kw = {k: kwargs[k] for k in keep if k in kwargs}
        # AutoTokenizer also reads config.json, whose auto_map points at this code: running
        # this method means the caller already trusted it, so do not prompt a second time.
        return AutoTokenizer.from_pretrained(name, trust_remote_code=True, **kw)

    # ------------------------------------------------------------ forward

    def _template_ids(self, device) -> torch.Tensor:
        return torch.tensor(self.config.template_token_ids, dtype=torch.long, device=device)

    def _embed_scale(self, device, dtype) -> torch.Tensor:
        """sqrt(hidden_size), rounded to config.embed_scale_dtype as during training. Computed
        here, not read from the embed_tokens buffer, so it never depends on the load path."""
        s = torch.tensor(self.config.hidden_size ** 0.5, dtype=torch.float32)
        if self.config.embed_scale_dtype:
            s = s.to(getattr(torch, self.config.embed_scale_dtype)).float()
        return s.to(device, dtype)

    def embed(self, ids: torch.Tensor):
        """(inputs_embeds, per_layer_inputs) for ids. Base tokens read the Gemma 4 tables;
        template tokens read the `template` rows. Same math as the training model:
        embed_tokens(id) * sqrt(H) (bf16-rounded) + delta, and PLE row * sqrt(P)."""
        text = self.model
        emb = text.embed_tokens
        dt = emb.weight.dtype
        pad = self.config.pad_token_id or 0
        match = ids[..., None] == self._template_ids(ids.device)          # (B, T, n)
        is_t = match.any(-1)
        k = match.to(torch.long).argmax(-1)
        base_ids = torch.where(is_t | (ids >= emb.weight.shape[0]), torch.full_like(ids, pad), ids)
        scale = self._embed_scale(ids.device, dt)
        e = F.embedding(base_ids, emb.weight, emb.padding_idx) * scale
        t_e = self.template.embed.to(dt)[k] * scale
        e = torch.where(is_t[..., None], t_e, e)
        delta = torch.where(is_t[..., None], self.template.delta[k], torch.zeros((), device=ids.device))
        e = e + delta.to(dt)
        ple = None
        if self.config.hidden_size_per_layer_input:
            table = text.embed_tokens_per_layer
            tdt = table.weight.dtype
            p_ids = torch.where(is_t | (ids >= table.weight.shape[0]), torch.full_like(ids, pad), ids)
            p = table(p_ids.to(table.weight.device)).to(ids.device)
            t_p = self.template.ple.to(ids.device, tdt)[k] * table.embed_scale.to(ids.device, tdt)
            p = torch.where(is_t[..., None], t_p, p)
            ple = p.reshape(*ids.shape, self.config.num_hidden_layers,
                            self.config.hidden_size_per_layer_input).to(dt)
        return e, ple

    def forward(self, input_ids, position_ids, segment, question, is_flag, flag_index, doc=None,
                **kwargs) -> torch.Tensor:
        """(F,) flag logits, one per <|flag|> listed in flag_index (row, column)."""
        e, ple = self.embed(input_ids)
        dt = e.dtype
        full = prism_mask(segment, question, is_flag, position_ids, doc=doc)
        slide = prism_mask(segment, question, is_flag, position_ids,
                           window=getattr(self.config, "sliding_window", None), doc=doc)
        masks = {"full_attention": to_additive(full, dt), "sliding_attention": to_additive(slide, dt)}
        hs = self.model(inputs_embeds=e, per_layer_inputs=ple, attention_mask=masks,
                        position_ids=position_ids, use_cache=False).last_hidden_state.float()
        h = hs[flag_index[:, 0], flag_index[:, 1]]
        return F.linear(h, self.flag_head.weight.float(), self.flag_head.bias.float()).squeeze(-1)

    # ------------------------------------------------------------ Jev API

    @torch.no_grad()
    def flag_logits(self, requests: list, tokenizer=None, batch_size: int = 8) -> list:
        """Per request, per question: the flag logits (a 1-D float tensor, option order)."""
        tok = tokenizer or self.tokenizer
        if tok is None:
            raise ValueError("no tokenizer: pass tokenizer=AutoTokenizer.from_pretrained(<this repo>)")
        mst = self.config.max_state_tokens
        enc = []
        for r in requests:
            qs = parse_questions(r["questions"])
            enc.append((qs, encode(tok, r.get("state", "") or "", qs, mst)))
        dev = self.model.embed_tokens.weight.device
        out = [None] * len(requests)
        order = sorted(range(len(enc)), key=lambda i: -len(enc[i][1][0]))   # similar lengths together
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            b = collate(tok, [enc[i][1] for i in idx])
            sizes = b.pop("sizes")
            logits = self(**{k: v.to(dev) for k, v in b.items()}).float().cpu()
            pos = 0
            for i in idx:
                per_q = []
                for _ in enc[i][0]:
                    n = sizes.pop(0)
                    per_q.append(logits[pos:pos + n])
                    pos += n
                out[i] = per_q
        return out

    @torch.no_grad()
    def ask(self, request, tokenizer=None, batch_size: int = 8):
        """Answer one Jev request (dict) or a list of them. Returns the `answers` object
        ({question name: answer}) or a list of them, in the Jev answer format."""
        single = isinstance(request, dict)
        reqs = [request] if single else list(request)
        was_training = self.training
        self.eval()
        try:
            logits = self.flag_logits(reqs, tokenizer, batch_size)
        finally:
            self.train(was_training)
        res = []
        for r, per_q in zip(reqs, logits):
            qs = parse_questions(r["questions"])
            res.append({q.name: answer(l, q) for q, l in zip(qs, per_q)})
        return res[0] if single else res


__all__ = ["OpenJevForDecision", "OpenJevConfig"]
