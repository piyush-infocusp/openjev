"""Optuna r12: train_prism.dtype_census and cast_frozen_bf16_fp16 (CPU, tiny module, no unsloth)."""
import pytest
import torch
from torch import nn

import train_prism as tp


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False).to(torch.bfloat16).requires_grad_(False)   # frozen bf16: cast
        self.norm = nn.LayerNorm(4)                                                        # fp32: stays
        self.lora_A = nn.Parameter(torch.zeros(2, 4, dtype=torch.bfloat16))                # trainable lora: stays
        self.frozen_lora = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16), requires_grad=False)  # by name: stays
        self.big = nn.Parameter(torch.full((2,), 1e6, dtype=torch.bfloat16), requires_grad=False)   # > fp16 max: stays
        self.register_buffer("scale", torch.ones(3, dtype=torch.bfloat16))                 # bf16 buffer: cast
        self.register_buffer("pos", torch.arange(3))                                       # int buffer: stays
        self.register_buffer("inv_freq", torch.ones(3))                                    # fp32 buffer: stays


def test_census_counts_and_top():
    m = Tiny()
    c = tp.dtype_census(m, top=2)
    assert c["params"]["bfloat16@cpu"] == {"tensors": 4, "numel": 16 + 8 + 2 + 2, "bytes": 2 * 28}
    assert c["params"]["float32@cpu"]["tensors"] == 2       # LayerNorm weight + bias
    assert c["buffers"]["bfloat16@cpu"]["tensors"] == 1 and c["buffers"]["int64@cpu"]["tensors"] == 1
    assert c["trainable_by_dtype"]["bfloat16@cpu"]["tensors"] == 1       # lora_A
    assert c["bf16_tensors"] == 5
    assert [t[0] for t in c["top_bf16"]] == ["proj.weight", "lora_A"]    # by size, top 2
    assert c["top_bf16"][0][1] == 32 and c["top_bf16"][0][3] is False


def test_cast_only_frozen_nonlora_bf16():
    m = Tiny()
    before = {n: t.dtype for n, t in list(m.named_parameters()) + list(m.named_buffers())}
    r = tp.cast_frozen_bf16_fp16(m)
    after = {n: t.dtype for n, t in list(m.named_parameters()) + list(m.named_buffers())}
    changed = {n for n in before if before[n] != after[n]}
    assert changed == {"proj.weight", "scale"}
    assert after["proj.weight"] == after["scale"] == torch.float16
    assert after["norm.weight"] == torch.float32 and after["inv_freq"] == torch.float32
    assert after["lora_A"] == torch.bfloat16 and after["frozen_lora"] == torch.bfloat16
    assert after["pos"] == torch.int64
    assert r["params"] == 1 and r["buffers"] == 1 and r["skipped_out_of_range"] == ["big"]
    assert after["big"] == torch.bfloat16 and r["bytes_before"] == r["bytes_after"]
    assert tp.dtype_census(m)["bf16_tensors"] == 3          # lora_A, frozen_lora, big


def test_cast_keeps_values():
    m = Tiny()
    w = m.proj.weight.detach().clone()
    tp.cast_frozen_bf16_fp16(m)
    assert torch.equal(m.proj.weight.float(), w.float())    # fp16 holds every normal bf16 value here
    assert not m.proj.weight.requires_grad


def test_flag_default_off_and_needs_unsloth():
    base = ["--model", "x", "--train", "y"]
    assert tp.parse(base).unsloth_cast_fp16 is False
    assert tp.parse(base + ["--backend-impl", "unsloth", "--unsloth-cast-fp16"]).unsloth_cast_fp16 is True
    with pytest.raises(SystemExit):
        tp.parse(base + ["--unsloth-cast-fp16"])
