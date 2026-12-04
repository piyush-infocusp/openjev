"""Dataset v2 build helpers (converters/v2/common.py) and train_prism --source-weights."""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "converters" / "v2"))

import common  # noqa: E402
import train_prism as tp  # noqa: E402


def rec(crit, ans):
    return {"id": "r", "source": "s", "domain": "d", "state": "x",
            "questions": {"q": {"type": "choice", "instructions": "", "criteria": dict(crit)}},
            "answers": {"q": ans}}


def test_style_variants():
    assert common.style("card_arrival", "title") == "Card Arrival"
    assert common.style("Card Arrival", "snake") == "card_arrival"
    assert common.style("card_arrival", "sentence") == "Card arrival"
    assert common.style("activate_my_card", "sentence") == "Activate my card"


def test_restyle_maps_answer_and_refuses_collisions():
    r = rec({"card_arrival": "", "lost_card": ""}, "lost_card")
    assert common.restyle_choice(r, "q", "title")
    assert r["answers"]["q"] == "Lost Card" and list(r["questions"]["q"]["criteria"]) == ["Card Arrival", "Lost Card"]
    common.check(r)
    r = rec({"Lost card": "", "lost_card": ""}, "lost_card")          # both -> lost_card
    assert not common.restyle_choice(r, "q", "snake")
    assert r["answers"]["q"] == "lost_card" and len(r["questions"]["q"]["criteria"]) == 2


def test_shuffle_keeps_labels_and_score_order():
    r = rec({f"o{i}": "" for i in range(8)}, "o3")
    r["questions"]["s"] = {"type": "score", "instructions": "", "criteria": ["low", "mid", "high"]}
    r["answers"]["s"] = 2
    common.shuffle_choices(r, random.Random(1))
    assert set(r["questions"]["q"]["criteria"]) == {f"o{i}" for i in range(8)}
    assert r["questions"]["s"]["criteria"] == ["low", "mid", "high"]
    common.check(r)


def test_check_rejects_bad_label():
    with pytest.raises(Exception):
        common.check(rec({"a": "", "b": ""}, "c"))


def test_near_dup_index():
    base = "The quick brown fox jumps over the lazy dog near the river bank at dawn, " * 3
    idx = common.NearDup([base, "something entirely different about tax forms and invoices"])
    assert idx.is_dup(base.upper()) == "exact"                        # normalized text
    assert idx.is_dup(base + " Extra words.") == "near"
    assert idx.is_dup("A completely unrelated sentence about chess openings and poker.") is None


def test_split_train_val_is_seeded_and_disjoint():
    recs = [{"id": i} for i in range(100)]
    a, b = common.split_train_val(recs, 0.1, "k")
    a2, b2 = common.split_train_val(recs, 0.1, "k")
    assert a == a2 and b == b2 and len(b) == 10 and not {r["id"] for r in a} & {r["id"] for r in b}


def test_source_weights(tmp_path):
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"weights": {"decisionbench.train": 0.25, "ours_banking77": 0.75}}))
    paths = [str(tmp_path / "decisionbench.train.jsonl"), str(tmp_path / "ours_banking77.train.jsonl")]
    assert tp.load_source_weights(str(w), paths) == {"decisionbench.train": 0.25, "ours_banking77.train": 0.75}
    assert tp.load_source_weights("", paths) is None
    with pytest.raises(SystemExit):
        tp.load_source_weights(str(w), paths + [str(tmp_path / "other.train.jsonl")])


def test_source_weights_flag_parses():
    a = tp.parse(["--source-weights", "x.json"])
    assert a.source_weights == "x.json"


def test_sft_run_with_source_weights(tmp_path, tok):
    """2-step SFT on two train files sampled by a --source-weights file (tiny Gemma 4)."""
    import subprocess

    import torch
    from transformers import Gemma4TextConfig, Gemma4TextModel
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=16, sliding_window=16, vocab_size_per_layer_input=len(tok),
                           hidden_size_per_layer_input=4, num_kv_shared_layers=0,
                           pad_token_id=tok.pad_token_id or 0,
                           layer_types=["sliding_attention", "full_attention"])
    base = tmp_path / "base"
    Gemma4TextModel(cfg).save_pretrained(base)
    tok.save_pretrained(base)
    rows = [rec({"a": "first", "b": ""}, "a" if i % 2 else "b") | {"id": f"r{i}"} for i in range(8)]
    d = tmp_path / "data"
    d.mkdir()
    for name in ("one", "two"):
        (d / f"{name}.train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "x.val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "weights.json").write_text(json.dumps({"weights": {"one": 0.9, "two.train": 0.1}}))
    r = subprocess.run([sys.executable, str(ROOT / "train_prism.py"), "--model", str(base), "--cpu",
                        "--train", str(d / "*.train.jsonl"), "--val", str(d / "*.val.jsonl"),
                        "--source-weights", str(d / "weights.json"), "--bs", "2", "--grad-accum", "1",
                        "--steps", "2", "--eval-every", "2", "--eval-max", "4", "--max-state-tokens", "32",
                        "--algo", "sft", "--save-dir", str(tmp_path / "sft")],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
