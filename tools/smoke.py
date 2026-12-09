"""CPU-only smoke run of the real pipeline: tiny random Gemma 4 text model -> train_prism.py (10 steps, 32 rows)
-> eval.py (16 rows) -> prints acc. No credentials, no GPU, a couple of minutes.

    ./reproduce.sh smoke            (or: .venv/bin/python -I tools/smoke.py [--out build/smoke])

train_prism.py loads a Gemma 4 text decoder, so the model is a random tiny Gemma 4 built here. Only its tokenizer comes
from the public tiny test model trl-internal-testing/tiny-Qwen3ForCausalLM (same as tests/conftest.py), the one network
fetch of this script (cached by Hugging Face after the first run). Rows: 32 train / 16 val / 16 test taken from
data/*.{train,val,test}.jsonl when data-v1 is built, else from tests/fixtures/*.jsonl (tracked in git). A random
model trained 10 steps is not expected to be accurate: the point is that every stage runs and prints a number.
"""
import argparse
import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOK_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def take(paths, n):
    """n rows round-robin over the files (first rows only, so a 100 MB file is not read whole)."""
    handles = [open(p) for p in paths]
    rows, live = [], list(handles)
    while len(rows) < n and live:
        for h in list(live):
            line = h.readline()
            if not line:
                live.remove(h)
            elif line.strip() and len(rows) < n:
                rows.append(line.rstrip("\n"))
    for h in handles:
        h.close()
    return rows


def write(path, rows):
    path.write_text("\n".join(rows) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "smoke")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--fixtures", action="store_true", help="use tests/fixtures even when data/ is built")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    split = {k: sorted(glob.glob(str(ROOT / "data" / f"*.{k}.jsonl"))) for k in ("train", "val", "test")}
    if all(split.values()) and not a.fixtures:
        src = "data/*.jsonl"
        train, val, test = take(split["train"], 32), take(split["val"], 16), take(split["test"], 16)
    else:
        src = "tests/fixtures/*.jsonl (data/ not built)"
        fx = sorted(glob.glob(str(ROOT / "tests" / "fixtures" / "*.jsonl")))
        train, val = take(fx, 32), take(fx, 16)
        test = val
    write(out / "train.jsonl", train)
    write(out / "val.jsonl", val)
    write(out / "test.jsonl", test)
    print(f"smoke: rows from {src}: train {len(train)}, val {len(val)}, test {len(test)}", flush=True)

    import torch
    from transformers import AutoTokenizer, Gemma4TextConfig, Gemma4TextModel
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TOK_MODEL)
    cfg = Gemma4TextConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=16,
                           vocab_size_per_layer_input=len(tok), hidden_size_per_layer_input=4, num_kv_shared_layers=0,
                           pad_token_id=tok.pad_token_id or 0, layer_types=["sliding_attention", "full_attention"])
    base = out / "base"
    Gemma4TextModel(cfg).save_pretrained(base)
    tok.save_pretrained(base)

    py = sys.executable
    train_cmd = [py, str(ROOT / "train_prism.py"), "--model", str(base), "--cpu", "--train", str(out / "train.jsonl"),
                 "--val", str(out / "val.jsonl"), "--bs", "4", "--grad-accum", "1", "--steps", str(a.steps),
                 "--eval-every", str(a.steps), "--eval-max", "16", "--max-state-tokens", "64",
                 "--save-dir", str(out / "ckpt")]
    print("smoke: train_prism.py,", a.steps, "steps", flush=True)
    subprocess.run(train_cmd, check=True, cwd=ROOT)
    eval_cmd = [py, str(ROOT / "eval.py"), "--ckpt", str(out / "ckpt" / "best"), "--test", str(out / "test.jsonl"),
                "--out", str(out / "eval"), "--cpu", "--max", "16", "--bs", "4"]
    print("smoke: eval.py, 16 rows", flush=True)
    subprocess.run(eval_cmd, check=True, cwd=ROOT)

    res = json.loads((out / "eval" / "eval.json").read_text())["raw"]
    print("smoke: per-type results (random tiny model, untrained: accuracy is not meaningful)")
    for k, v in res.items():
        if k in ("all", "noul", "choice", "score") and "acc" in v:
            print(f"smoke:   {k:<10} n={v['n']:<3} acc={v['acc']:.3f}")
    print(f"smoke: OK, artifacts in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
