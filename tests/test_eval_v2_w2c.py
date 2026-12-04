"""tools/eval_v2.py When2Call per-row dump and next_action confusion matrix (by label name)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import eval_v2  # noqa: E402


def _rec(order, gold):
    return {"questions": {"next_action": {"type": "choice", "instructions": "",
                                          "criteria": {k: "" for k in order}}},
            "answers": {"next_action": gold}}


def test_rows_and_confusion_by_label_not_position():
    a = ["call_tool", "ask_for_missing_info", "cannot_answer", "answer_directly"]
    b = ["cannot_answer", "answer_directly", "call_tool", "ask_for_missing_info"]
    recs = {"r1": _rec(a, "call_tool"), "r2": _rec(b, "call_tool"), "r3": _rec(b, "ask_for_missing_info"),
            "r4": _rec(a, "cannot_answer")}
    items = {"r1": {"logits": [0.0, 2.0, 0.0, 0.0], "target": 0},      # pred ask
             "r2": {"logits": [0.0, 0.0, 3.0, 0.0], "target": 2},      # pred call (index 2 in b)
             "r3": {"logits": [0.0, 0.0, 3.0, 0.0], "target": 3}}      # pred call; r4 unscored
    rows = eval_v2.w2c_rows(items, recs)
    assert [r["id"] for r in rows] == ["r1", "r2", "r3", "r4"]
    assert rows[1]["labels"] == b and rows[1]["logits"] == [0.0, 0.0, 3.0, 0.0] and rows[1]["target"] == 2
    assert rows[3]["logits"] is None and rows[3]["target"] is None
    for r in rows[:3]:
        assert r["labels"][r["target"]] == recs[r["id"]]["answers"]["next_action"]
    conf = eval_v2.w2c_confusion(items, recs)
    assert conf == {"ask_for_missing_info": {"call_tool": 1},
                    "call_tool": {"ask_for_missing_info": 1, "call_tool": 1},
                    "cannot_answer": {"<unscored>": 1}}
