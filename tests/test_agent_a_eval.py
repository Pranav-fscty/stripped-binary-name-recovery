import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "agent_a_eval_adapter", Path(__file__).resolve().parents[1] / "scripts" / "agent_a_eval_adapter.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def rec(tokens, compiler="gcc", opt="O0"):
    return {"tokens": tokens, "compiler": compiler, "opt": opt}


def test_score_with_ci_overall_and_per_variant():
    recs = [rec(["get", "item"]), rec(["free"]), rec(["parse"], "clang", "O2"), rec(["init"], "clang", "O2")]
    preds = [["get", "item"], ["alloc"], ["parse"], ["init", "x"]]
    out = ev.score_with_ci(recs, preds)
    o = out["overall"]
    assert o["n"] == 4
    assert o["exact_match"] == pytest.approx(0.5)
    for m in ("exact_match", "precision", "recall", "f1"):
        lo, hi = o["ci95"][m]
        assert lo <= o[m] <= hi
    assert set(out["by_variant"]) == {"gcc-O0", "clang-O2"}
    assert out["by_variant"]["gcc-O0"]["n"] == 2
    assert out["by_variant"]["clang-O2"]["exact_match"] == pytest.approx(0.5)


def test_pred_tokens_roundtrip():
    assert ev.pred_tokens({"pred": "sha256_init"}) == ["sha256", "init"]
    assert ev.pred_tokens({"pred": ""}) == []
