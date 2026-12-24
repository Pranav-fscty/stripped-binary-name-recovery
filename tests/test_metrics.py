import pytest

from namerec.metrics import aggregate, exact_match, score, subtoken_prf


def test_perfect():
    assert subtoken_prf(["get", "item"], ["get", "item"]) == (1.0, 1.0, 1.0)
    assert exact_match(["get", "item"], ["get", "item"])


def test_partial():
    p, r, f = subtoken_prf(["get", "value"], ["get", "item", "count"])
    assert p == pytest.approx(0.5)
    assert r == pytest.approx(1 / 3)
    assert f == pytest.approx(2 * 0.5 * (1 / 3) / (0.5 + 1 / 3))


def test_disjoint_and_empty():
    assert subtoken_prf(["a"], ["b"]) == (0.0, 0.0, 0.0)
    assert subtoken_prf([], ["b"]) == (0.0, 0.0, 0.0)
    assert not exact_match([], [])


def test_set_based_ignores_order_and_repeats_but_exact_does_not():
    assert subtoken_prf(["item", "get", "get"], ["get", "item"]) == (1.0, 1.0, 1.0)
    assert not exact_match(["item", "get"], ["get", "item"])


def test_aggregate_macro_average():
    out = aggregate([(["a", "b"], ["a", "b"]), (["a"], ["b"]), (["a", "c"], ["a"])])
    assert out["n"] == 3
    assert out["exact_match"] == pytest.approx(1 / 3, abs=1e-6)
    assert out["precision"] == pytest.approx((1 + 0 + 0.5) / 3, abs=1e-6)
    assert out["recall"] == pytest.approx((1 + 0 + 1) / 3, abs=1e-6)
    assert out["f1"] == pytest.approx((1 + 0 + 2 / 3) / 3, abs=1e-6)


def test_aggregate_empty():
    assert aggregate([])["n"] == 0


def test_score_groups_by_variant():
    recs = [
        {"tokens": ["a"], "compiler": "gcc", "opt": "O0"},
        {"tokens": ["b"], "compiler": "gcc", "opt": "O0"},
        {"tokens": ["c"], "compiler": "clang", "opt": "O2"},
    ]
    out = score(recs, [["a"], ["x"], ["c"]])
    assert out["overall"]["exact_match"] == pytest.approx(2 / 3, abs=1e-6)
    assert out["by_variant"]["gcc-O0"]["exact_match"] == 0.5
    assert out["by_variant"]["clang-O2"]["exact_match"] == 1.0
    assert list(out["by_variant"]) == ["clang-O2", "gcc-O0"]


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    from namerec.metrics import bootstrap_ci

    vals = [0.0] * 50 + [1.0] * 50
    lo, hi = bootstrap_ci(vals, n_boot=500, seed=3)
    assert lo < 0.5 < hi
    assert 0.3 < lo and hi < 0.7
    assert bootstrap_ci(vals, n_boot=500, seed=3) == [lo, hi]
    assert bootstrap_ci([0.4] * 10) == [0.4, 0.4]
    assert bootstrap_ci([]) == [0.0, 0.0]


def test_paired_bootstrap_diff():
    from namerec.metrics import paired_bootstrap_diff

    out = paired_bootstrap_diff([1.0, 1.0, 0.5, 0.5], [0.0, 0.5, 0.5, 0.0])
    assert out["diff"] == pytest.approx(0.5)
    lo, hi = out["ci95"]
    assert lo <= 0.5 <= hi and lo >= 0.0


def test_score_reports_ci():
    recs = [{"tokens": ["a"], "compiler": "gcc", "opt": "O0"}, {"tokens": ["b"], "compiler": "gcc", "opt": "O0"}]
    o = score(recs, [["a"], ["c"]])["overall"]
    lo, hi = o["f1_ci95"]
    assert lo <= o["f1"] <= hi
    assert len(o["exact_match_ci95"]) == 2
