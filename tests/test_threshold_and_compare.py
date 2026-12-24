import sys
from pathlib import Path

import pytest

from namerec.export.threshold import at_threshold, by_visibility, choose, rows_for

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def R(conf, prec):
    return {"confidence": conf, "precision": prec, "f1": prec, "em": float(prec == 1)}


ROWS = [R(-0.1, 1.0), R(-0.2, 0.5), R(-0.5, 0.5), R(-1.0, 0.0), R(-2.0, 0.0)]


def test_choose_takes_highest_coverage_that_meets_target():
    assert choose(ROWS, 0.5, 0.2) == (-1.0, True)     # (1 + .5 + .5 + 0) / 4 = 0.5
    assert choose(ROWS, 0.6, 0.2) == (-0.5, True)     # 2 / 3
    assert at_threshold(ROWS, -1.0)["coverage"] == 0.8


def test_choose_falls_back_when_target_is_out_of_reach():
    t, met = choose(ROWS, 0.9, 0.4)                   # 1 row would reach 1.0 but is under min coverage
    assert (t, met) == (-0.2, False)


def test_rounding_never_drops_the_candidate_itself():
    rows = [R(-0.12345, 1.0), R(-0.9, 0.0)]
    t, _ = choose(rows, 1.0, 0.1)
    assert at_threshold(rows, t)["n_renamed"] == 1


def test_empty_prediction_is_never_renamed():
    rows = rows_for([{"id": "a", "name": "x", "pseudocode": "", "tokens": ["x"]}], {"a": {"pred": "", "confidence": -0.1}})
    assert at_threshold(rows, -5.0)["n_renamed"] == 0


def test_visibility_split_separates_copied_names():
    recs = [{"id": "a", "name": "buf_grow", "pseudocode": '__assert_fail("p",..., "buf_grow");', "tokens": ["buf", "grow"]},
            {"id": "b", "name": "buf_free", "pseudocode": "free(p);", "tokens": ["buf", "free"]}]
    preds = {"a": {"pred": "buf_grow", "confidence": -0.1}, "b": {"pred": "list_init", "confidence": -0.2}}
    v = by_visibility(rows_for(recs, preds), -0.5)
    assert (v["name_visible"]["n"], v["name_visible"]["precision"]) == (1, 1.0)
    assert (v["name_not_visible"]["n"], v["name_not_visible"]["precision"]) == (1, 0.0)


def test_compare_pairs_by_id_and_project_ci():
    from compare_large import compare, project_bootstrap_ci

    recs = [{"id": str(i), "tokens": ["a"], "project": "pq"[i % 2], "compiler": "gcc", "opt": "O0"} for i in range(10)]
    good, bad = ({str(i): {"pred": p} for i in range(10)} for p in ("a", "b"))
    c = compare(recs, good, bad)
    assert c["large_minus_mvp"]["overall"]["f1"]["diff"] == 1.0
    assert c["by_project_f1"]["p"] == {"n": 5, "large_full": 1.0, "mvp_full": 0.0}
    lo, hi = project_bootstrap_ci([1.0] * 5 + [0.0] * 5, ["p"] * 5 + ["q"] * 5)
    assert (lo, hi) == pytest.approx((0.0, 1.0))
