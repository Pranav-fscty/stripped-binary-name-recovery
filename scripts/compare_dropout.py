"""String-dropout run (large_dropout) next to large_full on unseen projects, from stored predictions.

Unseen projects = the large test set without the projects in the MVP run's train or val split (the same
subset as large_vs_mvp.json's large_test_unseen). For raw and string-masked test functions: scores of both
models with 95% CIs (function bootstrap), and the paired difference dropout - large_full with a function CI
and a project CI (whole projects resampled), overall and per compiler x optimisation level.

Applies the pre-registered rule (DECISIONS #82): adopt large_dropout if unseen masked F1 improves by
>= 2 points with the project CI excluding 0 AND unseen raw F1 drops by <= 2 points.

Run: python scripts/compare_dropout.py   (after evaluating models/large_dropout/adapter on large_test)

Any other model's stored predictions can be put next to large_full the same way, with its own rule:
  python scripts/compare_dropout.py --new-name kaggle_1p5b_large --new-preds results/kaggle_1p5b_large \
      --diff-key 1p5b_minus_full --min-masked-gain 0.03 --rule-ref "DECISIONS #84" \
      --out results/kaggle_1p5b_large/vs_large_full.json        (= make compare-1p5b)
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from agent_a_eval_adapter import KINDS, N_BOOT, SEED, load_preds, pred_tokens, score_with_ci  # noqa: E402
from compare_large import project_bootstrap_ci  # noqa: E402

from namerec.config import Paths, load_config, read_json, read_jsonl, write_json  # noqa: E402
from namerec.metrics import paired_bootstrap_diff, per_function  # noqa: E402

MIN_MASKED_GAIN, MAX_RAW_DROP = 0.02, 0.02
NEW, DIFF = "large_dropout", "dropout_minus_full"


def diff_block(fa: list[float], fb: list[float], ea: list[float], eb: list[float], projects: list[str]) -> dict:
    out = {}
    for key, x, y in (("f1", fa, fb), ("exact_match", ea, eb)):
        d = paired_bootstrap_diff(x, y, N_BOOT, SEED)
        d["ci95_projects"] = project_bootstrap_ci([u - v for u, v in zip(x, y)], projects)
        out[key] = d
    return out


def compare(recs: list[dict], new: dict[str, dict], old: dict[str, dict], new_name: str = NEW,
            diff_key: str = DIFF) -> dict:
    a, b = ([pred_tokens(p[r["id"]]) for r in recs] for p in (new, old))
    (f_a, e_a), (f_b, e_b) = per_function(recs, a), per_function(recs, b)
    groups: dict[str, list[int]] = {"overall": list(range(len(recs)))}
    by_project: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        groups.setdefault(f"{r['compiler']}-{r['opt']}", []).append(i)
        by_project[r["project"]].append(i)
    pick = lambda v, ix: [v[i] for i in ix]  # noqa: E731
    diffs = {k: diff_block(pick(f_a, ix), pick(f_b, ix), pick(e_a, ix), pick(e_b, ix),
                           [recs[i]["project"] for i in ix]) for k, ix in groups.items()}
    mean = lambda v, ix: round(sum(v[i] for i in ix) / len(ix), 6)  # noqa: E731
    scores = {}
    for name, preds, f, e in ((new_name, a, f_a, e_a), ("large_full", b, f_b, e_b)):
        sc = score_with_ci(recs, preds)
        for k, ix in groups.items():
            block = sc["overall"] if k == "overall" else sc["by_variant"][k]
            projs = [recs[i]["project"] for i in ix]
            block["ci95_projects"] = {"f1": project_bootstrap_ci(pick(f, ix), projs),
                                      "exact_match": project_bootstrap_ci(pick(e, ix), projs)}
        scores[name] = sc
    mask_rate = lambda preds: round(sum("masked" in t for t in preds) / len(preds), 6)  # noqa: E731
    return {"n": len(recs), "n_projects": len(by_project), **scores,
            "share_predicting_mask_token": {new_name: mask_rate(a), "large_full": mask_rate(b)},
            diff_key: {"overall": diffs.pop("overall"), "by_variant": dict(sorted(diffs.items()))},
            "by_project_f1": {p: {"n": len(ix), new_name: mean(f_a, ix), "large_full": mean(f_b, ix)}
                              for p, ix in sorted(by_project.items())}}


def apply_rule(res: dict, new_name: str = NEW, diff_key: str = DIFF, min_gain: float = MIN_MASKED_GAIN,
               max_drop: float = MAX_RAW_DROP, ref: str = "DECISIONS #82") -> dict:
    m = res["masked"][diff_key]["overall"]["f1"]
    r = res["raw"][diff_key]["overall"]["f1"]
    masked_ok = m["diff"] >= min_gain and m["ci95_projects"][0] > 0
    raw_ok = r["diff"] >= -max_drop
    return {"rule": f"adopt {new_name} if unseen masked F1 diff >= +{min_gain:.2f} with the project-bootstrap 95% CI "
                    f"excluding 0 AND unseen raw F1 diff >= -{max_drop:.2f} ({ref})",
            "masked_f1_diff": m["diff"], "masked_f1_ci95_projects": m["ci95_projects"],
            "raw_f1_diff": r["diff"], "raw_f1_ci95_projects": r["ci95_projects"],
            "masked_condition_passed": masked_ok, "raw_condition_passed": raw_ok,
            "passed": masked_ok and raw_ok}


def rel(p: Path) -> str:
    p = p.resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--large-config", default=str(ROOT / "configs/large_full.yaml"))
    ap.add_argument("--mvp-config", default=str(ROOT / "configs/mvp_full.yaml"))
    ap.add_argument("--new-preds", "--dropout-preds", dest="new_preds", type=Path,
                    default=ROOT / "results/large_dropout/large_test", help="predictions_{raw,masked}.jsonl dir")
    ap.add_argument("--new-name", default=NEW, help="key of the compared model in the output")
    ap.add_argument("--diff-key", default=DIFF, help="key of the difference block in the output")
    ap.add_argument("--min-masked-gain", type=float, default=MIN_MASKED_GAIN)
    ap.add_argument("--max-raw-drop", type=float, default=MAX_RAW_DROP)
    ap.add_argument("--rule-ref", default="DECISIONS #82")
    ap.add_argument("--full-preds", type=Path, default=ROOT / "results/large_full/large_test")
    ap.add_argument("--out", type=Path, default=ROOT / "results/large_dropout/dropout_vs_full.json")
    a = ap.parse_args()
    seen_split = read_json(Paths(load_config(a.mvp_config)).split_file)
    seen = set(seen_split["train"]) | set(seen_split["val"])
    dataset = Paths(load_config(a.large_config)).dataset
    res: dict[str, dict] = {}
    excluded: set[str] = set()
    for kind, fname in KINDS:
        recs = read_jsonl(dataset / fname)
        excluded = {r["project"] for r in recs} & seen
        res[kind] = compare([r for r in recs if r["project"] not in seen],
                            load_preds(a.new_preds, kind), load_preds(a.full_preds, kind), a.new_name, a.diff_key)
    rule = apply_rule(res, a.new_name, a.diff_key, a.min_masked_gain, a.max_raw_drop, a.rule_ref)
    write_json(a.out, {
        "definition": "subtoken F1 / exact match, mean over functions, unseen projects of the large test set; "
                      "ci95 = function bootstrap, ci95_projects = project bootstrap",
        "bootstrap": {"resamples": N_BOOT, "seed": SEED}, "excluded_from_unseen": sorted(excluded),
        "predictions": {a.new_name: rel(a.new_preds), "large_full": rel(a.full_preds)},
        "decision_rule": rule, "large_test_unseen": res})
    for kind, c in res.items():
        d = c[a.diff_key]["overall"]["f1"]
        print(f"{kind:6} n={c['n']} {a.new_name} F1 {c[a.new_name]['overall']['f1']:.4f}  full F1 "
              f"{c['large_full']['overall']['f1']:.4f}  diff {d['diff']:+.4f} {d['ci95']} "
              f"projects {d['ci95_projects']}")
    print("rule passed:", rule["passed"], rule)


if __name__ == "__main__":
    main()
