"""Large-corpus run next to the MVP full run, from stored predictions (no model is loaded).

Test sets:
  mvp_test           the 815 MVP test functions
  large_test         the full large test set
  large_test_unseen  large_test without the projects that were in the MVP run's own train or val split:
                     on those projects the MVP model is not being tested on unseen code
Each has raw and string-masked scores with 95% CIs (function bootstrap), overall and per compiler x
optimisation level, and the paired difference large - mvp. Functions of one project resemble each other, so
the overall difference also gets a CI that resamples whole projects; that one speaks to new projects.

Run: python scripts/compare_large.py   (after `make eval-large`)
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from agent_a_eval_adapter import KINDS, N_BOOT, SEED, load_preds, pred_tokens, score_with_ci  # noqa: E402

from namerec.config import Paths, load_config, read_json, read_jsonl, write_json  # noqa: E402
from namerec.metrics import paired_bootstrap_diff, per_function  # noqa: E402


def project_bootstrap_ci(diffs: list[float], projects: list[str], n_boot: int = N_BOOT, seed: int = SEED) -> list[float]:
    """95% percentile CI of the mean difference when whole projects are resampled with replacement."""
    import numpy as np

    by: dict[str, list[float]] = defaultdict(list)
    for d, p in zip(diffs, projects):
        by[p].append(d)
    sums = np.array([sum(v) for _, v in sorted(by.items())])
    counts = np.array([len(v) for _, v in sorted(by.items())])
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return [round(float(np.quantile(means, q)), 6) for q in (0.025, 0.975)]


def compare(recs: list[dict], large: dict[str, dict], mvp: dict[str, dict]) -> dict:
    a, b = ([pred_tokens(p[r["id"]]) for r in recs] for p in (large, mvp))
    projects = [r["project"] for r in recs]
    (f_a, e_a), (f_b, e_b) = per_function(recs, a), per_function(recs, b)

    def diff(ix: list[int]) -> dict:
        return {"f1": paired_bootstrap_diff([f_a[i] for i in ix], [f_b[i] for i in ix], N_BOOT, SEED),
                "exact_match": paired_bootstrap_diff([e_a[i] for i in ix], [e_b[i] for i in ix], N_BOOT, SEED)}

    variants: dict[str, list[int]] = defaultdict(list)
    by_project: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        variants[f"{r['compiler']}-{r['opt']}"].append(i)
        by_project[r["project"]].append(i)
    d = diff(list(range(len(recs))))
    d["f1"]["ci95_projects"] = project_bootstrap_ci([x - y for x, y in zip(f_a, f_b)], projects)
    d["exact_match"]["ci95_projects"] = project_bootstrap_ci([x - y for x, y in zip(e_a, e_b)], projects)
    mean = lambda v, ix: round(sum(v[i] for i in ix) / len(ix), 6)  # noqa: E731
    return {"n": len(recs), "n_projects": len(by_project),
            "large_full": score_with_ci(recs, a), "mvp_full": score_with_ci(recs, b),
            "large_minus_mvp": {"overall": d, "by_variant": {k: diff(ix) for k, ix in sorted(variants.items())}},
            "by_project_f1": {p: {"n": len(ix), "large_full": mean(f_a, ix), "mvp_full": mean(f_b, ix)}
                              for p, ix in sorted(by_project.items())}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--large-config", default=str(ROOT / "configs/large_full.yaml"))
    ap.add_argument("--mvp-config", default=str(ROOT / "configs/mvp_full.yaml"))
    ap.add_argument("--large-on-mvp", type=Path, default=ROOT / "results/large_full/mvp_test")
    ap.add_argument("--mvp-on-mvp", type=Path, default=ROOT / "results/agent-a/full")
    ap.add_argument("--large-on-large", type=Path, default=ROOT / "results/large_full/large_test")
    ap.add_argument("--mvp-on-large", type=Path, default=ROOT / "results/large_full/mvp_full_on_large_test")
    ap.add_argument("--out", type=Path, default=ROOT / "results/large_full/large_vs_mvp.json")
    a = ap.parse_args()
    mvp_paths, large_paths = Paths(load_config(a.mvp_config)), Paths(load_config(a.large_config))
    mvp_split = read_json(mvp_paths.split_file)
    seen = set(mvp_split["train"]) | set(mvp_split["val"])
    sets: dict[str, dict] = {"mvp_test": {}, "large_test": {}, "large_test_unseen": {}}
    excluded: set[str] = set()
    for kind, fname in KINDS:
        recs = read_jsonl(mvp_paths.dataset / fname)
        sets["mvp_test"][kind] = compare(recs, load_preds(a.large_on_mvp, kind), load_preds(a.mvp_on_mvp, kind))
        recs = read_jsonl(large_paths.dataset / fname)
        lp, mp = load_preds(a.large_on_large, kind), load_preds(a.mvp_on_large, kind)
        excluded = {r["project"] for r in recs} & seen
        sets["large_test"][kind] = compare(recs, lp, mp)
        sets["large_test_unseen"][kind] = compare([r for r in recs if r["project"] not in seen], lp, mp)
    write_json(a.out, {
        "definition": "subtoken F1 / exact match, mean over functions; ci95 = function bootstrap, "
                      "ci95_projects = project bootstrap",
        "bootstrap": {"resamples": N_BOOT, "seed": SEED}, "excluded_from_unseen": sorted(excluded), **sets})
    for name, s in sets.items():
        for kind, c in s.items():
            d = c["large_minus_mvp"]["overall"]["f1"]
            print(f"{name:18} {kind:6} n={c['n']:5} large F1 {c['large_full']['overall']['f1']:.4f}  mvp F1 "
                  f"{c['mvp_full']['overall']['f1']:.4f}  diff {d['diff']:+.4f} {d['ci95']} projects {d['ci95_projects']}")


if __name__ == "__main__":
    main()
