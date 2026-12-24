"""Cheap baselines next to the large model on the unseen-project large test set, and what its masked F1 is made of.

Set: large_test_unseen (the large test split without the projects in the MVP run's train or val split; the same
9176 functions as results/large_full/large_vs_mvp.json). Methods, all trained on the large train split:
  most_frequent  the most frequent training name, for every function
  bm25           name of the nearest training function by BM25 over pseudocode + imports + strings
  large_full     the large model's stored GPU predictions (results/large_full/large_test)
Each gets exact match and subtoken F1 with a function-bootstrap and a project-bootstrap 95% CI, overall and per
compiler x optimisation level, on raw and masked code.

Subtoken analysis (masked, large model): the 20 most common predicted subtokens, and how much of the masked F1
they produce. Per function F1 = 2|P & R| / (|P| + |R|) over subtoken sets, so it splits exactly into one share per
correctly predicted subtoken, 2 / (|P| + |R|); the shares of the top-20 subtokens, summed over functions, divided by
the summed F1, give their share of the F1.

Run: python scripts/baselines_unseen.py  -> results/large_full/baselines_unseen.json
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from agent_a_eval_adapter import KINDS, N_BOOT, SEED, load_preds, pred_tokens  # noqa: E402
from compare_large import project_bootstrap_ci  # noqa: E402

from namerec.baselines import bm25_predict, most_frequent_name  # noqa: E402
from namerec.config import Paths, load_config, read_json, read_jsonl, write_json  # noqa: E402
from namerec.metrics import bootstrap_ci, per_function  # noqa: E402


def scored(recs: list[dict], preds: list[list[str]]) -> dict:
    f1, em = per_function(recs, preds)
    projects = [r["project"] for r in recs]

    def block(ix: list[int]) -> dict:
        a, b = [f1[i] for i in ix], [em[i] for i in ix]
        return {"n": len(ix), "f1": round(sum(a) / len(a), 6), "f1_ci95": bootstrap_ci(a, N_BOOT, SEED),
                "exact_match": round(sum(b) / len(b), 6), "exact_match_ci95": bootstrap_ci(b, N_BOOT, SEED)}

    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        groups[f"{r['compiler']}-{r['opt']}"].append(i)
    overall = block(list(range(len(recs))))
    overall["f1_ci95_projects"] = project_bootstrap_ci(f1, projects)
    overall["exact_match_ci95_projects"] = project_bootstrap_ci(em, projects)
    return {"overall": overall, "by_variant": {k: block(ix) for k, ix in sorted(groups.items())}}


def subtoken_shares(recs: list[dict], preds: list[list[str]], top: int = 20) -> dict:
    """Most common predicted subtokens and their exact share of the mean subtoken F1."""
    counts = Counter(t for p in preds for t in set(p))
    share: Counter = Counter()
    f1_sum = 0.0
    for r, p in zip(recs, preds):
        ps, rs = set(p), set(r["tokens"])
        if not ps or not rs:
            continue
        for t in ps & rs:
            share[t] += 2 / (len(ps) + len(rs))
        f1_sum += 2 * len(ps & rs) / (len(ps) + len(rs))
    n = len(recs)
    top_tokens = [t for t, _ in counts.most_common(top)]
    rows = [{"subtoken": t, "predicted_in": counts[t], "predicted_in_share": round(counts[t] / n, 6),
             "correct_in": sum(1 for r, p in zip(recs, preds) if t in p and t in r["tokens"]),
             "f1_points": round(100 * share[t] / n, 4), "share_of_f1": round(share[t] / f1_sum, 6) if f1_sum else 0.0}
            for t in top_tokens]
    top_share = sum(share[t] for t in top_tokens)
    return {"n": n, "f1": round(f1_sum / n, 6), "top": rows,
            "top_share_of_f1": round(top_share / f1_sum, 6) if f1_sum else 0.0,
            "f1_from_top": round(top_share / n, 6), "f1_from_other_subtokens": round((f1_sum - top_share) / n, 6),
            "functions_with_a_top_subtoken": round(sum(1 for p in preds if set(p) & set(top_tokens)) / n, 6)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--large-config", default=str(ROOT / "configs/large_full.yaml"))
    ap.add_argument("--mvp-config", default=str(ROOT / "configs/mvp_full.yaml"))
    ap.add_argument("--model-preds", type=Path, default=ROOT / "results/large_full/large_test")
    ap.add_argument("--out", type=Path, default=ROOT / "results/large_full/baselines_unseen.json")
    a = ap.parse_args()
    mvp_split = read_json(Paths(load_config(a.mvp_config)).split_file)
    seen = set(mvp_split["train"]) | set(mvp_split["val"])
    ds = Paths(load_config(a.large_config)).dataset
    train = read_jsonl(ds / "train.jsonl")
    mf = most_frequent_name(train)
    out: dict = {"set": "large_test_unseen", "excluded_projects": None, "most_frequent_name": "_".join(mf),
                 "bootstrap": {"resamples": N_BOOT, "seed": SEED}}
    for kind, fname in KINDS:
        all_recs = read_jsonl(ds / fname)
        out["excluded_projects"] = sorted({r["project"] for r in all_recs} & seen)
        recs = [r for r in all_recs if r["project"] not in seen]
        mp = load_preds(a.model_preds, kind)
        model = [pred_tokens(mp[r["id"]]) for r in recs]
        out[kind] = {"n": len(recs), "n_projects": len({r["project"] for r in recs}),
                     "most_frequent": scored(recs, [mf] * len(recs)),
                     "bm25": scored(recs, bm25_predict(train, recs)),
                     "large_full": scored(recs, model),
                     "large_full_subtokens": subtoken_shares(recs, model)}
        for m in ("most_frequent", "bm25", "large_full"):
            o = out[kind][m]["overall"]
            print(f"{kind:6} {m:13} EM {o['exact_match']:.4f} F1 {o['f1']:.4f} {o['f1_ci95']} projects {o['f1_ci95_projects']}")
    write_json(a.out, out)
    s = out["masked"]["large_full_subtokens"]
    print("masked top-20 share of F1:", s["top_share_of_f1"], [r["subtoken"] for r in s["top"]])


if __name__ == "__main__":
    main()
