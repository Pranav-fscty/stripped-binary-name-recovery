#!/usr/bin/env python3
"""Compare several end-to-end runs (each a repo checkout) for reproducibility.

  python scripts/compare_runs.py --config smoke --out results/smoke/e2e_runs.json RUN_DIR...

Must be identical: dataset file hashes, split file, deterministic baselines (most frequent, BM25).
Must be within --tolerance (absolute, on 0..1 metrics): zero-shot, fine-tuned, plugin and SAE numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(p: Path):
    return json.loads(p.read_text())


def overall(d: dict, *keys) -> dict:
    for k in keys:
        d = d[k]
    return {m: d[m] for m in ("exact_match", "precision", "recall", "f1")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="smoke")
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()

    runs = []
    for r in a.runs:
        res = Path(r) / "results" / a.config
        base, ev = load(res / "baselines.json"), load(res / "eval.json")
        plug, interp = load(res / "plugin_test.json"), load(res / "interp.json")
        runs.append({
            "run": Path(r).name,
            "exact": {
                "dataset_sha256": load(res / "dataset_manifest.json")["sha256"],
                "split": load(Path(r) / "splits" / f"{a.config}.json"),
                "most_frequent": base["most_frequent"],
                "bm25": base["bm25"],
                "validation_passed": load(res / "validation.json")["passed"],
            },
            "tolerant": {
                "zero_shot_raw": overall(base, "zero_shot", "raw", "overall"),
                "zero_shot_masked": overall(base, "zero_shot", "masked", "overall"),
                "finetuned_raw": overall(ev, "raw", "overall"),
                "finetuned_masked": overall(ev, "masked", "overall"),
                "plugin_all_predictions": overall(plug, "all_predictions"),
                "sae_heldout_fve": {"fve": interp["sae"]["heldout"]["fraction_variance_explained"]},
                "sae_splice_f1": {"f1": interp["splice_in"]["sae_reconstruction"]["f1"]},
            },
            "train_loss": load(res / "train.json")["final_loss_mean20"],
        })

    first = runs[0]
    exact_ok = {k: all(r["exact"][k] == first["exact"][k] for r in runs) for k in first["exact"]}
    exact_ok["validation_passed"] = all(r["exact"]["validation_passed"] for r in runs)
    spread = {}
    for group in first["tolerant"]:
        for metric in first["tolerant"][group]:
            vals = [r["tolerant"][group][metric] for r in runs]
            spread[f"{group}.{metric}"] = {"values": vals, "max_abs_diff": round(max(vals) - min(vals), 6)}
    worst = max(v["max_abs_diff"] for v in spread.values())
    ok = all(exact_ok.values()) and worst <= a.tolerance
    out = {
        "config": a.config, "n_runs": len(runs), "runs": [r["run"] for r in runs],
        "identical": exact_ok, "tolerance": a.tolerance, "max_abs_diff_model_metrics": worst,
        "model_metric_spread": spread, "train_final_loss": [r["train_loss"] for r in runs],
        "dataset_sha256": first["exact"]["dataset_sha256"], "passed": ok,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    for k, v in exact_ok.items():
        print(f"[compare] {'PASS' if v else 'FAIL'} identical {k}")
    print(f"[compare] {'PASS' if worst <= a.tolerance else 'FAIL'} model metrics max abs diff {worst} "
          f"(tolerance {a.tolerance})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
