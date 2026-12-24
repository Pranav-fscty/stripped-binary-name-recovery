"""Tune the Ghidra plugin's rename threshold for the llama.cpp backend on a VALIDATION split.

The plugin renames a function when the server's confidence (mean token log-probability) is >= threshold.
  precision  mean subtoken precision over the renamed functions (share of proposed words that are right)
  coverage   renamed functions / all functions

Selection rule (fixed before any validation number was seen): the lowest threshold, i.e. the highest
coverage, whose validation precision is at least `plugin.target_precision`, as long as it still renames
`plugin.min_coverage` of the functions. If none does, the threshold with the best precision at that minimum
coverage, reported as "target not met". Test functions are scored only at the chosen threshold.

Run: python -m namerec.export.threshold --tag large_full --val-config configs/large_full.yaml
Writes results/agent-b/rename_threshold_<tag>.json and predictions_<quant>_val_<tag>.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import math

from ..config import Paths, load_config, read_jsonl, write_json
from ..metrics import bootstrap_ci, exact_match, subtoken_prf
from .evaluate_gguf import predict_resumable, test_records, tokens_of
from .settings import ExportSettings, set_cpu_threads


def rows_for(recs: list[dict], preds: dict[str, dict]) -> list[dict]:
    out = []
    for r in recs:
        p = preds[r["id"]]
        toks = tokens_of(p)
        prec, _, f1 = subtoken_prf(toks, r["tokens"])
        out.append({"confidence": p["confidence"] if toks else float("-inf"),  # an empty name is never applied
                    "precision": prec, "f1": f1, "em": float(exact_match(toks, r["tokens"])),
                    "visible": r["name"] in r["pseudocode"]})  # e.g. in an assert or log string
    return out


def by_visibility(rows: list[dict], t: float) -> dict:
    """The same scores split by whether the function's full name already appears in its pseudocode. Copying a
    visible name is easy, so this separates lookups from actual predictions."""
    return {"name_visible": at_threshold([r for r in rows if r["visible"]], t),
            "name_not_visible": at_threshold([r for r in rows if not r["visible"]], t)}


def at_threshold(rows: list[dict], t: float) -> dict:
    kept = [r for r in rows if r["confidence"] >= t]
    out = {"threshold": t, "n": len(rows), "n_renamed": len(kept), "coverage": round(len(kept) / max(1, len(rows)), 6)}
    for key, name in (("precision", "precision"), ("f1", "f1"), ("em", "exact_match")):
        v = [r[key] for r in kept]
        out[name] = round(sum(v) / len(v), 6) if v else None
        out[name + "_ci95"] = bootstrap_ci(v) if v else None
    return out


def choose(rows: list[dict], target: float, min_coverage: float) -> tuple[float, bool]:
    """(threshold, target met). Candidates are the observed confidences, rounded down to 3 decimals."""
    cand = sorted({math.floor(r["confidence"] * 1000) / 1000 for r in rows if math.isfinite(r["confidence"])})
    best = None
    for t in cand:  # ascending: the first hit has the highest coverage
        kept = [r["precision"] for r in rows if r["confidence"] >= t]
        if len(kept) < min_coverage * len(rows):
            break
        p = sum(kept) / len(kept)
        if p >= target:
            return t, True
        if best is None or p > best[0]:
            best = (p, t)
    if best is None:
        raise ValueError("no threshold reaches the minimum coverage")
    return best[1], False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-config", default="configs/export.yaml")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--quant", default=None)
    ap.add_argument("--val-config", required=True, help="pipeline config whose val split is used")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    s = ExportSettings(a.export_config, tag=a.tag)
    quant, threads = a.quant or s.serve.get("quant", "Q8_0"), a.threads or s.serve.get("n_threads", 4)
    set_cpu_threads(threads)
    pl = s.raw["plugin"]
    target, min_cov, old = pl["target_precision"], pl["min_coverage"], s.pipeline_cfg["plugin"]["confidence_threshold"]

    val_paths = Paths(load_config(a.val_config))
    val = read_jsonl(val_paths.dataset / "val.jsonl")
    rows = rows_for(val, predict_resumable(s, quant, "val", val, threads))
    t, met = choose(rows, target, min_cov)
    test = test_records(s, "test.jsonl")  # the MVP test split; predictions shared with `make gguf-eval`
    test_rows = rows_for(test, predict_resumable(s, quant, "raw", test, threads))
    masked = test_records(s, "test_masked.jsonl")
    masked_rows = rows_for(masked, predict_resumable(s, quant, "masked", masked, threads))
    grid = sorted({round(-0.1 * i, 1) for i in range(31)} | {t})
    out = {**s.describe(), "quant": quant, "threshold": t, "target_met": met,
           "rule": {"target_precision": target, "min_coverage": min_cov, "precision": "mean subtoken precision of renamed functions",
                    "select": "lowest threshold meeting the target on val, else best precision at min coverage"},
           "val": {"dataset": str(val_paths.dataset / "val.jsonl"), "chosen": at_threshold(rows, t),
                   "old_threshold": at_threshold(rows, old), "all": at_threshold(rows, -1e9),
                   "chosen_by_visibility": by_visibility(rows, t),
                   "sweep": [at_threshold(rows, x) for x in grid]},
           "test": {"dataset": str(s.data_paths.dataset / "test.jsonl"), "chosen": at_threshold(test_rows, t),
                    "old_threshold": at_threshold(test_rows, old), "all": at_threshold(test_rows, -1e9),
                    "chosen_by_visibility": by_visibility(test_rows, t)},
           "test_masked": {"dataset": str(s.data_paths.dataset / "test_masked.jsonl"), "chosen": at_threshold(masked_rows, t),
                           "old_threshold": at_threshold(masked_rows, old), "all": at_threshold(masked_rows, -1e9)}}
    write_json(s.result_file("rename_threshold"), out)
    print(f"[threshold] {t} (target met: {met})\n  val  {out['val']['chosen']}\n  test {out['test']['chosen']}")


if __name__ == "__main__":
    main()
