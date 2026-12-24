"""Evaluate a LoRA adapter (any path) on the raw and string-masked test sets, with 95% bootstrap CIs.

Metrics (exact match, subtoken P/R/F1, macro-averaged per function) come from namerec.metrics;
CIs are percentile bootstraps over functions (2000 resamples, fixed seed), overall and for every
compiler x optimisation level. Per-function predictions are written next to the output JSON so
a result can be re-scored or compared later without the model.

  # generate with the model (GPU if visible, otherwise CPU fp32)
  python scripts/agent_a_eval_adapter.py --adapter /abs/path/adapter --tag full --out results/agent-a/eval_full.json
  # re-score stored predictions, no model needed
  python scripts/agent_a_eval_adapter.py --from-predictions results/mvp --tag capped --out ...
  # paired comparison of two prediction sets on the same functions
  ... --compare-to results/agent-a/capped
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from namerec.config import Paths, load_config, read_jsonl, write_json, write_jsonl  # noqa: E402
from namerec.metrics import aggregate, bootstrap_ci, paired_bootstrap_diff, per_function, subtoken_prf  # noqa: E402
from namerec.model import fixed_sample  # noqa: E402

MAIN_DATASET = Path("/home/pranav/stripped-name-recovery/data/mvp/dataset")
KINDS = (("raw", "test.jsonl"), ("masked", "test_masked.jsonl"))
N_BOOT, SEED = 2000, 0


def with_ci(records: list[dict], preds: list[list[str]]) -> dict:
    """aggregate() plus a CI for each of EM / P / R / F1."""
    out = aggregate((list(p), list(r["tokens"])) for r, p in zip(records, preds))
    prf = [subtoken_prf(list(p), list(r["tokens"])) for r, p in zip(records, preds)]
    f1, em = per_function(records, preds)
    out["ci95"] = {
        "exact_match": bootstrap_ci(em, N_BOOT, SEED),
        "precision": bootstrap_ci([x[0] for x in prf], N_BOOT, SEED),
        "recall": bootstrap_ci([x[1] for x in prf], N_BOOT, SEED),
        "f1": bootstrap_ci(f1, N_BOOT, SEED),
    }
    return out


def score_with_ci(records: list[dict], preds: list[list[str]]) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        groups[f"{r['compiler']}-{r['opt']}"].append(i)
    return {
        "overall": with_ci(records, preds),
        "by_variant": {k: with_ci([records[i] for i in ix], [preds[i] for i in ix])
                       for k, ix in sorted(groups.items())},
    }


def pred_tokens(row: dict) -> list[str]:
    return [t for t in row["pred"].split("_") if t]


def load_preds(d: Path, kind: str) -> dict[str, dict]:
    return {r["id"]: r for r in read_jsonl(d / f"predictions_{kind}.jsonl")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--adapter", type=Path, help="LoRA adapter directory to evaluate")
    src.add_argument("--from-predictions", type=Path, help="directory with predictions_{raw,masked}.jsonl")
    ap.add_argument("--config", default=str(ROOT / "configs/mvp.yaml"), help="model/prompt settings and seed")
    ap.add_argument("--dataset", type=Path, default=None, help=f"dataset dir (default: config's, else {MAIN_DATASET})")
    ap.add_argument("--tag", required=True, help="name of this run; predictions go to <out dir>/<tag>/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-samples", type=int, default=None, help="fixed seeded subset (default: full test set)")
    ap.add_argument("--compare-to", type=Path, default=None, help="predictions dir of another run (paired bootstrap)")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    dataset = args.dataset or Paths(cfg).dataset
    if not (dataset / "test.jsonl").exists():
        dataset = MAIN_DATASET
    pred_dir = args.out.parent / args.tag

    out: dict = {"tag": args.tag, "dataset": str(dataset), "config": str(args.config),
                 "bootstrap": {"resamples": N_BOOT, "seed": SEED, "interval": "percentile 95%"}}
    samples: dict[str, list[dict]] = {}
    preds: dict[str, list[list[str]]] = {}
    if args.adapter:
        from namerec.model import Predictor, has_gpu
        gpu = has_gpu()
        out.update({"adapter": str(args.adapter.resolve()),
                    "device": torch.cuda.get_device_name(0) if gpu else f"cpu ({args.threads} threads)",
                    "precision": "4-bit nf4 base + LoRA" if gpu and cfg["model"].get("load_in_4bit", True)
                    else "fp32 base + LoRA"})
        t0 = time.time()
        predictor = Predictor(cfg["model"], adapter=args.adapter)
        out["load_seconds"] = round(time.time() - t0, 1)
    else:
        out["predictions_from"] = str(args.from_predictions)

    for kind, fname in KINDS:
        recs = fixed_sample(read_jsonl(dataset / fname), args.max_samples, cfg["seed"])
        samples[kind] = recs
        if args.adapter:
            t0 = time.time()
            res = predictor.predict_records(recs, desc=f"{args.tag} {kind}")
            out.setdefault("generation_seconds", {})[kind] = round(time.time() - t0, 1)
            preds[kind] = [r["tokens"] for r in res]
            rows = [{"id": r["id"], "name": r["target_name"], "pred": "_".join(p["tokens"]),
                     "confidence": p["confidence"]} for r, p in zip(recs, res)]
        else:
            stored = load_preds(args.from_predictions, kind)
            missing = [r["id"] for r in recs if r["id"] not in stored]
            if missing:
                raise SystemExit(f"{len(missing)} {kind} test functions have no stored prediction")
            rows = [stored[r["id"]] for r in recs]
            preds[kind] = [pred_tokens(x) for x in rows]
        write_jsonl(pred_dir / f"predictions_{kind}.jsonl", rows)
        out[kind] = score_with_ci(recs, preds[kind])

    if args.compare_to:
        cmp: dict = {"other": str(args.compare_to), "definition": "this run minus other, paired over functions"}
        for kind, recs in samples.items():
            other = load_preds(args.compare_to, kind)
            common = [i for i, r in enumerate(recs) if r["id"] in other]
            rs = [recs[i] for i in common]
            f_a, e_a = per_function(rs, [preds[kind][i] for i in common])
            f_b, e_b = per_function(rs, [pred_tokens(other[r["id"]]) for r in rs])
            cmp[kind] = {"n": len(common), "f1": paired_bootstrap_diff(f_a, f_b, N_BOOT, SEED),
                         "exact_match": paired_bootstrap_diff(e_a, e_b, N_BOOT, SEED)}
        out["compare"] = cmp

    out["predictions_dir"] = str(pred_dir)
    write_json(args.out, out)
    for kind, _ in KINDS:
        o = out[kind]["overall"]
        print(f"[{args.tag}] {kind}: n={o['n']} EM={o['exact_match']:.4f} {o['ci95']['exact_match']} "
              f"F1={o['f1']:.4f} {o['ci95']['f1']}")
    if "compare" in out:
        for kind, _ in KINDS:
            c = out["compare"][kind]
            print(f"[{args.tag} - other] {kind}: dF1={c['f1']['diff']:.4f} {c['f1']['ci95']} "
                  f"dEM={c['exact_match']['diff']:.4f} {c['exact_match']['ci95']}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
