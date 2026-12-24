"""Evaluate the fine-tuned adapter on the raw and masked test sets.

Per-function predictions go to results/<config>/predictions_<raw|masked>.jsonl, so confidence
intervals and paired comparisons between runs can be recomputed without the model.
"""
from __future__ import annotations

from pathlib import Path

from .config import Paths, read_json, read_jsonl, stage_timer, write_json, write_jsonl
from .metrics import paired_bootstrap_diff, per_function, score
from .model import Predictor, fixed_sample

KINDS = (("raw", "test.jsonl"), ("masked", "test_masked.jsonl"))


def pred_tokens(row: dict) -> list[str]:
    """Subtokens of a stored prediction (stored joined with '_'; subtokens never contain '_')."""
    return [t for t in row["pred"].split("_") if t]


def load_predictions(results_dir: Path, kind: str) -> dict[str, list[str]]:
    return {r["id"]: pred_tokens(r) for r in read_jsonl(results_dir / f"predictions_{kind}.jsonl")}


def compare(paths: Paths, cfg: dict, other: str, samples: dict[str, list[dict]]) -> dict:
    """Paired bootstrap of (this run - other run) per-function F1 / EM on the same test functions."""
    other_dir = paths.root / "results" / other
    out = {"other": other}
    for kind, recs in samples.items():
        mine, theirs = load_predictions(paths.results, kind), load_predictions(other_dir, kind)
        common = [r for r in recs if r["id"] in theirs]
        f_a, e_a = per_function(common, [mine[r["id"]] for r in common])
        f_b, e_b = per_function(common, [theirs[r["id"]] for r in common])
        out[kind] = {"n": len(common), "f1": paired_bootstrap_diff(f_a, f_b),
                     "exact_match": paired_bootstrap_diff(e_a, e_b)}
    return out


def rescore(cfg: dict) -> None:
    """Recompute eval.json metrics (with CIs) from the stored predictions, without loading a model."""
    paths = Paths(cfg)
    ev = read_json(paths.results / "eval.json")
    samples = {}
    for kind, fname in KINDS:
        recs = fixed_sample(read_jsonl(paths.dataset / fname), cfg["eval"].get("max_test_samples"), cfg["seed"])
        preds = load_predictions(paths.results, kind)
        s = score(recs, [preds[r["id"]] for r in recs])
        for k in ("exact_match", "precision", "recall", "f1"):
            if abs(s["overall"][k] - ev[kind]["overall"][k]) > 1e-6:
                raise SystemExit(f"[rescore] {kind} {k}: stored predictions give {s['overall'][k]}, "
                                 f"eval.json has {ev[kind]['overall'][k]}")
        ev[kind]["overall"] = s["overall"]
        samples[kind] = recs
    if cfg["eval"].get("compare_to"):
        ev["compare"] = compare(paths, cfg, cfg["eval"]["compare_to"], samples)
    write_json(paths.results / "eval.json", ev)
    print("[rescore]", {k: ev[k]["overall"] for k, _ in KINDS})


def run(cfg: dict) -> None:
    paths = Paths(cfg)
    with stage_timer(paths, "eval"):
        predictor = Predictor(cfg["model"], adapter=paths.models / "adapter")
        out: dict = {"label": cfg["train"]["label"], "model": cfg["model"]["base"] + " + LoRA",
                     "data_from": paths.data_name}
        samples = {}
        for kind, fname in KINDS:
            sample = fixed_sample(read_jsonl(paths.dataset / fname), cfg["eval"].get("max_test_samples"), cfg["seed"])
            preds = predictor.predict_records(sample, desc=f"eval {kind}")
            out[kind] = score(sample, [p["tokens"] for p in preds])
            confs = [p["confidence"] for p in preds if p["tokens"]]
            out[kind]["mean_confidence"] = round(sum(confs) / max(1, len(confs)), 4)
            write_jsonl(paths.results / f"predictions_{kind}.jsonl", [
                {"id": r["id"], "name": r["target_name"], "pred": "_".join(p["tokens"]),
                 "confidence": p["confidence"]} for r, p in zip(sample, preds)
            ])
            samples[kind] = sample
        if cfg["eval"].get("compare_to"):
            out["compare"] = compare(paths, cfg, cfg["eval"]["compare_to"], samples)
        write_json(paths.results / "eval.json", out)
    print("[eval]", {k: out[k]["overall"] for k, _ in KINDS})
