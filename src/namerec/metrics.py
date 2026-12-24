"""Evaluation metrics. Written and unit-tested before any model code.

Definitions (also in docs/RESULTS.md):
* exact match  - predicted subtoken sequence == reference subtoken sequence.
* subtoken precision/recall/F1 - set-based per function:
    P = |pred ∩ ref| / |pred|, R = |pred ∩ ref| / |ref|, F1 = 2PR/(P+R)
  (0 when the denominator is 0). Reported numbers are the mean over functions
  (macro average).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence


def subtoken_prf(pred: Sequence[str], ref: Sequence[str]) -> tuple[float, float, float]:
    p, r = set(pred), set(ref)
    tp = len(p & r)
    precision = tp / len(p) if p else 0.0
    recall = tp / len(r) if r else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def exact_match(pred: Sequence[str], ref: Sequence[str]) -> bool:
    return len(ref) > 0 and list(pred) == list(ref)


def aggregate(pairs: Iterable[tuple[Sequence[str], Sequence[str]]]) -> dict:
    n = 0
    em = p_sum = r_sum = f_sum = 0.0
    for pred, ref in pairs:
        p, r, f = subtoken_prf(pred, ref)
        em += exact_match(pred, ref)
        p_sum += p
        r_sum += r
        f_sum += f
        n += 1
    if n == 0:
        return {"n": 0, "exact_match": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        "n": n,
        "exact_match": round(em / n, 6),
        "precision": round(p_sum / n, 6),
        "recall": round(r_sum / n, 6),
        "f1": round(f_sum / n, 6),
    }


def per_function(records: Sequence[dict], preds: Sequence[Sequence[str]]) -> tuple[list[float], list[float]]:
    """Per-function (F1, exact match) lists, in record order."""
    f1s, ems = [], []
    for rec, pred in zip(records, preds):
        f1s.append(subtoken_prf(list(pred), list(rec["tokens"]))[2])
        ems.append(float(exact_match(list(pred), list(rec["tokens"]))))
    return f1s, ems


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> list[float]:
    """Percentile bootstrap CI of the mean (functions resampled with replacement)."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return [0.0, 0.0]
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return [round(float(np.quantile(means, alpha / 2)), 6), round(float(np.quantile(means, 1 - alpha / 2)), 6)]


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) over the same functions, with a paired percentile bootstrap 95% CI."""
    assert len(a) == len(b)
    d = [x - y for x, y in zip(a, b)]
    return {"diff": round(sum(d) / max(1, len(d)), 6), "ci95": bootstrap_ci(d, n_boot, seed)}


def score(records: Sequence[dict], preds: Sequence[Sequence[str]]) -> dict:
    """Overall metrics plus a breakdown per compiler x optimisation level."""
    assert len(records) == len(preds)
    groups: dict[str, list] = defaultdict(list)
    all_pairs = []
    for rec, pred in zip(records, preds):
        pair = (list(pred), list(rec["tokens"]))
        all_pairs.append(pair)
        groups[f"{rec['compiler']}-{rec['opt']}"].append(pair)
    overall = aggregate(all_pairs)
    f1s, ems = per_function(records, preds)
    overall["f1_ci95"] = bootstrap_ci(f1s)
    overall["exact_match_ci95"] = bootstrap_ci(ems)
    return {
        "overall": overall,
        "by_variant": {k: aggregate(v) for k, v in sorted(groups.items())},
    }
