"""Baselines: most-frequent name, BM25 nearest neighbour, zero-shot small model."""
from __future__ import annotations

import multiprocessing as mp
import os
import re
from collections import Counter

from .clean import normalize_for_dedupe
from .config import Paths, read_jsonl, stage_timer, write_json
from .metrics import score
from .model import Predictor, fixed_sample, has_gpu

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_BM25 = None
_TRAIN_TOKENS: list[list[str]] = []


def bm25_tokens(rec: dict) -> list[str]:
    """Bag of lowercase words from normalised pseudocode + imports + strings."""
    text = normalize_for_dedupe(rec["pseudocode"]) + " " + " ".join(rec["imports"]) + " " + " ".join(rec["strings"])
    return [w.lower() for w in _WORD.findall(text)]


def most_frequent_name(train: list[dict]) -> list[str]:
    counts = Counter(r["target_name"] for r in train)
    best = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return best.split("_")


def _bm25_query(tokens: list[str]) -> int:
    scores = _BM25.get_scores(sorted(set(tokens)))
    return int(scores.argmax())


def bm25_predict(train: list[dict], queries: list[dict]) -> list[list[str]]:
    """Name of the highest-scoring train function (ties -> lowest index)."""
    global _BM25
    from rank_bm25 import BM25Okapi

    _BM25 = BM25Okapi([bm25_tokens(r) for r in train])
    q = [bm25_tokens(r) for r in queries]
    workers = max(1, min((os.cpu_count() or 2) - 1, 8))
    if len(q) < 200 or workers == 1:
        idx = [_bm25_query(t) for t in q]
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            idx = pool.map(_bm25_query, q, chunksize=32)
    return [train[i]["tokens"] for i in idx]


def run(cfg: dict) -> None:
    paths = Paths(cfg)
    with stage_timer(paths, "baselines"):
        train = read_jsonl(paths.dataset / "train.jsonl")
        tests = {"raw": read_jsonl(paths.dataset / "test.jsonl"),
                 "masked": read_jsonl(paths.dataset / "test_masked.jsonl")}
        out: dict = {}
        mf = most_frequent_name(train)
        out["most_frequent"] = {k: score(v, [mf] * len(v)) for k, v in tests.items()}
        out["most_frequent"]["name"] = "_".join(mf)
        out["bm25"] = {k: score(v, bm25_predict(train, v)) for k, v in tests.items()}
        write_json(paths.results / "baselines.json", out)

        n = cfg["baselines"]["zero_shot_samples"] if has_gpu() else min(200, cfg["baselines"]["zero_shot_samples"])
        predictor = Predictor(cfg["model"])
        zs: dict = {"model": cfg["model"]["base"], "device": "cuda" if has_gpu() else "cpu"}
        for k, v in tests.items():
            sample = fixed_sample(v, n, cfg["seed"])
            preds = predictor.predict_records(sample, desc=f"zero-shot {k}")
            zs[k] = score(sample, [p["tokens"] for p in preds])
        out["zero_shot"] = zs
        write_json(paths.results / "baselines.json", out)
    print("[baselines]", {k: v["raw"]["overall"] for k, v in out.items()})
