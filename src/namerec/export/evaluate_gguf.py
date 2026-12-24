"""Task 4: evaluate the Q8_0 / Q4_K_M GGUFs (llama.cpp, CPU) on the full raw and masked test sets
with the existing metric code (namerec.metrics.score), and compare per function with the original
transformers + LoRA evaluation (results/<pipeline cfg>/predictions_*.jsonl in the source checkout,
GPU, 4-bit NF4 base) by paired bootstrap.

Resumable: per-function predictions are appended to results/agent-b/predictions_<quant>_<kind>.jsonl
and already-predicted ids are skipped on restart.

Run: python -m namerec.export.evaluate_gguf [--export-config configs/export.yaml] [--quants Q8_0 Q4_K_M]
Writes results/agent-b/gguf_eval.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..config import read_json, read_jsonl, write_json
from ..metrics import paired_bootstrap_diff, per_function, score
from ..model import fixed_sample
from .settings import ExportSettings, set_cpu_threads

KINDS = (("raw", "test.jsonl"), ("masked", "test_masked.jsonl"))


def test_records(s: ExportSettings, fname: str) -> list[dict]:
    return fixed_sample(read_jsonl(s.data_paths.dataset / fname), s.pipeline_cfg["eval"].get("max_test_samples"),
                        s.seed)


def predict_resumable(s: ExportSettings, quant: str, kind: str, recs: list[dict], threads: int) -> dict[str, dict]:
    out_file = s.result_file(f"predictions_{quant.lower()}_{kind}", "jsonl")
    done: dict[str, dict] = {}
    if out_file.exists():
        done = {r["id"]: r for r in read_jsonl(out_file)}
    todo = [r for r in recs if r["id"] not in done]
    if todo:
        from .llama_backend import LlamaCppPredictor

        lp = LlamaCppPredictor(s.mcfg, s.gguf_path(quant), repetition_penalty=s.repetition_penalty,
                               **s.llama_kwargs(threads))
        out_file.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(out_file, "a") as f:
            for i, r in enumerate(todo):
                p = lp.predict_one(r)
                row = {"id": r["id"], "name": r["target_name"], "pred": "_".join(p["tokens"]),
                       "confidence": p["confidence"], "seconds": round(lp.last_timing["seconds"], 4)}
                f.write(json.dumps(row, sort_keys=True) + "\n")
                f.flush()
                done[r["id"]] = row
                if i % 50 == 0:
                    el = time.time() - t0
                    print(f"[gguf-eval {quant} {kind}] {len(done)}/{len(recs)}  "
                          f"{el / (i + 1):.2f} s/function", flush=True)
        del lp
    return done


def tokens_of(row: dict) -> list[str]:
    return [t for t in row["pred"].split("_") if t]


def run(s: ExportSettings, quants: list[str], threads: int) -> dict:
    set_cpu_threads(threads)
    ref_dir = s.reference_predictions
    ref_eval = read_json(s.reference_eval) if s.reference_eval.exists() else None
    out_file = s.result_file("gguf_eval")
    out: dict = read_json(out_file) if out_file.exists() else {}
    out.update({**s.describe(), "threads": threads, "decoding": {
        "greedy": True, "repetition_penalty": s.repetition_penalty, "max_new_tokens": s.mcfg.get("max_new_tokens", 16)},
        "reference": {"source": str(s.reference_eval), "model": (ref_eval.get("model") or ref_eval.get("adapter")) if ref_eval else None,
                      "note": "original evaluation: transformers + LoRA on GPU with a 4-bit NF4 base (QLoRA); "
                              "the GGUFs are built from the adapter merged into the unquantised base."}})
    out.setdefault("quants", {})
    for quant in quants:
        if not s.gguf_path(quant).exists():
            raise SystemExit(f"{s.gguf_path(quant)} missing: run `make gguf` first")
        q: dict = {"gguf": str(s.gguf_path(quant).name), "bytes": s.gguf_path(quant).stat().st_size}
        for kind, fname in KINDS:
            recs = test_records(s, fname)
            rows = predict_resumable(s, quant, kind, recs, threads)
            preds = [tokens_of(rows[r["id"]]) for r in recs]
            res = score(recs, preds)
            confs = [rows[r["id"]]["confidence"] for r, p in zip(recs, preds) if p]
            res["mean_confidence"] = round(sum(confs) / max(1, len(confs)), 4)
            secs = [rows[r["id"]]["seconds"] for r in recs if "seconds" in rows[r["id"]]]
            res["mean_seconds_per_function"] = round(sum(secs) / max(1, len(secs)), 3)
            ref_file = ref_dir / f"predictions_{kind}.jsonl"
            if ref_file.exists():
                ref = {r["id"]: r for r in read_jsonl(ref_file)}
                common = [r for r in recs if r["id"] in ref]
                f_a, e_a = per_function(common, [tokens_of(rows[r["id"]]) for r in common])
                f_b, e_b = per_function(common, [tokens_of(ref[r["id"]]) for r in common])
                res["vs_reference"] = {
                    "n": len(common),
                    "same_name": round(sum(rows[r["id"]]["pred"] == ref[r["id"]]["pred"] for r in common)
                                       / max(1, len(common)), 4),
                    "f1_diff": paired_bootstrap_diff(f_a, f_b),
                    "exact_match_diff": paired_bootstrap_diff(e_a, e_b),
                    "reference_overall": ref_eval[kind]["overall"] if ref_eval else None,
                }
            q[kind] = res
            print(f"[gguf-eval] {quant} {kind}", res["overall"])
        out["quants"][quant] = q
        write_json(out_file, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-config", default="configs/export.yaml")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--quants", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    s = ExportSettings(a.export_config, adapter=a.adapter, tag=a.tag)
    run(s, a.quants or s.eval["quants"], a.threads or s.eval.get("n_threads", 4))


if __name__ == "__main__":
    main()
