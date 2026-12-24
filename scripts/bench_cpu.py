#!/usr/bin/env python3
"""CPU speed benchmark of the llama.cpp backend (task 5). Re-run any time with `make bench-cpu`.

For each GGUF quant and thread count: the same N fixed test functions (namerec.model.fixed_sample,
pipeline seed) after a short warm-up; per function the full prompt is evaluated from an empty KV
cache (no prefix reuse) and the name generated greedily exactly as the server does.
Reports mean / p50 / p95 seconds per function, prompt tokens/s (prompt evaluation only) and
generated tokens/s. Also records load average and CPU model, because absolute numbers depend on
what else is running.

Usage: python scripts/bench_cpu.py [--export-config configs/export.yaml] [--threads 4 1] [--n 100]
       [--quants Q8_0 Q4_K_M] [--label "..."] [--out results/agent-b/cpu_bench.json]
"""
from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def bench_one(s, quant: str, threads: int, recs: list[dict], warmup: int) -> dict:
    from namerec.export.llama_backend import LlamaCppPredictor, greedy_decode

    t_load = time.perf_counter()
    lp = LlamaCppPredictor(s.mcfg, s.gguf_path(quant), repetition_penalty=s.repetition_penalty,
                           **s.llama_kwargs(threads))
    load_s = time.perf_counter() - t_load
    prompts = [lp.prompt_ids(r) for r in recs]
    for ids in prompts[:warmup]:
        lp.generate_ids(ids)
    per_fn, prompt_tps, gen_tps, n_prompt, n_gen = [], [], [], [], []
    load_before = os.getloadavg()
    for ids in prompts:
        # prompt evaluation alone (fresh KV cache), then the full request as served
        lp.engine.reset()
        t0 = time.perf_counter()
        lp.engine.eval_last_logits(ids)
        t_prompt = time.perf_counter() - t0
        t0 = time.perf_counter()
        gen_ids, _ = greedy_decode(lp.engine, ids, lp.max_new_tokens, lp.stop_ids, lp.repetition_penalty)
        total = time.perf_counter() - t0
        per_fn.append(total)
        prompt_tps.append(len(ids) / t_prompt)
        n_prompt.append(len(ids))
        n_gen.append(len(gen_ids))
        if len(gen_ids) and total > t_prompt:
            gen_tps.append(len(gen_ids) / max(1e-9, total - t_prompt))
    return {
        "quant": quant, "threads": threads, "n_functions": len(prompts), "warmup": warmup,
        "model_load_s": round(load_s, 3),
        "seconds_per_function": {"mean": round(statistics.mean(per_fn), 4), "p50": round(pct(per_fn, 0.5), 4),
                                 "p95": round(pct(per_fn, 0.95), 4), "max": round(max(per_fn), 4)},
        "prompt_tokens_per_s": {"mean": round(statistics.mean(prompt_tps), 1),
                                "aggregate": round(sum(n_prompt) / sum(p / t for p, t in zip(n_prompt, prompt_tps)), 1)},
        "gen_tokens_per_s_approx": round(statistics.mean(gen_tps), 1) if gen_tps else None,
        "prompt_tokens": {"mean": round(statistics.mean(n_prompt), 1), "max": max(n_prompt)},
        "generated_tokens_mean": round(statistics.mean(n_gen), 2),
        "loadavg_1_5_15_before": [round(x, 2) for x in load_before],
        "loadavg_1_5_15_after": [round(x, 2) for x in os.getloadavg()],
    }


def main() -> None:
    from namerec.config import read_jsonl, write_json
    from namerec.export.settings import ExportSettings, set_cpu_threads
    from namerec.model import fixed_sample

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-config", default=str(ROOT / "configs" / "export.yaml"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--threads", type=int, nargs="*", default=None)
    ap.add_argument("--quants", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = ExportSettings(a.export_config, tag=a.tag)
    b = s.bench
    threads = a.threads or b["threads"]
    set_cpu_threads(max(threads))
    recs = fixed_sample(read_jsonl(s.data_paths.dataset / "test.jsonl"), a.n or b["n_functions"], s.seed)
    out = {**s.describe(), "label": a.label or b["label"], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "cpu_model": cpu_model(), "logical_cpus": os.cpu_count(), "split": "test (raw)",
           "sample": f"fixed_sample(test.jsonl, {len(recs)}, seed={s.seed})", "runs": []}
    out_file = Path(a.out) if a.out else s.result_file("cpu_bench")
    for quant in a.quants or b["quants"]:
        for t in threads:
            r = bench_one(s, quant, t, recs, b.get("warmup", 2))
            out["runs"].append(r)
            print(f"[bench-cpu] {quant} threads={t}: {r['seconds_per_function']} s/function, "
                  f"prompt {r['prompt_tokens_per_s']['aggregate']} tok/s", flush=True)
            out["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            write_json(out_file, out)


if __name__ == "__main__":
    main()
