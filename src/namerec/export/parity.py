"""Task 3: do the exported models name functions like the original transformers + LoRA model?

On a fixed sample of test functions (namerec.model.fixed_sample, pipeline seed), all on CPU:
  reference      transformers, base (fp32) + LoRA adapter  -- namerec.model.Predictor as in eval
  merged_fp16    transformers, the merged fp16 checkpoint (weights fp16, computed in fp32 on CPU)
  gguf_<quant>   llama.cpp backend on F16 / Q8_0 / Q4_K_M
Reports name agreement with the reference (exact string match of the predicted name) and mean
|confidence difference|. Also checks, on every raw + masked test function, that the llama.cpp prompt
(ChatML adapter + GGUF vocab) equals the transformers prompt string and token ids.

Run: python -m namerec.export.parity [--export-config configs/export.yaml] [--n 50]
Writes results/agent-b/parity.json.
"""
from __future__ import annotations

import argparse
import gc
import time

from ..config import read_jsonl, write_json
from ..metrics import aggregate
from ..model import fixed_sample
from ..prompt import build_prompt
from .settings import ExportSettings, set_cpu_threads

KINDS = (("raw", "test.jsonl"), ("masked", "test_masked.jsonl"))


def names_of(preds: list[dict]) -> list[str]:
    return ["_".join(p["tokens"]) for p in preds]


def summarise(name: str, recs: list[dict], preds: list[dict], ref: list[dict] | None, seconds: float) -> dict:
    out = {"model": name, "seconds": round(seconds, 1), "_names": names_of(preds),
           "metrics_vs_truth": aggregate((p["tokens"], r["tokens"]) for p, r in zip(preds, recs))}
    if ref is not None:
        a, b = names_of(preds), names_of(ref)
        same = sum(x == y for x, y in zip(a, b))
        fin = [(p["confidence"], q["confidence"]) for p, q in zip(preds, ref)
               if p["confidence"] != float("-inf") and q["confidence"] != float("-inf")]
        out.update({
            "name_agreement": round(same / len(a), 4), "n_agree": same, "n": len(a),
            "mean_abs_confidence_diff": round(sum(abs(x - y) for x, y in fin) / max(1, len(fin)), 4),
            "disagreements": [{"id": r["id"], "truth": r["target_name"], "reference": y, "this": x}
                              for r, x, y in zip(recs, a, b) if x != y][:20],
        })
    return out


def prompt_check(s: ExportSettings, gguf: str) -> dict:
    """Prompt string + token-id equality between HF tokenizer and the GGUF vocab on all test prompts."""
    from ..model import load_tokenizer
    from .llama_backend import ChatMLTokenizer, LlamaEngine

    hf = load_tokenizer(s.mcfg)
    eng = LlamaEngine(gguf, n_threads=1, n_ctx=512)
    cm = ChatMLTokenizer(eng)
    n = same_text = same_ids = 0
    first_diff = None
    for _, fname in KINDS:
        for r in read_jsonl(s.data_paths.dataset / fname):
            p_hf = build_prompt(hf, r, s.mcfg)
            p_ll = build_prompt(cm, r, s.mcfg)
            ids_hf = hf(p_hf, add_special_tokens=False)["input_ids"]
            ids_ll = eng.tokenize(p_ll.encode("utf-8"), special=True)
            n += 1
            same_text += p_hf == p_ll
            same_ids += ids_hf == ids_ll
            if (p_hf != p_ll or ids_hf != ids_ll) and first_diff is None:
                first_diff = r["id"]
    return {"n_prompts": n, "same_prompt_text": same_text, "same_token_ids": same_ids, "first_mismatch_id": first_diff}


def run(s: ExportSettings, n: int, threads: int) -> dict:
    set_cpu_threads(threads)
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig

    from ..model import Predictor
    from .llama_backend import LlamaCppPredictor

    recs = fixed_sample(read_jsonl(s.data_paths.dataset / "test.jsonl"), n, s.seed)
    gen_cfg = GenerationConfig.from_pretrained(s.mcfg["base"], revision=s.mcfg.get("revision", "main"))
    if abs(gen_cfg.repetition_penalty - s.repetition_penalty) > 1e-9:
        raise SystemExit(f"generation.repetition_penalty={s.repetition_penalty} but the base model's "
                         f"generation_config has {gen_cfg.repetition_penalty}")
    result = {**s.describe(), "n_functions": len(recs), "split": "test (raw)", "device": "cpu",
              "threads": threads, "repetition_penalty_checked": gen_cfg.repetition_penalty, "models": {}}

    t0 = time.time()
    ref_pred = Predictor(s.mcfg, adapter=s.adapter)
    ref = ref_pred.predict_records(recs, desc="reference")
    result["models"]["reference"] = summarise("transformers fp32 base + LoRA adapter (CPU)", recs, ref, None,
                                              time.time() - t0)
    tok = ref_pred.tokenizer
    del ref_pred
    gc.collect()

    t0 = time.time()
    merged = AutoModelForCausalLM.from_pretrained(s.merged_dir, dtype=torch.float32).eval()
    m_pred = Predictor(s.mcfg, model=merged, tokenizer=tok)
    preds = m_pred.predict_records(recs, desc="merged")
    result["models"]["merged_fp16"] = summarise("transformers, merged fp16 weights (fp32 compute, CPU)", recs,
                                                preds, ref, time.time() - t0)
    del m_pred, merged
    gc.collect()

    for q in ["F16", *s.eval["quants"]]:
        path = s.gguf_path(q)
        if not path.exists():
            print(f"[parity] skip {q}: {path} missing")
            continue
        t0 = time.time()
        lp = LlamaCppPredictor(s.mcfg, path, repetition_penalty=s.repetition_penalty, **s.llama_kwargs(threads))
        preds = lp.predict_records(recs, desc=f"gguf {q}")
        result["models"][f"gguf_{q}"] = summarise(f"llama.cpp {q} GGUF", recs, preds, ref, time.time() - t0)
        del lp
        gc.collect()

    # How far is the CPU reference (full-precision base + LoRA) from the original GPU evaluation
    # (4-bit NF4 base + LoRA, source.models.<tag>.reference_predictions)? Separates the QLoRA-base effect
    # from the export effect.
    orig = s.reference_predictions / "predictions_raw.jsonl"
    if orig.exists():
        o = {r["id"]: r["pred"] for r in read_jsonl(orig)}
        pairs = [(n, o[r["id"]]) for r, n in zip(recs, names_of(ref)) if r["id"] in o]
        result["reference_vs_original_gpu_eval"] = {
            "source": str(orig), "n": len(pairs),
            "name_agreement": round(sum(a == b for a, b in pairs) / max(1, len(pairs)), 4)}
    result["predictions"] = {"ids": [r["id"] for r in recs], "truth": [r["target_name"] for r in recs],
                             **{k: v.pop("_names") for k, v in result["models"].items()}}
    result["prompt_check"] = prompt_check(s, str(s.gguf_path("F16")))
    write_json(s.result_file("parity"), result)
    print("[parity]", {k: v.get("name_agreement") for k, v in result["models"].items()}, result["prompt_check"])
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-config", default="configs/export.yaml")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    s = ExportSettings(a.export_config, adapter=a.adapter, tag=a.tag)
    run(s, a.n or s.eval["parity_samples"], a.threads)


if __name__ == "__main__":
    main()
