"""Expected GGUF file sizes for a Qwen2 model, calibrated on a GGUF this repo already exported.

llama.cpp's Q8_0 stores every 2-D weight matrix (token embedding, attention and MLP projections) in blocks of
32 weights + one fp16 scale = 34 bytes per 32 weights; 1-D tensors (biases, norms) stay f32. F16 stores the
matrices at 2 bytes per weight. A LoRA merge does not change any tensor shape, so the fine-tuned model's
GGUF has the size of the base model's. The rest of the file (metadata, tokenizer, alignment) is taken from
the reference export, whose tokenizer is the same.

The script first predicts the reference model's tensor bytes from its own config.json and checks them
against the measured file (difference = non-tensor bytes), then applies the same formula to the target.

  python scripts/gguf_size_estimate.py      -> results/kaggle_1p5b_large/gguf_size_expected.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from namerec.config import load_config, read_json, write_json  # noqa: E402

Q8_BYTES_PER_WEIGHT = 34 / 32


def tensor_params(c: dict) -> dict:
    """Parameter counts of a Qwen2 checkpoint by GGUF storage class (matrices vs 1-D tensors)."""
    h, n, inter, vocab = c["hidden_size"], c["num_hidden_layers"], c["intermediate_size"], c["vocab_size"]
    kv = h // c["num_attention_heads"] * c["num_key_value_heads"]
    per_layer_mat = h * h + 2 * h * kv + h * h + 3 * h * inter        # q, k, v, o, gate, up, down
    per_layer_vec = (h + 2 * kv) + 2 * h                              # q/k/v biases, 2 norms
    mats = vocab * h + n * per_layer_mat + (0 if c.get("tie_word_embeddings", False) else vocab * h)
    vecs = n * per_layer_vec + h                                     # + final norm
    return {"matrix_params": mats, "vector_params": vecs, "total_params": mats + vecs,
            "n_matrix_tensors": 1 + 7 * n + (0 if c.get("tie_word_embeddings", False) else 1),
            "n_vector_tensors": 5 * n + 1}


def tensor_bytes(p: dict) -> dict:
    vec = 4 * p["vector_params"]
    return {"F16": 2 * p["matrix_params"] + vec, "Q8_0": round(Q8_BYTES_PER_WEIGHT * p["matrix_params"]) + vec}


def hf_config(repo: str) -> dict:
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(repo, "config.json")).read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, default=ROOT / "results/agent-b/gguf_export_large_full.json")
    ap.add_argument("--target-config", default=str(ROOT / "configs/kaggle_1p5b_large.yaml"))
    ap.add_argument("--out", type=Path, default=ROOT / "results/kaggle_1p5b_large/gguf_size_expected.json")
    a = ap.parse_args()
    ref = read_json(a.reference)
    ref_p = tensor_params(hf_config(ref["base"]))
    ref_t = tensor_bytes(ref_p)
    overhead = {q: ref["files"][q]["bytes"] - ref_t[q] for q in ("F16", "Q8_0")}
    ref_q8 = ref["files"]["Q8_0"]
    check = {"n_tensors_predicted": ref_p["n_matrix_tensors"] + ref_p["n_vector_tensors"],
             "n_tensors_in_file": ref_q8["n_tensors"],
             "q8_0_tensors_predicted": ref_p["n_matrix_tensors"], "q8_0_tensors_in_file": ref_q8["tensor_types"]["q8_0"]}
    assert check["n_tensors_predicted"] == check["n_tensors_in_file"], check
    assert check["q8_0_tensors_predicted"] == check["q8_0_tensors_in_file"], check
    base = load_config(a.target_config)["model"]["base"]
    p = tensor_params(hf_config(base))
    t = tensor_bytes(p)
    files = {q: {"bytes": t[q] + overhead[q], "MiB": round((t[q] + overhead[q]) / 2**20, 1),
                 "GB": round((t[q] + overhead[q]) / 1e9, 3)} for q in ("F16", "Q8_0")}
    write_json(a.out, {
        "status": "expected (computed); the measured size goes in results/agent-b/gguf_export_<tag>.json once exported",
        "target": {"config": str(Path(a.target_config).relative_to(ROOT)), "base": base, **p},
        "expected_files": files,
        "method": "Q8_0 = 34 bytes per 32 matrix weights, F16 = 2 bytes per matrix weight, 1-D tensors f32, "
                  "plus the non-tensor bytes (metadata, tokenizer, alignment) measured on the reference export",
        "reference": {"file": str(a.reference.relative_to(ROOT)), "base": ref["base"], **ref_p,
                      "tensor_bytes_predicted": ref_t, "file_bytes": {q: ref["files"][q]["bytes"] for q in ("F16", "Q8_0")},
                      "non_tensor_bytes": overhead, "tensor_count_check": check},
    })
    print(json.dumps(files, indent=1), "\nnon-tensor bytes in the reference:", overhead)


if __name__ == "__main__":
    main()
