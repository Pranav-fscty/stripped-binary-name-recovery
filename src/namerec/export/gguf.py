"""Export pipeline: LoRA adapter -> merged fp16 HF model (CPU) -> F16 GGUF -> Q8_0 / Q4_K_M GGUF.

Run:  python -m namerec.export.gguf [--export-config configs/export.yaml] [--adapter DIR] [--tag NAME]
Writes results/agent-b/gguf_export.json (file sizes, sha256, tool versions, timings).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..config import ROOT, write_json
from .settings import ExportSettings, set_cpu_threads


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def file_info(path: Path) -> dict:
    size = dir_size(path) if path.is_dir() else path.stat().st_size
    info = {"path": rel(path), "bytes": size, "MiB": round(size / 2**20, 2)}
    if path.is_file():
        info["sha256"] = sha256(path)
    return info


def merge_adapter(s: ExportSettings) -> Path:
    """Base model (full precision, CPU) + LoRA -> merge_and_unload -> fp16 safetensors + tokenizer.

    The adapter was trained on a 4-bit NF4 base (QLoRA); merging into the unquantised base is the
    standard export path and is what `make gguf-parity` checks against transformers+adapter on CPU.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = s.merged_dir
    if (out / "model.safetensors").exists() and (out / "adapter_source.json").exists():
        src = json.loads((out / "adapter_source.json").read_text())
        if src.get("adapter") == str(s.adapter) and src.get("adapter_mtime") == _adapter_mtime(s.adapter):
            print(f"[gguf] merged model up to date: {out}")
            return out
    if not (s.adapter / "adapter_config.json").exists():
        raise SystemExit(f"no LoRA adapter at {s.adapter} (set source.models.<tag>.adapter in configs/export.yaml or GGUF_ADAPTER=)")
    mcfg = s.mcfg
    print(f"[gguf] merging {s.adapter} into {mcfg['base']} on CPU")
    base = AutoModelForCausalLM.from_pretrained(mcfg["base"], revision=mcfg.get("revision", "main"),
                                                dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, str(s.adapter)).merge_and_unload()
    merged = merged.to(getattr(torch, s.raw["export"].get("merged_dtype", "float16")))
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    merged.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(mcfg["base"], revision=mcfg.get("revision", "main")).save_pretrained(out)
    (out / "adapter_source.json").write_text(json.dumps(
        {"adapter": str(s.adapter), "adapter_mtime": _adapter_mtime(s.adapter), "base": mcfg["base"]}, indent=2))
    return out


def _adapter_mtime(adapter: Path) -> float:
    return max(p.stat().st_mtime for p in adapter.iterdir() if p.is_file())


def llama_tool(s: ExportSettings, name: str) -> Path:
    exe = s.llama_dir / "build" / "bin" / name
    if not exe.exists():
        raise SystemExit(f"{exe} missing: run `make llama-cpp` (builds llama.cpp {s.llama_tag} in {s.llama_dir})")
    return exe


def check_llama_tag(s: ExportSettings) -> str:
    try:
        tag = subprocess.run(["git", "-C", str(s.llama_dir), "describe", "--tags", "--exact-match"],
                             capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        tag = "unknown"
    if tag != s.llama_tag:
        raise SystemExit(f"{s.llama_dir} is at {tag}, configs/export.yaml pins {s.llama_tag}")
    return tag


def convert(s: ExportSettings, merged: Path) -> Path:
    out = s.gguf_path("F16")
    env = dict(os.environ, PYTHONPATH=f"{s.llama_dir / 'gguf-py'}:{os.environ.get('PYTHONPATH', '')}",
               CUDA_VISIBLE_DEVICES="")
    cmd = [sys.executable, str(s.llama_dir / "convert_hf_to_gguf.py"), str(merged), "--outtype", "f16",
           "--outfile", str(out)]
    print("[gguf]", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)
    return out


def quantize(s: ExportSettings, f16: Path, quant: str) -> Path:
    out = s.gguf_path(quant)
    cmd = [str(llama_tool(s, "llama-quantize")), str(f16), str(out), quant,
           str(s.raw["export"].get("quantize_threads", 4))]
    print("[gguf]", " ".join(cmd))
    log = subprocess.run(cmd, check=True, capture_output=True, text=True)
    (out.with_suffix(".quantize.log")).write_text(log.stdout + log.stderr)
    return out


def quantize_summary(log_text: str) -> dict:
    """What llama-quantize actually did: bits per weight, tensors that could not get the requested
    k-quant type (row size not a multiple of 256 -- Qwen2.5-0.5B's hidden size is 896) and fell back,
    and the resulting tensor-type mix."""
    import re
    from collections import Counter

    out: dict = {}
    m = re.search(r"WARNING: (\d+) of (\d+) tensor\(s\) required fallback quantization", log_text)
    total = re.findall(r"^\[\s*\d+/\s*(\d+)\]", log_text, flags=re.M)
    out["fallback_tensors"] = int(m.group(1)) if m else 0
    out["n_tensors"] = int(m.group(2)) if m else (int(total[-1]) if total else None)
    m = re.search(r"quant size\s*=\s*([\d.]+) MiB \(([\d.]+) BPW\)", log_text)
    if m:
        out["bits_per_weight"] = float(m.group(2))
    types = Counter()
    for line in log_text.splitlines():
        if not line.startswith("["):
            continue
        m = re.search(r"converting to (\w+)", line) or re.search(r"type =\s*(\w+), size", line)
        if m:
            types[m.group(1)] += 1
    out["tensor_types"] = dict(sorted(types.items()))
    return out


def run(s: ExportSettings, quants: list[str] | None = None) -> dict:
    set_cpu_threads(int(s.raw["export"].get("quantize_threads", 4)))
    tag = check_llama_tag(s)
    llama_tool(s, "llama-quantize")
    timings = {}
    t0 = time.time()
    merged = merge_adapter(s)
    timings["merge_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    f16 = convert(s, merged)
    timings["convert_s"] = round(time.time() - t0, 1)
    files = {"merged_hf_fp16": file_info(merged), "F16": file_info(f16)}
    for q in quants or s.raw["export"]["quants"]:
        t0 = time.time()
        out = quantize(s, f16, q)
        timings[f"quantize_{q}_s"] = round(time.time() - t0, 1)
        files[q] = file_info(out)
        files[q].update(quantize_summary(out.with_suffix(".quantize.log").read_text()))
    for k, v in files.items():
        v["ratio_vs_F16"] = round(v["bytes"] / files["F16"]["bytes"], 4)
    result = {**s.describe(), "llama_cpp_tag_checked": tag, "files": files, "timings": timings,
              "note": "merged on CPU in fp32, saved fp16; GGUF converted with llama.cpp convert_hf_to_gguf.py "
                      "(--outtype f16) and quantised with llama-quantize from the pinned tag."}
    write_json(s.result_file("gguf_export"), result)
    print("[gguf]", json.dumps({k: v["MiB"] for k, v in files.items()}))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-config", default="configs/export.yaml")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--quants", nargs="*", default=None, help="default: export.quants in the config")
    a = ap.parse_args()
    run(ExportSettings(a.export_config, adapter=a.adapter or None, tag=a.tag or None), a.quants)


if __name__ == "__main__":
    main()
