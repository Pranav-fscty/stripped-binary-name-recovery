"""configs/export.yaml loading and path resolution (Agent B: GGUF export + CPU serving)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from ..config import ROOT, Paths, load_config


def _resolve(p: str | os.PathLike | None, base: Path = ROOT) -> Path | None:
    if p is None:
        return None
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (base / p).resolve()


def set_cpu_threads(n: int) -> None:
    """Cap BLAS/OpenMP/torch threads (CPU budget). Call before heavy imports where possible."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(n)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        import torch

        torch.set_num_threads(n)
    except ImportError:
        pass


class ExportSettings:
    """Typed view of configs/export.yaml. ``adapter`` / ``gguf`` may be overridden (e.g. from make)."""

    def __init__(self, path: str | os.PathLike = ROOT / "configs" / "export.yaml",
                 adapter: str | None = None, tag: str | None = None):
        self.path = Path(path) if Path(path).is_absolute() else _resolve(path)
        self.raw = yaml.safe_load(self.path.read_text())
        r = self.raw
        src = r["source"]
        self.data_root = _resolve(src["data_root"])
        self.default_tag = src["tag"]
        self.tag = tag or os.environ.get("NAMEREC_EXPORT_TAG") or self.default_tag
        # source.models.<tag>: the adapter to export and the original (transformers + LoRA, GPU) evaluation
        # of that adapter, which gguf-eval / gguf-parity compare against. An entry may override keys of the
        # pipeline config's `model:` section (e.g. `base` for an adapter trained on another base model) and
        # generation.repetition_penalty; the data (test sets, benchmark functions) stays the pipeline config's.
        entry = (src.get("models") or {}).get(self.tag, {})
        self.pipeline_cfg = load_config(_resolve(r["pipeline_config"]))
        self.mcfg = {**self.pipeline_cfg["model"], **(entry.get("model") or {})}
        self.seed = self.pipeline_cfg["seed"]
        self.adapter = _resolve(adapter or os.environ.get("NAMEREC_ADAPTER") or entry.get("adapter")
                                or src.get("adapter"), self.data_root)
        default_ref = self.data_root / "results" / self.pipeline_cfg["name"]
        self.reference_predictions = _resolve(entry.get("reference_predictions"), self.data_root) or default_ref
        self.reference_eval = _resolve(entry.get("reference_eval"), self.data_root) or default_ref / "eval.json"
        self.llama_dir = _resolve(r["llama_cpp"]["dir"])
        self.llama_tag = r["llama_cpp"]["tag"]
        self.out_dir = _resolve(r["export"]["out_dir"]) / self.tag
        self.results = _resolve(r["results_dir"])
        self.repetition_penalty = float(entry.get("repetition_penalty", r["generation"]["repetition_penalty"]))
        self.serve = r["serve"]
        self.eval = r["eval"]
        self.bench = r["bench"]

    # --- data (read-only, from the source checkout) ---------------------------------------
    @property
    def data_paths(self) -> Paths:
        return Paths(self.pipeline_cfg, root=self.data_root)

    # --- outputs ----------------------------------------------------------------------------
    @property
    def merged_dir(self) -> Path:
        return self.out_dir / "merged-fp16"

    def gguf_path(self, quant: str) -> Path:
        return self.out_dir / f"namerec-{self.tag}-{quant.lower()}.gguf"

    def result_file(self, name: str, ext: str = "json") -> Path:
        """results/agent-b/<name>_<tag>.<ext>: every result names the model (adapter) it belongs to."""
        return self.results / f"{name}_{self.tag}.{ext}"

    @property
    def scratch(self) -> Path:
        """Gitignored working dir for Ghidra projects etc. (inside this checkout's data/)."""
        return ROOT / "data" / "agent-b"

    def serve_gguf(self) -> Path:
        return _resolve(self.serve.get("gguf")) or self.gguf_path(self.serve.get("quant", "Q8_0"))

    @property
    def rename_threshold(self) -> float:
        """Plugin threshold for this model on the llama.cpp backend (plugin.thresholds.<tag> in export.yaml)."""
        tuned = ((self.raw.get("plugin") or {}).get("thresholds") or {}).get(self.tag)
        return float(self.pipeline_cfg["plugin"]["confidence_threshold"] if tuned is None else tuned)

    def llama_kwargs(self, n_threads: int | None = None) -> dict:
        s = self.serve
        return {"n_threads": n_threads or s.get("n_threads", 4), "n_ctx": s.get("n_ctx", 4096),
                "n_batch": s.get("n_batch", 512)}

    def describe(self) -> dict:
        return {"export_config": str(self.path.relative_to(ROOT)) if self.path.is_relative_to(ROOT) else str(self.path),
                "pipeline_config": self.raw["pipeline_config"], "adapter": str(self.adapter),
                "reference_eval": str(self.reference_eval),
                "tag": self.tag, "llama_cpp_tag": self.llama_tag, "base": self.mcfg["base"]}
