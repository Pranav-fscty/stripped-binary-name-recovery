"""Config loading and path helpers. Everything scale-related lives in the YAML."""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    catalog_path = path.parent / cfg.get("catalog", "projects.yaml")
    catalog = yaml.safe_load(catalog_path.read_text())["projects"]
    by_name = {p["name"]: p for p in catalog}
    missing = [n for n in cfg["projects"] if n not in by_name]
    if missing:
        raise KeyError(f"projects not in catalog: {missing}")
    cfg["project_defs"] = [by_name[n] for n in cfg["projects"]]
    cfg["_path"] = str(path)
    return cfg


def variants(cfg: dict) -> list[tuple[str, str]]:
    b = cfg["build"]
    opts = list(b["opt_levels"]) + list(b.get("extra_opt_levels") or [])
    return [(c, o) for c in b["compilers"] for o in opts]


class Paths:
    """All on-disk locations. Build/decompile caches are shared between configs."""

    def __init__(self, cfg: dict, root: Path | None = None):
        self.root = Path(root or ROOT)
        self.name = cfg["name"]
        # `data_from: <other config>` reuses that config's dataset and frozen split, so several
        # training runs can be compared on exactly the same test set.
        self.data_name = cfg.get("data_from") or self.name
        # Optional `dirs:` overrides (relative to the repo root) keep a large corpus apart from the
        # default data/ and builds/ trees: {data, builds, results, split_file}.
        d = cfg.get("dirs") or {}
        data = self.root / d.get("data", "data")
        self.corpus = data / "corpus"
        self.builds = self.root / d.get("builds", "builds")
        self.decompiled = data / "decompiled"
        self.ghidra_tmp = data / "ghidra_tmp"
        self.dataset = data / self.data_name / "dataset"
        self.models = self.root / "models" / self.name
        self.activations = self.root / "activations" / self.name
        self.results = self.root / d.get("results", f"results/{self.name}")
        self.split_file = self.root / d.get("split_file", f"splits/{self.data_name}.json")

    def binary(self, project: str, target: str, compiler: str, opt: str, stripped: bool) -> Path:
        d = self.builds / project / target / f"{compiler}-{opt}"
        return d / (f"{target}.stripped" if stripped else target)

    def decompiled_json(self, project: str, target: str, compiler: str, opt: str) -> Path:
        return self.decompiled / project / f"{target}__{compiler}-{opt}.json"


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


@contextmanager
def stage_timer(paths: Paths, stage: str):
    """Record wall-clock seconds per pipeline stage in results/<cfg>/timings.json."""
    t0 = time.monotonic()  # not wall-clock: a VM/laptop suspend must not count as stage time
    yield
    f = paths.results / "timings.json"
    data = read_json(f) if f.exists() else {}
    data[stage] = round(time.monotonic() - t0, 1)
    write_json(f, data)
