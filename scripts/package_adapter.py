#!/usr/bin/env python3
"""Bundle a trained LoRA adapter into one zip for upload as a private Kaggle dataset.

Used by the eval-only mode of notebooks/train_kaggle.ipynb (a config with `eval_only.adapter_from: <tag>`),
e.g. the same-hardware check of large_full on a T4 (configs/kaggle_large_full_t4.yaml, docs/KAGGLE.md):

  python scripts/package_adapter.py --tag large_full      (= make package-adapter ADAPTER_TAG=large_full)

The zip holds models/<tag>/adapter/* (the path the notebook searches for) and snr_adapter_manifest.json
with the sha256 of every file, which the notebook checks. Entries get a fixed timestamp and order, so the
same adapter gives a byte-identical zip. The manifest is not named snr_manifest.json, so the notebook never
mistakes this input for the dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from package_kaggle import add, git, sha256_bytes  # noqa: E402

from namerec.config import write_json  # noqa: E402

MANIFEST = "snr_adapter_manifest.json"
REQUIRED = ("adapter_config.json", "adapter_model.safetensors")


def build(tag: str, adapter_dir: Path, out: Path) -> dict:
    files = sorted(p for p in adapter_dir.iterdir() if p.is_file())
    missing = [r for r in REQUIRED if not (adapter_dir / r).exists()]
    if missing:
        raise SystemExit(f"{adapter_dir}: missing {missing}")
    manifest = {"tag": tag, "adapter_dir": f"models/{tag}/adapter",
                "base_model": json.loads((adapter_dir / "adapter_config.json").read_text()).get("base_model_name_or_path"),
                "code_commit": git("rev-parse", "HEAD"), "files": {}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for p in files:
            data = p.read_bytes()
            name = f"models/{tag}/adapter/{p.name}"
            manifest["files"][name] = {"bytes": len(data), "sha256": sha256_bytes(data)}
            add(zf, name, data)
        add(zf, MANIFEST, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buf.getvalue())
    return {"zip": str(out.relative_to(ROOT) if out.is_relative_to(ROOT) else out), "zip_bytes": out.stat().st_size,
            "zip_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), **manifest}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="models/<tag>/adapter is packaged")
    ap.add_argument("--adapter", help="adapter directory (default models/<tag>/adapter)")
    ap.add_argument("--out", help="default data/kaggle_upload/snr-adapter-<tag>.zip")
    ap.add_argument("--report", help="default results/agent-d/package_adapter_<tag>.json")
    a = ap.parse_args()
    adapter = Path(a.adapter) if a.adapter else ROOT / "models" / a.tag / "adapter"
    out = Path(a.out) if a.out else ROOT / "data" / "kaggle_upload" / f"snr-adapter-{a.tag.replace('_', '-')}.zip"
    rep = build(a.tag, adapter, out)
    write_json(Path(a.report) if a.report else ROOT / "results" / "agent-d" / f"package_adapter_{a.tag}.json", rep)
    print(f"{rep['zip']}  {rep['zip_bytes']:,} bytes  sha256 {rep['zip_sha256']}")


if __name__ == "__main__":
    main()
