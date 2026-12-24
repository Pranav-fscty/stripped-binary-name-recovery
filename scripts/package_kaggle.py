#!/usr/bin/env python3
"""Bundle a built dataset into one zip for upload as a private Kaggle dataset.

  python scripts/package_kaggle.py --config configs/mvp.yaml
  python scripts/package_kaggle.py --config configs/large.yaml --root ../snr-corpus

The zip holds:
  dataset/{train,val,test,test_masked}.jsonl   the four files training/eval read
  splits/<data_name>.json                      the frozen project split (provenance only)
  code/namerec-src.tar.gz                      `git archive HEAD` of this repo (unless --no-code);
                                               the notebook installs it when no GitHub token is set
  snr_manifest.json                            config, data name, sha256 + line count per file

Entries get a fixed timestamp and order, so the same inputs give a byte-identical zip (same checksum).
The dataset location is taken from the repo's own namerec.config.Paths, so configs that move the
data (e.g. `data_from:` or a data-directory override) are packaged from wherever they write it.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from namerec.config import Paths, load_config, write_json  # noqa: E402

FILES = ("train", "val", "test", "test_masked")
FIXED_TIME = (2020, 1, 1, 0, 0, 0)
MANIFEST = "snr_manifest.json"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout.decode().strip()


def add(zf: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, data, compresslevel=9)


def build(cfg: dict, data_root: Path, out: Path, with_code: bool) -> dict:
    paths = Paths(cfg, root=data_root)
    entries: dict[str, bytes] = {}
    files_meta = {}
    for f in FILES:
        p = paths.dataset / f"{f}.jsonl"
        if not p.exists():
            raise SystemExit(f"missing {p}: build the dataset first (make data CONFIG={cfg['_path']})")
        b = p.read_bytes()
        entries[f"dataset/{f}.jsonl"] = b
        files_meta[f"dataset/{f}.jsonl"] = {"sha256": sha256_bytes(b), "lines": b.count(b"\n"), "bytes": len(b)}
    if paths.split_file.exists():
        b = paths.split_file.read_bytes()
        name = f"splits/{paths.data_name}.json"
        entries[name] = b
        files_meta[name] = {"sha256": sha256_bytes(b), "bytes": len(b)}
    code_commit = None
    if with_code:
        code_commit = git("rev-parse", "HEAD")
        b = subprocess.run(["git", "archive", "--format=tar.gz", "HEAD"], cwd=ROOT, check=True,
                           capture_output=True).stdout
        entries["code/namerec-src.tar.gz"] = b
        files_meta["code/namerec-src.tar.gz"] = {"sha256": sha256_bytes(b), "bytes": len(b)}
    manifest = {
        "format": 1,
        "source_config": Path(cfg["_path"]).name,
        "data_name": paths.data_name,
        "code_commit": code_commit,
        "code_dirty": bool(with_code and git("status", "--porcelain", "--untracked-files=no")),
        "files": files_meta,
    }
    entries[MANIFEST] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in sorted(entries):
            add(zf, name, entries[name])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buf.getvalue())
    return {
        "zip": str(out), "zip_bytes": out.stat().st_size, "zip_mb": round(out.stat().st_size / 1e6, 3),
        "zip_sha256": sha256_bytes(buf.getvalue()),
        "uncompressed_bytes": sum(len(b) for b in entries.values()),
        "n_records": {f: files_meta[f"dataset/{f}.jsonl"]["lines"] for f in FILES},
        "manifest": manifest,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/mvp.yaml", help="config whose dataset is packaged")
    ap.add_argument("--root", default=str(ROOT),
                    help="repo checkout that holds the built data/ (default: this repo)")
    ap.add_argument("--out", help="zip path (default: data/kaggle_upload/snr-dataset-<data_name>.zip, gitignored)")
    ap.add_argument("--no-code", action="store_true", help="do not bundle the repo source")
    ap.add_argument("--report", help="write the size/checksum report here (JSON)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    data_name = cfg.get("data_from") or cfg["name"]
    out = Path(args.out) if args.out else ROOT / "data" / "kaggle_upload" / f"snr-dataset-{data_name}.zip"
    rep = build(cfg, Path(args.root).resolve(), out.resolve(), not args.no_code)
    if args.report:
        write_json(Path(args.report), {k: v for k, v in rep.items() if k != "zip"} | {"zip_name": out.name})
    print(f"[package] {out}")
    print(f"[package] records: {rep['n_records']}")
    print(f"[package] size: {rep['zip_bytes']} bytes ({rep['zip_mb']} MB), "
          f"uncompressed {rep['uncompressed_bytes']} bytes")
    print(f"[package] sha256: {rep['zip_sha256']}")
    print(f"[package] code: {rep['manifest']['code_commit'] or 'not bundled'}"
          f"{' (working tree has uncommitted changes)' if rep['manifest']['code_dirty'] else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
