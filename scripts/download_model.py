"""Download a published GGUF from Hugging Face into the path `make serve-cpu` reads, and check its sha256.

    make download-model [HF_REPO=user/name] [MODEL_FORCE=1]

Repo id, file name and sha256 come from `release:` in configs/export.yaml. The file is downloaded next to its
destination and gets its final name only after the hash matches. A private repo needs `hf auth login` first.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

from namerec.export.settings import ExportSettings

PLACEHOLDER = "YOUR_HF_USERNAME"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hf_fetch(repo: str, filename: str, revision: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, revision=revision, local_dir=local_dir))


def download(repo: str, filename: str, dest: Path, expected: str, revision: str = "main", force: bool = False,
             fetch=hf_fetch) -> bool:
    """True if a file was downloaded, False if `dest` already holds the expected one."""
    if dest.exists():
        if sha256(dest) == expected:
            print(f"[download] {dest} is already there, sha256 ok")
            return False
        if not force:
            raise SystemExit(f"{dest} exists but is not the published file (sha256 differs), for example your own "
                             "`make gguf` export. Move it away, or replace it with MODEL_FORCE=1.")
    if repo.startswith(PLACEHOLDER):
        raise SystemExit("The model is not published yet: the repo id is a placeholder. Pass HF_REPO=<user>/<name> "
                         "or set release.hf_repo in configs/export.yaml.")
    staging = dest.parent / ".download"      # same file system, so the final rename is atomic
    staging.mkdir(parents=True, exist_ok=True)
    print(f"[download] {filename} from {repo}@{revision}")
    got = fetch(repo, filename, revision, staging)
    actual = sha256(got)
    if actual != expected:
        shutil.rmtree(staging)
        raise SystemExit(f"sha256 mismatch for {filename}: expected {expected}, got {actual}. The download was deleted.")
    os.replace(got, dest)
    shutil.rmtree(staging)
    print(f"[download] sha256 ok -> {dest}")
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-config", default="configs/export.yaml")
    ap.add_argument("--tag", default=None, help="model tag (default: source.tag in the export config)")
    ap.add_argument("--repo", default=None, help="Hugging Face repo id (default: release.hf_repo)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--force", action="store_true", help="replace an existing file with a different sha256")
    a = ap.parse_args(argv)
    s = ExportSettings(a.export_config, tag=a.tag)
    rel = s.raw["release"]
    entry = rel["models"].get(s.tag)
    if entry is None:
        raise SystemExit(f"no published file for {s.tag!r}; available: {', '.join(rel['models'])}")
    download(a.repo or rel["hf_repo"], entry["file"], s.gguf_path(entry["quant"]), entry["sha256"],
             a.revision or rel["revision"], a.force)


if __name__ == "__main__":
    main()
