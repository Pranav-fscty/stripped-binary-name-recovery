"""Fetch pinned project sources from GitHub (shallow fetch of one commit)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .config import Paths


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def fetch_project(proj: dict, dest: Path) -> Path:
    """Check out exactly ``proj['commit']`` into ``dest``. Idempotent."""
    if (dest / ".git").exists():
        try:
            if _git(["rev-parse", "HEAD"], dest) == proj["commit"]:
                return dest
        except subprocess.CalledProcessError:
            pass
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        _git(["init", "-q"], dest)
        _git(["remote", "add", "origin", proj["repo"]], dest)
    _git(["fetch", "-q", "--depth", "1", "origin", proj["commit"]], dest)
    _git(["-c", "advice.detachedHead=false", "checkout", "-q", "-f", "FETCH_HEAD"], dest)
    head = _git(["rev-parse", "HEAD"], dest)
    if head != proj["commit"]:
        raise RuntimeError(f"{proj['name']}: got {head}, wanted {proj['commit']}")
    return dest


def run(cfg: dict) -> None:
    paths = Paths(cfg)
    for proj in cfg["project_defs"]:
        fetch_project(proj, paths.corpus / proj["name"])
        print(f"[corpus] {proj['name']} @ {proj['commit'][:10]}")
