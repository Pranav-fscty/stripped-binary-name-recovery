"""Hugging Face release: download checks, and the release files agree with the configs and results."""
import hashlib
import sys

import pytest
import yaml

from namerec.config import ROOT
from namerec.report import render_readme

sys.path.insert(0, str(ROOT / "scripts"))
from download_model import PLACEHOLDER, download  # noqa: E402

GOOD = b"model bytes"
SHA = hashlib.sha256(GOOD).hexdigest()


def fetcher(data):
    def fetch(repo, filename, revision, local_dir):
        p = local_dir / filename
        p.write_bytes(data)
        return p
    return fetch


def no_fetch(*_):
    raise AssertionError("must not download")


def test_download_checks_then_skips(tmp_path):
    dest = tmp_path / "out" / "m.gguf"
    assert download("u/r", "m.gguf", dest, SHA, fetch=fetcher(GOOD))
    assert dest.read_bytes() == GOOD and [p.name for p in dest.parent.iterdir()] == ["m.gguf"]
    assert not download("u/r", "m.gguf", dest, SHA, fetch=no_fetch)


def test_bad_hash_leaves_nothing(tmp_path):
    dest = tmp_path / "m.gguf"
    with pytest.raises(SystemExit, match="sha256 mismatch"):
        download("u/r", "m.gguf", dest, SHA, fetch=fetcher(b"damaged"))
    assert not list(tmp_path.iterdir())


def test_other_file_is_kept_unless_forced(tmp_path):
    dest = tmp_path / "m.gguf"
    dest.write_bytes(b"own export")
    with pytest.raises(SystemExit, match="MODEL_FORCE=1"):
        download("u/r", "m.gguf", dest, SHA, fetch=no_fetch)
    with pytest.raises(SystemExit, match="sha256 mismatch"):
        download("u/r", "m.gguf", dest, SHA, force=True, fetch=fetcher(b"damaged"))
    assert dest.read_bytes() == b"own export"
    assert download("u/r", "m.gguf", dest, SHA, force=True, fetch=fetcher(GOOD))
    assert dest.read_bytes() == GOOD


def test_placeholder_repo_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not published yet"):
        download(f"{PLACEHOLDER}/x", "m.gguf", tmp_path / "m.gguf", SHA, fetch=no_fetch)


def test_release_files_match_configs_and_results():
    export = yaml.safe_load((ROOT / "configs/export.yaml").read_text())
    pipeline = yaml.safe_load((ROOT / export["pipeline_config"]).read_text())
    excerpt = yaml.safe_load((ROOT / "release/hf/export_config.yaml").read_text())
    for k, v in excerpt["model"].items():
        assert pipeline["model"][k] == v, k
    for section in ("generation", "serve", "llama_cpp"):
        for k, v in excerpt[section].items():
            assert export[section][k] == v, (section, k)
    assert excerpt["plugin"]["thresholds"]["large_full"] == export["plugin"]["thresholds"]["large_full"]
    listing = (ROOT / "release/hf/FILES.md").read_text()
    for entry in export["release"]["models"].values():
        assert entry["file"] in listing and entry["sha256"] in listing
    card = (ROOT / "release/hf/README.md").read_text()
    assert render_readme().split("\n\n")[0] in card
