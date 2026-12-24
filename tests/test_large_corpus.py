"""Tests for the corpus-scaling additions: pinned split, test-protecting dedupe, dirs overrides."""
from pathlib import Path

import pytest

from namerec.config import Paths, load_config
from namerec.split import make_split, remove_cross_split_duplicates

FR = {"train": 0.70, "val": 0.15, "test": 0.15}
ROOT = Path(__file__).resolve().parents[1]


def test_unpinned_split_unchanged_by_pin_support():
    projects = [f"p{i}" for i in range(20)]
    assert make_split(projects, FR, 1234) == make_split(projects, FR, 1234, None)
    assert make_split(projects, FR, 1234) == make_split(projects, FR, 1234, {})


def test_pinned_projects_land_in_their_split():
    projects = [f"p{i}" for i in range(40)]
    s = make_split(projects, FR, 1234, {"test": ["p3", "p7"]})
    assert {"p3", "p7"} <= set(s["test"])
    assert sorted(s["train"] + s["val"] + s["test"]) == sorted(projects)
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (28, 6, 6)
    assert s == make_split(list(reversed(projects)), FR, 1234, {"test": ["p7", "p3"]})


def test_pinned_project_must_exist():
    with pytest.raises(ValueError):
        make_split(["a", "b", "c", "d"], FR, 1, {"test": ["zzz"]})


def test_protect_test_drops_from_train_and_val_instead():
    by = {
        "train": [{"dedupe_hash": "h1"}, {"dedupe_hash": "h2"}],
        "val": [{"dedupe_hash": "h2"}, {"dedupe_hash": "h3"}],
        "test": [{"dedupe_hash": "h1"}, {"dedupe_hash": "h3"}, {"dedupe_hash": "h4"}],
    }
    removed = remove_cross_split_duplicates(by, protect_test=True)
    hashes = {k: [r["dedupe_hash"] for r in v] for k, v in by.items()}
    assert hashes == {"train": ["h2"], "val": [], "test": ["h1", "h3", "h4"]}
    assert removed["train_in_test"] == 1 and removed["val_in_test"] == 1
    assert removed["val_in_train"] == 1 and removed["test_in_train_or_val"] == 0


def test_test_first_projects_win_internal_ties():
    by = {
        "train": [], "val": [],
        "test": [{"id": "a/1", "project": "a", "dedupe_hash": "h"},
                 {"id": "z/1", "project": "z", "dedupe_hash": "h"}],
    }
    remove_cross_split_duplicates(by, protect_test=True, test_first=["z"])
    assert [r["id"] for r in by["test"]] == ["z/1"]


def test_dirs_override_paths():
    cfg = {"name": "large", "dirs": {"data": "data_large", "builds": "builds_large",
                                     "results": "results/agent-c", "split_file": "splits/large/split.json"}}
    p = Paths(cfg, root=Path("/r"))
    assert p.corpus == Path("/r/data_large/corpus") and p.builds == Path("/r/builds_large")
    assert p.dataset == Path("/r/data_large/large/dataset")
    assert p.results == Path("/r/results/agent-c") and p.split_file == Path("/r/splits/large/split.json")
    d = Paths({"name": "mvp"}, root=Path("/r"))
    assert (d.corpus, d.builds, d.results, d.split_file) == (
        Path("/r/data/corpus"), Path("/r/builds"), Path("/r/results/mvp"), Path("/r/splits/mvp.json"))


def test_large_config_pins_mvp_test_projects():
    path = ROOT / "configs" / "large.yaml"
    if not path.exists():
        pytest.skip("large config not written yet")
    cfg = load_config(path)
    mvp = load_config(ROOT / "configs" / "mvp.yaml")
    import json
    mvp_test = json.loads((ROOT / "splits" / "mvp.json").read_text())["test"]
    assert sorted(cfg["split"]["pin"]["test"]) == sorted(mvp_test)
    assert set(mvp_test) <= set(cfg["projects"])
    assert len(cfg["project_defs"]) == len(set(cfg["projects"])) >= 150
    assert all(len(p["commit"]) == 40 and p.get("license") for p in cfg["project_defs"])
    assert set(mvp["projects"]) <= set(cfg["projects"])
