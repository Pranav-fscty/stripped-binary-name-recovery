from pathlib import Path

import pytest

from namerec.build import compile_command, expand_sources
from namerec.config import load_config, variants

ROOT = Path(__file__).resolve().parents[1]


def test_compile_command_keeps_symbols_and_is_reproducible():
    cmd = compile_command({"include_dirs": ["inc"], "defines": ["A=1"], "libs": ["m"]}, ["a.c"], "gcc", "O2", "out")
    assert cmd[:2] == ["gcc", "-O2"]
    assert "-s" not in cmd and "-g" not in cmd
    assert "-Iinc" in cmd and "-DA=1" in cmd and cmd[-1] == "-lm"
    assert "-Wl,--build-id=none" in cmd


def test_expand_sources(tmp_path):
    for f in ["a.c", "b.c", "b_test.c"]:
        (tmp_path / f).write_text("")
    assert expand_sources(tmp_path, ["*.c"], ["*_test.c"]) == ["a.c", "b.c"]
    with pytest.raises(FileNotFoundError):
        expand_sources(tmp_path, ["missing.c"], None)


@pytest.mark.parametrize("name", ["smoke", "mvp"])
def test_configs_load_and_pin_commits(name):
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    assert len(cfg["project_defs"]) == len(set(cfg["projects"])) >= 3
    for p in cfg["project_defs"]:
        assert len(p["commit"]) == 40 and p["repo"].startswith("https://github.com/")
    assert set(variants(cfg)) >= {("gcc", "O0"), ("gcc", "O2"), ("clang", "O0"), ("clang", "O2")}


def test_extra_opt_levels_flag():
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg["build"]["extra_opt_levels"] = ["O1", "O3"]
    assert len(variants(cfg)) == 8
