import shutil
import subprocess

import pytest

from namerec.label import _pick, elf_to_ghidra_addr, ghidra_labels, read_elf_symbols


def test_pie_address_join():
    # PIE: lowest PT_LOAD vaddr is 0, Ghidra rebases to 0x100000.
    assert elf_to_ghidra_addr(0x1139, 0x100000, 0x0) == 0x101139


def test_non_pie_address_unchanged():
    # ET_EXEC: Ghidra image base == lowest PT_LOAD vaddr.
    assert elf_to_ghidra_addr(0x401126, 0x400000, 0x400000) == 0x401126


def test_unaligned_min_vaddr_is_page_aligned():
    assert elf_to_ghidra_addr(0x401126, 0x400000, 0x400040) == 0x401126


def test_ghidra_labels_applies_base():
    syms = {"min_vaddr": 0, "functions": {0x1139: "foo", 0x1150: "bar"}}
    assert ghidra_labels(syms, 0x100000) == {0x101139: "foo", 0x101150: "bar"}


def test_alias_pick_is_deterministic():
    assert _pick([("zz_alias", "STB_LOCAL"), ("b", "STB_GLOBAL"), ("a", "STB_WEAK")]) == "b"
    assert _pick([("bb", "STB_GLOBAL"), ("aa", "STB_GLOBAL"), ("a_long", "STB_GLOBAL")]) == "aa"


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
@pytest.mark.parametrize("pie", [True, False])
def test_real_elf_symbols(tmp_path, pie):
    src = tmp_path / "t.c"
    src.write_text("#include <stdio.h>\nint helper_fn(int x){return x*3;}\n"
                   "int main(void){printf(\"%d\\n\", helper_fn(2));return 0;}\n")
    out = tmp_path / "t"
    subprocess.run(["gcc", "-O0", "-pie" if pie else "-no-pie", "-fPIE" if pie else "-fno-pie",
                    str(src), "-o", str(out)], check=True)
    syms = read_elf_symbols(out)
    assert "helper_fn" in syms["functions"].values()
    assert "printf" in syms["imports"] and "printf" not in syms["local_names"]
    assert syms["elf_type"] == ("ET_DYN" if pie else "ET_EXEC")
    addr = next(a for a, n in syms["functions"].items() if n == "helper_fn")
    base = 0x100000 if pie else syms["min_vaddr"]
    assert ghidra_labels(syms, base)[addr + (0x100000 if pie else 0)] == "helper_fn"
    stripped = tmp_path / "t.stripped"
    shutil.copy(out, stripped)
    subprocess.run(["strip", "--strip-all", str(stripped)], check=True)
    assert read_elf_symbols(stripped)["functions"] == {}
