"""Ground-truth names from the UNSTRIPPED binary's symbol table, joined by address."""
from __future__ import annotations

from pathlib import Path

from elftools.elf.elffile import ELFFile

PAGE = 0x1000


def elf_to_ghidra_addr(st_value: int, ghidra_image_base: int, min_load_vaddr: int) -> int:
    """Map an ELF symbol value to the address Ghidra shows.

    Ghidra loads the lowest PT_LOAD segment at its image base. For PIE (ET_DYN) binaries the
    lowest vaddr is 0 and Ghidra picks a base (0x100000 by default), so
    ``ghidra = image_base + st_value``. For non-PIE (ET_EXEC) the image base equals the lowest
    vaddr, so the offset is 0 and addresses are unchanged.
    """
    return st_value + (ghidra_image_base - (min_load_vaddr & ~(PAGE - 1)))


def _pick(names: list[tuple[str, str]]) -> str:
    """Deterministic choice among aliases at one address: GLOBAL first, then shortest, then a-z."""
    order = {"STB_GLOBAL": 0, "STB_WEAK": 1, "STB_LOCAL": 2}
    return sorted(names, key=lambda nb: (order.get(nb[1], 3), len(nb[0]), nb[0]))[0][0]


def read_elf_symbols(path: Path) -> dict:
    """Return min_vaddr, functions {st_value: name}, imports, dynamic_exports, local_names."""
    with open(path, "rb") as f:
        elf = ELFFile(f)
        loads = [s["p_vaddr"] for s in elf.iter_segments() if s["p_type"] == "PT_LOAD"]
        min_vaddr = min(loads) if loads else 0
        by_addr: dict[int, list[tuple[str, str]]] = {}
        imports: set[str] = set()
        dyn_exports: set[str] = set()
        for secname in (".symtab", ".dynsym"):
            sec = elf.get_section_by_name(secname)
            if sec is None:
                continue
            for sym in sec.iter_symbols():
                if sym["st_info"]["type"] != "STT_FUNC" or not sym.name:
                    continue
                if sym["st_shndx"] == "SHN_UNDEF":
                    imports.add(sym.name.split("@")[0])
                elif secname == ".dynsym":
                    dyn_exports.add(sym.name.split("@")[0])
                elif secname == ".symtab" and sym["st_value"]:
                    by_addr.setdefault(sym["st_value"], []).append((sym.name, sym["st_info"]["bind"]))
        functions = {addr: _pick(names) for addr, names in by_addr.items()}
        return {
            "min_vaddr": min_vaddr,
            "elf_type": elf["e_type"],
            "functions": functions,
            "imports": imports,
            # functions defined in the binary but still visible after stripping (.dynsym), e.g. a
            # program-defined `error` that interposes the libc symbol of the same name
            "dynamic_exports": dyn_exports,
            "local_names": set(functions.values()) - imports,
        }


def ghidra_labels(symbols: dict, ghidra_image_base: int) -> dict[int, str]:
    """{ghidra address: function name} for every defined function symbol."""
    return {
        elf_to_ghidra_addr(v, ghidra_image_base, symbols["min_vaddr"]): name
        for v, name in symbols["functions"].items()
    }
