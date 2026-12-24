"""Function-name normalisation and compiler/runtime stub detection."""
from __future__ import annotations

import re

# Names that come from the C runtime / compiler, never from the project source.
STUB_NAMES = frozenset(
    {
        "_start", "_init", "_fini", "frame_dummy", "register_tm_clones",
        "deregister_tm_clones", "__do_global_dtors_aux", "__do_global_ctors_aux",
        "__libc_csu_init", "__libc_csu_fini", "_dl_relocate_static_pie",
        "__libc_start_main", "__gmon_start__", "__stack_chk_fail_local",
        "call_weak_fn", "__cxa_finalize", "_fini_array", "_init_array", "atexit",
        "__libc_start_call_main", "entry", "_DT_INIT", "_DT_FINI", "_INIT_0", "_FINI_0",
    }
)
STUB_PREFIXES = ("__x86.get_pc_thunk", "__libc_csu_", "_GLOBAL__sub_", "__do_global_", "thunk_")
STUB_SECTIONS = frozenset({".plt", ".plt.got", ".plt.sec", ".init", ".fini"})

_TOKEN_RE = re.compile(r"[A-Z]+(?![a-z])\d*|[A-Z]?[a-z]+\d*|\d+")


def strip_compiler_suffix(name: str) -> tuple[str, bool]:
    """Remove gcc/clang clone suffixes. Returns (base name, is_cold_fragment).

    ``foo.isra.0`` / ``foo.constprop.1`` / ``foo.part.0`` are clones of ``foo``.
    ``foo.cold`` is an out-of-line fragment, not a function of its own.
    """
    base, _, suffix = name.partition(".")
    is_cold = ".cold" in ("." + suffix) if suffix else False
    return base, is_cold


def is_stub_name(name: str | None) -> bool:
    if not name:
        return False
    base, is_cold = strip_compiler_suffix(name)
    if is_cold:
        return True
    return name in STUB_NAMES or base in STUB_NAMES or name.startswith(STUB_PREFIXES)


def split_name(name: str) -> list[str]:
    """Split an identifier into lowercase subtokens (snake_case + camelCase)."""
    base, _ = strip_compiler_suffix(name.strip())
    tokens: list[str] = []
    for part in re.split(r"[^A-Za-z0-9]+", base):
        if part:
            tokens.extend(t.lower() for t in _TOKEN_RE.findall(part))
    return tokens


def normalize_name(name: str) -> str:
    """Canonical target string: lowercase subtokens joined with underscores."""
    return "_".join(split_name(name))


def parse_model_output(text: str) -> list[str]:
    """Turn raw generated text into name subtokens (first identifier-like chunk)."""
    text = text.strip()
    if not text:
        return []
    first = text.splitlines()[0].strip().strip("`'\" ")
    first = re.split(r"[\s(]", first)[0] if first else ""
    return split_name(first)
