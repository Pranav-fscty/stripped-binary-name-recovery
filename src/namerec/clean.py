"""Filtering, dedupe hashing and string-leakage masking."""
from __future__ import annotations

import hashlib
import re

from .names import STUB_SECTIONS, is_stub_name, split_name

MASK = "<masked>"

_NORMALISERS = [
    (re.compile(r"\bFUN_[0-9a-fA-F]+\b"), "FUN"),
    (re.compile(r"\bDAT_[0-9a-fA-F]+\b"), "DAT"),
    (re.compile(r"\bLAB_[0-9a-fA-F]+\b"), "LAB"),
    (re.compile(r"\b(?:PTR|s|u)_[A-Za-z0-9_]*_[0-9a-fA-F]{6,}\b"), "DAT"),
    (re.compile(r"\b(local|param|[a-z]{1,3}Stack|[a-z]{1,3}Var|in|unaff|extraout)_[A-Za-z0-9_]+\b"), r"\1"),
    (re.compile(r"\b[a-z]{1,3}Var\d+\b"), "var"),
    (re.compile(r"\b0x[0-9a-fA-F]{5,}\b"), "ADDR"),
]
_STRING_LIT = re.compile(r'"(?:[^"\\\n]|\\.)*"')
_CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.]*)\s*\(")
_COMMENT = re.compile(r"/\*.*?\*/", re.S)


def body_line_count(pseudocode: str) -> int:
    """Non-blank lines strictly between the outermost braces."""
    start, end = pseudocode.find("{"), pseudocode.rfind("}")
    if start < 0 or end <= start:
        return 0
    return sum(1 for line in pseudocode[start + 1:end].splitlines() if line.strip())


def is_stub_function(fn: dict, label: str | None) -> bool:
    """Compiler/runtime stubs: PLT thunks, CRT helpers, .cold fragments, externals."""
    if fn.get("is_thunk") or fn.get("is_external"):
        return True
    if fn.get("section") in STUB_SECTIONS:
        return True
    return is_stub_name(label) or is_stub_name(fn.get("name"))


def normalize_for_dedupe(pseudocode: str) -> str:
    text = pseudocode
    for rx, repl in _NORMALISERS:
        text = rx.sub(repl, text)
    return " ".join(text.split())


def dedupe_hash(pseudocode: str) -> str:
    return hashlib.sha1(normalize_for_dedupe(pseudocode).encode()).hexdigest()


def _leak_tokens(tokens: list[str], min_len: int = 3) -> list[str]:
    return [t for t in dict.fromkeys(tokens) if len(t) >= min_len]


def string_leaks(text: str, tokens: list[str]) -> bool:
    low = text.lower()
    return any(t in low for t in _leak_tokens(tokens))


def leaked_tokens(strings: list[str], pseudocode: str, tokens: list[str]) -> list[str]:
    """Name subtokens (len >= 3) that occur inside any string literal of the function."""
    hay = " ".join(strings).lower() + " " + " ".join(_STRING_LIT.findall(pseudocode)).lower()
    return [t for t in _leak_tokens(tokens) if t in hay]


def mask_record(rec: dict) -> dict:
    """Copy of ``rec`` where every string literal containing a name subtoken is replaced."""
    tokens = rec["tokens"]
    out = dict(rec)
    out["strings"] = [MASK if string_leaks(s, tokens) else s for s in rec["strings"]]
    out["pseudocode"] = _STRING_LIT.sub(
        lambda m: f'"{MASK}"' if string_leaks(m.group(0), tokens) else m.group(0), rec["pseudocode"]
    )
    return out


def called_identifiers(pseudocode: str) -> set[str]:
    """Identifiers used in call/definition position, ignoring strings and comments."""
    text = _STRING_LIT.sub('""', _COMMENT.sub(" ", pseudocode))
    return set(_CALL.findall(text))


def name_tokens(name: str) -> list[str]:
    return split_name(name)
