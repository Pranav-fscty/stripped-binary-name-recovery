"""Prompt construction shared by training, evaluation, the server and the SAE study."""
from __future__ import annotations

SYSTEM = (
    "You are a reverse-engineering assistant. You are given the decompiled pseudocode of one "
    "function from a stripped binary. Names like FUN_00101234 are meaningless placeholders. "
    "Reply with only a short descriptive snake_case name that says what the function does. "
    "Never answer with a FUN_ placeholder."
)


def truncate_code(tokenizer, pseudocode: str, max_tokens: int) -> str:
    ids = tokenizer(pseudocode, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return pseudocode
    return tokenizer.decode(ids[:max_tokens]) + "\n/* ... truncated ... */"


def build_user_message(pseudocode: str, imports: list[str], strings: list[str], mcfg: dict,
                       tokenizer=None) -> str:
    imports = list(imports)[: mcfg.get("max_imports", 20)]
    cap = mcfg.get("max_string_chars", 80)
    strings = [s[:cap] for s in list(strings)[: mcfg.get("max_strings", 10)]]
    code = pseudocode.strip()
    if tokenizer is not None:
        code = truncate_code(tokenizer, code, mcfg.get("max_code_tokens", 1024))
    return (
        f"Imports called: {', '.join(imports) if imports else 'none'}\n"
        f"Strings: {', '.join(repr(s) for s in strings) if strings else 'none'}\n"
        f"Pseudocode:\n{code}\n\n"
        "Function name:"
    )


def build_messages(rec: dict, mcfg: dict, tokenizer=None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_user_message(
            rec["pseudocode"], rec.get("imports", []), rec.get("strings", []), mcfg, tokenizer)},
    ]


def build_prompt(tokenizer, rec: dict, mcfg: dict) -> str:
    """Full prompt text ending right where the model must start writing the name."""
    return tokenizer.apply_chat_template(
        build_messages(rec, mcfg, tokenizer), tokenize=False, add_generation_prompt=True
    )
