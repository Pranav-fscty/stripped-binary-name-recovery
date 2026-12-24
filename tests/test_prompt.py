from namerec.prompt import SYSTEM, build_messages, build_prompt, build_user_message

MCFG = {"max_imports": 2, "max_strings": 2, "max_string_chars": 5, "max_code_tokens": 4}


class FakeTok:
    """Whitespace tokenizer with a ChatML-like template."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def decode(self, ids):
        return " ".join(ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def test_user_message_layout():
    msg = build_user_message("void FUN_1(void){}", ["malloc", "free", "puts"], ["abcdefgh", "x", "y"], MCFG)
    assert msg.startswith("Imports called: malloc, free\nStrings: 'abcde', 'x'\nPseudocode:\n")
    assert msg.endswith("\n\nFunction name:")
    assert "puts" not in msg and "'y'" not in msg


def test_empty_fields():
    msg = build_user_message("code", [], [], MCFG)
    assert "Imports called: none" in msg and "Strings: none" in msg


def test_code_truncated_to_token_budget():
    msg = build_user_message("a b c d e f g", [], [], MCFG, FakeTok())
    assert "a b c d\n/* ... truncated ... */" in msg and " e f" not in msg


def test_prompt_ends_at_assistant_turn_and_has_no_label():
    rec = {"pseudocode": "int FUN_1(void){return 1;}", "imports": [], "strings": [],
           "name": "secret_name", "target_name": "secret_name"}
    p = build_prompt(FakeTok(), rec, {})
    assert p.endswith("<|im_start|>assistant\n")
    assert "secret_name" not in p
    assert build_messages(rec, {})[0] == {"role": "system", "content": SYSTEM}
