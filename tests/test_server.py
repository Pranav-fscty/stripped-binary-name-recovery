from fastapi.testclient import TestClient

from server.app import create_app


class FakePredictor:
    def __init__(self):
        self.calls = []

    def predict(self, pseudocode, imports, strings):
        self.calls.append((pseudocode, imports, strings))
        return ("parse_value", -0.25) if "parse" in pseudocode else ("", float("-inf"))


def client():
    fake = FakePredictor()
    return TestClient(create_app(fake)), fake


def test_health():
    c, _ = client()
    assert c.get("/health").json() == {"status": "ok"}


def test_predict_contract():
    c, fake = client()
    r = c.post("/predict", json={"pseudocode": "void FUN_1(){parse();}", "imports": ["puts"], "strings": ["s"]})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"name", "confidence"}
    assert body["name"] == "parse_value" and isinstance(body["confidence"], float)
    assert body["confidence"] == -0.25
    assert fake.calls == [("void FUN_1(){parse();}", ["puts"], ["s"])]


def test_optional_fields_default_to_empty():
    c, fake = client()
    assert c.post("/predict", json={"pseudocode": "parse"}).status_code == 200
    assert fake.calls[0][1:] == ([], [])


def test_infinite_confidence_is_json_safe():
    c, _ = client()
    body = c.post("/predict", json={"pseudocode": "nothing"}).json()
    assert body["name"] == "" and body["confidence"] < -1e6


def test_validation_errors():
    c, _ = client()
    assert c.post("/predict", json={}).status_code == 422
    assert c.post("/predict", json={"pseudocode": ""}).status_code == 422
    assert c.post("/predict", json={"pseudocode": "x", "imports": "notalist"}).status_code == 422


# ---------------------------------------------------------------------------------------------
# llama.cpp backend (namerec.export.llama_backend) and backend selection (server.app.build_predictor)
# ---------------------------------------------------------------------------------------------
import math
import os
from pathlib import Path

import numpy as np
import pytest

from namerec.export import llama_backend as lb
from namerec.prompt import build_messages

MCFG = {"max_imports": 20, "max_strings": 10, "max_string_chars": 80, "max_code_tokens": 1024,
        "max_new_tokens": 4}
SPECIAL = {b"<|im_end|>": 9, b"<|endoftext|>": 8}


class FakeEngine:
    """Byte tokenizer (ids 0-5) + two stop tokens; next-token logits depend on the last token only."""

    def __init__(self, table):
        self.table = {k: np.asarray(v, dtype=float) for k, v in table.items()}
        self.ctx: list[int] = []
        self.evals = 0

    def tokenize(self, text, special):
        if special and text in SPECIAL:
            return [SPECIAL[text]]
        return [b % 6 for b in text]

    def detokenize(self, ids, special=False):
        return "".join("abcdef"[i] if i < 6 else ("" if not special else "<s>") for i in ids).encode()

    def reset(self):
        self.ctx = []

    def eval_last_logits(self, ids):
        self.evals += 1
        self.ctx += list(ids)
        return self.table[self.ctx[-1]].copy()


def log_softmax(x):
    x = np.asarray(x, dtype=float)
    return x - (x.max() + math.log(np.exp(x - x.max()).sum()))


def test_greedy_stops_and_scores_mean_logprob():
    row = [0.0] * 10
    table = {i: list(row) for i in range(10)}
    table[0] = [0, 0, 3.0, 0, 0, 0, 0, 0, 0, 1.0]    # after prompt "0": -> 2
    table[2] = [0, 0, 0, 2.5, 0, 0, 0, 0, 0, 1.0]    # 2 -> 3
    table[3] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 4.0]      # 3 -> <|im_end|>
    eng = FakeEngine(table)
    ids, lps = lb.greedy_decode(eng, [0], 16, {8, 9}, 1.0)
    assert ids == [2, 3]
    assert lps == pytest.approx([log_softmax(table[0])[2], log_softmax(table[2])[3]])


def test_greedy_respects_max_new_tokens():
    table = {i: [0, 5.0, 0, 0, 0, 0, 0, 0, 0, 0] for i in range(10)}
    eng = FakeEngine(table)
    ids, _ = lb.greedy_decode(eng, [0], 3, {8, 9}, 1.0)
    assert ids == [1, 1, 1] and eng.evals == 3  # no wasted forward pass after the last token


def test_repetition_penalty_like_transformers():
    # token 1 is in the prompt: positive logit divided, so 2 wins; negative logits are multiplied
    table = {i: [-1.0] * 10 for i in range(10)}
    table[1] = [-1.0, 2.0, 1.95, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
    table[2] = [-1.0] * 9 + [5.0]
    eng = FakeEngine(table)
    assert lb.greedy_decode(eng, [1], 4, {8, 9}, 1.0)[0][0] == 1
    ids, lps = lb.greedy_decode(eng, [1], 4, {8, 9}, 1.05)
    assert ids == [2]
    pen = np.array(table[1])
    pen[1] /= 1.05
    assert lps[0] == pytest.approx(log_softmax(pen)[2])


def test_chatml_template_matches_qwen_layout():
    msgs = build_messages({"pseudocode": "int f(){}", "imports": ["puts"], "strings": []}, MCFG)
    text = lb.ChatMLTokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert text == (f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n"
                    f"<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n<|im_start|>assistant\n")


def test_chatml_template_equals_hf_tokenizer_if_cached():
    try:
        from transformers import AutoTokenizer

        hf = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen tokenizer not in the local HF cache")
    msgs = build_messages({"pseudocode": "void FUN_1(void){ puts(\"é\"); }", "imports": ["puts"],
                           "strings": ["é", "x'y"]}, MCFG)
    assert lb.ChatMLTokenizer.apply_chat_template(msgs) == hf.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True)


def make_llama_predictor(table):
    return lb.LlamaCppPredictor(MCFG, engine=FakeEngine(table), repetition_penalty=1.0)


def test_llama_predictor_through_api_contract():
    # the prompt ends with "assistant\n"; "\n" is byte 10 -> fake id 4. From there emit "b" (1), then stop.
    table = {i: [0.0] * 10 for i in range(10)}
    table[4] = [0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    table[1] = [0.0] * 9 + [6.0]
    pred = make_llama_predictor(table)
    c = TestClient(create_app(pred))
    body = c.post("/predict", json={"pseudocode": "void FUN_1(){}", "imports": ["puts"]}).json()
    assert set(body) == {"name", "confidence"}
    assert body["name"] == "b"
    assert body["confidence"] == pytest.approx(log_softmax(table[4])[1])


def test_llama_predictor_empty_name_gets_json_safe_confidence():
    table = {i: [0.0] * 9 + [9.0] for i in range(10)}   # immediately <|im_end|>
    c = TestClient(create_app(make_llama_predictor(table)))
    body = c.post("/predict", json={"pseudocode": "x"}).json()
    assert body["name"] == "" and body["confidence"] < -1e6


def test_llama_predictor_records_format_matches_transformers_predictor():
    table = {i: [0.0] * 10 for i in range(10)}
    table[4] = [0.0, 6.0] + [0.0] * 8
    table[1] = [0.0] * 9 + [6.0]
    out = make_llama_predictor(table).predict_records([{"pseudocode": "a", "imports": [], "strings": []}])
    assert set(out[0]) == {"text", "tokens", "confidence"} and out[0]["text"] == "b"


# --- backend selection --------------------------------------------------------------------------
from server import app as server_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Recorder:
    def __init__(self, *a, **kw):
        self.args, self.kwargs = a, kw


def test_default_backend_is_transformers(monkeypatch):
    import namerec.model

    monkeypatch.setattr(namerec.model, "Predictor", Recorder)
    p = server_app.build_predictor(server_app.parse_args(["--config", str(ROOT / "configs/smoke.yaml")]))
    assert isinstance(p, Recorder) and p.kwargs["adapter"].endswith("models/smoke/adapter")


def test_export_config_selects_llama_cpp(monkeypatch):
    monkeypatch.setattr(lb, "LlamaCppPredictor", Recorder)
    p = server_app.build_predictor(server_app.parse_args(
        ["--export-config", str(ROOT / "configs/export.yaml"), "--gguf", "/x/model.gguf", "--threads", "1"]))
    assert isinstance(p, Recorder)
    assert p.args[1] == "/x/model.gguf" and p.kwargs["n_threads"] == 1
    assert p.kwargs["repetition_penalty"] == pytest.approx(1.05)


def test_backend_flag_overrides_export_config(monkeypatch):
    import namerec.model

    monkeypatch.setattr(namerec.model, "Predictor", Recorder)
    p = server_app.build_predictor(server_app.parse_args(
        ["--export-config", str(ROOT / "configs/export.yaml"), "--backend", "transformers"]))
    assert isinstance(p, Recorder) and "adapter" in p.kwargs


def test_llama_backend_requires_export_config():
    with pytest.raises(SystemExit):
        server_app.build_predictor(server_app.parse_args(
            ["--config", str(ROOT / "configs/smoke.yaml"), "--backend", "llama_cpp"]))


def _real_gguf():
    from namerec.export.settings import ExportSettings

    try:
        import llama_cpp  # noqa: F401
    except ImportError:
        return None
    s = ExportSettings(ROOT / "configs/export.yaml")
    env = os.environ.get("NAMEREC_TEST_GGUF")
    paths = [Path(env)] if env else [s.gguf_path(q) for q in ("Q4_K_M", "Q8_0")]  # not every model has both
    return next(((s, p) for p in paths if p.exists()), None)


def test_real_gguf_end_to_end_if_available():
    found = _real_gguf()
    if found is None:
        pytest.skip("llama-cpp-python or exported GGUF not available (make cpu-deps gguf)")
    s, path = found
    pred = lb.LlamaCppPredictor(s.mcfg, path, repetition_penalty=s.repetition_penalty, n_threads=2, n_ctx=2048)
    body = TestClient(create_app(pred)).post("/predict", json={
        "pseudocode": "void FUN_00101000(char *param_1)\n{\n  puts(param_1);\n  return;\n}\n",
        "imports": ["puts"], "strings": []}).json()
    assert set(body) == {"name", "confidence"} and body["confidence"] <= 0


def test_real_gguf_detokenize_long_pieces_if_available():
    """llama-cpp-python 0.3.38's own detokenize corrupts pieces > 32 bytes (long whitespace runs)."""
    found = _real_gguf()
    if found is None:
        pytest.skip("llama-cpp-python or exported GGUF not available (make cpu-deps gguf)")
    s, path = found
    eng = lb.LlamaEngine(path, n_threads=1, n_ctx=256)
    text = "{\n" + " " * 70 + "x = 1;\n" + " " * 200 + "é\t\t\t\t\t\t\t\t\t\t\t\t\t\t\treturn;"
    assert eng.detokenize(eng.tokenize(text.encode(), special=False)).decode() == text
