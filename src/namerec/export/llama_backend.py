"""llama.cpp (GGUF) inference backend with the same interface as ``namerec.model.Predictor``.

No torch / transformers needed at serving time: the prompt is built with the same
``namerec.prompt.build_prompt`` code as training, through a small tokenizer adapter that uses the
GGUF's own vocabulary and Qwen2.5's ChatML template (checked token-for-token against the HF
tokenizer in ``make gguf-parity``).

Decoding replicates transformers' ``generate`` as called by ``Predictor.generate``: greedy, the
model's generation_config ``repetition_penalty`` applied to every token already in the sequence
(prompt included), stop at <|im_end|> / <|endoftext|>, at most ``max_new_tokens``.
confidence = mean log-probability (of the penalised distribution, like transformers' processed
``scores``) of the generated tokens before the stop token; -inf if none.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from ..names import parse_model_output
from ..prompt import build_prompt

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


class Engine(Protocol):
    """The minimal model surface the decoder needs (a fake one is used in the unit tests)."""

    def tokenize(self, text: bytes, special: bool) -> list[int]: ...
    def detokenize(self, ids: Sequence[int], special: bool = False) -> bytes: ...
    def reset(self) -> None: ...
    def eval_last_logits(self, ids: Sequence[int]) -> np.ndarray: ...


class LlamaEngine:
    """llama_cpp.Llama with last-position logits only (logits_all=False keeps memory at n_ctx x KV,
    not n_ctx x 152k-vocab)."""

    def __init__(self, gguf: str | Path, n_threads: int = 4, n_ctx: int = 4096, n_batch: int = 512):
        from llama_cpp import Llama

        self.path = str(gguf)
        self.llm = Llama(model_path=self.path, n_ctx=n_ctx, n_batch=n_batch, n_threads=n_threads,
                         n_threads_batch=n_threads, n_gpu_layers=0, logits_all=False, verbose=False,
                         seed=0)
        self.n_ctx = n_ctx
        self._n_vocab = self.llm.n_vocab()

    def tokenize(self, text: bytes, special: bool) -> list[int]:
        return self.llm.tokenize(text, add_bos=False, special=special)

    def detokenize(self, ids: Sequence[int], special: bool = False) -> bytes:
        """Token pieces concatenated. Not Llama.detokenize: in llama-cpp-python 0.3.38 it uses a fixed
        32-byte buffer and silently returns wrong bytes for longer pieces (Qwen has whitespace-run
        tokens longer than that, common in indented pseudocode)."""
        import ctypes

        import llama_cpp

        vocab = self.llm._model.vocab
        out = bytearray()
        size = 64
        buf = ctypes.create_string_buffer(size)
        for t in ids:
            n = llama_cpp.llama_token_to_piece(vocab, llama_cpp.llama_token(t), buf, size, 0, special)
            if n < 0:  # buffer too small: -n is the required size
                size = -n
                buf = ctypes.create_string_buffer(size)
                n = llama_cpp.llama_token_to_piece(vocab, llama_cpp.llama_token(t), buf, size, 0, special)
            out += buf.raw[:n]
        return bytes(out)

    def reset(self) -> None:
        self.llm.reset()

    def eval_last_logits(self, ids: Sequence[int]) -> np.ndarray:
        if self.llm.n_tokens + len(ids) > self.n_ctx:
            raise ValueError(f"prompt too long for n_ctx={self.n_ctx}: {self.llm.n_tokens + len(ids)} tokens")
        self.llm.eval(list(ids))
        ptr = self.llm._ctx.get_logits()  # logits of the last token of the last batch
        return np.ctypeslib.as_array(ptr, shape=(self._n_vocab,)).astype(np.float64, copy=True)


class ChatMLTokenizer:
    """Just enough of the HF tokenizer API for ``namerec.prompt`` (call, decode, apply_chat_template)."""

    def __init__(self, engine: Engine):
        self.engine = engine

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": self.engine.tokenize(text.encode("utf-8"), special=False)}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        # control tokens render as "" (like HF skip_special_tokens=True, used for the generated name)
        return self.engine.detokenize(ids, special=not skip_special_tokens).decode("utf-8", errors="replace")

    @staticmethod
    def apply_chat_template(messages: list[dict], tokenize: bool = False,
                            add_generation_prompt: bool = True) -> str:
        """Qwen2.5 chat template (no-tools branch), as used by build_prompt (system message first)."""
        assert not tokenize
        out = ""
        if messages[0]["role"] != "system":
            out += "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        for m in messages:
            out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out


def greedy_decode(engine: Engine, prompt_ids: Sequence[int], max_new_tokens: int, stop_ids: set[int],
                  repetition_penalty: float = 1.0) -> tuple[list[int], list[float]]:
    """Greedy decoding with HF-style repetition penalty. Returns (generated ids, their log-probs),
    both excluding the stop token."""
    engine.reset()
    logits = engine.eval_last_logits(prompt_ids)
    seen = np.zeros(logits.shape[0], dtype=bool)
    seen[np.asarray(prompt_ids, dtype=np.int64)] = True
    ids: list[int] = []
    lps: list[float] = []
    for step in range(max_new_tokens):
        x = logits
        if repetition_penalty != 1.0:
            x = x.copy()
            v = x[seen]
            x[seen] = np.where(v > 0, v / repetition_penalty, v * repetition_penalty)
        tok = int(np.argmax(x))
        m = x.max()
        lp = float(x[tok] - (m + math.log(np.exp(x - m).sum())))
        if tok in stop_ids:
            break
        ids.append(tok)
        lps.append(lp)
        seen[tok] = True
        if step + 1 < max_new_tokens:
            logits = engine.eval_last_logits([tok])
    return ids, lps


class LlamaCppPredictor:
    """Drop-in for namerec.model.Predictor (predict_records / predict) on a GGUF file."""

    def __init__(self, mcfg: dict, gguf: str | Path | None = None, repetition_penalty: float = 1.0,
                 engine: Engine | None = None, n_threads: int = 4, n_ctx: int = 4096, n_batch: int = 512):
        self.mcfg = mcfg
        self.engine = engine if engine is not None else LlamaEngine(gguf, n_threads, n_ctx, n_batch)
        self.tokenizer = ChatMLTokenizer(self.engine)
        self.repetition_penalty = repetition_penalty
        self.max_new_tokens = mcfg.get("max_new_tokens", 16)
        self.stop_ids = set()
        for s in STOP_TOKENS:
            t = self.engine.tokenize(s.encode(), special=True)
            if len(t) == 1:
                self.stop_ids.add(t[0])
        if not self.stop_ids:
            raise ValueError("model has none of the stop tokens " + ", ".join(STOP_TOKENS))
        self.last_timing: dict = {}

    def prompt_ids(self, rec: dict) -> list[int]:
        return self.engine.tokenize(build_prompt(self.tokenizer, rec, self.mcfg).encode("utf-8"), special=True)

    def generate_ids(self, prompt_ids: Sequence[int]) -> tuple[str, float]:
        t0 = time.perf_counter()
        ids, lps = greedy_decode(self.engine, prompt_ids, self.max_new_tokens, self.stop_ids,
                                 self.repetition_penalty)
        self.last_timing = {"seconds": time.perf_counter() - t0, "n_prompt": len(prompt_ids), "n_gen": len(ids)}
        conf = sum(lps) / len(lps) if lps else float("-inf")
        return self.tokenizer.decode(ids), conf

    def predict_one(self, rec: dict) -> dict:
        text, conf = self.generate_ids(self.prompt_ids(rec))
        return {"text": text, "tokens": parse_model_output(text), "confidence": conf}

    def predict_records(self, records: list[dict], desc: str = "") -> list[dict]:
        out = []
        for i, r in enumerate(records):
            out.append(self.predict_one(r))
            if desc and i % 50 == 0:
                print(f"[{desc}] {i + 1}/{len(records)}", flush=True)
        return out

    def predict(self, pseudocode: str, imports: list[str] | None = None,
                strings: list[str] | None = None) -> tuple[str, float]:
        res = self.predict_one({"pseudocode": pseudocode, "imports": imports or [], "strings": strings or []})
        conf = res["confidence"] if res["tokens"] else float("-inf")
        return "_".join(res["tokens"]), conf
