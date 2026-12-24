"""Model loading and batched greedy generation with a confidence score."""
from __future__ import annotations

import random
from pathlib import Path

from .names import parse_model_output
from .prompt import build_prompt


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def has_gpu() -> bool:
    import torch

    return torch.cuda.is_available()


def compute_dtype():
    """bf16 where the GPU supports it (Ampere and newer, e.g. the RTX 4050), else fp16; fp32 on CPU."""
    import torch

    if not has_gpu():
        return torch.float32
    # including_emulation=False: Turing/Volta (e.g. Kaggle's T4) only emulate bf16, so they get fp16 + loss scaling
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def load_tokenizer(mcfg: dict):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(mcfg["base"], revision=mcfg.get("revision", "main"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_model(mcfg: dict, adapter: str | Path | None = None, for_training: bool = False):
    """Base model (4-bit on GPU when configured) plus an optional LoRA adapter."""
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = {"revision": mcfg.get("revision", "main")}
    gpu = has_gpu()
    if gpu and mcfg.get("load_in_4bit", True):
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype(),
        )
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = compute_dtype()
    model = AutoModelForCausalLM.from_pretrained(mcfg["base"], **kwargs)
    if gpu and "device_map" not in kwargs:
        model = model.to("cuda")
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=for_training)
    if not for_training:
        model.eval()
    return model


class Predictor:
    """Wraps model + tokenizer. ``predict`` returns (name tokens, confidence, raw text)."""

    def __init__(self, mcfg: dict, adapter: str | Path | None = None, model=None, tokenizer=None):
        self.mcfg = mcfg
        self.tokenizer = tokenizer or load_tokenizer(mcfg)
        self.model = model if model is not None else load_model(mcfg, adapter)

    def generate(self, prompts: list[str]) -> list[tuple[str, float]]:
        import torch

        tok, model = self.tokenizer, self.model
        tok.padding_side = "left"
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=self.mcfg.get("max_new_tokens", 16), do_sample=False,
                num_beams=1, output_scores=True, return_dict_in_generate=True,
                pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None,
            )
        new = out.sequences[:, enc["input_ids"].shape[1]:]
        logps = torch.stack([s.float().log_softmax(-1) for s in out.scores], dim=1)
        tok_lp = logps.gather(-1, new.unsqueeze(-1)).squeeze(-1)
        stop_ids = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
        results = []
        for i in range(new.shape[0]):
            ids, lps = [], []
            for t, lp in zip(new[i].tolist(), tok_lp[i].tolist()):
                if t in stop_ids:
                    break
                ids.append(t)
                lps.append(lp)
            conf = sum(lps) / len(lps) if lps else float("-inf")
            results.append((tok.decode(ids, skip_special_tokens=True), conf))
        return results

    def predict_records(self, records: list[dict], desc: str = "") -> list[dict]:
        """Sorted by prompt length for efficient padding; output order matches input."""
        prompts = [build_prompt(self.tokenizer, r, self.mcfg) for r in records]
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        bs = self.mcfg.get("eval_batch_size", 8)
        out: list[dict | None] = [None] * len(prompts)
        for start in range(0, len(order), bs):
            idx = order[start:start + bs]
            for i, (text, conf) in zip(idx, self.generate([prompts[j] for j in idx])):
                out[i] = {"text": text, "tokens": parse_model_output(text), "confidence": conf}
            if desc and (start // bs) % 20 == 0:
                print(f"[{desc}] {min(start + bs, len(order))}/{len(order)}", flush=True)
        return out  # type: ignore[return-value]

    def predict(self, pseudocode: str, imports: list[str] | None = None,
                strings: list[str] | None = None) -> tuple[str, float]:
        rec = {"pseudocode": pseudocode, "imports": imports or [], "strings": strings or []}
        res = self.predict_records([rec])[0]
        conf = res["confidence"] if res["tokens"] else float("-inf")
        return "_".join(res["tokens"]), conf


def fixed_sample(records: list[dict], n: int | None, seed: int) -> list[dict]:
    """Deterministic random subset (stable for a given dataset + seed)."""
    if not n or len(records) <= n:
        return list(records)
    idx = sorted(random.Random(seed).sample(range(len(records)), n))
    return [records[i] for i in idx]
