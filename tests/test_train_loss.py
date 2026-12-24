"""The training/validation loss must cover the target-name tokens (+ end of turn) and nothing else."""
import pytest
import torch
from test_prompt import FakeTok

from namerec.prompt import build_prompt
from namerec.train import collate, encode_example, target_only_loss

END = "<|im_end|>"


class IdTok(FakeTok):
    """FakeTok with integer ids; the end-of-turn marker is always its own token, as in Qwen's tokenizer."""

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def __call__(self, text, add_special_tokens=False):
        words = text.replace("_", " _").replace("<|im _end|>", f" {END} ").split()
        return {"input_ids": [self.vocab.setdefault(w, len(self.vocab) + 1) for w in words]}

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv[i] for i in ids)


REC = {"pseudocode": "int FUN_1 ( int a ) { return a ; }", "imports": ["puts"], "strings": ["hi"],
       "target_name": "parse_header_line"}
REC2 = {"pseudocode": "void FUN_2 ( void ) { }", "imports": [], "strings": [], "target_name": "init"}


def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=200, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=256, attention_dropout=0.0)).eval()


def test_prompt_tokens_are_masked_and_target_tokens_are_not():
    tok = IdTok()
    ids, labels = encode_example(tok, REC, {})
    prompt = tok(build_prompt(tok, REC, {}))["input_ids"]
    target = tok(REC["target_name"] + END)["input_ids"]
    assert ids == prompt + target
    assert labels == [-100] * len(prompt) + target
    assert tok.decode([x for x in labels if x != -100]) == f"parse _header _line {END}"


def test_collate_masks_padding():
    tok = IdTok()
    batch = [encode_example(tok, r, {}) for r in (REC, REC2)]
    ids, mask, labels = collate(batch, pad_id=0)
    n = len(batch[1][0])
    assert n < ids.shape[1]
    assert (labels[1, n:] == -100).all() and (mask[1, n:] == 0).all() and (mask[1, :n] == 1).all()


def test_loss_is_mean_nll_of_target_tokens_only():
    tok, model = IdTok(), tiny_model()
    batch = [encode_example(tok, r, {}) for r in (REC, REC2)]
    ids, mask, labels = collate(batch, pad_id=0)
    with torch.no_grad():
        got = target_only_loss(model, ids, mask, labels).item()
        # independent computation: log-probability of every target token, one unpadded example at a time
        nll = []
        for x, y in batch:
            lp = model(input_ids=torch.tensor([x])).logits[0].log_softmax(-1)
            nll += [-lp[i - 1, x[i]].item() for i in range(len(x)) if y[i] != -100]
        hf = model(input_ids=ids, attention_mask=mask, labels=labels).loss.item()
        unmasked = model(input_ids=ids, attention_mask=mask, labels=ids.masked_fill(mask == 0, -100)).loss.item()
    assert len(nll) == sum(len(tok(r["target_name"] + END)["input_ids"]) for r in (REC, REC2))
    assert got == pytest.approx(sum(nll) / len(nll), abs=1e-4)
    assert got == pytest.approx(hf, abs=1e-5)
    assert abs(got - unmasked) > 1e-3  # a loss over the prompt as well would be a different number
