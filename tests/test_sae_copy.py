"""Helpers of scripts/sae_copy.py: labels, feature scores, ablation hook."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sae_copy import ablate, auroc, fire_stats, name_visible, name_visible_contiguous  # noqa: E402

from namerec.interp import Normalizer, TopKSAE  # noqa: E402


def rec(name_tokens, pseudocode="", strings=()):
    return {"tokens": list(name_tokens), "pseudocode": pseudocode, "strings": list(strings)}


def test_name_visible_uses_subtokens_of_pseudocode_and_strings():
    assert name_visible(rec(["read", "file"], strings=["readFile failed"]))
    assert name_visible(rec(["read", "file"], pseudocode='x = read_buf(); close_file(x);'))  # scattered subtokens
    assert not name_visible_contiguous(rec(["read", "file"], pseudocode='x = read_buf(); close_file(x);'))
    assert name_visible_contiguous(rec(["read", "file"], strings=["error in my_read_file_now"]))
    assert not name_visible(rec(["read", "file"], pseudocode="FUN_00101234(); thread();"))  # 'read' != 'thread'
    assert not name_visible(rec([], pseudocode="anything"))


def test_auroc_matches_pairwise_definition_with_ties():
    s = torch.tensor([0.0, 0.0, 1.0, 2.0, 0.0, 2.0])
    y = torch.tensor([0, 1, 1, 1, 0, 0])
    pos, neg = s[y == 1], s[y == 0]
    pairs = [(1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg]
    assert auroc(s, y) == pytest.approx(sum(pairs) / len(pairs), abs=1e-4)


def test_fire_stats_precision_recall_mcc():
    acts = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    y = torch.tensor([1, 1, 0, 0])
    st = fire_stats(acts, y)
    assert st["precision"][0] == 1 and st["recall"][0] == 1 and st["mcc"][0] == pytest.approx(1.0)
    assert st["precision"][1] == 0.5 and st["recall"][1] == 0.5 and st["mcc"][1] == pytest.approx(0.0)


class Block(torch.nn.Module):
    def forward(self, h):
        return (h,)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([Block()])

    def forward(self, h):
        return self.model.layers[0](h)[0]


def test_ablate_removes_only_the_chosen_features_at_the_last_position():
    torch.manual_seed(0)
    d, w = 8, 16
    sae = TopKSAE(d, w, k=w)  # k = width: every positive feature is kept, so the arithmetic is exact
    x = torch.randn(2, 3, d)
    norm = Normalizer(x[:, -1, :])
    model = Toy()
    with ablate(model, 0, sae, norm, [3, 5], every_step=False):
        out = model(x)
        single = model(x[:, :1, :])  # a one-token pass (generation step) is untouched unless every_step
    a = sae.encode(norm(x[:, -1, :]))
    expect = x[:, -1, :] - norm.inverse(a[:, [3, 5]] @ sae.W_dec[[3, 5]])
    assert torch.allclose(out[:, -1, :], expect, atol=1e-5)
    assert torch.equal(out[:, :-1, :], x[:, :-1, :])
    assert torch.equal(single, x[:, :1, :])
    with ablate(model, 0, sae, norm, [3, 5], every_step=True):
        step = model(x[:, :1, :])
    a1 = sae.encode(norm(x[:, 0, :]))
    assert torch.allclose(step[:, 0, :], x[:, 0, :] - norm.inverse(a1[:, [3, 5]] @ sae.W_dec[[3, 5]]), atol=1e-5)
    assert torch.equal(model(x), x)  # hook removed
