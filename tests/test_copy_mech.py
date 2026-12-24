"""Hooks of the copy-mechanism study (namerec.copymech), checked on a tiny random Qwen2 in fp32 on CPU.

(a) patching a component with values captured from the SAME run leaves the logits unchanged;
(b) ablating zero heads is the identity, and the per-head outputs sum to the layer's attention output;
(c) raw and masked prompts are aligned from the end.
"""
import pytest
import torch

from namerec.copymech import (COMPONENTS, align_from_end, attention_rows, capture_o_proj_inputs, capture_tail,
                              head_mean_ablation, head_outputs, n_heads, patch_tail)

N_LAYERS = 3


def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=N_LAYERS, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=128, attention_dropout=0.0)).eval()


def ids(n=12, seed=1, batch=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 100, (batch, n), generator=g)


@torch.no_grad()
def logits(model, x):
    return model(input_ids=x).logits


# ---------------------------------------------------------------------------------------- (a) self-patching
@pytest.mark.parametrize("comp", COMPONENTS)
def test_patching_same_run_values_back_leaves_logits_unchanged(comp):
    model, x, tail = tiny_model(), ids(), 4
    specs = [(layer, comp) for layer in range(N_LAYERS)]
    with capture_tail(model, specs, tail) as cap:
        clean = logits(model, x)
    for layer in range(N_LAYERS):
        with patch_tail(model, [(layer, comp, 0, cap[(layer, comp)][0])], tail):
            patched = logits(model, x)
        assert torch.equal(patched, clean), (layer, comp)


def test_batched_patch_rows_with_own_values_unchanged():
    """One batch row per patched layer (the layout the study uses): every row must equal the unpatched run."""
    model, tail = tiny_model(), 3
    x = ids().repeat(N_LAYERS + 1, 1)
    specs = [(layer, "resid") for layer in range(N_LAYERS)]
    with capture_tail(model, specs, tail) as cap:
        clean = logits(model, x[:1])
    plan = [(layer, "resid", layer + 1, cap[(layer, "resid")][0]) for layer in range(N_LAYERS)]
    with patch_tail(model, plan, tail):
        out = logits(model, x)
    for row in range(N_LAYERS + 1):
        torch.testing.assert_close(out[row], clean[0], rtol=0, atol=1e-6)


def test_patching_other_run_values_changes_logits():
    """Sanity check that the hook acts: values from a different input must change the tail logits."""
    model, tail = tiny_model(), 4
    a, b = ids(seed=1), ids(seed=2)
    with capture_tail(model, [(1, "attn")], tail) as cap:
        logits(model, b)
    clean = logits(model, a)
    with patch_tail(model, [(1, "attn", 0, cap[(1, "attn")][0])], tail):
        patched = logits(model, a)
    assert not torch.allclose(patched[:, -tail:], clean[:, -tail:])
    torch.testing.assert_close(patched[:, :-tail], clean[:, :-tail], rtol=0, atol=0)  # causal: earlier positions


# ---------------------------------------------------------------------------------------- (b) heads
def test_ablating_zero_heads_is_identity():
    model, x = tiny_model(), ids(batch=2)
    means = torch.randn(N_LAYERS, n_heads(model), 8)
    clean = logits(model, x)
    with head_mean_ablation(model, [], means):
        same = logits(model, x)
    assert torch.equal(same, clean)


def test_ablating_a_head_changes_logits_and_uses_its_mean():
    model, x = tiny_model(), ids()
    with capture_o_proj_inputs(model, [1]) as cap:
        clean = logits(model, x)
    means = torch.zeros(N_LAYERS, n_heads(model), 8)
    means[1, 2] = cap[1][0].view(-1, n_heads(model), 8)[:, 2].mean(0)
    with head_mean_ablation(model, [(1, 2)], means), capture_o_proj_inputs(model, [1]) as cap2:
        abl = logits(model, x)
    got = cap2[1][0].view(-1, n_heads(model), 8)
    torch.testing.assert_close(got[:, 2], means[1, 2].expand_as(got[:, 2]))  # head 2 replaced by its mean
    torch.testing.assert_close(got[:, :2], cap[1][0].view(-1, n_heads(model), 8)[:, :2])  # others untouched
    assert not torch.allclose(abl, clean)


def test_per_head_outputs_sum_to_attention_output():
    model, x = tiny_model(), ids(batch=2)
    with capture_o_proj_inputs(model, [0, 2]) as cap, capture_tail(model, [(0, "attn"), (2, "attn")], x.shape[1]) as att:
        logits(model, x)
    for layer in (0, 2):
        per_head = head_outputs(model, layer, cap[layer])  # [batch, seq, heads, hidden]
        assert per_head.shape[-2] == n_heads(model)
        torch.testing.assert_close(per_head.sum(-2), att[(layer, "attn")], rtol=1e-5, atol=1e-5)


def test_attention_rows_are_probabilities():
    model, x = tiny_model(), ids(n=10)
    rows = [3, 9]
    with attention_rows(model, rows) as att:
        logits(model, x)
    a = att[1]  # [batch, heads, len(rows), seq]
    assert a.shape == (1, n_heads(model), 2, 10)
    torch.testing.assert_close(a.sum(-1), torch.ones(1, n_heads(model), 2))
    assert torch.all(a[0, :, 0, 4:] == 0)  # causal: row 3 sees positions 0..3 only


# ---------------------------------------------------------------------------------------- (c) alignment
def test_align_from_end_maps_tail_positions():
    raw = [11, 12, 13, 14, 15, 7, 8, 9]
    masked = [11, 99, 7, 8, 9]
    r, m = align_from_end(raw, masked, 3)
    assert r == [5, 6, 7] and m == [2, 3, 4]
    assert [raw[i] for i in r] == [masked[i] for i in m]


def test_align_from_end_rejects_different_tails_and_too_long_tails():
    with pytest.raises(ValueError):
        align_from_end([1, 2, 3], [1, 5, 3], 2)  # second-last token differs
    with pytest.raises(ValueError):
        align_from_end([1, 2, 3], [3], 2)  # tail longer than the masked sequence
    with pytest.raises(ValueError):
        align_from_end([1, 2], [1, 2], 0)


# ---------------------------------------------------------------------------------------- random controls
def test_matched_draws_keep_layer_distribution_and_exclude_top():
    import random

    from namerec.copymech import matched_draws

    top = [(16, 7), (16, 3), (16, 0), (16, 12), (16, 2), (13, 13), (9, 13), (17, 8), (15, 13), (3, 0)]
    sets, matched = matched_draws(top, n_layers=24, n_heads=14, n_sets=50, rng=random.Random(0))
    assert len(sets) == 50 and len({frozenset(s) for s in sets}) == 50 and all(matched)
    want = sorted(layer for layer, _ in top)
    for s in sets:
        assert len(s) == 10 and not set(s) & set(top)
        assert sorted(layer for layer, _ in s) == want


def test_matched_draws_fall_back_to_nearest_layer_when_a_layer_runs_out():
    import random

    from namerec.copymech import matched_draws

    top = [(1, 0), (1, 1)]  # layer 1 has 2 heads, both in the top set: draws must come from layers 0 and 2
    sets, matched = matched_draws(top, n_layers=3, n_heads=2, n_sets=3, rng=random.Random(0))
    assert not any(matched)
    for s in sets:
        assert len(s) == 2 and {layer for layer, _ in s} <= {0, 2} and not set(s) & set(top)


def test_layer_draws_stay_in_layer_and_are_distinct():
    import random

    from namerec.copymech import layer_draws

    top5 = [(16, 7), (16, 3), (16, 0), (16, 12), (16, 2)]
    sets = layer_draws(16, exclude=top5, n_heads=14, k=5, n_sets=50, rng=random.Random(0))
    assert len({frozenset(s) for s in sets}) == 50
    assert all(len(s) == 5 and all(layer == 16 for layer, _ in s) and not set(s) & set(top5) for s in sets)
    with pytest.raises(ValueError):
        layer_draws(16, exclude=top5, n_heads=14, k=5, n_sets=127, rng=random.Random(0))  # only C(9,5) = 126


def test_control_stats_rule():
    from namerec.copymech import control_stats

    rand_vis = [0.01 * i for i in range(-25, 25)]  # F1 differences -0.25 .. +0.24, median drop 0.005
    rand_hid = [0.001 * i for i in range(-25, 25)]
    s = control_stats(-0.30, rand_vis, 0.0, rand_hid)
    assert s["n_random_ge_top_drop"] == 0 and s["empirical_p"] == pytest.approx(1 / 51, abs=1e-6)
    assert s["conditions_met"] == {"larger_than_all_random": True, "at_least_5x_median": True,
                                   "not_visible_within_p5_p95": True} and s["passed"]
    s = control_stats(-0.245, rand_vis, 0.0, rand_hid)  # one random drop (0.25) is larger: p = 2/51
    assert s["n_random_ge_top_drop"] == 1 and s["empirical_p"] == pytest.approx(2 / 51, abs=1e-6) and not s["passed"]
    s = control_stats(-0.30, rand_vis, 0.03, rand_hid)  # not-visible change outside the random 5th-95th percentile
    assert not s["conditions_met"]["not_visible_within_p5_p95"] and not s["passed"]
    s = control_stats(-0.30, [-0.10] * 50, 0.0, [0.0] * 50)  # median random drop 0.10: 0.30 < 5 x 0.10
    assert not s["conditions_met"]["at_least_5x_median"]
