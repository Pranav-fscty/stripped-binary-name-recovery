"""Hooks for the copy-mechanism study (scripts/copy_mech.py): activation patching at aligned tail positions,
per-head outputs and mean ablation of attention heads, and attention weights of selected query rows.

Components of decoder block ``l`` (Qwen2 layout, also under a PEFT wrapper):
  attn  = output of ``self_attn`` (after o_proj, before the residual add)
  mlp   = output of ``mlp`` (before the residual add)
  resid = output of the block (the residual stream after block ``l``)

"Tail" = the last ``n_tail`` positions of every sequence. The study runs raw and masked prompts without padding
(one function per pass), so the tail is the last prompt token plus the teacher-forced gold-name tokens, which are
the same tokens in the raw and the masked prompt (``align_from_end`` checks that).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .interp import blocks

COMPONENTS = ("attn", "mlp", "resid")


def config(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.config


def n_heads(model) -> int:
    return config(model).num_attention_heads


def head_dim(model) -> int:
    c = config(model)
    return getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads


def module(model, layer: int, comp: str):
    block = blocks(model)[layer]
    return {"attn": block.self_attn, "mlp": block.mlp, "resid": block}[comp]


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _replace(out, hidden):
    return (hidden, *out[1:]) if isinstance(out, tuple) else hidden


# ---------------------------------------------------------------------------------------------- alignment
def align_from_end(raw_ids: list[int], masked_ids: list[int], n_tail: int) -> tuple[list[int], list[int]]:
    """Absolute positions of the last ``n_tail`` tokens in each sequence. Raw and masked prompts differ in the
    middle (masked strings change length), so positions are matched from the end; the tail tokens must agree."""
    if n_tail < 1:
        raise ValueError("n_tail must be >= 1")
    if n_tail > min(len(raw_ids), len(masked_ids)):
        raise ValueError(f"tail of {n_tail} longer than a sequence ({len(raw_ids)}, {len(masked_ids)})")
    if list(raw_ids[-n_tail:]) != list(masked_ids[-n_tail:]):
        raise ValueError("raw and masked tails differ")
    r0, m0 = len(raw_ids) - n_tail, len(masked_ids) - n_tail
    return list(range(r0, len(raw_ids))), list(range(m0, len(masked_ids)))


# ---------------------------------------------------------------------------------------------- patching
@contextmanager
def capture_tail(model, specs: list[tuple[int, str]], n_tail: int):
    """Record ``output[:, -n_tail:, :]`` of each (layer, component); yields {(layer, comp): tensor}."""
    store: dict[tuple[int, str], torch.Tensor] = {}
    handles = []
    for layer, comp in specs:
        def hook(_m, _i, out, key=(layer, comp)):
            store[key] = _hidden(out)[:, -n_tail:, :].detach().clone()
        handles.append(module(model, layer, comp).register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextmanager
def patch_tail(model, plan: list[tuple[int, str, int, torch.Tensor]], n_tail: int):
    """Replace ``output[row, -n_tail:, :]`` of (layer, component) by ``values`` ([n_tail, hidden]) for every
    (layer, comp, row, values) in ``plan``. Several rows of one batch can patch different layers."""
    by_module: dict[tuple[int, str], list[tuple[int, torch.Tensor]]] = {}
    for layer, comp, row, values in plan:
        by_module.setdefault((layer, comp), []).append((row, values))
    handles = []
    for (layer, comp), items in by_module.items():
        def hook(_m, _i, out, items=items):
            hidden = _hidden(out)
            if hidden.shape[1] < n_tail:  # a cached generation step: nothing to patch
                return None
            hidden = hidden.clone()
            for row, values in items:
                hidden[row, -n_tail:, :] = values.to(hidden.dtype)
            return _replace(out, hidden)
        handles.append(module(model, layer, comp).register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------------------------- heads
def o_proj(model, layer: int):
    return blocks(model)[layer].self_attn.o_proj


@contextmanager
def capture_o_proj_inputs(model, layers: list[int]):
    """Record the input of o_proj (the concatenated head outputs, [batch, seq, heads * head_dim]) per layer."""
    store: dict[int, torch.Tensor] = {}
    handles = []
    for layer in layers:
        def hook(_m, args, layer=layer):
            store[layer] = args[0].detach().clone()
        handles.append(o_proj(model, layer).register_forward_pre_hook(hook))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def head_outputs(model, layer: int, x: torch.Tensor) -> torch.Tensor:
    """Each head's contribution to the attention output: o_proj applied to that head's slice alone, with the
    o_proj bias (if any) added once, to head 0. Returns [..., heads, hidden]; the sum over heads is o_proj(x)."""
    h, d = n_heads(model), head_dim(model)
    proj = o_proj(model, layer)
    xs = x.reshape(*x.shape[:-1], h, d)
    eye = torch.eye(h, dtype=x.dtype, device=x.device)
    per = (xs.unsqueeze(-3) * eye[:, :, None]).reshape(*x.shape[:-1], h, h * d)  # head i keeps only slice i
    bias = proj(torch.zeros(1, h * d, dtype=x.dtype, device=x.device))[0]  # constant part (0 for Qwen2's o_proj)
    out = proj(per) - bias
    out[..., 0, :] += bias
    return out


@contextmanager
def head_mean_ablation(model, heads: list[tuple[int, int]], means: torch.Tensor):
    """Replace head (layer, h)'s output slice (input of o_proj) by ``means[layer, h]`` at every position, in the
    prompt pass and at every generated token. ``heads == []`` registers no hook (the identity)."""
    d = head_dim(model)
    by_layer: dict[int, list[int]] = {}
    for layer, h in heads:
        by_layer.setdefault(layer, []).append(h)
    handles = []
    for layer, hs in by_layer.items():
        def hook(_m, args, layer=layer, hs=hs):
            x = args[0].clone()
            for h in hs:
                x[..., h * d:(h + 1) * d] = means[layer, h].to(device=x.device, dtype=x.dtype)
            return (x, *args[1:])
        handles.append(o_proj(model, layer).register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def attention_rows(model, rows: list[int]):
    """Attention probabilities of the query positions ``rows`` in every layer: {layer: [batch, heads, len(rows),
    seq]}. Switches the model to eager attention for the duration (sdpa does not return weights)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    old = base.config._attn_implementation
    base.set_attn_implementation("eager")
    store: dict[int, torch.Tensor] = {}
    handles = []
    for layer, block in enumerate(blocks(model)):
        def hook(_m, _i, out, layer=layer):
            w = out[1]
            store[layer] = w[:, :, rows, :].detach().float().clone()
        handles.append(block.self_attn.register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()
        base.set_attn_implementation(old)


# ---------------------------------------------------------------------------------------------- random controls
def matched_draws(top: list[tuple[int, int]], n_layers: int, n_heads: int, n_sets: int,
                  rng) -> tuple[list[list[tuple[int, int]]], list[bool]]:
    """``n_sets`` distinct random head sets with the layer distribution of ``top``: for each head of ``top`` in
    layer L a head of layer L that is not in ``top``. When a layer runs out, heads of the nearest layers (both
    sides at the same distance pooled) fill in. Returns the sets and, per set, whether it is fully layer-matched."""
    from collections import Counter

    excluded = set(top)
    need = Counter(layer for layer, _ in top)
    free = {layer: [(layer, h) for h in range(n_heads) if (layer, h) not in excluded] for layer in range(n_layers)}
    sets, matched, seen = [], [], set()
    for _ in range(100 * n_sets + 1000):
        if len(sets) == n_sets:
            break
        chosen: list[tuple[int, int]] = []
        exact = True
        for layer, k in sorted(need.items()):
            pool = [x for x in free[layer] if x not in chosen]
            take = rng.sample(pool, min(k, len(pool)))
            chosen += take
            short = k - len(take)
            if short:
                exact = False
                for dist in range(1, n_layers):
                    extra = [x for o in (layer - dist, layer + dist) if 0 <= o < n_layers
                             for x in free[o] if x not in chosen]
                    add = rng.sample(extra, min(short, len(extra)))
                    chosen += add
                    short -= len(add)
                    if not short:
                        break
        key = frozenset(chosen)
        if key not in seen:
            seen.add(key)
            sets.append(sorted(chosen))
            matched.append(exact)
    if len(sets) < n_sets:
        raise ValueError(f"only {len(sets)} distinct matched sets found")
    return sets, matched


def layer_draws(layer: int, exclude: list[tuple[int, int]], n_heads: int, k: int, n_sets: int,
                rng) -> list[list[tuple[int, int]]]:
    """``n_sets`` distinct random ``k``-head sets from one layer, without the heads in ``exclude``."""
    from math import comb

    pool = [(layer, h) for h in range(n_heads) if (layer, h) not in set(exclude)]
    if n_sets > comb(len(pool), k):
        raise ValueError(f"only {comb(len(pool), k)} distinct {k}-head sets in layer {layer}")
    sets, seen = [], set()
    while len(sets) < n_sets:
        s = frozenset(rng.sample(pool, k))
        if s not in seen:
            seen.add(s)
            sets.append(sorted(s))
    return sets


def control_stats(top_vis_diff: float, rand_vis_diffs: list[float], top_hid_diff: float,
                  rand_hid_diffs: list[float]) -> dict:
    """Empirical comparison of a top-head ablation with random head sets (F1 differences ablated - clean, as
    fractions). drop = -difference. Rule of DECISIONS #96: the top drop on name_visible is larger than every
    random drop (empirical p = (1 + #random drops >= top drop) / (n + 1) < 0.02 with n = 50), it is at least
    5 x |median random drop|, and the not-visible difference lies within the 5th-95th percentile (numpy linear
    interpolation) of the random not-visible differences."""
    import numpy as np

    top_drop = -top_vis_diff
    drops = [-d for d in rand_vis_diffs]
    n_ge = sum(d >= top_drop for d in drops)
    med = float(np.median(drops))
    p5, p95 = (float(np.percentile(rand_hid_diffs, q)) for q in (5, 95))
    p = (1 + n_ge) / (len(drops) + 1)
    c1 = n_ge == 0 and p < 0.02
    c2 = top_drop >= 5 * abs(med)
    c3 = p5 <= top_hid_diff <= p95
    return {"top_drop": round(top_drop, 6), "n_random": len(drops), "n_random_ge_top_drop": n_ge,
            "empirical_p": round(p, 6),
            "random_drop": {"median": round(med, 6), "max": round(max(drops), 6), "min": round(min(drops), 6)},
            "top_drop_over_abs_median": round(top_drop / abs(med), 2) if med else None,
            "not_visible": {"top_diff": round(top_hid_diff, 6), "random_p5": round(p5, 6), "random_p95": round(p95, 6)},
            "conditions_met": {"larger_than_all_random": c1, "at_least_5x_median": c2, "not_visible_within_p5_p95": c3},
            "passed": c1 and c2 and c3}
