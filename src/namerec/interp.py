"""Preliminary interpretability study: TopK sparse autoencoder on residual-stream activations.

Activations are taken at the output of one middle transformer block, at the last prompt token
(the position from which the model starts writing the name).
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager

import torch
from torch import nn

from .config import Paths, read_jsonl, stage_timer, write_json
from .metrics import score
from .model import Predictor, fixed_sample, set_seed
from .prompt import build_prompt


class TopKSAE(nn.Module):
    """x_hat = W_dec^T topk(relu(W_enc (x - b_dec) + b_enc)) + b_dec, unit-norm decoder rows."""

    def __init__(self, d_in: int, d_sae: int, k: int):
        super().__init__()
        if k > d_sae:
            raise ValueError("k must be <= d_sae")
        self.d_in, self.d_sae, self.k = d_in, d_sae, k
        dec = torch.randn(d_sae, d_in)
        dec = dec / dec.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(dec)
        self.W_enc = nn.Parameter(dec.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals)

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        acts = self.encode(x)
        return self.decode(acts), acts

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)


def train_sae(x: torch.Tensor, d_sae: int, k: int, epochs: int, lr: float, seed: int,
              batch_size: int = 256) -> TopKSAE:
    """``x`` must already be normalised (see ``Normalizer``)."""
    torch.manual_seed(seed)
    sae = TopKSAE(x.shape[1], d_sae, k).to(x.device)
    sae.b_dec.data = x.mean(0).clone()
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(x.shape[0], generator=gen).to(x.device)
        for i in range(0, len(perm), batch_size):
            xb = x[perm[i: i + batch_size]]
            recon, _ = sae(xb)
            loss = ((recon - xb) ** 2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_decoder()
    return sae.eval()


class Normalizer:
    """Scale activations so the mean vector norm is sqrt(d)."""

    def __init__(self, x: torch.Tensor):
        self.scale = float((x.shape[1] ** 0.5) / x.norm(dim=1).mean().clamp_min(1e-8))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.scale


@torch.no_grad()
def reconstruction_stats(sae: TopKSAE, x: torch.Tensor) -> dict:
    recon, acts = sae(x)
    resid = ((recon - x) ** 2).sum()
    total = ((x - x.mean(0)) ** 2).sum()
    return {
        "n": int(x.shape[0]),
        "fraction_variance_explained": round(float(1 - resid / total), 4),
        "normalized_mse": round(float(resid / (x ** 2).sum()), 6),
        "mean_cosine": round(float(torch.cosine_similarity(recon, x, dim=-1).mean()), 4),
        "l0_mean": round(float((acts > 0).sum(-1).float().mean()), 3),
    }


def blocks(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model.layers


@contextmanager
def last_token_hook(model, layer: int, fn):
    """Call ``fn(x_last)`` on the block output at the final position of the *prompt* pass.

    During generation with a KV cache only the first forward pass sees the whole prompt
    (sequence length > 1); later single-token passes are left untouched. ``fn`` may return a
    replacement tensor or None (read-only).
    """
    def hook(_module, _inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if hidden.shape[1] <= 1:
            return None
        new = fn(hidden[:, -1, :].float())
        if new is None:
            return None
        hidden = hidden.clone()
        hidden[:, -1, :] = new.to(hidden.dtype)
        return (hidden, *out[1:]) if isinstance(out, tuple) else hidden

    handle = blocks(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def cache_activations(pred: Predictor, records: list[dict], layer: int, batch_size: int) -> torch.Tensor:
    tok, model = pred.tokenizer, pred.model
    tok.padding_side = "left"
    prompts = [build_prompt(tok, r, pred.mcfg) for r in records]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out = [None] * len(prompts)
    grabbed: list[torch.Tensor] = []
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    with last_token_hook(model, layer, lambda x: grabbed.append(x.cpu()) and None):
        for s in range(0, len(order), batch_size):
            idx = order[s: s + batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            grabbed.clear()
            core.model(**enc)  # transformer body only: no vocabulary projection needed
            for j, i in enumerate(idx):
                out[i] = grabbed[0][j]
    return torch.stack(out)


def feature_token_table(acts: torch.Tensor, records: list[dict], feature: int, min_count: int) -> list[dict]:
    """Name subtokens most associated with a feature. precision = P(token in name | feature fires)."""
    fires = (acts[:, feature] > 0).nonzero().flatten().tolist()
    base = Counter(t for r in records for t in set(r["tokens"]))
    inside = Counter(t for i in fires for t in set(records[i]["tokens"]))
    rows = [
        {"token": t, "precision": round(c / len(fires), 4), "recall": round(c / base[t], 4),
         "base_rate": round(base[t] / len(records), 4), "count": c}
        for t, c in inside.items() if c >= min_count
    ]
    return sorted(rows, key=lambda r: (-r["precision"], -r["count"], r["token"]))[:5]


def run(cfg: dict) -> None:
    paths = Paths(cfg)
    icfg, mcfg = cfg["interp"], cfg["model"]
    with stage_timer(paths, "interp"):
        set_seed(cfg["seed"])
        pred = Predictor(mcfg, adapter=paths.models / "adapter")
        layer = icfg["layer"]
        test_all = read_jsonl(paths.dataset / "test.jsonl")
        n_hold = min(len(test_all), icfg["max_functions"] // 5)
        held = fixed_sample(test_all, n_hold, cfg["seed"])
        fit = fixed_sample(read_jsonl(paths.dataset / "train.jsonl"), icfg["max_functions"] - n_hold, cfg["seed"])
        bs = mcfg.get("eval_batch_size", 8)
        x_fit_raw = cache_activations(pred, fit, layer, bs)
        x_held_raw = cache_activations(pred, held, layer, bs)
        paths.activations.mkdir(parents=True, exist_ok=True)
        torch.save({"fit": x_fit_raw, "held": x_held_raw, "layer": layer}, paths.activations / "resid.pt")

        dev = pred.model.device
        norm = Normalizer(x_fit_raw)
        x_fit, x_held = norm(x_fit_raw).to(dev), norm(x_held_raw).to(dev)
        sae = train_sae(x_fit, icfg["sae_width"], icfg["sae_k"], icfg["sae_epochs"], icfg["sae_lr"], cfg["seed"])
        with torch.no_grad():
            a_fit, a_held = sae.encode(x_fit).cpu(), sae.encode(x_held).cpu()
        dead = float(((a_fit > 0).sum(0) == 0).float().mean())
        mean_act = x_fit.mean(0)

        # --- downstream effect of splicing the SAE into the model -------------------------
        eval_recs = held[: icfg["eval_functions"]]

        def run_with(fn) -> list[dict]:
            if fn is None:
                return pred.predict_records(eval_recs)
            with last_token_hook(pred.model, layer, fn):
                return pred.predict_records(eval_recs)

        def sae_replace(x):
            return norm.inverse(sae(norm(x))[0])

        def mean_replace(x):
            return norm.inverse(mean_act).expand_as(x)

        clean_preds = run_with(None)
        splice = {
            "n": len(eval_recs),
            "clean": score(eval_recs, [p["tokens"] for p in clean_preds])["overall"],
            "sae_reconstruction": score(eval_recs, [p["tokens"] for p in run_with(sae_replace)])["overall"],
            "mean_ablation_control": score(eval_recs, [p["tokens"] for p in run_with(mean_replace)])["overall"],
        }
        splice["exact_match_drop"] = round(splice["clean"]["exact_match"] - splice["sae_reconstruction"]["exact_match"], 6)
        splice["f1_drop"] = round(splice["clean"]["f1"] - splice["sae_reconstruction"]["f1"], 6)

        # --- feature descriptions -------------------------------------------------------
        all_recs = fit + held
        acts = torch.cat([a_fit, a_held])
        min_fire = icfg.get("min_feature_fires", 5)
        min_tok = icfg.get("min_token_count", 3)
        fire_counts = (acts > 0).sum(0)
        candidates = []
        for f in (fire_counts >= min_fire).nonzero().flatten().tolist():
            table = feature_token_table(acts, all_recs, f, min_tok)
            if table:
                candidates.append((table[0]["precision"] * (1 - table[0]["base_rate"]), int(fire_counts[f]), f, table))
        candidates.sort(key=lambda c: (-c[0], -c[1], c[2]))
        features = []
        for rank_score, n_fire, f, table in candidates[: icfg["top_features"]]:
            top = acts[:, f].topk(min(20, n_fire))
            features.append({
                "feature": f, "fires_on": n_fire, "selection_score": round(rank_score, 4),
                "top_tokens": table,
                "top_functions": [
                    {"id": all_recs[i]["id"], "name": all_recs[i]["target_name"], "activation": round(float(v), 3)}
                    for v, i in zip(top.values.tolist(), top.indices.tolist())
                ],
            })

        # --- ablation of single features --------------------------------------------------
        ablations = []
        for feat in features[: icfg["ablate_features"]]:
            f, token = feat["feature"], feat["top_tokens"][0]["token"]
            idx = acts[:, f].topk(min(30, feat["fires_on"])).indices.tolist()
            recs = [all_recs[i] for i in idx]

            def ablate(x, f=f):
                a = sae.encode(norm(x))
                return x - norm.inverse(a[:, f: f + 1] * sae.W_dec[f])

            def ablate_other(x, f=f):
                a = sae.encode(norm(x))
                a[:, f] = 0
                g = a.argmax(-1)
                return x - norm.inverse(a.gather(-1, g[:, None]) * sae.W_dec[g])

            base_p = pred.predict_records(recs)
            with last_token_hook(pred.model, layer, ablate):
                abl_p = pred.predict_records(recs)
            with last_token_hook(pred.model, layer, ablate_other):
                ctl_p = pred.predict_records(recs)

            def rate(ps):
                return round(sum(token in p["tokens"] for p in ps) / len(ps), 4)

            def changed(ps):
                return round(sum(a["tokens"] != b["tokens"] for a, b in zip(base_p, ps)) / len(ps), 4)

            ablations.append({
                "feature": f, "token": token, "n_functions": len(recs),
                "token_in_prediction_before": rate(base_p),
                "token_in_prediction_after_ablation": rate(abl_p),
                "token_in_prediction_after_control": rate(ctl_p),
                "predictions_changed_ablation": changed(abl_p),
                "predictions_changed_control": changed(ctl_p),
            })

        write_json(paths.results / "interp.json", {
            "label": icfg["label"],
            "model": mcfg["base"] + " + LoRA (" + cfg["train"]["label"] + ")",
            "layer": layer, "position": "last prompt token", "d_model": int(x_fit.shape[1]),
            "n_fit_functions": len(fit), "n_heldout_functions": len(held),
            "sae": {"width": icfg["sae_width"], "k": icfg["sae_k"], "epochs": icfg["sae_epochs"],
                    "dead_feature_fraction": round(dead, 4),
                    "fit": reconstruction_stats(sae, x_fit),
                    "heldout": reconstruction_stats(sae, x_held)},
            "splice_in": splice,
            "feature_selection": "features firing on >= %d functions, ranked by precision*(1-base_rate) "
                                 "of their best name subtoken (token count >= %d)" % (min_fire, min_tok),
            "features": features,
            "ablations": ablations,
            "ablation_note": "ablation subtracts the feature's decoder contribution at the last prompt "
                             "token; control subtracts the strongest other active feature instead. "
                             "Functions are the feature's top activations and may include train functions.",
        })
    print("[interp] heldout", reconstruction_stats(sae, x_held), "splice", splice["f1_drop"])
