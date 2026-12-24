"""Preliminary SAE study of copying in large_full: which features track "the name is visible in the input",
does removing them change predictions, and are they also active in large_dropout?

1. Labels. A function is name_visible when every normalised subtoken of its name (record "tokens") occurs among
   the subtokens of the words in its raw pseudocode or strings (namerec.names.split_name on each word). The
   label is taken from the raw record and kept for the function's masked version (which may hide it).
2. SAE. TopK SAE (namerec.interp, settings from the config's interp section) on large_full residual activations
   at the output of block `layer`, last prompt token, fitted on train functions, half of them string-masked
   (the training-time string dropout draw, seed = config seed), so the dictionary covers raw and masked inputs.
   Each feature's "fires" (activation > 0) is scored as a predictor of name_visible on the val split (raw):
   precision, recall, F1, Matthews correlation (MCC) and AUROC of the activation. The top features by val MCC
   are reported again on the unseen-project test functions (held out from the selection).
3. Ablation. On a stratified sample of unseen-project test functions (visible / not visible), raw and masked,
   the decoder contributions of the top-5 features are subtracted from the residual (a) at the last prompt token
   only and (b) at the last position of every forward pass while the name is generated. Control: 5 random
   features with matching firing rates. F1 / exact match per group with 95% CIs (function bootstrap and project
   bootstrap) and the paired difference to the unablated run.
4. large_dropout. The same SAE (and normalisation) encodes large_dropout's activations on the test functions:
   reconstruction quality, firing rate and mean activation of the top features on visible / not-visible
   functions, next to large_full.

Activations are cached under models/large_full/sae_copy/ (gitignored); results go to
results/large_full/sae_copy.json and results/large_full/sae_copy/name_visible.jsonl.

Run: python scripts/sae_copy.py   (= make sae-copy; local GPU)
"""
from __future__ import annotations

import argparse
import gc
import random
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from agent_a_eval_adapter import N_BOOT, SEED, load_preds, pred_tokens  # noqa: E402
from compare_large import project_bootstrap_ci  # noqa: E402

from namerec.config import Paths, load_config, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from namerec.interp import Normalizer, TopKSAE, blocks, cache_activations, reconstruction_stats, train_sae  # noqa: E402
from namerec.metrics import bootstrap_ci, paired_bootstrap_diff, per_function  # noqa: E402
from namerec.model import Predictor, fixed_sample, set_seed  # noqa: E402
from namerec.names import normalize_name, split_name  # noqa: E402
from namerec.train import string_dropout  # noqa: E402

WORD = re.compile(r"[A-Za-z0-9_]+")


# ---------------------------------------------------------------------------------------------- labels
def text_words(rec: dict) -> list[str]:
    return WORD.findall(rec["pseudocode"] + "\n" + "\n".join(rec.get("strings") or []))


def name_visible(rec: dict) -> bool:
    """Every normalised name subtoken occurs among the subtokens of the pseudocode / string words."""
    toks = set(rec["tokens"])
    if not toks:
        return False
    seen: set[str] = set()
    for w in text_words(rec):
        seen.update(split_name(w))
    return toks <= seen


def name_visible_contiguous(rec: dict) -> bool:
    """Stricter: the whole normalised name occurs as consecutive subtokens of one word."""
    target = "_" + "_".join(rec["tokens"]) + "_"
    return any(target in "_" + normalize_name(w) + "_" for w in text_words(rec))


# ---------------------------------------------------------------------------------------------- feature scores
def auroc(scores: torch.Tensor, y: torch.Tensor) -> float:
    """Area under the ROC curve of `scores` for binary `y`, ties given their average rank."""
    s = scores.double()
    uniq, inv, counts = torch.unique(s, return_inverse=True, return_counts=True)
    start = torch.cumsum(counts, 0) - counts
    ranks = (start + (counts + 1) / 2.0)[inv]
    pos, n_pos = y.bool(), int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return round(float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)), 4)


def fire_stats(acts: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per feature: 'fires' (activation > 0) as a predictor of y. Returns tensors over features."""
    f = acts > 0
    yb = y.bool()[:, None]
    tp = (f & yb).sum(0).double()
    fp = (f & ~yb).sum(0).double()
    fn = (~f & yb).sum(0).double()
    tn = len(y) - tp - fp - fn
    prec = tp / (tp + fp).clamp_min(1)
    rec = tp / (tp + fn).clamp_min(1)
    f1 = 2 * prec * rec / (prec + rec).clamp_min(1e-12)
    mcc = (tp * tn - fp * fn) / ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)).sqrt().clamp_min(1e-12)
    return {"fires": tp + fp, "precision": prec, "recall": rec, "f1": f1, "mcc": mcc}


def describe(acts: torch.Tensor, y: torch.Tensor, feats: list[int]) -> dict[str, dict]:
    st = fire_stats(acts[:, feats], y)
    out = {}
    for j, f in enumerate(feats):
        a = acts[:, f]
        on = a > 0
        out[str(f)] = {
            "fire_rate": round(float(on.float().mean()), 4),
            "fire_rate_visible": round(float(on[y.bool()].float().mean()), 4),
            "fire_rate_not_visible": round(float(on[~y.bool()].float().mean()), 4),
            "mean_activation_visible": round(float(a[y.bool()].mean()), 4),
            "mean_activation_not_visible": round(float(a[~y.bool()].mean()), 4),
            "mean_activation_when_firing": round(float(a[on].mean()), 4) if bool(on.any()) else 0.0,
            "precision": round(float(st["precision"][j]), 4), "recall": round(float(st["recall"][j]), 4),
            "f1": round(float(st["f1"][j]), 4), "mcc": round(float(st["mcc"][j]), 4),
            "auroc_activation": auroc(a, y),
        }
    return out


# ---------------------------------------------------------------------------------------------- ablation
@contextmanager
def ablate(model, layer: int, sae: TopKSAE, norm: Normalizer, feats: list[int], every_step: bool):
    """Subtract the decoder contribution of `feats` from the block output at the last position:
    of the prompt pass only, or (every_step) of every forward pass while the name is generated."""
    fidx = torch.tensor(feats, device=sae.W_dec.device)

    def hook(_module, _inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if hidden.shape[1] <= 1 and not every_step:
            return None
        x = hidden[:, -1, :].float()
        with torch.no_grad():
            a = sae.encode(norm(x))
            x = x - norm.inverse(a[:, fidx] @ sae.W_dec[fidx])
        hidden = hidden.clone()
        hidden[:, -1, :] = x.to(hidden.dtype)
        return (hidden, *out[1:]) if isinstance(out, tuple) else hidden

    handle = blocks(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def scored(recs: list[dict], preds: list[list[str]]) -> dict:
    f1, em = per_function(recs, preds)
    projects = [r["project"] for r in recs]
    mean = lambda v: round(sum(v) / len(v), 6)  # noqa: E731
    return {"n": len(recs), "f1": mean(f1), "f1_ci95": bootstrap_ci(f1, N_BOOT, SEED),
            "f1_ci95_projects": project_bootstrap_ci(f1, projects),
            "exact_match": mean(em), "exact_match_ci95": bootstrap_ci(em, N_BOOT, SEED),
            "exact_match_ci95_projects": project_bootstrap_ci(em, projects)}


def paired(recs: list[dict], new: list[list[str]], base: list[list[str]]) -> dict:
    (f_n, e_n), (f_b, e_b) = per_function(recs, new), per_function(recs, base)
    projects = [r["project"] for r in recs]
    out = {}
    for k, a, b in (("f1", f_n, f_b), ("exact_match", e_n, e_b)):
        d = paired_bootstrap_diff(a, b, N_BOOT, SEED)
        d["ci95_projects"] = project_bootstrap_ci([x - y for x, y in zip(a, b)], projects)
        out[k] = d
    out["predictions_changed"] = round(sum(x != y for x, y in zip(new, base)) / len(new), 4)
    return out


# ---------------------------------------------------------------------------------------------- main
def cached_acts(pred: Predictor, recs: list[dict], layer: int, bs: int, path: Path) -> torch.Tensor:
    if path.exists():
        return torch.load(path)
    print(f"[sae-copy] activations -> {path.name} ({len(recs)} functions)", flush=True)
    x = cache_activations(pred, recs, layer, bs).half()
    torch.save(x, path)
    return x


def free(pred: Predictor) -> None:
    del pred.model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/large_full.yaml"))
    ap.add_argument("--dropout-config", default=str(ROOT / "configs/large_dropout.yaml"))
    ap.add_argument("--mvp-config", default=str(ROOT / "configs/mvp_full.yaml"), help="defines the unseen projects")
    ap.add_argument("--fit-functions", type=int, default=16000)
    ap.add_argument("--min-fires", type=int, default=20, help="min val functions a feature must fire on")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--per-group", type=int, default=1000, help="ablation sample per visibility group")
    ap.add_argument("--out", type=Path, default=ROOT / "results/large_full/sae_copy.json")
    a = ap.parse_args()

    cfg, dcfg = load_config(a.config), load_config(a.dropout_config)
    paths, dpaths = Paths(cfg), Paths(dcfg)
    icfg, mcfg, seed = cfg["interp"], cfg["model"], cfg["seed"]
    layer, bs = icfg["layer"], mcfg.get("eval_batch_size", 8)
    cache = paths.models / "sae_copy"
    cache.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    # 1. labels -------------------------------------------------------------------------------------------
    val = read_jsonl(paths.dataset / "val.jsonl")
    test = read_jsonl(paths.dataset / "test.jsonl")
    test_masked = {r["id"]: r for r in read_jsonl(paths.dataset / "test_masked.jsonl")}
    test_m = [test_masked[r["id"]] for r in test]
    seen_split = read_json(Paths(load_config(a.mvp_config)).split_file)
    seen = set(seen_split["train"]) | set(seen_split["val"])
    unseen = [i for i, r in enumerate(test) if r["project"] not in seen]
    lab_rows = []
    for split, recs in (("val", val), ("test", test)):
        for r in recs:
            lab_rows.append({"id": r["id"], "split": split, "project": r["project"], "name_visible": name_visible(r),
                             "name_visible_contiguous": name_visible_contiguous(r)})
    write_jsonl(a.out.parent / "sae_copy" / "name_visible.jsonl", lab_rows)
    y_val = torch.tensor([name_visible(r) for r in val])
    y_test = torch.tensor([name_visible(r) for r in test])
    y_test_masked_visible = torch.tensor([name_visible(r) for r in test_m])

    def rate(mask: torch.Tensor, ix=None) -> float:
        m = mask if ix is None else mask[ix]
        return round(float(m.float().mean()), 4)

    ix_u = torch.tensor(unseen)
    labels = {
        "definition": "all normalised name subtokens occur among the subtokens of the words of the raw pseudocode "
                      "or strings; contiguous = the whole normalised name occurs inside one word",
        "val": {"n": len(val), "name_visible": rate(y_val),
                "name_visible_contiguous": rate(torch.tensor([x["name_visible_contiguous"] for x in lab_rows[:len(val)]]))},
        "test_unseen": {"n": len(unseen), "name_visible": rate(y_test, ix_u),
                        "name_visible_contiguous": rate(torch.tensor([x["name_visible_contiguous"]
                                                                      for x in lab_rows[len(val):]]), ix_u),
                        "still_visible_after_string_masking_among_visible":
                            round(float(y_test_masked_visible[ix_u][y_test[ix_u]].float().mean()), 4)},
    }
    print("[sae-copy] labels", labels, flush=True)

    # 2. activations + SAE (large_full) -------------------------------------------------------------------
    fit_recs, n_masked = string_dropout(fixed_sample(read_jsonl(paths.dataset / "train.jsonl"), a.fit_functions, seed),
                                        0.5, seed)
    pred = Predictor(mcfg, adapter=paths.models / "adapter")
    x_fit = cached_acts(pred, fit_recs, layer, bs, cache / "fit.pt")
    x_val = cached_acts(pred, val, layer, bs, cache / "val_raw.pt")
    x_test = cached_acts(pred, test, layer, bs, cache / "test_raw.pt")
    x_test_m = cached_acts(pred, test_m, layer, bs, cache / "test_masked.pt")
    dev = pred.model.device
    norm = Normalizer(x_fit.float())
    sae_path = cache / "sae.pt"
    if sae_path.exists():
        sae = TopKSAE(x_fit.shape[1], icfg["sae_width"], icfg["sae_k"]).to(dev)
        sae.load_state_dict(torch.load(sae_path))
        sae.eval()
    else:
        sae = train_sae(norm(x_fit.float()).to(dev), icfg["sae_width"], icfg["sae_k"], icfg["sae_epochs"],
                        icfg["sae_lr"], seed)
        torch.save(sae.state_dict(), sae_path)

    def enc(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.cat([sae.encode(norm(x[i: i + 4096].float().to(dev))).cpu()
                              for i in range(0, len(x), 4096)])

    def recon(x: torch.Tensor) -> dict:
        with torch.no_grad():
            return reconstruction_stats(sae, norm(x.float().to(dev)))

    a_fit, a_val, a_test, a_test_m = enc(x_fit), enc(x_val), enc(x_test), enc(x_test_m)
    sae_info = {"layer": layer, "position": "last prompt token", "width": icfg["sae_width"], "k": icfg["sae_k"],
                "epochs": icfg["sae_epochs"], "lr": icfg["sae_lr"],
                "fit_functions": len(fit_recs), "fit_functions_string_masked": n_masked,
                "dead_feature_fraction": round(float(((a_fit > 0).sum(0) == 0).float().mean()), 4),
                "reconstruction": {"fit": recon(x_fit), "val_raw": recon(x_val),
                                   "test_raw": recon(x_test), "test_masked": recon(x_test_m)}}
    print("[sae-copy] sae", sae_info, flush=True)

    # feature selection on val (raw)
    st = fire_stats(a_val, y_val)
    alive = st["fires"] >= a.min_fires
    order = [int(f) for f in torch.argsort(torch.where(alive, st["mcc"], torch.full_like(st["mcc"], -2)),
                                           descending=True)]
    top20 = order[:20]
    top = top20[: a.top]
    # control: one random feature per top feature, among alive features outside the top 20 whose val firing
    # count is within 25% of it (nearest firing count if none qualify)
    rng = random.Random(seed)
    pool = [f for f in range(len(alive)) if bool(alive[f]) and f not in top20]
    control: list[int] = []
    for f in top:
        n_f = float(st["fires"][f])
        near = [g for g in pool if g not in control and abs(float(st["fires"][g]) - n_f) <= 0.25 * n_f]
        control.append(rng.choice(near) if near else min((g for g in pool if g not in control),
                                                         key=lambda g: abs(float(st["fires"][g]) - n_f)))

    y_u, a_u, a_um = y_test[ix_u], a_test[ix_u], a_test_m[ix_u]

    def examples(f: int) -> list[dict]:
        vals = a_u[:, f]
        best = vals.topk(min(8, int((vals > 0).sum()))).indices.tolist()
        return [{"name": test[unseen[i]]["target_name"], "project": test[unseen[i]]["project"],
                 "name_visible": bool(y_u[i]), "activation": round(float(vals[i]), 3)} for i in best]

    features = {
        "selection": f"alive on val (fires on >= {a.min_fires} of {len(val)} val functions), ranked by val MCC of "
                     "'fires' for name_visible (raw prompts)",
        "n_alive_on_val": int(alive.sum()),
        "top20_by_val_mcc": [{"feature": f, "val": describe(a_val, y_val, [f])[str(f)],
                              "test_unseen_raw": describe(a_u, y_u, [f])[str(f)]} for f in top20],
        "top": top, "control": control,
        "control_val": describe(a_val, y_val, control),
        "examples_test_unseen_raw": {str(f): examples(f) for f in top},
    }

    # 3. ablation ------------------------------------------------------------------------------------------
    rng = random.Random(seed)
    vis = [i for i in unseen if bool(y_test[i])]
    hid = [i for i in unseen if not bool(y_test[i])]
    sample = {"visible": sorted(rng.sample(vis, min(a.per_group, len(vis)))),
              "not_visible": sorted(rng.sample(hid, min(a.per_group, len(hid))))}
    stored = {k: load_preds(ROOT / "results/large_full/large_test", k) for k in ("raw", "masked")}
    conditions = {"top5_last_prompt_token": (top, False), "control5_last_prompt_token": (control, False),
                  "top5_every_step": (top, True), "control5_every_step": (control, True)}
    ablation: dict = {"sample_per_group": {k: len(v) for k, v in sample.items()}, "results": {}}
    for kind, src in (("raw", test), ("masked", test_m)):
        ablation["results"][kind] = {}
        for group, ix in sample.items():
            recs = [src[i] for i in ix]
            clean = [p["tokens"] for p in pred.predict_records(recs, desc=f"{kind} {group} clean")]
            same_as_eval = round(sum(c == pred_tokens(stored[kind][r["id"]]) for c, r in zip(clean, recs)) / len(recs), 4)
            g = {"clean": scored(recs, clean), "clean_matches_stored_eval_predictions": same_as_eval}
            for cname, (feats, every) in conditions.items():
                with ablate(pred.model, layer, sae, norm, feats, every):
                    p = [x["tokens"] for x in pred.predict_records(recs, desc=f"{kind} {group} {cname}")]
                g[cname] = {**scored(recs, p), "minus_clean": paired(recs, p, clean)}
            ablation["results"][kind][group] = g
            print(f"[sae-copy] {kind} {group}: clean F1 {g['clean']['f1']:.4f} | "
                  + " | ".join(f"{c} {g[c]['minus_clean']['f1']['diff']:+.4f}" for c in conditions), flush=True)
    free(pred)

    # 4. large_dropout --------------------------------------------------------------------------------------
    dpred = Predictor(dcfg["model"], adapter=dpaths.models / "adapter")
    xd = cached_acts(dpred, test, layer, bs, cache / "dropout_test_raw.pt")
    xd_m = cached_acts(dpred, test_m, layer, bs, cache / "dropout_test_masked.pt")
    free(dpred)
    ad_u, ad_um = enc(xd)[ix_u], enc(xd_m)[ix_u]
    feats = top + control
    dropout = {
        "note": "large_dropout activations encoded with the large_full SAE and normalisation (same base model "
                "and layer, different LoRA); reconstruction quality shows how well the dictionary transfers",
        "reconstruction": {"test_raw": recon(xd), "test_masked": recon(xd_m)},
        "unseen_test": {
            "large_full": {"raw": describe(a_u, y_u, feats), "masked": describe(a_um, y_u, feats)},
            "large_dropout": {"raw": describe(ad_u, y_u, feats), "masked": describe(ad_um, y_u, feats)},
        },
    }

    write_json(a.out, {
        "label": "preliminary",
        "model": f"{mcfg['base']} + LoRA ({cfg['train']['label']})",
        "test_set": f"unseen projects of the large test set ({len(unseen)} functions; projects in the MVP train/val "
                    f"split excluded: {sorted({r['project'] for r in test} & seen)})",
        "labels": labels, "sae": sae_info, "features": features, "ablation": ablation,
        "ablation_method": "decoder contributions of the listed features subtracted from the block output "
                           "(SAE error term kept); last_prompt_token = prompt pass only, every_step = also at "
                           "each generated token. Control = 5 random alive features with matching val firing "
                           "counts. CIs: 95% percentile bootstrap, 2000 resamples, functions or whole projects.",
        "large_dropout": dropout,
    })
    print(f"[sae-copy] wrote {a.out}")


if __name__ == "__main__":
    main()
