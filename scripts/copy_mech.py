"""Preliminary copy-mechanism study on large_full: where in the network does a name that is visible in the input
get copied into the output? Unseen-project functions of the large test set, name_visible labels from the SAE study
(results/large_full/sae_copy/name_visible.jsonl). The gold name (record "target_name") is teacher-forced after the
prompt, so token positions line up between runs; "gold-name log-prob" = sum of the log-probs of its tokens.

Steps (each saves incrementally to results/large_full/copy_mechanism/<step>.json and resumes from it):

locate   Activation patching. 300 name_visible functions whose raw prompt predicts the gold first token (argmax at
         the last prompt token) and whose masked prompt does not. The masked prompt is run with raw-run activations
         patched in at aligned positions: the last prompt token and the gold-name positions (namerec.copymech.
         align_from_end). String positions are not patched (masked strings have a different length, so they have
         no position-by-position counterpart). One component at a time: attention output, MLP output or residual
         stream of one layer. Each batch holds the unpatched masked prompt (the clean rerun) and one row per
         patched layer. recovery = (patched - masked) / (raw - masked) per function, mean per layer and component
         with function- and project-bootstrap 95% CIs.
heads    Copy-head scores: on raw prompts of name_visible functions (a ranking set disjoint from the evaluation
         sample), each head's attention from the name positions (the positions that predict a gold token) to user-
         message tokens whose text (lower case, letters and digits, >= 2 characters) equals one of the gold name's
         token texts. All 336 heads are ranked by their mean score.
ablate   Mean ablation (each head's o_proj input slice replaced by its mean over all prompt positions of 300 val
         functions, at every position and generated token) of the top 3, 5 and 10 heads and of 5 random draws of
         each size from the heads outside the top 10. Raw F1 (greedy generation, as `make eval`) and gold-name
         log-prob on name_visible and not-visible functions (the SAE study's 1000 + 1000 sample), paired against a
         clean rerun. Pre-registered rule: DECISIONS #94.
sae      F1 when the SAE study's reconstruction replaces the block-12 output at the last prompt token (prompt pass),
         raw and masked, on the same 1000 + 1000 sample, paired against a clean rerun.
control  Second copy-head test, designed after #94's control failed (DECISIONS #96): the top 10 against 50 random
         10-head sets matched by layer (namerec.copymech.matched_draws), and the top 5 (all in layer 16) against 50
         random 5-head sets from the other heads of layer 16 (descriptive). Same ablation, sample and metrics as
         ablate, with its own clean rerun; results in control50.json.

Run: python scripts/copy_mech.py --step all   (= make copy-mech; local GPU)
"""
from __future__ import annotations

import argparse
import random
import re
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from agent_a_eval_adapter import N_BOOT, SEED  # noqa: E402
from compare_large import project_bootstrap_ci  # noqa: E402
from sae_copy import paired, scored  # noqa: E402

from namerec.config import Paths, load_config, read_json, read_jsonl, write_json  # noqa: E402
from namerec.copymech import (COMPONENTS, align_from_end, attention_rows, capture_o_proj_inputs, capture_tail,  # noqa: E402
                              control_stats, head_dim, head_mean_ablation, layer_draws, matched_draws, n_heads,
                              patch_tail)
from namerec.interp import Normalizer, TopKSAE, blocks, last_token_hook  # noqa: E402
from namerec.metrics import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from namerec.model import Predictor, set_seed  # noqa: E402
from namerec.prompt import build_messages, build_prompt  # noqa: E402

OUT = ROOT / "results/large_full/copy_mechanism"  # --out-dir overrides (smoke tests)
LABEL = "preliminary"
CI_NOTE = "95% percentile bootstrap, 2000 resamples, seed 0; ci95 resamples functions, ci95_projects whole projects"
ALNUM = re.compile(r"[^a-z0-9]")


def log(msg: str) -> None:
    print(f"[copy-mech] {msg}", flush=True)


def summary(values: list[float], projects: list[str]) -> dict:
    return {"mean": round(sum(values) / len(values), 6), "median": round(statistics.median(values), 6),
            "ci95": bootstrap_ci(values, N_BOOT, SEED), "ci95_projects": project_bootstrap_ci(values, projects)}


def paired_diff(new: list[float], base: list[float], projects: list[str]) -> dict:
    d = paired_bootstrap_diff(new, base, N_BOOT, SEED)
    d["ci95_projects"] = project_bootstrap_ci([a - b for a, b in zip(new, base)], projects)
    return d


# ---------------------------------------------------------------------------------------------- setup
class Study:
    def __init__(self, a):
        self.cfg = load_config(a.config)
        self.paths = Paths(self.cfg)
        self.mcfg, self.seed = self.cfg["model"], self.cfg["seed"]
        set_seed(self.seed)
        ds = self.paths.dataset
        self.test = read_jsonl(ds / "test.jsonl")
        masked = {r["id"]: r for r in read_jsonl(ds / "test_masked.jsonl")}
        self.test_m = [masked[r["id"]] for r in self.test]
        self.val = read_jsonl(ds / "val.jsonl")
        split = read_json(Paths(load_config(a.mvp_config)).split_file)
        seen = set(split["train"]) | set(split["val"])
        self.unseen = [i for i, r in enumerate(self.test) if r["project"] not in seen]
        labels = {r["id"]: r["name_visible"] for r in read_jsonl(ROOT / "results/large_full/sae_copy/name_visible.jsonl")
                  if r["split"] == "test"}
        self.visible = [i for i in self.unseen if labels[self.test[i]["id"]]]
        self.hidden = [i for i in self.unseen if not labels[self.test[i]["id"]]]
        # the SAE study's ablation sample (scripts/sae_copy.py: random.Random(seed), visible then not visible)
        rng = random.Random(self.seed)
        self.sample = {"name_visible": sorted(rng.sample(self.visible, min(a.per_group, len(self.visible)))),
                       "not_visible": sorted(rng.sample(self.hidden, min(a.per_group, len(self.hidden))))}
        self.pred = Predictor(self.mcfg, adapter=self.paths.models / "adapter")
        self.model, self.tok = self.pred.model, self.pred.tokenizer
        self.dev = self.model.device
        self.n_layers, self.n_heads = len(blocks(self.model)), n_heads(self.model)
        self.cache = self.paths.models / "copy_mechanism"
        self.cache.mkdir(parents=True, exist_ok=True)
        OUT.mkdir(parents=True, exist_ok=True)
        self.args = a

    def base(self, extra: dict) -> dict:
        return {"label": LABEL, "model": f"{self.mcfg['base']} + LoRA (large_full)",
                "test_set": f"unseen projects of the large test set ({len(self.unseen)} functions, "
                            f"{len(self.visible)} name_visible)", "ci": CI_NOTE, **extra}

    def prompt_ids(self, rec: dict) -> list[int]:
        return self.tok(build_prompt(self.tok, rec, self.mcfg), add_special_tokens=False)["input_ids"]

    def gold_ids(self, rec: dict) -> list[int]:
        return self.tok(rec["target_name"], add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def tail_logprobs(self, logits: torch.Tensor, gold: list[int]) -> torch.Tensor:
        """logits [rows, n_tail, vocab] for the tail (last prompt token + gold tokens) -> gold log-prob per row."""
        lp = logits[:, :-1].float().log_softmax(-1)
        g = torch.tensor(gold, device=lp.device)
        return lp.gather(-1, g.view(1, -1, 1).expand(lp.shape[0], -1, 1)).squeeze(-1).sum(-1)

    @torch.no_grad()
    def gold_logprob_batch(self, recs: list[dict], bs: int = 8) -> list[float]:
        """Teacher-forced gold-name log-prob of raw prompts, batched with left padding (as generation)."""
        seqs = [(self.prompt_ids(r), self.gold_ids(r)) for r in recs]
        order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][0]) - len(seqs[i][1]))
        out = [0.0] * len(seqs)
        pad = self.tok.pad_token_id
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            full = [seqs[i][0] + seqs[i][1] for i in idx]
            width = max(map(len, full))
            ids = torch.full((len(idx), width), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for j, f in enumerate(full):
                ids[j, width - len(f):] = torch.tensor(f)
                mask[j, width - len(f):] = 1
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            k = max(len(seqs[i][1]) for i in idx) + 1
            logits = self.model(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev),
                                position_ids=pos.to(self.dev), logits_to_keep=k).logits
            for j, i in enumerate(idx):
                g = seqs[i][1]
                out[i] = float(self.tail_logprobs(logits[j:j + 1, k - len(g) - 1:], g)[0])
        return out


# ---------------------------------------------------------------------------------------------- step 1
def locate(st: Study) -> None:
    path = OUT / "locate.json"
    prev = read_json(path) if path.exists() else {}
    rows: list[dict] = prev.get("functions", [])
    rejected: dict[str, str] = prev.get("rejected", {})
    done = {r["id"] for r in rows} | set(rejected)
    cand = list(st.visible)
    random.Random(st.seed + 1).shuffle(cand)
    specs = [(layer, comp) for comp in COMPONENTS for layer in range(st.n_layers)]
    L = st.n_layers
    t0 = time.time()

    def save(final: bool = False) -> None:
        res = {}
        if rows:
            projects = [r["project"] for r in rows]
            for comp in COMPONENTS:
                res[comp] = []
                for layer in range(L):
                    rec = [r["recovery"][comp][layer] for r in rows]
                    num = sum(r["patched"][comp][layer] - r["masked_clean"][comp] for r in rows)
                    den = sum(r["raw"] - r["masked_clean"][comp] for r in rows)
                    res[comp].append({"layer": layer, "recovery": summary(rec, projects),
                                      "recovery_ratio_of_means": round(num / den, 6)})
        den = [r["raw"] - r["masked_clean"]["resid"] for r in rows]
        write_json(path, st.base({
            "step": "locate (activation patching)", "complete": final,
            "selection": "name_visible unseen-test functions (shuffled with seed+1) whose raw prompt's argmax at "
                         "the last prompt token is the gold first token and whose masked prompt's is not",
            "patched_positions": "last prompt token + gold-name tokens, aligned from the end; string positions "
                                 "are not patched (masked strings change length, so they have no counterpart)",
            "metric": "gold-name log-prob (sum over its tokens, teacher-forced); recovery = (patched - masked) / "
                      "(raw - masked) per function; masked = the unpatched row of the same batch (clean rerun)",
            "components": {"attn": "self_attn output", "mlp": "mlp output", "resid": "block output (residual)"},
            "n_target": st.args.locate_n, "n": len(rows), "n_screened": len(rows) + len(rejected),
            "n_projects": len({r["project"] for r in rows}),
            "raw_minus_masked_logprob": summary(den, [r["project"] for r in rows]) if rows else None,
            "results": res, "functions": rows, "rejected": rejected}))

    for i in cand:
        if len(rows) >= st.args.locate_n:
            break
        raw_rec, m_rec = st.test[i], st.test_m[i]
        if raw_rec["id"] in done:
            continue
        g = st.gold_ids(raw_rec)
        pr, pm = st.prompt_ids(raw_rec) + g, st.prompt_ids(m_rec) + g
        n = len(g) + 1
        try:
            align_from_end(pr, pm, n)
        except ValueError:
            rejected[raw_rec["id"]] = "tails differ"
            continue
        with torch.no_grad():
            with capture_tail(st.model, specs, n) as cap:
                lr = st.model(input_ids=torch.tensor([pr], device=st.dev), logits_to_keep=n).logits
            lm = st.model(input_ids=torch.tensor([pm], device=st.dev), logits_to_keep=n).logits
        if int(lr[0, 0].argmax()) != g[0]:
            rejected[raw_rec["id"]] = "raw misses gold first token"
            continue
        if int(lm[0, 0].argmax()) == g[0]:
            rejected[raw_rec["id"]] = "masked predicts gold first token"
            continue
        raw_lp = float(st.tail_logprobs(lr, g)[0])
        row = {"id": raw_rec["id"], "project": raw_rec["project"], "gold": raw_rec["target_name"],
               "n_gold_tokens": len(g), "raw": round(raw_lp, 5), "masked_single": round(float(st.tail_logprobs(lm, g)[0]), 5),
               "masked_clean": {}, "patched": {}, "recovery": {}}
        x = torch.tensor([pm] * (L + 1), device=st.dev)
        for comp in COMPONENTS:
            plan = [(layer, comp, layer + 1, cap[(layer, comp)][0]) for layer in range(L)]
            with torch.no_grad(), patch_tail(st.model, plan, n):
                lp = st.tail_logprobs(st.model(input_ids=x, logits_to_keep=n).logits, g).tolist()
            clean, patched = lp[0], lp[1:]
            row["masked_clean"][comp] = round(clean, 5)
            row["patched"][comp] = [round(v, 5) for v in patched]
            row["recovery"][comp] = [round((v - clean) / (raw_lp - clean), 5) for v in patched]
        rows.append(row)
        if len(rows) % 20 == 0:
            save()
            log(f"locate {len(rows)}/{st.args.locate_n} ({len(rejected)} rejected, {time.time() - t0:.0f} s)")
    save(final=len(rows) >= st.args.locate_n)
    log(f"locate done: {len(rows)} functions -> {path}")


# ---------------------------------------------------------------------------------------------- step 2a
def user_span(st: Study, rec: dict, prompt: str) -> tuple[int, int]:
    msg = build_messages(rec, st.mcfg, st.tok)[1]["content"]
    start = prompt.index(msg)
    return start, start + len(msg) - len("Function name:")


def heads(st: Study) -> None:
    path = OUT / "heads.json"
    if path.exists() and read_json(path).get("complete"):
        log("heads: already complete")
        return
    in_eval = set(st.sample["name_visible"])
    pool = [i for i in st.visible if i not in in_eval]
    rank_set = sorted(random.Random(st.seed + 2).sample(pool, min(st.args.rank_n, len(pool))))
    total = torch.zeros(st.n_layers, st.n_heads, dtype=torch.float64)
    used, skipped, match_counts = 0, 0, []
    for k, i in enumerate(rank_set):
        rec = st.test[i]
        prompt = build_prompt(st.tok, rec, st.mcfg)
        enc = st.tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        p_ids, offs = enc["input_ids"], enc["offset_mapping"]
        g = st.gold_ids(rec)
        texts = {ALNUM.sub("", st.tok.decode([t]).lower()) for t in g}
        texts = {t for t in texts if len(t) >= 2}
        lo, hi = user_span(st, rec, prompt)
        match = [j for j, (a, b) in enumerate(offs) if a >= lo and b <= hi
                 and ALNUM.sub("", st.tok.decode([p_ids[j]]).lower()) in texts]
        if not match:
            skipped += 1
            continue
        seq = p_ids + g
        rows = list(range(len(p_ids) - 1, len(seq) - 1))  # positions that predict a gold token
        with torch.no_grad(), attention_rows(st.model, rows) as att:
            st.model(input_ids=torch.tensor([seq], device=st.dev), logits_to_keep=1)
        mi = torch.tensor(match, device=st.dev)
        for layer in range(st.n_layers):
            total[layer] += att[layer][0][:, :, mi].sum(-1).mean(-1).double().cpu()
        used += 1
        match_counts.append(len(match))
        if (k + 1) % 100 == 0:
            log(f"heads {k + 1}/{len(rank_set)}")
    score = total / max(used, 1)
    flat = sorted(((float(score[l_, h]), l_, h) for l_ in range(st.n_layers) for h in range(st.n_heads)), reverse=True)
    write_json(path, st.base({
        "step": "heads (copy-head scores)", "complete": True,
        "ranking_set": f"{len(rank_set)} name_visible unseen-test functions outside the ablation sample (seed+2)",
        "score": "mean over functions of: attention from the positions that predict a gold token (last prompt token "
                 "and gold tokens but the last), summed over user-message tokens whose text (lower case, letters "
                 "and digits only, >= 2 chars) equals one of the gold name's token texts, averaged over positions",
        "n_scored": used, "n_skipped_no_matching_token": skipped,
        "matching_tokens_per_function": {"mean": round(sum(match_counts) / max(used, 1), 2),
                                         "median": statistics.median(match_counts) if match_counts else None},
        "ranking": [{"layer": l_, "head": h, "score": round(s, 6)} for s, l_, h in flat],
        "score_matrix": [[round(float(v), 6) for v in row] for row in score],
        "ranking_ids": [st.test[i]["id"] for i in rank_set]}))
    log(f"heads: top 10 {[(r[1], r[2], round(r[0], 3)) for r in flat[:10]]}")


# ---------------------------------------------------------------------------------------------- step 2b
def head_means(st: Study) -> torch.Tensor:
    path = st.cache / f"head_means_val{st.args.mean_n}.pt"
    if path.exists():
        return torch.load(path)
    recs = random.Random(st.seed + 4).sample(st.val, st.args.mean_n)
    d = head_dim(st.model)
    total = torch.zeros(st.n_layers, st.n_heads, d, dtype=torch.float64)
    count = 0
    layers = list(range(st.n_layers))
    for r in recs:
        ids = st.prompt_ids(r)
        with torch.no_grad(), capture_o_proj_inputs(st.model, layers) as cap:
            st.model(input_ids=torch.tensor([ids], device=st.dev), logits_to_keep=1)
        for layer in layers:
            total[layer] += cap[layer][0].double().view(len(ids), st.n_heads, d).sum(0).cpu()
        count += len(ids)
    means = (total / count).float()
    torch.save(means, path)
    return means


def run_ablation(st: Study, path: Path, conditions: dict[str, list[tuple[int, int]]], meta: dict, final_fn) -> dict:
    """Mean-ablate each condition's heads on the 1000 + 1000 sample (raw prompts): F1 / exact match of greedy
    generation and gold-name log-prob, paired against a clean rerun made in the same run. Saves after every
    condition and group and resumes from ``path``. ``final_fn(results)`` adds the summary once all are done."""
    means = head_means(st).to(st.dev)
    prev = read_json(path) if path.exists() else {}
    res: dict = prev.get("results", {})
    groups = {g: [st.test[i] for i in ix] for g, ix in st.sample.items()}

    def save(final: bool = False) -> None:
        write_json(path, st.base({
            **meta, "complete": final,
            "metrics": "raw F1 / exact match of greedy generation (as make eval) and teacher-forced gold-name "
                       "log-prob, paired against the clean rerun in this script",
            "sample": {g: len(v) for g, v in groups.items()},
            "conditions": {c: [list(h) for h in hs] for c, hs in conditions.items()},
            "results": res, **(final_fn(res) if final else {})}))

    for group, recs in groups.items():
        g = res.setdefault(group, {})
        if "clean" not in g:
            projects = [r["project"] for r in recs]
            toks = [p["tokens"] for p in st.pred.predict_records(recs, desc=f"{group} clean")]
            lp = st.gold_logprob_batch(recs)
            g["clean"] = {**scored(recs, toks), "gold_logprob": summary(lp, projects),
                          "_tokens": toks, "_logprob": lp}
            save()
    for cname, hs in conditions.items():
        for group, recs in groups.items():
            g = res[group]
            if cname in g:
                continue
            projects = [r["project"] for r in recs]
            clean_toks, clean_lp = g["clean"]["_tokens"], g["clean"]["_logprob"]
            with head_mean_ablation(st.model, hs, means):
                toks = [p["tokens"] for p in st.pred.predict_records(recs)]
                lp = st.gold_logprob_batch(recs)
            g[cname] = {**scored(recs, toks), "minus_clean": paired(recs, toks, clean_toks),
                        "gold_logprob": summary(lp, projects),
                        "gold_logprob_minus_clean": paired_diff(lp, clean_lp, projects)}
            save()
            log(f"{group} {cname}: F1 {g[cname]['f1']:.4f} (clean {g['clean']['f1']:.4f}, "
                f"diff {g[cname]['minus_clean']['f1']['diff']:+.4f}), log-prob diff "
                f"{g[cname]['gold_logprob_minus_clean']['diff']:+.3f}")
    save(final=True)
    return res


def ablate(st: Study) -> None:
    path = OUT / "ablation.json"
    ranking = read_json(OUT / "heads.json")["ranking"]
    top = [(r["layer"], r["head"]) for r in ranking]
    outside = top[10:]
    rng = random.Random(st.seed + 3)
    conditions: dict[str, list[tuple[int, int]]] = {f"top{k}": top[:k] for k in (3, 5, 10)}
    for k in (3, 5, 10):
        for d in range(5):
            conditions[f"random{k}_draw{d + 1}"] = sorted(rng.sample(outside, k))
    meta = {"step": "ablate (mean ablation of heads)",
            "method": "each listed head's slice of the o_proj input replaced by its mean over all prompt positions "
                      f"of {st.args.mean_n} val functions (seed+4), at every position and generated token; random "
                      "draws (seed+3) come from the heads outside the top 10"}
    res = run_ablation(st, path, conditions, meta, lambda r: {"rule": rule(r)})
    log(f"ablation done -> {path}; rule: {rule(res)['passed']}")


def control(st: Study) -> None:
    """Second copy-head test (DECISIONS #96, designed after #94's control failed): the top 10 against 50 random
    10-head sets matched by layer, and the top 5 (all in layer 16) against 50 random 5-head sets of layer 16."""
    path = OUT / "control50.json"
    ranking = read_json(OUT / "heads.json")["ranking"]
    top = [(r["layer"], r["head"]) for r in ranking]
    top10, top5 = top[:10], top[:5]
    layer = top5[0][0]
    if any(lay != layer for lay, _ in top5):
        raise ValueError(f"the top 5 heads are not all in one layer: {top5}")
    n = st.args.control_n
    matched, exact = matched_draws(top10, st.n_layers, st.n_heads, n, random.Random(st.seed + 5))
    within = layer_draws(layer, top5, st.n_heads, 5, n, random.Random(st.seed + 6))
    conditions: dict[str, list[tuple[int, int]]] = {"top10": top10}
    conditions.update({f"matched10_set{i + 1:02d}": s for i, s in enumerate(matched)})
    conditions["top5"] = top5
    conditions.update({f"layer{layer}_5_set{i + 1:02d}": s for i, s in enumerate(within)})

    def stats(res: dict, top_name: str, prefix: str) -> dict:
        vis, hid = res["name_visible"], res["not_visible"]
        names = [c for c in conditions if c.startswith(prefix)]
        return control_stats(vis[top_name]["minus_clean"]["f1"]["diff"],
                             [vis[c]["minus_clean"]["f1"]["diff"] for c in names],
                             hid[top_name]["minus_clean"]["f1"]["diff"],
                             [hid[c]["minus_clean"]["f1"]["diff"] for c in names])

    def final(res: dict) -> dict:
        a = stats(res, "top10", "matched10_")
        b = stats(res, "top5", f"layer{layer}_5_")
        return {"rule": {"rule": "DECISIONS #96 (designed after #94's control failed): copy heads confirmed only if "
                                 "the top-10 drop in raw F1 on name_visible is larger than all 50 layer-matched "
                                 "random drops (empirical p < 0.02), at least 5 x |median random drop|, and the "
                                 "top-10 not-visible change lies within the random 5th-95th percentile", **a},
                "within_layer": {"note": f"descriptive, no pre-registered rule: the top 5 heads (all layer {layer}) "
                                         f"against {n} random 5-head sets of the other heads of layer {layer}; the "
                                         "same statistics as the rule", **b}}

    meta = {"step": "control (50 random head sets, DECISIONS #96)", "label_rule": "designed after #94's control failed",
            "method": "mean ablation as in ablation.json (same head means). matched10: per top-10 head a random head "
                      "of the same layer outside the top 10 (seed+5); layer_5: random 5-head sets of the top-5 "
                      "heads' layer without the top 5 (seed+6); all sets distinct",
            "matched10_fully_layer_matched": sum(exact)}
    res = run_ablation(st, path, conditions, meta, final)
    f = final(res)
    log(f"control done -> {path}; rule passed: {f['rule']['passed']} (p {f['rule']['empirical_p']}); "
        f"within layer: p {f['within_layer']['empirical_p']}")


def rule(res: dict) -> dict:
    """DECISIONS #94, fixed before step 2 was run."""
    vis, hid = res["name_visible"], res["not_visible"]
    top = vis["top10"]["minus_clean"]["f1"]
    randoms = {c: vis[c]["minus_clean"]["f1"]["diff"] for c in vis if c.startswith("random10_")}
    hid_d = hid["top10"]["minus_clean"]["f1"]["diff"]
    c1 = top["diff"] <= -0.10 and top["ci95_projects"][1] < 0
    c2 = all(abs(v) <= 0.02 for v in randoms.values())
    c3 = abs(hid_d) <= 0.02
    return {"rule": "DECISIONS #94: copy heads found only if mean-ablating the top 10 lowers raw F1 on name_visible "
                    "by >= 10 points with the project CI excluding 0, every random draw of 10 heads changes it by at "
                    "most 2 points, and the not-visible group changes by at most 2 points",
            "top10_name_visible_f1_diff": top["diff"], "top10_name_visible_ci95_projects": top["ci95_projects"],
            "random10_name_visible_f1_diffs": randoms, "top10_not_visible_f1_diff": hid_d,
            "conditions_met": {"top10_drop": c1, "random_controls": c2, "not_visible": c3},
            "passed": c1 and c2 and c3}


# ---------------------------------------------------------------------------------------------- step 3
def sae_splice(st: Study) -> None:
    path = OUT / "sae_splice.json"
    cache = st.paths.models / "sae_copy"
    icfg = st.cfg["interp"]
    x_fit = torch.load(cache / "fit.pt")
    norm = Normalizer(x_fit.float())
    sae = TopKSAE(x_fit.shape[1], icfg["sae_width"], icfg["sae_k"]).to(st.dev)
    sae.load_state_dict(torch.load(cache / "sae.pt"))
    sae.eval()
    layer = icfg["layer"]

    def recon(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return norm.inverse(sae(norm(x.float()))[0]).to(x.dtype)

    prev = read_json(path) if path.exists() else {}
    res: dict = prev.get("results", {})
    for kind, src in (("raw", st.test), ("masked", st.test_m)):
        for group, ix in st.sample.items():
            key = f"{kind}/{group}"
            if key in res:
                continue
            recs = [src[i] for i in ix]
            clean = [p["tokens"] for p in st.pred.predict_records(recs, desc=f"{key} clean")]
            with last_token_hook(st.model, layer, recon):
                spl = [p["tokens"] for p in st.pred.predict_records(recs, desc=f"{key} sae")]
            res[key] = {"clean": scored(recs, clean), "sae_reconstruction": scored(recs, spl),
                        "minus_clean": paired(recs, spl, clean)}
            log(f"sae {key}: clean F1 {res[key]['clean']['f1']:.4f}, spliced {res[key]['sae_reconstruction']['f1']:.4f}")
            write_json(path, st.base({
                "step": "sae (SAE reconstruction spliced in)", "complete": False,
                "method": f"block {layer} output at the last prompt token (prompt pass only) replaced by the SAE "
                          "reconstruction (models/large_full/sae_copy/sae.pt, the SAE of results/large_full/"
                          "sae_copy.json, width 4096, k 32), the SAE error term dropped; same 1000 + 1000 sample "
                          "as the SAE ablation, paired against a clean rerun",
                "results": res}))
    out = read_json(path)
    out["complete"] = True
    write_json(path, out)
    log(f"sae splice done -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["locate", "heads", "ablate", "sae", "control", "all"], default="all")
    ap.add_argument("--config", default=str(ROOT / "configs/large_full.yaml"))
    ap.add_argument("--mvp-config", default=str(ROOT / "configs/mvp_full.yaml"), help="defines the unseen projects")
    ap.add_argument("--locate-n", type=int, default=300)
    ap.add_argument("--rank-n", type=int, default=500)
    ap.add_argument("--mean-n", type=int, default=300)
    ap.add_argument("--per-group", type=int, default=1000)
    ap.add_argument("--control-n", type=int, default=50, help="random head sets per control (step control)")
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    if a.out_dir:
        global OUT
        OUT = a.out_dir
    st = Study(a)
    steps = {"locate": [locate], "heads": [heads], "ablate": [heads, ablate], "sae": [sae_splice], "control": [heads, control],
             "all": [locate, heads, ablate, sae_splice, control]}[a.step]
    for fn in steps:
        fn(st)


if __name__ == "__main__":
    main()
