"""QLoRA fine-tuning with a plain PyTorch loop.

Fixed seeds; optional step and wall-clock caps; optional per-epoch validation with best-model
selection (by validation masked subtoken F1); resumable checkpoints every N optimiser steps.
"""
from __future__ import annotations

import math
import time

from .config import Paths, read_jsonl, stage_timer, write_json
from .model import compute_dtype, fixed_sample, has_gpu, load_model, load_tokenizer, set_seed
from .prompt import build_prompt

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CPU_TIME_CAP_MIN = 30


def encode_example(tokenizer, rec: dict, mcfg: dict) -> tuple[list[int], list[int]]:
    """input ids and labels; the loss only covers the target name + end-of-turn token."""
    p = tokenizer(build_prompt(tokenizer, rec, mcfg), add_special_tokens=False)["input_ids"]
    t = tokenizer(rec["target_name"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return p + t, [-100] * len(p) + t


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int):
    import torch

    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        labels[i, : len(y)] = torch.tensor(y)
        mask[i, : len(x)] = 1
    return ids, mask, labels


def target_only_loss(model, ids, mask, labels):
    """Cross-entropy on the target-name tokens only.

    The vocabulary projection is applied just to the positions that carry a label. Projecting
    every position (the default ``model(..., labels=...)`` path) needs batch x seq x 152k logits,
    which does not fit in 6 GB of VRAM for 1k-token prompts.
    """
    import torch.nn.functional as F

    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = core.model(input_ids=ids, attention_mask=mask).last_hidden_state
    targets = labels[:, 1:]
    keep = targets != -100
    logits = core.lm_head(hidden[:, :-1][keep])
    return F.cross_entropy(logits.float(), targets[keep])


def bucket_by_length(order: list[int], lengths: list[int], chunk: int) -> list[int]:
    """Keep the random order at chunk level but sort by length inside each chunk (less padding)."""
    out: list[int] = []
    for i in range(0, len(order), chunk):
        out.extend(sorted(order[i: i + chunk], key=lambda j: (-lengths[j], j)))
    return out


def lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    return base_lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def _val_generation(model, tok, mcfg: dict, val_raw: list[dict], val_masked: list[dict]) -> dict:
    """Greedy generation on the validation set (raw and string-masked); subtoken F1 / EM."""
    import torch

    from .metrics import aggregate
    from .model import Predictor

    core = model.get_base_model()
    use_cache = core.config.use_cache
    core.config.use_cache = True  # gradient checkpointing turns the KV cache off; generation needs it
    model.eval()
    pred = Predictor(mcfg, model=model, tokenizer=tok)
    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=compute_dtype(), enabled=has_gpu()):
        for kind, recs in (("raw", val_raw), ("masked", val_masked)):
            p = pred.predict_records(recs)
            out[kind] = aggregate((x["tokens"], r["tokens"]) for x, r in zip(p, recs))
    core.config.use_cache = use_cache
    model.train()
    return out


def _save_checkpoint(ckpt_dir, model, state: dict) -> None:
    """Write adapter + optimiser/RNG state to <dir>.tmp, then swap it in (a crash never leaves half a checkpoint)."""
    import shutil

    import torch

    tmp = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(str(tmp / "adapter"))
    torch.save(state, tmp / "state.pt")
    old = ckpt_dir.with_name(ckpt_dir.name + ".old")
    if ckpt_dir.exists():
        ckpt_dir.rename(old)
    tmp.rename(ckpt_dir)
    if old.exists():
        shutil.rmtree(old)


def string_dropout(records: list[dict], p: float, seed: int) -> tuple[list[dict], int]:
    """Training-only augmentation: each record, independently with probability p, gets the same string masking as
    the masked test set (namerec.clean.mask_record: every string literal that contains a name subtoken is
    replaced). The choice is drawn once per record from its own seeded generator, so it does not depend on
    record order and is identical when a run resumes. Returns (records, number of records masked)."""
    import random

    from .clean import mask_record

    if not p:
        return records, 0
    out, n = [], 0
    for rec in records:
        if random.Random(f"{seed}:{rec['id']}").random() < p:
            out.append(mask_record(rec))
            n += 1
        else:
            out.append(rec)
    return out, n


def load_splits(paths: Paths, tcfg: dict) -> tuple[list[dict], list[dict], int]:
    """(train, val, n_string_dropout). String dropout touches the training records only; val is read as is."""
    train = fixed_sample(read_jsonl(paths.dataset / "train.jsonl"), tcfg.get("max_train_samples"), tcfg["seed"])
    train, n_dropped = string_dropout(train, float(tcfg.get("string_dropout_p") or 0.0), tcfg["seed"])
    return train, read_jsonl(paths.dataset / "val.jsonl"), n_dropped


def run(cfg: dict) -> None:
    import shutil

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict

    from .clean import mask_record

    paths = Paths(cfg)
    tcfg, mcfg = cfg["train"], cfg["model"]
    with stage_timer(paths, "train"):
        set_seed(tcfg["seed"])
        gpu = has_gpu()
        dtype = compute_dtype()
        tok = load_tokenizer(mcfg)
        train, val_all, n_dropout = load_splits(paths, tcfg)
        if n_dropout:
            print(f"[train] string dropout: {n_dropout}/{len(train)} training functions string-masked "
                  f"(p={tcfg['string_dropout_p']})")
        val = fixed_sample(val_all, tcfg.get("val_loss_samples", 200), tcfg["seed"])
        data = [encode_example(tok, r, mcfg) for r in train]
        val_data = [encode_example(tok, r, mcfg) for r in val]
        eval_each_epoch = bool(tcfg.get("eval_each_epoch", False))
        val_gen_raw = fixed_sample(val_all, tcfg.get("val_eval_samples"), tcfg["seed"])
        val_gen_masked = [mask_record(r) for r in val_gen_raw]

        model = load_model(mcfg, for_training=True)
        # Gradient checkpointing keeps activation memory at ~2 GB for 4 x 1.2k-token batches;
        # without it the run spills out of 6 GB of VRAM and becomes several times slower.
        ckpt = tcfg.get("gradient_checkpointing", True)
        if gpu and mcfg.get("load_in_4bit", True):
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=ckpt)
        elif ckpt:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=tcfg["lora_r"], lora_alpha=tcfg["lora_alpha"], lora_dropout=tcfg["lora_dropout"],
            target_modules=tcfg.get("lora_targets", LORA_TARGETS), task_type="CAUSAL_LM",
        ))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=0.0)
        # fp16 needs loss scaling; bf16 and fp32 do not.
        scaler = torch.amp.GradScaler("cuda", enabled=gpu and dtype == torch.float16)

        bs, accum = tcfg["batch_size"], tcfg.get("grad_accum", 1)
        steps_per_epoch = math.ceil(len(data) / (bs * accum))
        epochs = tcfg["epochs"]
        total = min(tcfg["max_steps"], epochs * steps_per_epoch)
        cap = tcfg.get("time_cap_minutes")
        cap_min = (cap if cap is not None else float("inf")) if gpu else min(cap or CPU_TIME_CAP_MIN, CPU_TIME_CAP_MIN)
        warmup = max(1, int(0.05 * total))
        ckpt_every = tcfg.get("checkpoint_every")
        ckpt_dir = paths.models / "checkpoint"
        best_dir = paths.models / "adapter"
        gen = torch.Generator().manual_seed(tcfg["seed"])
        dev = model.device
        lengths = [len(d[0]) for d in data]

        # ---- state (restored from a checkpoint when resuming) ----
        st = {"step": 0, "epoch": 0, "batch_offset": 0, "epoch_gen_state": gen.get_state(),
              "losses": [], "lrs": [], "history": [], "best": None, "elapsed_min": 0.0, "resumed_from": []}
        if tcfg.get("resume", True) and (ckpt_dir / "state.pt").exists():
            from safetensors.torch import load_file

            saved = torch.load(ckpt_dir / "state.pt", weights_only=False)
            set_peft_model_state_dict(model, load_file(str(ckpt_dir / "adapter" / "adapter_model.safetensors")))
            opt.load_state_dict(saved.pop("optimizer"))
            scaler.load_state_dict(saved.pop("scaler"))
            torch.set_rng_state(saved.pop("torch_rng"))
            cuda_rng = saved.pop("cuda_rng")
            if gpu and cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            st.update(saved)
            st["resumed_from"].append(st["step"])
            print(f"[train] resumed from checkpoint at step {st['step']} (epoch {st['epoch']}, "
                  f"batch {st['batch_offset']})", flush=True)

        def snapshot() -> dict:
            return {**st, "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if gpu else None}

        def write_curve() -> None:
            write_json(paths.results / "train_curve.json", {
                "step_loss": [round(x, 4) for x in st["losses"]], "lr": st["lrs"],
                "steps_per_epoch": steps_per_epoch, "epochs": st["history"]})

        def batch_loss(batch):
            ids, mask, labels = (t.to(dev) for t in collate(batch, tok.pad_token_id))
            with torch.autocast("cuda", dtype=dtype, enabled=gpu):
                return target_only_loss(model, ids, mask, labels)

        def val_loss() -> float:
            model.eval()
            vl = []
            with torch.no_grad():
                for b in range(0, len(val_data), bs):
                    vl.append(batch_loss(val_data[b: b + bs]).item())
            model.train()
            return round(sum(vl) / max(1, len(vl)), 4)

        def end_of_epoch(epoch_done: float) -> None:
            # peak since start, measured before validation so it reflects training alone
            peak = round(torch.cuda.max_memory_allocated() / 1e9, 3) if gpu else None
            entry = {"epoch": round(epoch_done, 3), "step": st["step"], "peak_vram_train_gb": peak,
                     "train_loss_mean_epoch": round(sum(st["losses"][-steps_per_epoch:]) /
                                                    max(1, len(st["losses"][-steps_per_epoch:])), 4),
                     "val_loss": val_loss()}
            if eval_each_epoch:
                v = _val_generation(model, tok, mcfg, val_gen_raw, val_gen_masked)
                entry["val_raw_f1"], entry["val_masked_f1"] = v["raw"]["f1"], v["masked"]["f1"]
                entry["val_raw_em"], entry["val_masked_em"] = v["raw"]["exact_match"], v["masked"]["exact_match"]
                if st["best"] is None or entry["val_masked_f1"] > st["best"]["val_masked_f1"]:
                    st["best"] = dict(entry)
                    if best_dir.exists():
                        shutil.rmtree(best_dir)
                    model.save_pretrained(str(best_dir))
                    entry["saved_as_best"] = True
            st["history"].append(entry)
            print(f"[train] epoch {entry['epoch']}: {entry}", flush=True)
            write_curve()

        if gpu:
            torch.cuda.reset_peak_memory_stats()
        model.train()
        t0 = time.monotonic() - 60 * st["elapsed_min"]
        stopped = "max_steps"
        while st["step"] < total and st["epoch"] < epochs:
            gen.set_state(st["epoch_gen_state"])
            order = bucket_by_length(torch.randperm(len(data), generator=gen).tolist(), lengths, bs * accum * 16)
            next_epoch_gen = gen.get_state()
            for b in range(st["batch_offset"] * bs * accum, len(order), bs * accum):
                if st["step"] >= total:
                    break
                if (time.monotonic() - t0) / 60 > cap_min:
                    stopped = "time_cap"
                    break
                step = st["step"]
                lr = lr_at(step, total, tcfg["lr"], warmup)
                for g in opt.param_groups:
                    g["lr"] = lr
                chunk = order[b: b + bs * accum]
                loss_val = 0.0
                for a in range(0, len(chunk), bs):
                    loss = batch_loss([data[i] for i in chunk[a: a + bs]]) / math.ceil(len(chunk) / bs)
                    scaler.scale(loss).backward()
                    loss_val += loss.item()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                st["losses"].append(loss_val)
                st["lrs"].append(round(lr, 8))
                st["step"] += 1
                st["batch_offset"] += 1
                st["elapsed_min"] = (time.monotonic() - t0) / 60
                if st["step"] % 20 == 0 or st["step"] == total:
                    vram = f" vram {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if gpu else ""
                    print(f"[train] step {st['step']}/{total} loss {sum(st['losses'][-20:]) / len(st['losses'][-20:]):.4f} "
                          f"{st['elapsed_min']:.1f} min{vram}", flush=True)
                if ckpt_every and st["step"] % ckpt_every == 0:
                    _save_checkpoint(ckpt_dir, model, snapshot())
                    write_curve()
            if stopped == "time_cap":
                break
            # epoch finished (or max_steps reached inside it)
            epoch_done = st["epoch"] + st["batch_offset"] / steps_per_epoch
            st["epoch"] += 1
            st["batch_offset"] = 0
            st["epoch_gen_state"] = next_epoch_gen
            end_of_epoch(epoch_done)
            st["elapsed_min"] = (time.monotonic() - t0) / 60
            if ckpt_every:
                _save_checkpoint(ckpt_dir, model, snapshot())

        if stopped == "time_cap" or not eval_each_epoch:
            if stopped == "time_cap":
                end_of_epoch(st["epoch"] + st["batch_offset"] / steps_per_epoch)
                # checkpoint after the partial-epoch evaluation, so a resume neither repeats steps nor
                # disagrees with the adapter/ that evaluation may just have saved as the new best
                st["elapsed_min"] = (time.monotonic() - t0) / 60
                if ckpt_every:
                    _save_checkpoint(ckpt_dir, model, snapshot())
            if not eval_each_epoch:  # no model selection: the final weights are the result
                model.save_pretrained(str(best_dir))
        train_min = round((time.monotonic() - t0) / 60, 2)
        losses = st["losses"]
        tail = losses[-20:] or [float("nan")]
        best = st["best"] or (st["history"][-1] if st["history"] else {})
        write_curve()
        write_json(paths.results / "train.json", {
            "label": tcfg["label"], "base_model": mcfg["base"],
            "device": torch.cuda.get_device_name(0) if gpu else "cpu",
            "quantization": "4-bit nf4" if gpu and mcfg.get("load_in_4bit", True) else "none",
            "compute_dtype": str(dtype).replace("torch.", ""),
            "n_train": len(data), "string_dropout_p": float(tcfg.get("string_dropout_p") or 0.0), "n_string_dropout": n_dropout,
            "steps": st["step"], "planned_steps": total, "stopped_by": stopped,
            "epochs_planned": epochs, "epochs_completed": round(st["step"] / steps_per_epoch, 3),
            "first_loss": round(losses[0], 4) if losses else None,
            "final_loss_mean20": round(sum(tail) / len(tail), 4),
            "val_loss": best.get("val_loss"),
            "selected": ({"by": "val_masked_f1", **st["best"]} if eval_each_epoch and st["best"] else
                         {"by": "final weights"}),
            "epoch_history": st["history"],
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if gpu else None,
            "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3) if gpu else None,
            "resumed_from_steps": st["resumed_from"],
            "train_minutes": train_min,
            "trainable_params": sum(p.numel() for p in params),
            "lora_targets": list(tcfg.get("lora_targets", LORA_TARGETS)), "lora_r": tcfg["lora_r"],
            "batch_size": bs, "grad_accum": accum,
            "max_code_tokens": mcfg["max_code_tokens"],
        })
    print(f"[train] best adapter in {best_dir}")
