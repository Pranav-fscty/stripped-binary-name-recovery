"""Replay the first N optimiser steps of a training config on real batches and record peak VRAM.

The capped MVP run did not log GPU memory. This rebuilds its exact setup (same config, seed, batch
order, 4-bit base, LoRA targets, gradient checkpointing, target-only loss) and runs N steps; no
weights are saved. Batches are length-bucketed longest-first, so the longest batches come early.

  python scripts/agent_a_vram_replay.py --config configs/mvp.yaml --steps 40 --out results/agent-a/capped_vram_replay.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from namerec.config import Paths, load_config, read_jsonl  # noqa: E402
from namerec.model import compute_dtype, fixed_sample, load_model, load_tokenizer, set_seed  # noqa: E402
from namerec.train import LORA_TARGETS, bucket_by_length, collate, encode_example, target_only_loss  # noqa: E402

MAIN_DATASET = Path("/home/pranav/stripped-name-recovery/data/mvp/dataset")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/mvp.yaml"))
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_available():
        raise SystemExit("needs the GPU")
    cfg = load_config(args.config)
    tcfg, mcfg = cfg["train"], cfg["model"]
    dataset = Paths(cfg).dataset if (Paths(cfg).dataset / "train.jsonl").exists() else MAIN_DATASET
    set_seed(tcfg["seed"])
    tok = load_tokenizer(mcfg)
    train = fixed_sample(read_jsonl(dataset / "train.jsonl"), tcfg.get("max_train_samples"), tcfg["seed"])
    data = [encode_example(tok, r, mcfg) for r in train]
    torch.cuda.reset_peak_memory_stats()
    model = load_model(mcfg, for_training=True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=tcfg.get("gradient_checkpointing", True))
    model = get_peft_model(model, LoraConfig(
        r=tcfg["lora_r"], lora_alpha=tcfg["lora_alpha"], lora_dropout=tcfg["lora_dropout"],
        target_modules=tcfg.get("lora_targets", LORA_TARGETS), task_type="CAUSAL_LM"))
    after_load = torch.cuda.max_memory_allocated()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=0.0)
    bs, accum = tcfg["batch_size"], tcfg.get("grad_accum", 1)
    gen = torch.Generator().manual_seed(tcfg["seed"])
    order = bucket_by_length(torch.randperm(len(data), generator=gen).tolist(), [len(d[0]) for d in data],
                             bs * accum * 16)
    model.train()
    dev, dtype = model.device, compute_dtype()
    t0, max_len, per_step = time.time(), 0, []
    for step in range(args.steps):
        chunk = order[step * bs * accum: (step + 1) * bs * accum]
        for a in range(0, len(chunk), bs):
            batch = [data[i] for i in chunk[a: a + bs]]
            max_len = max(max_len, max(len(x[0]) for x in batch))
            ids, mask, labels = (t.to(dev) for t in collate(batch, tok.pad_token_id))
            with torch.autocast("cuda", dtype=dtype):
                loss = target_only_loss(model, ids, mask, labels) / math.ceil(len(chunk) / bs)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        per_step.append(round(torch.cuda.max_memory_allocated() / 1e9, 3))
    torch.cuda.synchronize()
    replay_peak = torch.cuda.max_memory_allocated()
    # worst case for the whole run: one micro-batch of the `bs` longest training examples
    longest = sorted(range(len(data)), key=lambda i: -len(data[i][0]))[:bs]
    ids, mask, labels = (t.to(dev) for t in collate([data[i] for i in longest], tok.pad_token_id))
    with torch.autocast("cuda", dtype=dtype):
        loss = target_only_loss(model, ids, mask, labels) / accum
    loss.backward()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    out = {
        "config": args.config, "steps_replayed": args.steps, "batch_size": bs, "grad_accum": accum,
        "longest_sequence_tokens": max_len,
        "longest_sequence_in_train_set": max(len(d[0]) for d in data),
        "peak_allocated_gb_replay": round(replay_peak / 1e9, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_allocated_note": "max over the replay and one worst-case micro-batch of the longest examples",
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
        "allocated_after_model_load_gb": round(after_load / 1e9, 3),
        "peak_allocated_gb_after_each_step": per_step,
        "seconds_per_step": round((time.time() - t0) / args.steps, 3),
        "device": torch.cuda.get_device_name(0), "compute_dtype": str(dtype).replace("torch.", ""),
        "method": "same config/seed/batch order as the run; torch.cuda.max_memory_allocated",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "peak_allocated_gb_after_each_step"}))


if __name__ == "__main__":
    main()
