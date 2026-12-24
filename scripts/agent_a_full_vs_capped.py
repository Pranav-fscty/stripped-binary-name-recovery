"""Put the full MVP run next to the 30-minute capped run: training facts, best epoch, test metrics
with 95% CIs (overall and per compiler x opt), and the paired difference.

Inputs are files written by other code:
  --full-run-dir   results dir of the full run (train.json, train_curve.json); copied into results/agent-a/full_run/
  --full-eval      output of scripts/agent_a_eval_adapter.py for the best full-run adapter (with --compare-to capped)
  --capped-eval    output of scripts/agent_a_eval_adapter.py for the capped run
  --capped-summary results/agent-a/capped_run_summary.json
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p: Path) -> dict:
    return json.loads(Path(p).read_text())


def metrics(ev: dict) -> dict:
    out = {}
    for kind in ("raw", "masked"):
        o = ev[kind]["overall"]
        out[kind] = {
            "n": o["n"],
            **{m: {"value": o[m], "ci95": o["ci95"][m]} for m in ("exact_match", "precision", "recall", "f1")},
            "by_variant": {v: {"f1": x["f1"], "f1_ci95": x["ci95"]["f1"],
                               "exact_match": x["exact_match"], "exact_match_ci95": x["ci95"]["exact_match"]}
                           for v, x in ev[kind]["by_variant"].items()},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-run-dir", type=Path, default=Path("/home/pranav/stripped-name-recovery/results/mvp_full"))
    ap.add_argument("--full-adapter", type=Path, default=Path("/home/pranav/stripped-name-recovery/models/mvp_full/adapter"))
    ap.add_argument("--full-eval", type=Path, default=ROOT / "results/agent-a/eval_full.json")
    ap.add_argument("--capped-eval", type=Path, default=ROOT / "results/agent-a/eval_capped.json")
    ap.add_argument("--capped-summary", type=Path, default=ROOT / "results/agent-a/capped_run_summary.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results/agent-a/full_vs_capped.json")
    args = ap.parse_args()

    copy_dir = ROOT / "results/agent-a/full_run"
    copy_dir.mkdir(parents=True, exist_ok=True)
    for f in ("train.json", "train_curve.json"):
        shutil.copy2(args.full_run_dir / f, copy_dir / f)
    tr = load(args.full_run_dir / "train.json")
    fe, ce, cs = load(args.full_eval), load(args.capped_eval), load(args.capped_summary)
    if Path(fe["adapter"]).resolve() != args.full_adapter.resolve():
        raise SystemExit(f"full eval used {fe['adapter']}, expected {args.full_adapter}")

    sel = tr["selected"]
    out = {
        "test_set": {"dataset": fe["dataset"], "n_raw": fe["raw"]["overall"]["n"], "n_masked": fe["masked"]["overall"]["n"]},
        "full": {
            "label": tr["label"], "adapter": str(args.full_adapter.resolve()),
            "selected_by": sel["by"], "best_epoch": sel.get("epoch"), "best_step": sel.get("step"),
            "best_val_masked_f1": sel.get("val_masked_f1"), "best_val_raw_f1": sel.get("val_raw_f1"),
            "epoch_history": tr["epoch_history"],
            "steps": tr["steps"], "planned_steps": tr["planned_steps"], "epochs_completed": tr["epochs_completed"],
            "stopped_by": tr["stopped_by"], "train_minutes": tr["train_minutes"],
            "batch_size": tr["batch_size"], "grad_accum": tr["grad_accum"], "compute_dtype": tr.get("compute_dtype"),
            "peak_vram_gb": tr.get("peak_vram_gb"), "peak_vram_reserved_gb": tr.get("peak_vram_reserved_gb"),
            "first_loss": tr["first_loss"], "final_loss_mean20": tr["final_loss_mean20"],
            "resumed_from_steps": tr.get("resumed_from_steps", []),
            "eval_device": fe.get("device"), "eval_precision": fe.get("precision"),
            "test": metrics(fe),
        },
        "capped": {
            "label": cs["run"], "adapter": "/home/pranav/stripped-name-recovery/models/mvp/adapter",
            "steps": cs["steps_completed"], "planned_steps": cs["steps_planned"],
            "epochs_completed": cs["epochs_completed"], "stopped_by": cs["stopped_by"],
            "train_minutes": cs["train_minutes"], "batch_size": cs["batch_size"], "grad_accum": cs["grad_accum"],
            "val_loss_end": cs["val_loss"]["value"],
            "peak_vram_gb": (cs["peak_vram"].get("replay_on_real_batches") or {}).get("peak_allocated_gb"),
            "peak_vram_source": "replay on real batches (results/agent-a/capped_vram_replay.json)"
            if cs["peak_vram"].get("replay_on_real_batches") else "not recorded",
            "test": metrics(ce),
        },
        "full_minus_capped": fe.get("compare"),
        "sources": {"full_train": str(copy_dir / "train.json"), "full_eval": str(args.full_eval),
                    "capped_eval": str(args.capped_eval), "capped_summary": str(args.capped_summary)},
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    for kind in ("raw", "masked"):
        f, c = out["full"]["test"][kind]["f1"], out["capped"]["test"][kind]["f1"]
        d = out["full_minus_capped"][kind]["f1"]
        print(f"{kind}: full F1 {f['value']:.4f} {f['ci95']}  capped F1 {c['value']:.4f} {c['ci95']}  "
              f"diff {d['diff']:.4f} {d['ci95']}")


if __name__ == "__main__":
    main()
