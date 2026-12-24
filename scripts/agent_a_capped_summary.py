"""Summarise the old 30-minute (capped) MVP training run from the logs that still exist.

Sources:
  * results/mvp/train.json (written by the run itself)
  * the Claude Code session transcript of the session that ran it: the trainer only printed its
    loss to stdout every 20 steps, the console log was not saved, so the transcript holds the only
    surviving step lines; it also holds the GPU memory probes run before training
  * optionally results/agent-a/capped_vram_replay.json (a short replay of the capped config on real
    batches, measured with torch.cuda.max_memory_allocated) when it exists

Usage: python scripts/agent_a_capped_summary.py [--transcript PATH] [--out results/agent-a/capped_run_summary.json]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRANSCRIPT = (Path.home() / ".claude/projects/-home-pranav-stripped-name-recovery/"
                      "e340bd83-614c-471e-9bde-1b553b677df0.jsonl")
STEP = re.compile(r"\[train\] step (\d+)/(\d+) loss ([0-9.]+) ([0-9.]+) min")
PROBE = re.compile(r"B (\d+) (\d+) ([0-9.]+) s ([0-9.]+) GB")


def tool_results(transcript: Path):
    """(tool command, result text) pairs from a Claude Code transcript."""
    rows = [json.loads(line) for line in transcript.open() if line.strip()]
    cmds = {}
    for r in rows:
        for x in (r.get("message") or {}).get("content") or []:
            if isinstance(x, dict) and x.get("type") == "tool_use":
                cmds[x["id"]] = (r.get("timestamp"), (x.get("input") or {}).get("command", ""))
    for r in rows:
        for x in (r.get("message") or {}).get("content") or []:
            if isinstance(x, dict) and x.get("type") == "tool_result":
                c = x.get("content")
                text = c if isinstance(c, str) else "\n".join(
                    y.get("text", "") for y in (c or []) if isinstance(y, dict))
                ts, cmd = cmds.get(x.get("tool_use_id"), (None, ""))
                yield ts, cmd, text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT)
    ap.add_argument("--train-json", type=Path, default=ROOT / "results/mvp/train.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results/agent-a/capped_run_summary.json")
    args = ap.parse_args()

    tr = json.loads(args.train_json.read_text())
    eff_batch = tr["batch_size"] * tr["grad_accum"]
    steps_per_epoch = -(-tr["n_train"] // eff_batch)

    planned = tr["planned_steps"]
    step_lines, probes = {}, {}
    for ts, cmd, text in tool_results(args.transcript):
        for m in STEP.finditer(text):
            if int(m.group(2)) == planned:
                step_lines[int(m.group(1))] = {"step": int(m.group(1)), "loss_mean_last20": float(m.group(3)),
                                               "minutes": float(m.group(4)), "logged_at": ts}
        # memory probe of the exact capped configuration (attention-only LoRA + gradient checkpointing)
        if "cfg attn+ckpt" in text:
            block = text.split("cfg attn+ckpt", 1)[1].split("cfg ", 1)[0]
            for m in PROBE.finditer(block):
                key = f"B{m.group(1)}_T{m.group(2)}"
                probes[key] = {"batch": int(m.group(1)), "seq_len": int(m.group(2)),
                               "seconds_per_microbatch": float(m.group(3)), "peak_allocated_gb": float(m.group(4)),
                               "measured_at": ts}

    curve = [{"step": 1, "loss": tr["first_loss"], "source": "results/mvp/train.json first_loss"}]
    curve += [{**v, "source": "stdout line in session transcript"} for _, v in sorted(step_lines.items())]
    curve.append({"step": tr["steps"], "loss_mean_last20": tr["final_loss_mean20"],
                  "source": "results/mvp/train.json final_loss_mean20"})

    replay_f = ROOT / "results/agent-a/capped_vram_replay.json"
    replay = json.loads(replay_f.read_text()) if replay_f.exists() else None

    out = {
        "run": tr["label"], "base_model": tr["base_model"], "device": tr["device"],
        "quantization": tr["quantization"], "lora_targets": tr["lora_targets"], "lora_r": tr["lora_r"],
        "batch_size": tr["batch_size"], "grad_accum": tr["grad_accum"], "effective_batch": eff_batch,
        "n_train": tr["n_train"], "steps_per_epoch": steps_per_epoch,
        "steps_completed": tr["steps"], "steps_planned": planned,
        "epochs_completed": round(tr["steps"] / steps_per_epoch, 3),
        "epochs_planned": round(planned / steps_per_epoch, 3),
        "train_examples_seen": tr["steps"] * eff_batch,
        "stopped_by": tr["stopped_by"], "train_minutes": tr["train_minutes"],
        "loss_curve": curve,
        "loss_curve_note": ("The trainer printed a 20-step running mean to stdout and did not save it; the "
                            "console log was not kept. Only these points survive."),
        "val_loss": {"value": tr["val_loss"], "when": "once, after training stopped",
                     "n_val_functions": 200},
        "peak_vram": {
            "measured_during_run": None,
            "note": "the capped run did not record GPU memory",
            "probe_same_config_synthetic_batches": probes or None,
            "replay_on_real_batches": replay,
        },
        "sources": {"train_json": str(args.train_json.relative_to(ROOT)), "transcript": str(args.transcript)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("steps_completed", "steps_planned", "epochs_completed", "stopped_by")}))
    print("loss curve:", [(c["step"], c.get("loss", c.get("loss_mean_last20"))) for c in curve])
    print("probe:", probes)


if __name__ == "__main__":
    main()
