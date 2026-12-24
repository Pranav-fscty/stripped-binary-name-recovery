"""Headless end-to-end test of the Ghidra plugin on a held-out (test split) stripped binary.

Starts the FastAPI server with the trained adapter, runs plugin/RenameFunctions.java through
analyzeHeadless on the stripped binary, then scores the applied names against the symbol table
of the unstripped copy.
"""
from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import time
import urllib.request

from . import label
from .config import Paths, read_json, stage_timer, write_json
from .decompile import headless_command, java_env, run_headless
from .metrics import aggregate
from .names import is_stub_name, split_name


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(url: str, proc: subprocess.Popen, timeout: float = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("server exited early")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise TimeoutError("server did not start")


def score_report(report: dict, labels: dict[int, str]) -> dict:
    """Accuracy of plugin output against ground-truth symbols."""
    rows = []
    for fn in report["functions"]:
        truth = labels.get(int(fn["address"], 16))
        if truth is None or is_stub_name(truth):
            continue
        rows.append((fn, split_name(truth)))
    renamed = [(split_name(fn["name_in_program"]), t) for fn, t in rows if fn["renamed"]]
    everything = [(split_name(fn["predicted_name"]), t) for fn, t in rows]
    return {
        "n_fun_functions": report["n_fun_functions"],
        "n_with_ground_truth": len(rows),
        "n_renamed": len(renamed),
        "rename_rate": round(len(renamed) / max(1, len(rows)), 6),
        "renamed_only": aggregate(renamed),
        "all_predictions": aggregate(everything),
        "comments_ok": all(
            (fn["comment"] or "").startswith("original name: " + fn["original_name"])
            for fn, _ in rows if fn["renamed"]
        ),
    }


def run(cfg: dict) -> None:
    paths = Paths(cfg)
    with stage_timer(paths, "plugin_test"):
        split = read_json(paths.split_file)
        proj = next(p for p in cfg["project_defs"] if p["name"] == split["test"][0])
        target = proj["targets"][0]
        compiler, opt = cfg["plugin"]["variant"]
        stripped = paths.binary(proj["name"], target["name"], compiler, opt, True)
        unstripped = paths.binary(proj["name"], target["name"], compiler, opt, False)
        threshold = cfg["plugin"]["confidence_threshold"]

        port = free_port()
        url = f"http://127.0.0.1:{port}"
        server = subprocess.Popen(
            [sys.executable, "-m", "server.app", "--config", cfg["_path"], "--port", str(port)],
            cwd=paths.root,
        )
        report_path = paths.dataset / "plugin_report.json"
        report_path.unlink(missing_ok=True)
        proj_dir = paths.ghidra_tmp / "plugin_test"
        shutil.rmtree(proj_dir, ignore_errors=True)
        proj_dir.mkdir(parents=True)
        try:
            wait_for(url + "/health", server)
            cmd = headless_command(stripped, proj_dir, "RenameFunctions.java",
                                   [url, str(threshold), str(report_path)])
            log = run_headless(cmd, java_env(cfg["decompile"].get("jvm_heap_gb", 1)), 3600)
        finally:
            server.terminate()
            server.wait(timeout=30)
            shutil.rmtree(proj_dir, ignore_errors=True)
        if not report_path.exists():
            raise SystemExit("plugin produced no report:\n" + log[-3000:])
        report = read_json(report_path)
        syms = label.read_elf_symbols(unstripped)
        result = score_report(report, label.ghidra_labels(syms, int(report["image_base"], 16)))
        result.update({
            "label": cfg["train"]["label"],
            "binary": f"{proj['name']}/{target['name']} {compiler}-{opt} (stripped, test split)",
            "confidence_threshold": threshold,
        })
        write_json(paths.results / "plugin_test.json", result)
    print("[plugin-test]", {k: result[k] for k in ("n_with_ground_truth", "n_renamed", "renamed_only")})
    if not result["comments_ok"] or result["n_with_ground_truth"] == 0:
        raise SystemExit("plugin test failed")
