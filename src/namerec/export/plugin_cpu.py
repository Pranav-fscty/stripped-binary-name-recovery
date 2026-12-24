"""Task 6: headless Ghidra plugin test against the llama.cpp (GGUF, CPU) backend.

Same procedure and scoring as namerec.plugin_test (held-out test-split binary, plugin/RenameFunctions.java
through analyzeHeadless, names scored against the unstripped symbol table), but the server is started
with `--export-config` (backend llama_cpp) and all outputs stay in this checkout:
results/agent-b/plugin_test_<quant>.json, Ghidra project + plugin report under data/agent-b/.

Run: python -m namerec.export.plugin_cpu [--export-config configs/export.yaml] [--quants Q8_0 Q4_K_M]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

from .. import label
from ..config import ROOT, read_json, write_json
from ..decompile import headless_command, java_env, run_headless
from ..plugin_test import free_port, score_report, wait_for
from .settings import ExportSettings


def run_one(s: ExportSettings, quant: str, threads: int, project: str | None = None) -> dict:
    cfg = s.pipeline_cfg
    paths = s.data_paths  # read-only: split, builds
    split = read_json(paths.split_file)
    if project and project not in split["test"]:
        raise SystemExit(f"{project} is not a test project: {split['test']}")
    proj = next(p for p in cfg["project_defs"] if p["name"] == (project or split["test"][0]))
    target = proj["targets"][0]
    compiler, opt = cfg["plugin"]["variant"]
    stripped = paths.binary(proj["name"], target["name"], compiler, opt, True)
    unstripped = paths.binary(proj["name"], target["name"], compiler, opt, False)
    threshold = s.rename_threshold
    gguf = s.gguf_path(quant)
    if not gguf.exists():
        raise SystemExit(f"{gguf} missing: run `make gguf` first")

    work = s.scratch / f"plugin_{quant.lower()}"
    shutil.rmtree(work, ignore_errors=True)
    proj_dir = work / "ghidra"
    proj_dir.mkdir(parents=True)
    report_path = work / "plugin_report.json"

    port = free_port()
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(threads))
    server = subprocess.Popen(
        [sys.executable, "-m", "server.app", "--export-config", str(s.path.resolve()), "--backend", "llama_cpp",
         "--gguf", str(gguf), "--threads", str(threads), "--port", str(port)],
        cwd=ROOT, env=env,
    )
    t0 = time.time()
    try:
        wait_for(url + "/health", server)
        cmd = headless_command(stripped, proj_dir, "RenameFunctions.java", [url, str(threshold), str(report_path)])
        jenv = java_env(cfg["decompile"].get("jvm_heap_gb", 1))
        jenv["_JAVA_OPTIONS"] = f"-XX:ActiveProcessorCount={threads}"  # CPU budget for the JVM too
        jenv["CUDA_VISIBLE_DEVICES"] = ""
        log = run_headless(cmd, jenv, 3600)
    finally:
        server.terminate()
        server.wait(timeout=30)
    wall = round(time.time() - t0, 1)
    (work / "ghidra.log").write_text(log)
    if not report_path.exists():
        raise SystemExit("plugin produced no report:\n" + log[-3000:])
    report = read_json(report_path)
    syms = label.read_elf_symbols(unstripped)
    result = score_report(report, label.ghidra_labels(syms, int(report["image_base"], 16)))
    result.update({
        **s.describe(),
        "backend": "llama_cpp", "quant": quant, "gguf": gguf.name, "threads": threads,
        "binary": f"{proj['name']}/{target['name']} {compiler}-{opt} (stripped, test split)",
        "confidence_threshold": threshold, "wall_seconds": wall,
    })
    ref = s.data_root / "results" / cfg["name"] / "plugin_test.json"
    if ref.exists() and not project:  # the transformers-backend run used the default project
        r = read_json(ref)
        result["reference_transformers_backend"] = {k: r[k] for k in
                                                    ("n_renamed", "rename_rate", "renamed_only", "all_predictions")}
    shutil.rmtree(proj_dir, ignore_errors=True)
    write_json(s.result_file(f"plugin_test_{quant.lower()}" + (f"_{project}" if project else "")), result)
    print(f"[plugin-cpu {quant}]", {k: result[k] for k in ("n_with_ground_truth", "n_renamed", "renamed_only")})
    if not result["comments_ok"] or result["n_with_ground_truth"] == 0:
        raise SystemExit("plugin test failed")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-config", default="configs/export.yaml")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--quants", nargs="*", default=None)
    ap.add_argument("--project", default=None, help="test project to use (default: the first one in the split)")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    s = ExportSettings(a.export_config, tag=a.tag)
    for q in a.quants or [s.serve.get("quant", "Q8_0")]:
        run_one(s, q, a.threads or s.serve.get("n_threads", 4), a.project)


if __name__ == "__main__":
    main()
