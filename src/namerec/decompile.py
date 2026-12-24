"""Ghidra headless decompilation of STRIPPED binaries only."""
from __future__ import annotations

import glob
import os
import re
import shutil
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import ROOT, Paths, variants, write_json

SCRIPT_DIR = ROOT / "ghidra_scripts"


def ghidra_home() -> Path:
    env = os.environ.get("GHIDRA_HOME")
    if env:
        return Path(env)
    found = sorted(glob.glob(os.path.expanduser("~/tools/ghidra_*_PUBLIC")))
    if not found:
        raise RuntimeError("Ghidra not found: set GHIDRA_HOME or run scripts/install_ghidra.sh")
    return Path(found[-1])


def required_java_major() -> str | None:
    """JDK major version the installed Ghidra asks for (application.java.min)."""
    props = ghidra_home() / "Ghidra" / "application.properties"
    try:
        m = re.search(r"^application\.java\.min=(\d+)", props.read_text(), re.M)
        return m.group(1) if m else None
    except OSError:
        return None


def java_env(heap_gb: float = 1) -> dict:
    """Environment for analyzeHeadless: the JDK Ghidra requires (if installed) and the heap cap."""
    env = dict(os.environ)
    major = required_java_major()
    for cand in sorted(glob.glob(f"/usr/lib/jvm/java-{major}-openjdk-*")) if major else []:
        env["JAVA_HOME"] = cand
        break
    if "JAVA_HOME" in env:
        env["PATH"] = f"{env['JAVA_HOME']}/bin:{env['PATH']}"
    env["GHIDRA_HEADLESS_MAXMEM"] = f"{int(heap_gb * 1024)}M"
    return env


def auto_workers(cfg: dict) -> int:
    """cores - 1, capped so that every JVM (heap + overhead) fits in available RAM."""
    w = os.environ.get("NAMEREC_DECOMPILE_WORKERS") or cfg["decompile"].get("workers", "auto")
    if w != "auto":
        return int(w)
    cores = max(1, (os.cpu_count() or 2) - 1)
    try:
        with open("/proc/meminfo") as f:
            avail_kb = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))
        # JVM heap plus the native decompiler process, which can reach ~1.5 GB on huge functions
        per_jvm_gb = float(cfg["decompile"].get("jvm_heap_gb", 1)) + 1.0
        cap = max(1, int((avail_kb / 1e6 - 1.0) / per_jvm_gb))
    except Exception:
        cap = cores
    return max(1, min(cores, cap))


def headless_command(binary: Path, project_dir: Path, script: str, script_args: list[str],
                     analysis_timeout: int = 1800) -> list[str]:
    return [
        str(ghidra_home() / "support" / "analyzeHeadless"),
        str(project_dir), "p", "-import", str(binary),
        "-scriptPath", f"{SCRIPT_DIR};{ROOT / 'plugin'}",
        "-postScript", script, *script_args,
        "-deleteProject", "-analysisTimeoutPerFile", str(analysis_timeout),
    ]


def run_headless(cmd: list[str], env: dict, timeout_s: float) -> str:
    """Run analyzeHeadless in its own process group so a wall-clock timeout kills the JVM and
    the native decompiler too. Returns the combined log."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                            start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        return out
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        return out + f"\n[namerec] killed after {timeout_s} s wall-clock timeout"


def decompile_binary(binary: Path, out_json: Path, tmp_root: Path, cfg: dict) -> dict:
    """Run Ghidra on one stripped binary. ``binary`` must be the stripped copy."""
    if not binary.name.endswith(".stripped"):
        raise ValueError(f"refusing to decompile a non-stripped binary: {binary}")
    if out_json.exists():
        return {"binary": str(binary), "ok": True, "cached": True}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    proj_dir = tmp_root / (out_json.parent.name + "__" + out_json.stem)
    shutil.rmtree(proj_dir, ignore_errors=True)
    proj_dir.mkdir(parents=True)
    tmp_out = out_json.with_suffix(".tmp")
    d = cfg["decompile"]
    cmd = headless_command(binary, proj_dir, "ExportFunctions.java",
                           [str(tmp_out), str(d.get("timeout_s", 120))])
    log = run_headless(cmd, java_env(d.get("jvm_heap_gb", 1)), d.get("binary_timeout_s", 1800))
    shutil.rmtree(proj_dir, ignore_errors=True)
    if not tmp_out.exists():
        return {"binary": str(binary), "ok": False, "error": log[-3000:]}
    tmp_out.rename(out_json)
    return {"binary": str(binary), "ok": True, "cached": False}


def run(cfg: dict) -> None:
    paths = Paths(cfg)
    jobs = []
    for proj in cfg["project_defs"]:
        for target in proj["targets"]:
            for c, o in variants(cfg):
                jobs.append((
                    paths.binary(proj["name"], target["name"], c, o, stripped=True),
                    paths.decompiled_json(proj["name"], target["name"], c, o),
                ))
    workers = auto_workers(cfg)
    print(f"[decompile] {len(jobs)} stripped binaries, {workers} workers, Ghidra at {ghidra_home()}")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda j: decompile_binary(j[0], j[1], paths.ghidra_tmp, cfg), jobs))
    failed = [r for r in results if not r["ok"]]
    for r in failed:
        print(f"[decompile] FAILED {r['binary']}\n{r['error']}")
    write_json(paths.results / "decompile_report.json",
               {"n_binaries": len(results), "n_failed": len(failed), "workers": workers})
    if failed:
        raise SystemExit("decompile failures")
    print(f"[decompile] ok ({sum(r['cached'] for r in results)} cached)")
