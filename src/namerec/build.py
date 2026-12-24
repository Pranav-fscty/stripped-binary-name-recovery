"""Build matrix: compilers x optimisation levels. Keeps an unstripped and a stripped copy."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import Paths, variants, write_json

STUB_MAIN = "int main(void) { return 0; }\n"

COMMON_FLAGS = [
    "-std=gnu11", "-w",
    "-Wno-error=implicit-function-declaration", "-Wno-error=incompatible-pointer-types",
    "-Wno-error=int-conversion", "-Wno-builtin-macro-redefined",
    '-D__DATE__="Jan  1 1970"', '-D__TIME__="00:00:00"',
    "-Wl,--build-id=none",
]


def expand_sources(src_dir: Path, patterns: list[str], exclude: list[str] | None) -> list[str]:
    out: list[str] = []
    for pat in patterns:
        matches = sorted(glob.glob(pat, root_dir=src_dir))
        if not matches:
            raise FileNotFoundError(f"no source matches {pat!r} in {src_dir}")
        out.extend(matches)
    excluded: set[str] = set()
    for pat in exclude or []:
        excluded.update(glob.glob(pat, root_dir=src_dir))
    seen: set[str] = set()
    result = []
    for s in out:
        if s not in excluded and s not in seen:
            seen.add(s)
            result.append(s)
    return result


def compile_command(target: dict, sources: list[str], compiler: str, opt: str, out: str) -> list[str]:
    cmd = [compiler, f"-{opt}", *COMMON_FLAGS]
    if target.get("std"):
        cmd[2] = f"-std={target['std']}"
    cmd += [f"-I{d}" for d in target.get("include_dirs", [])]
    cmd += [f"-D{d}" for d in target.get("defines", [])]
    cmd += list(target.get("cflags", []))
    cmd += sources
    cmd += ["-o", out]
    cmd += [f"-l{lib}" for lib in target.get("libs", [])]
    return cmd


def build_one(paths: Paths, proj: dict, target: dict, compiler: str, opt: str) -> dict:
    src_dir = paths.corpus / proj["name"]
    unstripped = paths.binary(proj["name"], target["name"], compiler, opt, stripped=False)
    stripped = paths.binary(proj["name"], target["name"], compiler, opt, stripped=True)
    info = {"project": proj["name"], "target": target["name"], "compiler": compiler, "opt": opt}
    if unstripped.exists() and stripped.exists():
        return {**info, "ok": True, "cached": True}
    unstripped.parent.mkdir(parents=True, exist_ok=True)
    try:
        sources = expand_sources(src_dir, target["sources"], target.get("exclude"))
    except FileNotFoundError as e:
        return {**info, "ok": False, "error": str(e)}
    if target.get("stub_main") or target.get("stub_code"):
        stub = unstripped.parent / "namerec_stub_main.c"
        stub.write_text(target.get("stub_code", "") + ("\n" + STUB_MAIN if target.get("stub_main") else ""))
        sources.append(os.path.relpath(stub, src_dir))
    cmd = compile_command(target, sources, compiler, opt, os.path.relpath(unstripped, src_dir))
    proc = subprocess.run(cmd, cwd=src_dir, capture_output=True, text=True)
    if proc.returncode != 0:
        return {**info, "ok": False, "error": proc.stderr[-2000:]}
    shutil.copyfile(unstripped, stripped)
    subprocess.run(["strip", "--strip-all", str(stripped)], check=True)
    return {**info, "ok": True, "cached": False}


def run(cfg: dict) -> list[dict]:
    paths = Paths(cfg)
    jobs = [
        (proj, target, c, o)
        for proj in cfg["project_defs"]
        for target in proj["targets"]
        for c, o in variants(cfg)
    ]
    workers = os.environ.get("NAMEREC_BUILD_WORKERS") or cfg["build"].get("workers") or max(1, (os.cpu_count() or 2) - 1)
    with ThreadPoolExecutor(max_workers=int(workers)) as ex:
        results = list(ex.map(lambda j: build_one(paths, *j), jobs))
    failed = [r for r in results if not r["ok"]]
    for r in failed:
        print(f"[build] FAILED {r['project']}/{r['target']} {r['compiler']}-{r['opt']}\n{r['error']}")
    print(f"[build] {len(results) - len(failed)}/{len(results)} binaries ok")
    write_json(paths.results / "build_report.json", {
        "n_binaries": len(results), "n_failed": len(failed),
        "failed": [f"{r['project']}/{r['target']}:{r['compiler']}-{r['opt']}" for r in failed],
    })
    if failed:
        raise SystemExit("build failures (see above)")
    return results
