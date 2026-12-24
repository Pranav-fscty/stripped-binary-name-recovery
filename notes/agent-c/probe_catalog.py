#!/usr/bin/env python3
"""Probe candidate C projects for the large corpus (Agent C).

For each candidate in candidates.yaml:
  1. pin HEAD with `git ls-remote` and fetch exactly that commit (namerec.corpus.fetch_project),
  2. licence from the GitHub API (SPDX id), else from the LICENSE/COPYING file text,
  3. auto-detect a build target (or take the overrides in candidates.yaml):
     non-test .c files, compiled one by one (failures dropped), one `main` (else a stub main),
     iterative link repair (drop objects with undefined / duplicate symbols),
  4. build all four variants with the pipeline's own namerec.build.build_one (into builds_large/),
  5. require 20 <= defined functions (gcc -O0) <= 4000.
Writes results/agent-c/catalog_probe.json (status + reason per candidate) and
configs/projects_large.yaml (the MVP catalog entries verbatim + every accepted candidate).

  python notes/agent-c/probe_catalog.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from namerec import label  # noqa: E402
from namerec.build import COMMON_FLAGS, build_one  # noqa: E402
from namerec.config import Paths, write_json  # noqa: E402
from namerec.corpus import fetch_project  # noqa: E402

HERE = Path(__file__).resolve().parent
EXCLUDED_DIRS = re.compile(
    r"^(tests?|testing|unittests?|t|spec|examples?|samples?|demos?|bench\w*|benchmarks?|fuzz\w*|"
    r"third[_-]?party|3rdparty|vendor|deps|external|extern|contrib|docs?|win\w*|msvc|vs\d*|android|ios|"
    r"mac\w*|osx|cmake|build|ports?|platforms?|python|java|bindings?|wrappers?|go|rust|js|perf|misc|"
    r"amalgamat\w*|scripts?|tools?|doc|man|extras?|experimental|legacy|old|attic|arduino|esp\w*|"
    r"stm32\w*|nrf\w*|zephyr|freertos|rtos|cpp|c\+\+|plus|ci|\.\w+)$", re.I)
EXCLUDED_FILES = re.compile(
    r"(^|[_\-.])((unit)?tests?|examples?|bench\w*|fuzz\w*|samples?|demos?|win32|win64|windows|win|mac|macos|"
    r"darwin|freebsd|bsd|solaris|sse\d*|avx\d*|avx512\w*|neon|arm|arm64|aarch64|mips|ppc|wasm|emscripten|"
    r"msvc|vxworks|esp32|stm32)([_\-.]|$)|^test", re.I)
PERMISSIVE = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "ISC", "Zlib", "Unlicense", "Apache-2.0",
              "BSL-1.0", "CC0-1.0", "Public-Domain", "MIT-0", "BSD-1-Clause", "Libpng", "curl", "OpenLDAP",
              "WTFPL", "NCSA", "PostgreSQL", "bzip2-1.0.6", "X11", "Python-2.0", "BSD-4-Clause"}
LIBS = ["m", "pthread", "dl"]
MIN_FUNCS, MAX_FUNCS = 15, 4000


def sh(cmd: list[str], cwd: Path | None = None, timeout: int = 300) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)


def head_commit(repo: str, ref: str = "HEAD") -> str:
    """Commit of HEAD, or of a tag/branch (annotated tags are peeled to their commit)."""
    out = sh(["git", "ls-remote", repo, ref, f"{ref}^{{}}"], timeout=60)
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(f"ls-remote failed: {out.stderr.strip()[-200:]}")
    rows = [l.split() for l in out.stdout.splitlines()]
    peeled = [h for h, r in rows if r.endswith("^{}")]
    return peeled[0] if peeled else rows[0][0]


def license_of(repo: str, src: Path) -> str | None:
    m = re.match(r"https://github\.com/([^/]+/[^/]+?)(?:\.git)?$", repo)
    if m:
        out = sh(["gh", "api", f"repos/{m.group(1)}/license", "--jq", ".license.spdx_id"], timeout=60)
        spdx = out.stdout.strip()
        if out.returncode == 0 and spdx and spdx != "NOASSERTION":
            return spdx
    for f in sorted(src.iterdir()):
        if re.match(r"(licen[cs]e|copying|unlicense|copyright)", f.name, re.I) and f.is_file():
            lic = classify_license(f.read_text(errors="replace"))
            if lic:
                return lic
    # no licence file: README text, then the header comment of the main sources
    texts = [f for f in sorted(src.iterdir()) if f.is_file() and re.match(r"readme", f.name, re.I)]
    texts += sorted(src.glob("*.c"))[:4] + sorted(src.glob("*.h"))[:4] + sorted(src.glob("src/*.c"))[:4]
    for f in texts:
        text = f.read_text(errors="replace")
        lic = classify_license(text if "readme" in f.name.lower() else "\n".join(text.splitlines()[:80]))
        if lic:
            return lic + " (from " + f.name + ")"
    return None


def classify_license(text: str) -> str | None:
    t = " ".join(text.split())
    if "GNU GENERAL PUBLIC" in t.upper() or "GNU LESSER" in t.upper() or "GNU AFFERO" in t.upper():
        return "GPL-family"
    if "Permission is hereby granted, free of charge" in t:
        return "MIT"
    if "Redistribution and use in source and binary forms" in t:
        return "BSD-3-Clause" if re.search(r"Neither the name|names of (its|the) contributors", t) else "BSD-2-Clause"
    if "Permission to use, copy, modify, and/or distribute" in t or "Permission to use, copy, modify, and distribute" in t:
        return "ISC"
    if "This is free and unencumbered software released into the public domain" in t:
        return "Unlicense"
    if "provided 'as-is', without any express or implied warranty" in t:
        return "Zlib"
    if "Apache License" in t:
        return "Apache-2.0"
    if "Boost Software License" in t:
        return "BSL-1.0"
    m = re.search(r"(?:licen[cs]ed|released|distributed|available|provided) under (?:the )?(?:terms of the )?"
                  r"(MIT|BSD[- ]?2[- ]Clause|BSD[- ]?3[- ]Clause|zlib|ISC|Apache(?: License,?)?(?: Version)? ?2\.0|"
                  r"Unlicense|Boost Software)\b", t, re.I)
    if m:
        k = m.group(1).lower()
        return ("MIT" if k == "mit" else "Zlib" if k == "zlib" else "ISC" if k == "isc" else
                "Unlicense" if k == "unlicense" else "BSL-1.0" if k.startswith("boost") else
                "Apache-2.0" if k.startswith("apache") else "BSD-2-Clause" if "2" in k else "BSD-3-Clause")
    if re.search(r"(placed|released|dedicated|put) (in|into|to) the public domain|is in the public domain"
                 r"|public domain dedication|\bCC0\b", t, re.I):
        return "Public-Domain"
    return None


def c_files(src: Path, subdir: str | None) -> list[str]:
    base = src / subdir if subdir else src
    out = []
    for dirpath, dirnames, files in os.walk(base):
        rel_dir = Path(dirpath).relative_to(base)
        dirnames[:] = sorted(d for d in dirnames if not EXCLUDED_DIRS.match(d))
        for f in sorted(files):
            if f.endswith(".c") and not EXCLUDED_FILES.search(f):
                out.append(str(Path(subdir or ".") / rel_dir / f).removeprefix("./"))
    return out


def header_dirs(src: Path) -> list[str]:
    dirs = set()
    for dirpath, dirnames, files in os.walk(src):
        dirnames[:] = sorted(d for d in dirnames if not EXCLUDED_DIRS.match(d) and not d.startswith("."))
        if any(f.endswith(".h") for f in files):
            rel = Path(dirpath).relative_to(src)
            dirs.add(str(rel))
            dirs.update(str(a) for a in rel.parents)  # `#include "lib/x.h"` from include/lib/x.h
    dirs.discard(".")
    return ["."] + sorted(dirs, key=lambda d: (d.count("/"), d))[:40]


def defined_symbols(obj: Path) -> tuple[set[str], set[str]]:
    out = sh(["nm", "--defined-only", str(obj)]).stdout
    defined = {l.split()[-1] for l in out.splitlines() if len(l.split()) == 3 and l.split()[1] in "TDBRCV"}
    und = {l.split()[-1] for l in sh(["nm", "--undefined-only", str(obj)]).stdout.splitlines() if l.strip()}
    return defined, und


def detect_target(name: str, src: Path, cand: dict, tmp: Path) -> tuple[dict, str]:
    """Return (target dict, note)."""
    incs = cand.get("include_dirs") or header_dirs(src)
    if cand.get("include_dirs"):
        incs = list(dict.fromkeys(["."] + list(cand["include_dirs"]) + ([cand["subdir"]] if cand.get("subdir") else [])))
    target = {"name": re.sub(r"[^A-Za-z0-9_]", "_", name)}
    for k in ("defines", "libs", "cflags", "std"):
        if cand.get(k):
            target[k] = cand[k]
    base_flags = [f"-std={target.get('std', 'gnu11')}", *COMMON_FLAGS[1:]]
    base_flags = [f for f in base_flags if not f.startswith("-Wl,")]
    base_flags += [f"-I{d}" for d in incs] + [f"-D{d}" for d in target.get("defines", [])] + list(target.get("cflags", []))
    sources = list(cand["sources"]) if cand.get("sources") else c_files(src, cand.get("subdir"))
    excl = set()
    for pat in cand.get("exclude") or []:
        excl.update(str(p.relative_to(src)) for p in src.glob(pat))
    sources = [s for s in sources if s not in excl]
    if not sources:
        raise RuntimeError("no C sources found")
    if len(sources) > 600:
        raise RuntimeError(f"too many sources ({len(sources)})")
    # 1. compile each file on its own; drop the ones that do not compile (missing config.h, platform code)
    objs: dict[str, Path] = {}
    errs = {}
    for i, s in enumerate(sources):
        o = tmp / f"{i}.o"
        r = sh(["gcc", "-c", "-O0", *base_flags, s, "-o", str(o)], cwd=src, timeout=600)
        if r.returncode == 0:
            objs[s] = o
        else:
            errs[s] = r.stderr.strip().splitlines()[-1:] if r.stderr else ["?"]
    if not objs:
        raise RuntimeError(f"no file compiles; e.g. {next(iter(errs.items()))}")
    if len(objs) < 0.5 * len(sources) and not cand.get("sources"):
        raise RuntimeError(f"only {len(objs)}/{len(sources)} files compile; e.g. {next(iter(errs.items()))}")
    if cand.get("sources") and errs:
        raise RuntimeError(f"listed source fails to compile: {next(iter(errs.items()))}")
    # 2. pick at most one file that defines main
    syms = {s: defined_symbols(o) for s, o in objs.items()}
    mains = [s for s in objs if "main" in syms[s][0]]
    keep = [s for s in objs if s not in mains]
    note = ""
    if mains:
        pref = sorted(mains, key=lambda s: (not re.search(rf"(^|/)({re.escape(name)}|main|{re.escape(target['name'])})\.c$", s, re.I),
                                            s.count("/"), len(s), s))
        keep.append(pref[0])
        if len(mains) > 1:
            note = f"{len(mains)} files define main; kept {pref[0]}"
    else:
        target["stub_main"] = True
    # 3. link repair: drop objects with duplicate definitions / unresolved references (max 12 rounds)
    stub = tmp / "stub.c"
    stub.write_text("int main(void) { return 0; }\n")
    for _ in range(12):
        cmd = ["gcc", "-O0", *base_flags, *[str(objs[s]) for s in keep]]
        if target.get("stub_main"):
            cmd.append(str(stub))
        cmd += ["-o", str(tmp / "a.out")] + [f"-l{l}" for l in dict.fromkeys(target.get("libs", []) + LIBS)]
        r = sh(cmd, cwd=src)
        if r.returncode == 0:
            break
        dup = set(re.findall(r"multiple definition of [`'‘]([^'’`]+)['’`]", r.stderr))
        und = set(re.findall(r"undefined reference to [`'‘]([^'’`]+)['’`]", r.stderr))
        drop = set()
        if dup:
            for sym in dup:
                defs = [s for s in keep if sym in syms[s][0]]
                drop.update(defs[1:])
        elif und:
            drop = {s for s in keep if syms[s][1] & und and s not in mains}
            if not drop and mains and not target.get("stub_main"):
                # the program's main file needs code that does not build here: library mode instead
                keep = [s for s in keep if s not in mains]
                target["stub_main"] = True
                note = (note + "; " if note else "") + "main file unresolved, stub main used"
                continue
            if not drop:
                raise RuntimeError(f"unresolved symbols: {sorted(und)[:5]}")
        if not drop:
            raise RuntimeError(f"link failed: {r.stderr.strip().splitlines()[-1:]}")
        keep = [s for s in keep if s not in drop]
        if not keep:
            raise RuntimeError("link repair removed every file")
    else:
        raise RuntimeError("link repair did not converge")
    target["sources"] = sorted(keep)
    target["include_dirs"] = incs
    libs = list(dict.fromkeys(target.get("libs", []) + LIBS))
    # keep only the libraries the binary actually needs
    needed = []
    for lib in libs:
        trial = [l for l in libs if l != lib]
        cmd = ["gcc", "-O0", *base_flags, *[str(objs[s]) for s in keep]] + ([str(stub)] if target.get("stub_main") else [])
        if sh(cmd + ["-o", str(tmp / "b.out")] + [f"-l{l}" for l in trial], cwd=src).returncode != 0:
            needed.append(lib)
    if needed:
        target["libs"] = needed
    else:
        target.pop("libs", None)
    dropped = len(sources) - len(keep)
    if dropped:
        note = (note + "; " if note else "") + f"{dropped}/{len(sources)} files dropped"
    return target, note


def probe(cand: dict, paths: Paths, cfg: dict) -> dict:
    name = cand["name"]
    rec = {"name": name, "repo": cand["repo"]}
    t0 = time.time()
    try:
        commit = head_commit(cand["repo"], cand.get("ref", "HEAD"))
        rec["commit"] = commit
        proj = {"name": name, "repo": cand["repo"], "commit": commit}
        src = fetch_project(proj, paths.corpus / name)
        lic = license_of(cand["repo"], src)
        rec["license"] = lic
        if not lic or lic.split(" (from ")[0] not in PERMISSIVE:
            raise RuntimeError(f"licence not permissive/unknown: {lic}")
        with tempfile.TemporaryDirectory(dir=paths.builds / "_probe_tmp") as td:
            target, note = detect_target(name, src, cand, Path(td))
        rec["note"] = note
        proj = {"name": name, "repo": cand["repo"], "commit": commit, "license": lic, "targets": [target]}
        shutil.rmtree(paths.builds / name, ignore_errors=True)
        results = [build_one(paths, proj, target, c, o) for c in ("gcc", "clang") for o in ("O0", "O2")]
        bad = [r for r in results if not r["ok"]]
        if bad:
            raise RuntimeError(f"pipeline build failed {bad[0]['compiler']}-{bad[0]['opt']}: "
                               f"{bad[0]['error'].strip().splitlines()[-1:] if bad[0]['error'] else ''}")
        funcs = label.read_elf_symbols(paths.binary(name, target["name"], "gcc", "O0", False))["functions"]
        rec["functions_gcc_O0"] = len(funcs)
        if not MIN_FUNCS <= len(funcs) <= MAX_FUNCS:
            raise RuntimeError(f"{len(funcs)} functions (want {MIN_FUNCS}..{MAX_FUNCS})")
        rec["entry"] = proj
        rec["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        rec["status"] = "dropped"
        rec["reason"] = str(e)[:400]
        shutil.rmtree(paths.builds / name, ignore_errors=True)
    rec["seconds"] = round(time.time() - t0, 1)
    print(f"[probe] {name}: {rec['status']} {rec.get('reason', rec.get('note', ''))}", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--retry-dropped", action="store_true", help="probe only new or previously dropped candidates")
    args = ap.parse_args()
    cfg = {"name": "large", "dirs": {"data": "data_large", "builds": "builds_large", "results": "results/agent-c"}}
    paths = Paths(cfg)
    (paths.builds / "_probe_tmp").mkdir(parents=True, exist_ok=True)
    cands = yaml.safe_load((HERE / "candidates.yaml").read_text())["candidates"]
    mvp_catalog = yaml.safe_load((ROOT / "configs" / "projects.yaml").read_text())["projects"]
    taken = {p["name"] for p in mvp_catalog}
    taken_repos = {p["repo"].lower().rstrip("/") for p in mvp_catalog}
    cands = [c for c in cands if c["name"] not in taken and c["repo"].lower().rstrip("/") not in taken_repos]
    if args.only:
        cands = [c for c in cands if c["name"] in args.only]
    report_f = paths.results / "catalog_probe.json"
    old = {r["name"]: r for r in json.loads(report_f.read_text())["candidates"]} if report_f.exists() else {}
    if args.retry_dropped:
        cands = [c for c in cands if old.get(c["name"], {}).get("status") != "ok"
                 or old[c["name"]].get("repo") != c["repo"]]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        new = list(ex.map(lambda c: probe(c, paths, cfg), cands))
    old.update({r["name"]: r for r in new})
    recs = sorted(old.values(), key=lambda r: r["name"])
    ok = [r for r in recs if r["status"] == "ok"]
    write_json(report_f, {
        "n_candidates": len(recs), "n_ok": len(ok), "n_dropped": len(recs) - len(ok),
        "probe_seconds_last_run": round(time.time() - t0, 1),
        "min_functions": MIN_FUNCS, "max_functions": MAX_FUNCS,
        "candidates": recs,  # accepted ones carry their full catalog entry
    })
    entries = mvp_catalog + [r["entry"] for r in ok]
    header = ("# Large-corpus catalog (Agent C): the MVP catalog (configs/projects.yaml) verbatim, then every\n"
              "# candidate accepted by notes/agent-c/probe_catalog.py (commit pinned, licence recorded, all four\n"
              "# gcc/clang x O0/O2 builds verified). Targets of new entries were auto-detected by the probe.\n")
    (ROOT / "configs" / "projects_large.yaml").write_text(
        header + yaml.safe_dump({"projects": entries}, sort_keys=False, width=120, default_flow_style=None))
    print(f"[probe] {len(ok)}/{len(recs)} candidates accepted; catalog has {len(entries)} projects")
    return 0


if __name__ == "__main__":
    sys.exit(main())
