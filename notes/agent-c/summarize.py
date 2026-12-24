"""Collect the large-corpus run into results/agent-c/run_summary.json.

Reads only files the pipeline wrote (catalog_probe.json, catalog_selection.json, build_report.json,
decompile_report.json, timings.json, dataset_stats.json, validation.json) plus one measured input:
the wall-clock time the WSL VM was suspended during the decompile stage (see SUSPENSION below).
"""
import collections
import json
import pathlib
import re

import yaml

R = pathlib.Path(__file__).resolve().parents[2] / "results" / "agent-c"

# The WSL VM was suspended while the decompile stage ran. Measured at 16:42 UTC from `ps -o etime`
# of the decompile process (01:18:09 = 4689 s, a CLOCK_BOOTTIME clock that stops while the VM is
# paused) against wall time since its start at 11:32:13 (5:09:47 = 18587 s). The difference is
# wall time with the VM paused. No further jump was seen after 16:42.
SUSPENSION = {"wall_s": 18587, "process_etime_s": 4689, "measured_at": "2026-12-10T16:42Z"}
# Decompile attempt 1 (1 worker, killed and restarted with 3): 52 binaries in 38.9 min of process
# time; those 52 were cached and reused by attempt 2, so they are not in timings.json.
ATTEMPT1 = {"binaries": 52, "seconds": 2334, "workers": 1}


def load(name):
    return json.loads((R / name).read_text())


def drop_category(reason: str) -> str:
    if reason.startswith("licence"):
        lic = reason.split(":", 1)[1].strip()
        return "licence unknown" if lic.startswith("None") else "licence not permissive (GPL/LGPL family)"
    if reason.startswith("ls-remote failed"):
        return "repository not found"
    if re.match(r"\d+ functions \(want", reason):
        return "too few functions (<15 at gcc -O0)"
    if reason.startswith(("no file compiles", "only ", "listed source fails", "no C sources")):
        return "does not compile standalone / no C sources"
    if reason.startswith(("link repair", "pipeline build failed")):
        return "does not link standalone"
    return "other"


def main():
    probe = load("catalog_probe.json")
    sel = load("catalog_selection.json")
    build = load("build_report.json")
    dec = load("decompile_report.json")
    t = load("timings.json")
    stats = load("dataset_stats.json")
    val = load("validation.json")

    dropped = [c for c in probe["candidates"] if c["status"] != "ok"]
    cats = collections.defaultdict(list)
    for c in dropped:
        cats[drop_category(c["reason"])].append(c["name"])

    suspended = SUSPENSION["wall_s"] - SUSPENSION["process_etime_s"]
    licences = collections.Counter()
    cat = yaml.safe_load((R.parents[1] / "configs" / "projects_large.yaml").read_text())
    split = json.loads((R.parents[1] / "splits" / "large" / "split.json").read_text())
    selected = {p for k in ("train", "val", "test") for p in split[k]}
    for p in cat["projects"]:
        if p["name"] in selected:
            lic = re.sub(r"\s*\(from .*\)$", "", p.get("license", "?"))  # "(from file)" = where it was found
            licences[{"zlib": "Zlib"}.get(lic, lic)] += 1

    out = {
        "catalog": {
            "candidates_probed": probe["n_candidates"],
            "probe_ok": probe["n_ok"],
            "probe_dropped": probe["n_dropped"],
            "dropped_by_reason": {k: {"n": len(v), "projects": sorted(v)} for k, v in sorted(cats.items())},
            "mvp_catalog_projects_kept": sel["n_mvp_catalog"],
            "capped_out_smallest": sorted(sel["capped_out_functions"]),
            "n_selected": sel["n_selected"],
            "licences_selected": dict(licences.most_common()),
        },
        "build": {
            "binaries": build["n_binaries"], "failed": build["n_failed"],
            "failure_rate": round(build["n_failed"] / build["n_binaries"], 6),
        },
        "decompile": {
            "binaries": dec["n_binaries"], "failed": dec["n_failed"],
            "failure_rate": round(dec["n_failed"] / dec["n_binaries"], 6), "workers": dec["workers"],
        },
        "stage_seconds_wall": t,
        "stage_seconds_active": {
            **t,
            "decompile": round(t["decompile"] - suspended + ATTEMPT1["seconds"], 1),
        },
        "timing_note": (
            f"timings.json uses wall time; the VM was suspended {suspended} s during decompile, "
            f"subtracted in stage_seconds_active, which also adds decompile attempt 1 "
            f"({ATTEMPT1['binaries']} binaries, {ATTEMPT1['seconds']} s, {ATTEMPT1['workers']} worker)"),
        "suspension_measurement": SUSPENSION,
        "decompile_attempt1": ATTEMPT1,
        "dataset": {
            "n_projects": stats["n_projects"], "functions": stats["after_dedupe"],
            "label_coverage": stats["label_coverage"],
        },
        "validation_passed": val["passed"],
    }
    (R / "run_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
