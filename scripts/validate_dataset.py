#!/usr/bin/env python3
"""Hard assertions on a built dataset. Exit code != 0 on any violation.

  python scripts/validate_dataset.py --config configs/smoke.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from namerec import clean, label  # noqa: E402
from namerec.config import Paths, load_config, read_json, read_jsonl, write_json  # noqa: E402
from namerec.split import file_sha256  # noqa: E402


# Ghidra renders some x86 instructions as pseudo-calls (CPUID -> cpuid(leaf), RDTSC -> rdtsc()).
# They come from the instruction stream, not the symtab, so a project function that happens to
# share the name (croaring, xpack, tycho-cpuid all define cpuid()) is not a leak.
GHIDRA_INTRINSICS = {"cpuid", "rdtsc", "rdtscp", "xgetbv", "rdrand", "rdseed"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--reference-test", help="an earlier, smaller run's test.jsonl (e.g. the MVP's) whose "
                    "functions must all survive unchanged in this test set and never appear in train/val")
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths = Paths(cfg)
    data = {s: read_jsonl(paths.dataset / f"{s}.jsonl") for s in ("train", "val", "test", "test_masked")}
    stats = read_json(paths.results / "dataset_stats.json")
    split = read_json(paths.split_file)
    checks: dict[str, bool] = {}

    # 1. no project in two splits (records and frozen split file agree)
    projs = {s: {r["project"] for r in data[s]} for s in ("train", "val", "test")}
    checks["projects_disjoint"] = (
        not projs["train"] & projs["val"] and not projs["train"] & projs["test"]
        and not projs["val"] & projs["test"]
        and all(projs[s] <= set(split[s]) for s in projs)
        and all(len(v) > 0 for v in data.values())
    )

    # 2. no dedupe hash in two splits (and none twice inside a split)
    hashes = {s: [r["dedupe_hash"] for r in data[s]] for s in ("train", "val", "test")}
    sets = {s: set(h) for s, h in hashes.items()}
    checks["hashes_disjoint"] = (
        not sets["train"] & sets["val"] and not sets["train"] & sets["test"]
        and not sets["val"] & sets["test"] and all(len(sets[s]) == len(hashes[s]) for s in sets)
        and all(r["dedupe_hash"] == clean.dedupe_hash(r["pseudocode"]) for s in sets for r in data[s])
    )
    checks["masked_matches_test"] = [r["id"] for r in data["test"]] == [r["id"] for r in data["test_masked"]]

    # 3. every input came from a stripped binary: FUN_* signature, and no project-defined
    #    (non-import) symbol name is called or defined anywhere in the pseudocode
    local_names: dict[str, set[str]] = {}
    bad = []
    for s, rows in data.items():
        for r in rows:
            b = r["source_binary"]
            if b not in local_names:
                unstripped = paths.root / b.removesuffix(".stripped")
                stripped_syms = label.read_elf_symbols(paths.root / b)
                assert stripped_syms["functions"] == {}, f"{b} has a symtab"
                # names that survive stripping (.dynsym of the stripped file) are legitimately visible
                local_names[b] = (label.read_elf_symbols(unstripped)["local_names"]
                                  - stripped_syms["dynamic_exports"] - stripped_syms["imports"])
            signature = r["pseudocode"].split("{", 1)[0]
            leaked = (clean.called_identifiers(r["pseudocode"]) & local_names[b]) - GHIDRA_INTRINSICS
            if (not b.endswith(".stripped") or not r["ghidra_name"].startswith("FUN_")
                    or r["ghidra_name"] not in signature or leaked):
                bad.append((r["id"], sorted(leaked)))
    checks["inputs_from_stripped_binaries"] = not bad
    if bad:
        print("symbol names found in inputs:", bad[:10])

    # 4. label coverage
    checks["label_coverage_gt_90pct"] = stats["label_coverage"] > 0.90
    checks["all_records_labelled"] = all(r["tokens"] and r["target_name"] for rows in data.values() for r in rows)

    # 5. manifest matches files on disk
    manifest = read_json(paths.results / "dataset_manifest.json")["sha256"]
    checks["manifest_matches"] = all(file_sha256(paths.dataset / f) == h for f, h in manifest.items())

    # 6. (optional) an earlier run's test set is preserved: same ids, same pseudocode hash and label,
    #    and none of its dedupe hashes lands in train or val
    extra = {}
    if args.reference_test:
        ref = read_jsonl(args.reference_test)
        by_id = {r["id"]: r for r in data["test"]}
        missing = [r["id"] for r in ref if r["id"] not in by_id]
        changed = [r["id"] for r in ref if r["id"] in by_id and
                   (by_id[r["id"]]["dedupe_hash"], by_id[r["id"]]["target_name"]) != (r["dedupe_hash"], r["target_name"])]
        ref_h = {r["dedupe_hash"] for r in ref}
        in_split = {s: sum(r["dedupe_hash"] in ref_h for r in data[s]) for s in ("train", "val")}
        ref_projects = sorted({r["project"] for r in ref})
        checks["reference_test_preserved"] = not missing and not changed
        checks["reference_test_hashes_not_in_train_val"] = not any(in_split.values())
        checks["reference_test_projects_in_test_split"] = set(ref_projects) <= set(split["test"])
        extra["reference_test"] = {
            "path": str(args.reference_test), "n": len(ref), "projects": ref_projects,
            "missing": len(missing), "changed": len(changed), "missing_examples": missing[:5],
            "hashes_in_train": in_split["train"], "hashes_in_val": in_split["val"],
            "test_records_from_reference_projects": sum(r["project"] in ref_projects for r in data["test"]),
        }

    write_json(paths.results / "validation.json", {**extra,
        "checks": checks, "passed": all(checks.values()),
        "label_coverage": stats["label_coverage"], "n_binaries_checked": len(local_names),
        "n_records": {s: len(v) for s, v in data.items()},
    })
    for k, v in checks.items():
        print(f"[validate] {'PASS' if v else 'FAIL'} {k}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
