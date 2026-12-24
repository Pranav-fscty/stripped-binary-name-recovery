"""Project-level split (frozen to splits/<config>.json) and dataset assembly."""
from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path

from . import clean, label
from .config import Paths, read_json, variants, write_json, write_jsonl
from .names import normalize_name, split_name

SPLITS = ("train", "val", "test")
PERMISSIVE = ("MIT", "BSD", "zlib", "ISC")


def make_split(projects: list[str], fractions: dict, seed: int, pinned: dict | None = None) -> dict:
    """Shuffle projects with a fixed seed; at least one project in val and test.

    ``pinned`` ({split: [project, ...]}) forces projects into a split (e.g. an earlier, smaller
    run's test projects stay in test); the remaining projects are shuffled to fill the fractions.
    Without ``pinned`` the result is identical to the original unpinned split.
    """
    pinned = {s: sorted(set(pinned.get(s, []))) for s in SPLITS} if pinned else {s: [] for s in SPLITS}
    fixed = [p for s in SPLITS for p in pinned[s]]
    if len(fixed) != len(set(fixed)) or not set(fixed) <= set(projects):
        raise ValueError("pinned projects must be distinct and part of the project list")
    names = sorted(set(projects) - set(fixed))
    random.Random(seed).shuffle(names)
    n = len(projects)
    if n < 3:
        raise ValueError("need at least 3 projects for a train/val/test split")
    n_test = max(1, round(n * fractions["test"])) - len(pinned["test"])
    n_val = max(1, round(n * fractions["val"])) - len(pinned["val"])
    n_test, n_val = max(0, n_test), max(0, n_val)
    return {
        "seed": seed,
        "test": sorted(pinned["test"] + names[:n_test]),
        "val": sorted(pinned["val"] + names[n_test:n_test + n_val]),
        "train": sorted(pinned["train"] + names[n_test + n_val:]),
    }


def load_or_create_split(cfg: dict, paths: Paths) -> dict:
    projects = sorted(cfg["projects"])
    if paths.split_file.exists():
        split = read_json(paths.split_file)
        have = sorted(split["train"] + split["val"] + split["test"])
        if have != projects:
            raise SystemExit(
                f"{paths.split_file} is frozen for a different project list; "
                "delete it deliberately if the corpus changed"
            )
        return split
    split = make_split(projects, cfg["split"], cfg["seed"], cfg["split"].get("pin"))
    write_json(paths.split_file, split)
    return split


def remove_cross_split_duplicates(by_split: dict[str, list[dict]], protect_test: bool = False,
                                  test_first: list[str] | None = None) -> dict[str, int]:
    """In-place. Dedupe inside each split, then drop from val/test anything seen in train
    (and from test anything seen in val). Returns the number removed per reason.

    ``protect_test``: the test set is never reduced by cross-split dedupe; instead every train/val
    function whose hash is in test is dropped (then val is deduped against train as usual).
    ``test_first``: projects whose test functions win internal test dedupe ties, so an earlier
    run's test set survives intact when more test projects are added.
    """
    removed = Counter()
    if test_first:
        first = set(test_first)
        by_split["test"] = sorted(by_split["test"], key=lambda r: r["project"] not in first)  # stable
    for s in SPLITS:
        seen: set[str] = set()
        kept = []
        for rec in by_split[s]:
            if rec["dedupe_hash"] in seen:
                removed[f"{s}_internal"] += 1
            else:
                seen.add(rec["dedupe_hash"])
                kept.append(rec)
        by_split[s] = kept
    if test_first:
        by_split["test"].sort(key=lambda r: r["id"])
    if protect_test:
        test_h = {r["dedupe_hash"] for r in by_split["test"]}
        for s in ("train", "val"):
            before = len(by_split[s])
            by_split[s] = [r for r in by_split[s] if r["dedupe_hash"] not in test_h]
            removed[f"{s}_in_test"] = before - len(by_split[s])
    train_h = {r["dedupe_hash"] for r in by_split["train"]}
    before = len(by_split["val"])
    by_split["val"] = [r for r in by_split["val"] if r["dedupe_hash"] not in train_h]
    removed["val_in_train"] = before - len(by_split["val"])
    earlier = train_h | {r["dedupe_hash"] for r in by_split["val"]}
    before = len(by_split["test"])
    by_split["test"] = [r for r in by_split["test"] if r["dedupe_hash"] not in earlier]
    removed["test_in_train_or_val"] = before - len(by_split["test"])
    return dict(removed)


def collect_records(cfg: dict, paths: Paths) -> tuple[list[dict], dict]:
    """Join Ghidra output (stripped) with symbol-table labels (unstripped) and clean."""
    min_lines = cfg["clean"]["min_body_lines"]
    counts = Counter()
    records = []
    for proj in cfg["project_defs"]:
        for target in proj["targets"]:
            for compiler, opt in variants(cfg):
                stripped = paths.binary(proj["name"], target["name"], compiler, opt, True)
                unstripped = paths.binary(proj["name"], target["name"], compiler, opt, False)
                dec = read_json(paths.decompiled_json(proj["name"], target["name"], compiler, opt))
                syms = label.read_elf_symbols(unstripped)
                labels = label.ghidra_labels(syms, int(dec["image_base"], 16))
                for fn in dec["functions"]:
                    counts["ghidra_functions"] += 1
                    addr = int(fn["address"], 16)
                    name = labels.get(addr)
                    if clean.is_stub_function(fn, name):
                        counts["dropped_stub"] += 1
                        continue
                    if not fn["name"].startswith("FUN_"):
                        counts["dropped_not_FUN"] += 1
                        continue
                    if clean.body_line_count(fn["pseudocode"]) < min_lines:
                        counts["dropped_short"] += 1
                        continue
                    counts["kept"] += 1
                    tokens = split_name(name) if name else []
                    if not tokens:
                        counts["kept_unlabelled"] += 1
                        continue
                    counts["kept_labelled"] += 1
                    records.append({
                        "id": f"{proj['name']}/{target['name']}/{compiler}-{opt}/{fn['address']}",
                        "project": proj["name"], "target": target["name"],
                        "compiler": compiler, "opt": opt,
                        "source_binary": str(stripped.relative_to(paths.root)),
                        "address": fn["address"], "ghidra_name": fn["name"],
                        "pseudocode": fn["pseudocode"],
                        "imports": fn["imports"], "strings": fn["strings"],
                        "name": name, "tokens": tokens, "target_name": normalize_name(name),
                        "dedupe_hash": clean.dedupe_hash(fn["pseudocode"]),
                    })
    records.sort(key=lambda r: r["id"])
    return records, dict(counts)


def leakage_stats(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0, "functions_with_leak": 0.0, "mean_token_leak_rate": 0.0}
    with_leak, tok_rate = 0, 0.0
    for r in records:
        leaked = clean.leaked_tokens(r["strings"], r["pseudocode"], r["tokens"])
        with_leak += bool(leaked)
        tok_rate += len(leaked) / len(set(r["tokens"]))
    return {
        "n": n,
        "functions_with_leak": round(with_leak / n, 6),
        "mean_token_leak_rate": round(tok_rate / n, 6),
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cfg: dict) -> None:
    paths = Paths(cfg)
    split = load_or_create_split(cfg, paths)
    proj_split = {p: s for s in SPLITS for p in split[s]}
    records, counts = collect_records(cfg, paths)
    by_split: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for r in records:
        r["split"] = proj_split[r["project"]]
        by_split[r["split"]].append(r)
    before = {s: len(v) for s, v in by_split.items()}
    removed = remove_cross_split_duplicates(by_split, bool(cfg["split"].get("protect_test", False)),
                                            (cfg["split"].get("pin") or {}).get("test"))
    masked = [clean.mask_record(r) for r in by_split["test"]]
    n_masked = sum(m["pseudocode"] != r["pseudocode"] or m["strings"] != r["strings"]
                   for m, r in zip(masked, by_split["test"]))

    files = {}
    for name, rows in [*by_split.items(), ("test_masked", masked)]:
        f = paths.dataset / f"{name}.jsonl"
        write_jsonl(f, rows)
        files[f.name] = file_sha256(f)

    stats = {
        "counts": counts,
        "label_coverage": round(counts.get("kept_labelled", 0) / max(1, counts.get("kept", 0)), 6),
        "before_dedupe": before,
        "after_dedupe": {s: len(v) for s, v in by_split.items()},
        "dedupe_removed": removed,
        "projects": {s: split[s] for s in SPLITS},
        "n_projects": {s: len(split[s]) for s in SPLITS},
        "n_projects_with_functions": {s: len({r["project"] for r in v}) for s, v in by_split.items()},
        "by_variant": {s: dict(sorted(Counter(f"{r['compiler']}-{r['opt']}" for r in v).items()))
                       for s, v in by_split.items()},
        "leakage": {s: leakage_stats(v) for s, v in by_split.items()},
        "test_masked_changed": n_masked,
        "leakage_test_masked": leakage_stats(masked),
    }
    write_json(paths.results / "dataset_stats.json", stats)
    write_json(paths.results / "dataset_manifest.json", {"sha256": files})

    licences = {p["name"]: p.get("license", "") for p in cfg["project_defs"]}
    sample = [
        {k: r[k] for k in ("id", "project", "compiler", "opt", "name", "target_name", "pseudocode",
                           "imports", "strings")} | {"license": licences[r["project"]]}
        for r in by_split["train"] + by_split["test"]
        if licences[r["project"]].startswith(PERMISSIVE) and len(r["pseudocode"]) < 1500
    ][:: max(1, len(records) // 40)][:20]
    if cfg.get("write_sample", False):
        write_jsonl(paths.root / "samples" / f"{cfg['name']}_functions.jsonl", sample)
    print(f"[dataset] {stats['after_dedupe']} coverage={stats['label_coverage']} "
          f"test leak={stats['leakage']['test']['functions_with_leak']}")
