# Agent C: corpus scaling (branch feat/corpus-large)

## Progress

- 2026-12-10 10:05: Took over the Agent C role in this worktree. Read the data-stage code (corpus, build,
  decompile, split, validate_dataset).
- 2026-12-10 10:15: Minimal data-stage changes, all with tests in `tests/test_large_corpus.py`:
  `dirs:` path overrides (config.py), `NAMEREC_BUILD_WORKERS` / `build.workers` (build.py), pinned
  projects in the split and test-protecting dedupe (split.py). Unpinned splits are byte-identical to
  before (tested), so the frozen MVP/smoke splits are untouched.
- 2026-12-10 10:20: Wrote `notes/agent-c/candidates.yaml` (233 candidates) and
  `notes/agent-c/probe_catalog.py`. Trial on 5 candidates OK. Full probe started (8 workers).

- 2026-12-10 10:20-10:45: Probe pass 1: 125/233 accepted. Fixes: include parents of header dirs, licence
  from README/source headers, `ref:` tag pinning (bzip2 1.0.8). Pass 2 (dropped + 68 new): 186/301 accepted.
  The catalog write crashed (`KeyError: 'entry'`); the 61 projects accepted in that pass were re-probed to recover
  their targets.
- 2026-12-10 10:50: `configs/large.yaml` = 200 projects (cap, see D-C-6). Commit 248eea9.
- 2026-12-10 10:50-11:22: build stage, 800/800 binaries, 1 worker (RAM rule gave 1), 1900 s.
- 2026-12-10 11:22-11:31: decompile attempt 1 with 1 worker: 52 binaries in 38.9 min of process time.
  Stopped (only my own processes) and restarted at 11:32 with 3 workers (RAM rule then allowed 3);
  finished outputs are cached.
- Timing caveat: around 11:41 the WSL VM was suspended. The wall clock jumped to 15:39 while the
  decompile process had run only 15 min 16 s, so about 3 h 52 min of wall time is suspension.
  `stage_timer` uses wall-clock time, so `timings.json` "decompile" includes this gap; the corrected
  figure is given below.
- 2026-12-10 19:03: decompile 800/800 (0 failures), dataset built: 44022 / 5450 / 10135 functions
  (train/val/test), label coverage 0.997588. `make validate-large`: 9/10 checks passed;
  `inputs_from_stripped_binaries` failed on 3 train functions, all named `cpuid` (croaring, tycho-cpuid,
  xpack). The pseudocode calls `cpuid(iVar1)`, which is how Ghidra writes the x86 CPUID *instruction*;
  it does not come from the symbol table. Fixed in the validator (D-C-7) and re-ran: 10/10 pass.
- 2026-12-10 19:10: `notes/agent-c/summarize.py` → `results/agent-c/run_summary.json` (drop reasons,
  failure rates, wall and suspension-corrected stage times). `make test`: 95 passed.
  `make baselines-large` started (BM25 uses 8 processes, ~1 GB each; 7 GB available).
- 2026-12-10 19:55: `make baselines-large` done (2860 s): results/agent-c/baselines.json.

## Decisions

- **D-C-1: Separate output trees through config `dirs:`.** `configs/large.yaml` sets
  `dirs: {data: data_large, builds: builds_large, results: results/agent-c, split_file: splits/large/split.json}`.
  `data_large/` and `builds_large/` each contain a `.gitignore` with `*`, so they stay untracked without
  editing the root `.gitignore`.
- **D-C-2: Large catalog in its own file.** `configs/projects_large.yaml` is the MVP catalog verbatim
  (42 entries, same pinned commits) plus every probe-accepted candidate. `configs/projects.yaml` is
  unchanged.
- **D-C-3: Probe-based catalog.** A candidate is accepted only if all of the following hold:
  - HEAD is pinned with `git ls-remote`.
  - The licence is permissive (GitHub API SPDX id, else the licence-file text), matching the MVP
    corpus, which has no copyleft projects.
  - A target can be auto-detected: non-test, non-platform `.c` files, each compiled alone (files
    that fail, e.g. on a missing `config.h`, are dropped), at most one `main` (otherwise a stub
    main), and iterative link repair.
  - All four gcc/clang x O0/O2 builds succeed through the pipeline's own `build_one`.
  - It has 15..4000 function symbols at gcc -O0, CRT stubs included.
  Every rejection is recorded with its reason in `results/agent-c/catalog_probe.json`.
- **D-C-4: MVP test projects pinned to test (`split.pin.test`).** Large-test dedupe is test-protecting
  (`split.protect_test: true`): any train/val function whose dedupe hash appears in test is dropped from
  train/val, never the other way round. Inside the test split the pinned (MVP) projects win dedupe
  ties (`test_first`). So the MVP test functions survive with the same ids, pseudocode hash and label,
  and none of their hashes can reach train/val. `validate_dataset.py --reference-test` checks all of
  this.
- **D-C-5: Cheap baselines only.** `make baselines-large` runs most-frequent and BM25 inline (no model
  load), on the full large test set and on the MVP-test subset.

- **D-C-6: Cap at 200 projects.** 42 MVP-catalog projects (30 MVP + 12 previously verified extras) +
  158 new ones, chosen by most functions at gcc -O0 among the 186 accepted. The 28 smallest are listed with
  their counts in `results/agent-c/catalog_selection.json`.

- **D-C-7: Ghidra instruction pseudo-calls are not leaks.** The leak check in `validate_dataset.py`
  now ignores `cpuid`, `rdtsc`, `rdtscp`, `xgetbv`, `rdrand` and `rdseed`: Ghidra emits these for
  the x86 instructions themselves, even in stripped binaries. All 3 affected functions are in train,
  so this changes no test record.
- **D-C-8: Corrected timings in a separate file.** `timings.json` is left as `stage_timer` wrote it
  (wall time). `run_summary.json` reports both `stage_seconds_wall` and `stage_seconds_active`. The
  active decompile time subtracts the measured VM suspension (`ps` etime vs wall clock) and adds
  attempt 1, whose 52 binaries were reused from cache.
- **D-C-9: Dual-licensed projects with a GPL option were dropped.** The probe's licence classifier is
  conservative: anything it labels GPL-family (e.g. zstd, mbedtls, mongoose) or unknown is rejected,
  even where a permissive option exists. 42 candidates were lost this way. Worth revisiting by hand if
  more projects are needed.

## Requested changes for integration

1. `.gitignore`: add `data_large/` and `builds_large/` (they are currently self-ignored by an inner
   `.gitignore`).
2. `src/namerec/config.py` `stage_timer`: measure with `time.monotonic()` (or record both), so VM or
   laptop suspension does not inflate stage times. Wall time inflated the large decompile from
   15378.5 s active to 26942.5 s.
3. `scripts/validate_dataset.py` (this branch): the `GHIDRA_INTRINSICS` exemption (D-C-7) applies to
   every config. Merge it as is; it only removes false positives.
4. `.gitignore` or a docs note: `results/agent-c/*.json` are small and committed; `splits/large/split.json`
   is committed (needed to reproduce the split).

## README text to merge

### Large corpus (Agent C)

`make data-large` builds a 200-project corpus (configs/large.yaml, catalog configs/projects_large.yaml)
under `data_large/` and `builds_large/`, split by project with seed 1234 into `splits/large/split.json`.
The MVP test projects (clox, genann, hoedown, qrcodegen) are pinned to test, and dedupe never removes
a test function in favour of train. `make validate-large` passes all 10 checks, including the 815 MVP
test functions preserved with 0 hashes in train/val. Sources: results/agent-c/{run_summary,dataset_stats,validation,baselines}.json.

| | projects | functions | gcc-O0 | gcc-O2 | clang-O0 | clang-O2 |
|---|---|---|---|---|---|---|
| train | 140 | 44022 | 15628 | 7214 | 14535 | 6645 |
| val | 30 | 5450 | 1854 | 969 | 1755 | 872 |
| test | 30 | 10135 | 3540 | 1723 | 3359 | 1513 |

Label coverage 0.997588. String name-leakage (functions with a leak): train 0.173845, val 0.16,
test 0.24519, masked test 0.002171.

Catalog: 301 candidates probed, 186 accepted, 200 used. Drops: 35 do not compile standalone or have no C
sources, 22 unknown licence, 20 GPL/LGPL, 19 too few functions, 13 repository not found, 6 do not link.
Build failures 0/800; decompile failures 0/800.

| stage | wall s | active s |
|---|---|---|
| build (1 worker) | 1900.2 | 1900.2 |
| decompile (3 workers) | 26942.5 | 15378.5 |
| dataset | 104.7 | 104.7 |

Cheap baselines on the large test set (n=10135), token F1 [95% CI]:

| baseline | raw F1 | masked F1 | exact match (raw) | MVP-test subset raw F1 (n=815) |
|---|---|---|---|---|
| most frequent (`main`) | 0.002372 [0.001597, 0.00315] | 0.002372 | 0.001085 | 0.004908 |
| BM25 | 0.015918 [0.014398, 0.017473] | 0.015055 | 0.001579 | 0.023184 |
