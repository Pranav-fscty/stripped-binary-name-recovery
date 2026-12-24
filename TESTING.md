# Testing log

Three layers of checks:

1. **Unit tests** (`make test`, pytest): name normalisation, compiler-suffix handling, stub filter,
   PIE / non-PIE address join (including real binaries built by gcc in the test), dedupe
   normalisation, split overlap and determinism, metrics on hand-made cases, prompt formatting,
   server API contract (FastAPI TestClient with a fake predictor), SAE shapes / sparsity / training,
   build command, config loading, refusal to decompile an unstripped binary.
2. **Dataset validation** (`scripts/validate_dataset.py`, run by `make data` and again at the end of
   `make e2e`): no project in two splits; no dedupe hash in two splits (or twice in one split);
   masked test set aligned with the raw test set; every input comes from a `.stripped` binary whose
   symbol table is empty, has a `FUN_*` signature and calls no project-defined (non-import) symbol
   name; label coverage > 90% of kept functions; dataset files match the recorded SHA-256 manifest.
3. **End-to-end reproducibility** (`scripts/run_e2e_repeats.sh`): the repository is cloned fresh
   into `/tmp` three times and `make e2e CONFIG=configs/smoke.yaml` is run in each clone (new venv,
   sources re-fetched, binaries rebuilt, Ghidra re-run, model retrained). `scripts/compare_runs.py`
   then requires dataset hashes, split files and the deterministic baselines (most frequent, BM25)
   to be identical, and every model-based metric (zero-shot, fine-tuned, plugin, SAE) to agree
   within 0.05 absolute. The outcome is stored in `results/smoke/e2e_runs.json`.

The sections below are the verbatim console output of those commands.

## Unit tests (development tree)

```
$ make test
85 passed in 12.49s
```

## Three fresh-clone end-to-end runs (smoke config)

```
$ scripts/run_e2e_repeats.sh
run 1: PASS in 475 s  (/tmp/namerec_e2e_20261111_170157_run1, commit f89ef2c)
    85 passed in 9.06s
    85 passed in 4.73s
    E2E OK for configs/smoke.yaml
run 2: PASS in 490 s  (/tmp/namerec_e2e_20261111_170157_run2, commit f89ef2c)
    85 passed in 7.81s
    85 passed in 5.49s
    E2E OK for configs/smoke.yaml
run 3: PASS in 544 s  (/tmp/namerec_e2e_20261111_170157_run3, commit f89ef2c)
    85 passed in 15.61s
    85 passed in 4.48s
    E2E OK for configs/smoke.yaml
[compare] PASS identical dataset_sha256
[compare] PASS identical split
[compare] PASS identical most_frequent
[compare] PASS identical bm25
[compare] PASS identical validation_passed
[compare] PASS model metrics max abs diff 0.004762 (tolerance 0.05)
```

Each run printed two pytest summaries because `make e2e` runs the unit tests at the start and again at the end. No run failed, so the count never had to be restarted. Per-metric values for all three runs are in `results/smoke/e2e_runs.json`:

```json
{
 "identical": {
  "bm25": true,
  "dataset_sha256": true,
  "most_frequent": true,
  "split": true,
  "validation_passed": true
 },
 "tolerance": 0.05,
 "max_abs_diff_model_metrics": 0.004762,
 "model_metric_spread": {
  "finetuned_masked.exact_match": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  },
  "finetuned_masked.f1": {
   "max_abs_diff": 0.002678,
   "values": [
    0.043419,
    0.043122,
    0.0458
   ]
  },
  "finetuned_masked.precision": {
   "max_abs_diff": 0.003472,
   "values": [
    0.05,
    0.049306,
    0.052778
   ]
  },
  "finetuned_masked.recall": {
   "max_abs_diff": 0.002083,
   "values": [
    0.03875,
    0.03875,
    0.040833
   ]
  },
  "finetuned_raw.exact_match": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  },
  "finetuned_raw.f1": {
   "max_abs_diff": 0.002678,
   "values": [
    0.043419,
    0.043122,
    0.0458
   ]
  },
  "finetuned_raw.precision": {
   "max_abs_diff": 0.003472,
   "values": [
    0.05,
    0.049306,
    0.052778
   ]
  },
  "finetuned_raw.recall": {
   "max_abs_diff": 0.002083,
   "values": [
    0.03875,
    0.03875,
    0.040833
   ]
  },
  "plugin_all_predictions.exact_match": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  },
  "plugin_all_predictions.f1": {
   "max_abs_diff": 0.0,
   "values": [
    0.019444,
    0.019444,
    0.019444
   ]
  },
  "plugin_all_predictions.precision": {
   "max_abs_diff": 0.0,
   "values": [
    0.018229,
    0.018229,
    0.018229
   ]
  },
  "plugin_all_predictions.recall": {
   "max_abs_diff": 0.0,
   "values": [
    0.021875,
    0.021875,
    0.021875
   ]
  },
  "sae_heldout_fve.fve": {
   "max_abs_diff": 0.0026,
   "values": [
    0.5603,
    0.5577,
    0.5596
   ]
  },
  "sae_splice_f1.f1": {
   "max_abs_diff": 0.004762,
   "values": [
    0.047288,
    0.047288,
    0.05205
   ]
  },
  "zero_shot_masked.exact_match": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  },
  "zero_shot_masked.f1": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  },
  "zero_shot_masked.precision": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  },
  "zero_shot_masked.recall": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  },
  "zero_shot_raw.exact_match": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  },
  "zero_shot_raw.f1": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  },
  "zero_shot_raw.precision": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  },
  "zero_shot_raw.recall": {
   "max_abs_diff": 0.0,
   "values": [
    0.0,
    0.0,
    0.0
   ]
  }
 },
 "train_final_loss": [
  1.2638,
  1.2625,
  1.2645
 ],
 "passed": true
}
```

The committed `results/smoke/*.json` files are the ones produced by run 3.

## MVP config

The MVP config was run once, stage by stage, in the development tree (not from a fresh clone and not through the single `make e2e` target, because of the session time budget). Its dataset passes the same validation:

```
$ python scripts/validate_dataset.py --config configs/mvp.yaml
[validate] PASS projects_disjoint
[validate] PASS hashes_disjoint
[validate] PASS masked_matches_test
[validate] PASS inputs_from_stripped_binaries
[validate] PASS label_coverage_gt_90pct
[validate] PASS all_records_labelled
[validate] PASS manifest_matches
exit 0
```

## Remote clone check

```
$ gh repo view --json name,visibility,url
stripped-binary-name-recovery PRIVATE https://github.com/Pranav-fscty/stripped-binary-name-recovery
$ gh repo clone Pranav-fscty/stripped-binary-name-recovery /tmp/namerec_remote_172758 && cd /tmp/namerec_remote_172758 && make test
(commit 2e87710)
85 passed in 7.77s
```

## v1.1 integration (2026-12-11)

After merging the four agent branches into `main` (`--no-ff`, one at a time) `make test` passed after every merge:
100, 102, 102 and 109 tests, with 2 skipped each time. The two skipped tests in `tests/test_server.py` load a real
exported GGUF through llama-cpp-python (end-to-end `/predict`, and the detokenizer regression for tokens longer
than 32 bytes). They skip when llama-cpp-python or the GGUF is missing and run after `make cpu-deps gguf`.
New test files: `tests/test_agent_a_eval.py` (CI scoring), `tests/test_large_corpus.py` (path overrides, pinned
and test-protecting split, unchanged unpinned splits); `tests/test_server.py` covers both server backends.

