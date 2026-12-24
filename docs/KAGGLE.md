# Training the 1.5B model on a Kaggle T4

`notebooks/train_kaggle.ipynb` fine-tunes Qwen2.5-Coder-1.5B-Instruct with QLoRA on a free Kaggle GPU,
evaluates it (raw and string-masked test sets, the repository's own metric code), and zips the adapter
and results for download. The notebook needs no edits other than the dataset name (and `CONFIG_OVERRIDE` for the eval-only run in A7).

| What | Where |
|---|---|
| Training config | `configs/kaggle_1p5b.yaml` (MVP dataset), `configs/kaggle_1p5b_large.yaml` (large corpus, the current run) |
| Dataset zip | `make package-kaggle` -> `data/kaggle_upload/snr-dataset-mvp.zip`; `KAGGLE_CONFIG=configs/large.yaml` -> `snr-dataset-large.zip` |
| Notebook | `notebooks/train_kaggle.ipynb` |
| Eval-only run (same-hardware check, A7) | `configs/kaggle_large_full_t4.yaml`, set as `CONFIG_OVERRIDE`; adapter zip from `make package-adapter ADAPTER_TAG=large_full` |
| Local CPU dry run | `make kaggle-dryrun` -> `results/agent-d/dryrun.json` |

## 1.5B on the large corpus: exact steps for this run

`configs/kaggle_1p5b_large.yaml` (DECISIONS #84-#88): Qwen2.5-Coder-1.5B-Instruct, QLoRA (4-bit NF4, LoRA r16 on
all 7 projections), fp16 on the T4, the large corpus (44022 train functions), string dropout 0.5, **1 epoch = 5503
optimiser steps** (micro-batch 4 x accumulation 2), checkpoint every 500 steps, at most 540 training minutes
per session. Expect **2 sessions**. The same number of steps took 237 min for the 0.5B model on the laptop
RTX 4050 (`results/large_dropout/train.json`), and the 1.5B has 3.1x the parameters
(`results/kaggle_1p5b_large/gguf_size_expected.json`). The first session's log gives the real speed.

### A1. The dataset zip (already built)

```bash
make package-kaggle KAGGLE_CONFIG=configs/large.yaml    # rebuild only if the dataset or code changed
sha256sum data/kaggle_upload/snr-dataset-large.zip
```

Built from commit `e43ef93`, which contains this config and notebook (`results/agent-d/package_large.json`):

| | |
|---|---|
| file | `data/kaggle_upload/snr-dataset-large.zip` |
| size | 30,612,580 bytes (30.6 MB; 206.9 MB unpacked) |
| sha256 | `71c069ffa27168e9656eeac5be882b2c09c80cf97aac3d2f3d56b65e4b6cb442` |
| records | train 44022, val 5450, test 10135, test_masked 10135 |

### A2. Upload and set up (once)

**Getting the zip to the browser (WSL).** The browser runs in Windows and the zip is inside Ubuntu. On this
machine `explorer.exe` does not work from the Ubuntu terminal: `/etc/wsl.conf` disables Windows interop and
drive automount, so `/mnt/c` is not mounted either. Go the other way. In Windows Explorer's address bar, type
`\\wsl.localhost\Ubuntu\home\pranav\stripped-name-recovery\data\kaggle_upload` and drag
`snr-dataset-large.zip` from that window into Kaggle. Keep the window open for A5.

1. kaggle.com -> **Datasets -> New Dataset** -> drag in `snr-dataset-large.zip` -> title `snr-dataset-large`
   -> **Private** -> **Create**.
2. Optional but recommended: a `GITHUB_TOKEN` secret (step 3 below). Without it the notebook uses the code
   bundled in the zip (`e43ef93`), which already has this config.
3. **Code -> New Notebook -> File -> Import Notebook** -> `notebooks/train_kaggle.ipynb`. In the first code
   cell set `DATASET_NAME = 'snr-dataset-large'`. Right-hand panel: **Accelerator: GPU T4 x2**, **Internet: On**,
   **Add Input -> Your Datasets -> snr-dataset-large**.

### A3. Session 1

**Save Version -> Save & Run All (Commit) -> Save.** The log should show, in order:

* the four dataset files with `ok` checksums, `data_name: large`, and `config: configs/kaggle_1p5b_large.yaml`
* `no checkpoint found: training from scratch` and `session config ...: time cap 0.0 + 540 min`
* GPU `Tesla T4`, capability `[7, 5]`, then `[train] string dropout: 22146/44022 training functions string-masked`
  (the same functions as `large_dropout`: same seed, same draw per function id)
* `[train] step N/5503 ...` every 20 steps (minutes and peak VRAM on each line)
* at 540 min: a validation pass on 1500 val functions, then `*** Training stopped at the session time cap`
  and `test evaluation skipped until training finishes`

Note the step reached at 540 min. If it is 5503, training finished in one session: skip A4.

### A4. Session 2 (resume)

1. Open the notebook -> **Edit** -> **Add Input -> Your Work -> Notebook Output Files** -> pick the version
   from session 1 (its output holds `repo/models/kaggle_1p5b_large/checkpoint/state.pt`).
2. **Save Version -> Save & Run All (Commit)**. Nothing else changes.
3. The log should show `resuming from step N (epoch 0, M training min so far) copied from /kaggle/input/...`
   (M is a little over 540: it includes the validation at the cap) and `time cap M + 540 min`, then steps N+20 ... 5503, validation, the test evaluation (raw and masked,
   10135 each) and the zip.
4. Check `train.json` in the log summary: `stopped_by: max_steps`, `epochs_completed: 1.0`,
   `resumed_from_steps: [N]`. The string-dropout draw depends only on the seed and function id, so the resumed
   session masks the same functions.

If session 2 also hits the cap, repeat A4 with session 2's output as the input. The notebook takes the
checkpoint with the highest step among all inputs.

### A5. Bring the adapter back and evaluate it on unseen projects

Download `snr_kaggle_1p5b_large_results.zip` from the last version's **Output** tab. It lands in the Windows
Downloads folder, which Ubuntu cannot see (`~/Downloads` is a different folder, and `/mnt/c` is not mounted;
see A2). Drag it from Windows Downloads into the Explorer window on
`\\wsl.localhost\Ubuntu\home\pranav\stripped-name-recovery\data\kaggle_upload`, then from the repository root:

```bash
unzip -n data/kaggle_upload/snr_kaggle_1p5b_large_results.zip -d .    # -n: never overwrite tracked configs
rm configs/_session_kaggle_1p5b_large.yaml

# 1. Kaggle's own numbers, recomputed from its stored predictions (CPU, no model); fails on any mismatch
.venv/bin/python -m namerec.cli rescore --config configs/kaggle_1p5b_large.yaml

# 2. keep the T4 evaluation as a cross-check, then evaluate locally like large_full (DECISIONS #87)
mkdir -p results/kaggle_1p5b_large/kaggle_t4
mv results/kaggle_1p5b_large/{eval.json,predictions_raw.jsonl,predictions_masked.jsonl} results/kaggle_1p5b_large/kaggle_t4/
make eval CONFIG=configs/kaggle_1p5b_large.yaml

# 3. unseen projects, next to large_full, with the pre-registered rule (DECISIONS #84)
make compare-1p5b      # -> results/kaggle_1p5b_large/vs_large_full.json; decision_rule.passed
```

`make eval` reads the adapter from `models/kaggle_1p5b_large/adapter` and the data from
`data_large/large/dataset`. It scores the full large test set, raw and masked. The 1.5B model at batch 16
peaked at 3.2 GB on the longest test prompts on the 6 GB laptop GPU, and a full evaluation takes about 70 min
(`results/kaggle_1p5b_large/local_inference_check.json`). `make compare-1p5b` uses the same unseen subset and
project-bootstrap CIs as `make compare-dropout`.

### A6. GGUF size and CPU speed (once the adapter exists, whatever the rule says)

```bash
make gguf GGUF_TAG=kaggle_1p5b_large GGUF_QUANTS=Q8_0         # expected Q8_0: 1.647 GB (DECISIONS #88)
make bench-cpu GGUF_TAG=kaggle_1p5b_large GGUF_QUANTS=Q8_0    # with no other jobs running
```

`configs/export.yaml` has a `kaggle_1p5b_large` entry that switches the base model to the 1.5B and the
repetition penalty to its own 1.1, so the export, the benchmark and the server need no other change.
Only make it the default model (`source.tag`) if the rule in DECISIONS #84 passed.

### A7. Same-hardware check: `large_full` evaluated on a T4 (run 2026-12-20; result in DECISIONS #91)

The rule was decided on the 1.5B's T4 predictions against `large_full`'s RTX 4050 predictions (DECISIONS #91).
This run puts `large_full` on the same hardware: a Kaggle T4, fp16, eval batch 16, the same notebook and
evaluation code as the 1.5B's evaluation (`src/` is unchanged since `681765c`, the commit the 1.5B run cloned), full large test set raw + masked. There is no training: the notebook's
eval-only mode copies an uploaded adapter and runs only the test evaluation. Expect about 1-1.5 h of GPU time
(a 0.5B model at batch 16; the 1.5B evaluation took 7768 s, about 2 h 10 min, `results/kaggle_1p5b_large/timings.json`).

1. Package the adapter (byte-reproducible; the notebook checks every file's sha256):

   ```bash
   make package-adapter ADAPTER_TAG=large_full    # -> data/kaggle_upload/snr-adapter-large-full.zip
   sha256sum data/kaggle_upload/snr-adapter-large-full.zip
   ```

   Expected (built at `d2803f3`, `results/agent-d/package_adapter_large_full.json`): 8,036,469 bytes, sha256
   `c32ab869b9e5cbf471eb0723d7320edff13b70163240cc920e5c4621897a2a3c`. The zip holds
   `models/large_full/adapter/` (3 files) and `snr_adapter_manifest.json` with each file's sha256. The manifest
   also records the commit the zip was built at, so a rebuild at a later commit gives a different zip sha256;
   the three adapter files' sha256 stay the same (`adapter_model.safetensors`: `d6d72c77...f33749`).

2. Upload it like the dataset zip (A2, via `\\wsl.localhost\Ubuntu\...\data\kaggle_upload`): **Datasets -> New
   Dataset** -> `snr-adapter-large-full.zip` -> title `snr-adapter-large-full` -> **Private** -> **Create**.
3. Open the notebook (a new copy, or the 1.5B one with its old output inputs removed). In the first code cell:
   `DATASET_NAME = 'snr-dataset-large'` and `CONFIG_OVERRIDE = 'configs/kaggle_large_full_t4.yaml'`.
   **Add Input -> Your Datasets**: `snr-dataset-large` *and* `snr-adapter-large-full`. Accelerator **GPU T4 x2**,
   Internet **On**. A `GITHUB_TOKEN` secret is needed: the config is newer than the code bundled in
   `snr-dataset-large.zip` (`e43ef93`), so the notebook must clone `main`. Without the token it stops with
   `configs/kaggle_large_full_t4.yaml not in the checked-out code`.
4. **Save Version -> Save & Run All (Commit)**. The log should show `config: configs/kaggle_large_full_t4.yaml`,
   `adapter checksums ok`, `eval only: adapter large_full copied from ...`, `eval only: training skipped`, then
   `[eval raw] .../10135` and `[eval masked] .../10135`, and the zip `snr_kaggle_large_full_t4_results.zip`.
5. Download the zip into `data/kaggle_upload/` (as A5), then from the repository root:

   ```bash
   unzip -n data/kaggle_upload/snr_kaggle_large_full_t4_results.zip -d .
   rm configs/_session_kaggle_large_full_t4.yaml
   .venv/bin/python -m namerec.cli rescore --config configs/kaggle_large_full_t4.yaml   # recompute from predictions
   make compare-1p5b-t4    # -> results/kaggle_1p5b_large/vs_large_full_t4_both.json
   ```

   `make compare-1p5b-t4` is `make compare-1p5b` with both prediction sets from the T4
   (`results/kaggle_1p5b_large/kaggle_t4/` and `results/kaggle_large_full_t4/`): same unseen subset, CIs and
   thresholds. It is a check on the hardware caveat in DECISIONS #91; it does not replace that decision
   (DECISIONS #93). Comparing `results/kaggle_large_full_t4/` with `results/large_full/large_test/` also shows
   how much T4 vs RTX 4050 alone moves `large_full`'s scores.

The notebook's eval-only mode is exercised by `make kaggle-dryrun` (session 3, on CPU with smoke data).

## How the run is set up

* **fp16, not bf16.** A T4 is a Turing GPU. `torch.cuda.is_bf16_supported()` returns True there because
  bf16 can be *emulated*, so the code would otherwise choose slow emulated bf16. The notebook launches
  every stage through a small wrapper that makes that call return False on GPUs older than Ampere. The
  training code then uses fp16 autocast with a GradScaler.
* **Memory:** 4-bit NF4 base weights, gradient checkpointing, micro-batch 4 x accumulation 2
  (effective batch 8, as in the MVP runs), prompts up to 1024 code tokens. The loss projects onto the
  vocabulary only at target positions (`train.target_only_loss`), so 16 GB is ample.
* **LoRA:** r 16 / alpha 32 on all attention and MLP projections. Three epochs on the MVP dataset, one on the
  large corpus. The adapter kept is the one with the best masked subtoken F1 on the validation split, among
  the epoch ends and the validation run at a time cap.
* **Time limits:** Kaggle stops a GPU session at 12 hours, and the weekly GPU quota is about 30 hours.
  Training is capped at **540 min per session** (`time_cap_minutes`). That leaves about 3 hours for
  installs, the model download, per-epoch validation, the test evaluation and zipping. A session that stops
  at the time cap skips the test evaluation (`SNR_EVAL_AT_CAP=1` turns it back on); the session that
  finishes training runs it.
* **Resumable:** a checkpoint (adapter + optimiser + RNG + data position) is written every
  `checkpoint_every` optimiser steps (100 on MVP, 500 on the large corpus), at each epoch end and at the
  time cap, under `/kaggle/working/repo/models/<config>/checkpoint`.
  `/kaggle/working` becomes the version's output. If a session stops at the time cap, the next version
  continues from that output (see step 6). The training code counts minutes across resumes, so the
  notebook adds the earlier sessions' minutes to the cap; each session gets its own 540 minutes.
* **Code:** with a `GITHUB_TOKEN` secret, the notebook clones the `main` branch, so merged code changes are
  used automatically. Without the secret, it unpacks the code bundled in the dataset zip
  (`git archive HEAD` at packaging time). The cell output says which source was used.
* **Dependencies:** the notebook keeps Kaggle's preinstalled torch. It installs the versions of the
  training libraries that `pyproject.toml` pins (transformers, peft, bitsandbytes, accelerate, ...),
  reading them from the checked-out code. If the preinstalled torch cannot import them, it installs the
  pinned torch.

## Steps

### 1. Package the dataset (on your machine)

```bash
make package-kaggle                                   # MVP dataset (data/mvp/dataset)
# data built in another checkout:      make package-kaggle KAGGLE_DATA_ROOT=~/stripped-name-recovery
# the large corpus, once it is built:  make package-kaggle KAGGLE_CONFIG=configs/large.yaml
```

This prints the zip's path, size and sha256, and writes them to `results/agent-d/package_<config>.json`.
The zip holds `dataset/{train,val,test,test_masked}.jsonl`, the split file, the code bundle and
`snr_manifest.json` (a sha256 for every file). The notebook checks those checksums before training.
Commit your code first, because the bundle is `git archive HEAD`. The report sets `code_dirty: true`
if tracked files had uncommitted changes.

### 2. Upload it as a private Kaggle dataset

kaggle.com -> **Datasets** -> **New Dataset** -> drag in `snr-dataset-mvp.zip` -> title `snr-dataset-mvp`
-> visibility **Private** -> **Create**. The URL slug (`kaggle.com/datasets/<you>/snr-dataset-mvp`) is
`DATASET_NAME`. Kaggle normally unpacks the zip, and the notebook also accepts it unpacked or still zipped.

(CLI alternative: put the zip in a folder with a `dataset-metadata.json` holding
`{"title": "snr-dataset-mvp", "id": "<you>/snr-dataset-mvp", "licenses": [{"name": "other"}]}` and run
`kaggle datasets create -p <folder>`; new datasets are private by default.)

### 3. (Recommended) GitHub token secret

The repository is private. Create a fine-grained GitHub token with **read-only Contents** access to
`stripped-binary-name-recovery`. In the notebook: **Add-ons -> Secrets -> Add a new secret**, label
`GITHUB_TOKEN`, then tick it for this notebook. Without it, the code bundled in the dataset is used.

### 4. Import the notebook and set it up

kaggle.com -> **Code** -> **New Notebook** -> **File -> Import Notebook** -> `notebooks/train_kaggle.ipynb`.
Then in the right-hand panel:

* **Session options -> Accelerator: GPU T4 x2.** Kaggle offers T4s in pairs; the code uses one.
* **Session options -> Internet: On.** This needs a phone-verified Kaggle account.
* **Input -> Add Input -> Your Datasets -> snr-dataset-mvp**.
* If your dataset slug is not `snr-dataset-mvp`, edit `DATASET_NAME` in the first code cell. That is the only edit.

### 5. Run

**Save Version -> Save & Run All (Commit) -> Save.** A commit run continues in the background with the
browser closed, for up to 12 hours, and keeps `/kaggle/working` as the version's output. An interactive
session would also count against the quota while idle. The log shows, in order: dataset checksums, the
code source, package versions, the GPU (expect `Tesla T4`, capability `[7, 5]`, "fp16"), training
progress every 20 steps, per-epoch validation, then raw/masked test F1 and the zip.

### 6. If training stopped at the time cap

The train cell then prints `*** Training stopped at the session time cap`. The evaluated adapter is the
best epoch so far. To continue: **Edit** the notebook -> **Add Input -> Your Work / Notebook Output Files**
-> pick the version that just finished -> **Save & Run All** again. The notebook finds
`models/<config>/checkpoint/state.pt` in that output, copies it and the best-epoch adapter back in, and
continues from the saved step. `train.json` lists every resume in `resumed_from_steps`.
The checkpoint is about 3x the adapter size and stays in the version's output; it is not in the download zip.

### 7. Download

Open the finished version -> **Output** -> download `snr_kaggle_1p5b_results.zip`. It contains:

```
models/kaggle_1p5b/adapter/            best-epoch LoRA adapter (adapter_config.json, adapter_model.safetensors)
results/kaggle_1p5b/train.json         steps, stop reason, epoch history, selected epoch, peak VRAM, minutes
results/kaggle_1p5b/train_curve.json   per-step loss and LR
results/kaggle_1p5b/eval.json          raw + masked test metrics (overall, per compiler x opt level, 95% CIs),
                                       paired bootstrap vs results/mvp
results/kaggle_1p5b/predictions_{raw,masked}.jsonl
results/kaggle_1p5b/kaggle_run_info.json  GPU, package versions, code commit, dataset checksums
results/kaggle_1p5b/kaggle_logs/       pip/train/eval logs
configs/kaggle_1p5b.yaml, configs/_session_kaggle_1p5b.yaml   config used (+ the per-session time cap)
```

## Bringing the adapter back into the repo

From the repository root (the one that has `data/mvp/dataset`):

```bash
unzip -n data/kaggle_upload/snr_kaggle_1p5b_results.zip -d .   # -n: never overwrite tracked configs; put the
                                                              # zip there via \\wsl.localhost (A2, A5)
rm configs/_session_kaggle_1p5b.yaml                          # per-session copy, not needed locally

# 1. check the downloaded numbers without a GPU: recomputes every metric (and the paired bootstrap
#    vs results/mvp) from the stored predictions; fails if anything differs from eval.json
.venv/bin/python -m namerec.cli rescore --config configs/kaggle_1p5b.yaml

# 2. optional: re-run evaluation locally (the 1.5B 4-bit model fits the 6 GB laptop GPU for inference)
make eval CONFIG=configs/kaggle_1p5b.yaml

# 3. the Ghidra plugin test uses the same adapter path (models/kaggle_1p5b/adapter)
make plugin-test CONFIG=configs/kaggle_1p5b.yaml
```

`make report` renders every `results/<config>/` into docs/RESULTS.md and FINAL_REPORT.md, so the 1.5B
numbers appear there once `results/kaggle_1p5b/` is in the repo.

**GGUF export:** the adapter is a standard PEFT LoRA on `Qwen/Qwen2.5-Coder-1.5B-Instruct`. Use the GGUF
export target from the GGUF/CPU work (branch `feat/gguf-cpu`, after integration) with
`CONFIG=configs/kaggle_1p5b.yaml`. It reads the adapter from `models/kaggle_1p5b/adapter`, merges it
into the base model and converts. Note the base model is the 1.5B, not the 0.5B used by the MVP configs.

`models/` and `*.safetensors` are gitignored. Commit `results/kaggle_1p5b/*.json` (and the predictions,
as with `results/mvp`), not the adapter.

## Large corpus

See "1.5B on the large corpus" at the top: the notebook reads `data_name: large` from the dataset manifest
and selects `configs/kaggle_1p5b_large.yaml` itself. Its test set differs from MVP's, so its config has no
`compare_to`; the comparison with `large_full` is `make compare-1p5b`.

## Local dry run

`make kaggle-dryrun` executes the notebook on CPU (one thread, cached 0.5B model, no pip, no network)
with the smoke dataset and `configs/kaggle_smoke.yaml`, in two sessions:

1. code from the dataset's bundle, training stopped at step 2
2. code from a `git clone` of the current branch, with session 1's output attached as an input

Session 2 must resume at step 2 and finish at step 3. Results go to `results/agent-d/dryrun.json`. It
tests the committed HEAD, so commit first.
