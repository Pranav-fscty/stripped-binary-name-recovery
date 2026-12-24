#!/usr/bin/env python3
"""CPU dry run of notebooks/train_kaggle.ipynb: proves it executes top to bottom, including a resume.

Packages the smoke dataset like `package-kaggle`, lays it out the way Kaggle mounts it, and executes the
notebook twice with nbclient on CPU (one thread, no pip installs, cached model, no network):

  session 1: code from the dataset's bundled `git archive HEAD`; training stopped at step 2
             (SNR_MAX_STEPS=2, standing in for the Kaggle time cap)
  session 2: code from a `git clone` of this repo's current branch; the output folder of session 1 is
             attached as an input, so the notebook must find its checkpoint and continue to step 3
  session 3: eval-only mode (configs/kaggle_smoke_eval_only.yaml): session 2's adapter packaged by
             scripts/package_adapter.py and attached as an input; no training, test evaluation only

Writes results/agent-d/dryrun.json. Everything it reports is read from the files the notebook wrote.
The code under test is the committed HEAD (both the bundle and the clone use it): commit first.

  python scripts/kaggle_dryrun.py --data-root ~/stripped-name-recovery --minutes 15
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from package_adapter import build as build_adapter  # noqa: E402
from package_kaggle import build  # noqa: E402

from namerec.config import load_config, read_json, write_json  # noqa: E402

DATASET = "snr-dataset-smoke"
NB = ROOT / "notebooks" / "train_kaggle.ipynb"


def execute(env: dict, timeout_s: float, out_nb: Path) -> tuple[bool, str, float]:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError

    nb = nbformat.read(NB, as_version=4)
    old = dict(os.environ)
    os.environ.update(env)  # the kernel inherits the driver's environment
    t0 = time.time()
    err = ""
    try:
        NotebookClient(nb, timeout=int(timeout_s), kernel_name="python3",
                       resources={"metadata": {"path": str(out_nb.parent)}}).execute()
        ok = True
    except (CellExecutionError, CellTimeoutError, RuntimeError) as e:
        ok, err = False, str(e)[-3000:]
    finally:
        os.environ.clear()
        os.environ.update(old)
        nbformat.write(nb, out_nb)
    return ok, err, round(time.time() - t0, 1)


def summarize(work: Path, ok: bool, err: str, seconds: float, name: str = "kaggle_smoke") -> dict:
    res = work / "repo" / "results" / name
    out = {"ok": ok, "seconds": seconds}
    if err:
        out["error_tail"] = err[-1500:]
    if (res / "train.json").exists():
        t = read_json(res / "train.json")
        out["train"] = {k: t.get(k) for k in ("steps", "planned_steps", "stopped_by", "resumed_from_steps",
                                              "epochs_completed", "device", "compute_dtype", "selected")}
    if (res / "eval.json").exists():
        e = read_json(res / "eval.json")
        out["eval"] = {k: {m: e[k]["overall"][m] for m in ("n", "f1", "exact_match")} for k in ("raw", "masked")}
    if (res / "kaggle_run_info.json").exists():
        ri = read_json(res / "kaggle_run_info.json")
        out["run_info"] = {k: ri.get(k) for k in ("code", "config", "resumed_from_step", "stopped_by",
                                                  "notebook_minutes", "eval_only", "adapter_source")}
    z = work / f"snr_{name}_results.zip"
    if z.exists():
        names = zipfile.ZipFile(z).namelist()
        out["results_zip"] = {"bytes": z.stat().st_size, "n_files": len(names),
                              "has_adapter": any(n.endswith("adapter/adapter_model.safetensors") for n in names),
                              "has_eval": any(n.endswith("/eval.json") for n in names)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=str(ROOT), help="checkout holding data/smoke/dataset")
    ap.add_argument("--workdir", default=str(ROOT / "data" / "kaggle_dryrun"), help="scratch (gitignored)")
    ap.add_argument("--minutes", type=float, default=15.0, help="total wall-clock budget for both sessions")
    ap.add_argument("--out", default=str(ROOT / "results" / "agent-d" / "dryrun.json"))
    args = ap.parse_args()
    t_start = time.time()
    budget = 60 * args.minutes

    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    work = Path(args.workdir)
    shutil.rmtree(work, ignore_errors=True)
    inp, w1, w2 = work / "input", work / "working1", work / "working2"

    # the dataset as Kaggle mounts it: an uploaded zip is unpacked into /kaggle/input/<slug>/
    zpath = work / f"{DATASET}.zip"
    pkg = build(load_config(ROOT / "configs" / "kaggle_smoke.yaml"), Path(args.data_root).resolve(), zpath, True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(inp / DATASET)

    base_env = {
        "SNR_DATASET_NAME": DATASET, "SNR_KAGGLE_INPUT": str(inp), "SNR_SKIP_PIP": "1", "SNR_ALLOW_CPU": "1",
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }
    report = {"notebook": str(NB.relative_to(ROOT)), "code_commit": commit, "branch": branch,
              "working_tree_dirty": bool(dirty), "budget_minutes": args.minutes,
              "package": {k: pkg[k] for k in ("zip_bytes", "zip_sha256", "n_records")}}

    # session 1: bundled code, stops at step 2
    w1.mkdir(parents=True)
    ok1, err1, s1 = execute({**base_env, "SNR_KAGGLE_WORKING": str(w1), "SNR_MAX_STEPS": "2"},
                            budget - (time.time() - t_start), work / "session1.ipynb")
    report["session1"] = summarize(w1, ok1, err1, s1)
    print("[dryrun] session 1:", json.dumps(report["session1"], indent=1), flush=True)

    # session 2: previous output attached as an input; code from a git clone of this branch
    ok2 = False
    left = budget - (time.time() - t_start)
    if ok1 and left > 60:
        shutil.copytree(w1, inp / "previous-version-output", symlinks=True)
        w2.mkdir(parents=True)
        ok2, err2, s2 = execute({**base_env, "SNR_KAGGLE_WORKING": str(w2),
                                 "SNR_REPO_URL": ROOT.as_uri(), "SNR_REPO_BRANCH": branch},
                                left, work / "session2.ipynb")
        report["session2"] = summarize(w2, ok2, err2, s2)
        print("[dryrun] session 2:", json.dumps(report["session2"], indent=1), flush=True)
    else:
        report["session2"] = {"ok": False, "skipped": "session 1 failed" if not ok1 else "no time left"}

    # session 3: eval-only mode; session 2's adapter packaged like `make package-adapter`, attached as an input
    ok3, w3 = False, work / "working3"
    left = budget - (time.time() - t_start)
    adapter2 = w2 / "repo" / "models" / "kaggle_smoke" / "adapter"
    if ok2 and adapter2.exists() and left > 60:
        azip = work / "snr-adapter-kaggle-smoke.zip"
        apkg = build_adapter("kaggle_smoke", adapter2, azip)
        with zipfile.ZipFile(azip) as zf:
            zf.extractall(inp / "snr-adapter-kaggle-smoke")
        shutil.rmtree(inp / "previous-version-output")   # session 3 must not see session 1's checkpoint
        w3.mkdir(parents=True)
        ok3, err3, s3 = execute({**base_env, "SNR_KAGGLE_WORKING": str(w3), "SNR_REPO_URL": ROOT.as_uri(),
                                 "SNR_REPO_BRANCH": branch, "SNR_CONFIG": "configs/kaggle_smoke_eval_only.yaml"},
                                left, work / "session3.ipynb")
        report["session3"] = summarize(w3, ok3, err3, s3, "kaggle_smoke_eval_only")
        report["session3"]["adapter_zip_sha256"] = apkg["zip_sha256"]
        copied = w3 / "repo" / "models" / "kaggle_smoke_eval_only" / "adapter" / "adapter_model.safetensors"
        report["session3"]["adapter_identical_to_session2"] = (
            copied.exists() and copied.read_bytes() == (adapter2 / "adapter_model.safetensors").read_bytes())
        print("[dryrun] session 3:", json.dumps(report["session3"], indent=1), flush=True)
    else:
        report["session3"] = {"ok": False, "skipped": "session 2 failed" if not ok2 else "no time left"}

    s1t, s2t = report["session1"].get("train", {}), report["session2"].get("train", {})
    report["checks"] = {
        "session1_executed": ok1,
        "session1_stopped_at_step_2": s1t.get("steps") == 2,
        "session1_used_bundled_code": "bundled" in report["session1"].get("run_info", {}).get("code", ""),
        "session2_executed": ok2,
        "session2_used_git_clone": "git clone" in report["session2"].get("run_info", {}).get("code", ""),
        "session2_resumed_from_step_2": s2t.get("resumed_from_steps") == [2],
        "session2_continued_to_step_3": s2t.get("steps") == 3,
        "results_zip_has_adapter_and_eval": all(report[s].get("results_zip", {}).get(k)
                                                for s in ("session1", "session2") for k in ("has_adapter", "has_eval")),
        "session3_eval_only_executed": ok3,
        "session3_skipped_training": report["session3"].get("run_info", {}).get("stopped_by") == "eval_only"
                                     and not report["session3"].get("train"),
        "session3_used_uploaded_adapter": bool(report["session3"].get("adapter_identical_to_session2")),
        "session3_zip_has_adapter_and_eval": all(report["session3"].get("results_zip", {}).get(k)
                                                 for k in ("has_adapter", "has_eval")),
        "within_budget": time.time() - t_start <= budget,
    }
    report["passed"] = all(report["checks"].values())
    report["total_seconds"] = round(time.time() - t_start, 1)
    write_json(Path(args.out), report)
    for k, v in report["checks"].items():
        print(f"[dryrun] {'PASS' if v else 'FAIL'} {k}")
    print(f"[dryrun] {'PASSED' if report['passed'] else 'FAILED'} in {report['total_seconds']} s -> {args.out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
