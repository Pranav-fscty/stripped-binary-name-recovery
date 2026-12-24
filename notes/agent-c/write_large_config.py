#!/usr/bin/env python3
"""Write configs/large.yaml from configs/projects_large.yaml (every catalog project, MVP test projects pinned)."""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MAX_PROJECTS = 200  # task range is 150-200 projects
catalog = yaml.safe_load((ROOT / "configs" / "projects_large.yaml").read_text())["projects"]
exclude = set(sys.argv[1:])  # projects dropped after the probe (e.g. decompile failures), with reasons in notes
mvp_names = [p["name"] for p in yaml.safe_load((ROOT / "configs" / "projects.yaml").read_text())["projects"]]
probe = {r["name"]: r for r in json.loads((ROOT / "results" / "agent-c" / "catalog_probe.json").read_text())["candidates"]}
new = [p["name"] for p in catalog if p["name"] not in mvp_names and p["name"] not in exclude]
# every MVP catalog project; then the new projects with the most functions (more training data per project)
new.sort(key=lambda n: (-probe[n]["functions_gcc_O0"], n))
keep_new = set(new[:MAX_PROJECTS - len([n for n in mvp_names if n not in exclude])])
names = [p["name"] for p in catalog if p["name"] not in exclude and (p["name"] in mvp_names or p["name"] in keep_new)]
capped = [n for n in new if n not in keep_new]
(ROOT / "results" / "agent-c" / "catalog_selection.json").write_text(json.dumps({
    "max_projects": MAX_PROJECTS, "n_selected": len(names), "n_mvp_catalog": len(mvp_names),
    "excluded_after_probe": sorted(exclude), "capped_out_smallest": capped,
    "capped_out_functions": {n: probe[n]["functions_gcc_O0"] for n in capped}}, indent=2, sort_keys=True) + "\n")
mvp = (ROOT / "configs" / "mvp.yaml").read_text()
mvp_test = json.loads((ROOT / "splits" / "mvp.json").read_text())["test"]
tail = mvp[mvp.index("\nclean:"):]  # clean/split/model/train/eval/... sections, same as MVP
tail = tail.replace("split: {train: 0.70, val: 0.15, test: 0.15}",
                    "split:\n  train: 0.70\n  val: 0.15\n  test: 0.15\n"
                    f"  pin: {{test: [{', '.join(sorted(mvp_test))}]}}   # MVP test projects stay in test\n"
                    "  protect_test: true         # cross-split dedupe drops from train/val, never from test")
tail = tail.replace("label: mvp run (single 6 GB laptop GPU, time-capped)", "label: large corpus run")
text = f"""# Large corpus (Agent C): {len(names)} projects = the MVP catalog + probe-accepted candidates
# (configs/projects_large.yaml, notes/agent-c/probe_catalog.py). Same pipeline and cleaning as MVP.
# Outputs go to data_large/, builds_large/ (gitignored), results/agent-c/ and splits/large/.
# Run: make data-large validate-large baselines-large
name: large
catalog: projects_large.yaml
seed: 1234
write_sample: false
dirs: {{data: data_large, builds: builds_large, results: results/agent-c, split_file: splits/large/split.json}}
projects: [{', '.join(names)}]

build:
  compilers: [gcc, clang]
  opt_levels: [O0, O2]
  extra_opt_levels: []

decompile:
  workers: auto              # make data-large overrides this with min(max(2, nproc-8), free GB / 2.5)
  jvm_heap_gb: 1
  binary_timeout_s: 1800     # wall-clock limit per binary (whole Ghidra process is killed)
  timeout_s: 30              # per-function decompiler timeout; functions over it are dropped
{tail}"""
(ROOT / "configs" / "large.yaml").write_text(text)
print(f"configs/large.yaml: {len(names)} projects")
