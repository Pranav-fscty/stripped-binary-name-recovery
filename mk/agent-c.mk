# Agent C: large corpus (configs/large.yaml, catalog configs/projects_large.yaml).
# CPU only. Build/Ghidra workers = min(max(2, nproc - 8), MemAvailable GB / 2.5), at least 1,
# re-measured before every stage (the variable is expanded each time it is used).
# Outputs: data_large/, builds_large/ (gitignored), results/agent-c/, splits/large/.
LARGE_CONFIG ?= configs/large.yaml
MVP_TEST ?= $(firstword $(wildcard data/mvp/dataset/test.jsonl ../stripped-name-recovery/data/mvp/dataset/test.jsonl))
LARGE_WORKERS = $(shell python3 -c "import os; n = os.cpu_count() or 2; a = int(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0]) / 1e6; print(max(1, min(max(2, n - 8), int(a / 2.5))))")
LARGE_ENV = CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

.PHONY: data-large validate-large baselines-large probe-large

# Re-run the candidate probe (pins commits, checks licences and builds); rewrites configs/projects_large.yaml
probe-large: setup
	$(LARGE_ENV) $(PY) notes/agent-c/probe_catalog.py --workers $(LARGE_WORKERS)

data-large: setup
	$(LARGE_ENV) $(RUN) corpus --config $(LARGE_CONFIG)
	$(LARGE_ENV) NAMEREC_BUILD_WORKERS=$(LARGE_WORKERS) $(RUN) build --config $(LARGE_CONFIG)
	$(LARGE_ENV) NAMEREC_DECOMPILE_WORKERS=$(LARGE_WORKERS) $(RUN) decompile --config $(LARGE_CONFIG)
	$(LARGE_ENV) $(RUN) dataset --config $(LARGE_CONFIG)
	$(MAKE) validate-large

validate-large: setup
	$(LARGE_ENV) $(PY) scripts/validate_dataset.py --config $(LARGE_CONFIG) $(if $(MVP_TEST),--reference-test $(MVP_TEST))

# Cheap baselines only (most-frequent name, BM25 nearest neighbour); no model is loaded.
define CHEAP_BASELINES_PY
import sys, time
sys.path.insert(0, "src")
from namerec.baselines import bm25_predict, most_frequent_name
from namerec.config import Paths, load_config, read_jsonl, write_json
from namerec.metrics import score
cfg = load_config(sys.argv[1])
paths = Paths(cfg)
t0 = time.time()
train = read_jsonl(paths.dataset / "train.jsonl")
tests = {"raw": read_jsonl(paths.dataset / "test.jsonl"), "masked": read_jsonl(paths.dataset / "test_masked.jsonl")}
mf = most_frequent_name(train)
out = {"config": cfg["name"], "n_train": len(train), "n_test": len(tests["raw"])}
out["most_frequent"] = {k: score(v, [mf] * len(v)) for k, v in tests.items()}
out["most_frequent"]["name"] = "_".join(mf)
out["bm25"] = {k: score(v, bm25_predict(train, v)) for k, v in tests.items()}
ref = sys.argv[2] if len(sys.argv) > 2 else ""
if ref:  # same baselines restricted to the earlier (MVP) test functions, for comparison with MVP numbers
    ids = {r["id"] for r in read_jsonl(ref)}
    sub = {k: [r for r in v if r["id"] in ids] for k, v in tests.items()}
    out["reference_test_subset"] = {"path": ref, "most_frequent": {k: score(v, [mf] * len(v)) for k, v in sub.items()},
                                    "bm25": {k: score(v, bm25_predict(train, v)) for k, v in sub.items()}}
out["seconds"] = round(time.time() - t0, 1)
write_json(paths.results / "baselines.json", out)
print("[baselines-large]", {k: out[k]["raw"]["overall"] for k in ("most_frequent", "bm25")})
endef
export CHEAP_BASELINES_PY

baselines-large: setup
	$(LARGE_ENV) $(PY) -c "$$CHEAP_BASELINES_PY" $(LARGE_CONFIG) $(MVP_TEST)
