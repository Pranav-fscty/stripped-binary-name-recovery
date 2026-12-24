# Function-name recovery for stripped binaries. `make e2e CONFIG=configs/smoke.yaml` runs everything.
CONFIG ?= configs/smoke.yaml
PYTHON ?= python3
VENV   ?= .venv
PY     := $(VENV)/bin/python
RUN    := $(PY) -m namerec.cli

.PHONY: setup data baselines train eval plugin-test interp test report e2e clean

$(VENV)/.installed: pyproject.toml
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -e ".[dev]"
	touch $@

setup: $(VENV)/.installed
	bash scripts/install_ghidra.sh

data: setup
	$(RUN) corpus --config $(CONFIG)
	$(RUN) build --config $(CONFIG)
	$(RUN) decompile --config $(CONFIG)
	$(RUN) dataset --config $(CONFIG)
	$(PY) scripts/validate_dataset.py --config $(CONFIG)

baselines: setup
	$(RUN) baselines --config $(CONFIG)

train: setup
	$(RUN) train --config $(CONFIG)

eval: setup
	$(RUN) eval --config $(CONFIG)

plugin-test: setup
	$(RUN) plugin-test --config $(CONFIG)

interp: setup
	$(RUN) interp --config $(CONFIG)

test: setup
	$(PY) -m pytest -q tests

report: setup
	$(RUN) report --config $(CONFIG)

e2e: setup test data baselines train eval plugin-test interp report
	$(PY) scripts/validate_dataset.py --config $(CONFIG)
	$(PY) -m pytest -q tests
	@echo "E2E OK for $(CONFIG)"

clean:
	rm -rf data builds models activations .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

-include mk/*.mk
