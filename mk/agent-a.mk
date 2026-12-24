# Agent A (full training): evaluation of any adapter with bootstrap CIs, capped-run summary.
#   make eval-full ADAPTER=/abs/path/to/adapter TAG=full [COMPARE_TO=results/agent-a/capped] [MAX_SAMPLES=50]
#   make eval-full PREDICTIONS=results/mvp TAG=capped      # re-score stored predictions, no model
#   make capped-summary
ADAPTER     ?=
PREDICTIONS ?=
TAG         ?= adapter
EVAL_OUT    ?= results/agent-a/eval_$(TAG).json
COMPARE_TO  ?=
MAX_SAMPLES ?=
EVAL_CONFIG ?= configs/mvp.yaml
EVAL_THREADS ?= 4

.PHONY: eval-full capped-summary

eval-full: setup
	@test -n "$(ADAPTER)$(PREDICTIONS)" || { echo "set ADAPTER=<dir> or PREDICTIONS=<dir>"; exit 2; }
	OMP_NUM_THREADS=$(EVAL_THREADS) MKL_NUM_THREADS=$(EVAL_THREADS) $(PY) scripts/agent_a_eval_adapter.py \
	  $(if $(ADAPTER),--adapter $(ADAPTER),--from-predictions $(PREDICTIONS)) \
	  --config $(EVAL_CONFIG) --tag $(TAG) --out $(EVAL_OUT) --threads $(EVAL_THREADS) \
	  $(if $(COMPARE_TO),--compare-to $(COMPARE_TO)) $(if $(MAX_SAMPLES),--max-samples $(MAX_SAMPLES))

capped-summary: setup
	$(PY) scripts/agent_a_capped_summary.py

# After the full run (GPU free): VRAM replay of the capped config, evaluation of the best full-run
# adapter next to the capped run, combined into results/agent-a/full_vs_capped.json.
MAIN_CHECKOUT ?= /home/pranav/stripped-name-recovery
FULL_ADAPTER  ?= $(MAIN_CHECKOUT)/models/mvp_full/adapter
FULL_RUN_DIR  ?= $(MAIN_CHECKOUT)/results/mvp_full

.PHONY: capped-vram-replay full-vs-capped

capped-vram-replay: setup
	$(PY) scripts/agent_a_vram_replay.py --config configs/mvp.yaml --steps 40 --out results/agent-a/capped_vram_replay.json

full-vs-capped: setup
	$(MAKE) eval-full PREDICTIONS=results/mvp TAG=capped
	$(MAKE) eval-full ADAPTER=$(FULL_ADAPTER) TAG=full COMPARE_TO=results/agent-a/capped
	$(PY) scripts/agent_a_full_vs_capped.py --full-run-dir $(FULL_RUN_DIR) --full-adapter $(FULL_ADAPTER)
