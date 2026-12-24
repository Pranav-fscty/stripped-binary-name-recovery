# Large-corpus run (configs/large_full.yaml).
#   make train CONFIG=configs/large_full.yaml   train (resumes from models/large_full/checkpoint)
#   make eval-large       best adapter on the MVP test set and the large test set, MVP full run on the large
#                         test set, then results/large_full/large_vs_mvp.json
#   make compare-large    only the comparison, from stored predictions
#   make gguf-threshold   tune the plugin's rename threshold on the large val split (llama.cpp backend)
#   make eval-dropout     string-dropout adapter on the large test set, then results/large_dropout/dropout_vs_full.json
#   make sae-copy         preliminary SAE study of copying on large_full (+ large_dropout), local GPU
#   make compare-1p5b     Kaggle 1.5B run next to large_full on unseen projects, rule DECISIONS #84
#                         (after `make eval CONFIG=configs/kaggle_1p5b_large.yaml`; docs/KAGGLE.md)
#   make copy-mech        preliminary copy-mechanism study on large_full (patching, copy heads), local GPU;
#                         STEP=locate|heads|ablate|sae|control|all
#   make compare-1p5b-t4  the same with both models evaluated on a Kaggle T4 (same-hardware check, DECISIONS #93)
LARGE_ADAPTER ?= $(CURDIR)/models/large_full/adapter
MVP_ADAPTER   ?= $(CURDIR)/models/mvp_full/adapter
LARGE_OUT     ?= results/large_full
VAL_CONFIG    ?= configs/large_full.yaml

.PHONY: eval-large compare-large gguf-threshold eval-dropout compare-dropout compare-1p5b compare-1p5b-t4 gguf-size-1p5b sae-copy copy-mech

eval-large: setup
	$(MAKE) eval-full ADAPTER=$(LARGE_ADAPTER) TAG=mvp_test EVAL_CONFIG=configs/mvp_full.yaml EVAL_OUT=$(LARGE_OUT)/eval_mvp_test.json COMPARE_TO=results/agent-a/full
	$(MAKE) eval-full ADAPTER=$(LARGE_ADAPTER) TAG=large_test EVAL_CONFIG=configs/large_full.yaml EVAL_OUT=$(LARGE_OUT)/eval_large_test.json
	$(MAKE) eval-full ADAPTER=$(MVP_ADAPTER) TAG=mvp_full_on_large_test EVAL_CONFIG=configs/large_full.yaml EVAL_OUT=$(LARGE_OUT)/eval_mvp_full_on_large_test.json
	$(MAKE) compare-large

compare-large: setup
	$(PY) scripts/compare_large.py

gguf-threshold: cpu-deps
	$(GGUF_CPU_ENV) $(PY) -m namerec.export.threshold $(GGUF_TAGARG) --val-config $(VAL_CONFIG) --threads $(GGUF_THREADS)

# String-dropout run (configs/large_dropout.yaml) next to large_full on unseen projects, rule DECISIONS #82.
eval-dropout: setup
	$(MAKE) eval-full ADAPTER=$(CURDIR)/models/large_dropout/adapter TAG=large_test EVAL_CONFIG=configs/large_dropout.yaml EVAL_OUT=results/large_dropout/eval_large_test.json
	$(MAKE) compare-dropout

compare-dropout: setup
	$(PY) scripts/compare_dropout.py

# Kaggle 1.5B run (configs/kaggle_1p5b_large.yaml): predictions in results/kaggle_1p5b_large/ from `make eval`.
compare-1p5b: setup
	$(PY) scripts/compare_dropout.py --new-name kaggle_1p5b_large --new-preds results/kaggle_1p5b_large \
	  --diff-key 1p5b_minus_full --min-masked-gain 0.03 --max-raw-drop 0.02 --rule-ref "DECISIONS #84" \
	  --out results/kaggle_1p5b_large/vs_large_full.json

# Same-hardware check: both models' Kaggle T4 predictions (results/kaggle_large_full_t4/ from the eval-only run,
# docs/KAGGLE.md), same subset, CIs and rule as compare-1p5b.
compare-1p5b-t4: setup
	$(PY) scripts/compare_dropout.py --new-name kaggle_1p5b_large --new-preds results/kaggle_1p5b_large/kaggle_t4 \
	  --full-preds results/kaggle_large_full_t4 \
	  --diff-key 1p5b_minus_full --min-masked-gain 0.03 --max-raw-drop 0.02 --rule-ref "DECISIONS #84 (same-hardware check, #93)" \
	  --out results/kaggle_1p5b_large/vs_large_full_t4_both.json

gguf-size-1p5b: setup
	$(PY) scripts/gguf_size_estimate.py

sae-copy: setup
	$(PY) scripts/sae_copy.py

STEP ?= all
copy-mech: setup
	$(PY) scripts/copy_mech.py --step $(STEP)
