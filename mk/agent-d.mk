# Agent D: Kaggle T4 run of the 1.5B model (docs/KAGGLE.md).
#   make package-kaggle                                   MVP dataset -> data/kaggle_upload/snr-dataset-mvp.zip
#   make package-kaggle KAGGLE_CONFIG=configs/large.yaml  large corpus (after it is built)
#   make package-kaggle KAGGLE_DATA_ROOT=~/stripped-name-recovery   data built in another checkout
#   make package-adapter ADAPTER_TAG=large_full           adapter -> data/kaggle_upload/snr-adapter-large-full.zip
#                                                         (eval-only Kaggle run, configs/kaggle_large_full_t4.yaml)
#   make kaggle-dryrun                                    execute the notebook on CPU (smoke data, 3 sessions, <= 25 min)
KAGGLE_CONFIG    ?= configs/mvp.yaml
KAGGLE_DATA_ROOT ?= $(CURDIR)
KAGGLE_REPORT    ?= results/agent-d/package_$(notdir $(basename $(KAGGLE_CONFIG))).json
ADAPTER_TAG      ?= large_full

.PHONY: package-kaggle package-adapter kaggle-dryrun

package-kaggle: setup
	$(PY) scripts/package_kaggle.py --config $(KAGGLE_CONFIG) --root $(KAGGLE_DATA_ROOT) --report $(KAGGLE_REPORT)

package-adapter: setup
	$(PY) scripts/package_adapter.py --tag $(ADAPTER_TAG)

kaggle-dryrun: setup
	$(PY) -m pip install -q nbclient==0.10.2 nbformat==5.11.1 ipykernel==7.4.0
	CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
	$(PY) scripts/kaggle_dryrun.py --data-root $(KAGGLE_DATA_ROOT) --minutes 25
