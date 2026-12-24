# Agent B: GGUF export + llama.cpp CPU serving. Settings in configs/export.yaml.
#   make cpu-deps          install llama-cpp-python (CPU build, pinned) into the venv
#   make gguf              merge LoRA -> fp16 -> F16/Q8_0/Q4_K_M GGUF   (GGUF_ADAPTER=dir GGUF_TAG=name to export another adapter)
#   make serve-cpu         FastAPI server on the llama.cpp backend      (GGUF_PORT=8000 GGUF_THREADS=4)
#   make download-model    fetch the published GGUF instead of training and exporting (HF_REPO=user/name, MODEL_FORCE=1)
#   make bench-cpu         CPU speed benchmark -> results/agent-b/cpu_bench.json
#   make gguf-parity       task 3: transformers+adapter vs merged fp16 vs GGUFs on 50 test functions
#   make gguf-eval         task 4: Q8_0 / Q4_K_M on the full raw + masked test sets
#   make gguf-plugin-test  task 6: headless Ghidra plugin test against the llama.cpp backend (PLUGIN_PROJECT=qrcodegen: another test project)
#   GGUF_QUANTS=Q8_0 restricts gguf / gguf-eval / bench-cpu / gguf-plugin-test to one quant
GGUF_CONFIG  ?= configs/export.yaml
GGUF_ADAPTER ?=
GGUF_TAG     ?=
GGUF_QUANTS  ?=
GGUF_PORT    ?= 8000
GGUF_THREADS ?= 4
GGUF_CPU_ENV := CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$(GGUF_THREADS) MKL_NUM_THREADS=$(GGUF_THREADS)
GGUF_ARGS    := --export-config $(GGUF_CONFIG) $(if $(GGUF_ADAPTER),--adapter $(GGUF_ADAPTER)) $(if $(GGUF_TAG),--tag $(GGUF_TAG))
GGUF_TAGARG  := --export-config $(GGUF_CONFIG) $(if $(GGUF_TAG),--tag $(GGUF_TAG))
GGUF_QARG    := $(if $(GGUF_QUANTS),--quants $(GGUF_QUANTS))
HF_REPO      ?=
MODEL_FORCE  ?=
LLAMA_CPP_PYTHON ?= llama-cpp-python==0.3.38

.PHONY: cpu-deps llama-cpp gguf download-model serve-cpu bench-cpu gguf-parity gguf-eval gguf-plugin-test

cpu-deps: $(VENV)/.installed
	@$(PY) -c "import llama_cpp" 2>/dev/null || \
	  CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF" CMAKE_BUILD_PARALLEL_LEVEL=$(GGUF_THREADS) \
	  $(PY) -m pip install -q "$(LLAMA_CPP_PYTHON)"

llama-cpp: $(VENV)/.installed
	$(GGUF_CPU_ENV) PY=$(PY) bash scripts/export_gguf.sh --export-config $(GGUF_CONFIG) --build-only

gguf: $(VENV)/.installed
	@$(PY) -c "import sentencepiece" 2>/dev/null || $(PY) -m pip install -q "sentencepiece==0.2.3"
	$(GGUF_CPU_ENV) PY=$(PY) bash scripts/export_gguf.sh $(GGUF_ARGS) $(GGUF_QARG)

download-model: $(VENV)/.installed
	$(PY) scripts/download_model.py $(GGUF_TAGARG) $(if $(HF_REPO),--repo $(HF_REPO)) $(if $(MODEL_FORCE),--force)

serve-cpu: cpu-deps
	$(GGUF_CPU_ENV) $(PY) -m server.app $(GGUF_TAGARG) --port $(GGUF_PORT) --threads $(GGUF_THREADS)

bench-cpu: cpu-deps
	$(GGUF_CPU_ENV) $(PY) scripts/bench_cpu.py $(GGUF_TAGARG) $(GGUF_QARG)

gguf-parity: cpu-deps
	$(GGUF_CPU_ENV) $(PY) -m namerec.export.parity $(GGUF_ARGS) --threads $(GGUF_THREADS)

gguf-eval: cpu-deps
	$(GGUF_CPU_ENV) $(PY) -m namerec.export.evaluate_gguf $(GGUF_TAGARG) $(GGUF_QARG) --threads $(GGUF_THREADS)

gguf-plugin-test: cpu-deps
	$(GGUF_CPU_ENV) $(PY) -m namerec.export.plugin_cpu $(GGUF_TAGARG) $(or $(GGUF_QARG),--quants Q8_0 Q4_K_M) $(if $(PLUGIN_PROJECT),--project $(PLUGIN_PROJECT)) --threads $(GGUF_THREADS)
