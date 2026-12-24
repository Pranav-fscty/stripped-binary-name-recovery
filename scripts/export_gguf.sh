#!/usr/bin/env bash
# GGUF export: build llama.cpp at the tag pinned in configs/export.yaml (if needed), then
# merge LoRA -> fp16 HF model -> F16 GGUF -> Q8_0 / Q4_K_M (python -m namerec.export.gguf).
# Usage: scripts/export_gguf.sh [--export-config configs/export.yaml] [--adapter DIR] [--tag NAME]
#        scripts/export_gguf.sh --build-only
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
CFG=configs/export.yaml
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  [[ "${ARGS[$i]}" == "--export-config" ]] && CFG="${ARGS[$((i + 1))]}"
done
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}

read -r REPO TAG DIR JOBS < <("$PY" - "$CFG" <<'PYEOF'
import os, sys, yaml
c = yaml.safe_load(open(sys.argv[1]))["llama_cpp"]
print(c["repo"], c["tag"], os.path.expanduser(c["dir"]), c.get("build_jobs", 4))
PYEOF
)

if [[ ! -d "$DIR/.git" ]]; then
  git clone --depth 1 --branch "$TAG" "$REPO" "$DIR"
fi
HAVE=$(git -C "$DIR" describe --tags --exact-match 2>/dev/null || echo none)
if [[ "$HAVE" != "$TAG" ]]; then
  echo "llama.cpp in $DIR is at '$HAVE', config pins '$TAG'" >&2
  git -C "$DIR" fetch --depth 1 origin tag "$TAG"
  git -C "$DIR" checkout -q "$TAG"
  rm -rf "$DIR/build"
fi
if [[ ! -x "$DIR/build/bin/llama-quantize" ]]; then
  cmake -S "$DIR" -B "$DIR/build" -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$DIR/build" -j"$JOBS" --target llama-quantize
fi
[[ " $* " == *" --build-only "* ]] && exit 0
exec "$PY" -m namerec.export.gguf "$@"
