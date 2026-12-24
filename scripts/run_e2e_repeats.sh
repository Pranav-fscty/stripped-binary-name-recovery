#!/usr/bin/env bash
# Clone this repository fresh N times and run the whole pipeline in each clone, then compare runs.
#   scripts/run_e2e_repeats.sh            (3 runs of configs/smoke.yaml into /tmp)
# Nothing is deleted: each invocation uses new, timestamped directories.
set -euo pipefail
SRC="$(git rev-parse --show-toplevel)"
CONFIG="${CONFIG:-configs/smoke.yaml}"
N="${N:-3}"
BASE="${BASE:-/tmp/namerec_e2e_$(date +%Y%m%d_%H%M%S)}"
NAME="$(basename "${CONFIG}" .yaml)"
RUNS=()
for i in $(seq 1 "${N}"); do
  dir="${BASE}_run${i}"
  git clone -q "${SRC}" "${dir}"
  start=$(date +%s)
  if (cd "${dir}" && make e2e CONFIG="${CONFIG}") > "${dir}.log" 2>&1; then
    echo "run ${i}: PASS in $(( $(date +%s) - start )) s  (${dir}, commit $(git -C "${dir}" rev-parse --short HEAD))"
  else
    echo "run ${i}: FAIL (see ${dir}.log)"; tail -30 "${dir}.log"; exit 1
  fi
  grep -E "passed|E2E OK" "${dir}.log" | sed "s/^/    /"
  RUNS+=("${dir}")
done
"${SRC}/.venv/bin/python" "${SRC}/scripts/compare_runs.py" --config "${NAME}" \
  --out "${SRC}/results/${NAME}/e2e_runs.json" "${RUNS[@]}"
