#!/usr/bin/env bash
set -euo pipefail
fr_package=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fr_out=${1:?Usage: reproduce.sh NEW_OUTPUT_DIRECTORY [CASES_PER_COHORT]}
fr_count=${2:-100}
mkdir -p "$fr_out"
fr_out=$(cd "$fr_out" && pwd)
if compgen -G "$fr_out/*.json*" > /dev/null; then
  echo 'Refusing to overwrite existing evidence; choose a new output directory.' >&2
  exit 1
fi
fr_options=()
if [[ -n "${FLASK_OMPL_SOURCE:-}" && -n "${FLASK_OMPL_BUILD:-}" ]]; then
  fr_options+=( -DFLASK_RESIDUAL_OMPL=ON "-DFLASK_OMPL_SOURCE=$FLASK_OMPL_SOURCE" "-DFLASK_OMPL_BUILD=$FLASK_OMPL_BUILD" )
fi
cmake -S "$fr_package" -B "$fr_out/build" -DCMAKE_BUILD_TYPE=Release "${fr_options[@]}"
cmake --build "$fr_out/build" -j 1
ctest --test-dir "$fr_out/build" --output-on-failure | tee "$fr_out/tests.log"
"$fr_out/build/benchmark_residual" "$fr_count" "$fr_out/fixed-traces.jsonl" > "$fr_out/fixed.jsonl"
"$fr_out/build/benchmark_residual" "$fr_count" "$fr_out/multi-traces.jsonl" multi sampled > "$fr_out/multi.jsonl"
"$fr_out/build/benchmark_residual" "$fr_count" "$fr_out/fresh-traces.jsonl" multi sampled 20261229 > "$fr_out/fresh.jsonl"
"$fr_out/build/benchmark_affine" > "$fr_out/affine.jsonl"
fr_paths=${FR_HARD_PATHS:-$fr_package/tests/fixtures/hard_cart_all10.txt}
"$fr_out/build/benchmark_sampled" "$fr_paths" "$fr_out/hard-traces.jsonl" > "$fr_out/hard.jsonl"
"$fr_out/build/model_parity" > "$fr_out/parity.jsonl"
if [[ -x "$fr_out/build/benchmark_ompl" ]]; then
  "$fr_out/build/benchmark_ompl" "$fr_count" > "$fr_out/ompl.jsonl"
fi
if [[ "${FR_VALIDATE_PYTHON:-0}" == 1 ]]; then
  fr_python=${FR_PYTHON:-python3}
  "$fr_python" "$fr_package/tests/verify_models.py" --parity "$fr_out/parity.jsonl" --traces "$fr_out/multi-traces.jsonl" --out "$fr_out/python-validation.json"
  "$fr_python" "$fr_package/tests/verify_mujoco.py" --parity "$fr_out/parity.jsonl" --traces "$fr_out/multi-traces.jsonl" --out "$fr_out/mujoco-validation.json"
  "$fr_python" "$fr_package/tests/verify_mujoco.py" --parity "$fr_out/parity.jsonl" --traces "$fr_out/hard-traces.jsonl" --out "$fr_out/hard-mujoco-validation.json"
fi
