#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 0 ]]; then
  printf 'usage: %s\n' "$0" >&2
  exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"

if [[ -z "${CC:-}" ]]; then
  if command -v clang-21 >/dev/null 2>&1; then
    CC=clang-21
  elif command -v clang >/dev/null 2>&1; then
    CC=clang
  else
    CC=cc
  fi
fi

if [[ -z "${CXX:-}" ]]; then
  if command -v clang++-21 >/dev/null 2>&1; then
    CXX=clang++-21
  elif command -v clang++ >/dev/null 2>&1; then
    CXX=clang++
  else
    CXX=c++
  fi
fi

command -v "${CC}" >/dev/null 2>&1 || {
  printf 'error: required C compiler not found: %s\n' "${CC}" >&2
  exit 1
}
command -v "${CXX}" >/dev/null 2>&1 || {
  printf 'error: required C++ compiler not found: %s\n' "${CXX}" >&2
  exit 1
}

export CC CXX
export MOD5_ASAN_DETECT_LEAKS="${MOD5_ASAN_DETECT_LEAKS:-1}"
export DIST5_ASAN_DETECT_LEAKS="${DIST5_ASAN_DETECT_LEAKS:-1}"
export EVAL5_ASAN_DETECT_LEAKS="${EVAL5_ASAN_DETECT_LEAKS:-1}"

gates=(
  scripts/test-mod5.sh
  scripts/test-mod5-o2-continuation.sh
  scripts/test-mod5-width16-storage-copy.sh
  scripts/test-dist5.sh
  scripts/test-dist5-mod5.sh
  scripts/test-dist5-weighted-sgd.sh
  scripts/test-dist5-weighted-o2.sh
  scripts/test-dist5-ac4-mp4-o2.sh
  scripts/test-eval5.sh
  scripts/test-eval5-g3c4-live-mc.sh
  scripts/test-eval5-io5-quant-mod5.sh
  scripts/test-io5-quant.sh
  scripts/test-io5-quant-mod5-o2-continue.sh
  scripts/test-data4-quality-t2-native.sh
  scripts/test-beam-cd-composition.sh
  scripts/test-constrained-beam.sh
  scripts/test-beam-cd-live-cpu.sh
  scripts/test-spec-paged-witness.sh
  scripts/test-spec-paged-round.sh
  scripts/test-spec-live-model.sh
  scripts/test-spec-mod5-gqa-paged.sh
  scripts/test-paged-kv-model-attention.sh
  scripts/test-paged-kv-mod5-gqa.sh
  scripts/test-paged-kv-constrained-beam.sh
)

passed=0
total="${#gates[@]}"
for gate in "${gates[@]}"; do
  index=$((passed + 1))
  printf '=== Wave 5 Pure-Native [%d/%d]: %s ===\n' "${index}" "${total}" "${gate}"
  /usr/bin/bash "${root}/${gate}"
  passed=$((passed + 1))
done

printf 'WAVE5-NATIVE-CI-PASS: gates=%d\n' "${passed}"
