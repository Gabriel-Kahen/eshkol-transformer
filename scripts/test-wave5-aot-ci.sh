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
export PYTHONDONTWRITEBYTECODE=1

gates=(
  scripts/test-t2-trainer.sh
  scripts/test-data4-pipeline.sh
  scripts/test-beam-search.sh
  scripts/test-constrained-decode.sh
  scripts/test-paged-kv.sh
  scripts/test-spec-decode.sh
)

passed=0
total="${#gates[@]}"
for gate in "${gates[@]}"; do
  index=$((passed + 1))
  printf '=== Wave 5 Eshkol-AOT [%d/%d]: %s ===\n' "${index}" "${total}" "${gate}"
  /usr/bin/bash "${root}/${gate}"
  passed=$((passed + 1))
done

printf 'WAVE5-AOT-CI-PASS: gates=%d\n' "${passed}"
