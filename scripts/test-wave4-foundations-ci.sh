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
export MP4_ASAN_DETECT_LEAKS="${MP4_ASAN_DETECT_LEAKS:-1}"
export AC4_ASAN_DETECT_LEAKS="${AC4_ASAN_DETECT_LEAKS:-1}"
export AMD4_ASAN_DETECT_LEAKS="${AMD4_ASAN_DETECT_LEAKS:-1}"
export AMD4_TEST_LOADER_FIXTURES="${AMD4_TEST_LOADER_FIXTURES:-1}"

gates=(
  scripts/test-mp4.sh
  scripts/test-mp4-mod5.sh
  scripts/test-mp4-mod5-o2.sh
  scripts/test-ac4.sh
  scripts/test-ac4-o2-replay.sh
  scripts/test-ac4-mp4-o2.sh
  scripts/test-pa4.sh
  scripts/test-pa4-wider.sh
  scripts/test-pa4-wider-joint.sh
  scripts/test-pa4-wider-m3t.sh
  scripts/test-pa4-wider-m3t-o2.sh
  scripts/test-pa4-wider-mod5-o2.sh
  scripts/test-amd4.sh
)

passed=0
total="${#gates[@]}"
for gate in "${gates[@]}"; do
  index=$((passed + 1))
  printf '=== Wave 4 Foundations [%d/%d]: %s ===\n' "${index}" "${total}" "${gate}"
  /usr/bin/bash "${root}/${gate}"
  passed=$((passed + 1))
done

printf 'WAVE4-FOUNDATIONS-CI-PASS: gates=%d\n' "${passed}"
