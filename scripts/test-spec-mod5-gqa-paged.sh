#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"

scratch="$(mktemp -d)"
trap 'rm -rf -- "${scratch}"' EXIT

if [[ -n "${CC:-}" ]]; then
  cc="${CC}"
elif command -v clang-21 >/dev/null 2>&1; then
  cc="clang-21"
elif command -v clang >/dev/null 2>&1; then
  cc="clang"
else
  cc="cc"
fi

common_flags=(
  -std=c11
  -Wall
  -Wextra
  -Werror
  -Wpedantic
  -ffp-contract=off
  -fexcess-precision=standard
  -fno-fast-math
  -fno-lto
  -fstack-protector-all
  -I include
)

sources=(
  tests/spec_live/test_spec_mod5_gqa_paged.c
  native/mod5_primitives_provider.c
  native/kernel_abi.c
  native/paged_kv.c
  native/spec_decode.c
  native/spec_paged_round.c
)

"${cc}" "${common_flags[@]}" -O2 "${sources[@]}" -lm -o "${scratch}/witness"
"${scratch}/witness" > "${scratch}/normal.out" 2> "${scratch}/normal.err"
if [[ -s "${scratch}/normal.err" ]]; then
  cat "${scratch}/normal.err" >&2
  exit 1
fi

"${scratch}/witness" > "${scratch}/repeat.out" 2> "${scratch}/repeat.err"
if [[ -s "${scratch}/repeat.err" ]]; then
  cat "${scratch}/repeat.err" >&2
  exit 1
fi
cmp "${scratch}/normal.out" "${scratch}/repeat.out"

"${cc}" "${common_flags[@]}" -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer "${sources[@]}" -lm -o "${scratch}/witness.san"
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "${scratch}/witness.san" > "${scratch}/san.out" 2> "${scratch}/san.err"
if [[ -s "${scratch}/san.err" ]]; then
  cat "${scratch}/san.err" >&2
  exit 1
fi
cmp "${scratch}/normal.out" "${scratch}/san.out"

cat "${scratch}/normal.out"
printf 'SPEC5-MOD5-GQA-PAGED-PASS: normal, repeat, and ASan+UBSan+LSan byte-identical with empty stderr\n'
