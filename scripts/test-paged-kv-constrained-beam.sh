#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"

scratch="$(mktemp -d)"
trap 'rm -rf -- "${scratch}"' EXIT
export LC_ALL=C

if [[ -n "${CC:-}" ]]; then
  cc="${CC}"
elif command -v clang-21 >/dev/null 2>&1; then
  cc="clang-21"
elif command -v clang >/dev/null 2>&1; then
  cc="clang"
else
  cc="cc"
fi

common=(
  -std=c11
  -Wall
  -Wextra
  -Werror
  -Wpedantic
  -ffp-contract=off
  -fexcess-precision=standard
  -fno-fast-math
  -fno-lto
  -I include
)

sources=(
  tests/beam_cd/test_paged_kv_constrained_beam.c
  native/paged_kv.c
  native/beam_search.c
  native/constrained_decode.c
  native/constrained_beam.c
  native/t2_bpe_trainer.c
  native/mod5_primitives_provider.c
  native/kernel_abi.c
)

"${cc}" "${common[@]}" -O2 "${sources[@]}" -lm -o "${scratch}/witness"
"${scratch}/witness" >"${scratch}/normal.out" 2>"${scratch}/normal.err"
"${scratch}/witness" >"${scratch}/repeat.out" 2>"${scratch}/repeat.err"

"${cc}" "${common[@]}" -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer -fno-sanitize-recover=all \
  "${sources[@]}" -lm -o "${scratch}/witness-san"
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "${scratch}/witness-san" >"${scratch}/san.out" 2>"${scratch}/san.err"

for err_file in "${scratch}/normal.err" "${scratch}/repeat.err" "${scratch}/san.err"; do
  if [[ -s "${err_file}" ]]; then
    cat "${err_file}" >&2
    exit 1
  fi
done

cmp "${scratch}/normal.out" "${scratch}/repeat.out"
cmp "${scratch}/normal.out" "${scratch}/san.out"

case "$(cat "${scratch}/normal.out")" in
  PAGED-KV-CONSTRAINED-BEAM-PASS:*) ;;
  *)
    printf 'unexpected witness output:\n' >&2
    cat "${scratch}/normal.out" >&2
    exit 1
    ;;
esac

cat "${scratch}/normal.out"
