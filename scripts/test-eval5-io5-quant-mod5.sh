#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"

if [[ -n "${CC:-}" ]]; then
  cc="${CC}"
elif command -v clang-21 >/dev/null 2>&1; then
  cc="clang-21"
elif command -v clang >/dev/null 2>&1; then
  cc="clang"
else
  cc="cc"
fi

export LC_ALL=C

scratch="$(mktemp -d)"
trap 'rm -rf -- "${scratch}"' EXIT

base_flags=(
  -std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
  -fexcess-precision=standard -fno-fast-math -frounding-math -fno-lto -Iinclude
)
witness_flags=("${base_flags[@]}" -Wconversion -Wsign-conversion -Wshadow)

native_sources=(
  native/kernel_abi.c
  native/mod5_primitives_provider.c
  native/io5_quant_codec.c
  native/eval5_benchmark.c
)

norm_objs=()
san_objs=()
for src in "${native_sources[@]}"; do
  base="$(basename "${src}" .c)"
  "${cc}" "${base_flags[@]}" -O2 -c "${src}" -o "${scratch}/${base}.o"
  "${cc}" "${base_flags[@]}" -O1 -g -fsanitize=address,undefined \
    -fno-omit-frame-pointer -c "${src}" -o "${scratch}/${base}.san.o"
  norm_objs+=("${scratch}/${base}.o")
  san_objs+=("${scratch}/${base}.san.o")
done

"${cc}" "${witness_flags[@]}" -O2 -c tests/eval5/test_eval5_io5_quant_mod5.c \
  -o "${scratch}/witness.o"
"${cc}" "${witness_flags[@]}" -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer -c tests/eval5/test_eval5_io5_quant_mod5.c \
  -o "${scratch}/witness.san.o"

"${cc}" "${base_flags[@]}" -O2 "${scratch}/witness.o" "${norm_objs[@]}" \
  -lm -o "${scratch}/witness"
"${cc}" "${base_flags[@]}" -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer "${scratch}/witness.san.o" "${san_objs[@]}" \
  -lm -o "${scratch}/witness.san"

mkdir -p -- "${scratch}/normal" "${scratch}/repeat" "${scratch}/sanitize"

run_checked() {
  local label="$1"
  local out_file="$2"
  local err_file="$3"
  shift 3
  if ! "$@" >"${out_file}" 2>"${err_file}"; then
    cat "${err_file}" >&2 || true
    printf 'FAIL: %s run exited non-zero\n' "${label}" >&2
    exit 1
  fi
  if [[ -s "${err_file}" ]]; then
    cat "${err_file}" >&2
    printf 'FAIL: non-empty stderr on %s run\n' "${label}" >&2
    exit 1
  fi
}

run_checked normal "${scratch}/normal.out" "${scratch}/normal.err" \
  "${scratch}/witness" "${scratch}/normal"
run_checked repeat "${scratch}/repeat.out" "${scratch}/repeat.err" \
  "${scratch}/witness" "${scratch}/repeat"
run_checked sanitize "${scratch}/sanitize.out" "${scratch}/sanitize.err" \
  env ASAN_OPTIONS="detect_leaks=1:abort_on_error=1:halt_on_error=1" \
  UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
  "${scratch}/witness.san" "${scratch}/sanitize"

cmp "${scratch}/normal.out" "${scratch}/repeat.out"
cmp "${scratch}/normal.out" "${scratch}/sanitize.out"

for variant in F32 F16 BF16 Q8_0; do
  for mode in raw norm; do
    file="mod5_${variant}_${mode}.manifest"
    cmp "${scratch}/normal/${file}" "${scratch}/repeat/${file}"
    cmp "${scratch}/normal/${file}" "${scratch}/sanitize/${file}"
  done
done

cat "${scratch}/normal.out"
printf 'EVAL5-IO5-QUANT-MOD5-PARITY: normal/repeat/ASan+UBSan+LSan stdout+8-manifests byte-identical, stderr empty\n'
