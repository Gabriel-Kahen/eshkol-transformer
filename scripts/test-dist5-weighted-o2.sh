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

scratch="$(mktemp -d "${TMPDIR:-/tmp}/dist5-weighted-o2.XXXXXX")"
trap 'rm -rf -- "${scratch}"' EXIT

flags=(
  -std=c11
  -Wall
  -Wextra
  -Werror
  -Wpedantic
  -ffp-contract=off
  -fno-fast-math
  -fexcess-precision=standard
  -frounding-math
  -fno-lto
  -Iinclude
  -Inative
)
sources=(
  tests/dist5/test_dist5_weighted_o2.c
  native/mod5_primitives_provider.c
  native/kernel_abi.c
  native/dist5_collectives.c
  native/f32_tensor.c
  native/o2_optimizer.c
)
wrap=(
  -Wl,--wrap=et_f32_gradient_plan_prepare_v1
  -Wl,--wrap=et_f32_gradient_plan_commit_v1
  -Wl,--wrap=et_o2_optimizer_step_v1
)

"${cc}" "${flags[@]}" -O2 "${sources[@]}" "${wrap[@]}" -lm \
  -o "${scratch}/test-opt"
"${cc}" "${flags[@]}" -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer "${sources[@]}" "${wrap[@]}" -lm \
  -o "${scratch}/test-san"

TMPDIR="${scratch}" "${scratch}/test-opt" \
  >"${scratch}/normal.out" 2>"${scratch}/normal.err"
TMPDIR="${scratch}" "${scratch}/test-opt" \
  >"${scratch}/repeat.out" 2>"${scratch}/repeat.err"
TMPDIR="${scratch}" \
  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1:halt_on_error=1" \
  UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
  "${scratch}/test-san" \
  >"${scratch}/san.out" 2>"${scratch}/san.err"

for run in normal repeat san; do
  if [[ -s "${scratch}/${run}.err" ]]; then
    cat "${scratch}/${run}.err" >&2
    printf 'FAIL: non-empty stderr during %s run\n' "${run}" >&2
    exit 1
  fi
done

cmp "${scratch}/normal.out" "${scratch}/repeat.out"
cmp "${scratch}/normal.out" "${scratch}/san.out"

cat "${scratch}/normal.out"
printf 'DIST5-WEIGHTED-O2-PASS: W=3 ranks, 4 AdamW updates, 9 MOD5 GQA tensors, 18 moments, 4 pre-enrollment rejections (wraps=0), normal/repeat/ASan+UBSan+LSan bitwise parity\n'
