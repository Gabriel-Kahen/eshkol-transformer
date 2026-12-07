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

scratch="$(mktemp -d "${TMPDIR:-/tmp}/pa4-wider-mod5-o2.XXXXXX")"
trap 'rm -rf -- "${scratch}"' EXIT

flags=(
  -std=c11 -Wall -Wextra -Werror -Wpedantic
  -ffp-contract=off -fexcess-precision=standard -frounding-math
  -fno-fast-math -fno-lto -fstack-protector-all
  -I include -I native
)
sources=(
  tests/pa4/test_pa4_wider_mod5_o2.c
  native/kernel_abi.c
  native/f32_tensor.c
  native/o2_optimizer.c
  native/mod5_primitives_provider.c
  native/pa4_wider_attention_provider.c
)
link_flags=(
  -Wl,--wrap=et_f32_gradient_plan_prepare_v1
  -Wl,--wrap=et_o2_optimizer_step_v1
  -lm
)

"${cc}" "${flags[@]}" -O2 "${sources[@]}" "${link_flags[@]}" \
  -o "${scratch}/pa4_wider_mod5_o2"

"${scratch}/pa4_wider_mod5_o2" >"${scratch}/run1.out" 2>"${scratch}/run1.err"
test ! -s "${scratch}/run1.err"

"${scratch}/pa4_wider_mod5_o2" >"${scratch}/run2.out" 2>"${scratch}/run2.err"
test ! -s "${scratch}/run2.err"
cmp -s "${scratch}/run1.out" "${scratch}/run2.out"

"${cc}" "${flags[@]}" -O1 -g -fno-omit-frame-pointer \
  -fsanitize=address,undefined -fno-sanitize-recover=all \
  "${sources[@]}" "${link_flags[@]}" \
  -o "${scratch}/pa4_wider_mod5_o2_san"

ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "${scratch}/pa4_wider_mod5_o2_san" >"${scratch}/san.out" 2>"${scratch}/san.err"
test ! -s "${scratch}/san.err"
cmp -s "${scratch}/run1.out" "${scratch}/san.out"

grep -q '^PA4-WIDER-MOD5-O2-PASS: ' "${scratch}/run1.out"
cat "${scratch}/run1.out"
