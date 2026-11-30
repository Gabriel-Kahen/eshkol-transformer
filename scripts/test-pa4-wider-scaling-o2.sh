#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
cc="${CC:-clang}"

CC="${cc}" bash scripts/build-pa4-wider.sh
CC="${cc}" bash scripts/build-mod5.sh

out="${root}/build/pa4_wider"
mkdir -p "${out}"
scratch="$(mktemp -d "${out}/.scaling-o2.XXXXXX")"
trap 'rm -rf -- "${scratch}"' EXIT

flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
       -fno-fast-math -fexcess-precision=standard -frounding-math -fno-lto
       -I include -I native -DET_O2_TESTING -DET_F32_TENSOR_TESTING)
core_sources=(tests/pa4_wider/test_pa4_wider_scaling_o2.c
              native/kernel_abi.c native/f32_tensor.c native/o2_optimizer.c)

"${cc}" "${flags[@]}" -O2 "${core_sources[@]}" \
  "${out}/libeshkol_transformer_pa4_wider.a" \
  "${root}/build/mod5/libeshkol_transformer_mod5.a" \
  -lm -o "${scratch}/scaling-o2"

"${scratch}/scaling-o2" >"${scratch}/run1.out"
"${scratch}/scaling-o2" >"${scratch}/run2.out"
cmp "${scratch}/run1.out" "${scratch}/run2.out"

"${cc}" "${flags[@]}" -O1 -g -fno-omit-frame-pointer \
  -fsanitize=address,undefined -fno-sanitize-recover=all \
  "${core_sources[@]}" \
  native/pa4_wider_attention_provider.c native/mod5_primitives_provider.c \
  -lm -o "${scratch}/scaling-o2-sanitized"

ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
  UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "${scratch}/scaling-o2-sanitized" >"${scratch}/asan.out"

cmp "${scratch}/run1.out" "${scratch}/asan.out"
cat "${scratch}/run1.out"
printf 'PA4-Wider scaling O2 (-O2, repeat, ASan/UBSan/LSan stdout parity): PASS\n'
