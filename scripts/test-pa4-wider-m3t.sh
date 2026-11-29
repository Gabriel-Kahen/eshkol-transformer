#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
cc="${CC:-clang}"
scratch="$(mktemp -d)"
trap 'rm -rf -- "${scratch}"' EXIT

flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
  -fexcess-precision=standard -fno-fast-math -frounding-math
  -fstack-protector-all
  -DET_F32_TENSOR_TESTING -DET_I64_TENSOR_TESTING
  -I include -I native)
m3t_sources=(tests/m3t/test_transport.c src/eshkol_transformer/m3t_f32_integration.c
  tests/m3t/kernel_fail_allocator.c native/i64_tensor.c native/t1_i64_shell.c
  native/n3k_primitives_provider.c native/n2_primitives_provider.c
  native/a2_attention_provider.c native/pa4_wider_attention_provider.c)
online_o2_sources=(tests/pa4_wider/test_pa4_wider_m3t_online.c
  src/eshkol_transformer/m3t_f32_integration.c native/o2_optimizer.c
  native/kernel_abi.c native/i64_tensor.c native/t1_i64_shell.c
  native/n3k_primitives_provider.c native/n2_primitives_provider.c
  native/a2_attention_provider.c native/pa4_wider_attention_provider.c)

for mode in normal sanitize; do
  optimization=(-O2)
  if [[ "${mode}" == sanitize ]]; then
    optimization=(-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
      -fno-omit-frame-pointer)
  fi
  "${cc}" "${flags[@]}" -DET_PA4_WIDER_M3T_DIAGNOSTIC "${optimization[@]}" \
    "${m3t_sources[@]}" -Wl,--wrap=et_a2_kernel_provider_v1 -lm \
    -o "${scratch}/diagnostic"
  "${cc}" "${flags[@]}" -DET_O2_TESTING "${optimization[@]}" \
    "${online_o2_sources[@]}" -Wl,--wrap=et_a2_kernel_provider_v1 -lm \
    -o "${scratch}/online-o2"

  for provider in a2 reference online; do
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
      "${scratch}/diagnostic" "${provider}" >"${scratch}/m3t-${provider}.bin"
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
      "${scratch}/online-o2" run "${provider}" "${scratch}/o2-${provider}.bin"
  done

  # Two cases, each with 512 logits, four attention outputs of eight f32
  # elements each, and 1,184 elements across the 14 parameter VJPs.
  expected_bytes="$((2 * (512 + 4 * 8 + 1184) * 4))"
  for provider in a2 reference online; do
    test "$(wc -c <"${scratch}/m3t-${provider}.bin")" -eq "${expected_bytes}"
  done
  cmp "${scratch}/m3t-a2.bin" "${scratch}/m3t-reference.bin"
  cmp "${scratch}/o2-a2.bin" "${scratch}/o2-reference.bin"

  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "${scratch}/online-o2" compare-m3t \
      "${scratch}/m3t-a2.bin" "${scratch}/m3t-reference.bin" \
      "${scratch}/m3t-online.bin"
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "${scratch}/online-o2" compare-o2 \
      "${scratch}/o2-a2.bin" "${scratch}/o2-reference.bin" \
      "${scratch}/o2-online.bin"

  printf 'PA4-Wider M3T+O2 %s: PASS (a2==reference bitwise; online within tolerance, FD & failure-atomic retry verified)\n' "${mode}"
done
