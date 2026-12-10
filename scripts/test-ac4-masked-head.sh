#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
cc="${CC:-clang}"
flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
       -fexcess-precision=standard -fno-fast-math -frounding-math -Iinclude -Inative)
sources=(tests/ac4/test_ac4_masked_head.c native/ac4_masked_head.c
         native/ac4_checkpointing.c native/mod5_primitives_provider.c
         native/n3k_primitives_provider.c native/indexed_cross_entropy.c
         native/l3s_masked_objective_provider.c native/kernel_abi.c)
link=(-Wl,--wrap=et_kernel_runtime_dispatch -lm)
"$cc" "${flags[@]}" -O2 "${sources[@]}" "${link[@]}" -o "$scratch/normal"
"$scratch/normal" >"$scratch/normal.log"
"$cc" "${flags[@]}" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
  "${sources[@]}" "${link[@]}" -o "$scratch/sanitized"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "$scratch/sanitized" >"$scratch/sanitized.log"
cmp "$scratch/normal.log" "$scratch/sanitized.log"
cat "$scratch/normal.log"
printf 'AC4 masked head optimized and ASan/UBSan/LSan parity: PASS\n'
