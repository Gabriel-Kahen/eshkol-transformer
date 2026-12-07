#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT

if [[ -n "${CC:-}" ]]; then
  cc="$CC"
elif command -v clang-21 >/dev/null 2>&1; then
  cc="clang-21"
elif command -v clang >/dev/null 2>&1; then
  cc="clang"
else
  cc="cc"
fi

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
  -DET_O2_TESTING
)

sources=(
  tests/dist5/test_dist5_ac4_mp4_o2.c
  native/ac4_checkpointing.c
  native/mod5_primitives_provider.c
  native/dist5_collectives.c
  native/mp4_mixed_precision_provider.c
  native/kernel_abi.c
  native/f32_tensor.c
  native/o2_optimizer.c
)

wrap=(
  -Wl,--wrap=et_f32_gradient_plan_prepare_v1
  -Wl,--wrap=et_o2_optimizer_step_v1
)

"$cc" "${flags[@]}" -O2 "${sources[@]}" "${wrap[@]}" -lm -o "$scratch/native"
"$cc" "${flags[@]}" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
  "${sources[@]}" "${wrap[@]}" -lm -o "$scratch/sanitized"

"$scratch/native" "$scratch/native.bits" \
  >"$scratch/native.stdout" 2>"$scratch/native.stderr"
"$scratch/native" "$scratch/repeat.bits" \
  >"$scratch/repeat.stdout" 2>"$scratch/repeat.stderr"
ASAN_OPTIONS="detect_leaks=1:abort_on_error=1:halt_on_error=1" \
  UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
  "$scratch/sanitized" "$scratch/sanitized.bits" \
  >"$scratch/sanitized.stdout" 2>"$scratch/sanitized.stderr"

for run in native repeat sanitized; do
  if [[ -s "$scratch/$run.stderr" ]]; then
    cat "$scratch/$run.stderr" >&2
    exit 1
  fi
done

for ext in stdout bits; do
  cmp "$scratch/native.$ext" "$scratch/repeat.$ext"
  cmp "$scratch/native.$ext" "$scratch/sanitized.$ext"
done

cat "$scratch/native.stdout"
printf 'DIST5-AC4-MP4-O2-PASS: W=3 F16+BF16 normal/repeat/ASan+UBSan+LSan stdout and trace parity, empty stderr\n'
