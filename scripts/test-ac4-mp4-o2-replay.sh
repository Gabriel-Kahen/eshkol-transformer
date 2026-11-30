#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
cc="${CC:-clang}"
flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
       -fexcess-precision=standard -fno-fast-math -frounding-math
       -Iinclude -Inative -DET_O2_TESTING)
sources=(tests/ac4/test_ac4_mp4_o2_replay.c native/ac4_checkpointing.c
         native/mod5_primitives_provider.c native/mp4_mixed_precision_provider.c
         native/kernel_abi.c native/f32_tensor.c native/o2_optimizer.c)
wrap=(-Wl,--wrap=et_f32_gradient_plan_prepare_v1 -Wl,--wrap=et_o2_optimizer_step_v1)

"$cc" "${flags[@]}" -O2 "${sources[@]}" "${wrap[@]}" -lm -o "$scratch/native"
"$cc" "${flags[@]}" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
  "${sources[@]}" "${wrap[@]}" -lm -o "$scratch/sanitized"

for format in f16 bf16; do
  "$scratch/native" "$format" "$scratch/$format.bits" >"$scratch/$format.stdout"
  "$scratch/native" "$format" "$scratch/$format.repeat.bits" >"$scratch/$format.repeat.stdout"
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "$scratch/sanitized" "$format" "$scratch/$format.sanitized.bits" >"$scratch/$format.sanitized.stdout"
  for extension in bits stdout; do
    cmp "$scratch/$format.$extension" "$scratch/$format.repeat.$extension"
    cmp "$scratch/$format.$extension" "$scratch/$format.sanitized.$extension"
  done
  cat "$scratch/$format.stdout"
done
printf 'AC4/MP4/O2 normal/repeat/ASan/UBSan/LSan trace parity (f16 + bf16): PASS\n'
