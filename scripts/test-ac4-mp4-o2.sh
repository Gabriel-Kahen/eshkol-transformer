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

common_flags=(
  -std=c11 -Wall -Wextra -Werror -Wpedantic
  -ffp-contract=off -fno-fast-math -fexcess-precision=standard -frounding-math
  -fno-lto -Iinclude -Inative -DET_O2_TESTING
)
sources=(
  tests/mp4/test_ac4_mp4_o2.c
  native/ac4_checkpointing.c
  native/mod5_primitives_provider.c
  native/mp4_mixed_precision_provider.c
  native/kernel_abi.c
  native/f32_tensor.c
  native/o2_optimizer.c
)
wrap_flags=(
  -Wl,--wrap=et_f32_gradient_plan_prepare_v1
  -Wl,--wrap=et_o2_optimizer_step_v1
  -Wl,--wrap=et_mp4_loss_scaler_update
)

"$cc" "${common_flags[@]}" -O2 "${sources[@]}" "${wrap_flags[@]}" -lm -o "$scratch/test_opt"
"$cc" "${common_flags[@]}" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
  "${sources[@]}" "${wrap_flags[@]}" -lm -o "$scratch/test_san"

run_checked() {
  local err_file="$1"
  local out_file="$2"
  shift 2
  "$@" >"$out_file" 2>"$err_file"
  if [[ -s "$err_file" ]]; then
    printf 'Unexpected non-empty stderr from command:\n' >&2
    cat "$err_file" >&2
    exit 1
  fi
}

run_suite() {
  local label="$1"
  local bin="$2"
  local fmt="$3"
  local use_san="$4"
  local dir="$scratch/${label}_${fmt}"
  local state_dir="$dir/state"
  mkdir -p "$state_dir"

  local env_prefix=()
  if [[ "$use_san" == "1" ]]; then
    env_prefix=(
      env
      "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1"
      "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1"
    )
  fi

  run_checked "$dir/uninterrupted.err" "$dir/uninterrupted.out" \
    "${env_prefix[@]}" "$bin" --format "$fmt" --mode uninterrupted \
    --trace "$dir/uninterrupted.post.bits"

  run_checked "$dir/producer.err" "$dir/producer.out" \
    "${env_prefix[@]}" "$bin" --format "$fmt" --mode producer \
    --state-dir "$state_dir"

  local scaler_bytes
  scaler_bytes="$(wc -c < "$state_dir/scaler_record_v1.bin")"
  if [[ "$scaler_bytes" -ne 44 ]]; then
    printf 'Expected 44-byte scaler_record_v1.bin, got %s\n' "$scaler_bytes" >&2
    exit 1
  fi

  run_checked "$dir/corrupt.err" "$dir/corrupt.out" \
    "${env_prefix[@]}" "$bin" --format "$fmt" --mode corrupt-scaler-reject \
    --state-dir "$state_dir"

  run_checked "$dir/receiver.err" "$dir/receiver.out" \
    "${env_prefix[@]}" "$bin" --format "$fmt" --mode receiver \
    --state-dir "$state_dir" --trace "$dir/receiver.post.bits"

  cmp "$dir/uninterrupted.post.bits" "$dir/receiver.post.bits"
}

for fmt in f16 bf16; do
  run_suite "normal" "$scratch/test_opt" "$fmt" 0
  run_suite "repeat" "$scratch/test_opt" "$fmt" 0
  run_suite "san"    "$scratch/test_san" "$fmt" 1

  for variant in repeat san; do
    for artifact in uninterrupted.out producer.out corrupt.out receiver.out \
                    uninterrupted.post.bits receiver.post.bits \
                    state/scaler_record_v1.bin state/snapshot_v1.bin; do
      cmp "$scratch/normal_${fmt}/${artifact}" "$scratch/${variant}_${fmt}/${artifact}"
    done
  done

  cat "$scratch/normal_${fmt}/uninterrupted.out"
  cat "$scratch/normal_${fmt}/producer.out"
  cat "$scratch/normal_${fmt}/corrupt.out"
  cat "$scratch/normal_${fmt}/receiver.out"
done

printf 'AC4-MP4-O2-PASS: f16+bf16 AC4(NONE vs EVERY_K_GRAD_REPLAY) + MP4(K1 cast/unscale + 44B scaler record v1) + O2(AdamW linear schedule) normal/repeat/ASan+UBSan+LSan in-process & fresh-process parity verified\n'
