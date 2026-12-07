#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

if [[ -n "${CC:-}" ]]; then
  cc="$CC"
elif command -v clang-21 >/dev/null 2>&1; then
  cc="clang-21"
elif command -v clang >/dev/null 2>&1; then
  cc="clang"
else
  cc="cc"
fi

scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT

common_flags=(
  -std=c11
  -Wall -Wextra -Werror -Wpedantic
  -ffp-contract=off -fno-fast-math -fexcess-precision=standard -frounding-math
  -fno-lto
  -Iinclude -Inative
)
sources=(
  tests/io5/test_io5_quant_mod5_o2_continue.c
  native/io5_quant_codec.c
  native/mod5_primitives_provider.c
  native/kernel_abi.c
  native/f32_tensor.c
  native/o2_optimizer.c
)
wrap_flags=(
  -Wl,--wrap=et_f32_gradient_plan_prepare_v1
  -Wl,--wrap=et_o2_optimizer_step_v1
)

"$cc" "${common_flags[@]}" -O2 "${sources[@]}" "${wrap_flags[@]}" -lm \
  -o "$scratch/witness.opt"

"$cc" "${common_flags[@]}" -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer "${sources[@]}" "${wrap_flags[@]}" -lm \
  -o "$scratch/witness.san"

run_suite() {
  local bin="$1"
  local tag="$2"
  local use_san="$3"
  local workdir="$scratch/run-$tag"
  local out_file="$scratch/$tag.out"
  local err_file="$scratch/$tag.err"
  mkdir -p "$workdir"
  : >"$out_file"
  : >"$err_file"

  run_one() {
    local rc=0
    if [[ "$use_san" == "1" ]]; then
      ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "$bin" "$@" >>"$out_file" 2>>"$err_file" || rc=$?
    else
      "$bin" "$@" >>"$out_file" 2>>"$err_file" || rc=$?
    fi
    if [[ "$rc" -ne 0 ]]; then
      printf 'command failed (%s, rc=%d): %s %s\n' "$tag" "$rc" "$bin" "$*" >&2
      if [[ -s "$err_file" ]]; then
        cat "$err_file" >&2
      fi
      exit "$rc"
    fi
  }

  run_one --mode producer --dir "$workdir"
  run_one --mode corrupt-reject --dir "$workdir"
  for fmt in f32 f16 bf16 q8_0; do
    run_one --mode continue --dir "$workdir" --format "$fmt"
  done

  if [[ -s "$err_file" ]]; then
    printf 'unexpected stderr in %s run:\n' "$tag" >&2
    cat "$err_file" >&2
    exit 1
  fi
}

run_suite "$scratch/witness.opt" normal 0
run_suite "$scratch/witness.opt" repeat 0
run_suite "$scratch/witness.san" san 1

cmp "$scratch/normal.out" "$scratch/repeat.out"
cmp "$scratch/normal.out" "$scratch/san.out"

for artifact in weights_f32.etq weights_f16.etq weights_bf16.etq weights_q8_0.etq control_reference.bin; do
  cmp "$scratch/run-normal/$artifact" "$scratch/run-repeat/$artifact"
  cmp "$scratch/run-normal/$artifact" "$scratch/run-san/$artifact"
done

cat "$scratch/normal.out"
printf 'IO5-QUANT-MOD5-O2-CONTINUE-PASS: 6-process lifecycle (producer + corrupt-reject + f32/f16/bf16/q8_0 continue) verified byte-identical across normal, repeat, and ASan+UBSan+LSan runs\n'
