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

scratch="$(mktemp -d)"
trap 'rm -rf -- "${scratch}"' EXIT

flags=(
  -std=c11 -Wall -Wextra -Werror -Wpedantic
  -ffp-contract=off -fexcess-precision=standard -fno-fast-math -frounding-math
  -fno-lto -fstack-protector-all
  -DET_F32_TENSOR_TESTING -DET_I64_TENSOR_TESTING
  -I include -I native
)

sources=(
  tests/pa4/test_pa4_wider_m3t_o2.c
  src/eshkol_transformer/m3t_f32_integration.c
  native/o2_optimizer.c
  native/kernel_abi.c
  native/i64_tensor.c
  native/t1_i64_shell.c
  native/n3k_primitives_provider.c
  native/n2_primitives_provider.c
  native/a2_attention_provider.c
  native/pa4_wider_attention_provider.c
)

wraps=(
  -Wl,--wrap=et_a2_kernel_provider_v1
  -Wl,--wrap=et_f32_gradient_plan_prepare_v1
  -Wl,--wrap=et_o2_optimizer_step_v1
)

"${cc}" "${flags[@]}" -O2 "${sources[@]}" "${wraps[@]}" -lm \
  -o "${scratch}/witness"
"${cc}" "${flags[@]}" -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer "${sources[@]}" "${wraps[@]}" -lm \
  -o "${scratch}/witness.san"

san_env=(
  "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1"
  "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1"
)

for provider in a2 pa4-wider-ref pa4-wider-online; do
  extra_norm=()
  extra_rep=()
  extra_san=()
  if [[ "${provider}" == "pa4-wider-online" ]]; then
    extra_norm=("${scratch}/a2.norm.bin")
    extra_rep=("${scratch}/a2.rep.bin")
    extra_san=("${scratch}/a2.san.bin")
  fi

  "${scratch}/witness" run "${provider}" "${scratch}/${provider}.norm.bin" \
    "${extra_norm[@]}" >"${scratch}/${provider}.norm.out"
  "${scratch}/witness" run "${provider}" "${scratch}/${provider}.rep.bin" \
    "${extra_rep[@]}" >"${scratch}/${provider}.rep.out"
  env "${san_env[@]}" "${scratch}/witness.san" run "${provider}" \
    "${scratch}/${provider}.san.bin" "${extra_san[@]}" \
    >"${scratch}/${provider}.san.out"

  cmp "${scratch}/${provider}.norm.bin" "${scratch}/${provider}.rep.bin"
  cmp "${scratch}/${provider}.norm.bin" "${scratch}/${provider}.san.bin"
  cmp "${scratch}/${provider}.norm.out" "${scratch}/${provider}.rep.out"
  cmp "${scratch}/${provider}.norm.out" "${scratch}/${provider}.san.out"
  cat "${scratch}/${provider}.norm.out"
done

"${scratch}/witness" compare \
  "${scratch}/a2.norm.bin" \
  "${scratch}/pa4-wider-ref.norm.bin" \
  "${scratch}/pa4-wider-online.norm.bin" \
  >"${scratch}/compare.norm.out"

env "${san_env[@]}" "${scratch}/witness.san" compare \
  "${scratch}/a2.san.bin" \
  "${scratch}/pa4-wider-ref.san.bin" \
  "${scratch}/pa4-wider-online.san.bin" \
  >"${scratch}/compare.san.out"

cmp "${scratch}/compare.norm.out" "${scratch}/compare.san.out"
cat "${scratch}/compare.norm.out"

printf 'PA4-WIDER-M3T-O2-PASS: 3 providers (a2, pa4-wider-ref, pa4-wider-online), 4 AdamW updates x 2 micro-batches, normal/repeat/ASan+UBSan+LSan bitwise parity, ref==a2 exact, online~=a2 within tolerance, forward/backward boundary fault atomicity verified\n'
