#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

cd "${PROJECT_ROOT}"
for command in ar awk cmp grep mktemp readelf readlink sha256sum timeout; do
  require_command "${command}"
done
verify_toolchain
export LC_ALL=C

provenance="$(eshkol_build_dir)/eshkol-transformer-provenance.tsv"
prov_cc="$(tsv_value "${provenance}" cc_path)"
prov_cxx="$(tsv_value "${provenance}" cxx_path)"
cc="${CC:-${prov_cc}}"
cxx="${CXX:-${prov_cxx}}"
runner="$(eshkol_build_dir)/eshkol-run"

build_root="${PROJECT_ROOT}/build/mp4_eshkol"
mkdir -p "${build_root}"
scratch="$(mktemp -d "${build_root}/.test.XXXXXX")"
scratch="$(readlink -f -- "${scratch}")"
diagnostic=''
cleanup() {
  local status=$?
  if [[ "${status}" != 0 && -n "${diagnostic}" && -s "${diagnostic}" ]]; then
    cat "${diagnostic}" >&2
  fi
  rm -rf -- "${scratch}"
  rmdir "${build_root}" 2>/dev/null || true
}
trap cleanup EXIT

common_flags=(-Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fno-fast-math -I "${PROJECT_ROOT}/include")
c11_flags=(-std=c11 "${common_flags[@]}" -fexcess-precision=standard -fstack-protector-all -fPIC)
cpp17_flags=(-std=c++17 "${common_flags[@]}")
san_flags=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)

# 1. Build normal (-O2) native archive: MP4 provider + K1 runtime + opaque-handle bridge.
mkdir -p "${scratch}/norm-objs" "${scratch}/norm-lib"
for src in native/mp4_mixed_precision_provider.c native/kernel_abi.c native/mp4_eshkol_bridge.c; do
  base="$(basename "${src}" .c)"
  "${cc}" "${c11_flags[@]}" -O2 -c "${PROJECT_ROOT}/${src}" \
    -o "${scratch}/norm-objs/${base}.o"
done
ar rcsD "${scratch}/norm-lib/libeshkol_transformer_mp4_eshkol.a" \
  "${scratch}/norm-objs/mp4_eshkol_bridge.o" \
  "${scratch}/norm-objs/mp4_mixed_precision_provider.o" \
  "${scratch}/norm-objs/kernel_abi.o"

# 2. Verify C++17 header compilation, linkage, and unsupported FP-environment
#    error mapping (FE_UPWARD -> ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT) for cast,
#    widen, roundtrip, narrow_unscale_step, and scaler_update.
cat >"${scratch}/header_check.cpp" <<'EOF'
#include "eshkol_transformer/mp4_eshkol_bridge.h"

#include <cfenv>
#include <cstdint>

#pragma STDC FENV_ACCESS ON

int main() {
  if (et_mp4_eshkol_provider_ready(ET_MP4_ESHKOL_FMT_F16) != 1) return 1;
  if (et_mp4_eshkol_provider_ready(ET_MP4_ESHKOL_FMT_BF16) != 1) return 2;
  if (et_mp4_eshkol_record_size() != 44) return 3;
  if (et_mp4_eshkol_live_handle_count() != 0) return 4;

  const int64_t scaler = et_mp4_eshkol_scaler_create(16.0, 2.0, 0.5, 2, 4.0, 32.0);
  const int64_t in_buf = et_mp4_eshkol_f32_buf_create(4);
  const int64_t out_buf = et_mp4_eshkol_f32_buf_create(4);
  if (scaler <= 0 || in_buf <= 0 || out_buf <= 0) return 5;

  const int64_t kOne = 0x3f800000;
  const int64_t kSentinel = 0x3f400000;
  for (int64_t i = 0; i < 4; ++i) {
    if (et_mp4_eshkol_f32_buf_set_bits(in_buf, i, kOne) != ET_MP4_ESHKOL_OK) return 6;
    if (et_mp4_eshkol_f32_buf_set_bits(out_buf, i, kSentinel) != ET_MP4_ESHKOL_OK) return 7;
  }
  const int64_t orig_scale_bits = et_mp4_eshkol_scaler_scale_bits(scaler);

  if (std::fesetround(FE_UPWARD) != 0) return 8;
  int rc = 0;
  const int64_t fmts[2] = {ET_MP4_ESHKOL_FMT_F16, ET_MP4_ESHKOL_FMT_BF16};
  const int64_t sample_narrow[2] = {0x3c00, 0x3f80};
  for (int f = 0; f < 2; ++f) {
    if (et_mp4_eshkol_cast_f32_bits_to_narrow_bits(fmts[f], kOne) !=
        ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT) { rc = 10 + f; break; }
    if (et_mp4_eshkol_widen_narrow_bits_to_f32_bits(fmts[f], sample_narrow[f]) !=
        ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT) { rc = 20 + f; break; }
    if (et_mp4_eshkol_cast_roundtrip(fmts[f], in_buf, out_buf) !=
        ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT) { rc = 30 + f; break; }
    if (et_mp4_eshkol_narrow_unscale_step(scaler, fmts[f], in_buf, out_buf) !=
        ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT) { rc = 40 + f; break; }
  }
  if (rc == 0 && et_mp4_eshkol_scaler_update(scaler, 0) !=
      ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT) {
    rc = 50;
  }
  if (std::fesetround(FE_TONEAREST) != 0) return 9;
  if (rc != 0) return rc;

  /* Verify zero mutation of output buffer or live scaler on FP-env rejection. */
  for (int64_t i = 0; i < 4; ++i) {
    if (et_mp4_eshkol_f32_buf_get_bits(out_buf, i) != kSentinel) return 60;
  }
  if (et_mp4_eshkol_scaler_scale_bits(scaler) != orig_scale_bits ||
      et_mp4_eshkol_scaler_clean_steps(scaler) != 0 ||
      et_mp4_eshkol_scaler_total_steps(scaler) != 0 ||
      et_mp4_eshkol_scaler_skipped_steps(scaler) != 0 ||
      et_mp4_eshkol_scaler_last_grad_status(scaler) != ET_MP4_ESHKOL_GRAD_CLEAN) {
    return 61;
  }

  /* Verify normal execution resumes cleanly after restoring FE_TONEAREST. */
  if (et_mp4_eshkol_cast_roundtrip(ET_MP4_ESHKOL_FMT_F16, in_buf, out_buf) !=
      ET_MP4_ESHKOL_OK) return 62;
  if (et_mp4_eshkol_narrow_unscale_step(scaler, ET_MP4_ESHKOL_FMT_BF16,
                                        in_buf, out_buf) !=
      ET_MP4_ESHKOL_STEP_ACCEPTED) return 63;

  if (et_mp4_eshkol_scaler_destroy(scaler) != ET_MP4_ESHKOL_OK) return 70;
  if (et_mp4_eshkol_f32_buf_destroy(in_buf) != ET_MP4_ESHKOL_OK) return 71;
  if (et_mp4_eshkol_f32_buf_destroy(out_buf) != ET_MP4_ESHKOL_OK) return 72;
  if (et_mp4_eshkol_live_handle_count() != 0) return 73;
  return 0;
}
EOF
"${cxx}" "${cpp17_flags[@]}" -O2 "${scratch}/header_check.cpp" \
  "${scratch}/norm-lib/libeshkol_transformer_mp4_eshkol.a" -lm \
  -o "${scratch}/header_check"
"${scratch}/header_check"

eshkol_aot_compile() {
  local cxx_tool=$1
  local cache_dir=$2
  local lib_dir=$3
  local lib_name=$4
  local out_bin=$5
  local log_file=$6
  mkdir -p "${cache_dir}"
  env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH -u OBJC_INCLUDE_PATH \
    -u DEPENDENCIES_OUTPUT -u SUNPRO_DEPENDENCIES -u GCC_EXEC_PREFIX \
    -u COMPILER_PATH -u LIBRARY_PATH -u CLANG_CONFIG_FILE \
    -u CCC_OVERRIDE_OPTIONS -u CCC_CC -u CCC_CXX \
    -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
    ESHKOL_JIT_CACHE=0 \
    XDG_CACHE_HOME="${cache_dir}" \
    ESHKOL_LIB_DIR="${PROJECT_ROOT}/lib" \
    ESHKOL_CXX_COMPILER="${cxx_tool}" \
    timeout --foreground --signal=TERM --kill-after=5s 180s \
    "${runner}" --strict-types --optimize 0 --no-stdlib \
    -I "${PROJECT_ROOT}/lib" \
    -L "${lib_dir}" \
    --lib "${lib_name}" \
    "${PROJECT_ROOT}/tests/mp4/test_mp4_eshkol_public.esk" \
    -o "${out_bin}" >"${log_file}" 2>&1
}

# 3. Compile normal Eshkol AOT binary importing lib/transformer/mixed_precision.esk.
diagnostic="${scratch}/normal.compile.log"
eshkol_aot_compile "${prov_cxx}" "${scratch}/cache-norm" \
  "${scratch}/norm-lib" "eshkol_transformer_mp4_eshkol" \
  "${scratch}/mp4-eshkol-public" "${diagnostic}"
[[ -x "${scratch}/mp4-eshkol-public" ]] || die "normal Eshkol AOT binary not produced"
if grep -Fq 'ERROR:' "${diagnostic}" || \
   grep -Fq 'Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root' "${diagnostic}"; then
  die "normal Eshkol AOT compilation reported an error or forbidden cache root"
fi
readelf -h "${scratch}/mp4-eshkol-public" >/dev/null

# 4. Run normal + repeat executions and check stdout byte-identity & empty stderr.
for mode in normal repeat; do
  diagnostic="${scratch}/${mode}.stderr"
  ESHKOL_ARENA_POISON=1 \
    timeout --foreground --signal=TERM --kill-after=5s 60s \
    "${scratch}/mp4-eshkol-public" \
    >"${scratch}/${mode}.stdout" 2>"${diagnostic}" || {
      cat "${scratch}/${mode}.stdout" >&2
      die "compiled MP4 Eshkol public binary failed in ${mode} mode"
    }
  [[ ! -s "${diagnostic}" ]] || die "MP4 Eshkol public binary emitted stderr in ${mode} mode"
  grep -Eq '^MP4-ESHKOL-PUBLIC-PASS: checks=[1-9][0-9]* formats=f16,bf16 live_handles=0$' \
    "${scratch}/${mode}.stdout" || {
      cat "${scratch}/${mode}.stdout" >&2
      die "unexpected MP4 Eshkol public output in ${mode} mode"
    }
done
cmp "${scratch}/normal.stdout" "${scratch}/repeat.stdout"

# 5. Build ASan+UBSan+LSan native archive and sanitized Eshkol AOT binary.
mkdir -p "${scratch}/san-objs" "${scratch}/san-lib"
for src in native/mp4_mixed_precision_provider.c native/kernel_abi.c native/mp4_eshkol_bridge.c; do
  base="$(basename "${src}" .c)"
  "${cc}" "${c11_flags[@]}" "${san_flags[@]}" -c "${PROJECT_ROOT}/${src}" \
    -o "${scratch}/san-objs/${base}.o"
done
ar rcsD "${scratch}/san-lib/libeshkol_transformer_mp4_eshkol_san.a" \
  "${scratch}/san-objs/mp4_eshkol_bridge.o" \
  "${scratch}/san-objs/mp4_mixed_precision_provider.o" \
  "${scratch}/san-objs/kernel_abi.o"

# Run the C++17 header + FP-environment probe under ASan+UBSan+LSan as well.
"${cxx}" "${cpp17_flags[@]}" "${san_flags[@]}" "${scratch}/header_check.cpp" \
  "${scratch}/san-lib/libeshkol_transformer_mp4_eshkol_san.a" -lm \
  -o "${scratch}/header_check_san"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
  UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "${scratch}/header_check_san"

cat >"${scratch}/cxx-sanitize-wrap" <<WRAPPER
#!/usr/bin/env bash
exec $(printf '%q' "${prov_cxx}") -fsanitize=address,undefined -fno-omit-frame-pointer "\$@"
WRAPPER
chmod 0500 "${scratch}/cxx-sanitize-wrap"

diagnostic="${scratch}/sanitize.compile.log"
eshkol_aot_compile "${scratch}/cxx-sanitize-wrap" "${scratch}/cache-san" \
  "${scratch}/san-lib" "eshkol_transformer_mp4_eshkol_san" \
  "${scratch}/mp4-eshkol-public-san" "${diagnostic}"
[[ -x "${scratch}/mp4-eshkol-public-san" ]] || die "sanitized Eshkol AOT binary not produced"
if grep -Fq 'ERROR:' "${diagnostic}" || \
   grep -Fq 'Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root' "${diagnostic}"; then
  die "sanitized Eshkol AOT compilation reported an error or forbidden cache root"
fi

diagnostic="${scratch}/sanitize.stderr"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
  UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ESHKOL_ARENA_POISON=1 \
  timeout --foreground --signal=TERM --kill-after=5s 60s \
  "${scratch}/mp4-eshkol-public-san" \
  >"${scratch}/sanitize.stdout" 2>"${diagnostic}" || {
    cat "${scratch}/sanitize.stdout" >&2
    die "sanitized MP4 Eshkol public binary failed"
  }
[[ ! -s "${diagnostic}" ]] || die "sanitized MP4 Eshkol public binary emitted stderr"
cmp "${scratch}/normal.stdout" "${scratch}/sanitize.stdout"
diagnostic=''

if git -C "${PROJECT_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git -C "${PROJECT_ROOT}" diff --check
fi

cat "${scratch}/normal.stdout"
