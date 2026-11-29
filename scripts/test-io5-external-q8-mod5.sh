#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

cd "${PROJECT_ROOT}"
for command in ar python3 readelf sha256sum timeout; do
  require_command "${command}"
done
verify_toolchain
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
provenance="$(eshkol_build_dir)/eshkol-transformer-provenance.tsv"
cc="$(tsv_value "${provenance}" cc_path)"
cxx="$(tsv_value "${provenance}" cxx_path)"
runner="$(eshkol_build_dir)/eshkol-run"
compiler_timeout="${IO5_EXTERNAL_Q8_MOD5_COMPILER_TIMEOUT_SECONDS:-480}"
[[ "${compiler_timeout}" =~ ^[1-9][0-9]*$ ]] || die "compiler timeout must be a positive integer"

mkdir -p "$(project_build_dir)"
build="$(realpath -- "$(project_build_dir)")"
export BUILD_DIR="${build}"
scratch="$(mktemp -d "${build}/.io5-external-q8-mod5.XXXXXX")"
trap 'status=$?; if [[ "${status}" == 0 ]]; then rm -rf -- "${scratch}"; else printf "IO5 external Q8_0 MOD5 failure evidence: %s\n" "${scratch}" >&2; fi' EXIT
mkdir -p "${scratch}/cache"

clean=(env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH -u OBJC_INCLUDE_PATH
       -u GCC_EXEC_PREFIX -u COMPILER_PATH -u LIBRARY_PATH -u CLANG_CONFIG_FILE
       -u CCC_OVERRIDE_OPTIONS -u CCC_CC -u CCC_CXX)
"${clean[@]}" CC="${cc}" CXX="${cxx}" bash scripts/build-mod5.sh
"${clean[@]}" CC="${cc}" CXX="${cxx}" bash scripts/build-c1.sh
"${clean[@]}" CC="${cc}" CXX="${cxx}" bash scripts/build-io5-quant.sh
"${clean[@]}" CC="${cc}" CXX="${cxx}" bash scripts/build-p1-identity.sh "${scratch}/p1" normal trusted

# Reuse the pinned MOD5-C native bridge and trusted C1/P1/I2/MOD5 roots.
cflags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wsign-conversion
        -Wshadow -fPIC -fvisibility=hidden -fno-common -fstack-protector-all
        -ffp-contract=off -fexcess-precision=standard -frounding-math
        -I include -I native)
objects=()
for source in i2_wave2_package_bridge data_io kernel_abi i64_tensor t1_i64_shell f32_tensor mod5_eshkol_bridge; do
  object="${scratch}/${source}.o"
  "${clean[@]}" "${cc}" "${cflags[@]}" -DET_I2_NATIVE_HELPERS_ONLY -c "native/${source}.c" -o "${object}"
  objects+=("${object}")
done
ar rcsD "${scratch}/libmod5_e2e_native.a" "${objects[@]}"

binary="${scratch}/mod5-e2e"
if ! (
  cd "${scratch}"
  timeout --foreground --signal=TERM --kill-after=5s "${compiler_timeout}s" \
    "${clean[@]}" -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
    ESHKOL_LIB_DIR="${PROJECT_ROOT}/lib" ESHKOL_JIT_CACHE=0 \
    ESHKOL_CXX_COMPILER="${cxx}" XDG_CACHE_HOME="${scratch}/cache" \
    "${runner}" --strict-types --optimize 0 --no-stdlib \
      -I "${PROJECT_ROOT}/internal/c1/lib" -I "${PROJECT_ROOT}/internal/p1/lib" \
      -I "${PROJECT_ROOT}/internal/t1/lib" -I "${PROJECT_ROOT}/src" \
      -I "${PROJECT_ROOT}/lib" -I "${PROJECT_ROOT}/native" \
      -L "${scratch}/p1/trusted" --lib eshkol_transformer_p1_identity \
      -L "${build}/c1" --lib eshkol_transformer_checkpoint_io \
      -L "${scratch}" --lib mod5_e2e_native \
      -L "${build}/mod5" --lib eshkol_transformer_mod5 \
      "${PROJECT_ROOT}/tests/mod5/mod5_e2e_c1_io5.esk" -o "${binary}" >compile.log 2>&1
) || [[ ! -x "${binary}" ]] || grep -Fq 'ERROR:' "${scratch}/compile.log"; then
  tail -100 "${scratch}/compile.log" >&2
  die "IO5 external Q8_0 MOD5-C AOT compilation failed"
fi

readelf -h "${binary}" >/dev/null
(cd "${scratch}" && sha256sum mod5-e2e libmod5_e2e_native.a)
export ESHKOL_IO5_QUANT_LIB="${PROJECT_ROOT}/build/io5_quant/libeshkol_transformer_io5_quant.so"
export IO5_QUANT_REQUIRED=1
export ESHKOL_ARENA_POISON=1
export IO5_EXTERNAL_Q8_MOD5_BRIDGE="${binary}"
export IO5_EXTERNAL_Q8_MOD5_REQUIRED=1
python3 tests/io5/test_external_q8_mod5.py -v
printf 'IO5 external untagged Q8_0 GGUF v3 import and live MOD5-C F32 scoring: PASS\n'
