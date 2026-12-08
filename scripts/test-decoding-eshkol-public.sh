#!/usr/bin/env bash
set -euo pipefail

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

cd "${PROJECT_ROOT}"
verify_toolchain
export LC_ALL=C

provenance="$(eshkol_build_dir)/eshkol-transformer-provenance.tsv"
cc="${CC:-$(tsv_value "${provenance}" cc_path)}"
cxx="${CXX:-$(tsv_value "${provenance}" cxx_path)}"
runner="$(eshkol_build_dir)/eshkol-run"
runtime_lib="$(eshkol_build_dir)/libeshkol-runtime.a"

[[ -r "${runtime_lib}" ]] || die "missing Eshkol runtime archive at ${runtime_lib}"

scratch="$(mktemp -d)"
diagnostic=''
cleanup() {
  local status=$?
  if [[ "${status}" != 0 && -n "${diagnostic}" && -s "${diagnostic}" ]]; then
    cat "${diagnostic}" >&2
  fi
  rm -rf -- "${scratch}"
}
trap cleanup EXIT

common_c=(
  -std=c11
  -Wall
  -Wextra
  -Werror
  -Wpedantic
  -ffp-contract=off
  -fexcess-precision=standard
  -fno-fast-math
  -fno-lto
  -I include
)

san_flags=(
  -O1
  -g
  -fsanitize=address,undefined
  -fno-omit-frame-pointer
  -fno-sanitize-recover=all
)

bridge_sources=(
  native/decoding_eshkol_bridge.c
  native/paged_kv.c
  native/beam_search.c
  native/constrained_decode.c
  native/constrained_beam.c
  native/spec_decode.c
  native/spec_paged_round.c
  native/t2_bpe_trainer.c
)

# 1. C++17 header syntax & ABI check.
diagnostic="${scratch}/cpp_header.log"
"${cxx}" -std=c++17 -Wall -Wextra -Werror -Wpedantic -I include -x c++ \
  -fsyntax-only - >"${diagnostic}" 2>&1 <<'CPP'
#include "eshkol_transformer/decoding_eshkol_bridge.h"
#include <type_traits>
static_assert(std::is_same_v<decltype(&et_decoding_eshkol_live_handles),
                             int64_t (*)()>);
static_assert(std::is_same_v<decltype(&et_decoding_eshkol_pkv_pool_create),
                             int64_t (*)(int64_t, int64_t, int64_t, int64_t,
                                         int64_t, int64_t)>);
static_assert(std::is_same_v<decltype(&et_decoding_eshkol_cd_beam_step_pattern),
                             int32_t (*)(int64_t, int64_t, int64_t, int64_t)>);
static_assert(std::is_same_v<decltype(&et_decoding_eshkol_spec_round_step),
                             int32_t (*)(int64_t, int64_t, int64_t, int64_t)>);
CPP

# 2. Build normal (-O2) static archive of bridge + Wave 5 C11 modules.
mkdir -p "${scratch}/normal_objs" "${scratch}/normal_lib"
normal_objs=()
for src in "${bridge_sources[@]}"; do
  base="$(basename -- "${src}" .c)"
  obj="${scratch}/normal_objs/${base}.o"
  diagnostic="${scratch}/compile_${base}.log"
  "${cc}" "${common_c[@]}" -O2 -c "${src}" -o "${obj}" >"${diagnostic}" 2>&1
  normal_objs+=("${obj}")
done
ar rcsD "${scratch}/normal_lib/libeshkol_transformer_decoding_public.a" "${normal_objs[@]}"

# 3. Compile tests/decoding/test_decoding_eshkol_public.esk via pinned eshkol-run
#    importing lib/transformer/decoding.esk (normal + repeat runs).
mkdir -p "${scratch}/cache-normal" "${scratch}/out-normal"
diagnostic="${scratch}/eshkol_compile_normal.log"
timeout --foreground --kill-after=5s 120s \
  env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
  ESHKOL_JIT_CACHE=0 XDG_CACHE_HOME="${scratch}/cache-normal" \
  ESHKOL_LIB_DIR="${PROJECT_ROOT}/lib" \
  ESHKOL_CXX_COMPILER="${cxx}" \
  "${runner}" --strict-types --optimize 0 --no-stdlib \
    -I "${PROJECT_ROOT}/lib" \
    -L "${scratch}/normal_lib" \
    --lib eshkol_transformer_decoding_public \
    tests/decoding/test_decoding_eshkol_public.esk \
    -o "${scratch}/out-normal/test_decoding_eshkol_public" \
    >"${diagnostic}" 2>&1

for mode in normal repeat; do
  diagnostic="${scratch}/${mode}.err"
  timeout --foreground --kill-after=5s 60s \
    "${scratch}/out-normal/test_decoding_eshkol_public" \
    >"${scratch}/${mode}.out" 2>"${diagnostic}" || {
      cat "${scratch}/${mode}.out" >&2
      die "compiled decoding AOT test failed in ${mode} mode"
    }
  [[ ! -s "${diagnostic}" ]] || die "compiled decoding AOT emitted stderr in ${mode} mode"
done

# 4. Compile Eshkol test object (emitting depfile to prove module import) and
#    link with ASan+UBSan+LSan-instrumented C11 bridge + Wave 5 libraries,
#    then execute under leak detection.
mkdir -p "${scratch}/cache-san" "${scratch}/san_objs" "${scratch}/out-san"
diagnostic="${scratch}/eshkol_compile_san.log"
timeout --foreground --kill-after=5s 120s \
  env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
  ESHKOL_JIT_CACHE=0 XDG_CACHE_HOME="${scratch}/cache-san" \
  ESHKOL_LIB_DIR="${PROJECT_ROOT}/lib" \
  ESHKOL_CXX_COMPILER="${cxx}" \
  "${runner}" --strict-types --optimize 0 --no-stdlib \
    -I "${PROJECT_ROOT}/lib" \
    --emit-depfile "${scratch}/out-san/test.d" \
    --compile-only \
    tests/decoding/test_decoding_eshkol_public.esk \
    -o "${scratch}/out-san/test_decoding_eshkol_public.o" \
    >"${diagnostic}" 2>&1

grep -F 'lib/transformer/decoding.esk' "${scratch}/out-san/test.d" >/dev/null || \
  die "depfile did not record lib/transformer/decoding.esk"

san_objs=()
for src in "${bridge_sources[@]}"; do
  base="$(basename -- "${src}" .c)"
  obj="${scratch}/san_objs/${base}.san.o"
  diagnostic="${scratch}/compile_san_${base}.log"
  "${cc}" "${common_c[@]}" "${san_flags[@]}" -c "${src}" -o "${obj}" \
    >"${diagnostic}" 2>&1
  san_objs+=("${obj}")
done

diagnostic="${scratch}/link_san.log"
"${cxx}" -fsanitize=address,undefined -fno-omit-frame-pointer \
  -fno-sanitize-recover=all \
  "${scratch}/out-san/test_decoding_eshkol_public.o" \
  "${san_objs[@]}" \
  "${runtime_lib}" \
  -lm -lpthread -ldl \
  -o "${scratch}/out-san/test_decoding_eshkol_public.san" \
  >"${diagnostic}" 2>&1

diagnostic="${scratch}/san.err"
timeout --foreground --kill-after=5s 60s \
  env ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "${scratch}/out-san/test_decoding_eshkol_public.san" \
  >"${scratch}/san.out" 2>"${diagnostic}" || {
    cat "${scratch}/san.out" >&2
    die "compiled decoding AOT test failed in ASan+UBSan+LSan mode"
  }
[[ ! -s "${diagnostic}" ]] || die "compiled decoding AOT emitted stderr in ASan+UBSan+LSan mode"
diagnostic=''

# 5. Verify byte-identical stdout across normal, repeat, and ASan+UBSan+LSan.
cmp "${scratch}/normal.out" "${scratch}/repeat.out"
cmp "${scratch}/normal.out" "${scratch}/san.out"

case "$(cat "${scratch}/normal.out")" in
  DECODING-ESHKOL-PUBLIC-PASS:*) ;;
  *)
    printf 'unexpected decoding AOT output:\n' >&2
    cat "${scratch}/normal.out" >&2
    exit 1
    ;;
esac

cat "${scratch}/normal.out"
