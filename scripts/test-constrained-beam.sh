#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

cd "${PROJECT_ROOT}"
for command in ar cmp diff nm readelf sha256sum timeout; do
  require_command "${command}"
done
verify_toolchain
export LC_ALL=C

export CC="${CC:-$(tsv_value "$(eshkol_build_dir)/eshkol-transformer-provenance.tsv" cc_path)}"
export CXX="${CXX:-$(tsv_value "$(eshkol_build_dir)/eshkol-transformer-provenance.tsv" cxx_path)}"
runner="$(eshkol_build_dir)/eshkol-run"

cb_dir="${PROJECT_ROOT}/build/constrained_beam"
mkdir -p -- "${cb_dir}"
scratch="$(mktemp -d "${cb_dir}/.test.XXXXXX")"
diagnostic=''
cleanup() {
  local status=$?
  if [[ "${status}" != 0 && -n "${diagnostic}" && -s "${diagnostic}" ]]; then
    cat "${diagnostic}" >&2
  fi
  rm -rf -- "${scratch}"
}
trap cleanup EXIT

warnings=(-Wall -Wextra -Werror -Wpedantic)
common=("${warnings[@]}" -ffp-contract=off -fno-fast-math -I include -I native)
cflags=(-std=c11 "${common[@]}" -fexcess-precision=standard)
archive_cflags=("${cflags[@]}" -O2 -fstack-protector-all -fPIC
                "-ffile-prefix-map=${PROJECT_ROOT}=.")
cppflags=(-std=c++17 "${common[@]}")
san=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
     -fno-sanitize-recover=all)
wrap=(-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free)

build_cb_archives() {
  local out_dir="$1"
  mkdir -p -- "${out_dir}"
  local bscratch
  bscratch="$(mktemp -d "${out_dir}/.build.XXXXXX")"
  for trial in first second; do
    local tdir="${bscratch}/${trial}"
    mkdir -p -- "${tdir}"
    "${CC}" "${archive_cflags[@]}" -c "${PROJECT_ROOT}/native/constrained_beam.c" \
      -o "${tdir}/constrained_beam.o"
    ar rcsD "${tdir}/libeshkol_transformer_constrained_beam.a" \
      "${tdir}/constrained_beam.o"

    "${CC}" "${archive_cflags[@]}" -c "${PROJECT_ROOT}/native/constrained_beam_eshkol_bridge.c" \
      -o "${tdir}/constrained_beam_eshkol_bridge.o"
    ar rcsD "${tdir}/libeshkol_transformer_constrained_beam_aot.a" \
      "${tdir}/constrained_beam_eshkol_bridge.o"
  done
  cmp -- "${bscratch}/first/libeshkol_transformer_constrained_beam.a" \
    "${bscratch}/second/libeshkol_transformer_constrained_beam.a"
  cmp -- "${bscratch}/first/libeshkol_transformer_constrained_beam_aot.a" \
    "${bscratch}/second/libeshkol_transformer_constrained_beam_aot.a"

  mv -f -- "${bscratch}/first/libeshkol_transformer_constrained_beam.a" "${out_dir}/"
  mv -f -- "${bscratch}/first/libeshkol_transformer_constrained_beam_aot.a" "${out_dir}/"
  rm -rf -- "${bscratch}"
}

# 1. C++17 header syntax and exact signature check on ABI + AOT bridge headers.
cat > "${scratch}/header_cb_cpp.cpp" <<'CPP'
#include "eshkol_transformer/constrained_beam_abi.h"
#include "constrained_beam_eshkol_bridge.h"
#include <cassert>
#include <type_traits>

using StepFn = et_beam_status (*)(et_beam_state_v1 *, const et_cd_vocab_index *,
                                  const float *, size_t, size_t);
static_assert(std::is_same_v<decltype(&et_constrained_beam_step_v1), StepFn>);

using CreateChoicesFn = int32_t (*)(void *, const void *, int64_t, const void *,
                                    const void *, int64_t, const void *,
                                    int64_t, const void *, const void *,
                                    int64_t, int64_t);
using CreateArtifactFn = int32_t (*)(void *, const void *, int64_t,
                                     const void *, int64_t, const void *,
                                     const void *, int64_t, int64_t);
using DestroyFn = void (*)(void *);
using QueryFn = int64_t (*)(const void *);
using AotStepFn = int32_t (*)(void *, const void *, const void *, int64_t,
                              int64_t);
using StoreF32Fn = int32_t (*)(void *, int64_t, int64_t, double);
using LoadF32Fn = double (*)(const void *, int64_t, int64_t);
using StoreU8Fn = int32_t (*)(void *, int64_t, int64_t, int64_t);
using LoadU8Fn = int64_t (*)(const void *, int64_t, int64_t);
using CopyBytesFn = int32_t (*)(void *, const void *, int64_t);
using BytesEqualFn = int64_t (*)(const void *, const void *, int64_t);
using F64BitsFn = int64_t (*)(double);

static_assert(std::is_same_v<decltype(&et_cb_aot_index_create_literal_choices),
                             CreateChoicesFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_index_create_from_artifact),
                             CreateArtifactFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_index_destroy), DestroyFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_index_vocab_size), QueryFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_index_eos_token_id), QueryFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_index_num_states), QueryFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_index_live_states), QueryFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_index_start_state), QueryFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_step), AotStepFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_store_f32), StoreF32Fn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_load_f32), LoadF32Fn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_store_u8), StoreU8Fn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_load_u8), LoadU8Fn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_copy_bytes), CopyBytesFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_bytes_equal), BytesEqualFn>);
static_assert(std::is_same_v<decltype(&et_cb_aot_f64_bits), F64BitsFn>);

int main() {
  assert(et_cb_aot_index_vocab_size(nullptr) == -1);
  assert(et_cb_aot_step(nullptr, nullptr, nullptr, 0, 0) ==
         ET_BEAM_ERR_INVALID_ARG);
  et_cb_aot_index_destroy(nullptr);
  return 0;
}
CPP

# 2. Build deterministic archives and audit symbols on core & AOT bridge.
build_cb_archives "${cb_dir}"
mkdir -p "${scratch}/dep-libs"
bash scripts/build-beam-search.sh "${scratch}/dep-libs" >/dev/null
bash scripts/build-constrained-decode.sh "${scratch}/dep-libs" >/dev/null

exports="$(nm -g --defined-only "${cb_dir}/libeshkol_transformer_constrained_beam.a" |
  awk 'NF >= 3 {print $(NF-1), $NF}' | LC_ALL=C sort)"
[[ "${exports}" == "T et_constrained_beam_step_v1" ]]

"${CC}" "${archive_cflags[@]}" -c native/constrained_beam.c -o "${scratch}/step.o"
imports="$(nm -u "${scratch}/step.o" | awk 'NF {print $NF}')"
while IFS= read -r symbol; do
  case "${symbol}" in
    ''|__stack_chk_fail|_GLOBAL_OFFSET_TABLE_|memcpy|\
    et_beam_get_active_beam_v1|et_beam_step_v1|et_cd_advance_token_v1|\
    et_cd_apply_logit_mask_v1|et_cd_vocab_index_info_get) ;;
    *) printf 'unexpected constrained beam dependency: %s\n' "${symbol}" >&2; exit 1 ;;
  esac
done <<< "${imports}"

cat > "${scratch}/expected-bridge-exports" <<'EOF'
T et_cb_aot_bytes_equal
T et_cb_aot_copy_bytes
T et_cb_aot_f64_bits
T et_cb_aot_index_create_from_artifact
T et_cb_aot_index_create_literal_choices
T et_cb_aot_index_destroy
T et_cb_aot_index_eos_token_id
T et_cb_aot_index_live_states
T et_cb_aot_index_num_states
T et_cb_aot_index_start_state
T et_cb_aot_index_vocab_size
T et_cb_aot_load_f32
T et_cb_aot_load_u8
T et_cb_aot_step
T et_cb_aot_store_f32
T et_cb_aot_store_u8
EOF
nm -g --defined-only "${cb_dir}/libeshkol_transformer_constrained_beam_aot.a" |
  awk 'NF >= 3 {print $(NF-1), $NF}' | LC_ALL=C sort \
  > "${scratch}/actual-bridge-exports"
diff -u "${scratch}/expected-bridge-exports" "${scratch}/actual-bridge-exports"

"${CC}" "${archive_cflags[@]}" -c native/constrained_beam_eshkol_bridge.c \
  -o "${scratch}/bridge.o"
bridge_imports="$(nm -u "${scratch}/bridge.o" | awk 'NF {print $NF}')"
while IFS= read -r symbol; do
  case "${symbol}" in
    ''|__stack_chk_fail|_GLOBAL_OFFSET_TABLE_|\
    bcmp|calloc|free|memcmp|memcpy|\
    et_constrained_beam_step_v1|\
    et_cd_dfa_compile_literal_choices|et_cd_dfa_destroy|et_cd_dfa_parse|\
    et_cd_vocab_index_build|et_cd_vocab_index_destroy|et_cd_vocab_index_info_get) ;;
    *) printf 'unexpected constrained beam bridge dependency: %s\n' "${symbol}" >&2; exit 1 ;;
  esac
done <<< "${bridge_imports}"

core_sha="$(sha256sum "${cb_dir}/libeshkol_transformer_constrained_beam.a" | awk '{print $1}')"
bridge_sha="$(sha256sum "${cb_dir}/libeshkol_transformer_constrained_beam_aot.a" | awk '{print $1}')"
printf 'CONSTRAINED_BEAM deterministic archives and symbol audit: PASS (core=%s bridge=%s)\n' \
  "${core_sha}" "${bridge_sha}"

archives=(
  "${cb_dir}/libeshkol_transformer_constrained_beam_aot.a"
  "${cb_dir}/libeshkol_transformer_constrained_beam.a"
  "${scratch}/dep-libs/libeshkol_transformer_beam_search_aot.a"
  "${scratch}/dep-libs/libeshkol_transformer_beam_search.a"
  "${scratch}/dep-libs/libeshkol_transformer_constrained_decode.a"
)

# 3. C++17 header compilation and archive linkage check (-O2).
"${CXX}" "${cppflags[@]}" -O2 "${scratch}/header_cb_cpp.cpp" \
  "${archives[@]}" -lm -o "${scratch}/header_cb_cpp"
"${scratch}/header_cb_cpp"
printf 'CONSTRAINED_BEAM C++17 header and linkage: PASS\n'

# 4. Native C11 core + bridge tests (-O2, with zero-alloc trap during et_cb_aot_step).
"${CC}" "${cflags[@]}" -O2 tests/constrained_beam/test_constrained_beam_native.c \
  "${cb_dir}/libeshkol_transformer_constrained_beam.a" \
  "${scratch}/dep-libs/libeshkol_transformer_beam_search.a" \
  "${scratch}/dep-libs/libeshkol_transformer_constrained_decode.a" \
  -lm -o "${scratch}/step-test"
"${scratch}/step-test"

"${CC}" "${cflags[@]}" -O2 -DET_CB_WRAP_ALLOC \
  tests/constrained_beam/test_constrained_beam_bridge.c \
  "${archives[@]}" "${wrap[@]}" -lm -o "${scratch}/bridge-test"
"${scratch}/bridge-test" >"${scratch}/c_oracle.stdout"
cat "${scratch}/c_oracle.stdout"

# 5. Native C11 core, bridge, and C++17 header under ASan/UBSan/LSan.
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1

san_srcs=(
  native/constrained_beam_eshkol_bridge.c
  native/constrained_beam.c
  native/beam_search_eshkol_bridge.c
  native/beam_search.c
  native/constrained_decode.c
)
"${CC}" "${cflags[@]}" "${san[@]}" tests/constrained_beam/test_constrained_beam_native.c \
  native/constrained_beam.c native/beam_search.c native/constrained_decode.c \
  -lm -o "${scratch}/step-test-san"
"${scratch}/step-test-san"

"${CC}" "${cflags[@]}" "${san[@]}" tests/constrained_beam/test_constrained_beam_bridge.c \
  "${san_srcs[@]}" -lm -o "${scratch}/bridge-test-san"
"${scratch}/bridge-test-san" >"${scratch}/c_oracle.san.stdout"
cmp -- "${scratch}/c_oracle.stdout" "${scratch}/c_oracle.san.stdout"

for src in "${san_srcs[@]}"; do
  base="$(basename -- "${src}" .c)"
  "${CC}" "${cflags[@]}" "${san[@]}" -c "${src}" -o "${scratch}/${base}.san.o"
done
"${CXX}" "${cppflags[@]}" "${san[@]}" "${scratch}/header_cb_cpp.cpp" \
  "${scratch}/constrained_beam_eshkol_bridge.san.o" \
  "${scratch}/constrained_beam.san.o" \
  "${scratch}/beam_search_eshkol_bridge.san.o" \
  "${scratch}/beam_search.san.o" \
  "${scratch}/constrained_decode.san.o" \
  -lm -o "${scratch}/header_cb_cpp.san"
"${scratch}/header_cb_cpp.san"
printf 'CONSTRAINED_BEAM ASan/UBSan/LSan tests: PASS\n'

# 6. Compiled Eshkol AOT driver compiled TWICE from fresh dirs (byte-identical ELF).
for run in 1 2; do
  run_dir="${scratch}/esk-run-${run}"
  mkdir -p "${run_dir}/cache" "${run_dir}/out" "${run_dir}/libs"
  build_cb_archives "${run_dir}/libs"
  bash scripts/build-beam-search.sh "${run_dir}/libs" >/dev/null
  bash scripts/build-constrained-decode.sh "${run_dir}/libs" >/dev/null
  diagnostic="${run_dir}/compile.log"
  if ! (
    cd "${run_dir}/out"
    timeout --foreground --kill-after=5s 120s \
      env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
      ESHKOL_JIT_CACHE=0 XDG_CACHE_HOME="${run_dir}/cache" \
      "${runner}" --strict-types --optimize 0 --no-stdlib \
        -L "${run_dir}/libs" \
        --lib eshkol_transformer_constrained_beam_aot \
        --lib eshkol_transformer_constrained_beam \
        --lib eshkol_transformer_beam_search_aot \
        --lib eshkol_transformer_beam_search \
        --lib eshkol_transformer_constrained_decode \
        "${PROJECT_ROOT}/tests/constrained_beam/test_constrained_beam_aot.esk" \
        -o constrained-beam-aot >"${diagnostic}" 2>&1
  ) || [[ ! -x "${run_dir}/out/constrained-beam-aot" ]] || grep -Fq 'ERROR:' "${diagnostic}"; then
    die "Constrained Beam AOT Eshkol compilation ${run} failed"
  fi
  diagnostic="${run_dir}/run.stderr"
  timeout --foreground --kill-after=5s 60s "${run_dir}/out/constrained-beam-aot" \
    >"${run_dir}/run.stdout" 2>"${diagnostic}" || {
    cat "${run_dir}/run.stdout" >&2
    die "compiled Constrained Beam AOT executable failed on run ${run}"
  }
  [[ ! -s "${diagnostic}" ]] || die "compiled Constrained Beam AOT emitted stderr"
done
diagnostic=''

elf1="${scratch}/esk-run-1/out/constrained-beam-aot"
elf2="${scratch}/esk-run-2/out/constrained-beam-aot"
readelf -h "${elf1}" >/dev/null
cmp -- "${elf1}" "${elf2}"
cmp -- "${scratch}/esk-run-1/run.stdout" "${scratch}/esk-run-2/run.stdout"

# 7. Verify bit-exact IEEE-754 binary64 score parity against native C oracle.
grep -E '^(CROSS_ROW|PROMPT_REP) ' "${scratch}/c_oracle.stdout" > "${scratch}/oracle_parity.txt"
grep -E '^(CROSS_ROW|PROMPT_REP) ' "${scratch}/esk-run-1/run.stdout" > "${scratch}/aot_parity.txt"
diff -u "${scratch}/oracle_parity.txt" "${scratch}/aot_parity.txt"

awk '
  $1 == "CROSS_ROW" { ++cr; next }
  $1 == "PROMPT_REP" { ++pr; next }
  $0 == "CB_AOT_NEGATIVES PASS" { ++neg; next }
  $0 == "CB_AOT_SUMMARY PASS" { ++sum; next }
  { exit 1 }
  END {
    if (cr != 1 || pr != 1 || neg != 1 || sum != 1)
      exit 1
  }
' "${scratch}/esk-run-1/run.stdout" || {
  cat "${scratch}/esk-run-1/run.stdout" >&2
  die "invalid Constrained Beam AOT output trace"
}

cat "${scratch}/esk-run-1/run.stdout"
elf_sha="$(sha256sum "${elf1}" | awk '{print $1}')"
printf 'CONSTRAINED_BEAM AOT two fresh compilations, byte-identical ELF SHA-256: %s PASS\n' "${elf_sha}"
printf 'CONSTRAINED_BEAM AOT C-oracle bit-exact score parity: PASS\n'
