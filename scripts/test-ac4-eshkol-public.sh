#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${script_dir}/common.sh"

cd "${PROJECT_ROOT}"
export LC_ALL=C

if [[ -z "${ESHKOL_SOURCE_DIR:-}" && ! -d "${PROJECT_ROOT}/.deps/eshkol-src" && -d "/tc/src" ]]; then
  export ESHKOL_SOURCE_DIR="/tc/src"
fi
if [[ -z "${ESHKOL_BUILD_DIR:-}" && ! -d "${PROJECT_ROOT}/.deps/eshkol-build" && -d "/tc/build" ]]; then
  export ESHKOL_BUILD_DIR="/tc/build"
fi

for cmd in ar awk cmp grep mktemp nm readelf sha256sum timeout; do
  require_command "${cmd}"
done
verify_toolchain

provenance="$(eshkol_build_dir)/eshkol-transformer-provenance.tsv"
export CC="${CC:-$(tsv_value "${provenance}" cc_path)}"
export CXX="${CXX:-$(tsv_value "${provenance}" cxx_path)}"
runner="$(eshkol_build_dir)/eshkol-run"
runtime_archive="$(eshkol_build_dir)/libeshkol-runtime.a"
[[ -r "${runtime_archive}" ]] || die "Eshkol runtime archive missing at ${runtime_archive}"

git_before=""
if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git_before="$(git status --porcelain --untracked-files=all)"
fi

scratch="$(mktemp -d)"
diagnostic=""
cleanup() {
  local status=$?
  if [[ "${status}" != 0 && -n "${diagnostic}" && -s "${diagnostic}" ]]; then
    cat "${diagnostic}" >&2
  fi
  rm -rf -- "${scratch}"
}
trap cleanup EXIT

warnings=(-Wall -Wextra -Werror -Wpedantic)
cflags=(
  -std=c11 "${warnings[@]}"
  -ffp-contract=off -fexcess-precision=standard -fno-fast-math -frounding-math
  -fstack-protector-all -fPIC
  "-ffile-prefix-map=${PROJECT_ROOT}=."
  -I "${PROJECT_ROOT}/include"
)
san_flags=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
c_sources=(
  native/ac4_eshkol_bridge.c
  native/ac4_checkpointing.c
  native/mod5_primitives_provider.c
  native/kernel_abi.c
)

# 1. Build bridge archive once for C++17 linkage and symbol audit.
build_bridge_archive() {
  local out_dir="$1"
  mkdir -p -- "${out_dir}"
  local objs=()
  for src in "${c_sources[@]}"; do
    local base
    base="$(basename -- "${src}" .c)"
    "${CC}" "${cflags[@]}" -O2 -c "${PROJECT_ROOT}/${src}" -o "${out_dir}/${base}.o"
    objs+=("${out_dir}/${base}.o")
  done
  ar rcsD "${out_dir}/libeshkol_ac4_eshkol_bridge.a" "${objs[@]}"
}

build_bridge_archive "${scratch}/audit-libs"

# Audit exact defined global exports on ac4_eshkol_bridge.o.
cat > "${scratch}/expected-bridge-exports" <<'EOF'
T et_ac4_eshkol_live_handle_count
T et_ac4_eshkol_plan_activation_peak_bytes
T et_ac4_eshkol_plan_replay_forwards
T et_ac4_eshkol_plan_workspace
T et_ac4_eshkol_plan_workspace_bytes
T et_ac4_eshkol_session_activation_peak_bytes
T et_ac4_eshkol_session_create
T et_ac4_eshkol_session_destroy
T et_ac4_eshkol_session_last_loss_bits
T et_ac4_eshkol_session_last_replays
T et_ac4_eshkol_session_param_bits
T et_ac4_eshkol_session_param_count
T et_ac4_eshkol_session_set_activation_cap
T et_ac4_eshkol_session_step
T et_ac4_eshkol_session_workspace_bytes
EOF
nm -g --defined-only "${scratch}/audit-libs/ac4_eshkol_bridge.o" |
  awk 'NF >= 2 {print $(NF-1), $NF}' | LC_ALL=C sort \
  > "${scratch}/actual-bridge-exports"
cmp -- "${scratch}/expected-bridge-exports" "${scratch}/actual-bridge-exports" \
  || die "unexpected global exports in ac4_eshkol_bridge.o"

# C++17 header syntax, standard-layout, and archive linkage check.
"${CXX}" -std=c++17 "${warnings[@]}" -I "${PROJECT_ROOT}/include" \
  -x c++ - -x none "${scratch}/audit-libs/libeshkol_ac4_eshkol_bridge.a" -lm \
  -o "${scratch}/cpp17_check" <<'CPP'
#include "eshkol_transformer/ac4_eshkol_bridge.h"
#include <cstring>
#include <type_traits>
static_assert(ET_AC4_ESHKOL_BRIDGE_ABI_MAJOR == 1u);
static_assert(ET_AC4_ESHKOL_OK == 0);
static_assert(ET_AC4_ESHKOL_ERR_ACTIVATION_LIMIT == -5);
static_assert(ET_AC4_ESHKOL_ERR_INVALID_HANDLE == -10);
static_assert(std::is_standard_layout_v<et_ac4_memory_v1>);
int main() {
  et_ac4_memory_v1 m3_none{}, m3_rg{}, m16_none{}, m16_rg{}, sentinel{};
  std::memset(&sentinel, 0x5a, sizeof(sentinel));
  et_ac4_memory_v1 untouched = sentinel;
  if (et_ac4_eshkol_plan_workspace(3, 2, ET_AC4_POLICY_NONE, 0, &m3_none) != 0)
    return 1;
  if (et_ac4_eshkol_plan_workspace(3, 2, ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS, 2, &m3_rg) != 0)
    return 1;
  if (et_ac4_eshkol_plan_workspace(16, 2, ET_AC4_POLICY_NONE, 0, &m16_none) != 0)
    return 1;
  if (et_ac4_eshkol_plan_workspace(16, 2, ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS, 16, &m16_rg) != 0)
    return 1;
  if (m3_none.workspace_bytes != 11712u || m3_rg.workspace_bytes != 5056u)
    return 1;
  if (m16_none.workspace_bytes != 57472u || m16_rg.workspace_bytes != 4864u)
    return 1;
  if (et_ac4_eshkol_plan_workspace(3, 2, 99, 0, &untouched) != ET_AC4_ESHKOL_ERR_INVALID_ARG)
    return 1;
  if (std::memcmp(&untouched, &sentinel, sizeof(sentinel)) != 0)
    return 1;
  return et_ac4_eshkol_live_handle_count() == 0 ? 0 : 1;
}
CPP
"${scratch}/cpp17_check"

# 2. Compile and run tests/ac4/test_ac4_eshkol_public.esk TWICE from fresh dirs
#    (normal + repeat), proving lib/transformer/checkpointing.esk import and
#    byte-identical ELF and stdout.
for run in 1 2; do
  run_dir="${scratch}/run-${run}"
  mkdir -p -- "${run_dir}/cache" "${run_dir}/libs" "${run_dir}/out"
  build_bridge_archive "${run_dir}/libs"

  diagnostic="${run_dir}/dep.log"
  timeout --foreground --kill-after=5s 90s \
    env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
    ESHKOL_JIT_CACHE=0 XDG_CACHE_HOME="${run_dir}/cache" \
    "${runner}" --strict-types --optimize 0 --no-stdlib \
      -I "${PROJECT_ROOT}/lib" \
      --emit-depfile "${run_dir}/out/test_ac4_eshkol_public.d" \
      --emit-object \
      "${PROJECT_ROOT}/tests/ac4/test_ac4_eshkol_public.esk" \
      -o "${run_dir}/out/test_ac4_eshkol_public.o" >"${diagnostic}" 2>&1
  grep -F 'lib/transformer/checkpointing.esk' "${run_dir}/out/test_ac4_eshkol_public.d" >/dev/null \
    || die "depfile did not prove compilation of lib/transformer/checkpointing.esk"

  diagnostic="${run_dir}/compile.log"
  (
    cd "${run_dir}/out"
    timeout --foreground --kill-after=5s 90s \
      env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
      ESHKOL_JIT_CACHE=0 XDG_CACHE_HOME="${run_dir}/cache" \
      "${runner}" --strict-types --optimize 0 --no-stdlib \
        -I "${PROJECT_ROOT}/lib" \
        -L "${run_dir}/libs" \
        --lib eshkol_ac4_eshkol_bridge \
        "${PROJECT_ROOT}/tests/ac4/test_ac4_eshkol_public.esk" \
        -o test_ac4_eshkol_public >"${diagnostic}" 2>&1
  )
  [[ -x "${run_dir}/out/test_ac4_eshkol_public" ]] \
    || die "compiled AC4 Eshkol public executable missing on run ${run}"
  ! grep -Fq 'ERROR:' "${diagnostic}" \
    || die "AC4 Eshkol compilation emitted ERROR on run ${run}"

  diagnostic="${run_dir}/run.stderr"
  timeout --foreground --kill-after=5s 60s \
    "${run_dir}/out/test_ac4_eshkol_public" \
    >"${run_dir}/run.stdout" 2>"${diagnostic}" \
    || { cat "${run_dir}/run.stdout" >&2; die "AC4 Eshkol AOT binary failed on run ${run}"; }
  [[ ! -s "${diagnostic}" ]] || die "AC4 Eshkol AOT binary emitted non-empty stderr on run ${run}"
done
diagnostic=""

readelf -h "${scratch}/run-1/out/test_ac4_eshkol_public" >/dev/null
cmp -- "${scratch}/run-1/out/test_ac4_eshkol_public" "${scratch}/run-2/out/test_ac4_eshkol_public"
cmp -- "${scratch}/run-1/run.stdout" "${scratch}/run-2/run.stdout"

# 3. ASan + UBSan + LSan mode: link compiled Eshkol AOT object with sanitized
#    C11 bridge + AC4 + MOD5 + kernel ABI + libeshkol-runtime.a.
san_dir="${scratch}/san"
mkdir -p -- "${san_dir}"
san_objs=()
for src in "${c_sources[@]}"; do
  base="$(basename -- "${src}" .c)"
  "${CC}" "${cflags[@]}" "${san_flags[@]}" -c "${PROJECT_ROOT}/${src}" -o "${san_dir}/${base}.san.o"
  san_objs+=("${san_dir}/${base}.san.o")
done

diagnostic="${san_dir}/link.log"
"${CXX}" "${san_flags[@]}" \
  "${scratch}/run-1/out/test_ac4_eshkol_public.o" \
  "${san_objs[@]}" \
  "${runtime_archive}" \
  -pthread -ldl -lm \
  -o "${san_dir}/test_ac4_eshkol_public.san" >"${diagnostic}" 2>&1

diagnostic="${san_dir}/run.stderr"
ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=1" \
UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
  timeout --foreground --kill-after=5s 60s \
  "${san_dir}/test_ac4_eshkol_public.san" \
  >"${san_dir}/run.stdout" 2>"${diagnostic}" \
  || { cat "${san_dir}/run.stdout" >&2; die "AC4 Eshkol AOT ASan+UBSan+LSan binary failed"; }
[[ ! -s "${diagnostic}" ]] || die "AC4 Eshkol AOT ASan+UBSan+LSan binary emitted non-empty stderr"
diagnostic=""

cmp -- "${scratch}/run-1/run.stdout" "${san_dir}/run.stdout"

# 4. Validate exact structured stdout trace.
awk '
  $0 == "AC4_ESHKOL PLAN L3=11712->5056 L16=57472->4864 policies=5 status=PASS" { ++plan_ok; next }
  $1 == "AC4_ESHKOL" && $2 == "TRAIN_PARITY" {
    if (NF != 10) exit 1
    if ($3 != "steps=4" || $4 != "params=1200") exit 1
    if ($5 !~ /^changed=[1-9][0-9]*$/) exit 1
    if ($6 != "ws_none=11712" || $7 != "ws_replay=5056" || $8 != "replays=8") exit 1
    if ($9 != "cap_reject_retry=PASS" || $10 != "status=PASS") exit 1
    ++train_ok; next
  }
  $0 == "AC4_ESHKOL NEGATIVE_AND_TEARDOWN live_handles=0 status=PASS" { ++neg_ok; next }
  $0 == "AC4_ESHKOL SUMMARY status=PASS" { ++sum_ok; next }
  { exit 1 }
  END {
    if (plan_ok != 1 || train_ok != 1 || neg_ok != 1 || sum_ok != 1) exit 1
  }
' "${scratch}/run-1/run.stdout" || {
  cat "${scratch}/run-1/run.stdout" >&2
  die "unexpected AC4 Eshkol AOT output trace"
}

if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git_after="$(git status --porcelain --untracked-files=all)"
  [[ "${git_before}" == "${git_after}" ]] || die "git working tree dirtied by test runner"
fi

cat "${scratch}/run-1/run.stdout"
elf_sha="$(sha256sum "${scratch}/run-1/out/test_ac4_eshkol_public" | awk '{print $1}')"
printf 'AC4-ESHKOL-PUBLIC-PASS: transformer.checkpointing (19 exports) L3=11712->5056B L16=57472->4864B 4-step-1200p-bitwise-parity cap-reject-retry normal=repeat=ASan+UBSan+LSan elf_sha256=%s\n' "${elf_sha}"
