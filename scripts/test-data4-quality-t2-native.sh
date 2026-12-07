#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 0 ]]; then
  printf 'usage: %s\n' "$0" >&2
  exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
export LC_ALL=C

if [[ -z "${CC:-}" ]]; then
  if command -v clang-21 >/dev/null 2>&1; then
    CC=clang-21
  elif command -v clang >/dev/null 2>&1; then
    CC=clang
  else
    CC=cc
  fi
fi

if ! command -v "${CC}" >/dev/null 2>&1; then
  printf 'error: required C compiler not found: %s\n' "${CC}" >&2
  exit 1
fi

scratch="$(mktemp -d "${TMPDIR:-/tmp}/eshkol-data4q-t2n-native.XXXXXX")"
active_stderr=''
cleanup() {
  local status=$?
  if [[ "${status}" != 0 && -n "${active_stderr}" && -s "${active_stderr}" ]]; then
    cat "${active_stderr}" >&2
  fi
  rm -rf -- "${scratch}"
}
trap cleanup EXIT

common_flags=(
  -std=c11 -Wall -Wextra -Werror -Wpedantic
  -fno-fast-math -ffp-contract=off -fno-lto
  -frounding-math -fexcess-precision=standard
  -fstack-protector-all -fno-common
  -I "${root}/include" -I "${root}/native"
)
witness_extra_flags=(-Wconversion -Wsign-conversion -Wshadow)

native_sources=(
  native/data4_pipeline.c
  native/t2_bpe_trainer.c
  native/data_io.c
  native/d2_native.c
  native/i64_tensor.c
  native/kernel_abi.c
)
witness_source="tests/data4/test_data4_quality_t2_native.c"

build_binary() {
  local mode="$1"
  local out_bin="$2"
  local obj_dir="${scratch}/obj-${mode}"
  mkdir -p -- "${obj_dir}"

  local mode_flags=()
  if [[ "${mode}" == normal ]]; then
    mode_flags=(-O2)
  else
    mode_flags=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
  fi

  local objects=()
  local src base obj
  for src in "${native_sources[@]}"; do
    base="${src##*/}"
    obj="${obj_dir}/${base%.c}.o"
    "${CC}" "${common_flags[@]}" "${mode_flags[@]}" -c "${src}" -o "${obj}"
    objects+=("${obj}")
  done

  local witness_obj="${obj_dir}/test_data4_quality_t2_native.o"
  "${CC}" "${common_flags[@]}" "${witness_extra_flags[@]}" "${mode_flags[@]}" \
    -c "${witness_source}" -o "${witness_obj}"
  objects+=("${witness_obj}")

  "${CC}" "${mode_flags[@]}" -fno-lto "${objects[@]}" -lm -o "${out_bin}"
}

opt_bin="${scratch}/data4q_t2n_native_opt"
san_bin="${scratch}/data4q_t2n_native_san"
build_binary normal "${opt_bin}"
build_binary sanitize "${san_bin}"

active_stderr="${scratch}/normal.stderr"
"${opt_bin}" "${scratch}/work-normal" \
  >"${scratch}/normal.stdout" 2>"${scratch}/normal.stderr"
active_stderr="${scratch}/repeat.stderr"
"${opt_bin}" "${scratch}/work-repeat" \
  >"${scratch}/repeat.stdout" 2>"${scratch}/repeat.stderr"
active_stderr="${scratch}/san.stderr"
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "${san_bin}" "${scratch}/work-san" \
  >"${scratch}/san.stdout" 2>"${scratch}/san.stderr"
active_stderr=''

for tag in normal repeat san; do
  if [[ -s "${scratch}/${tag}.stderr" ]]; then
    printf 'error: non-empty stderr on %s run:\n' "${tag}" >&2
    cat "${scratch}/${tag}.stderr" >&2
    exit 1
  fi
done

cmp "${scratch}/normal.stdout" "${scratch}/repeat.stdout"
cmp "${scratch}/normal.stdout" "${scratch}/san.stdout"

for rel in run-a/quality_report.tsv run-a/tokenizer.etbpe run-a/corpus/manifest.etm; do
  cmp "${scratch}/work-normal/${rel}" "${scratch}/work-repeat/${rel}"
  cmp "${scratch}/work-normal/${rel}" "${scratch}/work-san/${rel}"
done
for shard in "${scratch}/work-normal/run-a/corpus"/shard-*.ets; do
  leaf="${shard##*/}"
  cmp "${shard}" "${scratch}/work-repeat/run-a/corpus/${leaf}"
  cmp "${shard}" "${scratch}/work-san/run-a/corpus/${leaf}"
done

cat "${scratch}/normal.stdout"
printf 'DATA4Q-T2N-NATIVE-PASS: cc=%s modes=normal,repeat,asan+ubsan+lsan parity=BYTE_IDENTICAL\n' "${CC}"
