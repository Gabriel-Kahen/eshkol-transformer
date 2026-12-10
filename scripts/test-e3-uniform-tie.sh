#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
verify_toolchain
for command in ar awk cmp diff env grep python3 realpath strings tail timeout; do
  require_command "${command}"
done
[[ $# -le 1 ]] || die "usage: $0 [FRESH_OUTPUT_DIRECTORY]"
out="$(realpath -m -- "${1:-$(project_build_dir)/e3-uniform-tie}")"
[[ ! -e "${out}" && ! -L "${out}" ]] ||
  die "E3 uniform output directory must be fresh"
mkdir -p "${out}"
q0_python="${Q0_PYTHON:-}"
[[ "${q0_python}" == /* && -x "${q0_python}" ]] ||
  die "E3 uniform proof requires absolute pinned Q0_PYTHON"
versions="$(ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE \
  "${q0_python}" -B - <<'PY'
import platform, torch
print(platform.python_version())
print(torch.__version__)
PY
)"
[[ "${versions}" == $'3.14.6\n2.13.0+cpu' ]] ||
  die "E3 uniform oracle versions are not pinned: ${versions//$'\n'/ }"
for copy in a b; do
  ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE "${q0_python}" -B \
    -m tests.e3_reference.uniform_tie \
    --output "${out}/fixture-${copy}" \
    --reference "${out}/reference-${copy}.json" \
    >"${out}/reference-${copy}.stdout" \
    2>"${out}/reference-${copy}.stderr"
done
diff -r "${out}/fixture-a" "${out}/fixture-b"
cmp "${out}/reference-a.json" "${out}/reference-b.json"

# The canonical private package must retain its own exact output boundary.
"${PROJECT_ROOT}/scripts/build-e3-private.sh" "${out}/canonical" \
  >"${out}/canonical.stdout" 2>"${out}/canonical.stderr"
"${PROJECT_ROOT}/scripts/test-e3-private-package.sh" "${out}/canonical" \
  >"${out}/canonical-check.stdout" 2>"${out}/canonical-check.stderr"
if grep -F 'E3ROW' \
    "${out}/canonical/e3_private_package.o.evidence/strings.txt" >/dev/null; then
  die "uniform frame observer leaked into the canonical private object"
fi
prefix="${PROJECT_ROOT}/tests/e3_private/uniform_package"
for variant in a b last-tie sanitized; do
  mode="${variant}"
  case "${variant}" in a|b) mode=normal ;; sanitized) mode=sanitize ;; esac
  "${PROJECT_ROOT}/scripts/build-e3-uniform-test.sh" \
    "${out}/package-${variant}" "${mode}" \
    >"${out}/package-${variant}.stdout" \
    2>"${out}/package-${variant}.stderr"
  evidence="${out}/package-${variant}/e3_uniform_package.o.evidence"
  for pair in defined_symbols:global-defined public_exports:package-exports \
      public_strings:public-strings source_closure:source-closure \
      native_source_closure:native-source-closure native_objects:native-objects; do
    expected=${pair%%:*}; actual=${pair#*:}
    cmp "${prefix}_${expected}.txt" "${evidence}/${actual}.txt"
  done
  if [[ "${variant}" != sanitized ]]; then
    cmp "${prefix}_undefined_symbols.txt" "${evidence}/undefined.txt"
  fi
  grep -F 'E3ROW' "${evidence}/strings.txt" >/dev/null ||
    die "uniform frame observer is absent from ${variant}"
  awk '$5 != "LOCAL" && $8 ~ /^et_i2_test_/ { print; escaped = 1 }
       END { exit escaped }' "${evidence}/readelf-symbols.txt" ||
    die "I2 fault hooks escaped uniform package localization"
done
generated="${out}/.e3-uniform-generated/source/e3_d2_dataset.esk"
for variant in a b; do
  object="${out}/package-${variant}/e3_uniform_package.o"
  strings -a "${object}" | grep -Fx "${generated}" >/dev/null ||
    die "uniform ${variant} object omitted its stable generated source"
  if strings -a "${object}" | grep -F '/eshkol-transformer-e1b.' >/dev/null; then
    die "uniform ${variant} object retained a random generated source path"
  fi
done
cmp "${out}/package-a/e3_uniform_package.o" \
    "${out}/package-b/e3_uniform_package.o"
cmp "${out}/package-a/libeshkol_transformer_e3_uniform.a" \
    "${out}/package-b/libeshkol_transformer_e3_uniform.a"
cmp "${out}/package-a/e3_uniform_package.o.evidence/private.d" \
    "${out}/package-b/e3_uniform_package.o.evidence/private.d"
diff -r "${out}/package-a/e3_uniform_package.o.evidence/native-depfiles" \
        "${out}/package-b/e3_uniform_package.o.evidence/native-depfiles"

provenance="$(eshkol_build_dir)/eshkol-transformer-provenance.tsv"
cxx="$(tsv_value "${provenance}" cxx_path)"
runner="$(eshkol_build_dir)/eshkol-run"
cat >"${out}/cxx-sanitized" <<WRAPPER
#!/usr/bin/env bash
exec $(printf '%q' "${cxx}") -fsanitize=address,undefined \
  -fno-omit-frame-pointer "\$@"
WRAPPER
chmod 0500 "${out}/cxx-sanitized"
compiler_timeout="${E3_COMPILER_TIMEOUT_SECONDS:-900}"
[[ "${compiler_timeout}" =~ ^[1-9][0-9]*$ ]] ||
  die "E3 uniform compiler timeout must be positive"
for variant in a b last-tie sanitized; do
  cxx_selected="${cxx}"
  if [[ "${variant}" == sanitized ]]; then
    cxx_selected="${out}/cxx-sanitized"
  fi
  env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH -u OBJC_INCLUDE_PATH \
    -u DEPENDENCIES_OUTPUT -u SUNPRO_DEPENDENCIES -u GCC_EXEC_PREFIX \
    -u COMPILER_PATH -u LIBRARY_PATH -u CLANG_CONFIG_FILE \
    -u CCC_OVERRIDE_OPTIONS -u CCC_CC -u CCC_CXX \
    -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR ESHKOL_JIT_CACHE=0 \
    XDG_CACHE_HOME="${out}/cache-${variant}" ESHKOL_LIB_DIR="${PROJECT_ROOT}/lib" \
    ESHKOL_CXX_COMPILER="${cxx_selected}" \
    timeout --foreground --signal=TERM --kill-after=5s "${compiler_timeout}s" \
    "${runner}" --strict-types --no-stdlib -O 2 \
      -L "${out}/package-${variant}" --lib eshkol_transformer_e3_uniform \
      "${PROJECT_ROOT}/tests/e3_private/uniform_runtime.esk" \
      -o "${out}/runtime-${variant}" \
      >"${out}/compile-${variant}.stdout" \
      2>"${out}/compile-${variant}.stderr"
done
cmp "${out}/runtime-a" "${out}/runtime-b"

run_case() {
  local variant=$1 runtime=$1 case_name=uniform-zero poison=0
  if [[ "${variant}" == poison ]]; then runtime=a; poison=1; fi
  if [[ "${variant}" == last-tie ]]; then case_name=uniform-zero-last-tie; fi
  if [[ "${variant}" == sanitized ]]; then
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1 ESHKOL_ARENA_POISON=1 \
      timeout --foreground --signal=TERM --kill-after=5s 900s \
      "${out}/runtime-${runtime}" "${case_name}" \
      "${out}/fixture-a/uniform-zero" \
      "${out}/fixture-a/zero-state.etcp" \
      "${out}/fixture-a/bad-checksum.etcp" \
      "${out}/fixture-a/bad-provider.etcp" \
      "${out}/fixture-a/bad-shape.etcp" \
      "${out}/fixture-a/bad-tie.etcp" \
      >"${out}/run-${variant}.stdout" 2>"${out}/run-${variant}.stderr"
  else
    ESHKOL_ARENA_POISON="${poison}" \
      timeout --foreground --signal=TERM --kill-after=5s 900s \
      "${out}/runtime-${runtime}" "${case_name}" \
      "${out}/fixture-a/uniform-zero" \
      "${out}/fixture-a/zero-state.etcp" \
      "${out}/fixture-a/bad-checksum.etcp" \
      "${out}/fixture-a/bad-provider.etcp" \
      "${out}/fixture-a/bad-shape.etcp" \
      "${out}/fixture-a/bad-tie.etcp" \
      >"${out}/run-${variant}.stdout" 2>"${out}/run-${variant}.stderr"
  fi
  [[ ! -s "${out}/run-${variant}.stderr" ]] ||
    die "compiled uniform ${variant} emitted runtime diagnostics"
  python3 -B -m tests.e3_private.parse_uniform_observation \
    --stdout "${out}/run-${variant}.stdout" --batch-count 3 \
    --reference "${out}/reference-a.json" \
    --observed "${out}/observed-${variant}.json" \
    --roles "${out}/roles-${variant}.tsv"
}

for variant in a b poison sanitized last-tie; do
  run_case "${variant}"
done
cmp "${out}/run-a.stdout" "${out}/run-b.stdout"
cmp "${out}/run-a.stdout" "${out}/run-poison.stdout"
for variant in a b poison sanitized; do
  ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE "${q0_python}" -B \
    -m tests.e3_native_parity.verify_observation \
    --reference "${out}/reference-a.json" --case uniform-zero \
    --observed "${out}/observed-${variant}.json" \
    --roles "${out}/roles-${variant}.tsv" \
    --transcript "${out}/transcript-${variant}.json" \
    >"${out}/verify-${variant}.stdout" 2>"${out}/verify-${variant}.stderr"
done
cmp "${out}/transcript-a.json" "${out}/transcript-b.json"
cmp "${out}/transcript-a.json" "${out}/transcript-poison.json"
cmp "${out}/transcript-a.json" "${out}/transcript-sanitized.json"
cmp "${out}/roles-a.tsv" "${out}/roles-last-tie.tsv"
python3 -B - "${out}/observed-a.json" "${out}/observed-last-tie.json" <<'PY'
import json
from pathlib import Path
import sys

from tests.e3_private.parse_uniform_observation import compare_last_tie

compare_last_tie(*(json.loads(Path(name).read_bytes()) for name in sys.argv[1:]))
PY
verify_status=0
ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE "${q0_python}" -B \
  -m tests.e3_native_parity.verify_observation \
  --reference "${out}/reference-a.json" --case uniform-zero \
  --observed "${out}/observed-last-tie.json" \
  --roles "${out}/roles-last-tie.tsv" \
  --transcript "${out}/transcript-last-tie.json" \
  >"${out}/verify-last-tie.stdout" 2>"${out}/verify-last-tie.stderr" || verify_status=$?
printf '%d\n' "${verify_status}" >"${out}/verify-last-tie.exit"
[[ "${verify_status}" == 1 && ! -s "${out}/verify-last-tie.stdout" ]] ||
  die "last-tie verifier did not return the expected failure"
[[ ! -e "${out}/transcript-last-tie.json" && ! -L "${out}/transcript-last-tie.json" ]] ||
  die "failed last-tie mutant published a transcript"
expected_failure='tests.e3_reference.transcript.TranscriptError: batches[0].correct_f32: target/argmax wiring mismatch'
[[ "$(tail -n 1 "${out}/verify-last-tie.stderr")" == "$expected_failure" ]] ||
  die "last-tie mutant failed outside the first correctness assertion"
printf 'E3 compiled zero-state uniform tie transcript and mutant passed\n'
