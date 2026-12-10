#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
source "${PROJECT_ROOT}/scripts/e3-m2-numerical-controls.sh"
m1_only=0
second_only=0
gate_name=e3-numerical-transcript
case "${1:-}" in
  --m1) m1_only=1; gate_name=e3-numerical-m1; shift ;;
  --second-normalization) second_only=1; gate_name=e3-numerical-second-normalization; shift ;;
  --*) die "unknown numerical gate: $1" ;;
esac
[[ $# -le 1 ]] || die "usage: $0 [--m1|--second-normalization] [FRESH_OUTPUT_DIRECTORY]"
for command in ar cmp diff env grep python3 realpath strings tail timeout; do require_command "${command}"; done
out="$(realpath -m -- "${1:-$(project_build_dir)/${gate_name}}")"
[[ ! -e "${out}" ]] || die "E3 numerical output directory must be fresh"
if (( m1_only )); then
  python3 -B - "${TMPDIR:-/tmp}" "${out}" <<'PY'
import os
from pathlib import Path
import sys

temporary, output = map(Path, sys.argv[1:])
if not temporary.is_dir():
    raise SystemExit(f"E3 M1 temporary directory does not exist: {temporary}")
while not output.is_dir():
    output = output.parent
for directory in (temporary, output):
    scratch = os.statvfs(directory)
    available = scratch.f_bavail * scratch.f_frsize
    if available < 32 * 1024**3:
        raise SystemExit(f"E3 M1 requires 32 GiB on {directory} ({available} bytes free)")
PY
elif (( second_only )); then
  require_m2_scratch "${out}"
fi
verify_toolchain
mkdir -p "${out}"
mutants=(wrong-target mean-of-means)
if (( second_only )); then mutants=(second-normalization)
elif (( ! m1_only )); then mutants+=(second-normalization); fi
q0_python="${Q0_PYTHON:-}"
[[ "${q0_python}" == /* && -x "${q0_python}" ]] || \
  die "E3 numerical proof requires absolute pinned Q0_PYTHON"
versions="$(ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE "${q0_python}" -B - <<'PY'
import platform, torch
print(platform.python_version())
print(torch.__version__)
PY
)"
[[ "${versions}" == $'3.14.6\n2.13.0+cpu' ]] || \
  die "E3 numerical oracle versions are not pinned: ${versions//$'\n'/ }"
for cache in a b; do
  "${q0_python}" -B -m tests.e3_reference.corpus \
    --output "${out}/corpus-${cache}" \
    >"${out}/corpus-${cache}.stdout" 2>"${out}/corpus-${cache}.stderr"
  ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE "${q0_python}" \
    -B -m tests.e3_reference.reference \
    --corpus-reference "${out}/corpus-${cache}/corpus-reference.json" \
    --output "${out}/reference-${cache}.json" \
    >"${out}/reference-${cache}.stdout" 2>"${out}/reference-${cache}.stderr"
done
diff -r "${out}/corpus-a" "${out}/corpus-b"
cmp "${out}/reference-a.json" "${out}/reference-b.json"

# The ordinary private package is built independently and its object must not
# contain the frame emitter. The numerical tuple keeps its own exact manifests.
"${PROJECT_ROOT}/scripts/build-e3-private.sh" "${out}/canonical" \
  >"${out}/canonical.stdout" 2>"${out}/canonical.stderr"
"${PROJECT_ROOT}/scripts/test-e3-private-package.sh" "${out}/canonical" \
  >"${out}/canonical-check.stdout" 2>"${out}/canonical-check.stderr"
if grep -F 'E3ROW' \
    "${out}/canonical/e3_private_package.o.evidence/strings.txt" >/dev/null; then
  die "numerical observer leaked into canonical private object"
fi

prefix="${PROJECT_ROOT}/tests/e3_private/numerical_package"
for variant in a b "${mutants[@]}" sanitized; do
  mode="${variant}"
  case "${variant}" in a|b) mode=normal ;; sanitized) mode=sanitize ;; esac
  "${PROJECT_ROOT}/scripts/build-e3-numerical-test.sh" \
    "${out}/package-${variant}" "${mode}" \
    >"${out}/package-${variant}.stdout" \
    2>"${out}/package-${variant}.stderr"
  artifact="${out}/package-${variant}/e3_numerical_package.o.evidence"
  for pair in defined_symbols:global-defined public_exports:package-exports \
      public_strings:public-strings source_closure:source-closure \
      native_source_closure:native-source-closure native_objects:native-objects; do
    expected=${pair%%:*}; actual=${pair#*:}
    cmp "${prefix}_${expected}.txt" "${artifact}/${actual}.txt"
  done
  if [[ "${variant}" != sanitized ]]; then
    cmp "${prefix}_undefined_symbols.txt" "${artifact}/undefined.txt"
  fi
  grep -F 'E3ROW' "${artifact}/strings.txt" >/dev/null || \
    die "numerical frame observer is absent from ${variant}"
done
generated_source="${out}/.e3-numerical-generated/source/e3_d2_dataset.esk"
for variant in a b; do
  object="${out}/package-${variant}/e3_numerical_package.o"
  strings -a "${object}" | grep -Fx "${generated_source}" >/dev/null ||
    die "numerical ${variant} object omitted its stable runtime source filename"
  if strings -a "${object}" | grep -F '/eshkol-transformer-e1b.' >/dev/null; then
    die "numerical ${variant} object retained a random generated source path"
  fi
done
cmp "${out}/package-a/e3_numerical_package.o" \
    "${out}/package-b/e3_numerical_package.o"
cmp "${out}/package-a/libeshkol_transformer_e3_numerical.a" \
    "${out}/package-b/libeshkol_transformer_e3_numerical.a"
cmp "${out}/package-a/e3_numerical_package.o.evidence/private.d" \
    "${out}/package-b/e3_numerical_package.o.evidence/private.d"
diff -r "${out}/package-a/e3_numerical_package.o.evidence/native-depfiles" \
        "${out}/package-b/e3_numerical_package.o.evidence/native-depfiles"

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
[[ "${compiler_timeout}" =~ ^[1-9][0-9]*$ ]] || \
  die "E3 numerical compiler timeout must be positive"
for variant in a b "${mutants[@]}" sanitized; do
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
      -L "${out}/package-${variant}" --lib eshkol_transformer_e3_numerical \
      "${PROJECT_ROOT}/tests/e3_private/numerical_runtime.esk" \
      -o "${out}/runtime-${variant}" \
      >"${out}/compile-${variant}.stdout" \
      2>"${out}/compile-${variant}.stderr"
done
cmp "${out}/runtime-a" "${out}/runtime-b"
cases=(packed-single packed-sharded packed-suffix unpacked-three unpacked-pairs)
batch_counts=(3 3 2 2 3)
if (( m1_only || second_only )); then
  cases=(packed-single)
  batch_counts=(3)
fi

# Retain the original packed-single filenames for the exact three-batch gate.
case_key() {
  if [[ "$2" == packed-single ]]; then printf '%s' "$1"
  else printf '%s-%s' "$1" "$2"; fi
}

run_case() {
  local variant="$1" case_name="$2" batch_count="$3" key runtime poison
  key="$(case_key "${variant}" "${case_name}")"
  runtime="${variant}"
  poison=0
  if [[ "${variant}" == poison ]]; then runtime=a; poison=1; fi
  if [[ "${variant}" == sanitized ]]; then
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1 ESHKOL_ARENA_POISON=1 \
      timeout --foreground --signal=TERM --kill-after=5s 900s \
      "${out}/runtime-${runtime}" "${case_name}" "${out}/corpus-a/${case_name}" \
      >"${out}/run-${key}.stdout" 2>"${out}/run-${key}.stderr"
  else
    ESHKOL_ARENA_POISON="${poison}" \
      timeout --foreground --signal=TERM --kill-after=5s 900s \
      "${out}/runtime-${runtime}" "${case_name}" "${out}/corpus-a/${case_name}" \
      >"${out}/run-${key}.stdout" 2>"${out}/run-${key}.stderr"
  fi
  grep -Fx 'E3-NUMERICAL-RUNTIME-PASS' "${out}/run-${key}.stdout" \
    >/dev/null || die "compiled numerical ${key} did not complete"
  [[ ! -s "${out}/run-${key}.stderr" ]] || \
    die "compiled numerical ${key} emitted runtime diagnostics"
  python3 -B -m tests.e3_private.parse_numerical_observation \
    --stdout "${out}/run-${key}.stdout" --batch-count "${batch_count}" \
    --observed "${out}/observed-${key}.json" \
    --roles "${out}/roles-${key}.tsv"
}

verify_case() {
  local variant="$1" case_name="$2" key
  key="$(case_key "${variant}" "${case_name}")"
  ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE "${q0_python}" \
    -B -m tests.e3_native_parity.verify_observation \
    --reference "${out}/reference-a.json" --case "${case_name}" \
    --observed "${out}/observed-${key}.json" \
    --roles "${out}/roles-${key}.tsv" \
    --transcript "${out}/transcript-${key}.json" \
    >"${out}/verify-${key}.stdout" 2>"${out}/verify-${key}.stderr"
}

for index in "${!cases[@]}"; do
  case_name="${cases[index]}"
  batch_count="${batch_counts[index]}"
  for variant in a b sanitized poison; do
    run_case "${variant}" "${case_name}" "${batch_count}"
  done
  key_a="$(case_key a "${case_name}")"
  key_b="$(case_key b "${case_name}")"
  key_poison="$(case_key poison "${case_name}")"
  cmp "${out}/run-${key_a}.stdout" "${out}/run-${key_b}.stdout"
  cmp "${out}/run-${key_a}.stdout" "${out}/run-${key_poison}.stdout"
  for variant in a b poison sanitized; do
    verify_case "${variant}" "${case_name}"
  done
  cmp "${out}/transcript-${key_a}.json" "${out}/transcript-${key_b}.json"
  cmp "${out}/transcript-${key_a}.json" "${out}/transcript-${key_poison}.json"
done

if (( ! m1_only && ! second_only )); then
  # Only these two D2 layouts emit identical packed batches. Compare every
  # observed field and every role word, not merely the final scalar result.
  for variant in a b poison sanitized; do
    key_single="$(case_key "${variant}" packed-single)"
    key_sharded="$(case_key "${variant}" packed-sharded)"
    cmp "${out}/observed-${key_single}.json" "${out}/observed-${key_sharded}.json"
    cmp "${out}/roles-${key_single}.tsv" "${out}/roles-${key_sharded}.tsv"
    cmp "${out}/transcript-${key_single}.json" "${out}/transcript-${key_sharded}.json"
  done
  for case_name in packed-suffix unpacked-three unpacked-pairs; do
    if cmp -s "${out}/observed-a.json" "${out}/observed-a-${case_name}.json"; then
      die "${case_name} unexpectedly reused the packed-single observation"
    fi
    if cmp -s "${out}/transcript-a.json" "${out}/transcript-a-${case_name}.json"; then
      die "${case_name} unexpectedly reused the packed-single transcript"
    fi
    python3 -B - "${out}/observed-a.json" "${out}/observed-a-${case_name}.json" <<'PY'
import json
from pathlib import Path
import sys

baseline, changed = (json.loads(Path(name).read_bytes()) for name in sys.argv[1:])
if baseline["batches"] == changed["batches"] or baseline["final"] == changed["final"]:
    raise SystemExit("changed D2 boundaries did not change both batches and final bits")
PY
  done
fi

for variant in "${mutants[@]}"; do
  run_case "${variant}" packed-single 3
done
# Check the completed mutant frames against the oracle.
for variant in "${mutants[@]}"; do
  if [[ "${variant}" == second-normalization ]]; then
    "${q0_python}" -B -m tests.e3_private.verify_m2_batch_normalization \
      --mutation second-normalization --observed "${out}/observed-${variant}.json" \
      --roles "${out}/roles-${variant}.tsv" --baseline-observed "${out}/observed-a.json" \
      --baseline-roles "${out}/roles-a.tsv" --transcript "${out}/transcript-${variant}.json"
  else
    cmp "${out}/roles-a.tsv" "${out}/roles-${variant}.tsv"
    "${q0_python}" -B -m tests.e3_private.verify_m1_mutation "${variant}" \
      "${out}/observed-a.json" "${out}/observed-${variant}.json"
  fi
  verify_status=0
  verify_case "${variant}" packed-single || verify_status=$?
  printf '%d\n' "${verify_status}" >"${out}/verify-${variant}.exit"
  [[ "${verify_status}" != 0 ]] || die "compiled numerical ${variant} mutant survived"
  [[ ! -e "${out}/transcript-${variant}.json" && ! -L "${out}/transcript-${variant}.json" ]] || \
    die "failed numerical mutant published a transcript"
  case "${variant}" in
    wrong-target) expected_failure='batches[0].ce_f32[0]: outside mathematical tolerance' ;;
    mean-of-means) expected_failure='batches[0].state_f32: exact accumulation mismatch' ;;
    second-normalization) expected_failure='final.metrics_f32: loss/weight/accuracy mismatch' ;;
  esac
  [[ "${verify_status}" == 1 && ! -s "${out}/verify-${variant}.stdout" ]] ||
    die "${variant} verifier did not return the expected failure"
  diagnostic="tests.e3_reference.transcript.TranscriptError: ${expected_failure}"
  [[ "$(tail -n 1 "${out}/verify-${variant}.stderr")" == "${diagnostic}" ]] ||
    die "${variant} failed outside its first value assertion"
done
if (( second_only )); then
  printf 'E3 compiled packed-single M2 second-normalization gate passed\n'
elif (( m1_only )); then
  printf 'E3 compiled packed-single M1 numerical transcript and two mutants passed\n'
else
  printf 'E3 compiled five-case private numerical transcripts and three mutants passed\n'
fi
