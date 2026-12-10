# Sourced by the compiled M2 numerical gates.

require_m2_scratch() {
  python3 -B - "${TMPDIR:-/tmp}" "$1" <<'PY'
import os
from pathlib import Path
import sys

temporary, output = map(Path, sys.argv[1:])
if not temporary.is_dir():
    raise SystemExit(f"E3 M2 temporary directory does not exist: {temporary}")
while not output.is_dir():
    output = output.parent
for directory in (temporary, output):
    scratch = os.statvfs(directory)
    available = scratch.f_bavail * scratch.f_frsize
    if available < 32 * 1024**3:
        raise SystemExit(f"E3 M2 requires 32 GiB on {directory} ({available} bytes free)")
PY
}

verify_m2_mutant() {
  local module="$1" mutant="$2" baseline="$3" failure="$4" status=0
  shift 4
  local log="${out}/verify-${mutant}" transcript="${out}/transcript-${mutant}.json"
  ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE "${q0_python}" -B -m "${module}" \
    --observed "${out}/observed-${mutant}.json" \
    --roles "${out}/roles-${mutant}.tsv" \
    --baseline-observed "${out}/observed-${baseline}.json" \
    --baseline-roles "${out}/roles-${baseline}.tsv" \
    --transcript "${transcript}" "$@" >"${log}.stdout" 2>"${log}.stderr" || status=$?
  printf '%d\n' "${status}" >"${log}.exit"
  [[ "${status}" == 1 && ! -s "${log}.stdout" ]] ||
    die "${mutant} verifier did not return the expected failure"
  [[ ! -e "${transcript}" && ! -L "${transcript}" ]] ||
    die "${mutant} published a rejected transcript"
  [[ "$(tail -n 1 "${log}.stderr")" == "tests.e3_reference.transcript.TranscriptError: ${failure}" ]] ||
    die "${mutant} failed outside its first value assertion"
}
