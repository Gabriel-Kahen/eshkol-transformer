#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

unset MAKEFLAGS MFLAGS GNUMAKEFLAGS
# Use the checkout selected by each Git command and isolate the scratch index.
git_local_env="$(git rev-parse --local-env-vars)"
while read -r name; do
  unset "${name}"
done <<< "${git_local_env}"

cd "${PROJECT_ROOT}"
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
[[ $# == 0 || ( $# == 1 && "$1" == --check-source ) ]] ||
  die "usage: $0 [--check-source]"
export ESHKOL_SOURCE_DIR ESHKOL_BUILD_DIR
ESHKOL_SOURCE_DIR="$(realpath -m -- "$(eshkol_source_dir)")"
ESHKOL_BUILD_DIR="$(realpath -m -- "$(eshkol_build_dir)")"

scratch="$(mktemp -d /tmp/eshkol-doc5.XXXXXX)"
trap 'rm -rf -- "${scratch}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export TMPDIR="${scratch}/tmp" XDG_CACHE_HOME="${scratch}/cache"
mkdir -p "${scratch}/repo" "${TMPDIR}" "${XDG_CACHE_HOME}"

# Component builders include checkout-relative build/ outputs. Run them all
# against the tracked source files in a disposable checkout.
git ls-files -z --deduplicate | tar --null -T - -cf - | tar -xf - -C "${scratch}/repo"
cp docs/DOC5_{API_REFERENCE,CORPUS_TO_MODEL_TUTORIAL,BPE_CORPUS_TUTORIAL}.md "${scratch}/repo/docs/"
cp scripts/test-doc5-walkthrough.sh "${scratch}/repo/scripts/"
if [[ -d tests/doc5 ]]; then
  mkdir -p "${scratch}/repo/tests/doc5"
  cp tests/doc5/*.py "${scratch}/repo/tests/doc5/"
fi
cd "${scratch}/repo"
export BUILD_DIR="${PWD}/build"
unset ESHKOL_PATH ESHKOL_JIT_CACHE_DIR ESHKOL_AOT_MODULE_CACHE_DIR ESHKOL_LIB_DIR
export ESHKOL_JIT_CACHE=0

require_make_target() {
  local target="$1" context="$2"
  awk -F: -v target="${target}" '
    /^[^\t#][^:]*:/ && $0 !~ /^[^:]*:+=/ {
      count = split($1, names, /[[:blank:]]+/)
      for (i = 1; i <= count; i++)
        if (names[i] == target) found = 1
    }
    END { exit !found }
  ' Makefile || die "${context}: missing Makefile target: ${target}"
}

# The API table is the reference inventory. Read each code span from the
# documented source, symbol, and gate columns so drift fails the walkthrough.
span='`([^`]+)`'
source_span='^[[:blank:]]*`([^`]+)`[[:blank:]]*$'
rows=0
while IFS= read -r row; do
  [[ "${row}" =~ ^[[:space:]]*\| ]] || continue
  row="${row#"${row%%[![:space:]]*}"}"
  IFS='|' read -r _ component source_cell references gates _ <<< "${row}"
  case "${component}:${source_cell}" in
    ' Component : Source '|' --- : --- ') continue ;;
  esac
  [[ "${source_cell}" =~ ${source_span} ]] ||
    die "DOC5 API reference: malformed source cell in row: ${row}"
  source_file="${BASH_REMATCH[1]}"
  [[ -f "${source_file}" ]] || die "DOC5 missing source: ${source_file}"
  if [[ "${references//[[:space:]]/}" == '—' ]]; then
    references=''
  elif [[ ! "${references}" =~ ${span} ]]; then
    die "DOC5 API reference: malformed symbol cell in row: ${row}"
  fi
  strip_c_comments=0
  [[ "${source_file}" == *.h ]] && strip_c_comments=1
  reference_remainder="${references}"
  while [[ "${references}" =~ ${span} ]]; do
    symbol="${BASH_REMATCH[1]}"
    reference_remainder="${reference_remainder/"${BASH_REMATCH[0]}"/}"
    references="${references#*"${BASH_REMATCH[0]}"}"
    awk -v needle="${symbol}" -v strip_c="${strip_c_comments}" '
      {
        line = $0
        if (strip_c) {
          out = ""
          i = 1
          n = length(line)
          while (i <= n) {
            c = substr(line, i, 1)
            nxt = i < n ? substr(line, i + 1, 1) : ""
            if (in_block) {
              if (c == "*" && nxt == "/") { in_block = 0; i += 2 }
              else { i++ }
              continue
            }
            if (c == "/" && nxt == "*") { in_block = 1; out = out " "; i += 2; continue }
            if (c == "/" && nxt == "/") { break }
            out = out c
            i++
          }
          line = out
        }
        rest = line
        while ((pos = index(rest, needle)) > 0) {
          before = pos > 1 ? substr(rest, pos - 1, 1) : ""
          after = substr(rest, pos + length(needle), 1)
          if (before !~ /[[:alnum:]_?!-]/ && after !~ /[[:alnum:]_?!-]/) {
            found = 1
            exit
          }
          rest = substr(rest, pos + 1)
        }
      }
      END { exit !found }
    ' "${source_file}" ||
      die "DOC5 missing reference '${symbol}' in ${source_file}"
  done
  [[ -z "${reference_remainder//[[:space:],]/}" ]] ||
    die "DOC5 API reference: malformed symbol cell in row: ${row}"
  gate_count=0
  gate_remainder="${gates}"
  while [[ "${gates}" =~ ${span} ]]; do
    gate="${BASH_REMATCH[1]}"
    gate_remainder="${gate_remainder/"${BASH_REMATCH[0]}"/}"
    gates="${gates#*"${BASH_REMATCH[0]}"}"
    gate_count=$((gate_count + 1))
    case "${gate}" in
      'make '*)
        require_make_target "${gate#make }" 'DOC5 API reference'
        ;;
      'bash scripts/'*)
        [[ -f "${gate#bash }" ]] || die "DOC5 missing script: ${gate#bash }"
        ;;
      *) die "DOC5 unrecognized gate: ${gate}" ;;
    esac
  done
  (( gate_count > 0 )) && [[ -z "${gate_remainder//[[:space:],]/}" ]] ||
    die "DOC5 API reference: malformed gate cell in row: ${row}"
  rows=$((rows + 1))
done < docs/DOC5_API_REFERENCE.md
(( rows > 0 )) || die 'DOC5 API table is empty'
printf 'DOC5 API reference: verified %s source rows\n' "${rows}"

# Check Make commands in code, and paths in code, prose, and Markdown links
# across all DOC5 reference and tutorial documents.
for doc in docs/DOC5_API_REFERENCE.md \
           docs/DOC5_CORPUS_TO_MODEL_TUTORIAL.md \
           docs/DOC5_BPE_CORPUS_TUTORIAL.md; do
  awk '
    function make_references(code,   target) {
      while (match(code, /(^|[[:space:];(&|])make[[:blank:]]+["\047]?[[:alnum:]_.][[:alnum:]_.-]*/)) {
        target = substr(code, RSTART, RLENGTH)
        code = substr(code, RSTART + RLENGTH)
        sub(/^.*make[[:blank:]]+["\047]?/, "", target)
        print FNR, "target", target
      }
    }
    /^[[:blank:]]*(```+|~~~+)/ {
      marker = substr($0, match($0, /[`~]/), 1)
      if (fence == marker) fence = ""
      else if (!fence) fence = marker
      next
    }
    {
      if (fence) make_references($0)
      else {
        count = split($0, spans, /`+/)
        for (i = 2; i < count; i += 2) make_references(spans[i])
      }
      line = $0
      while (match(line, /(^|[^[:alnum:]_./$-])(\.\.?\/)?(docs|include|lib|native|scripts|tests|tools|toolchain|src|internal|benchmarks)\/[[:alnum:]_./+-]+/)) {
        path = substr(line, RSTART, RLENGTH)
        line = substr(line, RSTART + RLENGTH)
        sub(/^[^[:alnum:]_.]/, "", path)
        sub(/^\.\.?\//, "", path)
        sub(/\.$/, "", path)
        print FNR, "path", path
      }
      if (!fence) {
        line = $0
        while (match(line, /\]\([[:alnum:]_][[:alnum:]_.-]*\.md[)#]/)) {
          print FNR, "path", "docs/" substr(line, RSTART + 2, RLENGTH - 3)
          line = substr(line, RSTART + RLENGTH)
        }
      }
    }
  ' "${doc}" > "${scratch}/doc-references"
  while read -r line kind reference; do
    context="${doc}:${line}"
    case "${kind}" in
      target) require_make_target "${reference}" "${context}" ;;
      path) [[ -e "${reference}" ]] || die "${context}: missing path: ${reference}" ;;
    esac
  done < "${scratch}/doc-references"
done
printf 'DOC5 docs & tutorials: verified Makefile targets, repository paths, and links\n'

if [[ "${DOC5_SKIP_PY_TESTS:-0}" != 1 ]]; then
  python3 -m unittest -v tests.doc5.test_doc5_source
fi

if [[ ${1:-} == --check-source ]]; then
  printf 'DOC5 source check: PASS\n'
  exit 0
fi

verify_toolchain
printf 'DOC5 toolchain: Eshkol %s, LLVM %s\n' \
  "$(lock_value eshkol_commit)" "$("$(llvm_config)" --version)"

printf '\n== DATA4 source checks ==\n'
bash scripts/test-data4-source.sh >"${scratch}/data4-source.log" 2>&1 || {
  tail -n 80 "${scratch}/data4-source.log" >&2
  die 'DOC5 DATA4 source gate failed'
}
tail -n 3 "${scratch}/data4-source.log"

printf '\n== CLI3 cross-command corpus, training, evaluation, generation ==\n'
mkdir -p "${scratch}/evidence"
bash scripts/test-cli3-cross-command-chain.sh "${scratch}/evidence" \
  >"${scratch}/cli3-cross.log" 2>&1 || {
  tail -n 80 "${scratch}/cli3-cross.log" >&2
  die 'DOC5 CLI3 cross-command gate failed'
}
[[ $(cat "${scratch}/evidence/gate.pass") == CLI3-CROSS-COMMAND-CHAIN-PASS ]] ||
  die 'DOC5 CLI3 cross-command receipt missing'
printf 'CLI3-CROSS-COMMAND-CHAIN-PASS\n'
cli_root="$(cat "${scratch}/evidence/cross-command-scratch-path.txt")"
cli="${cli_root}/eshkol-transformer"
[[ -x "${cli}" && -f "${cli_root}/byte.t1" ]] ||
  die 'DOC5 CLI3 executable or byte tokenizer missing'

printf '\n== installed DATA4 command tests ==\n'
cc -std=c11 -Wall -Wextra -Werror -fPIC -shared \
  tests/cli3/write_fault.c -ldl -o "${scratch}/data4-write-fault.so"
CLI3_DATA4_BINARY="${cli}" CLI3_DATA4_TOKENIZER="${cli_root}/byte.t1" \
  CLI3_DATA4_FAULT_SHIM="${scratch}/data4-write-fault.so" \
  python3 -m unittest -v tests.cli3.test_installed_data4 \
  >"${scratch}/data4-installed.log" 2>&1 || {
  tail -n 80 "${scratch}/data4-installed.log" >&2
  die 'DOC5 installed DATA4 command tests failed'
}
tail -n 3 "${scratch}/data4-installed.log"

printf '\n== integrated DATA4-to-CLI3 recipe ==\n'
mkdir "${cli_root}/prepared-train"
run_json() {
  local name=$1
  shift
  "$@" >"${scratch}/${name}.json" 2>"${scratch}/${name}.stderr"
  [[ -s "${scratch}/${name}.json" && ! -s "${scratch}/${name}.stderr" ]] ||
    die "DOC5 ${name}: expected JSON stdout and empty stderr"
}
run_json prepare "${cli}" corpus prepare \
  --tokenizer "${cli_root}/byte.t1" --source "train=${cli_root}/train.txt" \
  --minimum-bytes 6 --maximum-bytes 6 \
  --output-directory "${cli_root}/prepared-train" --shard-token-limit 4
run_json report-validate "${cli}" corpus report-validate \
  --input-directory "${cli_root}/prepared-train"
cmp "${scratch}/prepare.json" "${scratch}/report-validate.json"
"${cli}" corpus validate "${cli_root}/prepared-train" --max-total-tokens 6 \
  >"${scratch}/corpus-validate.stdout" 2>"${scratch}/corpus-validate.stderr"
[[ ! -s "${scratch}/corpus-validate.stderr" &&
  $(wc -l <"${scratch}/corpus-validate.stdout") == 1 ]] &&
  grep -Exq 'shards=2 tokens=6 vocab=256 limit=4 bytes=[0-9]+ fingerprint_hex=[0-9a-f]+' \
    "${scratch}/corpus-validate.stdout" || die 'DOC5 corpus validate: unexpected summary'
python3 - "${cli_root}/prepared-train" <<'PYREPORT'
from pathlib import Path
import hashlib
import sys
corpus = Path(sys.argv[1])
report = (corpus / 'data4-report.tsv').read_bytes()
prefix, checksum = report.rsplit(b'checksum\t', 1)
assert checksum == hashlib.sha256(prefix).hexdigest().encode() + b'\n'
lines = prefix.splitlines()
assert lines[1] == b'version\t2\t0'
assert lines[15] == (b'manifest-sha256\t' + hashlib.sha256(
    (corpus / 'manifest.etm').read_bytes()).hexdigest().encode())
PYREPORT
printf '\032\033\034\035\036\037' >"${cli_root}/other-train.txt"
mkdir "${cli_root}/other-prepared-train"
run_json other-prepare "${cli}" corpus prepare \
  --tokenizer "${cli_root}/byte.t1" --source "train=${cli_root}/other-train.txt" \
  --minimum-bytes 6 --maximum-bytes 6 \
  --output-directory "${cli_root}/other-prepared-train" --shard-token-limit 4
cmp "${scratch}/prepare.json" "${scratch}/other-prepare.json"
! cmp -s "${cli_root}/prepared-train/manifest.etm" \
  "${cli_root}/other-prepared-train/manifest.etm" ||
  die 'DOC5 same-summary corpora unexpectedly have identical manifest bytes'
cp "${cli_root}/prepared-train/data4-report.tsv" \
  "${cli_root}/other-prepared-train/data4-report.tsv"
status=0
"${cli}" corpus report-validate \
  --input-directory "${cli_root}/other-prepared-train" \
  >"${scratch}/swapped-report.stdout" 2>"${scratch}/swapped-report.stderr" || status=$?
[[ ${status} == 12 && ! -s "${scratch}/swapped-report.stdout" ]] &&
  grep -q 'category="corrupt-data"' "${scratch}/swapped-report.stderr" ||
  die 'DOC5 same-summary report swap was not rejected as corrupt-data'
run_json pretrain "${cli}" pretrain --config "${cli_root}/config.json" \
  --tokenizer "${cli_root}/byte.t1" --train-corpus "${cli_root}/prepared-train" \
  --checkpoint "${cli_root}/prepared-first.c2" --max-updates 1
run_json checkpoint "${cli}" checkpoint inspect \
  --input "${cli_root}/prepared-first.c2"
run_json evaluate "${cli}" evaluate --config "${cli_root}/config.json" \
  --tokenizer "${cli_root}/byte.t1" --train-corpus "${cli_root}/prepared-train" \
  --validation-corpus "${cli_root}/heldout" \
  --checkpoint "${cli_root}/prepared-first.c2"
run_json generate "${cli}" generate --config "${cli_root}/config.json" \
  --tokenizer "${cli_root}/byte.t1" --train-corpus "${cli_root}/prepared-train" \
  --checkpoint "${cli_root}/prepared-first.c2" \
  --prompt-hex 41 --sampling greedy --seed 1729
python3 - "${scratch}" <<'PYJSON'
from pathlib import Path
import json
import sys
root = Path(sys.argv[1])
def record(name):
    raw = (root / f'{name}.json').read_bytes()
    assert raw.endswith(b'\n') and raw.count(b'\n') == 1, name
    value = json.loads(raw)
    assert isinstance(value, dict), name
    return value
corpus = record('prepare')
assert corpus['artifact'] == 'token-corpus'
assert corpus['total_tokens'] == 6 and corpus['shard_count'] == 2
assert record('report-validate') == corpus
pretrain = record('pretrain')
checkpoint = record('checkpoint')
assert pretrain['artifact'] == checkpoint['artifact'] == 'checkpoint'
assert pretrain['updates'] == 1 and pretrain['tokens'] == 4
assert checkpoint['format_id'] == 'eshkol-training-state'
assert checkpoint['format_version'] == [1, 0]
assert record('evaluate')['artifact'] == 'evaluation'
assert record('generate') == {
    'artifact': 'generation', 'generated_hex': 'c5',
    'prompt_hex': '41', 'sampling': 'greedy', 'seed': 1729,
}
PYJSON
printf 'DOC5 integrated DATA4-to-CLI3 recipe: PASS\n'
printf '\nDOC5 fresh-environment walkthrough: PASS\n'
