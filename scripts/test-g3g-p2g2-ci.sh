#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

execution_mode=container
if [[ $# -ge 1 ]]; then
  case "$1" in
    --host) execution_mode=host; shift ;;
    --container) execution_mode=container; shift ;;
    -*) die "usage: ${0##*/} [--host|--container] [EVIDENCE_DIR]" ;;
  esac
fi
if [[ $# -gt 1 ]]; then
  die "usage: ${0##*/} [--host|--container] [EVIDENCE_DIR]"
fi
explicit_evidence=""
if [[ $# -eq 1 ]]; then
  [[ -n "$1" ]] || die "evidence path must not be empty"
  case "$1" in
    -*) die "usage: ${0##*/} [--host|--container] [EVIDENCE_DIR]" ;;
    *) explicit_evidence="$1" ;;
  esac
fi

workspace_root="$(readlink -f -- "${PROJECT_ROOT}")"
[[ "${workspace_root}" != *[[:space:]]* ]] || \
  die "workspace path must not contain whitespace"

check_evidence_path() {
  local candidate=$1
  [[ -n "${candidate}" ]] || die "evidence path must not be empty"
  [[ "${candidate}" != "${PROJECT_ROOT}" && "${candidate}" != "${PROJECT_ROOT}/"* &&
     "${candidate}" != "${workspace_root}" && "${candidate}" != "${workspace_root}/"* ]] || \
    die "evidence must be outside checkout"
  [[ "${candidate}" != *[[:space:]]* ]] || \
    die "evidence path must not contain whitespace"
}

raw_evidence="${explicit_evidence:-${G3G_P2G2_CI_EVIDENCE_DIR:-}}"
if [[ -n "${raw_evidence}" ]]; then
  [[ "${raw_evidence}" != *[[:space:]]* ]] || \
    die "evidence path must not contain whitespace"
  evidence_target="$(readlink -m -- "${raw_evidence}")"
  check_evidence_path "${evidence_target}"
else
  evidence_parent="$(readlink -m -- "${RUNNER_TEMP:-${TMPDIR:-/tmp}}")"
  check_evidence_path "${evidence_parent}"
fi

host_cache_dir=""
cleanup_and_report() {
  local status=$?
  if [[ -n "${host_cache_dir}" && -d "${host_cache_dir}" ]]; then
    rm -rf -- "${host_cache_dir}"
  fi
  if (( status != 0 )) && [[ -n "${evidence:-}" && -d "${evidence}" ]]; then
    printf 'G3-G P2/G2 CI gate FAILED (status=%s, mode=%s, evidence=%s)\n' \
      "${status}" "${execution_mode}" "${evidence}" >&2
    local log
    shopt -s nullglob
    for log in "${evidence}"/g3g/*.stderr "${evidence}"/cli/*.stderr; do
      if [[ -s "${log}" ]]; then
        printf '--- %s ---\n' "${log}" >&2
        tail -c 4096 -- "${log}" >&2 || true
        printf '\n' >&2
      fi
    done
  fi
}
trap cleanup_and_report EXIT

if [[ "${execution_mode}" == container ]]; then
  require_command docker
  g3g_image="${G3G_P2G2_CONTAINER_IMAGE:-eshkol-checked-promotion-llvm21:20260922}"
  g3g_cache="${G3G_P2G2_TOOLCHAIN_CACHE:-/home/gabe/.cache/eshkol-fe9dfd52-ubuntu22}"
  [[ -d "${g3g_cache}/src" && -d "${g3g_cache}/build" ]] || \
    die "pinned Eshkol toolchain cache not found: ${g3g_cache}"
  if [[ -n "${raw_evidence}" ]]; then
    mkdir -p -- "${evidence_target}"
    evidence="$(readlink -f -- "${evidence_target}")"
  else
    mkdir -p -- "${evidence_parent}"
    evidence="$(mktemp -d "${evidence_parent}/g3g-p2g2-ci.XXXXXX")"
    evidence="$(readlink -f -- "${evidence}")"
  fi
  check_evidence_path "${evidence}"
  exec docker run --rm --network none --memory=6g \
    -v "${workspace_root}:/work" \
    -v "${g3g_cache}:/tc:ro" \
    -v "${evidence}:/evidence" \
    -w /work \
    -e ESHKOL_SOURCE_DIR=/tc/src \
    -e ESHKOL_BUILD_DIR=/tc/build \
    "${g3g_image}" \
    /usr/bin/bash /work/scripts/test-g3g-p2g2-ci.sh --host /evidence
fi

[[ "${ESHKOL_ALLOW_UNSUPPORTED_HOST:-0}" == 0 ]] || \
  die "G3-G P2/G2 CI --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST"
export ESHKOL_ALLOW_UNSUPPORTED_HOST=0

for command in ar awk cmp env git grep mktemp nm python3 readlink sha256sum timeout; do
  require_command "${command}"
done
cd "${workspace_root}"

compiler_commit=fe9dfd5241a1f4c4f58dee8442f44e4ff95e55b9
compiler_tree=66c21f7ec19b1b4a42199fa30ed8e0e9727021bf
verify_toolchain
compiler_source="$(readlink -f -- "$(eshkol_source_dir)")"
runtime_build_dir="$(readlink -f -- "$(eshkol_build_dir)")"
[[ "$(git -C "${compiler_source}" rev-parse HEAD)" == "${compiler_commit}" ]] || \
  die "G3-G P2/G2 CI requires pinned fe9dfd52 compiler commit"
[[ "$(git -C "${compiler_source}" rev-parse 'HEAD^{tree}')" == "${compiler_tree}" ]] || \
  die "G3-G P2/G2 CI requires pinned fe9dfd52 compiler tree"
[[ "$(tsv_value "${runtime_build_dir}/eshkol-transformer-provenance.tsv" eshkol_commit)" == \
   "${compiler_commit}" ]] || \
  die "G3-G P2/G2 CI requires pinned fe9dfd52 runtime provenance"

if [[ -n "${raw_evidence}" ]]; then
  mkdir -p -- "${evidence_target}"
  evidence="$(readlink -f -- "${evidence_target}")"
else
  mkdir -p -- "${evidence_parent}"
  evidence="$(mktemp -d "${evidence_parent}/g3g-p2g2-ci.XXXXXX")"
  evidence="$(readlink -f -- "${evidence}")"
fi
check_evidence_path "${evidence}"

mkdir -p -- "${workspace_root}/.deps"
host_cache_dir="$(mktemp -d "${workspace_root}/.deps/eshkol-g3g-p2g2-ci-cache.XXXXXX")"
host_cache_dir="$(readlink -f -- "${host_cache_dir}")"
[[ "${host_cache_dir}" != *[[:space:]]* ]] || \
  die "host cache path must not contain whitespace"

G3G_P2G2_AOT_CACHE_DIR="${host_cache_dir}" \
  /usr/bin/bash "${workspace_root}/scripts/test-g3g-p2g2-public.sh" \
  --host "${evidence}/g3g"

G3G_P2G2_AOT_CACHE_DIR="${host_cache_dir}" \
  /usr/bin/bash "${workspace_root}/scripts/test-cli3-p2g2-generate.sh" \
  --host "${evidence}/cli" "${evidence}/g3g/installed"

for compile_stderr in \
    g3g/compile_api.compile-only.stderr \
    g3g/public_runtime.compile-only.stderr \
    g3g/public.compile.stderr \
    g3g/sanitize.compile.stderr \
    cli/compile-only.stderr \
    cli/normal.compile.stderr \
    cli/sanitize.compile.stderr; do
  [[ -f "${evidence}/${compile_stderr}" ]] || \
    die "missing G3-G P2/G2 compiler stderr log: ${compile_stderr}"
  if grep -Fq 'Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root' \
      "${evidence}/${compile_stderr}"; then
    die "G3-G P2/G2 compile log silently disabled AOT module cache: ${compile_stderr}"
  fi
done

grep -Fx 'G3G-P2G2-PUBLIC-PASS: checks=173' "${evidence}/g3g/normal.stdout" >/dev/null || \
  die "G3-G P2/G2 public package pass banner mismatch"
grep -Fx 'CLI3-P2G2-GENERATE-PASS: positive=22 negative=48' "${evidence}/cli/gate.stdout" >/dev/null || \
  die "CLI3 P2/G2 generate pass banner mismatch"

printf 'G3G-P2G2-CI-PASS: public=173 cli_positive=22 cli_negative=48 evidence=%s\n' "${evidence}"
