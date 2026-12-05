#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

mode=auto
if [[ $# -ge 1 && ( "$1" == "--host" || "$1" == "--container" ) ]]; then
  mode="${1#--}"
  shift
fi
[[ $# -ge 1 && $# -le 2 ]] || die "usage: $0 [--host|--container] EVIDENCE_DIR [BUILT_ARTIFACT]"
g3g_evidence="$1"
g3g_supplied_artifact="${2:-}"

if [[ "${mode}" == "auto" ]]; then
  if [[ -x "$(eshkol_build_dir)/eshkol-run" && -f "$(eshkol_build_dir)/eshkol-transformer-provenance.tsv" ]]; then
    mode=host
  else
    mode=container
  fi
fi

if [[ "${mode}" == "container" ]]; then
  require_command docker
  g3g_image="${G3G_P2G2_CONTAINER_IMAGE:-eshkol-checked-promotion-llvm21:20260922}"
  g3g_cache="${G3G_P2G2_TOOLCHAIN_CACHE:-/home/gabe/.cache/eshkol-fe9dfd52-ubuntu22}"
  [[ -d "${g3g_cache}/src" && -d "${g3g_cache}/build" ]] || \
    die "pinned Eshkol toolchain cache not found: ${g3g_cache}"
  mkdir -p "${g3g_evidence}"
  g3g_evidence_abs="$(cd -- "${g3g_evidence}" && pwd)"
  docker_args=(
    run --rm --network none --memory=6g
    -v "${PROJECT_ROOT}:/work"
    -v "${g3g_cache}:/tc:ro"
    -v "${g3g_evidence_abs}:/evidence"
    -w /work
    -e ESHKOL_SOURCE_DIR=/tc/src
    -e ESHKOL_BUILD_DIR=/tc/build
  )
  container_cmd=(bash /work/scripts/test-g3g-p2g2-public.sh --host /evidence)
  if [[ -n "${g3g_supplied_artifact}" ]]; then
    g3g_art_abs="$(cd -- "${g3g_supplied_artifact}" && pwd)"
    docker_args+=(-v "${g3g_art_abs}:/artifact:ro")
    container_cmd+=(/artifact)
  fi
  exec docker "${docker_args[@]}" "${g3g_image}" "${container_cmd[@]}"
fi

[[ "${ESHKOL_ALLOW_UNSUPPORTED_HOST:-0}" == 0 ]] || \
  die "G3-G P2/G2 public --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST"
export ESHKOL_ALLOW_UNSUPPORTED_HOST=0
verify_toolchain
for command in ar cmp env grep mktemp nm python3 readlink sha256sum timeout; do
  require_command "${command}"
done
g3g_cache_parent="${G3G_P2G2_AOT_CACHE_DIR:-${PROJECT_ROOT}/.deps}"
mkdir -p -- "${g3g_cache_parent}"
g3g_cache_parent="$(readlink -f -- "${g3g_cache_parent}")"
g3g_cache_dir="$(mktemp -d "${g3g_cache_parent}/eshkol-g3g-p2g2-public-cache.XXXXXX")"
g3g_cache_dir="$(readlink -f -- "${g3g_cache_dir}")"
trap 'rm -rf -- "${g3g_cache_dir}"' EXIT
mkdir -p "${g3g_evidence}"
g3g_evidence="$(cd -- "${g3g_evidence}" && pwd)"
if [[ -n "${g3g_supplied_artifact}" ]]; then
  g3g_supplied_artifact="$(readlink -f -- "${g3g_supplied_artifact}")"
fi
cd "${PROJECT_ROOT}"
g3g_artifact="${g3g_supplied_artifact:-${g3g_evidence}/installed}"
g3g_built_fresh=0
if [[ -z "${g3g_supplied_artifact}" ]]; then
  g3g_built_fresh=1
  G3G_P2G2_AOT_CACHE_DIR="${g3g_cache_parent}" \
    /usr/bin/bash "${PROJECT_ROOT}/scripts/build-g3g-p2g2.sh" "${g3g_artifact}"
fi
g3g_artifact="$(cd -- "${g3g_artifact}" && pwd)"

python3 "${PROJECT_ROOT}/scripts/check-g3g-p2g2-package.py" \
  >"${g3g_evidence}/static.stdout"
if git -C "${PROJECT_ROOT}" ls-files --error-unmatch \
    tests/q0/test_python_isolation.py >/dev/null 2>&1; then
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v tests.q0.test_python_isolation \
    >"${g3g_evidence}/q0.stdout" 2>"${g3g_evidence}/q0.stderr"
else
  printf 'Container worktree git metadata inaccessible; host Q0 and diff check required\n' \
    >"${g3g_evidence}/git-metadata.stdout"
fi

g3g_prefix="${PROJECT_ROOT}/native/g3g_p2g2_package"

# Mixed package tuple rejection check.
if /usr/bin/bash "${PROJECT_ROOT}/scripts/build-e1b-consumer-g3g-p2g2.sh" \
    "${g3g_prefix}_root.esk" \
    "${PROJECT_ROOT}/native/m3_package_bridge.c" \
    "${g3g_prefix}_private_renames.txt" \
    "${g3g_prefix}_public_exports.txt" \
    "${g3g_evidence}/mixed-package.o" \
    "${PROJECT_ROOT}/internal/p1/lib" \
    "${PROJECT_ROOT}/internal/c1/lib" \
    "${PROJECT_ROOT}/internal/t1/lib" \
    "${PROJECT_ROOT}/src" \
    >"${g3g_evidence}/mixed-package.stdout" \
    2>"${g3g_evidence}/mixed-package.stderr"; then
  die "G3-G P2/G2 accepted a mixed private/public package tuple"
fi
grep -F 'G3-G P2/G2 requires the exact repository tuple' \
  "${g3g_evidence}/mixed-package.stderr" >/dev/null

# Verify all 7 exact build evidence manifests.
for g3g_pair in 'defined_symbols global-defined' 'public_exports package-exports' \
    'public_strings public-strings' 'undefined_symbols undefined' \
    'source_closure source-closure' 'native_source_closure native-source-closure' \
    'native_objects native-objects'; do
  read -r g3g_expected g3g_observed <<<"${g3g_pair}"
  cmp "${g3g_prefix}_${g3g_expected}.txt" \
    "${g3g_artifact}/g3g_p2g2_package.o.evidence/${g3g_observed}.txt"
done

(cd "${g3g_artifact}/facades" && find . -type f -printf '%P\n' | LC_ALL=C sort) \
  >"${g3g_evidence}/facades.txt"
cmp "${g3g_prefix}_facades.txt" "${g3g_evidence}/facades.txt"

ar t "${g3g_artifact}/libeshkol_transformer_g3g_p2g2.a" \
  >"${g3g_evidence}/archive-members.txt"
cmp "${g3g_prefix}_archive_members.txt" "${g3g_evidence}/archive-members.txt"

# Verify zero private or test symbol leakage in localized package object.
if nm -g --defined-only "${g3g_artifact}/g3g_p2g2_package.o" | \
    grep -E 'et_e1b_private_|et_g3c4_private_|et_g3t_test_|et_g3t_private_|g3m-generate'; then
  die "G3-G P2/G2 production package exported a private or test seam"
fi

# Verify deterministic build: second fresh build produces identical archive & manifests.
if [[ "${g3g_built_fresh}" == 1 && "${G3G_P2G2_SKIP_DETERMINISM_REBUILD:-0}" != 1 ]]; then
  g3g_artifact_b="${g3g_evidence}/installed-determinism"
  G3G_P2G2_AOT_CACHE_DIR="${g3g_cache_parent}" \
    /usr/bin/bash "${PROJECT_ROOT}/scripts/build-g3g-p2g2.sh" "${g3g_artifact_b}"
  sha256sum "${g3g_artifact}/libeshkol_transformer_g3g_p2g2.a" \
    "${g3g_artifact_b}/libeshkol_transformer_g3g_p2g2.a" \
    >"${g3g_evidence}/determinism.sha256"
  if cmp -s "${g3g_artifact}/libeshkol_transformer_g3g_p2g2.a" \
      "${g3g_artifact_b}/libeshkol_transformer_g3g_p2g2.a"; then
    printf 'G3-G P2/G2 deterministic archive: BYTE-IDENTICAL\n' \
      >>"${g3g_evidence}/static.stdout"
  else
    # Verify exact symbol/export/closure manifest parity even if archive bytes differ.
    for g3g_obs in global-defined package-exports public-strings undefined \
        source-closure native-source-closure native-objects; do
      cmp "${g3g_artifact}/g3g_p2g2_package.o.evidence/${g3g_obs}.txt" \
        "${g3g_artifact_b}/g3g_p2g2_package.o.evidence/${g3g_obs}.txt"
    done
    printf 'G3-G P2/G2 deterministic manifests: IDENTICAL (archive bytes differ)\n' \
      >>"${g3g_evidence}/static.stdout"
  fi
fi

g3g_provenance="$(eshkol_build_dir)/eshkol-transformer-provenance.tsv"
g3g_cc="$(tsv_value "${g3g_provenance}" cc_path)"
g3g_cxx="$(tsv_value "${g3g_provenance}" cxx_path)"
g3g_runner="$(eshkol_build_dir)/eshkol-run"
sha256sum "${g3g_runner}" "${g3g_cc}" "${g3g_cxx}" \
  "${g3g_artifact}/libeshkol_transformer_g3g_p2g2.a" \
  >"${g3g_evidence}/toolchain-and-archive.sha256"

g3g_compile() {
  local cxx_tool=$1
  shift
  env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH -u OBJC_INCLUDE_PATH \
    -u DEPENDENCIES_OUTPUT -u SUNPRO_DEPENDENCIES -u GCC_EXEC_PREFIX \
    -u COMPILER_PATH -u LIBRARY_PATH -u CLANG_CONFIG_FILE \
    -u CCC_OVERRIDE_OPTIONS -u CCC_CC -u CCC_CXX \
    -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
    ESHKOL_JIT_CACHE=0 \
    XDG_CACHE_HOME="${g3g_cache_dir}" \
    ESHKOL_LIB_DIR="${g3g_artifact}/facades" \
    ESHKOL_CXX_COMPILER="${cxx_tool}" \
    timeout --foreground --signal=TERM --kill-after=5s 900s \
    "${g3g_runner}" --strict-types --no-stdlib \
    -I "${g3g_artifact}/facades" "$@"
}

# Compile-only + depfile public closure check for compile_api and public_runtime.
for g3g_source in compile_api public_runtime; do
  g3g_compile "${g3g_cxx}" --compile-only \
    --emit-depfile "${g3g_evidence}/${g3g_source}.d" \
    "${PROJECT_ROOT}/tests/g3g_p2g2/${g3g_source}.esk" \
    -o "${g3g_evidence}/${g3g_source}.o" \
    >"${g3g_evidence}/${g3g_source}.compile-only.stdout" \
    2>"${g3g_evidence}/${g3g_source}.compile-only.stderr"
  python3 "${PROJECT_ROOT}/tests/g3g_p2g2/check_public_closure.py" \
    "${g3g_artifact}" "${PROJECT_ROOT}/tests/g3g_p2g2/${g3g_source}.esk" \
    "${g3g_evidence}/${g3g_source}.d" >>"${g3g_evidence}/static.stdout"
done

# Verify zero private symbol references in compile_api.o and exact 15 public P2/G2 symbols.
if nm -u --format=posix "${g3g_evidence}/compile_api.o" | \
    grep -E 'et_e1b_private_|et_g3c4_private_|et_g3t_private_|et_g3t_test_'; then
  die "G3-G P2/G2 public caller retained private authority"
fi
nm -u --format=posix "${g3g_evidence}/compile_api.o" | \
  awk '$1 ~ /^et_e1b_public_g3_p2g2_/ {print $1}' | LC_ALL=C sort -u \
  >"${g3g_evidence}/api-p2g2-undefined.txt"
grep '^et_e1b_public_g3_p2g2_' "${g3g_prefix}_public_exports.txt" \
  >"${g3g_evidence}/expected-api-p2g2-undefined.txt"
cmp "${g3g_evidence}/expected-api-p2g2-undefined.txt" \
  "${g3g_evidence}/api-p2g2-undefined.txt"

g3g_prepare_ckpt_dir() {
  local dir=$1
  rm -rf -- "${dir}"
  mkdir -p "${dir}"
  printf 'CORRUPT-C1-CHECKPOINT-PAYLOAD-0000' >"${dir}/corrupt.etcp"
}

g3g_verify_ckpt_dir() {
  local dir=$1
  python3 -B - "${dir}" <<'PY'
from pathlib import Path
import stat
import sys

workdir = Path(sys.argv[1])
ckpt = workdir / "model_1729.etcp"
assert ckpt.is_file() and ckpt.stat().st_size > 0, f"missing checkpoint: {ckpt}"
mode = stat.S_IMODE(ckpt.stat().st_mode)
assert mode == 0o600, f"expected 0600 non-executable checkpoint, got {oct(mode)}"
leftovers = [p.name for p in workdir.iterdir() if p.name.startswith(".et-c1-") and p.name.endswith(".tmp")]
assert not leftovers, f"leftover temp files: {leftovers}"
PY
}

# Normal + repeat AOT public runtime execution.
g3g_compile "${g3g_cxx}" -O 0 -L "${g3g_artifact}" \
  --lib eshkol_transformer_g3g_p2g2 \
  "${PROJECT_ROOT}/tests/g3g_p2g2/public_runtime.esk" \
  -o "${g3g_evidence}/public-runtime" \
  >"${g3g_evidence}/public.compile.stdout" \
  2>"${g3g_evidence}/public.compile.stderr"
for g3g_mode in normal repeat; do
  g3g_ckpt_dir="${g3g_evidence}/ckpt-${g3g_mode}"
  g3g_prepare_ckpt_dir "${g3g_ckpt_dir}"
  ESHKOL_ARENA_POISON=1 timeout --foreground --signal=TERM --kill-after=5s 180s \
    "${g3g_evidence}/public-runtime" "${g3g_ckpt_dir}" \
    >"${g3g_evidence}/${g3g_mode}.stdout" \
    2>"${g3g_evidence}/${g3g_mode}.stderr"
  test ! -s "${g3g_evidence}/${g3g_mode}.stderr"
  grep -Eq '^G3G-P2G2-PUBLIC-PASS: checks=[1-9][0-9]*$' \
    "${g3g_evidence}/${g3g_mode}.stdout"
  g3g_verify_ckpt_dir "${g3g_ckpt_dir}"
done
cmp "${g3g_evidence}/normal.stdout" "${g3g_evidence}/repeat.stdout"

# Sanitizer (ASan/UBSan/LSan + ESHKOL_ARENA_POISON=1) AOT public runtime execution.
cat >"${g3g_evidence}/cxx-sanitize-wrap" <<WRAPPER
#!/usr/bin/env bash
exec $(printf '%q' "${g3g_cxx}") -fsanitize=address,undefined -fno-omit-frame-pointer "\$@"
WRAPPER
chmod 0500 "${g3g_evidence}/cxx-sanitize-wrap"
g3g_compile "${g3g_evidence}/cxx-sanitize-wrap" -O 0 -L "${g3g_artifact}" \
  --lib eshkol_transformer_g3g_p2g2 \
  "${PROJECT_ROOT}/tests/g3g_p2g2/public_runtime.esk" \
  -o "${g3g_evidence}/public-runtime-sanitize" \
  >"${g3g_evidence}/sanitize.compile.stdout" \
  2>"${g3g_evidence}/sanitize.compile.stderr"
g3g_ckpt_dir="${g3g_evidence}/ckpt-sanitize"
g3g_prepare_ckpt_dir "${g3g_ckpt_dir}"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
  UBSAN_OPTIONS=halt_on_error=1 \
  ESHKOL_ARENA_POISON=1 \
  timeout --foreground --signal=TERM --kill-after=5s 180s \
  "${g3g_evidence}/public-runtime-sanitize" "${g3g_ckpt_dir}" \
  >"${g3g_evidence}/sanitize.stdout" \
  2>"${g3g_evidence}/sanitize.stderr"
test ! -s "${g3g_evidence}/sanitize.stderr"
grep -Eq '^G3G-P2G2-PUBLIC-PASS: checks=[1-9][0-9]*$' \
  "${g3g_evidence}/sanitize.stdout"
cmp "${g3g_evidence}/normal.stdout" "${g3g_evidence}/sanitize.stdout"
g3g_verify_ckpt_dir "${g3g_ckpt_dir}"

# If a second determinism archive was built and differed in bytes, prove
# identical runtime output against it as well.
if [[ -d "${g3g_evidence}/installed-determinism" ]] && \
   ! cmp -s "${g3g_artifact}/libeshkol_transformer_g3g_p2g2.a" \
     "${g3g_evidence}/installed-determinism/libeshkol_transformer_g3g_p2g2.a"; then
  g3g_compile "${g3g_cxx}" -O 0 -L "${g3g_evidence}/installed-determinism" \
    --lib eshkol_transformer_g3g_p2g2 \
    "${PROJECT_ROOT}/tests/g3g_p2g2/public_runtime.esk" \
    -o "${g3g_evidence}/public-runtime-b" \
    >"${g3g_evidence}/public-b.compile.stdout" \
    2>"${g3g_evidence}/public-b.compile.stderr"
  g3g_ckpt_dir="${g3g_evidence}/ckpt-determinism"
  g3g_prepare_ckpt_dir "${g3g_ckpt_dir}"
  ESHKOL_ARENA_POISON=1 timeout --foreground --signal=TERM --kill-after=5s 180s \
    "${g3g_evidence}/public-runtime-b" "${g3g_ckpt_dir}" \
    >"${g3g_evidence}/determinism-run.stdout" \
    2>"${g3g_evidence}/determinism-run.stderr"
  test ! -s "${g3g_evidence}/determinism-run.stderr"
  cmp "${g3g_evidence}/normal.stdout" "${g3g_evidence}/determinism-run.stdout"
  g3g_verify_ckpt_dir "${g3g_ckpt_dir}"
fi

for g3g_compile_log in \
    compile_api.compile-only.stderr \
    public_runtime.compile-only.stderr \
    public.compile.stderr \
    sanitize.compile.stderr; do
  if grep -Fq 'Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root' \
      "${g3g_evidence}/${g3g_compile_log}"; then
    die "G3-G P2/G2 compile log silently disabled AOT module cache: ${g3g_compile_log}"
  fi
done

if git -C "${PROJECT_ROOT}" rev-parse --is-inside-work-tree \
    >/dev/null 2>&1; then
  git -C "${PROJECT_ROOT}" diff --check
fi
cat "${g3g_evidence}/static.stdout"
cat "${g3g_evidence}/normal.stdout"
