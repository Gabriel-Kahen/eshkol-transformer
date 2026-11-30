#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

verify_toolchain
for command in ar cmp diff flock mktemp python3 sha256sum timeout; do
  require_command "${command}"
done

evidence="${DATA4_Q_T2N_E2E_EVIDENCE_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/eshkol-data4-q-t2n-e2e.XXXXXX")}"
if [[ -d "${evidence}" && -n "$(ls -A -- "${evidence}")" ]]; then
  die "evidence directory must be empty: ${evidence}"
fi
mkdir -p -- "${evidence}"/{build/pipeline,build/trainer,first/corpus,second/corpus}
mkdir -p -- "${evidence}"/negative/{swap-a,swap-b,over-e2e-dir}
mkdir -p -- "${evidence}"/noclobber/{has-receipt,has-manifest-tmp,clean-for-etbpe,clean-for-tsv,clean-for-notdir}
evidence="$(realpath -- "${evidence}")"
cd -- "${PROJECT_ROOT}"

# Serialize heavy Eshkol AOT builds.
exec 9>/tmp/eshkol-transformer-heavy-build.lock
flock -x 9

runner="$(eshkol_build_dir)/eshkol-run"
provenance="$(eshkol_build_dir)/eshkol-transformer-provenance.tsv"
cc="$(tsv_value "${provenance}" cc_path)"
cxx="$(tsv_value "${provenance}" cxx_path)"

CC="${cc}" CXX="${cxx}" \
  bash "${PROJECT_ROOT}/scripts/build-data4-pipeline.sh" \
    "${evidence}/build/pipeline" normal >"${evidence}/pipeline-archive.log" 2>&1
CC="${cc}" CXX="${cxx}" \
  bash "${PROJECT_ROOT}/scripts/build-t2-trainer.sh" \
    "${evidence}/build/trainer" normal >"${evidence}/trainer-archive.log" 2>&1

native_objects=()
for source in data_io checkpoint_io kernel_abi i64_tensor t1_i64_shell p1_identity t2_native_bpe_import; do
  object="${evidence}/build/${source}.o"
  extra_flags=()
  if [[ "${source}" == p1_identity ]]; then
    extra_flags=(-DET_P1_TRUSTED_BUILD=1)
  fi
  "${cc}" -std=c11 -Wall -Wextra -Werror -Wpedantic \
    -fstack-protector-all -fPIC -fvisibility=hidden -fno-common \
    "${extra_flags[@]}" \
    -I "${PROJECT_ROOT}/include" -I "${PROJECT_ROOT}/native" \
    -I "${PROJECT_ROOT}/src" \
    -c "${PROJECT_ROOT}/native/${source}.c" -o "${object}"
  native_objects+=("${object}")
done

binary="${evidence}/build/data4-q-t2n-e2e"
if ! timeout --foreground --kill-after=5s 300s "${runner}" \
  --strict-types --optimize 0 --no-stdlib \
  -I "${PROJECT_ROOT}/internal/p1/lib" \
  -I "${PROJECT_ROOT}/internal/c1/lib" \
  -I "${PROJECT_ROOT}/internal/t2/lib" \
  -I "${PROJECT_ROOT}/internal/t1/lib" \
  -I "${PROJECT_ROOT}/internal/data4/lib" \
  -I "${PROJECT_ROOT}/src" \
  -I "${PROJECT_ROOT}/lib" \
  -I "${PROJECT_ROOT}/native" \
  -L "${evidence}/build/pipeline" \
  -L "${evidence}/build/trainer" \
  --lib eshkol_transformer_data4_pipeline \
  --lib eshkol_transformer_t2_trainer_aot \
  --lib eshkol_transformer_t2_trainer \
  "${PROJECT_ROOT}/tests/data4/test_data4_q_t2n_e2e.esk" \
  "${native_objects[@]}" \
  -o "${binary}" >"${evidence}/compile.log" 2>&1 || [[ ! -x "${binary}" ]]; then
  tail -120 "${evidence}/compile.log" >&2
  die "DATA4-Q + T2-N E2E AOT compilation failed"
fi

run_mode() {
  local label="$1"
  shift
  if ! timeout --foreground --kill-after=5s 60s "${binary}" "$@" \
    >"${evidence}/${label}.stdout" 2>"${evidence}/${label}.stderr" ||
    [[ -s "${evidence}/${label}.stderr" ]]; then
    cat "${evidence}/${label}."{stdout,stderr} >&2
    die "DATA4-Q + T2-N E2E failed in ${label}"
  fi
}

# 1. Two-process deterministic E2E execution.
run_mode first e2e "${evidence}/first"
run_mode second e2e "${evidence}/second"
cmp -- "${evidence}/first.stdout" "${evidence}/second.stdout"
diff -r -- "${evidence}/first" "${evidence}/second"

# Fresh-process verify on both runs.
run_mode verify-first verify "${evidence}/first"
run_mode verify-second verify "${evidence}/second"
cmp -- "${evidence}/verify-first.stdout" "${evidence}/verify-second.stdout"

# Independent structural and cryptographic check of the manifest-bound receipt.
python3 - "${evidence}/first" <<'PY'
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
corpus = root / "corpus"
manifest = (corpus / "manifest.etm").read_bytes()
receipt = (corpus / "data4-quality-receipt.tsv").read_bytes()

assert receipt.endswith(b"\n")
assert all(b in (9, 10) or 32 <= b <= 126 for b in receipt)
prefix, outer_chk = receipt.rsplit(b"checksum\t", 1)
assert outer_chk == hashlib.sha256(prefix).hexdigest().encode("ascii") + b"\n"

begin_marker = b"quality-report-begin\n"
end_marker = b"quality-report-end\n"
bpos = receipt.index(begin_marker)
header_lines = receipt[:bpos].decode("ascii").splitlines()
kv = {}
for line in header_lines:
    parts = line.split("\t")
    kv[parts[0]] = parts[1:]

assert kv["format"] == ["eshkol-data4-quality-receipt"]
assert kv["version"] == ["1", "0"]
assert len(kv["tokenizer-fingerprint"]) == 1
assert kv["tokenizer-fingerprint"][0].startswith("sha256:eshkol-bpe-tokenizer-v1:")
assert 1 <= len(kv["tokenizer-fingerprint"][0]) <= 192
assert kv["manifest-sha256"] == [hashlib.sha256(manifest).hexdigest()]

rlen = int(kv["quality-report-bytes"][0])
rstart = bpos + len(begin_marker)
embedded = receipt[rstart:rstart + rlen]
assert receipt[rstart + rlen:].startswith(end_marker)
assert kv["quality-report-sha256"] == [hashlib.sha256(embedded).hexdigest()]

assert embedded.startswith(b"format\teshkol-data4-corpus-pipeline-report\nversion\t1\t0\n")
inner_prefix, inner_chk = embedded.rsplit(b"checksum\t", 1)
assert inner_chk == hashlib.sha256(inner_prefix).hexdigest().encode("ascii") + b"\n"
PY

# 2. Negative tests: swap, tamper/reseal, wrong fingerprint, ETBPE100 bounds & corrupt.
python3 - "${evidence}/first/trained.etbpe" "${evidence}/negative" <<'PY'
from pathlib import Path
import sys

art = Path(sys.argv[1]).read_bytes()
neg = Path(sys.argv[2])
(neg / "bad-checksum.etbpe").write_bytes(art[:-1] + bytes([art[-1] ^ 1]))
(neg / "truncated.etbpe").write_bytes(art[:-4])
(neg / "wrong-version.etbpe").write_bytes(art[:8] + b"\x02" + art[9:])
(neg / "link.etbpe").symlink_to(sys.argv[1])
PY
run_mode negative negative "${evidence}/first" "${evidence}/negative"
[[ -z "$(ls -A -- "${evidence}/negative/over-e2e-dir")" ]] || \
  die "rejected over-limit E2E target populated corpus directory"

# 3. Corrupt shard and corrupt manifest rejection.
cp -a -- "${evidence}/first/corpus" "${evidence}/corrupt-shard"
python3 - "${evidence}/corrupt-shard/shard-0000000000000000.ets" <<'PY'
from pathlib import Path
import sys

p = Path(sys.argv[1])
b = p.read_bytes()
p.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
PY
run_mode corrupt-shard corrupt "${evidence}/first" "${evidence}/corrupt-shard"

cp -a -- "${evidence}/first/corpus" "${evidence}/corrupt-manifest"
python3 - "${evidence}/corrupt-manifest/manifest.etm" <<'PY'
from pathlib import Path
import sys

p = Path(sys.argv[1])
b = p.read_bytes()
p.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
PY
run_mode corrupt-manifest corrupt "${evidence}/first" "${evidence}/corrupt-manifest"

# 4. Preexisting target directory/file/symlink rejection with zero clobbering.
printf 'sentinel receipt\n' >"${evidence}/noclobber/has-receipt/data4-quality-receipt.tsv"
printf 'sentinel manifest tmp\n' >"${evidence}/noclobber/has-manifest-tmp/manifest.etm.tmp"
printf 'sentinel etbpe\n' >"${evidence}/noclobber/existing.etbpe"
printf 'sentinel tsv\n' >"${evidence}/noclobber/existing.tsv"
printf 'sentinel regular file\n' >"${evidence}/noclobber/not-a-directory"
printf 'sentinel symlink target\n' >"${evidence}/noclobber/receipt-link-target.tsv"
ln -s "receipt-link-target.tsv" "${evidence}/noclobber/receipt-link.tsv"
ln -s "missing-target.tsv" "${evidence}/noclobber/dangling-link.tsv"

(
  cd -- "${evidence}/noclobber"
  sha256sum \
    has-receipt/data4-quality-receipt.tsv \
    has-manifest-tmp/manifest.etm.tmp \
    existing.etbpe \
    existing.tsv \
    not-a-directory \
    receipt-link-target.tsv > "${evidence}/SHA256SUMS.noclobber"
)

run_mode noclobber noclobber "${evidence}/first" "${evidence}/noclobber"

(
  cd -- "${evidence}/noclobber"
  sha256sum --check --quiet "${evidence}/SHA256SUMS.noclobber"
)
[[ "$(ls -A -- "${evidence}/noclobber/has-receipt")" == "data4-quality-receipt.tsv" ]] || \
  die "preexisting receipt directory was modified"
[[ "$(ls -A -- "${evidence}/noclobber/has-manifest-tmp")" == "manifest.etm.tmp" ]] || \
  die "preexisting manifest.etm.tmp directory was modified"
for clean_dir in clean-for-etbpe clean-for-tsv clean-for-notdir; do
  [[ -z "$(ls -A -- "${evidence}/noclobber/${clean_dir}")" ]] || \
    die "noclobber failure leaked files into ${clean_dir}"
done
[[ -L "${evidence}/noclobber/receipt-link.tsv" ]] || die "receipt symlink was replaced"
[[ -L "${evidence}/noclobber/dangling-link.tsv" && ! -e "${evidence}/noclobber/dangling-link.tsv" ]] || \
  die "dangling receipt symlink was clobbered"

(
  cd -- "${evidence}"
  sha256sum \
    pipeline-archive.log trainer-archive.log compile.log \
    build/data4-q-t2n-e2e \
    first/trained.etbpe first/tokenizer.tsv first/corpus/* \
    second/trained.etbpe second/tokenizer.tsv second/corpus/* \
    first.stdout second.stdout verify-first.stdout verify-second.stdout \
    negative.stdout corrupt-shard.stdout corrupt-manifest.stdout noclobber.stdout \
    > SHA256SUMS
  sha256sum --check --quiet SHA256SUMS
)

cat "${evidence}/"{first,verify-first,negative,corrupt-shard,corrupt-manifest,noclobber}.stdout
printf 'DATA4-Q + T2-N E2E gate passed; evidence: %s\n' "${evidence}"
