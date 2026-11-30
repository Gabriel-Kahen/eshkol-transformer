#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

cd "${PROJECT_ROOT}"
for command in ar cmp find git python3 rg sha256sum sort timeout wc xargs; do
  require_command "${command}"
done
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1

if [[ -n "${MOD5_V256_C2_EVIDENCE_DIR:-}" ]]; then
  work="${MOD5_V256_C2_EVIDENCE_DIR}"
  [[ "${work}" == /* && -d "${work}" ]] || \
    die "MOD5_V256_C2_EVIDENCE_DIR must be an existing absolute directory"
  [[ -z "$(find "${work}" -mindepth 1 -print -quit)" ]] || \
    die "MOD5_V256_C2_EVIDENCE_DIR must be empty"
else
  mkdir -p "$(project_build_dir)"
  work="$(mktemp -d "$(project_build_dir)/.mod5-v256-c2.XXXXXX")"
fi

diagnostics() {
  local status=$?
  if (( status != 0 )); then
    for log in "${work}"/{native-compile,compile,bridge-test}.{stdout,stderr} \
               "${work}"/live/*.{stdout,stderr} \
               "${work}"/fresh/*/*.{stdout,stderr}; do
      if [[ -s "${log}" ]]; then
        tail -n 80 "${log}" >&2
      fi
    done
  fi
  if [[ -z "${MOD5_V256_C2_EVIDENCE_DIR:-}" ]]; then
    rm -rf -- "${work}"
  fi
  return "${status}"
}
trap diagnostics EXIT

source_snapshot() {
  local label=$1 first last
  first="$(git rev-parse --verify HEAD)" || return
  GIT_OPTIONAL_LOCKS=0 git status --porcelain=v1 --untracked-files=all \
    --ignore-submodules=none >"${work}/source-${label}.status" || return
  last="$(git rev-parse --verify HEAD)" || return
  if [[ "${first}" != "${last}" ]]; then
    printf '%s\n' "HEAD moved during status observation" \
      >>"${work}/source-${label}.status" || return
  fi
  printf '%s\n' "${first}"
}
if [[ -n "${MOD5_V256_C2_EVIDENCE_DIR:-}" ]]; then
  head_before="$(source_snapshot before)"
fi

verify_toolchain
cc=
cxx=
resolve_provenance_compilers cc cxx \
  "${CC:-$(lock_value supported_cc)}" "${CXX:-$(lock_value supported_cxx)}"
runner="$(eshkol_build_dir)/eshkol-run"

mkdir -p "${work}/native" "${work}/cache" "${work}/negatives" \
         "${work}/live/untied" "${work}/live/tied"

python3 -B -m tests.mod5.mod5_v256_c2_fixture build "${work}/fixture" >/dev/null
python3 -B -m tests.mod5.mod5_v256_c2_fixture verify "${work}/fixture" >/dev/null

python3 -B - "${work}" <<'PY'
from pathlib import Path
import sys

from tests.c2.test_checkpoint_format import make_fixture
from tests.d2.test_resources import write_d1_resource
from tests.mod5 import mod5_v256_c2_fixture as fx
from tests.t1.reference import encode_artifact, encode_bytes, fingerprint
from tests.x1 import manifest_format as x1

work = Path(sys.argv[1])
negatives = work / "negatives"
(negatives / "overlap-16.c2").write_bytes(make_fixture(model_shape=(16,))[0])
(negatives / "transposed-16x256.c2").write_bytes(make_fixture(model_shape=(16, 256))[0])

# Alternate valid D1 corpus bound to the same T1 byte tokenizer and X1 config,
# with distinct document bytes so its D1 manifest digest and epoch cursor differ.
alt = work / "fixture-alt-d2"
alt.mkdir()
(alt / "tokenizer.etok").write_bytes(encode_artifact(fx.TOKENIZER))
(alt / "config.json").write_bytes(x1.canonical_bytes(fx.X1_INPUT))
(alt / "expected-x1.json").write_bytes(fx.expected_resolved_x1())
alt_docs = tuple(bytes((b ^ 0x55) for b in doc) for doc in fx.DOCUMENTS)
alt_train = alt / "train"
alt_train.mkdir()
for idx, doc in enumerate(alt_docs):
    (alt_train / f"doc-{idx}.bin").write_bytes(doc)
write_d1_resource(
    alt_train,
    tuple(encode_bytes(fx.TOKENIZER, doc) for doc in alt_docs),
    fingerprint=fingerprint(fx.TOKENIZER),
    vocab=fx.VOCAB,
)
PY

flags=(-std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow
       -Wsign-conversion -ffp-contract=off -fexcess-precision=standard
       -frounding-math -fno-fast-math -fPIC -fvisibility=hidden
       -fno-common -fstack-protector-all -I include -I native -I tests/mod5)
v256_storage=(-DET_I2_PRIVATE_MOD5_WIDTH16_STORAGE_COPY
              -DET_I2_PRIVATE_MOD5_WIDTH16_V256_STORAGE_COPY)
compile() {
  local source=$1
  shift
  "${cc}" "${flags[@]}" "$@" -c "${source}" \
    -o "${work}/native/$(basename "${source%.c}").o"
}
{
  compile native/i2_wave2_package_bridge.c \
    -DET_I2_NATIVE_HELPERS_ONLY -DET_C2_I2_MODEL_COPY
  compile native/o2_wave2_package_bridge.c \
    -DET_O2_NATIVE_HELPERS_ONLY -DET_C2_O2_RECONSTRUCT_BRIDGE
  compile native/p1_identity.c -DET_P1_TRUSTED_BUILD=1
  compile native/k2_capabilities.c \
    -DET_C2_CARRIER_FACTORIES -DET_K2_PRIVATE_MOD5_V256 "${v256_storage[@]}"
  compile native/f32_tensor.c "${v256_storage[@]}"
  for source in mod5_primitives_provider data_io checkpoint_io \
                kernel_abi i64_tensor t1_i64_shell d2_native o2_optimizer \
                c2_x1_canonical c2_checkpoint_codec c2_checkpoint_format \
                c2_checkpoint_save_bridge c2_checkpoint_reader c2_checkpoint_core \
                c2_checkpoint_load_bridge c2_checkpoint_inspect_bridge; do
    compile "native/${source}.c"
  done
  compile tests/mod5/mod5_v256_c2_transfer.c
  compile tests/mod5/mod5_v256_c2_witness_bridge.c
  ar rcsD "${work}/native/libmod5_v256_c2_witness.a" "${work}/native/"*.o
  "${cc}" "${flags[@]}" tests/mod5/test_mod5_v256_c2_witness_bridge.c \
    "${work}/native/libmod5_v256_c2_witness.a" -lm -o "${work}/bridge-test"
} >"${work}/native-compile.stdout" 2>"${work}/native-compile.stderr"
test ! -s "${work}/native-compile.stderr"
"${work}/bridge-test" >"${work}/bridge-test.stdout" 2>"${work}/bridge-test.stderr"
test ! -s "${work}/bridge-test.stderr"

env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
  ESHKOL_JIT_CACHE=0 XDG_CACHE_HOME="${work}/cache" \
  ESHKOL_LIB_DIR="${PROJECT_ROOT}/lib" ESHKOL_CXX_COMPILER="${cxx}" \
  timeout --foreground --signal=TERM --kill-after=5s 900s "${runner}" \
    --strict-types --no-stdlib -O 0 -I native -I internal/p1/lib \
    -I internal/c1/lib -I internal/t2/lib -I internal/t1/lib -I internal/d2/lib \
    -I src -I lib -L "${work}/native" --lib mod5_v256_c2_witness \
    tests/mod5/mod5_v256_c2_witness.esk -o "${work}/mod5-v256-c2" \
    >"${work}/compile.stdout" 2>"${work}/compile.stderr"
test ! -s "${work}/compile.stderr"

run_fixture() {
  local log=$1 fixture_arg=$2 out_arg=$3 variant_arg=$4
  shift 4
  ESHKOL_ARENA_POISON=1 timeout --foreground --signal=TERM --kill-after=5s \
    180s "${work}/mod5-v256-c2" "${fixture_arg}" "${out_arg}" "${variant_arg}" "$@" \
    >"${log}.stdout" 2>"${log}.stderr"
}

for variant in untied tied; do
  expected_tensors=36
  if [[ "${variant}" == tied ]]; then expected_tensors=34; fi
  run_fixture "${work}/live/${variant}" "${work}/fixture" \
    "${work}/live/${variant}" "${variant}" live \
    "${work}/negatives/overlap-16.c2" "${work}/negatives/transposed-16x256.c2"
  test ! -s "${work}/live/${variant}.stderr"
  rg -x "MOD5/V256-C2 PASS [0-9]+ checks, ${variant}, live, 2 \\+ 4 updates, ${expected_tensors} exact tensors" \
    "${work}/live/${variant}.stdout"
  cmp "${work}/live/${variant}/split.c2" "${work}/live/${variant}/loaded.c2"
  cmp "${work}/live/${variant}/split.c2" "${work}/live/${variant}/receiver.c2"
  for update in 3 4 5 6; do
    cmp "${work}/live/${variant}/source-${update}.c2" \
        "${work}/live/${variant}/receiver-${update}.c2"
  done
done

fresh="${work}/fresh"
for variant in untied tied; do
  vdir="${fresh}/${variant}"
  mkdir -p "${vdir}"/{uninterrupted,produce,produce-foreign,produce-alt-d2,resume}
  mkdir -p "${vdir}"/{reject-corrupt,reject-wrong-tie,reject-transposed,reject-overlap,reject-x1,reject-d2,reject-t1}
  for mode in uninterrupted produce produce-foreign; do
    run_fixture "${vdir}/${mode}" "${work}/fixture" "${vdir}/${mode}" "${variant}" "${mode}"
    test ! -s "${vdir}/${mode}.stderr"
    rg -x "MOD5/V256-C2 PASS [0-9]+ checks, ${variant}, ${mode}" "${vdir}/${mode}.stdout"
  done
  run_fixture "${vdir}/produce-alt-d2" "${work}/fixture-alt-d2" \
    "${vdir}/produce-alt-d2" "${variant}" produce
  test ! -s "${vdir}/produce-alt-d2.stderr"
  rg -x "MOD5/V256-C2 PASS [0-9]+ checks, ${variant}, produce" "${vdir}/produce-alt-d2.stdout"

  run_fixture "${vdir}/resume" "${work}/fixture" "${vdir}/resume" \
    "${variant}" resume "${vdir}/produce/2.c2"
  test ! -s "${vdir}/resume.stderr"
  rg -x "MOD5/V256-C2 PASS [0-9]+ checks, ${variant}, resume" "${vdir}/resume.stdout"
done

python3 -B - "${work}/fixture" "${fresh}" <<'PYTHON'
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

from tests.c2.test_checkpoint_format import C2_DOMAIN, CURSOR_DOMAIN

fixture = json.loads((Path(sys.argv[1]) / "fixture.json").read_text())
oracle_cursors = fixture["oracle_cursor_sha256_by_next_ordinal"]
fresh = Path(sys.argv[2])

def resign_wrong_t1(raw: bytes) -> bytes:
    """Create a valid-checksum V256 C2 image with an alternate T1 fingerprint."""
    buf = bytearray(raw)
    fp_len = struct.unpack_from("<I", buf, 136)[0]
    cursor_len = struct.unpack_from("<I", buf, 128)[0]
    epoch_len = struct.unpack_from("<I", buf, 132)[0]
    x1_len = struct.unpack_from("<Q", buf, 120)[0]
    if fp_len != 96 or cursor_len != 304 or epoch_len != 304:
        raise SystemExit("unexpected V256 C2 header sizes")
    alt_fp = b"sha256:eshkol-byte-tokenizer-v1:" + (b"0" * 64)
    if bytes(buf[256:256 + fp_len]) == alt_fp:
        alt_fp = b"sha256:eshkol-byte-tokenizer-v1:" + (b"1" * 64)
    buf[256:256 + fp_len] = alt_fp
    cur_off = 256 + fp_len + 93 + 19 + 57 + 71 + x1_len
    ep_off = cur_off + cursor_len
    for off in (cur_off, ep_off):
        hdr_len = cursor_len - 32
        buf[off + 176:off + hdr_len] = alt_fp
        buf[off + hdr_len:off + cursor_len] = hashlib.sha256(
            CURSOR_DOMAIN + bytes(buf[off:off + hdr_len])
        ).digest()
    buf[-32:] = hashlib.sha256(C2_DOMAIN + bytes(buf[:-32])).digest()
    return bytes(buf)

for variant in ("untied", "tied"):
    vdir = fresh / variant
    for mode, ckpts, losses, cursors, has_final in (
        ("uninterrupted", range(1, 7), range(1, 7), range(0, 7), True),
        ("produce", range(1, 3), range(1, 3), range(0, 3), False),
        ("produce-foreign", range(1, 3), range(1, 3), range(0, 3), False),
        ("produce-alt-d2", range(1, 3), range(1, 3), range(0, 3), False),
        ("resume", range(2, 7), range(3, 7), range(2, 7), True),
    ):
        out = vdir / mode
        expected = {f"{s}.c2" for s in ckpts}
        expected.update(f"{s}.loss" for s in losses)
        expected.update(f"{s}.logits" for s in losses)
        expected.update(f"cursor-{c}.bin" for c in cursors)
        if has_final:
            expected.update({"final-doc0.loss", "final-doc0.logits"})
        actual = {p.name for p in out.iterdir()}
        if actual != expected:
            raise SystemExit(f"{variant}/{mode} unexpected inventory: {sorted(actual ^ expected)}")
        for s in losses:
            lbits = (out / f"{s}.loss").read_bytes()
            if len(lbits) != 8:
                raise SystemExit(f"bad loss size: {out}/{s}.loss")
            val, = struct.unpack("<d", lbits)
            if not math.isfinite(val) or val <= 0.0:
                raise SystemExit(f"non-positive/non-finite loss: {out}/{s}.loss")
            lg = (out / f"{s}.logits").read_bytes()
            if len(lg) != 8 * 256 * 4:
                raise SystemExit(f"bad logits size: {out}/{s}.logits")
            if not all(math.isfinite(x) for (x,) in struct.iter_unpack("<f", lg)):
                raise SystemExit(f"non-finite logits: {out}/{s}.logits")
        if mode != "produce-alt-d2":
            for c in cursors:
                got = hashlib.sha256((out / f"cursor-{c}.bin").read_bytes()).hexdigest()
                if got != oracle_cursors[c]:
                    raise SystemExit(f"{variant}/{mode} cursor-{c} mismatch: {got} != {oracle_cursors[c]}")
        if has_final:
            f_loss, = struct.unpack("<d", (out / "final-doc0.loss").read_bytes())
            if not math.isfinite(f_loss) or f_loss <= 0.0:
                raise SystemExit(f"invalid final-doc0 loss in {variant}/{mode}")
            f_lg = (out / "final-doc0.logits").read_bytes()
            if len(f_lg) != 8 * 256 * 4 or not all(
                math.isfinite(x) for (x,) in struct.iter_unpack("<f", f_lg)
            ):
                raise SystemExit(f"invalid final-doc0 logits in {variant}/{mode}")

    # Verify doc-0 loss strictly decreased from update 1 pre-step to post-update 6.
    loss_1, = struct.unpack("<d", (vdir / "uninterrupted/1.loss").read_bytes())
    loss_final, = struct.unpack("<d", (vdir / "uninterrupted/final-doc0.loss").read_bytes())
    if not (loss_final < loss_1):
        raise SystemExit(f"{variant}: doc-0 loss did not decrease ({loss_1} -> {loss_final})")
    if (vdir / "uninterrupted/1.logits").read_bytes() == (vdir / "uninterrupted/final-doc0.logits").read_bytes():
        raise SystemExit(f"{variant}: doc-0 logits did not change after 6 updates")

    # Derive corrupted and wrong-T1 variants from real produce/2.c2.
    raw = (vdir / "produce/2.c2").read_bytes()
    corrupt = bytearray(raw)
    corrupt[-1] ^= 1
    (vdir / "corrupt.c2").write_bytes(corrupt)
    (vdir / "wrong-t1.c2").write_bytes(resign_wrong_t1(raw))
PYTHON

for variant in untied tied; do
  vdir="${fresh}/${variant}"
  for c in 0 1 2; do
    cmp "${vdir}/uninterrupted/cursor-${c}.bin" "${vdir}/produce/cursor-${c}.bin"
  done
  for update in 1 2; do
    cmp "${vdir}/uninterrupted/${update}.c2" "${vdir}/produce/${update}.c2"
    cmp "${vdir}/uninterrupted/${update}.loss" "${vdir}/produce/${update}.loss"
    cmp "${vdir}/uninterrupted/${update}.logits" "${vdir}/produce/${update}.logits"
  done
  cmp "${vdir}/uninterrupted/2.c2" "${vdir}/resume/2.c2"
  cmp "${vdir}/uninterrupted/cursor-2.bin" "${vdir}/resume/cursor-2.bin"
  for update in 3 4 5 6; do
    cmp "${vdir}/uninterrupted/${update}.c2" "${vdir}/resume/${update}.c2"
    cmp "${vdir}/uninterrupted/${update}.loss" "${vdir}/resume/${update}.loss"
    cmp "${vdir}/uninterrupted/${update}.logits" "${vdir}/resume/${update}.logits"
    cmp "${vdir}/uninterrupted/cursor-${update}.bin" "${vdir}/resume/cursor-${update}.bin"
  done
  cmp "${vdir}/uninterrupted/final-doc0.loss" "${vdir}/resume/final-doc0.loss"
  cmp "${vdir}/uninterrupted/final-doc0.logits" "${vdir}/resume/final-doc0.logits"
done

reject_resume() {
  local variant=$1 label=$2 input=$3 status=$4 expected=$5
  local vdir="${fresh}/${variant}"
  local out_dir="${vdir}/${label}"
  # Pre-populate a sentinel file to verify rejected resume leaves prior state untouched.
  printf 'untouched-%s-%s\n' "${variant}" "${label}" >"${out_dir}/.sentinel"
  local sentinel_before
  sentinel_before="$(sha256sum <"${out_dir}/.sentinel")"
  if run_fixture "${vdir}/${label}" "${work}/fixture" "${out_dir}" \
       "${variant}" resume "${input}"; then
    die "unexpected success for ${variant}/${label}"
  else
    [[ $? == "${status}" ]] || die "unexpected exit status for ${variant}/${label}"
  fi
  test ! -s "${vdir}/${label}.stderr"
  test "$(wc -l <"${vdir}/${label}.stdout")" -eq 1
  rg -x "${expected}" "${vdir}/${label}.stdout"
  local entries
  entries="$(find "${out_dir}" -mindepth 1 -maxdepth 1 | sort)"
  [[ "${entries}" == "${out_dir}/.sentinel" ]] || \
    die "${variant}/${label} published unexpected output: ${entries}"
  [[ "$(sha256sum <"${out_dir}/.sentinel")" == "${sentinel_before}" ]] || \
    die "${variant}/${label} modified pre-existing sentinel"
}

for variant in untied tied; do
  other=tied
  if [[ "${variant}" == tied ]]; then other=untied; fi
  vdir="${fresh}/${variant}"
  reject_resume "${variant}" reject-corrupt "${vdir}/corrupt.c2" 2 \
    'MOD5/V256-C2 ERROR corrupt-data checkpoint-load .+'
  reject_resume "${variant}" reject-wrong-tie "${fresh}/${other}/produce/2.c2" 2 \
    'MOD5/V256-C2 ERROR shape-mismatch checkpoint-load .+'
  reject_resume "${variant}" reject-transposed "${work}/negatives/transposed-16x256.c2" 2 \
    'MOD5/V256-C2 ERROR unsupported checkpoint-load .+'
  reject_resume "${variant}" reject-overlap "${work}/negatives/overlap-16.c2" 2 \
    'MOD5/V256-C2 ERROR shape-mismatch checkpoint-load .+'
  reject_resume "${variant}" reject-x1 "${vdir}/produce-foreign/2.c2" 1 \
    'MOD5/V256-C2 FAIL X1 identity matches the initialized geometry and run seed'
  reject_resume "${variant}" reject-d2 "${vdir}/produce-alt-d2/2.c2" 1 \
    'MOD5/V256-C2 FAIL D2 epoch-start cursor matches the initialized dataset'
  reject_resume "${variant}" reject-t1 "${vdir}/wrong-t1.c2" 1 \
    'MOD5/V256-C2 FAIL T1 tokenizer identity matches the initialized tokenizer'
done

summary="untied (36 tensors) + tied (34 tensors): 2 live + 24 fresh-process runs, 14 exact C2 + 14 exact loss + 14 exact logit + 16 exact cursor comparisons, 14 no-output rejections"
printf 'MOD5/V256-C2 PASS %s\n' "${summary}"

if [[ -n "${MOD5_V256_C2_EVIDENCE_DIR:-}" ]]; then
  head_after="$(source_snapshot after)"
  runner_checksum="$(sha256sum <"${runner}")"
  {
    if [[ "${head_before}" == "${head_after}" && \
          ! -s "${work}/source-before.status" && ! -s "${work}/source-after.status" ]]; then
      source_tree="$(git rev-parse --verify "${head_before}^{tree}")"
      printf 'source_status\tclean\n'
      printf 'source_commit\t%s\n' "${head_before}"
      printf 'source_tree\t%s\n' "${source_tree}"
    else
      printf 'source_status\tworking-tree\n'
      printf 'observed_head_before\t%s\n' "${head_before}"
      printf 'observed_head_after\t%s\n' "${head_after}"
    fi
    printf 'runner_sha256\t%s\n' "${runner_checksum%% *}"
    printf 'untied_live\t%s\n' "$(cat "${work}/live/untied.stdout")"
    printf 'tied_live\t%s\n' "$(cat "${work}/live/tied.stdout")"
    printf 'summary\t%s\n' "${summary}"
  } >"${work}/manifest.tsv"
  (
    cd "${work}"
    {
      printf '%s\0' manifest.tsv source-before.status source-after.status \
        native/libmod5_v256_c2_witness.a native-compile.stdout native-compile.stderr \
        bridge-test.stdout bridge-test.stderr mod5-v256-c2 compile.stdout compile.stderr
      find fixture fixture-alt-d2 negatives live fresh -type f -print0
    } | sort -z | xargs -0 sha256sum >SHA256SUMS
  )
  seal_checksum="$(sha256sum <"${work}/SHA256SUMS")"
  printf 'MOD5/V256-C2 evidence: %s\n' "${work}"
  printf 'MOD5/V256-C2 evidence seal: %s\n' "${seal_checksum%% *}"
fi
