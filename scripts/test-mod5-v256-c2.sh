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
    for log in "${work}"/{native-compile,compile}.{stdout,stderr} \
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

python3 -B -m tests.mod5.mod5_v256_c2_source "${work}"
python3 -B -m tests.mod5.mod5_v256_c2_fixture verify "${work}/training" >/dev/null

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
    -DET_C2_CARRIER_FACTORIES -DET_K2_PRIVATE_MOD5_V256 -DET_K2_TESTING "${v256_storage[@]}"
  compile native/f32_tensor.c "${v256_storage[@]}"
  for source in mod5_primitives_provider mod5_eshkol_bridge data_io checkpoint_io \
                kernel_abi i64_tensor t1_i64_shell d2_native o2_optimizer \
                c2_x1_canonical c2_checkpoint_codec c2_checkpoint_format \
                c2_checkpoint_save_bridge c2_checkpoint_reader c2_checkpoint_core \
                c2_checkpoint_load_bridge c2_checkpoint_inspect_bridge; do
    compile "native/${source}.c"
  done
  compile tests/mod5/mod5_v256_c2_transfer.c
  compile tests/mod5/mod5_v256_c2_witness_bridge.c
  compile tests/mod5/mod5_v256_decoder_adamw_bridge.c
  ar rcsD "${work}/native/libmod5_v256_c2_witness.a" "${work}/native/"*.o
} >"${work}/native-compile.stdout" 2>"${work}/native-compile.stderr"
test ! -s "${work}/native-compile.stderr"

env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
  ESHKOL_JIT_CACHE=0 XDG_CACHE_HOME="${work}/cache" \
  ESHKOL_LIB_DIR="${PROJECT_ROOT}/lib" ESHKOL_CXX_COMPILER="${cxx}" \
  timeout --foreground --signal=TERM --kill-after=5s 900s "${runner}" \
    --strict-types --no-stdlib -O 0 -I native -I internal/p1/lib \
    -I internal/c1/lib -I internal/t2/lib -I internal/t1/lib -I internal/d2/lib \
    -I src -I lib -L "${work}/native" --lib mod5_v256_c2_witness \
    "${work}/witness.esk" -o "${work}/mod5-v256-c2" \
    >"${work}/compile.stdout" 2>"${work}/compile.stderr"
test ! -s "${work}/compile.stderr"

run_fixture() {
  local log=$1 fixture_arg=$2 out_arg=$3 variant_arg=$4
  shift 4
  local model="${work}/evaluation/model.etcp"
  if [[ "${variant_arg}" == tied ]]; then model="${work}/tied.etcp"; fi
  ESHKOL_ARENA_POISON=1 timeout --foreground --signal=TERM --kill-after=5s \
    180s "${work}/mod5-v256-c2" "${fixture_arg}" "${model}" "${out_arg}" "${variant_arg}" "$@" \
    >"${log}.stdout" 2>"${log}.stderr"
}

for variant in untied tied; do
  expected_tensors=36
  if [[ "${variant}" == tied ]]; then expected_tensors=34; fi
  run_fixture "${work}/live/${variant}" "${work}/training" \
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
  for mode in uninterrupted produce produce-foreign; do
    run_fixture "${vdir}/${mode}" "${work}/training" "${vdir}/${mode}" "${variant}" "${mode}"
    test ! -s "${vdir}/${mode}.stderr"
    rg -x "MOD5/V256-C2 PASS [0-9]+ checks, ${variant}, ${mode}" "${vdir}/${mode}.stdout"
  done
  run_fixture "${vdir}/produce-alt-d2" "${work}/fixture-alt-d2" \
    "${vdir}/produce-alt-d2" "${variant}" produce
  test ! -s "${vdir}/produce-alt-d2.stderr"
  rg -x "MOD5/V256-C2 PASS [0-9]+ checks, ${variant}, produce" "${vdir}/produce-alt-d2.stdout"

  run_fixture "${vdir}/resume" "${work}/training" "${vdir}/resume" \
    "${variant}" resume "${vdir}/produce/2.c2"
  test ! -s "${vdir}/resume.stderr"
  rg -x "MOD5/V256-C2 PASS [0-9]+ checks, ${variant}, resume" "${vdir}/resume.stdout"
done

python3 -B - "${work}/training" "${fresh}" <<'PYTHON'
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


fixture = json.loads((Path(sys.argv[1]) / "fixture.json").read_text())
oracle_cursors = fixture["oracle_cursor_sha256_by_next_ordinal"]
fresh = Path(sys.argv[2])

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
        if mode == "resume":
            expected.add("loaded.c2")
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
  cmp "${vdir}/produce/2.c2" "${vdir}/resume/loaded.c2"
  test ! -e "${vdir}/resume/released.c2"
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
  local variant=$1 label=$2 input=$3 category=$4 message=${5:--} format_code=${6:--}
  local vdir="${fresh}/${variant}"
  local out_dir="${vdir}/reject-${label}"
  mkdir "${out_dir}"
  printf 'untouched-%s-%s\n' "${variant}" "${label}" >"${out_dir}/.sentinel"
  local sentinel_before
  sentinel_before="$(sha256sum <"${out_dir}/.sentinel")"
  local rejection=(reject "${input}" "${category}" "${message}" "${format_code}")
  if [[ "${label}" == transposed ]]; then rejection=(reject-transposed "${input}"); fi
  run_fixture "${vdir}/reject-${label}" "${work}/training" "${out_dir}" \
    "${variant}" "${rejection[@]}"
  test ! -s "${vdir}/reject-${label}.stderr"
  rg -x "MOD5/V256-C2 PASS [0-9]+ checks, ${variant}, ${rejection[0]}" \
    "${vdir}/reject-${label}.stdout"
  [[ "$(find "${out_dir}" -mindepth 1 -print)" == "${out_dir}/.sentinel" ]]
  [[ "$(sha256sum <"${out_dir}/.sentinel")" == "${sentinel_before}" ]]
}

for variant in untied tied; do
  other=tied
  if [[ "${variant}" == tied ]]; then other=untied; fi
  vdir="${fresh}/${variant}"
  python3 -B -m tests.mod5.mod5_v256_c2_negatives "${vdir}/produce/2.c2" "${vdir}/mutants"
  mutants="${vdir}/mutants"
  reject_resume "${variant}" corrupt "${mutants}/corrupt.c2" corrupt-data - 10
  reject_resume "${variant}" wrong-tie "${fresh}/${other}/produce/2.c2" shape-mismatch \
    'checkpoint model or optimizer roster differs from MOD5 V256'
  reject_resume "${variant}" transposed "${work}/negatives/transposed-16x256.c2" unsupported
  reject_resume "${variant}" roster "${mutants}/renamed-roster.c2" shape-mismatch \
    'checkpoint model or optimizer roster differs from MOD5 V256'
  reject_resume "${variant}" moment "${mutants}/wrong-moment-shape.c2" shape-mismatch - 14
  reject_resume "${variant}" group "${mutants}/wrong-group-coverage.c2" corrupt-data - 17
  reject_resume "${variant}" geometry "${mutants}/wrong-x1-geometry.c2" shape-mismatch \
    'checkpoint T1, D2, or X1 differs from the MOD5 V256 training profile'
  reject_resume "${variant}" x1 "${vdir}/produce-foreign/2.c2" invalid-state 'foreign X1 run identity'
  reject_resume "${variant}" d2 "${vdir}/produce-alt-d2/2.c2" invalid-state 'foreign D2 epoch-start cursor'
  reject_resume "${variant}" t1 "${mutants}/wrong-t1.c2" invalid-state 'foreign T1 tokenizer'
  if [[ "${variant}" == tied ]]; then
    reject_resume "${variant}" alias "${mutants}/unequal-alias.c2" corrupt-data - 15
  fi
done

summary="untied (36 tensors) + tied (34 tensors): 2 live + 31 fresh-process runs, 16 exact C2 + 14 exact loss + 14 exact logit + 16 exact cursor comparisons, 21 no-output rejections"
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
        witness.esk tied.etcp mod5-v256-c2 compile.stdout compile.stderr
      find training evaluation fixture-alt-d2 negatives live fresh -type f -print0
    } | sort -z | xargs -0 sha256sum >SHA256SUMS
  )
  seal_checksum="$(sha256sum <"${work}/SHA256SUMS")"
  printf 'MOD5/V256-C2 evidence: %s\n' "${work}"
  printf 'MOD5/V256-C2 evidence seal: %s\n' "${seal_checksum%% *}"
fi
