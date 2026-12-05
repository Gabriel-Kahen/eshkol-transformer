#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

mode=auto
if [[ $# -ge 1 && ( "$1" == "--host" || "$1" == "--container" ) ]]; then
  mode="${1#--}"
  shift
fi
[[ $# -ge 1 && $# -le 2 ]] || die "usage: $0 [--host|--container] EVIDENCE_DIR [BUILT_ARTIFACT]"
cli_evidence="$1"
cli_supplied_artifact="${2:-}"

if [[ "${mode}" == "auto" ]]; then
  if [[ -x "$(eshkol_build_dir)/eshkol-run" && -f "$(eshkol_build_dir)/eshkol-transformer-provenance.tsv" ]]; then
    mode=host
  else
    mode=container
  fi
fi

if [[ "${mode}" == "container" ]]; then
  require_command docker
  cli_image="${G3G_P2G2_CONTAINER_IMAGE:-eshkol-checked-promotion-llvm21:20260922}"
  cli_cache="${G3G_P2G2_TOOLCHAIN_CACHE:-/home/gabe/.cache/eshkol-fe9dfd52-ubuntu22}"
  [[ -d "${cli_cache}/src" && -d "${cli_cache}/build" ]] || \
    die "pinned Eshkol toolchain cache not found: ${cli_cache}"
  mkdir -p "${cli_evidence}"
  cli_evidence_abs="$(cd -- "${cli_evidence}" && pwd)"
  docker_args=(
    run --rm --network none --memory=6g
    -v "${PROJECT_ROOT}:/work"
    -v "${cli_cache}:/tc:ro"
    -v "${cli_evidence_abs}:/evidence"
    -w /work
    -e ESHKOL_SOURCE_DIR=/tc/src
    -e ESHKOL_BUILD_DIR=/tc/build
  )
  container_cmd=(bash /work/scripts/test-cli3-p2g2-generate.sh --host /evidence)
  if [[ -n "${cli_supplied_artifact}" ]]; then
    cli_art_abs="$(cd -- "${cli_supplied_artifact}" && pwd)"
    docker_args+=(-v "${cli_art_abs}:/artifact:ro")
    container_cmd+=(/artifact)
  fi
  exec docker "${docker_args[@]}" "${cli_image}" "${container_cmd[@]}"
fi

[[ "${ESHKOL_ALLOW_UNSUPPORTED_HOST:-0}" == 0 ]] || \
  die "CLI3 P2/G2 generate --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST"
export ESHKOL_ALLOW_UNSUPPORTED_HOST=0
verify_toolchain
for command in ar awk cmp env grep mktemp nm python3 readlink sha256sum timeout; do
  require_command "${command}"
done
cli_cache_parent="${G3G_P2G2_AOT_CACHE_DIR:-${PROJECT_ROOT}/.deps}"
mkdir -p -- "${cli_cache_parent}"
cli_cache_parent="$(readlink -f -- "${cli_cache_parent}")"
cli_cache_dir="$(mktemp -d "${cli_cache_parent}/eshkol-cli3-p2g2-cache.XXXXXX")"
cli_cache_dir="$(readlink -f -- "${cli_cache_dir}")"
trap 'rm -rf -- "${cli_cache_dir}"' EXIT

mkdir -p "${cli_evidence}"
cli_evidence="$(cd -- "${cli_evidence}" && pwd)"
if [[ -n "${cli_supplied_artifact}" ]]; then
  cli_supplied_artifact="$(readlink -f -- "${cli_supplied_artifact}")"
fi
cd "${PROJECT_ROOT}"
cli_artifact="${cli_supplied_artifact:-${cli_evidence}/installed}"
if [[ -z "${cli_supplied_artifact}" ]]; then
  G3G_P2G2_AOT_CACHE_DIR="${cli_cache_parent}" \
    /usr/bin/bash "${PROJECT_ROOT}/scripts/build-g3g-p2g2.sh" "${cli_artifact}"
fi
cli_artifact="$(cd -- "${cli_artifact}" && pwd)"

[[ -f "${cli_artifact}/libeshkol_transformer_g3g_p2g2.a" ]] || \
  die "missing installed P2/G2 archive: ${cli_artifact}/libeshkol_transformer_g3g_p2g2.a"
[[ -d "${cli_artifact}/facades/transformer" ]] || \
  die "missing installed P2/G2 facades: ${cli_artifact}/facades/transformer"

python3 -B "${PROJECT_ROOT}/scripts/check-g3g-p2g2-package.py" \
  >"${cli_evidence}/static.stdout"

cli_provenance="$(eshkol_build_dir)/eshkol-transformer-provenance.tsv"
cli_cc="$(tsv_value "${cli_provenance}" cc_path)"
cli_cxx="$(tsv_value "${cli_provenance}" cxx_path)"
cli_runner="$(eshkol_build_dir)/eshkol-run"
cli_source="${PROJECT_ROOT}/src/eshkol_transformer/cli_p2g2.esk"

cli_compile() {
  local cxx_tool=$1
  shift
  env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH -u OBJC_INCLUDE_PATH \
    -u DEPENDENCIES_OUTPUT -u SUNPRO_DEPENDENCIES -u GCC_EXEC_PREFIX \
    -u COMPILER_PATH -u LIBRARY_PATH -u CLANG_CONFIG_FILE \
    -u CCC_OVERRIDE_OPTIONS -u CCC_CC -u CCC_CXX \
    -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR -u ESHKOL_AOT_MODULE_CACHE_DIR \
    ESHKOL_JIT_CACHE=0 \
    XDG_CACHE_HOME="${cli_cache_dir}" \
    ESHKOL_LIB_DIR="${cli_artifact}/facades" \
    ESHKOL_CXX_COMPILER="${cxx_tool}" \
    timeout --foreground --signal=TERM --kill-after=5s 900s \
    "${cli_runner}" --strict-types --no-stdlib \
    -I "${cli_artifact}/facades" "$@"
}

# 1. Compile-only + depfile public facade closure & undefined symbol isolation check.
cli_compile "${cli_cxx}" --compile-only \
  --emit-depfile "${cli_evidence}/cli_p2g2.d" \
  "${cli_source}" \
  -o "${cli_evidence}/cli_p2g2.o" \
  >"${cli_evidence}/compile-only.stdout" \
  2>"${cli_evidence}/compile-only.stderr"

python3 -B "${PROJECT_ROOT}/tests/g3g_p2g2/check_public_closure.py" \
  "${cli_artifact}" "${cli_source}" "${cli_evidence}/cli_p2g2.d" \
  >>"${cli_evidence}/static.stdout"

if nm -u --format=posix "${cli_evidence}/cli_p2g2.o" | \
    grep -E 'et_e1b_private_|et_g3c4_private_|et_g3t_private_|et_g3t_test_|et_cli3_private_'; then
  die "CLI3 P2/G2 public executable referenced a private or test symbol"
fi
nm -u --format=posix "${cli_evidence}/cli_p2g2.o" | \
  awk '$1 ~ /^et_e1b_public_g3_p2g2_/ {print $1}' | LC_ALL=C sort -u \
  >"${cli_evidence}/cli-p2g2-undefined.txt"
grep '^et_e1b_public_g3_p2g2_' \
  "${PROJECT_ROOT}/native/g3g_p2g2_package_public_exports.txt" \
  >"${cli_evidence}/expected-p2g2-undefined.txt"
cmp "${cli_evidence}/expected-p2g2-undefined.txt" \
  "${cli_evidence}/cli-p2g2-undefined.txt"

# 2. Link normal and ASan/UBSan/LSan native executables strictly against libeshkol_transformer_g3g_p2g2.a.
cli_bin="${cli_evidence}/eshkol-transformer-p2g2"
cli_compile "${cli_cxx}" -O 0 -L "${cli_artifact}" \
  --lib eshkol_transformer_g3g_p2g2 \
  "${cli_source}" \
  -o "${cli_bin}" \
  >"${cli_evidence}/normal.compile.stdout" \
  2>"${cli_evidence}/normal.compile.stderr"

cat >"${cli_evidence}/cxx-sanitize-wrap" <<WRAPPER
#!/usr/bin/env bash
exec $(printf '%q' "${cli_cxx}") -fsanitize=address,undefined -fno-omit-frame-pointer "\$@"
WRAPPER
chmod 0500 "${cli_evidence}/cxx-sanitize-wrap"

cli_san_bin="${cli_evidence}/eshkol-transformer-p2g2-sanitize"
cli_compile "${cli_evidence}/cxx-sanitize-wrap" -O 0 -L "${cli_artifact}" \
  --lib eshkol_transformer_g3g_p2g2 \
  "${cli_source}" \
  -o "${cli_san_bin}" \
  >"${cli_evidence}/sanitize.compile.stdout" \
  2>"${cli_evidence}/sanitize.compile.stderr"

sha256sum "${cli_runner}" "${cli_cc}" "${cli_cxx}" \
  "${cli_artifact}/libeshkol_transformer_g3g_p2g2.a" \
  "${cli_bin}" "${cli_san_bin}" \
  >"${cli_evidence}/toolchain-and-binaries.sha256"

# 3. End-to-end execution across normal, repeat, and ASan/UBSan/LSan modes.
python3 -B - "${cli_bin}" "${cli_san_bin}" "${cli_evidence}" <<'PY'
from pathlib import Path
import hashlib
import json
import os
import stat
import struct
import subprocess
import sys

normal_bin = sys.argv[1]
san_bin = sys.argv[2]
evidence = Path(sys.argv[3])
out_dir = evidence / "runs"
out_dir.mkdir(parents=True, exist_ok=True)
ckpt_dir = evidence / "checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)

EXPECTED_GEN_KEYS = [
    "artifact",
    "cache_length",
    "checkpoint",
    "eos",
    "generated_hex",
    "ids",
    "max_new_tokens",
    "model_seed",
    "prompt_hex",
    "rng_words",
    "sampling",
    "seed",
    "stop_reason",
    "token_count",
]

EXPECTED_CKPT_KEYS = [
    "artifact",
    "model_seed",
    "overwrite",
    "path",
]

C1_CONTAINER_DOMAIN = b"eshkol-checkpoint-container-v1\x00"
C1_TENSOR_DOMAIN = b"eshkol-checkpoint-tensor-v1\x00"


def run_cli(binary: str, args: list[str], sanitized: bool) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    env["ESHKOL_ARENA_POISON"] = "1"
    if sanitized:
        env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1"
    else:
        env.pop("ASAN_OPTIONS", None)
        env.pop("UBSAN_OPTIONS", None)
    return subprocess.run(
        [binary, *args],
        capture_output=True,
        env=env,
        timeout=180,
        check=False,
    )


def run_triplicate(label: str, args: list[str]) -> bytes:
    results = {}
    for mode, binary, sanitized in (
        ("normal", normal_bin, False),
        ("repeat", normal_bin, False),
        ("sanitize", san_bin, True),
    ):
        proc = run_cli(binary, args, sanitized)
        (out_dir / f"{label}.{mode}.stdout").write_bytes(proc.stdout)
        (out_dir / f"{label}.{mode}.stderr").write_bytes(proc.stderr)
        assert proc.returncode == 0, (
            f"{label} ({mode}) exited {proc.returncode}; stderr={proc.stderr!r}"
        )
        assert proc.stderr == b"", f"{label} ({mode}) non-empty stderr: {proc.stderr!r}"
        results[mode] = proc.stdout
    assert results["normal"] == results["repeat"], f"{label} normal != repeat stdout"
    assert results["normal"] == results["sanitize"], f"{label} normal != sanitize stdout"
    return results["normal"]


def assert_no_temp_leftovers(directory: Path) -> None:
    leftovers = [
        p.name for p in directory.iterdir()
        if p.name.startswith(".et-c1-") and p.name.endswith(".tmp")
    ]
    assert not leftovers, f"leftover C1 temp files in {directory}: {leftovers}"


def assert_checkpoint_mode_0600(path: Path) -> None:
    assert path.is_file() and path.stat().st_size > 0, f"missing/empty checkpoint: {path}"
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode == 0o600, f"expected 0600 non-executable checkpoint for {path}, got {oct(mode)}"


def parse_and_check_ckpt_json(
    label: str,
    raw: bytes,
    *,
    model_seed: int,
    overwrite: bool,
    path: str,
) -> dict:
    text = raw.decode("utf-8")
    assert text.endswith("\n"), f"{label}: missing trailing newline"
    assert text.count("\n") == 1, f"{label}: expected single JSON line, got {text!r}"
    record = json.loads(text)
    assert isinstance(record, dict), f"{label}: JSON root must be object"
    assert sorted(record.keys()) == EXPECTED_CKPT_KEYS, f"{label}: unexpected keys {sorted(record.keys())}"
    canonical = json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n"
    assert text == canonical, f"{label}: non-canonical JSON:\n  got:      {text!r}\n  expected: {canonical!r}"
    assert record["artifact"] == "checkpoint-p2g2"
    assert record["model_seed"] == model_seed
    assert record["overwrite"] is overwrite
    assert record["path"] == path
    return record


def parse_and_check_gen_json(
    label: str,
    raw: bytes,
    *,
    model_seed: int | None,
    checkpoint: str | None,
    prompt_hex: str,
    sampling: str,
    seed: int,
    eos: int | None,
    expected_count: int,
    expected_stop_reason: str,
    expected_cache_length: int,
    expected_ids: list[int] | None = None,
) -> dict:
    text = raw.decode("utf-8")
    assert text.endswith("\n"), f"{label}: missing trailing newline"
    assert text.count("\n") == 1, f"{label}: expected single JSON line, got {text!r}"
    record = json.loads(text)
    assert isinstance(record, dict), f"{label}: JSON root must be object"
    assert sorted(record.keys()) == EXPECTED_GEN_KEYS, f"{label}: unexpected keys {sorted(record.keys())}"
    canonical = json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n"
    assert text == canonical, f"{label}: non-canonical JSON:\n  got:      {text!r}\n  expected: {canonical!r}"

    assert record["artifact"] == "generation-p2g2"
    assert record["checkpoint"] == checkpoint
    assert record["max_new_tokens"] == 2
    assert record["model_seed"] == model_seed
    assert record["prompt_hex"] == prompt_hex.lower()
    assert record["sampling"] == sampling
    assert record["seed"] == seed
    assert record["eos"] == eos
    assert record["token_count"] == expected_count
    assert record["stop_reason"] == expected_stop_reason
    assert record["cache_length"] == expected_cache_length

    ids = record["ids"]
    assert isinstance(ids, list) and len(ids) == expected_count
    for token_id in ids:
        assert type(token_id) is int and 0 <= token_id <= 255
    expected_hex = "".join(f"{b:02x}" for b in ids)
    assert record["generated_hex"] == expected_hex
    if expected_ids is not None:
        assert ids == expected_ids, f"{label}: ids {ids} != expected {expected_ids}"

    rng_words = record["rng_words"]
    assert isinstance(rng_words, list) and len(rng_words) == 4
    for word in rng_words:
        assert type(word) is int
    assert rng_words[0] == 1
    assert rng_words[1] == seed
    if sampling == "greedy":
        assert rng_words[2] == 0 and rng_words[3] == 0
    else:
        assert rng_words[2] == expected_count and rng_words[3] == 0
    return record


def assert_gen_parity(seed_rec: dict, ckpt_rec: dict, label: str) -> None:
    for key in (
        "artifact",
        "cache_length",
        "eos",
        "generated_hex",
        "ids",
        "max_new_tokens",
        "prompt_hex",
        "rng_words",
        "sampling",
        "seed",
        "stop_reason",
        "token_count",
    ):
        assert ckpt_rec[key] == seed_rec[key], (
            f"{label}: checkpoint parity mismatch on {key}: {ckpt_rec[key]!r} != {seed_rec[key]!r}"
        )


def resign_c1_container(buf: bytearray) -> bytes:
    metadata_offset = struct.unpack_from("<Q", buf, 48)[0]
    payload_offset = struct.unpack_from("<Q", buf, 64)[0]
    entry_count = struct.unpack_from("<I", buf, 80)[0]
    provider_len = struct.unpack_from("<I", buf, 88)[0]
    off = metadata_offset + provider_len
    for _ in range(entry_count):
        rec_size, rel_off, tensor_bytes = struct.unpack_from("<QQQ", buf, off)
        rec_zero = bytearray(buf[off : off + rec_size])
        rec_zero[48:80] = b"\x00" * 32
        payload = bytes(buf[payload_offset + rel_off : payload_offset + rel_off + tensor_bytes])
        tdigest = hashlib.sha256(C1_TENSOR_DOMAIN + bytes(rec_zero) + payload).digest()
        buf[off + 48 : off + 80] = tdigest
        off += rec_size
    cdigest = hashlib.sha256(C1_CONTAINER_DOMAIN + bytes(buf[:-32])).digest()
    buf[-32:] = cdigest
    return bytes(buf)


def make_wrong_shape_2x4_c1(base_bytes: bytes) -> bytes:
    metadata_offset = struct.unpack_from("<Q", base_bytes, 48)[0]
    payload_offset = struct.unpack_from("<Q", base_bytes, 64)[0]
    payload_bytes = struct.unpack_from("<Q", base_bytes, 72)[0]
    entry_count = struct.unpack_from("<I", base_bytes, 80)[0]
    provider_len = struct.unpack_from("<I", base_bytes, 88)[0]
    assert entry_count == 15
    entries = []
    off = metadata_offset + provider_len
    for _ in range(entry_count):
        rec_size, rel_off, tensor_bytes = struct.unpack_from("<QQQ", base_bytes, off)
        entries.append((off, rec_size, rel_off, tensor_bytes))
        off += rec_size
    pos_rec_off, _, pos_rel, pos_len = entries[13]
    tok_rec_off, _, tok_rel, tok_len = entries[14]
    assert pos_len == 64
    prefix = bytearray(base_bytes[: payload_offset + pos_rel])
    pos_pay32 = base_bytes[payload_offset + pos_rel : payload_offset + pos_rel + 32]
    tok_pay = base_bytes[payload_offset + tok_rel : payload_offset + tok_rel + tok_len]
    new_pay_bytes = payload_bytes - 32
    new_file_size = payload_offset + new_pay_bytes + 32
    struct.pack_into("<Q", prefix, 40, new_file_size)
    struct.pack_into("<Q", prefix, 72, new_pay_bytes)
    struct.pack_into("<Q", prefix, pos_rec_off + 16, 32)
    struct.pack_into("<Q", prefix, pos_rec_off + 40, 8)
    struct.pack_into("<Q", prefix, pos_rec_off + 80, 2)
    struct.pack_into("<Q", prefix, tok_rec_off + 8, tok_rel - 32)
    return resign_c1_container(bytearray(bytes(prefix) + pos_pay32 + tok_pay + (b"\x00" * 32)))


positive_checks = 0
negative_checks = 0

# 1. Help commands.
help_top = run_triplicate("help-top", ["--help"])
help_gen = run_triplicate("help-gen", ["generate-p2g2", "--help"])
help_ckpt = run_triplicate("help-ckpt", ["checkpoint-save-p2g2", "--help"])
assert "generate-p2g2" in help_top.decode("utf-8")
assert "checkpoint-save-p2g2" in help_top.decode("utf-8")
assert help_gen.decode("utf-8").startswith("Usage: eshkol-transformer-p2g2 generate-p2g2 ")
assert help_ckpt.decode("utf-8").startswith("Usage: eshkol-transformer-p2g2 checkpoint-save-p2g2 ")
positive_checks += 3

# 2. Save seed-11 C1 checkpoint via fresh processes across normal, repeat, and sanitize.
saved_bytes_by_mode = {}
for mode, binary, sanitized in (
    ("normal", normal_bin, False),
    ("repeat", normal_bin, False),
    ("sanitize", san_bin, True),
):
    ckpt_path = ckpt_dir / f"seed11_{mode}.etcp"
    if ckpt_path.exists():
        ckpt_path.unlink()
    proc = run_cli(
        binary,
        ["checkpoint-save-p2g2", "--model-seed", "11", "--out", str(ckpt_path)],
        sanitized,
    )
    (out_dir / f"ckpt-save.{mode}.stdout").write_bytes(proc.stdout)
    (out_dir / f"ckpt-save.{mode}.stderr").write_bytes(proc.stderr)
    assert proc.returncode == 0, f"ckpt-save ({mode}) failed: {proc.stderr!r}"
    assert proc.stderr == b"", f"ckpt-save ({mode}) non-empty stderr: {proc.stderr!r}"
    parse_and_check_ckpt_json(
        f"ckpt-save-{mode}",
        proc.stdout,
        model_seed=11,
        overwrite=False,
        path=str(ckpt_path),
    )
    assert_checkpoint_mode_0600(ckpt_path)
    assert_no_temp_leftovers(ckpt_dir)
    saved_bytes_by_mode[mode] = ckpt_path.read_bytes()

assert saved_bytes_by_mode["normal"] == saved_bytes_by_mode["repeat"]
assert saved_bytes_by_mode["normal"] == saved_bytes_by_mode["sanitize"]
seed11_ckpt = ckpt_dir / "seed11_normal.etcp"
positive_checks += 1

# Verify --overwrite replaces an existing checkpoint atomically (0600, zero temp leftovers).
overwrite_ckpt = ckpt_dir / "seed11_overwrite.etcp"
if overwrite_ckpt.exists():
    overwrite_ckpt.unlink()
proc_init = run_cli(
    normal_bin,
    ["checkpoint-save-p2g2", "--model-seed", "0", "--out", str(overwrite_ckpt)],
    False,
)
assert proc_init.returncode == 0 and proc_init.stderr == b""
assert overwrite_ckpt.read_bytes() != saved_bytes_by_mode["normal"]
raw_overwrite = run_triplicate(
    "ckpt-save-overwrite",
    ["checkpoint-save-p2g2", "--model-seed", "11", "--out", str(overwrite_ckpt), "--overwrite"],
)
parse_and_check_ckpt_json(
    "ckpt-save-overwrite",
    raw_overwrite,
    model_seed=11,
    overwrite=True,
    path=str(overwrite_ckpt),
)
assert_checkpoint_mode_0600(overwrite_ckpt)
assert_no_temp_leftovers(ckpt_dir)
assert overwrite_ckpt.read_bytes() == saved_bytes_by_mode["normal"]
positive_checks += 1

# Prove non-vacuousness: base seed 0 differs from saved seed 11 on greedy prompt 4142.
probe_seed0 = run_cli(
    normal_bin,
    [
        "generate-p2g2",
        "--model-seed", "0",
        "--prompt-hex", "4142",
        "--sampling", "greedy",
        "--seed", "7",
        "--max-new-tokens", "2",
        "--eos", "none",
    ],
    False,
)
probe_seed11 = run_cli(
    normal_bin,
    [
        "generate-p2g2",
        "--model-seed", "11",
        "--prompt-hex", "4142",
        "--sampling", "greedy",
        "--seed", "7",
        "--max-new-tokens", "2",
        "--eos", "none",
    ],
    False,
)
assert probe_seed0.returncode == 0 and probe_seed11.returncode == 0
assert json.loads(probe_seed0.stdout)["ids"] != json.loads(probe_seed11.stdout)["ids"], (
    "base seed 0 must differ from seed 11 for non-vacuous checkpoint reload parity"
)

# 3. All 6 multi-token + EOS branches across greedy and categorical,
#    comparing --model-seed 11 vs fresh-process --checkpoint <seed11_normal.etcp>!
for sampling, model_seed, seed, candidate_prompts in (
    ("greedy", 11, 7, ("4142", "00ff", "070b")),
    ("categorical", 11, 19, ("4142", "070b", "00ff")),
):
    chosen_prompt = None
    for prompt_hex in candidate_prompts:
        probe = run_cli(
            normal_bin,
            [
                "generate-p2g2",
                "--model-seed", str(model_seed),
                "--prompt-hex", prompt_hex,
                "--sampling", sampling,
                "--seed", str(seed),
                "--max-new-tokens", "2",
                "--eos", "none",
            ],
            sanitized=False,
        )
        assert probe.returncode == 0 and probe.stderr == b""
        rec = json.loads(probe.stdout.decode("utf-8"))
        if rec["ids"][0] != rec["ids"][1]:
            chosen_prompt = prompt_hex
            break
    assert chosen_prompt is not None, f"failed to find distinct (id0, id1) for {sampling}"

    seed_base_args = [
        "generate-p2g2",
        "--model-seed", str(model_seed),
        "--prompt-hex", chosen_prompt,
        "--sampling", sampling,
        "--seed", str(seed),
        "--max-new-tokens", "2",
    ]
    ckpt_base_args = [
        "generate-p2g2",
        "--checkpoint", str(seed11_ckpt),
        "--prompt-hex", chosen_prompt,
        "--sampling", sampling,
        "--seed", str(seed),
        "--max-new-tokens", "2",
    ]

    # Branch 1: 2-token max-new-tokens with explicit --eos none (seed + checkpoint).
    raw_none = run_triplicate(f"{sampling}-eos-none", [*seed_base_args, "--eos", "none"])
    base_record = parse_and_check_gen_json(
        f"{sampling}-eos-none",
        raw_none,
        model_seed=model_seed,
        checkpoint=None,
        prompt_hex=chosen_prompt,
        sampling=sampling,
        seed=seed,
        eos=None,
        expected_count=2,
        expected_stop_reason="max-new-tokens",
        expected_cache_length=4,
    )
    id0, id1 = base_record["ids"]
    assert id0 != id1
    positive_checks += 1

    raw_ckpt_none = run_triplicate(f"{sampling}-ckpt-eos-none", [*ckpt_base_args, "--eos", "none"])
    ckpt_base_record = parse_and_check_gen_json(
        f"{sampling}-ckpt-eos-none",
        raw_ckpt_none,
        model_seed=None,
        checkpoint=str(seed11_ckpt),
        prompt_hex=chosen_prompt,
        sampling=sampling,
        seed=seed,
        eos=None,
        expected_count=2,
        expected_stop_reason="max-new-tokens",
        expected_cache_length=4,
        expected_ids=[id0, id1],
    )
    assert_gen_parity(base_record, ckpt_base_record, f"{sampling}-eos-none")
    positive_checks += 1

    # Omitted --eos matches --eos none byte-for-byte in both seeded and checkpoint modes.
    raw_default = run_triplicate(f"{sampling}-eos-default", seed_base_args)
    assert raw_default == raw_none, f"{sampling}: default omitted --eos differs from --eos none"
    positive_checks += 1

    raw_ckpt_default = run_triplicate(f"{sampling}-ckpt-eos-default", ckpt_base_args)
    assert raw_ckpt_default == raw_ckpt_none, f"{sampling}: checkpoint omitted --eos differs from --eos none"
    positive_checks += 1

    # Branch 2: 1-token first-EOS (--eos <id0>) (seed + checkpoint).
    raw_eos1 = run_triplicate(f"{sampling}-first-eos", [*seed_base_args, "--eos", str(id0)])
    rec_eos1 = parse_and_check_gen_json(
        f"{sampling}-first-eos",
        raw_eos1,
        model_seed=model_seed,
        checkpoint=None,
        prompt_hex=chosen_prompt,
        sampling=sampling,
        seed=seed,
        eos=id0,
        expected_count=1,
        expected_stop_reason="eos",
        expected_cache_length=3,
        expected_ids=[id0],
    )
    positive_checks += 1

    raw_ckpt_eos1 = run_triplicate(f"{sampling}-ckpt-first-eos", [*ckpt_base_args, "--eos", str(id0)])
    ckpt_rec_eos1 = parse_and_check_gen_json(
        f"{sampling}-ckpt-first-eos",
        raw_ckpt_eos1,
        model_seed=None,
        checkpoint=str(seed11_ckpt),
        prompt_hex=chosen_prompt,
        sampling=sampling,
        seed=seed,
        eos=id0,
        expected_count=1,
        expected_stop_reason="eos",
        expected_cache_length=3,
        expected_ids=[id0],
    )
    assert_gen_parity(rec_eos1, ckpt_rec_eos1, f"{sampling}-first-eos")
    positive_checks += 1

    # Branch 3: 2-token second-EOS (--eos <id1>) (seed + checkpoint).
    raw_eos2 = run_triplicate(f"{sampling}-second-eos", [*seed_base_args, "--eos", str(id1)])
    rec_eos2 = parse_and_check_gen_json(
        f"{sampling}-second-eos",
        raw_eos2,
        model_seed=model_seed,
        checkpoint=None,
        prompt_hex=chosen_prompt,
        sampling=sampling,
        seed=seed,
        eos=id1,
        expected_count=2,
        expected_stop_reason="eos",
        expected_cache_length=4,
        expected_ids=[id0, id1],
    )
    assert rec_eos2["rng_words"] == base_record["rng_words"]
    positive_checks += 1

    raw_ckpt_eos2 = run_triplicate(f"{sampling}-ckpt-second-eos", [*ckpt_base_args, "--eos", str(id1)])
    ckpt_rec_eos2 = parse_and_check_gen_json(
        f"{sampling}-ckpt-second-eos",
        raw_ckpt_eos2,
        model_seed=None,
        checkpoint=str(seed11_ckpt),
        prompt_hex=chosen_prompt,
        sampling=sampling,
        seed=seed,
        eos=id1,
        expected_count=2,
        expected_stop_reason="eos",
        expected_cache_length=4,
        expected_ids=[id0, id1],
    )
    assert_gen_parity(rec_eos2, ckpt_rec_eos2, f"{sampling}-second-eos")
    positive_checks += 1

# Uppercase prompt hex normalization + zero boundary seeds.
raw_upper = run_triplicate(
    "greedy-upper-hex-zero-seeds",
    [
        "generate-p2g2",
        "--model-seed", "0",
        "--prompt-hex", "0A0F",
        "--sampling", "greedy",
        "--seed", "0",
        "--max-new-tokens", "2",
        "--eos", "none",
    ],
)
parse_and_check_gen_json(
    "greedy-upper-hex-zero-seeds",
    raw_upper,
    model_seed=0,
    checkpoint=None,
    prompt_hex="0a0f",
    sampling="greedy",
    seed=0,
    eos=None,
    expected_count=2,
    expected_stop_reason="max-new-tokens",
    expected_cache_length=4,
)
positive_checks += 1

# 4. Usage negative CLI cases: exit 64, empty stdout, deterministic usage stderr (normal + sanitizer).
valid_base = [
    "generate-p2g2",
    "--model-seed", "11",
    "--prompt-hex", "4142",
    "--sampling", "greedy",
    "--seed", "7",
    "--max-new-tokens", "2",
]

usage_negative_cases = [
    ("no-args", []),
    ("wrong-subcommand", ["generate", "--model-seed", "11", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("help-extra-arg", ["--help", "extra"]),
    ("sub-help-extra-arg", ["generate-p2g2", "--help", "--seed", "7"]),
    ("ckpt-save-help-extra-arg", ["checkpoint-save-p2g2", "--help", "--out", str(seed11_ckpt)]),
    ("missing-model-seed-and-checkpoint", ["generate-p2g2", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("conflict-model-seed-and-checkpoint", [*valid_base, "--checkpoint", str(seed11_ckpt)]),
    ("duplicate-checkpoint", ["generate-p2g2", "--checkpoint", str(seed11_ckpt), "--checkpoint", str(seed11_ckpt), "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("empty-checkpoint", ["generate-p2g2", "--checkpoint", "", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("missing-checkpoint-value", ["generate-p2g2", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2", "--checkpoint"]),
    ("missing-prompt-hex", ["generate-p2g2", "--model-seed", "11", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("missing-sampling", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "4142", "--seed", "7", "--max-new-tokens", "2"]),
    ("missing-seed", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "4142", "--sampling", "greedy", "--max-new-tokens", "2"]),
    ("missing-max-new-tokens", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7"]),
    ("duplicate-seed", [*valid_base, "--seed", "7"]),
    ("duplicate-eos-none", [*valid_base, "--eos", "none", "--eos", "none"]),
    ("duplicate-model-seed", [*valid_base, "--model-seed", "11"]),
    ("unknown-option", [*valid_base, "--bogus", "1"]),
    ("missing-eos-value", [*valid_base, "--eos"]),
    ("missing-value-before-flag", ["generate-p2g2", "--model-seed", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("prompt-1-byte", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "41", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("prompt-3-bytes", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "414243", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("prompt-non-hex", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "414g", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("prompt-empty", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("max-new-tokens-1", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "1"]),
    ("max-new-tokens-3", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "3"]),
    ("max-new-tokens-leading-zero", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "02"]),
    ("eos-256", [*valid_base, "--eos", "256"]),
    ("eos-negative", [*valid_base, "--eos", "-1"]),
    ("eos-non-integer", [*valid_base, "--eos", "abc"]),
    ("eos-leading-zero", [*valid_base, "--eos", "01"]),
    ("invalid-sampling", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "4142", "--sampling", "top-p", "--seed", "7", "--max-new-tokens", "2"]),
    ("model-seed-negative", ["generate-p2g2", "--model-seed", "-1", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("model-seed-overflow", ["generate-p2g2", "--model-seed", "9223372036854775808", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "7", "--max-new-tokens", "2"]),
    ("seed-non-integer", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "xyz", "--max-new-tokens", "2"]),
    ("seed-leading-zero", ["generate-p2g2", "--model-seed", "11", "--prompt-hex", "4142", "--sampling", "greedy", "--seed", "07", "--max-new-tokens", "2"]),
    ("ckpt-save-missing-model-seed", ["checkpoint-save-p2g2", "--out", str(ckpt_dir / "unused.etcp")]),
    ("ckpt-save-missing-out", ["checkpoint-save-p2g2", "--model-seed", "11"]),
    ("ckpt-save-empty-out", ["checkpoint-save-p2g2", "--model-seed", "11", "--out", ""]),
    ("ckpt-save-missing-out-value", ["checkpoint-save-p2g2", "--model-seed", "11", "--out"]),
    ("ckpt-save-duplicate-model-seed", ["checkpoint-save-p2g2", "--model-seed", "11", "--model-seed", "11", "--out", str(ckpt_dir / "unused.etcp")]),
    ("ckpt-save-duplicate-out", ["checkpoint-save-p2g2", "--model-seed", "11", "--out", str(ckpt_dir / "a.etcp"), "--out", str(ckpt_dir / "b.etcp")]),
    ("ckpt-save-duplicate-overwrite", ["checkpoint-save-p2g2", "--model-seed", "11", "--out", str(ckpt_dir / "unused.etcp"), "--overwrite", "--overwrite"]),
    ("ckpt-save-unknown-option", ["checkpoint-save-p2g2", "--model-seed", "11", "--out", str(ckpt_dir / "unused.etcp"), "--bogus"]),
]

for label, args in usage_negative_cases:
    stderrs = {}
    for mode, binary, sanitized in (
        ("normal", normal_bin, False),
        ("sanitize", san_bin, True),
    ):
        proc = run_cli(binary, args, sanitized)
        assert proc.returncode == 64, (
            f"neg {label} ({mode}) expected exit 64, got {proc.returncode}; "
            f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
        assert proc.stdout == b"", f"neg {label} ({mode}) non-empty stdout: {proc.stdout!r}"
        assert b"error: usage:" in proc.stderr, f"neg {label} ({mode}) missing usage diagnostic: {proc.stderr!r}"
        stderrs[mode] = proc.stderr
    assert stderrs["normal"] == stderrs["sanitize"], f"neg {label}: normal != sanitize stderr"
    negative_checks += 1

# 5. Structured E1 checkpoint error cases: exit 2, empty stdout, clean stderr (no cause/pointers).
valid_bytes = saved_bytes_by_mode["normal"]
corrupt_bytes = bytearray(valid_bytes)
corrupt_bytes[-64] ^= 0x01
corrupt_ckpt = ckpt_dir / "corrupt_payload.etcp"
corrupt_ckpt.write_bytes(bytes(corrupt_bytes))

wrong_shape_ckpt = ckpt_dir / "wrong_shape_2x4.etcp"
wrong_shape_ckpt.write_bytes(make_wrong_shape_2x4_c1(valid_bytes))

missing_ckpt = ckpt_dir / "does_not_exist.etcp"
if missing_ckpt.exists():
    missing_ckpt.unlink()

e1_error_cases = [
    (
        "ckpt-save-existing-no-overwrite",
        ["checkpoint-save-p2g2", "--model-seed", "0", "--out", str(seed11_ckpt)],
        b"error: category=io operation=p2g2-model-save-checkpoint! message=",
    ),
    (
        "ckpt-load-missing-file",
        [
            "generate-p2g2",
            "--checkpoint", str(missing_ckpt),
            "--prompt-hex", "4142",
            "--sampling", "greedy",
            "--seed", "7",
            "--max-new-tokens", "2",
        ],
        b"error: category=io operation=p2g2-model-load-checkpoint! message=",
    ),
    (
        "ckpt-load-corrupt-checksum",
        [
            "generate-p2g2",
            "--checkpoint", str(corrupt_ckpt),
            "--prompt-hex", "4142",
            "--sampling", "greedy",
            "--seed", "7",
            "--max-new-tokens", "2",
        ],
        b"error: category=corrupt-data operation=p2g2-model-load-checkpoint! message=",
    ),
    (
        "ckpt-load-wrong-shape-2x4",
        [
            "generate-p2g2",
            "--checkpoint", str(wrong_shape_ckpt),
            "--prompt-hex", "4142",
            "--sampling", "greedy",
            "--seed", "7",
            "--max-new-tokens", "2",
        ],
        b"error: category=shape-mismatch operation=p2g2-model-load-checkpoint! message=",
    ),
]

for label, args, expected_prefix in e1_error_cases:
    stderrs = {}
    for mode, binary, sanitized in (
        ("normal", normal_bin, False),
        ("sanitize", san_bin, True),
    ):
        proc = run_cli(binary, args, sanitized)
        (out_dir / f"err-{label}.{mode}.stderr").write_bytes(proc.stderr)
        assert proc.returncode == 2, (
            f"e1 {label} ({mode}) expected exit 2, got {proc.returncode}; "
            f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
        assert proc.stdout == b"", f"e1 {label} ({mode}) non-empty stdout: {proc.stdout!r}"
        assert proc.stderr.startswith(expected_prefix), (
            f"e1 {label} ({mode}) unexpected stderr: {proc.stderr!r}"
        )
        assert b"cause" not in proc.stderr and b"0x" not in proc.stderr, (
            f"e1 {label} ({mode}) leaked cause or pointer in stderr: {proc.stderr!r}"
        )
        stderrs[mode] = proc.stderr
    assert stderrs["normal"] == stderrs["sanitize"], f"e1 {label}: normal != sanitize stderr"
    assert_no_temp_leftovers(ckpt_dir)
    negative_checks += 1

# Confirm failed non-overwrite save left seed11_ckpt bit-identical.
assert seed11_ckpt.read_bytes() == valid_bytes

summary = f"CLI3-P2G2-GENERATE-PASS: positive={positive_checks} negative={negative_checks}\n"
(evidence / "gate.stdout").write_text(summary, encoding="utf-8")
print(summary, end="")
PY

for cli_compile_log in \
    compile-only.stderr \
    normal.compile.stderr \
    sanitize.compile.stderr; do
  if grep -Fq 'Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root' \
      "${cli_evidence}/${cli_compile_log}"; then
    die "CLI3 P2/G2 compile log silently disabled AOT module cache: ${cli_compile_log}"
  fi
done

cat "${cli_evidence}/static.stdout"
