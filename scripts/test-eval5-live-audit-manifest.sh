#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
cc="${CC:-clang}"

# Stage real T1 tokenizer + three validated D1 corpora (train, eval-clean, eval-contaminated).
python3 -B - "$scratch/corpora" "$scratch/inputs.bin" "$scratch/meta.json" <<'PY'
import hashlib
import json
from pathlib import Path
import struct
import sys

from tests.d1.reference_format import parse_corpus
from tests.d2.test_resources import load_d1_resource, write_d1_resource
from tests.t1.reference import (
    Identity,
    decode_artifact,
    encode_artifact,
    encode_bytes,
    fingerprint,
)

corpora_root = Path(sys.argv[1])
inputs_path = Path(sys.argv[2])
meta_path = Path(sys.argv[3])
corpora_root.mkdir(parents=True, exist_ok=True)

pinned_fp = (
    "sha256:eshkol-byte-tokenizer-v1:"
    "aabb31f49216963582383a00fd2e85d7c20b658d5bef0e7945344ed6bfe50704"
)
identity = Identity()
artifact = encode_artifact(identity)
parsed_tok = decode_artifact(artifact)
alphabet = bytes(range(256))
mapping = bytes(encode_bytes(parsed_tok.identity, alphabet))
if parsed_tok.fingerprint != pinned_fp or fingerprint(identity) != pinned_fp:
    raise SystemExit("T1 canonical fingerprint mismatch")
if mapping != alphabet:
    raise SystemExit("T1 raw V256 byte mapping mismatch")

# Three splits:
# - train: 5 docs (18 bytes -> 3 x 6-token D1 shards)
# - eval-clean: 5 complete 4-byte T1 windows (20 bytes -> 4 x 5-token D1 shards), disjoint
# - eval-contaminated: 5 docs (18 bytes -> 3 x 6-token D1 shards):
#     doc 0 "E4F5" -> exact match + 2/2 3-gram overlap with train[2]
#     doc 1 "M8N0" -> 1/2 3-gram overlap ("M8N") with train[3] "M8N9", no exact match
#     doc 2 "K!"   -> exact match only with train[4] (len 2 < order 3 -> 0 windows)
#     doc 3 "Q=1." -> clean
#     doc 4 "Q=11" -> clean
splits_spec = [
    ("train", (b"A0B1", b"C2D3", b"E4F5", b"M8N9", b"K!"), 6),
    ("eval-clean", (b"Q=1.", b"Q=11", b"Q=1?", b"Q=17", b"Q=2."), 5),
    ("eval-contaminated", (b"E4F5", b"M8N0", b"K!", b"Q=1.", b"Q=11"), 6),
]

meta = {
    "tokenizer_fingerprint": pinned_fp,
    "tokenizer_sha256": pinned_fp.rsplit(":", 1)[1],
    "tokenizer_vocab": 256,
    "splits": {},
}

blob = bytearray()
blob.extend(b"E5LV1\x00\x00\x00")
blob.extend(struct.pack("<II", 256, len(pinned_fp)))
blob.extend(pinned_fp.encode("ascii"))
blob.extend(mapping)
blob.extend(struct.pack("<I", len(splits_spec)))

for name, docs, shard_size in splits_spec:
    split_dir = corpora_root / name
    split_dir.mkdir(parents=True, exist_ok=True)
    all_tokens = tuple(encode_bytes(identity, b"".join(docs)))
    if len(all_tokens) % shard_size != 0:
        raise SystemExit(f"{name}: token count not divisible by shard_size")
    shards = tuple(
        all_tokens[i : i + shard_size]
        for i in range(0, len(all_tokens), shard_size)
    )
    write_d1_resource(split_dir, shards, fingerprint=pinned_fp, vocab=256)
    loaded, trailer = load_d1_resource(
        split_dir,
        expected_fingerprint=pinned_fp,
        expected_vocab=256,
        maximum_manifest_bytes=2048,
        maximum_shard_bytes=2048,
        maximum_total_tokens=64,
    )
    parsed_corpus = parse_corpus(split_dir)
    if loaded != shards or tuple(parsed_corpus["tokens"]) != all_tokens:
        raise SystemExit(f"{name}: D1 shard/token validation mismatch")
    manifest_bytes = (split_dir / "manifest.etm").read_bytes()
    if trailer != manifest_bytes[-32:]:
        raise SystemExit(f"{name}: D1 manifest trailer mismatch")
    dataset_digest = hashlib.sha256(manifest_bytes).digest()
    corpus_fp = parsed_corpus["fingerprint"]
    corpus_vocab = int(parsed_corpus["vocab_size"])
    if corpus_fp != pinned_fp or corpus_vocab != 256:
        raise SystemExit(f"{name}: D1 manifest tokenizer summary mismatch")

    blob.extend(dataset_digest)
    blob.extend(struct.pack("<II", corpus_vocab, len(corpus_fp)))
    blob.extend(corpus_fp.encode("ascii"))
    blob.extend(struct.pack("<I", len(docs)))

    offset = 0
    doc_records = []
    for doc in docs:
        doc_tokens = all_tokens[offset : offset + len(doc)]
        offset += len(doc)
        blob.extend(struct.pack("<II", len(doc), len(doc_tokens)))
        blob.extend(doc)
        blob.extend(struct.pack("<" + "I" * len(doc_tokens), *doc_tokens))
        doc_records.append(
            {"bytes_hex": doc.hex(), "tokens": list(doc_tokens)}
        )
    meta["splits"][name] = {
        "dataset_sha256": dataset_digest.hex(),
        "corpus_fingerprint": corpus_fp,
        "corpus_vocab": corpus_vocab,
        "docs": doc_records,
    }

inputs_path.write_bytes(blob)
meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="ascii")
PY

flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
       -fexcess-precision=standard -fno-fast-math -frounding-math
       -Iinclude -Inative -Isrc -Isrc/eshkol_transformer)
sources=(tests/eval5/test_eval5_live_audit_manifest.c
         native/kernel_abi.c native/eval5_benchmark.c
         native/n3k_primitives_provider.c native/g3c4_primitives_provider.c
         native/g3s_sampling_provider.c native/a2_kv_cache.c)

"$cc" "${flags[@]}" -O2 "${sources[@]}" -lm -o "$scratch/live-audit"
"$cc" "${flags[@]}" -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
  "${sources[@]}" -lm -o "$scratch/live-audit.san"

mkdir -p "$scratch/normal-1" "$scratch/normal-2" "$scratch/sanitize"
"$scratch/live-audit" "$scratch/inputs.bin" "$scratch/normal-1" >"$scratch/normal-1/report.out"
"$scratch/live-audit" "$scratch/inputs.bin" "$scratch/normal-2" >"$scratch/normal-2/report.out"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "$scratch/live-audit.san" "$scratch/inputs.bin" "$scratch/sanitize" >"$scratch/sanitize/report.out"

# Verify deterministic byte-for-byte reproducibility across normal, repeat, and ASan/UBSan/LSan runs.
for artifact in \
  clean-token-lm-mc.manifest \
  clean-byte-lm-mc-raw.manifest \
  contaminated-admitted.manifest \
  retry-gate.manifest \
  checkpoint-weights.bin \
  live-logits.bin \
  report.out; do
  cmp "$scratch/normal-1/$artifact" "$scratch/normal-2/$artifact"
  cmp "$scratch/normal-1/$artifact" "$scratch/sanitize/$artifact"
done
cmp "$scratch/normal-1/clean-token-lm-mc.manifest" "$scratch/normal-1/retry-gate.manifest"

# Independent stdlib Python oracle: verify canonical manifests, checksums,
# identity digests, contamination counts, and numeric LM/MC scoring parity.
python3 -B - "$scratch/meta.json" "$scratch/normal-1" <<'PY'
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

meta = json.loads(Path(sys.argv[1]).read_text(encoding="ascii"))
out_dir = Path(sys.argv[2])

WINDOW = 4
VOCAB = 256
PROMPT = 2

EXPECTED_KEYS = [
    "version",
    "suite",
    "task",
    "split",
    "train_dataset_sha256",
    "eval_dataset_sha256",
    "tokenizer_sha256",
    "checkpoint_sha256",
    "context_length",
    "max_samples",
    "contamination.ngram_mode",
    "contamination.ngram_order",
    "contamination.forbid_exact_match",
    "contamination.min_ngram_overlap",
    "contamination.max_allowed_rate",
    "metric_mask",
    "mc_normalize_by_length",
    "lm.token_count",
    "lm.byte_count",
    "lm.total_nll",
    "lm.mean_nll",
    "lm.perplexity",
    "lm.bits_per_byte",
    "mc.correct_count",
    "mc.total_count",
    "mc.accuracy",
    "audit.eval_documents",
    "audit.contaminated_documents",
    "audit.exact_doc_matches",
    "audit.ngram_contaminated_docs",
    "audit.total_eval_ngrams",
    "audit.matched_eval_ngrams",
    "audit.contamination_rate",
    "manifest_sha256",
]


def parse_and_verify_manifest(path: Path) -> dict[str, str]:
    raw = path.read_bytes()
    if not raw.endswith(b"\n"):
        raise SystemExit(f"{path.name}: missing trailing LF")
    lines = raw.decode("ascii").split("\n")[:-1]
    if lines[0] != "EVAL5_MANIFEST_V1":
        raise SystemExit(f"{path.name}: bad header {lines[0]!r}")
    kv = []
    for line in lines[1:]:
        if "=" not in line:
            raise SystemExit(f"{path.name}: malformed line {line!r}")
        k, v = line.split("=", 1)
        kv.append((k, v))
    keys = [k for k, _ in kv]
    if keys != EXPECTED_KEYS:
        raise SystemExit(f"{path.name}: key order mismatch: {keys}")
    payload, sep, tail = raw.rpartition(b"manifest_sha256=")
    if not sep:
        raise SystemExit(f"{path.name}: missing manifest_sha256 line")
    expected_sha = hashlib.sha256(payload).hexdigest()
    actual_sha = tail.decode("ascii").rstrip("\n")
    if actual_sha != expected_sha:
        raise SystemExit(f"{path.name}: checksum mismatch {actual_sha} != {expected_sha}")
    return dict(kv)


def hex_to_f64(hex_str: str) -> float:
    return struct.unpack(">d", bytes.fromhex(hex_str))[0]


def f64_to_hex(val: float) -> str:
    return struct.pack(">d", val).hex()


def seq_nll(rows: list[list[float]], targets: list[int]) -> float:
    def row_loss(row: list[float], target: int) -> float:
        top = max(row)
        max_idx = row.index(top)
        tail = math.fsum(
            math.exp(v - top) for idx, v in enumerate(row) if idx != max_idx
        )
        return (top - row[target]) + math.log1p(tail)

    return math.fsum(
        row_loss(row, target) for row, target in zip(rows, targets, strict=True)
    )


def score_lm_ref(rows: list[list[float]], targets: list[int], byte_count: int):
    total = seq_nll(rows, targets)
    mean = total / len(targets)
    ppl = math.exp(mean)
    bpb = total / (math.log(2.0) * byte_count)
    return total, mean, ppl, bpb


def score_mc_ref(items, normalize: bool):
    correct = 0
    for choices, answer in items:
        winner = min(
            range(len(choices)),
            key=lambda i: (
                seq_nll(*choices[i]) / (len(choices[i][1]) if normalize else 1),
                i,
            ),
        )
        correct += int(winner == answer)
    return correct, len(items), correct / len(items)


def audit_ref(train_docs, eval_docs, mode: int, order: int, min_overlap: float):
    def units(doc):
        return bytes.fromhex(doc["bytes_hex"]) if mode == 1 else tuple(doc["tokens"])

    def windows(seq):
        return [seq[i : i + order] for i in range(len(seq) - order + 1)]

    train_exact = {bytes.fromhex(d["bytes_hex"]) for d in train_docs}
    train_grams = {g for d in train_docs for g in windows(units(d))}
    exact_set, ngram_set = set(), set()
    total_w = matched_w = 0
    for idx, doc in enumerate(eval_docs):
        if bytes.fromhex(doc["bytes_hex"]) in train_exact:
            exact_set.add(idx)
        ws = windows(units(doc))
        m = sum(w in train_grams for w in ws)
        if m and m / len(ws) >= min_overlap:
            ngram_set.add(idx)
        total_w += len(ws)
        matched_w += m
    union = exact_set | ngram_set
    return (
        len(eval_docs),
        len(union),
        len(exact_set),
        len(ngram_set),
        total_w,
        matched_w,
        len(union) / len(eval_docs),
    )


# Read checkpoint weights and live logits.
ckpt_sha = hashlib.sha256((out_dir / "checkpoint-weights.bin").read_bytes()).hexdigest()
distinct_digests = {
    meta["splits"]["train"]["dataset_sha256"],
    meta["splits"]["eval-clean"]["dataset_sha256"],
    meta["splits"]["eval-contaminated"]["dataset_sha256"],
    meta["tokenizer_sha256"],
    ckpt_sha,
}
if len(distinct_digests) != 5:
    raise SystemExit("expected five distinct owner/artifact SHA-256 digests")
if any(p.name.startswith(".eval5-manifest.") for p in out_dir.iterdir()):
    raise SystemExit("stray temporary manifest file found in output directory")
raw_logits = (out_dir / "live-logits.bin").read_bytes()
entry_bytes = WINDOW * 4 + WINDOW * VOCAB * 4
if len(raw_logits) != 9 * entry_bytes:
    raise SystemExit(f"unexpected live-logits.bin size: {len(raw_logits)}")

windows = []
for i in range(9):
    chunk = raw_logits[i * entry_bytes : (i + 1) * entry_bytes]
    toks = list(struct.unpack("<" + "I" * WINDOW, chunk[: WINDOW * 4]))
    flat = struct.unpack("<" + "f" * (WINDOW * VOCAB), chunk[WINDOW * 4 :])
    rows = [list(flat[r * VOCAB : (r + 1) * VOCAB]) for r in range(WINDOW)]
    windows.append((toks, rows))

clean_w = windows[:5]
contam_w = windows[5:]


def choice_from(win, length: int):
    toks, rows = win
    return (rows[PROMPT - 1 : PROMPT - 1 + length], toks[PROMPT : PROMPT + length])


clean_lm_rows = [row for _, rows in clean_w for row in rows[: WINDOW - 1]]
clean_lm_targets = [tok for toks, _ in clean_w for tok in toks[1:WINDOW]]
clean_mc_items = [
    ([choice_from(clean_w[0], 1), choice_from(clean_w[1], 2)], 1),
    ([choice_from(clean_w[0], 1), choice_from(clean_w[2], 1)], 0),
    ([choice_from(clean_w[0], 1), choice_from(clean_w[2], 1)], 1),
]

contam_lm_rows = [row for _, rows in contam_w for row in rows[: WINDOW - 1]]
contam_lm_targets = [tok for toks, _ in contam_w for tok in toks[1:WINDOW]]
contam_mc_items = [
    ([choice_from(contam_w[2], 1), choice_from(contam_w[3], 2)], 1),
    ([choice_from(contam_w[0], 2), choice_from(contam_w[1], 2)], 0),
]

cases = [
    (
        "clean-token-lm-mc.manifest",
        "lm-and-mc",
        "eval-clean.v1",
        "eval-clean",
        2,
        1,
        0.0,
        0,
        True,
        clean_lm_rows,
        clean_lm_targets,
        clean_mc_items,
    ),
    (
        "clean-byte-lm-mc-raw.manifest",
        "lm-and-mc-raw",
        "eval-clean.v1",
        "eval-clean",
        1,
        1,
        0.0,
        5,
        False,
        clean_lm_rows,
        clean_lm_targets,
        clean_mc_items,
    ),
    (
        "contaminated-admitted.manifest",
        "lm-and-mc",
        "eval-contaminated.v1",
        "eval-contaminated",
        2,
        0,
        0.6,
        0,
        True,
        contam_lm_rows,
        contam_lm_targets,
        contam_mc_items,
    ),
]

for (
    fname,
    task,
    split_label,
    split_key,
    ngram_mode,
    forbid_exact,
    max_rate,
    max_samples,
    mc_norm,
    lm_rows,
    lm_targets,
    mc_items,
) in cases:
    m = parse_and_verify_manifest(out_dir / fname)
    assert m["version"] == "1.0"
    assert m["suite"] == "g3c4-live-audit-manifest"
    assert m["task"] == task
    assert m["split"] == split_label
    assert m["train_dataset_sha256"] == meta["splits"]["train"]["dataset_sha256"]
    assert m["eval_dataset_sha256"] == meta["splits"][split_key]["dataset_sha256"]
    assert m["tokenizer_sha256"] == meta["tokenizer_sha256"]
    assert m["checkpoint_sha256"] == ckpt_sha
    assert int(m["context_length"]) == WINDOW
    assert int(m["max_samples"]) == max_samples
    assert int(m["contamination.ngram_mode"]) == ngram_mode
    assert int(m["contamination.ngram_order"]) == 3
    assert int(m["contamination.forbid_exact_match"]) == forbid_exact
    assert m["contamination.min_ngram_overlap"] == f64_to_hex(0.25)
    assert m["contamination.max_allowed_rate"] == f64_to_hex(max_rate)
    assert int(m["metric_mask"]) == 3
    assert int(m["mc_normalize_by_length"]) == int(mc_norm)

    exp_lm = score_lm_ref(lm_rows, lm_targets, len(lm_targets))
    assert int(m["lm.token_count"]) == len(lm_targets)
    assert int(m["lm.byte_count"]) == len(lm_targets)
    for key, expected in zip(
        ("lm.total_nll", "lm.mean_nll", "lm.perplexity", "lm.bits_per_byte"),
        exp_lm,
        strict=True,
    ):
        actual = hex_to_f64(m[key])
        if not math.isclose(actual, expected, rel_tol=2e-15):
            raise SystemExit(f"{fname} {key}: {actual!r} != {expected!r}")

    exp_mc = score_mc_ref(mc_items, mc_norm)
    assert (int(m["mc.correct_count"]), int(m["mc.total_count"])) == exp_mc[:2]
    assert m["mc.accuracy"] == f64_to_hex(exp_mc[2])

    exp_audit = audit_ref(
        meta["splits"]["train"]["docs"],
        meta["splits"][split_key]["docs"],
        ngram_mode,
        3,
        0.25,
    )
    actual_audit = (
        int(m["audit.eval_documents"]),
        int(m["audit.contaminated_documents"]),
        int(m["audit.exact_doc_matches"]),
        int(m["audit.ngram_contaminated_docs"]),
        int(m["audit.total_eval_ngrams"]),
        int(m["audit.matched_eval_ngrams"]),
        hex_to_f64(m["audit.contamination_rate"]),
    )
    if actual_audit != exp_audit:
        raise SystemExit(f"{fname} audit mismatch: {actual_audit} != {exp_audit}")

print("EVAL5 independent Python oracle verification PASS (3 canonical manifests + retry)")
PY

cat "$scratch/normal-1/report.out"
printf 'EVAL5 live audit + manifest normal/repeat/ASan/UBSan/LSan parity: PASS\n'
