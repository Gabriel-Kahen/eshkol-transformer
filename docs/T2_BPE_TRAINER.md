# T2 Deterministic Byte-Level BPE Trainer & Eshkol AOT Bridge

## Overview

This module provides a deterministic, C11/C++17-compatible byte-level Byte-Pair Encoding (BPE) tokenizer trainer, exact lossless encode/decode engine, versioned SHA-256 checksummed binary artifact serializer (`ETBPE100` v1.0), and a compiled Eshkol AOT bridge (`--strict-types --optimize 0 --no-stdlib`).

This is an opt-in native/AOT codec, separate from the accepted Wave-2 T2
tokenizer. For raw byte documents within the accepted T2 limits (at most 256
merges, 65,536 training bytes, 4,096 documents/chunks, and 65,536 encoded
input bytes) and native `uint32_t` minimum frequencies, the merge IDs and
ordinary encoded token IDs follow the same training and rank-order rules. The
oracle test compares them directly against `tests/t2/reference.py`.
`ETBPE100` is a binary format; the
accepted `eshkol-bpe-tokenizer` v1.0 artifact is canonical ASCII TSV. Neither
loader accepts the other's artifact, and the two SHA-256 identities have
different domains. The opt-in raw import below creates a distinct accepted T2
tokenizer for use by trusted corpus callers. Native BOS/EOS/PAD/UNK are fixed optional
omitted specials; accepted T2 uses named specials with `omit` or `error` decode
policy and optional prefix/suffix lists. The native path has no strict UTF-8
mode and allows up to 3,840 merges, beyond the accepted T2 ceiling.

Delivered files:
- Public C11/C++17 ABI: `include/eshkol_transformer/t2_bpe_trainer_abi.h`
- Core implementation: `native/t2_bpe_trainer.c`
- Eshkol AOT bridge: `native/t2_bpe_trainer_eshkol_bridge.h`, `native/t2_bpe_trainer_eshkol_bridge.c`
- Native C11, C++17, Python oracle, and Eshkol AOT test suites:
  - `tests/t2_trainer/test_t2_trainer_native.c`
  - `tests/t2_trainer/header_trainer_cpp.cpp`
  - `tests/t2_trainer/test_t2_trainer_oracle.py`
  - `tests/t2_trainer/test_t2_trainer_aot.esk`
- Build and validation scripts: `scripts/build-t2-trainer.sh`, `scripts/test-t2-trainer.sh`

## Opt-in raw import into the accepted corpus path

`(t2-native-bpe-import path)` is a build-only procedure for trusted callers in
the Wave-2 aggregate. Load `native/t2_native_bpe_import.esk` after
`native/t2_wave2_root.esk` and link `native/t2_native_bpe_import.c` with the
native trainer archive. The bridge uses the hardened `ETBPE100` loader,
accepts 0–256 merges with no native specials, and copies the validated merge
operands and result IDs in rank order. The accepted T2 constructor checks the
merge table, creates the canonical raw TSV artifact and T2 fingerprint, and
registers the tokenizer only after construction succeeds. Callers use that
fingerprint for D1 manifest and shard identity.

An invalid path argument is `invalid-argument`, malformed bytes are
`corrupt-data`, an unknown wire version is `version-mismatch`, and an
unreadable, missing, or symlink file is `io`. A valid native model with
specials or more than 256 merges is `unsupported`. Import reads one bounded
artifact and creates only an in-process tokenizer. The caller may use the
accepted T2 save/load path to persist canonical TSV separately, and the
existing DATA4 prepare/write path to publish a bounded D1 corpus. The DATA4
path retains its 128-document, 65,536-input-byte, and 65,536-token limits and
D1's manifest-last publication contract.

`make test-t2-native-corpus` trains ETBPE100 fixtures with the native trainer,
compares the imported canonical T2 bytes with an independently trained T2
core, checks accepted T2 streaming across a split merge, and compares every
D1 token ID with the native encoder's output. Two fresh processes produce
byte-identical tokenizer, manifest, and shard files. The gate also checks
zero and 256 merges, one-over and special-bearing models, corrupt and
unreadable files, wrong T2 identity at equal vocabulary, a preexisting D1
target, and D1 shard corruption. The import has no installed entry point.

For the full same-aggregate Eshkol-native workflow composing DATA4-Q corpus
filtering/deduplication, native `ETBPE100` training and `t2-native-bpe-import`,
D1 corpus publication, and manifest-bound quality receipt verification, load
`internal/data4/lib/data4_quality_t2n_e2e.esk` alongside
`data4_quality_corpus.esk` and run `bash scripts/test-data4-q-t2n-e2e.sh` (see
`docs/DATA4_CORPUS_PIPELINE.md`).

## Vocabulary & Deterministic Training Algorithm

### Token ID Layout
- **Base byte vocabulary (`0..255`)**: Every raw byte value `b` has fixed token ID `b` and 1-byte spelling `[b]`.
- **Learned merges (`256 .. 256 + M - 1`)**: Merge rank `r` (`0 <= r < M`) merges operands `(left, right)` with `left < 256 + r` and `right < 256 + r` into `new_id = 256 + r`.
- **Optional special tokens (`256 + M .. 256 + M + S - 1`)**: Configured via `special_mask` (`ET_T2_BPE_SPECIAL_BOS`, `EOS`, `PAD`, `UNK`). Enabled specials receive contiguous IDs immediately after learned merges in canonical order `(<bos>, <eos>, <pad>, <unk>)`; absent specials have sentinel ID `UINT32_MAX` (`-1` in the `int64_t` AOT bridge).
- **Vocabulary bounds**: `target_vocab_size` must satisfy `256 + popcount(special_mask) <= target_vocab_size <= 4096`; thus learned merges plus enabled specials cannot exceed 3,840. `min_frequency` is a `uint32_t` and must be at least 1.

### Training Loop & Canonical Tie-Breaking
Training accepts `doc_count` raw byte documents. Each document is initialized to its raw byte IDs `0..255`. Document boundaries never contribute adjacent pairs; empty documents are valid.

For each merge rank `r = 0 .. (target_vocab_size - 256 - S) - 1`:
1. Count every adjacent token-ID pair `(s[i], s[i+1])` within each document using checked `uint64_t` counters in a generation-stamped open-addressed hash table.
2. Filter pairs requiring `count >= min_frequency` and `decoded_len(left) + decoded_len(right) <= 256` (`ET_T2_BPE_MAX_TOKEN_BYTES`, preventing exponential token-length blowup).
3. Select the winning pair maximizing `count`, breaking ties deterministically by **lowest unsigned lexicographic `(left_id, right_id)`** (smallest `left_id`, then smallest `right_id`). Because every active pair is compared under this total order, hash-table iteration order never affects selection.
4. If no eligible pair exists, training stops early cleanly with `vocab_size = 256 + M + S`.
5. Otherwise assign `new_id = 256 + r`, record `(left, right, new_id)`, and replace all non-overlapping occurrences of `(left, right)` left-to-right in place within every document.

## Exact Encode, Decode, and Lossless Round-Trip Proof

### Encode Semantics
`et_t2_bpe_encode` converts input bytes `[b_0, ..., b_{n-1}]` to initial IDs `[b_0, ..., b_{n-1}]` and repeatedly locates the lowest-rank applicable merge present among adjacent pairs (via an `O(1)` pair-to-rank hash table), replacing all non-overlapping left-to-right occurrences of that merge pair.

**Equivalence to rank-order sweep**: Every merge `r` produces `new_id = 256 + r`, which is strictly greater than both operands (`left, right < 256 + r`) and greater than all earlier merge outputs. Therefore, applying merge `r` can never create a pair matching any earlier merge `r' < r`. Applying the minimum-rank present pair at each step produces the exact same token sequence as sweeping `r = 0 .. M - 1` sequentially, while requiring at most `min(len - 1, M)` iterations.

### Lossless Round-Trip Proof
Let `S(id)` denote the decoded byte string of token `id`:
- Base case (`0 <= id < 256`): `S(id) = [id]`, length `1`.
- Inductive step (`id = 256 + r` from `(left, right)`): `S(id) = S(left) || S(right)`, precomputed flat into `vocab_bytes` during `build_model` (zero recursion during decode).
- Initial state of `encode(X)`: `concat_i S(t_i) = [X_0] || ... || [X_{n-1}] = X`.
- Merge invariant: Replacing any adjacent pair `(left, right)` with `new_id` substitutes `S(left) || S(right)` with `S(new_id) = S(left) || S(right)`, leaving `concat_i S(t_i) = X` invariant at every step.
- `decode(encode(X))` concatenates `S(t_i)` for every emitted token `t_i`, yielding `X` byte-for-byte for **all** arbitrary byte sequences `X` (empty input, NUL `0x00`, all 256 byte values `0x00..0xFF`, multi-byte UTF-8, and invalid UTF-8 sequences).

Special tokens (`256 + M <= id < vocab_size`) have 0 decoded bytes and are omitted by `decode`; any `id >= vocab_size` fails explicitly with `ET_T2_BPE_ERR_TOKEN_ID` without modifying the output buffer.

## Binary Artifact Format (`ETBPE100` v1.0)

All multi-byte integers are unsigned little-endian, encoded and decoded via explicit byte shifts (zero misaligned-pointer casts, zero struct-padding dependence). Total size is strictly `76 + 12 * merge_count` bytes (`<= 46,156` bytes).

| Offset | Size | Field | Invariant |
| --- | ---: | --- | --- |
| `0` | 8 | `magic` | Exact ASCII `"ETBPE100"` (`ET_T2_BPE_ERR_MAGIC` on mismatch) |
| `8` | 2 | `version_major` | `1` (`ET_T2_BPE_ERR_VERSION` on mismatch) |
| `10` | 2 | `version_minor` | `0` (`ET_T2_BPE_ERR_VERSION` on mismatch) |
| `12` | 4 | `flags` | Must be `0` in v1.0 |
| `16` | 4 | `vocab_size` | `256 + merge_count + popcount(special_mask)`, in `[256, 4096]` |
| `20` | 4 | `merge_count` | `<= 3840`, file size must equal `76 + 12 * merge_count` |
| `24` | 4 | `special_mask` | Subset of `0x0F` |
| `28` | 4 | `bos_id` | Canonical contiguous ID or `0xFFFFFFFF` |
| `32` | 4 | `eos_id` | Canonical contiguous ID or `0xFFFFFFFF` |
| `36` | 4 | `pad_id` | Canonical contiguous ID or `0xFFFFFFFF` |
| `40` | 4 | `unk_id` | Canonical contiguous ID or `0xFFFFFFFF` |
| `44` | `12 * M` | `merges[M]` | Each `(left, right, new_id)` with `new_id == 256 + r`, `left < new_id`, `right < new_id`, unique `(left, right)`, reconstructed length `<= 256` |
| `44 + 12 * M` | 32 | `sha256` | Raw SHA-256 digest over bytes `[0 .. 44 + 12 * M - 1]` |

### Atomic Persistence & Hardened Reads
- **Save (`et_t2_bpe_save_file`)**: Rejects existing symlink or non-regular destinations via `lstat`; writes a non-executable (`0600`) sibling temp file via `mkstemp`, `fsync`s the file descriptor, re-checks destination `lstat`, atomically `rename`s into place, and `fsync`s the parent directory. A pre-rename I/O failure returns `ET_T2_BPE_ERR_IO`; a parent-directory open/fsync/close failure after rename returns `ET_T2_BPE_ERR_PUBLISHED_UNSYNCED` (`-12`). The latter means the new destination is visible but crash durability is unproven; callers must not retry assuming no publication.
- **Load (`et_t2_bpe_load_file`)**: Opens with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, verifies `S_ISREG` and bounded file size before allocation, validates exact length, magic, version, SHA-256 checksum, canonical special IDs, and acyclic/unique/bounded merge references before publishing the model handle.

## Measured Verification Evidence

The focused successor at `6943792c` passed `bash scripts/test-t2-trainer.sh`
inside the pinned container `eshkol-r0-debug:20260928` (`clang-21` /
`clang++-21`, pinned Eshkol toolchain `/tc/build/eshkol-run`). The run used the
shared compiler lock. The later documentation-only evidence update does not
change the tested native or AOT inputs.

| Check | Result | Measured Value |
| --- | --- | --- |
| Core archive (`normal`, byte-identical across 2 builds) | PASS | `9cd86f24476ee9eef9534dda038ff38e3c3cfa95e7551cae172e7a9792ef9d7f` |
| Bridge archive (`normal`, byte-identical across 2 builds) | PASS | `bb04c36c0d47f1ab94505ae3ccaa40c6f862dc4ed7dc9dc4a00a2a93f34d444c` |
| Core archive (`sanitize`, byte-identical across 2 builds) | PASS | `3956c260489a5fe76bce61060aa541d34a2209a2cab4dcd76531db62bace8dea` |
| Bridge archive (`sanitize`, byte-identical across 2 builds) | PASS | `da7742c136af1d3e23a1ede96994b53bd0633fedbd5df53b6018d8ac2f90fa13` |
| C++17 header & archive linkage (`clang++-21 -std=c++17`) | PASS | `header_trainer_cpp` exit 0 |
| Native C11 normal + ASan/UBSan/LSan (`detect_leaks=1`) | PASS | Determinism, tie-break, round-trip, tamper, re-signed semantic, symlink, overlapping decode, short adjacent output, and pre/post-rename fsync fault checks |
| Independent Python oracle (`test_t2_trainer_oracle.py`) | PASS | 5/5 suites: accepted T2 merge/encode parity, document-order artifact equality, reciprocal codec rejection, lossless decode, and `ETBPE100` bytes/SHA-256 |
| Eshkol AOT binary (`--strict-types --optimize 0 --no-stdlib`, 2 fresh builds) | PASS | Byte-identical ELF SHA-256: `706f5e5f3959d716c32326c1c8fa99694018c242390850e64af1786cb8f82a3d` |
| AOT train + fresh-process reload compression | PASS | `vocab=320`, `merges=60`, `81` raw bytes -> `18` tokens (**4.50x** compression, 77.78% reduction) |
| AOT lossless all-256 + NUL round-trip | PASS | `264` bytes (NULs + `0x00..0xFF` + invalid UTF-8) decoded byte-for-byte identically |
| AOT trained artifact SHA-256 (train == reload) | PASS | `a10bf0892d61535389fa5fbb80fec5455ea029b03eb4d4c7ee22e170659ec76a` |
| AOT fresh-process rejection checks | PASS | Corrupt checksum (`-8`), truncated (`-7`), bad magic (`-5`), version mismatch (`-6`), symlink (`-11`) |
| `tests/q0/test_python_isolation.py` & `scripts/check-ci-topology.sh` | PASS | 5/5 isolation tests, 23 shared CI suites verified |

On `b847a898`, the same-aggregate `t2-native-bpe-import` and DATA4-Q + T2-N E2E
AOT gates also passed serially in the pinned offline
`eshkol-checked-promotion-llvm21:20260922` container (`--network none --memory=6g`,
Ubuntu 22.04 / LLVM 21.1.8 / `clang-21` / `clang++-21`, read-only prebuilt
Eshkol `fe9dfd52`, `eshkol-run` SHA-256
`55a552fbf25a2c26daf2f951ad4ff0a9259228ba41f88bed70083849444683b2`):

| Gate | Result | Measured Value |
| --- | --- | --- |
| `bash scripts/test-t2-native-corpus.sh` | PASS | 22/22 `SHA256SUMS`; ELF `build/witness` `48a03fef11900ed888475d41f28517fbf73f3e47d45fdb649c4120a9f21f66fc`; byte-identical `manifest.etm` `3d7025228c91360f1bcdcc6ddfea314c3cb7c978b1727e2a5c7addb0e2f15e4b`, `tokenizer.tsv` `60eeff27850223ded7d57f130605994f23f800f0df7aead4e4137e7c3f8c958f` |
| `bash scripts/test-data4-q-t2n-e2e.sh` | PASS | 40/40 `SHA256SUMS`; ELF `build/data4-q-t2n-e2e` `4636fc3975065085f508f15f4b51c784e24ad9022dc6e997a74aaa3aa36e8687`; `vocab=272`, `merges=16`, `shards=10`, `tokens=156`; byte-identical `trained.etbpe` `4ca3dfde2d771ac865b38399debac875884579db40567dfdf3a26fc858121d6e` (internal `etbpe_sha256` `dc487ae7a36f4615ae20d6202e238808d563cddbc083a6ba0de14a6b5ae0a84c`), `tokenizer.tsv` `1b7ef3a9f7f16862071ace0b26a7cc907f1c58024fe5e2b8916c7c4471255ea5`, `manifest.etm` `f9b401408f12e19d537cd7455750df60ca612b45bf34f125300fdb82051acdce`, `data4-quality-receipt.tsv` `846aea778087e727e795198403230052e56708c34331eb1b7a362b15868d27b5` |
| `bash scripts/test-data4-quality-t2-d1.sh` | PASS | 16/16 `SHA256SUMS`; ELF `build/quality-corpus` `852b60660f9d17fb72f8bdd9e57d710640c1ef2c5d2b0f976b91ab6d030cee78` |

This is local pinned-container verification evidence, not hosted CI acceptance.

## Measured Limitations & Explicit Boundaries

- CPU-only implementation (no GPU execution claimed).
- Vocabulary ceiling is `4096` tokens (`256` base bytes plus at most `3840` combined merges and special tokens); individual merged token spellings are capped at `256` bytes. The extended ceiling above the accepted T2 256-merge limit has not been independently measured by the cross-T2 oracle cases.
- The native encoder operates on whole byte buffers in memory. An imported
  model can use the accepted Wave-2 T2 streaming encoder documented in
  `docs/BPE_TOKENIZER_FORMAT.md`.
- Decode rejects overlapping token-ID input and byte output; output-count storage must be separate from both buffers.
- Atomic rename durability assumes POSIX same-directory rename semantics without concurrent hostile directory replacement.
