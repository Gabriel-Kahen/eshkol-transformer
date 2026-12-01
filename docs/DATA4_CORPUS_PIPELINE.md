# DATA4 Corpus Quality-Filtering, Deduplication, and Provenance Pipeline

The native library, Eshkol AOT bridge, and same-aggregate T2/D1 adapter
are opt-in build artifacts. The installed CLI3 corpus commands use the
separate [DATA4-A/C report](DATA4_INSTALLED_REPORT.md).

## Same-aggregate T2/D1 publication

Load `t2_wave2_root.esk`, `data4_corpus.esk`, and
`data4_quality_corpus.esk` in that order in a trusted Eshkol aggregate
linked to the DATA4-Q archive and the existing T2/D1 dependencies:

```scheme
(data4-quality-corpus-write! tokenizer directory shard-token-limit documents config)
```

Supply a registered tokenizer from the same aggregate, an existing D1
output directory, and an integer shard limit from 1 to 65,536. The input is a
proper list of 0 to 128 documents of the form `(source-id bytevector)`
totaling at most 65,536 raw bytes. D1 remains the owner of target exclusion
and manifest publication. Staging allows up to 65,536 token IDs, including
any tokenizer-added special tokens.

Pass `#f` for the native configuration defaults or supply
`#(min-bytes max-bytes min-codepoints max-codepoints min-printable-ratio
min-alnum-ratio max-dup-line-ratio max-repeated-ngram-ratio rep-ngram-size near)`.
Explicit byte and codepoint bounds are exact integers from 0 to 65,536, and
the four ratios use the native binary64 constraints documented below. Set
`near` to `#t` to keep native near-dedup defaults, `#f` to disable near
deduplication, or `#(ngram-size permutations bands seed jaccard-threshold)`
to configure it. The bridge takes a signed i64 seed carrying the seed's
64-bit pattern. Construct a custom configuration with `vector` so exact
integers retain their types in the nested vector on the pinned compiler.

The adapter snapshots input IDs and bytevectors, submits them in ordinal
order, and stages exactly the original bytes of each document whose
bridge disposition is `kept`. It verifies the copied quality report and
checks its checksum against the same session's digest. Native session and
buffer ownership ends before token encoding. T2 staging and D1's token
validation complete before D1 publishes any shard or manifest.

Success returns `#(d1-summary quality-report-bytes kept-source-ids)`. Empty
and all-rejected batches produce a manifest with zero shards and preserve their
distinct report rows. D1 stores one flat token stream. The in-memory quality
report and ID list carry source provenance, and the raw `eshkol-data4-corpus-pipeline-report`
v1.0 checksum covers that report alone. To close the report-swap gap against a
published D1 corpus, use the manifest-bound quality receipt contract below.
The adapter has no installed command or public ABI.

### Manifest-bound quality receipt (`eshkol-data4-quality-receipt` v1.0)

`internal/data4/lib/data4_quality_corpus.esk` preserves
`(data4-quality-corpus-write! ...)` unchanged and adds manifest-bound receipt
construction, atomic no-clobber persistence, and fail-closed verification in
the same trusted aggregate:

- `(data4-quality-filter documents config)` runs DATA4-Q filtering/dedup in
  memory without touching D1 and returns `#(kept-documents kept-source-ids quality-report-bytes)`
  with `kept-documents` in the input `((source-id bytevector) ...)` shape.
- `(data4-quality-corpus-write-bound! tokenizer directory shard-token-limit documents config)`
  composes `data4-quality-corpus-write!`, reads `directory/manifest.etm` via
  the checked no-follow reader (1 MiB cap), formats and self-verifies a
  manifest-bound `eshkol-data4-quality-receipt` v1.0 bytevector, and returns
  `#(d1-summary quality-report-bytes kept-source-ids bound-receipt-bytes manifest-sha256)`.
- `(data4-quality-corpus-publish! tokenizer directory shard-token-limit documents config)`
  rejects a preexisting `directory/data4-quality-receipt.tsv` observed by
  `file-exists?` before D1 publication, calls `data4-quality-corpus-write-bound!`,
  and persists `directory/data4-quality-receipt.tsv` via
  `data4-quality-receipt-save!` (`t1-native-atomic-write` with `overwrite = 0` /
  `RENAME_NOREPLACE`, zero clobbering of regular files or symlinks). As in the
  installed DATA4-C path, `file-exists?` may not observe a dangling symlink
  before D1 commits; `RENAME_NOREPLACE` still rejects the dangling symlink
  without clobbering it after D1 commits, leaving D1 published without a receipt
  sidecar because D1 and the sidecar are separate publication units.
- `(data4-quality-receipt-validate receipt-bytes d1-summary manifest-bytes)`
  and `(data4-quality-receipt-verify-corpus directory receipt-bytes tokenizer)`
  verify the canonical LF-terminated printable-ASCII TSV receipt (bounded at
  131,072 bytes, embedded report bounded at 65,536 bytes):
  - Fixed header order: `format\teshkol-data4-quality-receipt`,
    `version\t1\t0` (unsupported versions fail closed with `version-mismatch`),
    `tokenizer-fingerprint` (canonical printable non-tab/non-LF ASCII of
    1..192 bytes, matching D1's 192-byte cap and Wave-2 domain-prefixed
    fingerprints such as `sha256:eshkol-bpe-tokenizer-v1:<64 lowercase hex>`),
    `vocabulary-size`, `shard-token-limit`, `shard-count`, `total-tokens`,
    `manifest-sha256` (64 lowercase hex SHA-256 over every byte of
    `manifest.etm`), `quality-report-bytes`, `quality-report-sha256`
    (64 lowercase hex SHA-256 over the exact embedded native report bytes), and
    `quality-report-begin`.
  - Exact `quality-report-bytes` slice followed by `quality-report-end`,
    `checksum-algorithm\tsha256`, and `checksum\t<64 lowercase hex>` covering
    every byte preceding `checksum\t` with zero trailing bytes.
  - Verifies outer SHA-256, embedded `quality-report-sha256`, native
    `et_data4_aot_verify_report` semantic/checksum integrity, `kept-documents == 0 => total-tokens == 0`,
    exact `manifest-sha256` parity against `manifest.etm`, and exact equality
    across all five D1 summary fields (plus shard-count arithmetic).
  - `data4-quality-receipt-verify-corpus` validates the complete D1 directory
    (manifest and every shard), verifies the receipt against `manifest.etm`,
    and when `tokenizer` is non-`#f` enforces exact `tokenizer-fingerprint` and
    `vocabulary-size` parity (`invalid-argument` on mismatch). Swapping a
    same-summary or different-corpus `manifest.etm`/receipt, tampering or
    resealing the embedded report or tokenizer fingerprint, or corrupting any
    D1 shard fails closed.
- `(data4-quality-receipt-load path)` reads a persisted receipt through the
  checked no-follow reader (rejecting symlinks, empty, or oversized files).

### Same-aggregate DATA4-Q + T2-N E2E workflow

Load `t2_wave2_root.esk`, `t2_native_bpe_import.esk`, `data4_corpus.esk`,
`data4_quality_corpus.esk`, and `internal/data4/lib/data4_quality_t2n_e2e.esk`
in that order in a trusted aggregate linked to
`libeshkol_transformer_data4_pipeline.a`,
`libeshkol_transformer_t2_trainer_aot.a`, and
`libeshkol_transformer_t2_trainer.a`:

```scheme
(data4-quality-t2n-run-e2e! documents quality-config target-vocab-size
                            min-frequency etbpe-path tokenizer-tsv-path
                            corpus-directory shard-token-limit)
```

The E2E procedure checks upfront that `corpus-directory` is an existing
directory and that no target file (`etbpe-path`, `tokenizer-tsv-path`,
`manifest.etm`, `manifest.etm.tmp`, `shard-0000000000000000.ets`, or
`data4-quality-receipt.tsv`) already exists, enforces `target-vocab-size` in
`[256, 512]` (accepted T2 256-merge cap), then executes purely in compiled
Eshkol/C11 with no Python in the runtime path:

1. Filters and deduplicates raw documents via `data4-quality-filter`.
2. Trains a deterministic native `ETBPE100` v1.0 artifact on the kept documents
   (`special_mask = 0`) via `data4-quality-t2n-train-etbpe!`.
3. Imports the `ETBPE100` artifact via `t2-native-bpe-import` and persists/reloads
   canonical T2 ASCII TSV via `data4-quality-t2n-save-and-reload-tsv!`
   (no-clobber `RENAME_NOREPLACE`).
4. Publishes D1 shards, `manifest.etm`, and manifest-bound
   `data4-quality-receipt.tsv` via `data4-quality-corpus-publish!`, asserts
   byte-identical report determinism against step 1, and verifies the published
   corpus and receipt via `data4-quality-receipt-verify-corpus`.

Run `bash scripts/test-data4-q-t2n-e2e.sh` in the pinned Ubuntu 22.04 / LLVM
21.1.8 environment to exercise two-process byte-identical `ETBPE100`, T2 TSV,
D1 shards/manifest, and bound quality receipt publication, native-vs-D1 token
ID parity, lossless decode, same-summary receipt swap, tampered/resealed
receipt, mismatched tokenizer fingerprint at equal vocabulary size, `>256`
merge and special-bearing `ETBPE100` rejection, corrupt shard/manifest
detection, and preexisting target directory/file/symlink rejection with zero
clobbering.

Use `make test-data4-quality-t2-d1` to exercise the adapter in a genuine
same-aggregate AOT executable. The gate verifies first-seen selection and
near/exact duplicate provenance across reordered batches, raw multibyte and
line-ending preservation through T2/D1, empty and all-filtered inputs,
preexisting-target preservation, and release of the native session when
invalid inputs or injected report faults fail before publication.

The pinned Ubuntu 22.04/Clang 21.1.8 gate at `74f5defe` selected 15 tokens
across four shards for the mixed batch and six tokens across two shards for
the reordered batch. A separate network-disabled container replayed the
sealed executable and reproduced the reports and D1 files byte for byte for
both batches, empty and all-rejected batches, and the invalid-input controls.
The existing-target control preserved the original D1 directory.

## Public C11/C++17 ABI and Eshkol AOT Bridge

- Core ABI: `include/eshkol_transformer/data4_pipeline_abi.h` and `native/data4_pipeline.c`
- Eshkol AOT bridge: `native/data4_pipeline_eshkol_bridge.h` and `native/data4_pipeline_eshkol_bridge.c`
- Static archive: `build/data4_pipeline/libeshkol_transformer_data4_pipeline.a` (26 exported `et_data4_*` symbols; deterministic `ar rcsD` archive verified byte-identical across two fresh builds)

The core ABI returns explicit `et_data4_status` codes, checks the binary64
round-to-nearest environment where floating-point decisions occur, checks
arithmetic and typed pointer alignment, and rejects overlapping declared
input/output spans. The AOT bridge owns copies of input documents and uses
opaque sessions and caller-provided byte buffers; those buffers must be valid
for their supplied capacity.

## Pipeline Stage Semantics

Documents are supplied with unique ASCII `source_id` metadata (`[A-Za-z0-9._-]`,
length `1..64`) and raw byte spans. Invalid or duplicate source IDs fail upfront
(`ET_DATA4_ERR_INVALID_SOURCE_ID`, `ET_DATA4_ERR_DUPLICATE_SOURCE_ID`). Empty
corpora (`doc_count == 0`) succeed with zeroed counts and a verifiable report.

Documents are evaluated strictly in input order. Rejected documents never enter
the exact-deduplication or LSH near-deduplication indices, so a rejected document
cannot suppress a later passing document.

1. **Strict UTF-8 validation (`rejected_utf8`)**: RFC 3629 byte decoding rejecting
   overlong 2/3/4-byte encodings (`0xC0..0xC1`, `0xE0 0x80..0x9F`, `0xF0 0x80..0x8F`),
   UTF-16 surrogates (`U+D800..U+DFFF`), codepoints above `U+10FFFF`, stray
   continuations, and truncated sequences. Counts total codepoints, printable
   codepoints, and alphanumeric codepoints deterministically without libc locale
   dependence:
   - Printable: `\t`, `\n`, `\r`, `0x20..0x7E`, and `cp >= 0xA0` excluding
     noncharacters (`U+FDD0..U+FDEF`, `U+xxFFFE`, `U+xxFFFF`).
   - Alphanumeric: ASCII `[A-Za-z0-9]` plus deterministic Latin-1/Extended, Greek,
     Cyrillic, Kana, CJK Unified Ideographs, and Hangul Syllable ranges.
2. **Length bounds (`rejected_length`)**: Inclusive bounds on both raw byte length
   (`[min_bytes, max_bytes]`) and decoded Unicode scalar count
   (`[min_codepoints, max_codepoints]`).
3. **Quality ratios (`rejected_quality`)**: Rejects when
   `printable_count / codepoint_count < min_printable_ratio` or
   `alnum_count / codepoint_count < min_alnum_ratio` (with `0.0` for zero codepoints).
4. **Repetition ratios (`rejected_repetition`)**:
   - **Duplicate-line ratio**: POSIX `\n`-delimited lines (a single trailing `\n`
     does not create a phantom empty line); `(total_lines - unique_lines) / total_lines`.
   - **Repeated n-gram ratio**: sliding byte n-grams of order `rep_ngram_size`
     (`1..64`); `(total_windows - unique_windows) / total_windows`.
   Rejects if either exceeds `max_dup_line_ratio` or `max_repeated_ngram_ratio`.
5. **Exact deduplication (`duplicate_exact`)**: Open-addressed hash table keyed by
   canonical FIPS 180-4 SHA-256 over unmodified raw bytes, confirmed by exact byte
   length and `memcmp`. First-seen kept document is retained as canonical.
6. **Near-deduplication (`duplicate_near`)**: Deterministic seeded MinHash + LSH
   banding over canonical sorted unique byte `dedup_ngram_size`-grams:
   - Base 64-bit shingle hash `h0`: FNV-1a 64-bit followed by SplitMix64 mix.
   - `K` permutations (`1..256`) generated from `minhash_seed` as bijective affine
     maps `(a_k * h0 + b_k) mod 2^64` (odd `a_k`) followed by SplitMix64 mix.
   - `B` LSH bands (`1 <= B <= K`, `K % B == 0`, `R = K / B` rows per band) with
     exact `R`-word slice comparison on bucket collisions.
   - All distinct LSH candidates across bands are sorted ascending by original
     document ordinal and verified with **exact set Jaccard** (`|A ∩ B| / |A ∪ B|`)
     via linear two-pointer merge over sorted shingle sets. Because every candidate
     undergoes exact Jaccard verification, LSH hash collisions never cause
     false-positive drops. The earliest kept document meeting
     `jaccard_num / jaccard_den >= near_dup_jaccard_threshold` is recorded with
     its canonical `source_id` and exact `jaccard_num` / `jaccard_den`.

## Canonical Provenance Report Format

`et_data4_report_format` emits a versioned, non-executable, LF-terminated ASCII TSV
report verified by `et_data4_report_verify`:

- Fixed header order: `format\teshkol-data4-corpus-pipeline-report`,
  `version\t1\t0`, all configuration fields (floating-point thresholds encoded as
  exact 16-char lowercase IEEE-754 binary64 hex), and aggregate document/byte counts.
- One `document` record per input document in ordinal order `0 .. input-documents - 1`:
  `document\t<ordinal>\t<source_id>\t<byte_count>\t<codepoint_count>\t<sha256_hex>\t<disposition>\t<matched_source_id_or_empty>\t<jaccard_num>\t<jaccard_den>`
- Trailing checksum records:
  - `checksum-algorithm\tsha256`
  - `checksum\t<64 lowercase hex>` covering all bytes preceding `checksum\t`.

`et_data4_report_verify` rejects non-ASCII/CRLF/NUL bytes, wrong format/version
(`ET_DATA4_ERR_VERSION`), tampered checksums (`ET_DATA4_ERR_CHECKSUM`), and
resealed semantic mismatches (count/byte drift, duplicate source IDs, non-kept or
forward canonical references, or below-threshold Jaccard ratios) with
`ET_DATA4_ERR_FORMAT`. Verification checks the report's internal consistency.
It cannot independently prove UTF-8, quality, repetition, or near-dedup
decisions without the original raw documents. The checksum detects accidental
change, not adversarial re-signing or a swap with another valid report.

## Measured Validation Results

On `b847a898`, all three same-aggregate Eshkol AOT gates passed serially in the
pinned offline `eshkol-checked-promotion-llvm21:20260922` container
(`--network none --memory=6g`, Ubuntu 22.04 / LLVM 21.1.8 / `clang-21` /
`clang++-21`, read-only prebuilt Eshkol `fe9dfd52` with `eshkol-run` SHA-256
`55a552fbf25a2c26daf2f951ad4ff0a9259228ba41f88bed70083849444683b2`):

- `bash scripts/test-data4-q-t2n-e2e.sh`: PASS (40/40 `SHA256SUMS` verified).
  - Compiled AOT ELF (`build/data4-q-t2n-e2e`) SHA-256:
    `4636fc3975065085f508f15f4b51c784e24ad9022dc6e997a74aaa3aa36e8687`.
  - Filtered 9 raw documents (514 bytes) to 3 kept documents (`doc.alpha`,
    `doc.beta`, `doc.gamma`; 219 bytes; 1 UTF-8, 1 length, 1 quality,
    1 repetition, 1 exact duplicate, 1 near duplicate `71/79`), trained
    `vocab=272` (`merges=16`), and published `shards=10` (`tokens=156`,
    `shard-token-limit=16`, `quality-report-bytes=1781`,
    `quality-report-sha256=ed848d468529b202b742abe8e434604c87ea1736a83d74b6a18f9ac5eb1dc8f4`).
  - Two fresh processes (`first/` == `second/`) produced byte-identical outputs:
    - `trained.etbpe` file SHA-256: `4ca3dfde2d771ac865b38399debac875884579db40567dfdf3a26fc858121d6e` (internal `etbpe_sha256`: `dc487ae7a36f4615ae20d6202e238808d563cddbc083a6ba0de14a6b5ae0a84c`)
    - `tokenizer.tsv` SHA-256: `1b7ef3a9f7f16862071ace0b26a7cc907f1c58024fe5e2b8916c7c4471255ea5` (fingerprint `sha256:eshkol-bpe-tokenizer-v1:0360eb25281cdf7a2ef8bb8d67c5d9d36fc50495a84c9d03d777e034e76a8e6f`)
    - `manifest.etm` SHA-256: `f9b401408f12e19d537cd7455750df60ca612b45bf34f125300fdb82051acdce`
    - `data4-quality-receipt.tsv` SHA-256: `846aea778087e727e795198403230052e56708c34331eb1b7a362b15868d27b5`
  - Passed fresh-process `verify`, independent Python receipt check,
    `swap+tamper+fingerprint+etbpe` negative controls, corrupt shard/manifest
    detection, and preexisting directory/file/symlink zero-clobber checks.
- `bash scripts/test-data4-quality-t2-d1.sh`: PASS (16/16 `SHA256SUMS` verified;
  compiled ELF `build/quality-corpus` SHA-256
  `852b60660f9d17fb72f8bdd9e57d710640c1ef2c5d2b0f976b91ab6d030cee78`; `mixed`
  `manifest.etm` `14d52210c3cd2a380a47cf2e8e1ff281bdaabd28045f478cd21118d01e91967b`;
  `reordered` `manifest.etm`
  `9bd504e9f1f6eac87dd96c8acce5ba3204f54ed14e5d67f8b4434aad30a585bb`).
- `bash scripts/test-t2-native-corpus.sh`: PASS (22/22 `SHA256SUMS` verified;
  compiled ELF `build/witness` SHA-256
  `48a03fef11900ed888475d41f28517fbf73f3e47d45fdb649c4120a9f21f66fc`;
  two-process byte-identical `manifest.etm`
  `3d7025228c91360f1bcdcc6ddfea314c3cb7c978b1727e2a5c7addb0e2f15e4b` and
  `tokenizer.tsv`
  `60eeff27850223ded7d57f130605994f23f800f0df7aead4e4137e7c3f8c958f`).
- Host static checks: `make test-python-isolation` (5/5 PASS),
  `bash scripts/check-ci-topology.sh` (PASS, 23 shared suites, 38 commands),
  `bash -n scripts/test-data4-q-t2n-e2e.sh` (PASS).
- This is local pinned-container verification evidence, not hosted CI
  acceptance.

The earlier development-only DATA4-Q -> T2/D1 witness passed in the pinned
`eshkol-r0-debug:20260928` Ubuntu 22.04 / LLVM 21.1.8 environment with the
`fe9dfd52` toolchain. The quality run kept `alpha`, `bravo`, `charlie` in
ordinal order, rejected invalid UTF-8, low quality and an exact duplicate,
and yielded the expected 20 T2 token IDs. D1 validated and T2 read back all
20 IDs in order. A duplicate source ID failed before a D1 target appeared.
The retained local receipt is
`/home/gabe/.cache/eshkol-data4-q-t2-d1-witness-20261125-r5/SHA256SUMS`
(8/8 hashes verified). Independent source-and-test delta review found no
blocker. This is local integration evidence, not hosted acceptance.

Historical `60093c6e` evidence was recorded offline in
`eshkol-r0-debug:20260928` (`clang-21`, `clang++-21`, pinned Eshkol toolchain
`/tc`). Current extracted-tree validation is tracked separately:

On current-main extraction `fe4c0aa60`/tree `c0d6d9d4`,
`scripts/test-data4-pipeline.sh` passed in the pinned offline Ubuntu 22.04,
LLVM 21.1.8 container with the verified `fe9dfd52` Eshkol compiler. The gate
passed deterministic normal and sanitized archives, C++17 linkage, normal and
ASan/UBSan/LSan native parity, 3/3 independent Python oracle checks, and two
fresh byte-identical Eshkol AOT ELFs with matching output. The normal and
sanitized archive SHA-256 values were `8e840fa5ef93d1d6` and
`7a7e9355074eafe3` (prefixes); the AOT ELF SHA-256 was
`7685b2bfd974aa2db44310c5f6c822936b4110b54a2d595b678594772b5411f9`.
This is local candidate evidence, not hosted CI or integration acceptance.

- `scripts/build-data4-pipeline.sh` (normal): deterministic archive SHA-256
  `283b70ffe455b72720a948dc32178fac6692c4a1f197a0be4899262b6f63bcd6`, 26/26 exact
  symbols, C++17 header check PASS.
- `scripts/build-data4-pipeline.sh` (sanitize): deterministic archive SHA-256
  `5dac328ad428f03f450b89ef8b521f9732f6352b5e5f6a6c5a79dfb0b470b2a8`, symbol audit PASS.
- `tests/data4/header_pipeline_cpp.cpp`: C++17 static layout/signature assertions
  and runtime linkage PASS.
- `tests/data4/test_data4_pipeline_native.c`: normal (`-O2`) and ASan/UBSan/LSan
  (`detect_leaks=1:halt_on_error=1`) runs produced byte-identical stdout,
  `report.tsv` (1981 bytes), and `minhash.txt` (`input=10 kept=3 utf8=1 len=1
  qual=1 rep=2 exact=1 near=1 near_j=111/113`).
- `tests/data4/test_data4_pipeline_oracle.py`: 3/3 tests PASS (byte-exact report
  parity, bit-exact 64-permutation MinHash parity, tampered and resealed invalid
  report rejection).
- `tests/data4/test_data4_pipeline_aot.esk`: compiled twice from fresh directories
  with `--strict-types --optimize 0 --no-stdlib`; byte-identical ELFs and stdout:
  - `DATA4 AOT CORPUS input=9 kept=2 utf8=1 length=2 quality=1 repetition=1 exact=1 near=1 jaccard=111/113 PASS`
  - `DATA4 AOT REPORT bytes=1857 sha256=dc2dd6feade38c52f0b62fc306f4c3653efc4ceb140af7640fd57d1854ae0b4c tamper=REJECTED PASS`
  - Compiled ELF SHA-256: `59285ff1ac97d080570604eeea1c46b67f012efa77738e191da32456c3e0d3e1`
- `python3 -m unittest tests/q0/test_python_isolation.py`: 5/5 PASS.
- `bash scripts/check-ci-topology.sh`: PASS (23 shared suites, 38 commands).

## Measured Limitations

- CPU-only in-memory corpus preparation; streaming/external-sort sharding over
  multi-terabyte corpora is outside this slice.
- MinHash/LSH recall depends on the configured `(minhash_num_perms, minhash_bands)`
  S-curve; false negatives remain possible when `bands < num_perms` for pairs near
  the threshold, while false positives are strictly eliminated by exact Jaccard
  verification.
