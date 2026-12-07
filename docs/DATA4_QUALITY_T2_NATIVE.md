# DATA4-Q + T2-N + D1 Native Pipeline Witness

## Overview

`tests/data4/test_data4_quality_t2_native.c` is a standalone pure-C11 end-to-end
witness that composes the accepted native DATA4-Q quality/deduplication
pipeline, the native T2-N byte-level BPE trainer/serializer, and canonical D1
v1.0 checksummed multi-shard corpus publication and exact read-back verification
with zero Eshkol AOT build dependency and zero Python runtime dependency.

## Exact Native APIs Exercised

1. **DATA4-Q (`include/eshkol_transformer/data4_pipeline_abi.h`, `native/data4_pipeline.c`)**:
   - `et_data4_config_default`, `et_data4_pipeline_run`
   - `et_data4_disposition_name`, `et_data4_validate_utf8`, `et_data4_sha256`
   - `et_data4_compute_minhash`, `et_data4_exact_jaccard`
   - `et_data4_report_format`, `et_data4_report_verify`
2. **T2-N (`include/eshkol_transformer/t2_bpe_trainer_abi.h`, `native/t2_bpe_trainer.c`)**:
   - `et_t2_bpe_train`, `et_t2_bpe_destroy`
   - `et_t2_bpe_get_info`, `et_t2_bpe_get_merge`, `et_t2_bpe_token_bytes`
   - `et_t2_bpe_serialize`, `et_t2_bpe_deserialize`
   - `et_t2_bpe_save_file`, `et_t2_bpe_load_file`
   - `et_t2_bpe_encode`, `et_t2_bpe_encode_ex`, `et_t2_bpe_decode`
3. **D1 Publication & Exact Shard Read-Back (`native/data_io.c`, `native/d2_native.h`, `native/d2_native.c`, `native/i64_tensor.c`, `native/kernel_abi.c`)**:
   - `et_d1_checked_write_new_v1` for exclusive-create (`O_WRONLY | O_CREAT | O_EXCL`, `0600`) publication of `quality_report.tsv`, canonical `ESHKTSH1` v1.0 shard temporaries, and `ESHKTCM1` v1.0 `manifest.etm.tmp` under `.d1-writer-lock` with manifest-last rename.
   - `et_d2_exact_read_v1` for exact byte-offset read-back of `manifest.etm` and every `shard-%016llu.ets` during D1 validation.

## Composed Pipeline Contract & Measured Counts

- **Input raw corpus (`10` documents)**:
  - `kept = 3` (exact ordinals `5, 8, 9`, `650` UTF-8 bytes, including multi-byte accented Latin and Japanese CJK sequences)
  - `rejected_utf8 = 1` (ordinal `0`: UTF-16 surrogate bytes `0xED 0xA0 0x80`)
  - `rejected_length = 1` (ordinal `1`: below `min_bytes = 24`)
  - `rejected_quality = 2` (ordinal `2`: zero alnum ratio; ordinal `4`: 32 leading control bytes whose prose body matches ordinal `5`, verifying rejected documents never enter the dedup index)
  - `rejected_repetition = 1` (ordinal `3`: 6 identical lines exceeding `max_dup_line_ratio = 0.30`)
  - `duplicate_exact = 1` (ordinal `6` matched to canonical ordinal `5`, `doc-alpha`)
  - `duplicate_near = 1` (ordinal `7` matched to canonical ordinal `5`, `doc-alpha`, caught by 64-perm/16-band MinHash LSH and confirmed by exact 5-gram Jaccard `181/199 >= 0.75`)
- **DATA4-Q report**: formatted canonically (`1975` bytes), round-trip verified via `et_data4_report_verify`, and checked for format (`ET_DATA4_ERR_FORMAT`) and checksum (`ET_DATA4_ERR_CHECKSUM`) tamper rejection.
- **T2-N tokenizer**: trained strictly on the `3` kept documents (`target_vocab_size = 288`, `min_frequency = 2`, `BOS | EOS`), learning `30` merges (`vocab_size = 288`, `bos = 286`, `eos = 287`, `436`-byte `ETBPE100` v1.0 artifact). Serialized, saved atomically, reloaded from memory and disk, cross-checked with `et_data4_sha256`, and verified for exact lossless decode on raw kept documents (`428` tokens), BOS/EOS-framed kept documents (`434` tokens), and all `256` single-byte values (`0x00..0xFF`).
- **D1 corpus publication**: flat `434`-token framed `i64-le` stream partitioned at `shard_limit = 64` into `7` canonical `ESHKTSH1` shards (`6 x 64 + 50`) and `1` `ESHKTCM1` manifest bound to tokenizer fingerprint `sha256:eshkol-etbpe100-v1:<sha256>`. Read back via `et_d2_exact_read_v1`, validated, and decoded via `et_t2_bpe_decode` back to the exact `650` kept UTF-8 bytes.

## Determinism, Tamper, and Edge-Case Checks

- **Determinism**: two independent end-to-end runs inside the witness (`run-a`, `run-b`) and three independent runner invocations (`normal`, `repeat`, `asan+ubsan+lsan`) produce byte-identical stdout, empty stderr, and byte-identical `quality_report.tsv`, `tokenizer.etbpe`, `corpus/manifest.etm`, and all `7` `corpus/shard-*.ets` files.
- **Preexisting-target and lock rejection**: re-publishing to an existing D1 directory, a directory containing `manifest.etm.tmp`, or a directory containing `.d1-writer-lock` fails closed without modifying existing files or publishing new artifacts.
- **Tamper rejection**:
  - DATA4-Q report format corruption (`ET_DATA4_ERR_FORMAT`) and checksum tamper (`ET_DATA4_ERR_CHECKSUM`).
  - `ETBPE100` payload bit-flip (`ET_T2_BPE_ERR_CHECKSUM`), truncation (`ET_T2_BPE_ERR_FORMAT`), bad magic (`ET_T2_BPE_ERR_MAGIC`), version bump (`ET_T2_BPE_ERR_VERSION`), and symlink load/save (`ET_T2_BPE_ERR_IO`).
  - D1 shard payload bit-flip (`D1_ERR_CHECKSUM`), manifest trailer bit-flip (`D1_ERR_CHECKSUM`), manifest record shard-digest mismatch (`D1_ERR_CHECKSUM`), tokenizer fingerprint mismatch against expected `ETBPE100` digest and between manifest and shard (`D1_ERR_FINGERPRINT`), truncated shard and trailing-byte shard (`D1_ERR_FORMAT`), manifest version bump (`D1_ERR_VERSION`), and out-of-range token ID (`D1_ERR_TOKEN_RANGE`).
- **Fail-closed edge cases**: empty corpus (`0` inputs) and all-rejected corpus (`4` inputs, `0` kept) fail closed cleanly without publishing tokenizer or D1 corpus artifacts and without leaking memory under ASan+UBSan+LSan.

## Verification Command

```bash
bash scripts/test-data4-quality-t2-native.sh
```

The runner compiles optimized (`-O2 -ffp-contract=off -fno-lto`) and sanitized
(`-O1 -g -fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1`)
binaries with `CC` (defaulting to `clang-21`, falling back to `clang`/`cc`),
requires no `rg`, `docker`, Python, or Eshkol runtime, cleans up all scratch
files on `EXIT`, and emits `DATA4Q-T2N-NATIVE-PASS: ...`.

## Bounded Scope and Limitations

- This slice is a standalone native C11 composition witness and does not modify
  existing production `native/*` files, CI workflows, `Makefile`, or installed
  `cli3` dispatch surfaces.
- Installed `cli3` Eshkol integration and D1 Eshkol-layer writer/validator
  parity remain separate workstreams (covered by `scripts/test-data4-quality-t2-d1.sh`
  and `scripts/test-t2-native-corpus.sh`).
- D1 publication uses manifest-last rename after `et_d1_checked_write_new_v1`
  (`close(2)` without directory `fsync`), matching `docs/TOKEN_SHARD_FORMAT.md`
  v1.0; it makes no power-loss durability claim beyond `et_t2_bpe_save_file`.
