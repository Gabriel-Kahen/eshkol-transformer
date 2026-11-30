# IO5 mixed-precision and quantized weight interchange 1.0

This IO5 extension provides bounded, non-executable weight interchange between
canonical [C1 1.0](CHECKPOINT_FORMAT.md) CPU dense contiguous F32 checkpoints
and lossy narrow/quantized wire formats:

- **Safetensors** `F16` and `BF16` (2 bytes/element, 2:1 payload ratio vs F32),
  with the `eshkol-m3-v1` and `eshkol-decoder-v1` mappings, tagged
  `eshkol-mod5-v1` interchange, or unmapped C1 state.
- **GGUF v3** `F16` (GGML type `1`) and `Q8_0` (GGML type `8`, 34 bytes per 32
  elements), with an explicit non-padding policy for 1D norms/biases and
  tensors whose innermost GGML row dimension (`ne[0]` / C1 `shape[-1]`) is not
  divisible by 32.

All hot numerical conversions run in reviewed native C11
(`native/io5_quant_codec.c`, ABI header `include/eshkol_transformer/io5_quant_abi.h`)
compiled into deterministic `libeshkol_transformer_io5_quant.a` and
`libeshkol_transformer_io5_quant.so`. The Python interchange tool
(`tools/io5/quantized_interchange.py`) loads the native shared library directly
and fails closed if it is absent; there is no silent pure-Python fallback.

## Native C11 codec ABI (`io5_quant_abi.h`)

The native codec is C11 and C++17 compatible (`extern "C"`), performs zero heap
allocations (verified with symbol audit and `--wrap=malloc/calloc/realloc/free`),
operates on little-endian byte buffers with zero misaligned-pointer UB, and
validates every element/block before writing any destination bytes.

- **`f32 <-> f16`** (`et_io5_encode_f16`, `et_io5_decode_f16`, scalar bit helpers):
  IEEE-754 binary16 round-to-nearest-even (RNE). Preserves signed zero and
  subnormals. Rejects all non-finite
  `f32` inputs, all finite `f32` inputs with `|x| > 65504.0` (`0x477fe000`), and
  all 2,048 non-finite `f16` bit patterns on decode.
- **`f32 <-> bf16`** (`et_io5_encode_bf16`, `et_io5_decode_bf16`, scalar bit helpers):
  IEEE-754 bfloat16 RNE. Rejects all non-finite `f32`
  inputs, finite inputs whose rounded encoding is bfloat16 infinity
  (`|bits| >= 0x7f7f8000`), and all 256 non-finite `bf16` bit patterns on decode.
- **GGML `Q8_0`** (`et_io5_quantize_q8_0`, `et_io5_dequantize_q8_0`,
  `et_io5_q8_0_byte_size`):
  - Block geometry: `ET_IO5_QK8_0 = 32`, `ET_IO5_Q8_0_BLOCK_BYTES = 34`
    (2-byte little-endian IEEE-754 `f16` scale `d` + 32 signed `int8_t` quants
    `qs[32]`).
  - Quantization: `d = f16_rne(max(|x|) / 127.0)`. Zero blocks emit `d = 0x0000`
    and `qs[0..31] = 0`. Blocks with `max(|x|) / 127.0 > 65504.0` reject with
    `ET_IO5_QUANT_ERR_OVERFLOW`. Non-zero finite scales compute
    `q = clamp(rne(x / f16_to_f32(d)), -127, 127)`.
    Exact F16 midpoint and integer-quant thresholds make the wire result
    independent of the caller's floating-point rounding mode.
  - Dequantization: validates every block's `f16` scale is finite before writing
    outputs, then computes `x_hat = f16_to_f32(d) * (float)qs[i]`.
  - Rejects `element_count == 0`, non-multiple-of-32 `element_count`, mismatched
    byte lengths, `NULL` buffers, and aliased/overlapping buffers.
- **Finite F32 validator** (`et_io5_validate_f32_finite`): rejects NaN/Inf in
  `F32` fallback tensors retained in `Q8_0` GGUF files.

## Explicit lossy-dtype policy and wire metadata

Lossy storage formats (`F16`, `BF16`, `Q8_0`) **never** claim lossless C1 byte
equality. Lossless IO5 checksum keys (`eshkol.io5.c1-sha256`,
`eshkol.io5.c1_sha256`, `eshkol.io5.version`, `eshkol.io5.gguf_version`) are
explicitly forbidden in quantized/mixed-precision artifacts.

### Safetensors (`F16` / `BF16`)

| Metadata key | Value |
|---|---|
| `eshkol.io5.quant_version` | `1.0` |
| `eshkol.io5.storage_dtype` | `F16` or `BF16` |
| `eshkol.io5.lossy` | `true` |
| `eshkol.io5.source_c1_sha256` | Lowercase hex SHA-256 of the source canonical F32 C1 file (provenance only) |
| `eshkol.io5.payload_sha256` | Lowercase hex SHA-256 over domain-separated length-framed `eshkol.io5.manifest` and per-tensor `(name, dtype, shape, payload)` entries in manifest order |
| `eshkol.io5.manifest` | JSON object with `provider`, `entries`, `aliases` |
| `eshkol.io5.mapping_version`, `eshkol.io5.profile`, `eshkol.io5.scheme` | Present together when mapped with a profile |

### Tagged MOD5 safetensors

Select `--profile eshkol-mod5-v1` on export. Import uses the embedded profile
and scheme and checks any explicit selection against them. The [lossless model
mapping](IO5_MODEL_MAPPING.md#profiles-and-names) supplies the complete
canonical roster and its rank and positive-extent rules. Every entry uses the
selected narrow dtype. The manifest retains the provider and either the
head/embedding tie or untied entries, including untied entries with equal
bytes. The C1 output restores finite CPU F32 weights and the manifest's
parameter paths, shapes and aliases. Architecture-specific dimension checks
remain the loader's responsibility.

For this profile, start with the existing 32-byte framed payload SHA-256.
The MOD5 `eshkol.io5.payload_sha256` hashes the concatenation of
`eshkol.io5.quant.safetensors.mod5.v1` plus one NUL byte, the compact JSON array
`[profile,scheme,source_c1_sha256]` encoded as ASCII, and those 32 digest bytes.
The source checksum records provenance. Decoding verifies the stored identity
and narrow payload against this digest.

Both `huggingface` and `gguf` naming schemes are available for this safetensors
route. Tagged MOD5 quantized GGUF and external MOD5 safetensors routes fail
closed; untagged external GGUF v3 import admits `--profile eshkol-mod5-v1` with
explicit `--scheme` and `--provider` (see
[External untagged Q8_0 GGUF v3 MOD5-C evaluation](#external-untagged-q8_0-gguf-v3-mod5-c-evaluation)).

### GGUF v3 (`F16` / `Q8_0`)

- Little-endian GGUF v3, `general.architecture = "eshkol"`,
  `general.alignment = UINT32(32)`, contiguous 32-byte aligned tensor offsets,
  zero prefix/inter-tensor/final padding, reversed GGML dimension order.
- `general.file_type = UINT32(1)` (`MOSTLY_F16`) for `F16` exports;
  `general.file_type = UINT32(7)` (`MOSTLY_Q8_0`) and
  `general.quantization_version = UINT32(2)` for `Q8_0` exports.
- **Explicit GGML `Q8_0` tensor selection policy (zero silent padding)**:
  - 1D tensors (norms and biases) stay in the explicit `--q8-fallback` dtype
    (`F32` default, or `F16`).
  - Rank 2–4 tensors whose innermost row dimension (`ne[0]` in GGML order,
    matching C1 `shape[-1]`) is divisible by 32 are quantized to `Q8_0`
    (type `8`), ensuring GGML row-aligned blocks (`nb[1] = (ne[0] / 32) * 34`)
    never cross row boundaries.
  - Rank 2–4 tensors whose innermost dimension (`ne[0]` / `shape[-1]`) is not
    divisible by 32 — even when total `prod(shape)` is divisible by 32, e.g.,
    `(32, 16)` or `(32, 48)` — stay in `--q8-fallback` (`F32` or `F16`) and are
    never silently padded.
  - `eshkol.io5.tensor_dtypes` records the exact wire dtype (`F32`, `F16`, or
    `Q8_0`) of every tensor; import verifies every wire descriptor against both
    `eshkol.io5.tensor_dtypes` and the declared policy, and rejects any GGUF
    `Q8_0` tensor (IO5 or external) whose `ne[0] % 32 != 0`.

## Rejection rules

Import and export fail closed (CLI exit code `2`) on:

- Missing native C11 shared library, missing required ABI symbols, or ABI
  version mismatch.
- Truncated or oversize `Q8_0` blocks, non-multiple-of-32 `Q8_0` innermost
  dimensions (`ne[0]` / `shape[-1]`) or element counts, and non-finite (`±Inf`,
  `qNaN`, `sNaN`) `f16` block scales.
- Non-finite `F32`/`F16`/`BF16` values, `F16` overflow (`|x| > 65504.0`), `BF16`
  infinity-rounding overflow, and `Q8_0` scale overflow (`|x| > 8319008.0`).
- Unsupported GGUF tensor types (anything outside `0=F32`, `1=F16`, `8=Q8_0`),
  unsupported safetensors dtypes (anything outside `F16`, `BF16`), non-32
  alignment, unaligned tensor offsets, nonzero padding, trailing bytes, and
  `split.*` metadata.
- Payload SHA-256 mismatch, `eshkol.io5.lossy != "true"`, injected lossless F32
  IO5 keys, invalid/incomplete profile rosters, and mismatched aliased tensors.

## Commands and validation

```sh
bash scripts/build-io5-quant.sh
bash scripts/test-io5-quant.sh

python3 tools/io5/quantized_interchange.py c1-to-safetensors model.c1 model_bf16.safetensors \
  --dtype BF16 --profile eshkol-decoder-v1
python3 tools/io5/quantized_interchange.py safetensors-to-c1 model_bf16.safetensors restored.c1
python3 tools/io5/quantized_interchange.py c1-to-gguf model.c1 model_q8.gguf \
  --dtype Q8_0 --q8-fallback F32 --profile eshkol-decoder-v1
python3 tools/io5/quantized_interchange.py gguf-to-c1 model_q8.gguf restored_q8.c1

python3 tools/io5/quantized_interchange.py c1-to-safetensors mod5.c1 mod5_f16.safetensors \
  --dtype F16 --profile eshkol-mod5-v1
python3 tools/io5/quantized_interchange.py safetensors-to-c1 mod5_f16.safetensors restored_mod5.c1 \
  --profile eshkol-mod5-v1
python3 tools/io5/quantized_interchange.py gguf-to-c1 external_mod5_q8.gguf restored_mod5_q8.c1 \
  --external --profile eshkol-mod5-v1 --scheme gguf --provider i2-dense-cpu-f32-v1 \
  --tie-head-to-embedding
bash scripts/test-io5-external-q8-mod5.sh
```

## Focused validation evidence

The stacked candidate was tested locally with Clang 22.1.8 and a separate
Ubuntu 22.04 LLVM 21.1.8 container for the native and GGML checks:

- `CC=clang CXX=clang++ bash scripts/test-io5-quant.sh`: deterministic static
  and shared library rebuilds, export/import symbol audit, C++17 header/linkage,
  allocation-guarded C11 numerical tests, ASan/UBSan/LSan, and eight Python
  interchange groups passed. The static and shared library SHA-256 values were
  `df68378a7a040bc01a56866b684e6f2d702c0fd36610c128a8e7b85fbbbe5f7f`
  and `ee06b71662f5e6efbfe248a6030568784b0019353d84f7cc12e86f2c9db59153`
  for the final Clang 22 tree. The LLVM 21 archive/shared hashes were
  `7e1fcfe52fcf4affc9b1c7562fd56e7321c14004b9c759d4586c1366c0b254bc`
  and `771ab9265bf2cc5cb56822e59876561e61077ffee52f437ce201fd5567cae90f`.
- `scripts/test-io5-q8-ggml-decoder.sh` passed against the source-pinned GGML
  decoder: all 192 F32 output bits across six raw Q8_0 blocks agreed. The
  witness checks native GGUF type, shape and 204 payload bytes. It does not
  claim encoder bit identity.
- `IO5_GGUF_REFERENCE_PYTHON=... IO5_GGUF_NATIVE_PREFIX=...
  IO5_GGML_SOURCE_ARCHIVE=... bash scripts/test-io5-gguf.sh` passed all 42
  IO5 and five Python-isolation groups
  with pinned `gguf==0.19.0`, `numpy==2.5.4`, `safetensors==0.6.2`, and the
  selected GGML native reader/writer. These checks include the existing
  lossless IO5 regression suite.
- The tests cover the merged M3 and decoder mappings, a bare state, framed
  payload checksums, reshape/manifest/byte corruption, invalid scale and
  geometry, explicit Q8_0 fallback, unavailable native library, and an
  MOD5 profile requests that fail closed despite the separate lossless mapping.

Measured examples from deterministic finite C1 fixtures with the default F32
Q8_0 fallback:

| State | Format / dtype | C1 bytes | Wire bytes | Max absolute error |
|---|---|---:|---:|---:|
| M3 | safetensors F16 | 10,941 | 8,088 | 4.874e-4 |
| M3 | safetensors BF16 | 10,941 | 8,104 | 3.862e-3 |
| M3 | GGUF F16 | 10,941 | 8,000 | 4.874e-4 |
| M3 | GGUF Q8_0 (all tensors fall back to F32) | 10,941 | 12,448 | 0 |
| decoder, two layers | safetensors F16 | 85,548 | 46,544 | 4.883e-4 |
| decoder, two layers | safetensors BF16 | 85,548 | 46,568 | 3.906e-3 |
| decoder, two layers | GGUF F16 | 85,548 | 45,888 | 4.883e-4 |
| decoder, two layers | GGUF Q8_0 | 85,548 | 27,136 | 7.389e-3 |

## Opt-in external M3 model evaluation

`make test-io5-live-quantized` also builds untagged GGUF v3 F16 and
Hugging Face safetensors BF16 fixtures from the seed-1729 M3 snapshot.
The fixtures use independently rounded payloads and the fixed
`eshkol-m3-v1` tensor roster. Each import supplies `--external`,
`--profile eshkol-m3-v1`, `--provider i2-dense-cpu-f32-v1`,
`--tie-head-to-embedding`, and the format's explicit `--scheme`.

The fixed CPU M3 bridge loads the restored F32 C1 checkpoints and runs
the same forward pass over `(3, 197)`. Each fixture must produce 512 finite
logits within the absolute drift limits in the table below. The imported
checkpoint and post-forward snapshot must match an independently built
C1 file byte for byte, including the head and token-embedding tie. Omitted
profiles, omitted providers, and unequal tied tensors fail before the
import creates or replaces a destination. These external checks qualify
GGUF F16 and safetensors BF16 for the fixed M3 profile.

## Opt-in M3 model evaluation

Run `make test-io5-live-quantized` with the pinned Eshkol toolchain.
The tagged safetensors check saves a finite, seed-1729 M3 model through
the Eshkol C1 writer, then uses the IO5 CLI to export and import mapped
Hugging Face safetensors in F16
and BF16. It loads each restored C1 checkpoint into a fresh seed-0 M3 model
through the C1 reader and P1 module loader. The Eshkol M3 forward schedule
evaluates the same `[1,2]` input `(3, 197)` in each model and returns all 512
CPU F32 logits. The test measures finite, nonzero changes in weights and
logits from the original F32 evaluation. An independent standard-library
reference checks every mapped wire tensor's offsets, shape and narrowed
values against the source C1 tensors, then widens the wire payload and
compares every restored F32 weight bit. Both dtypes use 4,416 wire payload
bytes, half the F32 payload size. On Ubuntu 22.04 with LLVM and Clang 21.1.8,
the gate measured these fixture-specific maximum absolute deltas.

| Wire dtype | Weight delta | Logit delta | Test limits (weight, logit) |
|---|---:|---:|---:|
| F16 | 7.626e-6 | 2.932e-5 | 8.00e-6, 5.00e-5 |
| BF16 | 6.096e-5 | 2.450e-4 | 6.25e-5, 4.00e-4 |

The post-evaluation model snapshot must reserialize to the input C1 bytes,
including the tied head and token embedding. A flipped safetensors payload
byte fails import before creating or replacing a destination. Independently,
a stale C1 payload checksum, a validly checksummed C1 file without the tie,
and a validly checksummed C1 file with a wrong shape and unchanged element
count fail the live load before logits or a model-state readback are published.

### GGUF F16 evaluation

The same target exercises mapped little-endian GGUF v3 with the
`eshkol-m3-v1` profile and GGUF names. An independent wire builder checks
the F16 type, reversed dimension order, 32-byte alignment and padding, and
all 4,416 tensor payload bytes against the original F32 state rounded to F16.
An independent F16 widening step checks the full restored C1 bytes before
the C1 loader evaluates all 512 CPU F32 logits and saves the same tied state.
On pinned Ubuntu 22.04 the 8,000-byte GGUF file reproduced the safetensors
F16 route's restored C1 bytes. Maximum weight and logit deltas were
`7.626e-6` and `2.932e-5`, within the test limits of `8.0e-6` and `5.0e-5`.
Invalid tensor padding and a corrupted checksummed payload are rejected
before creating or replacing the C1 destination. The fixed M3 roster has
no innermost dimension divisible by 32. Live Q8_0 evaluation requires a
compatible model profile.

## External untagged Q8_0 GGUF v3 MOD5-C evaluation

Run `bash scripts/test-io5-external-q8-mod5.sh` with the pinned Ubuntu 22.04 /
LLVM 21.1.8 Eshkol toolchain (or run the contract and negative suite via
`scripts/test-io5.sh` after building `libeshkol_transformer_io5_quant.so`).
Unlike the fixed M3 roster, the 12-tensor MOD5-C decoder roster includes
`blocks.0.ffn.down.weight` (`blk.0.ffn_down.weight`) with shape `[16, 32]`
(GGML innermost dimension `ne[0] = 32`), occupying 16 `Q8_0` blocks (544 payload
bytes), while the remaining 11 tensors (`ne[0] = 16`) remain in explicit `F32`
or `F16` wire storage with zero silent padding.

External untagged GGUF v3 import uses `tools/io5/quantized_interchange.py
gguf-to-c1` with explicit `--external`, `--profile eshkol-mod5-v1`,
`--scheme gguf`, `--provider i2-dense-cpu-f32-v1`, and optional
`--tie-head-to-embedding`. Untagged inputs carry standard GGUF v3 metadata
(`general.architecture = "llama"`, `general.alignment = 32`,
`general.file_type = 7`, `general.quantization_version = 2`) and zero
`eshkol.io5.*` keys. Every `Q8_0` block is widened through the native C11
`et_io5_dequantize_q8_0` codec and validated byte-for-byte against an
independent pure-Python GGML `Q8_0` widening oracle (`d * qs[i]`) and
independently assembled canonical C1 container.

The gate builds the pinned MOD5-C AOT executable (`tests/mod5/mod5_e2e_c1_io5.esk`,
ELF SHA-256 `3bd19491679ec87b386486eb47f86e31d631761d4bd1826844c979622a45fb2a`)
and scores each imported F32 C1 checkpoint across **two fresh AOT OS processes**
over the D1 window `(1, 4, 1, 5, 9, 2, 6, 5, 3)`. Both processes must emit
byte-identical `EVAL` loss bits and `logits_f32_sha256` digests, with bounded
nonzero F32 weight, 128-logit (cross-checked via the independent MOD5 oracle
against live AOT loss within `1e-6`), and mean-loss deltas on pinned Ubuntu
22.04 / LLVM 21.1.8:

| Fixture (external untagged GGUF v3) | Wire bytes | Max `|Δweight|` | Max `|Δlogit|` | `|Δloss|` | Test limits (weight, logit, loss) |
|---|---:|---:|---:|---:|---|
| Trained untied (`Q8_0` + `F32`) | 10,848 | 5.924e-4 | 3.432e-4 | 1.686e-5 | 1.0e-3, 1.0e-2, 1.0e-2 |
| Trained tied (`Q8_0` + `F32`) | 10,848 | 5.590e-4 | 1.718e-4 | 3.613e-6 | 1.0e-3, 1.0e-2, 1.0e-2 |
| Trained tied (`Q8_0` + `F16`) | 6,144 | 5.590e-4 | 2.735e-4 | 2.552e-6 | 1.0e-3, 1.0e-2, 1.0e-2 |
| Synthetic untied (`Q8_0` + `F32`) | 10,848 | 2.457e-3 | 2.351e-3 | 4.246e-4 | 4.0e-3, 2.0e-2, 2.0e-2 |
| Synthetic tied (`Q8_0` + `F32`) | 10,848 | 2.457e-3 | 3.572e-3 | 6.445e-4 | 4.0e-3, 2.0e-2, 2.0e-2 |

Pre-publication negative tests verify CLI exit code `2` with no created file,
no leftover `.io5-*` temporaries, and untouched pre-existing destinations under
`--overwrite` for: missing `--profile`, missing `--scheme`, missing/empty
`--provider`, combining `--external` with `--plain-provider`, tagged
`eshkol.io5.*` metadata under `--external`, non-32-divisible `Q8_0` innermost
dimensions (`[16, 16]`, `[32, 16]`, `[16]`), non-finite `f16` block scales
(`±Inf`, `qNaN`, `sNaN`), truncated `Q8_0` blocks, nonzero prefix and `Q8_0`
tensor padding, trailing bytes, non-32 alignment, non-finite `F32` fallback
weights, unsupported GGML types (`Q4_0`), unequal head/embedding tensors under
`--tie-head-to-embedding`, and invalid MOD5 rosters (biases, missing SwiGLU
gate, or `position_embd.weight`).

## Limitations and scope

The live coverage in this list describes the bounded model evaluations above.

- Bounded non-streaming interchange (reuses IO5 64 MiB file / 32 MiB tensor /
  1 MiB metadata limits); peak memory and throughput are unmeasured.
- Only `F16` and `BF16` safetensors and `F32`/`F16`/`Q8_0` GGUF v3 are admitted;
  4-bit/sub-byte GGML quantizers (`Q4_0`, `Q4_K`, etc.), sharded quantized
  indexes, live runtime dequantized matmul kernels, and GPU execution are
  outside this slice.
- The fixed M3 gate loads F32 C1 checkpoints restored from tagged F16/BF16
  safetensors and GGUF F16, plus external GGUF F16 and safetensors BF16.
  The MOD5-C gates cover tagged F16/BF16 safetensors, tagged decoder-profile
  `Q8_0` GGUF, and external untagged `Q8_0` GGUF v3 (`--profile eshkol-mod5-v1`).
  Tagged `eshkol-mod5-v1` quantized GGUF, external `eshkol-mod5-v1` safetensors,
  direct narrow loading, quantized training, and CLI3 C2 optimizer resume
  remain open.
