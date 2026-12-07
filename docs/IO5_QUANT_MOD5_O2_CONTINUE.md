# IO5 Quantized + MOD5 GQA + O2 AdamW Fresh-Process Continuation Witness

This witness exercises a 6-process native CPU-`f32` lifecycle combining the
production IO5 quantization codec (`native/io5_quant_codec.c`), the MOD5 GQA
primitives provider (`native/mod5_primitives_provider.c`), I2 parameter/gradient
plans (`native/f32_tensor.c`), and O2 AdamW (`native/o2_optimizer.c`) with
linker `--wrap` instrumentation on `et_f32_gradient_plan_prepare_v1` and
`et_o2_optimizer_step_v1`.

## Model Geometry and Wire Format (`ETIO5Q1`)

The fixture is an admitted MOD5 pre-norm GQA block where every parameter tensor
(all 7 linear projections and both RMSNorm gamma vectors) has an element count
divisible by `ET_IO5_QK8_0 = 32`:

- Sequence/width: `batch=1`, `tokens=16`, `width=32`, `ffn_width=64`
- Attention: `heads=4`, `kv_heads=2`, `head_width=8`, sliding window `8`,
  ALiBi slopes `{0.125, 0.25, 0.375, 0.5}`, RMSNorm `epsilon=0.125`
- Parameter tensors (9 tensors, `9,280` `f32` parameters total):
  `wq [32,32]`, `wk [16,32]`, `wv [16,32]`, `wo [32,32]`, `wgate [64,32]`,
  `wup [64,32]`, `wdown [32,64]`, `gamma1 [32]`, `gamma2 [32]`

Each exported weight file uses a deterministic non-executable framing layout
(`ETIO5Q1\0` magic, version `1`):

- 56-byte little-endian header (magic, version, format tag, model geometry,
  tensor count, completed prefix updates, total payload bytes)
- `9 x 48`-byte tensor descriptors (parameter id, rank, extents, element count,
  payload byte offset, encoded byte length)
- Encoded tensor payloads produced by `native/io5_quant_codec.c`:
  - `f32` (`weights_f32.etq`, `37,640` bytes, SHA-256 prefix `ce91bc0c9d677ca0`):
    finite-validated IEEE-754 binary32 (`et_io5_validate_f32_finite`)
  - `f16` (`weights_f16.etq`, `19,080` bytes, SHA-256 prefix `a8099c6ce2927d92`):
    IEEE-754 binary16 (`et_io5_encode_f16` / `et_io5_decode_f16`)
  - `bf16` (`weights_bf16.etq`, `19,080` bytes, SHA-256 prefix `398acbb8040205d2`):
    bfloat16 (`et_io5_encode_bf16` / `et_io5_decode_bf16`)
  - `q8_0` (`weights_q8_0.etq`, `10,380` bytes, SHA-256 prefix `297cc50bc618a439`):
    32-element block symmetric 8-bit quantization with `f16` block scale, 34 bytes
    per block (`et_io5_quantize_q8_0` / `et_io5_dequantize_q8_0`)
- 32-byte trailing SHA-256 digest covering header + descriptors + payload
  (`native/c2_checkpoint_load_sha.inc`).

## Measured Lifecycle Results

Verified in the pinned Ubuntu 22.04 x86-64 / Clang 21.1.8 container
(`eshkol-checked-promotion-llvm21:20260922`, `--network none`, read-only repo
mount, failing `rg`/`docker`/`python3` shims).

### 1. Producer Process (`--mode producer`)

- Runs central finite-difference gradient checks against `x` and all 9 parameter
  tensors on the MOD5 GQA block.
- Runs 2 live O2 AdamW prefix updates (dyadic binary32 options:
  `lr=0.015625`, `beta1=0.875`, `beta2=0.96875`, `eps=2^-20`, `wd=0.015625`,
  linear schedule):
  `loss = 0.012444687 -> 0.0109247545 -> 0.00893871683`.
- Exports all 4 deterministic `.etq` files (`f32`, `f16`, `bf16`, `q8_0`).
- Runs an uninterrupted in-memory fresh-O2 control across updates 3..5
  (`control_final = 0.00387463462`, `wrapped_plans=5`, `wrapped_steps=5`) and
  writes `control_reference.bin`.

### 2. Corrupt-Reject Process (`--mode corrupt-reject`)

Rejects all `17` malformed inputs while preserving a `0x5a`-filled destination
buffer, keeping live MOD5/O2 parameter and moment state bit-identical
(`live_state_unchanged=1`), and recording `wrapped_plans=0`, `wrapped_steps=0`:

- `4` payload bit-flips (`f32`, `f16`, `bf16`, `q8_0`) -> `WIRE_ERR_CHECKSUM`
- `2` truncations (`len - 1` on `q8_0` and short header `WIRE_HEADER_BYTES - 4`)
  -> `WIRE_ERR_TRUNCATED`
- `3` shape/header mismatches with recomputed valid SHA-256 (`gamma2` mutated to
  rank 2 `[1, 32]` -> `WIRE_ERR_SHAPE_MISMATCH`; header `kv_heads=1` ->
  `WIRE_ERR_HEADER_MISMATCH`; wrong expected format tag ->
  `WIRE_ERR_HEADER_MISMATCH`)
- `8` nonfinite payloads (`NaN` and `+Inf` across `f32`, `f16`, `bf16`, and
  `q8_0` block-1 `f16` scale, each with recomputed valid SHA-256 so the native
  IO5 codec itself rejects) -> `WIRE_ERR_CODEC_NONFINITE`

### 3. Fresh-Process Continuation (`--mode continue --format <fmt>`)

Each format runs in a brand-new OS process, decodes its `.etq` artifact into
fresh I2/O2 owners, measures reload weight error against exact step-2 `f32`
weights, and runs 3 live MOD5 + O2 AdamW updates (updates 3..5,
`wrapped_plans=3`, `wrapped_steps=3`):

| Format | Wire bytes | `max_w_err` | `rmse_w_err` | Step 3 loss (`delta`) | Step 4 loss | Step 5 loss | Final loss (`delta`) | Exact control bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `f32` | 37,640 | `0` | `0` | `0.00893871683` (`0`) | `0.00623262676` | `0.00475554223` | `0.00387463462` (`0`) | `1` |
| `f16` | 19,080 | `0.000488162041` | `2.14738812e-05` | `0.00893878614` (`6.93093003e-08`) | `0.00623276867` | `0.00475570567` | `0.00387482264` (`1.88018154e-07`) | `0` |
| `bf16` | 19,080 | `0.00380003452` | `0.000172104773` | `0.00893962044` (`9.03616749e-07`) | `0.00623299741` | `0.004755854` | `0.00387494664` (`3.12020175e-07`) | `0` |
| `q8_0` | 10,380 | `0.00442111492` | `0.00029716323` | `0.00893949569` (`7.7886391e-07`) | `0.00623222196` | `0.00475465342` | `0.00387325927` (`1.37535182e-06`) | `0` |

- `f32` matches the uninterrupted fresh-O2 control bit-for-bit across all 4 loss
  samples, all 9 parameter weight tensors, both O2 moment tensors per parameter,
  all 5 AdamW options, completed update count, and next schedule factor.
- `f16`, `bf16`, and `q8_0` all produce finite gradients, finite weights, finite
  non-zero first/second moments (with non-negative second moments), and strict
  monotonic loss reduction across updates 3..5.

## Verification Command

```bash
CC=clang-21 bash scripts/test-io5-quant-mod5-o2-continue.sh
```

The runner builds both `-O2` and `-O1 -g -fsanitize=address,undefined` binaries
with `-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fno-fast-math -fexcess-precision=standard -frounding-math -fno-lto`,
runs the full 6-process lifecycle 3 times (`normal`, `repeat`, and
`ASan+UBSan+LSan`), asserts empty stderr and byte-identical stdout and wire
artifacts across all 3 runs, and emits `IO5-QUANT-MOD5-O2-CONTINUE-PASS`.

## Bounded Scope and Limitations

- Weight-only reload with fresh O2 optimizer state at the reload boundary (step
  2); optimizer moments, dataset cursor, tokenizer identity, and RNG state are
  not serialized in `ETIO5Q1`. Joint C2 checkpoint persistence for rank-2 MOD5
  tensors remains tracked separately (see [MOD5_O2_CONTINUATION.md](MOD5_O2_CONTINUATION.md)
  and [C2_TRAINING_STATE.md](C2_TRAINING_STATE.md)).
- Execution is CPU-`f32` native C11 only (no GPU execution, no mixed-precision
  in-kernel training, and no Eshkol CLI/runtime wiring).
- `ETIO5Q1` is a test-scoped checksummed container exercising production
  `native/io5_quant_codec.c` directly rather than full GGUF/Safetensors metadata
  files (see [IO5_QUANTIZED_INTERCHANGE.md](IO5_QUANTIZED_INTERCHANGE.md) and
  [IO5_QUANT_NATIVE.md](IO5_QUANT_NATIVE.md)).
- O2 live optimizer instances are process-scoped and retained until each
  process exits, consistent with the generic O2 contract.
