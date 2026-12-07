# EVAL5 + IO5 + MOD5 Live Quantized Contamination-Audited Benchmark Witness

This document specifies the native C11 end-to-end witness composing three accepted Wave 5 subsystems without Eshkol AOT or Python runtime dependencies:

- **MOD5 GQA primitives** (`et_mod5_kernel_provider_v1()`, `native/mod5_primitives_provider.c`, `native/kernel_abi.c`)
- **IO5 quantized codecs** (`include/eshkol_transformer/io5_quant_abi.h`, `native/io5_quant_codec.c`)
- **EVAL5 contamination-audited benchmark runner and manifests** (`include/eshkol_transformer/eval5_benchmark_abi.h`, `native/eval5_benchmark.c`)

Witness implementation: `tests/eval5/test_eval5_io5_quant_mod5.c`  
Runner script: `scripts/test-eval5-io5-quant-mod5.sh`

## Composed Model and Admitted MOD5 Shapes

The witness instantiates a deterministic 1-layer CPU-F32 pre-norm GQA decoder model plus embedding table, final RMSNorm, and 256-token LM head (`25,696` F32 parameters across 12 named tensors, every tensor an exact multiple of `ET_IO5_QK8_0 = 32`):

| Component | Admitted MOD5 Capability / Shape | Parameters |
|---|---|---:|
| Embeddings (`tok_embeddings.weight`) | `[256, 32]` | 8,192 |
| Pre-attention / Pre-FFN / Final RMSNorm | `kernel.rmsnorm` `rmsnorm.forward` `[1, 16, 32]` | 3 × 32 |
| GQA Attention (`wq`, `wk`, `wv`, `wo`) | `kernel.variant-attention` `variant-attention.forward` `[1, 4, 2, 16, 16, 8]` (Hq=4, Hkv=2, Dh=8, ALiBi, causal window 16) | 3,072 |
| SwiGLU FFN (`w1`, `w3`, `w2`) | `kernel.swiglu` `swiglu.forward` `[1, 16, 64]` | 6,144 |
| LM Head (`output.weight`) | `[256, 32]` | 8,192 |

All tokens use the canonical T1 byte tokenizer identity (`sha256:eshkol-byte-tokenizer-v1:aabb31f49216963582383a00fd2e85d7c20b658d5bef0e7945344ed6bfe50704`, `vocab_size = 256`). Causal invariance is verified across all multiple-choice prefix/continuation pairs: identical 12-token prefixes produce bit-identical prefix logits, while diverging continuations alter suffix logits.

## Quantized Formats and Measured Deltas

All 12 model tensors are round-tripped from the validated F32 baseline through every IO5-supported quantized format in SHA-256-checksummed binary wire envelopes:

- **F16 Safetensors wire**: 8-byte LE header length + JSON tensor descriptor (`"dtype":"F16"`) + `et_io5_encode_f16` / `et_io5_decode_f16` payload (`52,462` bytes).
- **BF16 Safetensors wire**: 8-byte LE header length + JSON tensor descriptor (`"dtype":"BF16"`) + `et_io5_encode_bf16` / `et_io5_decode_bf16` payload (`52,474` bytes).
- **Q8_0 GGUF v3 wire**: `"GGUF"` magic, version 3, alignment 32, `GGML_TYPE_Q8_0` (`8`) descriptors + 32-byte-aligned `et_io5_quantize_q8_0` / `et_io5_dequantize_q8_0` payload (`28,288` bytes across 803 Q8_0 blocks).

Each serialized wire payload's SHA-256 digest is bound as `checkpoint_sha256` in `et_eval5_benchmark_request`.

Measured results in `eshkol-checked-promotion-llvm21:20260922` (`CC=clang-21`, 4 clean 16-byte eval windows = 60 LM target tokens, 4 MC items in both raw and length-normalized modes; F32 baseline `lm_mean_nll = 7.502432472`, `lm_ppl = 1812.445780513`, `mc_raw = 3/4`, `mc_norm = 4/4`, raw manifest prefix `f42e847d12f4cde7`):

| Format | Wire Size | Max Weight Error | Max Logit Error | Mean NLL Delta | PPL Delta | MC Agreement (Raw / Norm) | Raw Manifest Prefix |
|---|---:|---:|---:|---:|---:|---:|---|
| `F16` (Safetensors) | 52,462 B | `4.866123e-04` | `9.638786e-03` | `1.077763e-03` | `1.952335e+00` | `4/4` / `4/4` | `c80ab8ddab3d946e` |
| `BF16` (Safetensors) | 52,474 B | `3.825426e-03` | `1.149157e-01` | `6.048295e-04` | `1.096552e+00` | `4/4` / `4/4` | `a812d52da5e85d44` |
| `Q8_0` (GGUF v3) | 28,288 B | `4.418731e-03` | `1.675880e-01` | `1.248759e-02` | `2.249235e+01` | `4/4` / `4/4` | `a07db14b10f32c67` |

Raw and length-normalized MC scoring disagree on the F32 baseline (`3/4` vs `4/4`), confirming both modes are active and non-degenerate. All three quantized models preserve `4/4` per-item MC winner agreement with F32 in both modes.

## Negative Fail-Closed Checks

### Wire and Codec Rejection (Zero Live Weight Mutation)

Every negative wire/codec case verifies via `memcmp` that the live `mod5_gqa_model` (and direct codec sentinel destination buffer) remains byte-for-byte unchanged:

- **Payload bit-flip checksum mismatch** (`WIRE_ERR_CHECKSUM`) across F16, BF16, and Q8_0 envelopes.
- **Truncated wire buffers** (`size - 1`, `size / 2`, `4` bytes; `WIRE_ERR_TRUNCATED`) across all three formats.
- **Header/format tampering** with recomputed SHA-256: Safetensors dtype tamper (`"F16"` → `"F32"`), GGUF magic tamper (`"GGUF"` → `"XGUF"`), and GGUF version tamper (`3` → `2`) (`WIRE_ERR_FORMAT`).
- **Late non-finite payload injection** with recomputed SHA-256: F16 NaN (`0x7e00`), BF16 `+Inf` (`0x7f80`), and Q8_0 block scale NaN (`0x7e00`) rejected by the IO5 codec (`WIRE_ERR_CODEC` / `ET_IO5_QUANT_ERR_NONFINITE`).
- **Direct codec sentinel atomicity**: late non-finite decode (`ET_IO5_QUANT_ERR_NONFINITE`), truncated byte count (`ET_IO5_QUANT_ERR_INVALID_LENGTH`), non-multiple-of-32 Q8_0 count (`33`, `ET_IO5_QUANT_ERR_INVALID_LENGTH`), and aliased src/dst (`ET_IO5_QUANT_ERR_ALIAS`).

### Contamination, Identity, and Manifest Tampering Rejection

- **Exact-document contamination** (`eval[2] == train[1]`): rejected with `ET_EVAL5_ERR_CONTAMINATED` before scoring (`scoring_calls == 0`), `et_eval5_benchmark_result` untouched, no manifest file published on disk.
- **N-gram-only contamination** (`exact_doc_matches == 0`, 11-token overlap / 8 matching 4-grams with `train[0]`, 4-gram threshold `0.25`): rejected with `ET_EVAL5_ERR_CONTAMINATED` before scoring (`scoring_calls == 0`), output untouched, nothing published.
- **Combined exact-doc + n-gram contamination** (`eval[0]` exact, `eval[3]` n-gram): rejected with `ET_EVAL5_ERR_CONTAMINATED` before scoring (`scoring_calls == 0`), output untouched, nothing published.
- **Tokenizer identity mismatch** (eval fingerprint digest mismatch and train `vocab_size` mismatch): rejected with `ET_EVAL5_ERR_IDENTITY` before scoring (`scoring_calls == 0`), output untouched, nothing published.
- **Direct runner pre-scoring gate**: each negative case also calls `et_eval5_run_benchmark` with `NULL` metric pointers and verifies it still returns `ET_EVAL5_ERR_CONTAMINATED` or `ET_EVAL5_ERR_IDENTITY` before inspecting metrics.
- **Manifest tamper rejection**: mutating 1 byte of a written manifest causes `et_eval5_manifest_read_file` to return `ET_EVAL5_ERR_CHECKSUM` with the output struct untouched.

## Verification Command

```bash
bash scripts/test-eval5-io5-quant-mod5.sh
```

The runner compiles an optimized binary (`-O2 -ffp-contract=off -fno-lto`) and an ASan+UBSan+LSan binary (`-O1 -g -fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1`), runs normal, repeat, and sanitized executions in a temporary scratch directory cleaned on `EXIT`, and verifies empty stderr and byte-identical stdout plus all 8 generated manifests (`{F32,F16,BF16,Q8_0} × {raw,norm}`). It has zero `rg`, `docker`, Python, or Eshkol AOT dependencies.

## Measured Limitations and Open Scope

- **Bounded CPU-F32 serial execution**: uses the admitted MOD5 CPU-F32 serial shapes (`[1, 16, 32]`, `[1, 16, 64]`, `[1, 4, 2, 16, 16, 8]`) on x86-64; GPU execution, native quantized matmul kernels (weights are dequantized to F32 before forward), and arbitrary dynamic shapes are out of scope.
- **Wire framing scope**: Safetensors (F16/BF16) and GGUF v3 (Q8_0) wire framing in this witness is test-local C11 code driving the production `native/io5_quant_codec.c` codecs; external Safetensors/GGUF file-level interoperability remains tested by `tests/io5/`.
- **Single-layer synthetic weights**: weights are deterministically initialized (untrained), so LM perplexity reflects random-init distributions rather than trained model quality; this witness proves end-to-end numerical stability, quantization delta bounds, and fail-closed audit/interchange invariants rather than downstream benchmark accuracy.
- **Opt-in witness**: not yet wired into `Makefile` or hosted CI workflows in this bounded slice.
