# MP4 Eshkol Public Package (`transformer.mixed_precision`)

`lib/transformer/mixed_precision.esk` (`(require transformer.mixed_precision)`)
is the Wave 4 installed Eshkol-native public package exposing the accepted MP4
CPU F16/BF16 mixed-precision subsystem to Eshkol Scheme code:

- Real K1 MP4 provider discovery (`et_mp4_kernel_provider_v1()`) and verified
  F16/BF16 narrowing, widening, and gradient unscaling dispatch.
- Dynamic loss scaling (`et_mp4_loss_scaler_v1`) with explicit step acceptance,
  overflow backoff, and underflow-fault reporting.
- 44-byte CRC-32 checksummed `et_mp4_scaler_record_v1` persistence
  (`et_mp4_loss_scaler_encode_v1` / `et_mp4_loss_scaler_decode_v1`) as Eshkol
  44-byte `bytevector` values.
- Opaque-handle F32 gradient/weight buffers with exact IEEE-754 binary32 bit
  access and atomic binary32 SGD updates.

## Architecture and Handle Contract

All native objects are owned by the C11 bridge in
`include/eshkol_transformer/mp4_eshkol_bridge.h` and
`native/mp4_eshkol_bridge.c`. No raw C pointers cross into Eshkol Scheme code.

- Every live object (scaler, F32 buffer, or internal 44-byte record) is
  identified by a positive 64-bit integer handle packing an 8-bit kind tag
  (`0x41` scaler, `0x42` F32 buffer, `0x43` record), a 31-bit monotonic
  generation counter, and a bounded 1-based slot index (capacity 256 per table).
- Invalid, zero, negative, cross-kind, released, double-freed, or ABA-reused
  stale handles fail closed with `mp4-err-invalid-handle` (`-1`).
- Every K1 operation discovers and destroys an `et_kernel_runtime` backed by
  `et_mp4_kernel_provider_v1()`, decomposing arbitrary vector lengths over the
  verified MP4 1D K1 shape rows `[256]`, `[64]`, `[16]`, `[8]`, and `[1]`.
- `mp4-narrow-unscale-step!` stages scaled, narrow, and unscaled buffers before
  committing to `out-buf`. On nonfinite input, F32 scaling overflow, finite
  narrow-format overflow, unscale overflow, or underflow fault, `out-buf` is
  left byte-for-byte untouched (even when `grad-buf` and `out-buf` alias the
  same handle).
- `mp4-scaler-decode-record!` validates the 44-byte record header, version,
  CRC-32, and scaler invariants before mutating any field of the live scaler.
  Failure leaves the live scaler completely unchanged.
- `mp4-apply-sgd-step!` validates finiteness of weights, gradients, and updated
  binary32 results into a temporary buffer before committing atomically to the
  weights handle.

## Exported Eshkol API (`transformer.mixed_precision`)

### Constants

| Symbol | Value | Meaning |
| --- | --- | --- |
| `mp4-format-f16` | `1` | IEEE binary16 storage format |
| `mp4-format-bf16` | `2` | Bfloat16 storage format |
| `mp4-record-bytes` | `44` | Fixed byte length of `et_mp4_scaler_record_v1` |
| `mp4-status-ok` / `mp4-status-step-accepted` | `0` | Operation / step accepted |
| `mp4-status-overflow-backoff` | `1` | Overflow detected; scale backed off, skip optimizer step |
| `mp4-grad-clean` | `0` | Last step gradients were finite and unscaled cleanly |
| `mp4-grad-nonfinite-input` | `1` | Raw F32 gradient contained NaN or Inf |
| `mp4-grad-f32-scale-overflow` | `2` | `grad * scale` overflowed binary32 before narrow cast |
| `mp4-grad-narrow-overflow` | `3` | Finite scaled gradient rejected by K1 F16/BF16 narrowing |
| `mp4-grad-unscale-overflow` | `4` | K1 gradient unscaling reported overflow |
| `mp4-err-invalid-handle` | `-1` | Invalid, cross-kind, released, or stale handle |
| `mp4-err-invalid-arg` | `-2` | Invalid argument type, range, or invariant |
| `mp4-err-capacity` | `-3` | Opaque handle table full (max 256 live per kind) |
| `mp4-err-alloc` | `-4` | Native heap allocation failure |
| `mp4-err-index-out-of-range` | `-5` | Buffer or record byte index out of bounds |
| `mp4-err-provider` | `-6` | K1 MP4 provider discovery or unexpected dispatch error |
| `mp4-err-nonfinite` | `-7` | Nonfinite IEEE-754 input or nonfinite SGD update |
| `mp4-err-narrow-overflow` | `-8` | Finite F32 value exceeds F16/BF16 narrow range |
| `mp4-err-f32-scale-overflow` | `-9` | Binary32 scaling overflow status code |
| `mp4-err-unscale-overflow` | `-10` | Gradient unscale overflow status code |
| `mp4-err-underflow-fault` | `-11` | Backoff would fall below `min-scale` or stall; state unchanged |
| `mp4-err-invalid-record` | `-12` | Bad magic, CRC-32 mismatch, or invalid decoded invariants |
| `mp4-err-unsupported-version` | `-13` | Valid magic/CRC with unsupported record version |
| `mp4-err-fp-environment` | `-14` | Unsupported x86-64 x87/MXCSR floating-point environment |
| `mp4-err-size-mismatch` | `-15` | Buffer lengths do not match |

### Procedures

- **Provider & K1 Casts**:
  - `(mp4-provider-ready? fmt)` -> `#t` if `fmt` is `1` or `2` and the K1 MP4
    provider exposes verified cast and unscale capabilities; `#f` otherwise.
  - `(mp4-cast-f32-bits->narrow-bits fmt f32-bits)` -> `0..65535` narrow bits
    via K1 `[1]` dispatch, or negative error.
  - `(mp4-widen-narrow-bits->f32-bits fmt narrow-bits)` -> `0..0xffffffff` F32
    bits via K1 `[1]` dispatch, or negative error.
  - `(mp4-cast-roundtrip! fmt in-buf out-buf)` -> `0` on K1 narrow+widen
    round-trip success, or negative error leaving `out-buf` unchanged.
- **Dynamic Loss Scaler**:
  - `(mp4-scaler-create init-scale growth-factor backoff-factor growth-interval min-scale max-scale)` -> positive handle or negative error.
  - `(mp4-scaler-valid? scaler)` -> `#t` / `#f`.
  - `(mp4-scaler-scale scaler)` -> current binary32 scale as `f64` (`NaN` on invalid handle).
  - `(mp4-scaler-scale-bits scaler)` -> exact binary32 `uint32` bits (`>= 0`) or negative error.
  - `(mp4-scaler-clean-steps scaler)` / `(mp4-scaler-total-steps scaler)` / `(mp4-scaler-skipped-steps scaler)` / `(mp4-scaler-last-grad-status scaler)` -> non-negative counter/status or negative error.
  - `(mp4-scaler-update! scaler found-overflow)` -> `0` (accepted), `1` (backoff), or negative error. Accepts `#f`/`#t` or `0`/`1`.
  - `(mp4-scaler-encode-record scaler)` -> 44-byte `bytevector` or `#f`.
  - `(mp4-scaler-encode-record-into! scaler bv)` -> `0` or negative error (leaves `bv` untouched on error).
  - `(mp4-scaler-decode-record! scaler bv)` -> `0` or negative error (leaves live scaler untouched on error).
  - `(mp4-scaler-destroy! scaler)` -> `0` or `mp4-err-invalid-handle`.
- **F32 Buffers & Mixed-Precision Step**:
  - `(mp4-f32-buffer-create len)` -> positive handle (`1 <= len <= 1048576`) or negative error.
  - `(mp4-f32-buffer-len buf)` -> element count or negative error.
  - `(mp4-f32-buffer-set-bits! buf index u32-bits)` / `(mp4-f32-buffer-ref-bits buf index)` -> exact IEEE-754 F32 bit mutation/read.
  - `(mp4-f32-buffer-set-f64! buf index val)` / `(mp4-f32-buffer-ref-f64 buf index)` -> finite `f64` mutation/read.
  - `(mp4-f32-buffer-copy! dst src)` -> `0` or negative error.
  - `(mp4-f32-buffer-equal-bits? a b)` -> `#t` if equal length and byte-identical, `#f` otherwise.
  - `(mp4-f32-buffer-destroy! buf)` -> `0` or `mp4-err-invalid-handle`.
  - `(mp4-narrow-unscale-step! scaler fmt grad-buf out-buf)` -> runs K1 F16/BF16 scale -> narrow -> unscale + scaler update; returns `0`, `1`, or negative error.
  - `(mp4-apply-sgd-step! weights-buf grad-buf lr)` -> atomic binary32 SGD update; returns `0` or negative error.
  - `(mp4-live-handle-count)` -> total live handles across scalers, buffers, and records.

## Verification

Run the standalone AOT public test suite in the pinned Ubuntu 22.04 LLVM 21
container (`eshkol-checked-promotion-llvm21:20260922`) with the pinned
`fe9dfd52` Eshkol toolchain:

```bash
CC=clang-21 bash scripts/test-mp4-eshkol-public.sh
```

The runner:
1. Compiles `native/mp4_mixed_precision_provider.c`, `native/kernel_abi.c`, and
   `native/mp4_eshkol_bridge.c` (`-std=c11 -Wall -Wextra -Werror -Wpedantic -O2`)
   and validates C++17 header compilation/linkage of `mp4_eshkol_bridge.h`.
2. Compiles `tests/mp4/test_mp4_eshkol_public.esk` importing
   `lib/transformer/mixed_precision.esk` via pinned `eshkol-run`
   (`--strict-types --optimize 0 --no-stdlib`) in both normal (`-O2`) and
   ASan+UBSan+LSan (`detect_leaks=1:halt_on_error=1`, `ESHKOL_ARENA_POISON=1`)
   configurations.
3. Asserts empty stderr and byte-identical stdout across normal, repeat, and
   sanitized runs, with zero dependency on `rg`, `docker`, or `python3`.

Measured output in `eshkol-checked-promotion-llvm21:20260922` with failing
`rg`/`docker`/`python3` shims:

```text
MP4-ESHKOL-PUBLIC-PASS: checks=628 formats=f16,bf16 live_handles=0
```

## Bounded Scope and Limitations

- Serial CPU x86-64 execution only (inherits MP4 v1 x87/MXCSR round-to-nearest,
  masked-exceptions, and subnormal-preservation requirements). No GPU/HIP/CUDA
  execution or tensor-core compute is claimed.
- Bounded handle tables: up to 256 simultaneously live handles per kind and up
  to 1,048,576 F32 elements per buffer handle.
- Single-threaded handle tables (callers must synchronize concurrent access).
- Standalone Eshkol public package and C11 bridge; full E1B localized aggregate
  packaging and TR3/O2 trainer checkpoint integration remain separate work.
