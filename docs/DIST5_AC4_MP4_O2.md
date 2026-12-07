# DIST5 + AC4 + MP4 + O2 Four-Pillar Composition Witness

This document specifies the native C11 four-pillar composition witness in
`tests/dist5/test_dist5_ac4_mp4_o2.c` and its runner
`scripts/test-dist5-ac4-mp4-o2.sh`.

The witness composes four accepted CPU binary32/mixed-precision native contracts
without modifying any production library or ABI:

1. **AC4 ABI 1.1 Gradient Replay** (`include/eshkol_transformer/ac4_checkpointing_abi.h`)
2. **DIST5 ABI 1.1 Weighted Multi-Rank Collectives** (`include/eshkol_transformer/dist5_collectives_abi.h`)
3. **MP4 F16/BF16 Dynamic Loss Scaling & Scaler Records** (`include/eshkol_transformer/mp4_mixed_precision_abi.h`, `include/eshkol_transformer/mp4_loss_scaler_record.h`)
4. **O2 AdamW with Linear Schedule** (`native/o2_optimizer_internal.h`, `include/eshkol_transformer/f32_tensor.h`)

## Model Geometry and Workspace Accounting

Every run exercises both `f16` and `bf16` over `W = 3` forked OS-process worker
ranks connected by `AF_UNIX` `SOCK_STREAM` socket pairs, compared against an
independent single-process `ET_AC4_POLICY_NONE` binary64-numerator reference
oracle.

| Property | Value |
|---|---|
| World size (`W`) | `3` forked processes (`AF_UNIX` `SOCK_STREAM`) |
| Model stack | 3-layer CPU-F32 MOD5 GQA (`N=2, T=3, Hq=4, Hkv=2, Dh=2`, `D=8, V=4`) |
| Dropout / RMSNorm epsilon | `dropout_rate = 0.2`, `epsilon = 0.125`, distinct per-rank dropout seeds |
| Parameters & optimizer state | `27` distinct native `et_f32_parameter` tensors (`1,200` F32 weights), `54` AdamW moments |
| O2 linear schedule | `ET_O2_SCHEDULE_LINEAR`, `warmup_updates = 2`, `total_updates = 5`, `minimum_ratio = 0.25` |
| Worker AC4 policy | `ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS`, `checkpoint_every = 2` |
| Oracle AC4 policy | `ET_AC4_POLICY_NONE`, `checkpoint_every = 0` |
| Worker workspace | `5,056` B (`3,456` B activation peak + `1,600` B single-layer gradient staging, `8` replay forwards) |
| Oracle workspace | `11,712` B (`6,912` B activation peak + `4,800` B full gradient staging, `0` replay forwards) |
| Workspace reduction | `6,656` B saved (`56.83%`) |

## Multi-Rank Weighted Reduction and Attempt Schedule

Each rank holds its own deterministic local shard `(input, target)` and per-rank
dropout seed. Before every `et_dist5_weighted_sgd_f32` call, rank 0 keeps
`FE_TONEAREST`, rank 1 sets `FE_UPWARD`, and rank 2 sets `FE_DOWNWARD`; after
each call, every rank verifies its incoming rounding mode was restored before
resetting `FE_TONEAREST` for MP4 and O2.

The collective reduces all `1,200` parameter gradients plus the scalar objective
(`global_mean[0..1200]`) using binary64 weighted numerators and a single
binary32 division under `FE_DFL_ENV`. A scratch parameter copy with a small
positive finite learning rate (`2^-20`) satisfies `et_dist5_weighted_sgd_f32`'s
plain-SGD staging contract while O2 AdamW owns all live model parameter updates.

| Attempt | Per-Rank Effective Tokens | Global Count | MP4 Scale Before -> After | Clean Steps | O2 Completed | Next Schedule Factor | Outcome |
|---|---:|---:|---|---:|---:|---:|---|
| 0 (Update 1) | `(2, 5, 1)` | `8` | `half -> half` | `1` | `1` | `1.0` (`0x3f800000`) | Accepted |
| 1 (Update 2) | `(3, 0, 4)` (`rank 1: NULL`) | `7` | `half -> max` | `0` | `2` | `0.75` (`0x3f400000`) | Accepted (growth) |
| 2 (Update 3 reject) | `(1, 2, 3)` | `6` | `max -> half` | `0` | `2` | `0.75` (`0x3f400000`) | Lockstep MP4 narrow reject + backoff |
| 3 (Update 3 retry) | `(1, 2, 3)` (same targets) | `6` | `half -> half` | `1` | `3` | `0.50` (`0x3f000000`) | Accepted (exact same-step retry) |
| 4 (Update 4) | `(4, 1, 2)` | `7` | `half -> max` | `0` | `4` | `0.25` (`0x3e800000`) | Accepted (regrowth) |

## Lockstep Cross-Rank Overflow Calibration

At attempt 2 (where `scaler.scale == max_scale`), all 3 ranks collaboratively
binary-search a deterministic target offset `alpha` against the DIST5 global
reduced gradient so that every local gradient, every reduced `global_mean`, and
every `global_mean * max_scale` value remains finite in binary32, while the
scaled peak exceeds the narrow finite limit identically on all 3 ranks and in
the single-process oracle:

| Format | `max_scale` | Narrow Finite Limit | Captured Overflow Peak (`max_scale`) | Captured Retry Peak (`half_scale`) |
|---|---:|---:|---:|---:|
| `f16` | `32` | `65504` | `70400` | `35200` |
| `bf16` | `2^127` (`0x1p127f`) | `0x1.ffp127f` (`~3.3895314e+38`) | `3.399501e+38` | `1.6997505e+38` |

On attempt 2, every rank observes `GRAD_NARROW_REJECT`, backs off via
`ET_MP4_LOSS_SCALER_OVERFLOW_BACKOFF`, triggers `0` O2 gradient-plan or step
calls (`--wrap` counters unchanged), and preserves all `27` live weights, `54`
nonzero moments, O2 counters/schedule factor, and `0` absent-gradient state
byte-identically. Attempt 3 retries the exact same step and confirms bit-identical
reduced objective and gradients to attempt 2 before stepping O2 at `half_scale`.

## Parity and Fault-Atomicity Matrix

On every attempt and every fault probe, all 3 ranks exchange full state records
via `et_dist5_allgather(..., ET_DIST5_I64, ...)` and assert `memcmp == 0` across
all ranks; rank 0 also transfers its full `format_record` to the parent process,
which asserts bit-for-bit equality against the single-process `AC4 NONE`
reference oracle on reduced `global_mean[0..1200]`, `global_count`, scaled /
narrow / unscaled gradients, 44-byte `et_mp4_loss_scaler_encode_v1` records
(with decode round-trip checks), `27` live weights, `54` nonzero finite moments,
O2 schedule factors/counters/options, and `--wrap` interceptor counters.

| Fault Probe | Triggered On | Stage & Status | `--wrap` Plan/Step Calls | Preserved State & Recovery |
|---|---|---|---|---|
| Pre-enrollment AC4 cap | Rank 2 (`activation_peak_bytes - 1`) | AC4 (`ET_AC4_ACTIVATION_LIMIT`), propagated via `allreduce(MAX)` before DIST5/MP4/O2 | `0 / 0` on all 3 ranks | `optimizer == NULL`, `et_o2_test_live_counts_v1` unchanged, `0xa1` sentinel buffers untouched, weights & 44-byte scaler record unchanged |
| Pre-enrollment DIST5 `NaN` / `+Inf` | Rank 1 (`packed[1+17]=NAN`, then `packed[1+400]=INFINITY`) | DIST5 (`ET_DIST5_ERR_NONFINITE`) across all 3 ranks | `0 / 0` on all 3 ranks | `optimizer == NULL`, `et_o2_test_live_counts_v1` unchanged, DIST5 outputs & rounding modes preserved, communicator reused cleanly on Attempt 0 |
| Live post-enrollment AC4 cap | Rank 2 after Update 1 | AC4 (`ET_AC4_ACTIVATION_LIMIT`), propagated before DIST5/MP4/O2 | `+0 / +0` delta on all 3 ranks | Byte-identical `27` weights, `54` nonzero moments, O2 state, and 44-byte scaler record |
| Live post-enrollment DIST5 `NaN` | Rank 1 before Update 4 | DIST5 (`ET_DIST5_ERR_NONFINITE`) across all 3 ranks | `+0 / +0` delta on all 3 ranks | Byte-identical `27` weights, `54` nonzero moments, O2 state, and 44-byte scaler record; clean retry completes Update 4 |
| Lockstep MP4 narrow overflow | All 3 ranks on Attempt 2 | MP4 cast reject + `ET_MP4_LOSS_SCALER_OVERFLOW_BACKOFF` | `+0 / +0` delta on all 3 ranks | Byte-identical `27` weights, `54` nonzero moments, and O2 state; scaler halved in lockstep; Attempt 3 retries identically |

## Verification Command

```bash
bash scripts/test-dist5-ac4-mp4-o2.sh
```

The runner requires only a C11 compiler (`$CC`, defaulting to `clang-21` with
fallback to `clang`/`cc` when unset) and standard POSIX tools (no `rg`,
`docker`, Python, or Eshkol dependency). It builds both optimized
(`-O2 -ffp-contract=off -fno-lto`) and sanitized
(`-O1 -g -fsanitize=address,undefined` with
`ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1`) binaries with
`-Wl,--wrap=et_f32_gradient_plan_prepare_v1` and
`-Wl,--wrap=et_o2_optimizer_step_v1`, runs normal, repeat, and sanitized
executions, verifies empty stderr and byte-identical stdout and binary trace
files across all three runs, and emits `DIST5-AC4-MP4-O2-PASS: ...`.

## Measured Limitations and Remaining Open Scope

- **CPU-only local transport**: all four pillars run in CPU binary32/mixed
  precision over local `AF_UNIX` `SOCK_STREAM` socket pairs on x86-64; GPU
  devices, multi-node networking, NCCL/RCCL, and FSDP/ZeRO sharding are outside
  this witness.
- **Standalone C11 composition boundary**: this witness composes the accepted
  native C11 ABIs directly and does not wire DIST5, AC4, or MP4 into the
  canonical TR3 Eshkol trainer loop or C2 checkpoint save/resume envelope.
- **Fixed small GQA geometry**: verified on the 3-layer `(2, 3, 4, 2, 2)` MOD5
  GQA shape (`1,200` parameters, `W = 3`, `4` accepted AdamW updates) for
  deterministic bit-exact verification rather than throughput benchmarking.
