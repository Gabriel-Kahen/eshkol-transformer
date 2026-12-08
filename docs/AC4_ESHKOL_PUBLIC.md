# AC4 Eshkol-Native Public Package (`transformer.checkpointing`)

`lib/transformer/checkpointing.esk` (`transformer.checkpointing`) exposes the
accepted Wave 4 **AC4 ABI 1.1** activation checkpointing and gradient replay
engine to compiled Eshkol AOT code through an opaque, generation-tagged C11
handle bridge (`include/eshkol_transformer/ac4_eshkol_bridge.h` +
`native/ac4_eshkol_bridge.c`).

No raw pointers cross the public Eshkol API boundary.

## Exported Eshkol API (`transformer.checkpointing`)

All 19 exported bindings:

### Policy Constants

| Eshkol Symbol | Value | AC4 ABI 1.1 Policy | Stride `k` Rule |
| --- | ---: | --- | --- |
| `ac4-policy-none` | `0` | `ET_AC4_POLICY_NONE` | `k = 0` |
| `ac4-policy-every-layer` | `1` | `ET_AC4_POLICY_EVERY_LAYER` | `k = 0` |
| `ac4-policy-sqrt-segments` | `2` | `ET_AC4_POLICY_SQRT_SEGMENTS` | `k = 0` |
| `ac4-policy-every-k` | `3` | `ET_AC4_POLICY_EVERY_K` | `1 <= k <= layers` |
| `ac4-policy-every-k-replay-gradients` | `4` | `ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS` | `1 <= k <= layers` |

### Planner Queries

- `(ac4-plan-workspace-bytes layers shape-row policy stride-k)` -> total
  workspace bytes (`activation_peak_bytes + gradient_staging_bytes`), or `< 0`
  error code.
- `(ac4-plan-activation-peak-bytes layers shape-row policy stride-k)` ->
  planned activation peak bytes, or `< 0` error code.
- `(ac4-plan-replay-forwards layers shape-row policy stride-k)` -> total
  rematerialized forward layer evaluations per backward pass, or `< 0` error
  code.

Verified AC4 shape rows (`shape-row` in `0..3`, `layers` in `1..16`):

| `shape-row` | `(batch, tokens, query_heads, kv_heads, head_dim)` | `D` | `V` |
| ---: | --- | ---: | ---: |
| `0` | `(1, 2, 2, 1, 2)` | `4` | `2` |
| `1` | `(2, 3, 4, 1, 2)` | `8` | `2` |
| `2` | `(2, 3, 4, 2, 2)` (GQA) | `8` | `4` |
| `3` | `(2, 3, 2, 2, 2)` (MHA) | `4` | `4` |

### Opaque Handle-Owned Session Lifecycle

- `(ac4-session-create layers shape-row policy stride-k dropout-rate seed)` ->
  positive opaque generation-tagged integer handle ID (`> 0`), or `< 0` error
  code. Allocates the multi-layer GQA/MHA/MQA parameter stack, deterministic
  input/target fixture, gradient buffers, and AC4 workspace sized to the exact
  `et_ac4_plan_v1` requirement.
- `(ac4-session-set-cap! handle cap-bytes)` -> `0` on success, `< 0` on error.
  `cap-bytes = 0` disables the activation cap; positive `cap-bytes` enforces
  `et_ac4_config_v1.activation_limit_bytes`.
- `(ac4-session-step! handle step-idx lr)` -> `0` on success, `< 0` on error.
  Runs `et_ac4_run_v1` in `ET_AC4_FORWARD_BACKWARD` mode with `step = step-idx`
  and commits a deterministic binary32 SGD parameter update
  (`theta <- theta - lr * grad`) with `#pragma STDC FP_CONTRACT OFF` only after
  every updated parameter is verified finite. On any failure (including
  activation-cap violation or numeric overflow), loss bits, replay count, and
  all parameter weights remain byte-for-byte untouched.
- `(ac4-session-loss-bits handle)` -> non-negative IEEE-754 binary64 bit
  pattern of the last committed step's half-MSE loss (`0` before the first
  successful step), or `< 0` on invalid handle.
- `(ac4-session-workspace-bytes handle)` -> planned workspace bytes, or `< 0`.
- `(ac4-session-activation-peak-bytes handle)` -> planned activation peak
  bytes, or `< 0`.
- `(ac4-session-last-replays handle)` -> rematerialized forward count observed
  on the last committed step (`0` before the first successful step), or `< 0`.
- `(ac4-session-param-count handle)` -> total binary32 parameter count, or
  `< 0`.
- `(ac4-session-param-bits handle idx)` -> non-negative IEEE-754 binary32 bit
  pattern (`0..0xFFFFFFFF`) of parameter element `idx`, or `< 0` on invalid
  handle or out-of-range `idx`.
- `(ac4-session-destroy! handle)` -> `0` on success, frees all owned native
  storage, clears the slot magic tag, and decrements live handles; returns
  `-10` on invalid, stale, or already-destroyed handles.
- `(ac4-live-handles)` -> count of currently live sessions (`0..64`).

## Handle & Error Contract

Every function uses a uniform signed return convention (`>= 0` success/value,
`< 0` explicit fail-closed error):

| Code | Constant | Meaning |
| ---: | --- | --- |
| `0` | `ET_AC4_ESHKOL_OK` | Success |
| `-1` | `ET_AC4_ESHKOL_ERR_INVALID_ARG` | Invalid layer count, shape row, policy, stride, dropout rate, learning rate, cap, step index, or parameter index |
| `-2` | `ET_AC4_ESHKOL_ERR_SHAPE_MISMATCH` | Underlying AC4 shape mismatch |
| `-3` | `ET_AC4_ESHKOL_ERR_UNSUPPORTED` | Unsupported shape or host FP environment |
| `-4` | `ET_AC4_ESHKOL_ERR_ALIASING` | Buffer aliasing rejected by AC4 |
| `-5` | `ET_AC4_ESHKOL_ERR_ACTIVATION_LIMIT` | Planned activation peak exceeds session `cap-bytes` (atomic no-op) |
| `-6` | `ET_AC4_ESHKOL_ERR_WORKSPACE_TOO_SMALL` | Workspace smaller than planned size |
| `-7` | `ET_AC4_ESHKOL_ERR_NUMERIC` | Non-finite activation, gradient, loss, or parameter update (atomic no-op) |
| `-8` | `ET_AC4_ESHKOL_ERR_PROVIDER` | Underlying MOD5 provider error |
| `-9` | `ET_AC4_ESHKOL_ERR_CAPACITY` | All 64 handle slots occupied or heap allocation failed |
| `-10` | `ET_AC4_ESHKOL_ERR_INVALID_HANDLE` | Unknown, non-positive, destroyed, double-destroyed, or stale-generation handle |

Handles encode a 1-based slot index and a 24-bit per-slot generation counter
with an active magic tag (`0x41433445`). Reusing a slot after destruction bumps
its generation counter, so stale handles from earlier sessions remain rejected.

## Measured Workspace Savings & Parity (GQA `shape-row = 2`)

Verified in compiled Eshkol AOT (`tests/ac4/test_ac4_eshkol_public.esk`) on
`(N=2, T=3, Hq=4, Hkv=2, Dh=2)`:

| Depth | Policy | Stride `k` | Activation Peak (B) | Total Workspace (B) | Replay Forwards |
| ---: | --- | ---: | ---: | ---: | ---: |
| `L=3` | `NONE` | `0` | `6,912` | `11,712` | `0` |
| `L=3` | `EVERY_LAYER` | `0` | `3,456` | `8,256` | `3` |
| `L=3` | `SQRT_SEGMENTS` | `0` | `3,456` | `8,256` | `4` |
| `L=3` | `EVERY_K` | `2` | `3,456` | `8,256` | `4` |
| `L=3` | `EVERY_K_REPLAY_GRADIENTS` | `2` | `3,456` | `5,056` | `8` |
| `L=16` | `NONE` | `0` | `31,872` | `57,472` | `0` |
| `L=16` | `EVERY_LAYER` | `0` | `5,952` | `31,552` | `16` |
| `L=16` | `SQRT_SEGMENTS` | `0` | `4,224` | `29,824` | `28` |
| `L=16` | `EVERY_K` | `16` | `3,264` | `28,864` | `136` |
| `L=16` | `EVERY_K_REPLAY_GRADIENTS` | `16` | `3,264` | `4,864` | `272` |

Live 4-step training parity (`L=3, k=2, dropout=0.2, lr=0.035`):

- Every step's IEEE-754 binary64 loss bits and all `1,200` binary32 parameter
  weight bits match **bit-for-bit** between `NONE` (`11,712 B`, `0` replays)
  and `EVERY_K_REPLAY_GRADIENTS` (`5,056 B`, `8` replays/step).
- Setting `cap = peak - 1` (`3,455 B`) both before step 0 and before step 2
  returns `-5` (`ET_AC4_ESHKOL_ERR_ACTIVATION_LIMIT`) with untouched loss bits,
  replay count, and all `1,200` parameter bits; restoring `cap = 3,456 B` and
  retrying reproduces exact bit-for-bit parity with `NONE`.

## Verification Command

In the pinned Ubuntu 22.04 LLVM 21 / Eshkol `fe9dfd52` toolchain environment:

```bash
CC=clang-21 bash scripts/test-ac4-eshkol-public.sh
```

This checks:
1. Exact 15-symbol export audit on `ac4_eshkol_bridge.o` and C++17 header +
   archive linkage check.
2. Two fresh compilations of `tests/ac4/test_ac4_eshkol_public.esk` importing
   `lib/transformer/checkpointing.esk` (verified via `--emit-depfile`), with
   byte-identical ELFs, byte-identical stdout, and empty stderr.
3. ASan + UBSan + LSan (`detect_leaks=1:halt_on_error=1`) execution of the
   compiled Eshkol AOT object linked with sanitized C11 sources and
   `libeshkol-runtime.a`, with byte-identical stdout and empty stderr.
4. Zero `rg`/`docker`/`python3` dependency and unchanged `git status --porcelain`.

## Bounded Scope & Limitations

- CPU binary32 x86-64 only (inherits AC4 ABI 1.1 and MOD5 provider scope;
  round-to-nearest-even with standard x87/SSE control words required).
- Limited to the 4 verified AC4 shape rows (`0..3`) and `1 <= layers <= 16`.
- Fixed table capacity of `64` concurrent live sessions per process; not
  thread-safe for concurrent mutation of the global slot table.
- Public session step uses deterministic binary32 SGD against the deterministic
  internal GQA/MHA/MQA fixture; custom external tensor loading and O2 AdamW
  enrollment remain on the native C11 ABI (`test_ac4_o2_replay.c`).
