# PA4-Wider (`reference` + `online`) + MOD5 + O2 AdamW Witness

This document records the Wave 4 standalone C11 witness
([tests/pa4/test_pa4_wider_mod5_o2.c](../tests/pa4/test_pa4_wider_mod5_o2.c)),
driven by
[scripts/test-pa4-wider-mod5-o2.sh](../scripts/test-pa4-wider-mod5-o2.sh).
It exercises a genuine two-layer (`L = 2`) dense CPU-f32 GQA Transformer block
at an admitted wider PA4-Wider shape, dispatching attention through both K1
PA4-Wider providers (`pa4-wider.cpu-f32.reference` and
`pa4-wider.cpu-f32.online`), RMSNorm and SwiGLU through MOD5 K1
(`mod5.cpu-f32.serial`), and parameter updates through the native O2 AdamW
optimizer and atomic F32 gradient plan.

## Admitted Model and Tensor Geometry

| Dimension / Quantity | Value |
|---|---|
| Layers (`L`) | `2` |
| PA4-Wider request shape `[N, Hq, Hkv, Tq, Tk, Dh]` | `[1, 4, 2, 16, 16, 8]` (GQA `4Q/2KV`) |
| Model width `D = Hq * Dh` / KV width `Hkv * Dh` | `32` / `16` |
| FFN width `F` | `64` |
| MOD5 RMSNorm tensor shape `[N, T, D]` | `[1, 16, 32]` (`epsilon = 0.125f`) |
| MOD5 SwiGLU tensor shape `[N, T, F]` | `[1, 16, 64]` |
| Parameters | `18` tensors (`9` per layer: `gamma1`, `Wq`, `Wk`, `Wv`, `Wo`, `gamma2`, `Wgate`, `Wup`, `Wdown`; `18,560` f32 scalars) |
| Input / target elements | `512` f32 scalars (`[1, 16, 32]`) |
| O2 moments | `36` moment tensors (`exp_avg`, `exp_avg_sq` for all `18` parameters) |
| Selective causal mask | Strict causal positions `0..15`, plus selective mask (`mask[t, 1] = 0` for `t >= 6`) |

Before execution, the witness checks K1 capability admission and exact
implementation names for every dispatched operation:

- `kernel.rmsnorm` (`rmsnorm.forward`, `rmsnorm.backward`) -> `mod5.cpu-f32.serial`
- `kernel.swiglu` (`swiglu.forward`, `swiglu.backward`) -> `mod5.cpu-f32.serial`
- `kernel.causal-attention` (`causal-attention.forward`, `causal-attention.backward`) -> `pa4-wider.cpu-f32.reference` and `pa4-wider.cpu-f32.online`

All six capabilities must report `ET_KERNEL_CAPABILITY_VERIFIED` and
`deterministic == 1`.

## Numerical Gradient Verification (Central Differences)

Every input coordinate (`512` elements) and every scalar parameter across all
`18` tensors (`18,560` elements) is checked by central finite differences
(`19,072` coordinates per provider) with exact binary32 perturbation
`eps = 2^-10 = 9.765625e-4`, `atol = 2.0e-5`, and `rtol = 5.0e-3`
(`abs_err <= atol + rtol * |num|`), requiring finite analytical/numerical
gradients and nonzero per-parameter gradient activity (`> 1.0e-4`).

Measured results in the pinned Ubuntu 22.04 / LLVM 21.1.8 container
(`eshkol-checked-promotion-llvm21:20260922`, `clang-21`, `-O2` and
ASan+UBSan+LSan):

| Provider | Coordinates checked | Max abs error | Max rel error (`|num| >= 1e-4`) | NaN/Inf count |
|---|---:|---:|---:|---:|
| `pa4-wider.cpu-f32.reference` | `19,072` | `4.36756267e-07` | `0.00309939637` | `0` |
| `pa4-wider.cpu-f32.online` | `19,072` | `4.81280985e-07` | `0.00306349972` | `0` |

## Step-1 Online Backward Bitwise Parity

When `pa4-wider.cpu-f32.online` runs backward on the exact forward activations
and upstream `dO` produced by `pa4-wider.cpu-f32.reference`, all `21,120`
32-bit float words (`2 * 1,024` attention gradients `dQ/dK/dV`, `512` input
gradients `dx`, and `18,560` parameter gradients across all `18` tensors) match
`pa4-wider.cpu-f32.reference` bit for bit (`diff_words = 0`).

## 4-Update Live O2 AdamW Trajectory (`reference` vs `online`)

Both arms start from identical weights and run `4` live updates through the
native O2 AdamW optimizer (`ET_O2_SCHEDULE_LINEAR`, `warmup = 2`, `total = 6`,
`min_ratio = 0.25`, `lr = 1/256`, `beta1 = 0.875`, `beta2 = 0.96875`,
`eps = 2^-20`, `weight_decay = 0` on RMSNorm gammas and `1/128` on linear
weights) using `et_f32_gradient_plan_prepare_v1` / `commit` / `release`,
`et_o2_optimizer_step_v1`, and `et_o2_optimizer_zero_grad_v1`.

Verified invariants per arm:

- Schedule factor progresses deterministically across updates: `0.5 -> 1.0 -> 0.8125 -> 0.625 -> 0.4375`.
- All `36` optimizer moment tensors remain finite and nonzero (`exp_avg_sq >= 0`).
- MSE loss decreases strictly monotonically across all `4` updates:
  - `reference`: `0.0440777076 -> 0.042497885 -> 0.0398967815 -> 0.0377044113 -> 0.035878146`
  - `online`: `0.0440777076 -> 0.0424978852 -> 0.0398967814 -> 0.0377044113 -> 0.0358781458`

Measured maximum discrepancies between the `reference` and `online` arms across
all `4` updates and the post-update-4 forward evaluation:

| Quantity | Max abs diff | Max rel diff | Asserted abs bound |
|---|---:|---:|---:|
| Forward outputs | `8.94069672e-08` | `0.000108717973` | `<= 1.0e-5` |
| MSE losses | `2.13801782e-10` | `5.95910897e-09` | `<= 1.0e-6` |
| Attention gradients (`dQ/dK/dV`) | `1.26419764e-10` | `0.00623484586` | `<= 1.0e-5` |
| Parameter gradients | `5.60248736e-10` | `0.00339904079` | `<= 1.0e-5` |
| Updated parameter weights | `1.41561031e-07` | `0.00041115947` | `<= 1.0e-4` |
| Optimizer moments (`exp_avg`, `exp_avg_sq`) | `1.30967237e-10` | `0.00415800416` | `<= 1.0e-5` |

## Boundary Failure Atomicity

In both the `reference` and `online` arms (`6` injected faults total), the
witness injects PA4-Wider boundary faults mid-trajectory before retrying the
exact same batch:

1. Before update 2 (`u = 1`): malformed mask byte (`2`) in layer 1 forward
   (`causal-attention.forward`).
2. Before update 3 (`u = 2`): non-finite upstream gradient (`NAN` in `dO[0]`)
   in layer 1 backward (`causal-attention.backward`).
3. Before update 3 (`u = 2`): malformed mask byte (`2`) in layer 0 backward
   after layer 1 backward completes (`causal-attention.backward`).

For every fault, the witness asserts:

- Exact K1 rejection (`ET_KERNEL_ERROR_INVALID_ARGUMENT`,
  `ET_KERNEL_CODE_INVALID_BUFFER`, exact failing operation string).
- Canary-filled attention output / gradient buffers remain byte-identical.
- Linker `-Wl,--wrap` counters on `et_f32_gradient_plan_prepare_v1` and
  `et_o2_optimizer_step_v1` record `0` calls on every rejection and `+1` on
  every accepted update (`8/8` total across the two 4-update arms).
- Gradients remain absent (`et_o2_optimizer_require_absent_gradients_v1 == 0`)
  and full O2 state (all `18` parameter tensors, `36` moment tensors, options,
  completed update counter, and schedule factor) is byte-for-byte unchanged.
- The immediate same-batch retry succeeds and advances the trajectory cleanly.

## Verification Command

```bash
CC=clang-21 bash scripts/test-pa4-wider-mod5-o2.sh
```

The script compiles with strict C11 flags (`-std=c11 -Wall -Wextra -Werror
-Wpedantic -ffp-contract=off -fexcess-precision=standard -frounding-math
-fno-fast-math -fno-lto -fstack-protector-all`), runs the optimized binary
twice and an ASan+UBSan+LSan binary once (`ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1`),
verifies empty stderr and byte-identical stdout across all three runs, requires
no `rg`/`docker`/Python/Eshkol dependencies, and cleans up its temporary
directory on exit without writing inside the repository tree.

## Bounded Scope and Limitations

- Covers dense CPU-f32 serial execution at admitted wider shape
  `[1, 4, 2, 16, 16, 8]` (`L = 2`, `D = 32`, `F = 64`) on x86-64 IEEE binary32
  with round-to-nearest and FP contraction disabled.
- Exercises the native C11 K1 + O2 component integration boundary directly; it
  does not alter frozen A2 or PA4-Wider production sources, does not qualify
  Eshkol AOT compilation or checkpoint save/reload (C2/TR3), and makes no
  claims regarding GPU execution, mixed precision, sequence lengths `> 64`, or
  production throughput.
