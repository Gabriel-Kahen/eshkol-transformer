# PA4-Wider CPU-f32 causal attention

PA4-Wider is an opt-in pair of K1 ABI 1.0 providers. Link
`build/pa4_wider/libeshkol_transformer_pa4_wider.a` and obtain the descriptor
with `et_pa4_wider_ref_provider_v1()` or `et_pa4_wider_online_provider_v1()`.
A K1 resolver can return either descriptor when asked for the K1 provider
symbol. Each descriptor publishes the verified, deterministic
`kernel.causal-attention` capability with `causal-attention.forward` and
`causal-attention.backward`.

## Tensor and validation contract

The request shape is `[N,Hq,Hkv,Tq,Tk,Dh]`. Supported extents are
`N=1..2`, `Hq=1..4`, `Hkv=1..Hq` with `Hq % Hkv == 0`,
`Tq=1..64`, `Tk=1..64` and `Dh=1..16`. K1 advertises eight ranges, one
for each permitted head pair. MHA uses `Hq == Hkv`, GQA shares a KV head
within each group of `Hq/Hkv` adjacent query heads, and MQA uses one KV
head. Batches have common allocated extents. Positions and the dense mask
supply per-batch and per-query admission for rectangular, padded or
selectively masked work.

| Role | Order | Shape | Dtype |
|---|---:|---|---|
| Q | Input 0 | `[N,Hq,Tq,Dh]` | f32 |
| K | Input 1 | `[N,Hkv,Tk,Dh]` | f32 |
| V | Input 2 | `[N,Hkv,Tk,Dh]` | f32 |
| Query positions | Input 3 | `[N,Tq]` | i64 |
| Key positions | Input 4 | `[N,Tk]` | i64 |
| Keep mask | Input 5 | `[N,Tq,Tk]` | bool (one byte) |
| dO | Backward input 6 | `[N,Hq,Tq,Dh]` | f32 |
| O | Forward output 0 | `[N,Hq,Tq,Dh]` | f32 |
| dQ | Backward output 0 | `[N,Hq,Tq,Dh]` | f32 |
| dK | Backward output 1 | `[N,Hkv,Tk,Dh]` | f32 |
| dV | Backward output 2 | `[N,Hkv,Tk,Dh]` | f32 |

All views are CPU, dense row-major, naturally aligned, zero-offset and
exactly sized. Query and key positions each increase strictly within a
batch and lie in `[0,16777215]`. A key is admitted if its mask byte is 1
and its position is at most the query's position. Mask bytes are 0 or 1.
An empty row produces positive zero and contributes no gradients. K and V
must be disjoint. Outputs must be disjoint from each other, all inputs, and
live K1 metadata, including descriptor extensions, table padding, shape
arrays, and strings through their terminator.

Callers provide addressable descriptors, buffers, and NUL-terminated
strings. The K1 dispatcher's diagnostic argument occupies separate
storage because K1 can write it before the provider callback. Direct
provider validation also checks the diagnostic against borrowed spans it
can identify and avoids writing through a detected alias. On failure
output buffers are untouched. Successful validation leaves output buffers
untouched until invocation. Direct invocation requires a successful
validation of the same provider and operation. Keep inputs, descriptors
and floating-point controls fixed between validation and invocation.
Each output is overwritten on invocation.

Malformed call, request and first tensor-view prefixes remain protected
from a direct diagnostic write even when their advertised sizes are too
short. The first tensor view and its borrowed buffers must still be
addressable when the table's advertised byte span or stride is malformed.
Later views are inspected only when their full v1.0 prefix is within the
advertised table span.

Both providers require x86-64 IEEE binary32, round-to-nearest, masked FP
exceptions, and gradual underflow. Validation checks x87 and MXCSR
controls and scans every floating input for finiteness, including masked
elements. For input magnitudes up to `2^20`, bounded dimensions prove
finite score, accumulator and gradient arithmetic. This fast preflight
uses integer scans and leaves the floating-point environment untouched.
For larger finite inputs, validation repeats the selected arithmetic on
stack scratch, rejects nonfinite scores or accumulations, and restores
the floating-point environment and `errno` before returning. A negative
infinite shift from subtracting two finite extremes is permitted as a
zero exponential weight. Invocation can raise normal masked floating-point
status flags or set `errno` via libm.

## Forward and backward arithmetic

Dot products accumulate in increasing head-dimension order in binary32.
The score is the dot product times `1 / sqrtf(Dh)`. The reference
forward computes the row maximum, then the denominator
`sum(expf(score - maximum))`, then the sum of normalized weights times
V. It recomputes scores across the three passes.

Online forward reads each admitted key once. It maintains a running
maximum `m`, denominator `l`, and unnormalized vector numerator `acc`.
For a new maximum `s`, it applies `a = expf(m - s)`, updates
`l = a*l + 1` and `acc = a*acc + V`, then sets `m = s`. For other
scores it adds `w = expf(s - m)` to `l` and `w*V` to `acc`.
The first key starts a fresh row. The result is `acc/l`. Forward uses
one 16-float accumulator and constant scalar state with respect to `Tk`.

Backward evaluates `dp = dot(dO,V)`, `mean = sum(p*dp)` and
`ds = p*(dp-mean)`. It adds `ds*scale*K` to dQ,
`ds*scale*Q` to dK and `p*dO` to dV. Reference backward recomputes
row probabilities and upstream/value dot products. Online backward
reuses one 64-float array for scores, weights and probabilities and one
64-float array for `dp`. It computes each admitted Q/K dot, exponential
and dO/V dot once per row, then visits the cached terms once to write all
three gradients. It uses the same max-shifted softmax and addition
order as reference backward. Each dQ element sums in key order. Each
dK and dV element sums in query-head, then query-position order.
The exact backward preflight for large inputs uses a single KV head
tile with two arrays of `64*16` floats and one dQ row. Invoke writes
dK and dV directly. There is no heap allocation or probability matrix
in provider invocation or validation.

Online's unnormalized numerator can overflow for extreme finite V even
when normalized reference arithmetic can return a finite output. In that
case online validation rejects the call. There is no numerical fallback.
The CPU kernels are serial and dense and take
`O(N*Hq*Tq*Tk*Dh)` time. This evidence covers the listed CPU-f32 component
only. GPU, mixed precision, arbitrary head widths, sequences longer than
64, and training or deployment performance are outside its scope.

## Numerical verification

`make test-pa4-wider` runs `scripts/test-pa4-wider.sh` as an opt-in repository
gate. The optional `MOD5/MP4/PA4-Wider provider diagnostic` also runs it on
the exact head of a `codex/mod5-*` pull request; hosted qualification of the
combined candidate is pending. The script runs K1 direct and dispatched conformance,
forward/backward comparison against an independent f64 oracle, central
finite differences, C++17 ABI/linkage, and a conformance rerun under
ASan, UBSan and LSan. The gradient objective is the dot product of the
f32 output with dO, accumulated in f64. It uses symmetric perturbations
of `2^-4` and `2^-5` with Richardson extrapolation to reduce the
truncation term while keeping f32 rounding noise manageable. The test
samples Q, K and V on the six benchmark shapes and checks every
coordinate on an additional odd-width rectangular MHA shape.

### Supported numerical results

Ubuntu 22.04.5 LTS and Clang/Clang++ 21.1.8 passed 36,016 paired output
comparisons and 1,404 central gradient checks in both regular and
sanitized builds. Maximum absolute central-difference discrepancies
were `1.7204181252360173e-05` for reference and
`1.0862701325702745e-05` for online. Maximum absolute error against
the f64 oracle was `1.0550322866453854e-06` for either provider,
including gradients. C++17 linkage, the archive export and dependency
audit, all five Python isolation tests, all five predecessor pin tests,
and CI topology passed.

| Shape `[N,Hq,Hkv,Tq,Tk,Dh]` | O max abs | O max relative | O max ULP distance |
|---|---:|---:|---:|
| `[1,4,2,8,8,8]` | 5.9604644775390625e-08 | 2.3134430617173222e-05 | 208 |
| `[1,4,2,16,16,16]` | 1.1920928955078125e-07 | 0.00012960235640648013 | 1452 |
| `[1,4,2,32,32,16]` | 1.1920928955078125e-07 | 0.00015401738362243075 | 2173 |
| `[1,4,2,64,64,16]` | 1.1920928955078125e-07 | 0.00020985213026546016 | 1891 |
| `[2,4,2,16,32,16]` | 8.9406967163085938e-08 | 0.00047295070051983629 | 5775 |
| `[1,4,1,32,32,16]` | 1.1920928955078125e-07 | 0.00012960235640648013 | 1452 |
| `[2,3,3,5,7,3]` | 5.9604644775390625e-08 | 2.875356735925704e-06 | 30 |

The table compares online and reference. Relative error divides the
absolute difference by the larger magnitude and is zero for two zeros.
ULP distance counts representable binary32 steps, treating both zeros
as equal. Rescaling and normalizing at different points affect f32
rounding. Near cancellation, even a small absolute difference spans
many ULPs. The observed maxima apply to these fixtures. Conformance
and benchmark parity use `3e-7 + 3e-6 * max(abs(ref),abs(online))`
as an absolute error threshold. Every tested dQ, dK and dV matched
bit for bit.

## Native M3T dispatch and O2 AdamW diagnostic

`make test-pa4-wider-m3t` (`scripts/test-pa4-wider-m3t.sh`) runs two native
diagnostic binaries with an isolated linker override (`-Wl,--wrap=et_a2_kernel_provider_v1`)
for A2 provider discovery in both optimized (`-O2`) and sanitized
(`-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`, with LSan)
builds. Each process explicitly selects `a2`, `reference`, or `online`, and
verifies `attention_resolutions == 1` and the K1 implementation name
(`a2.cpu-f32.serial`, `pa4-wider.cpu-f32.reference`, or
`pa4-wider.cpu-f32.online`) for both `causal-attention.forward` and
`causal-attention.backward`. All three selections use the same M3T owner,
workspace, and role transport source and the same N3K and N2 providers. The
linker override exists only in the diagnostic executables.

### Three-way M3T transport diagnostic (`tests/pa4_wider/m3t_dispatch.h`)

Two token pairs (`{65, 66}` and `{255, 0}`) run full forward and reverse calls
on seed-1729 initialized parameters with a different nonzero logit cotangent per
pair. The diagnostic compares all 512 logits, 32 attention output and
derivative values (`AH`, `DQH`, `DKH`, `DVH`), and 1,184 elements of the 14
parameter VJPs per pair (3,456 f32 values total). It injects a malformed mask
at the attention boundary in each phase, then checks the K1 error, complete
slot bytes and readiness, active owner, released tensor borrows, successful
retry, and workspace reset and release. `reference` must match `a2` bitwise;
`online` must match `a2` within `3e-7 + 3e-6 * max(|a|, |b|)`.

### Multi-step M3T + O2 AdamW online qualification (`tests/pa4_wider/test_pa4_wider_m3t_online.c`)

Four closed-loop training updates run on seed-1729 initialized M3T parameters
over token pairs `{65, 66}`, `{255, 0}`, `{12, 137}`, and `{200, 42}` with the
coupled quadratic-linear logit objective
`L(Z) = sum_j (0.125 * Z[j]^2 + c_t[j] * Z[j])` (`dZ[j] = 0.25 * Z[j] + c_t[j]`,
where `c_t[j]` is `-0.5` when `(j + t) % 3 == 0` else `0.25`). Each step commits
all 14 M3T parameter VJPs through `et_f32_gradient_plan_*` into an O2 AdamW
optimizer (`ET_O2_CLIP_NONE`, `ET_O2_SCHEDULE_LINEAR`, `warmup_updates=2`,
`total_updates=4`, `minimum_ratio=0.25`, `lr=0.015625`, `beta1=0.875`,
`beta2=0.96875`, `epsilon=1e-5`, `weight_decay=0.015625`), steps O2, clears
gradients, and feeds the updated weights into the next M3T step.

Contract checks performed per provider:

- **Three-way parity**: `reference` matches `a2` bitwise across all 21,120 f32
  values (4 steps × 512 logits, 32 attention values, 1,184 parameter VJPs,
  1,184 O2 updated weights, 1,184 `exp_avg` moments, 1,184 `exp_avg_sq`
  moments) plus update counters and schedule factors. `online` matches `a2`
  exact update counters/schedule factors and within `3e-7 + 3e-6 * max(|a|, |b|)`
  on every f32 value.
- **Online central finite differences**: On steps 0 and 3 (initial and
  O2-updated weights), Richardson-extrapolated central differences
  (`h = 2^-4, 2^-5`) verify all 24 `(QH, KH, VH)` attention coordinates
  directly through `runtimes[2]` (48 checks, threshold `4e-5 + 3e-4 * |grad|`)
  and all 64 attention-projection parameter coordinates (`W_K`, `W_O`, `W_Q`,
  `W_V`) end-to-end through the full M3T forward graph (128 checks, threshold
  `5e-4 + 1e-3 * |grad|`). The run also asserts both `online_forward` branches
  (running-maximum rescale and standard weight accumulation) are exercised.
- **Failure-atomic boundary rejection and clean retry**: On steps 0 and 2 in
  both forward and reverse phases, the harness injects malformed mask bytes
  (`keep[0]=2`), invalid request/tensor shapes (out-of-range `Tk=65`,
  indivisible heads `[1,3,2,2,2,2]`, rank 5, mismatched input/output view
  extents `[1,1,4,2]`, and direct provider `validate_call` shape rejection),
  non-finite inputs (`NaN`, `+Inf`, `-Inf` across `QH`, `KH`, `VH`, `DAH`), and
  absent-gradient O2 step calls. Each rejection verifies the exact K1/O2 error
  code, bitwise preservation of workspace slots/readiness, active owner, I2/O2
  live counts, weights, moments, update counter, and schedule factor, followed
  by clean retry.

### M3T + O2 diagnostic results, 2026-11-29

Pinned Clang 21.1.8 (`eshkol-checked-promotion-llvm21:20260922`) passed both
optimized (`-O2`) and ASan/UBSan/LSan builds with identical numerical results:

- Three-way M3T transport: `reference == a2` bitwise on all 3,456 f32 words;
  `online` vs `a2` met `3e-7 + 3e-6 * max(|a|, |b|)` everywhere: logits
  `0/1024` diffs (`max_abs=0`), attention `2/64` diffs
  (`max_abs=9.31322575e-10`, `max_rel=1.8143695e-07`, `ulps=2`), parameter VJPs
  `2/2368` diffs (`max_abs=3.7252903e-09`, `max_rel=7.61963107e-07`, `ulps=8`).
- Online central finite differences: 48/48 attention-boundary checks passed
  (`max_abs=4.63453242e-07`), 128/128 end-to-end M3T parameter checks passed
  (`max_abs=8.81945587e-05`); `online_forward` branch coverage `rescale=2`,
  `weight=6`.
- Three-way 4-step M3T + O2 AdamW: `reference == a2` bitwise across all 21,120
  f32 values and schedule/counter metadata; `online` vs `a2` met
  `3e-7 + 3e-6 * max(|a|, |b|)` everywhere:

| M3T + O2 category (4 steps) | Online differing words | Max abs vs A2 | Max rel vs A2 | Max ULP distance |
|---|---:|---:|---:|---:|
| Logits (`Z`) | `0 / 2048` | `0` | `0` | `0` |
| Attention (`AH`, `DQH`, `DKH`, `DVH`) | `16 / 128` | `2.38418579e-07` | `2.61118763e-06` | `32` |
| Parameter VJPs (14 tensors) | `35 / 4736` | `4.76837158e-07` | `5.6657395e-07` | `6` |
| O2 updated weights (14 tensors) | `8 / 4736` | `3.7252903e-09` | `3.7066553e-05` | `512` |
| O2 `exp_avg` moments | `29 / 4736` | `1.1920929e-07` | `2.25335838e-07` | `2` |
| O2 `exp_avg_sq` moments | `17 / 4736` | `4.76837158e-07` | `3.43908875e-07` | `4` |

This gate exercises the native M3T role transport harness at attention shape
`[1,2,2,2,2,2]` coupled directly to O2 AdamW. The Eshkol AOT schedule, full TR3
trainer loop, wider model shapes, and model throughput remain separate
qualification gates.

## Supported scaling measurement

The benchmark compares reference (A) and online (B) in the same
process, using identical tensor addresses, deterministic dyadic inputs,
strictly increasing positions, a selective mask, and a fully masked
query where the shape permits. Each case runs 12 pairs alternating AB
and BA. Each arm performs 15 warmups, zeros outputs, then times 100
iterations with `CLOCK_MONOTONIC`. A joint iteration executes forward
then backward with a fixed upstream gradient and disjoint outputs.

Dispatch includes K1 and provider validation plus execution. Invoke
uses the same immutable inputs after untimed dispatch and prevalidation.
Every timed arm is checked against its own untimed output bits and
against the reference tolerance. The benchmark prints all 432 pairs
and AB/BA ratio ranges. The table reports the lower median for each arm
in nanoseconds per iteration, as **reference / online**. It includes
loop and timer overhead. No samples were discarded.

The run used the `eshkol-r0-debug:20260928` image, digest
`sha256:68e2e292a255c9b42206e2298d12770aea7594ff9b82219460cb27ee28dbdc99`,
on an AMD Ryzen 7 3700X, Linux `7.2.7-1-cachyos`, with CPU affinity 6.
Clang compiled the benchmark and provider with `-O2 -ffp-contract=off`
and no LTO. CPU frequency and activity on the sibling thread were not
controlled.

| Shape | Forward dispatch | Forward invoke | Backward dispatch | Backward invoke | Joint dispatch | Joint invoke |
|---|---:|---:|---:|---:|---:|---:|
| `[1,4,2,8,8,8]` | 4405.78 / 2870.76 | 3316.51 / 1826.57 | 7542.95 / 4358.89 | 5920.96 / 2814.25 | 12142.30 / 7365.31 | 9275.35 / 4622.39 |
| `[1,4,2,16,16,16]` | 24755.39 / 14562.90 | 23398.91 / 13220.05 | 40800.91 / 20611.21 | 38611.85 / 18564.01 | 65687.96 / 35427.19 | 61840.14 / 31747.09 |
| `[1,4,2,32,32,16]` | 95331.94 / 54281.26 | 93209.11 / 52074.35 | 155524.84 / 77490.60 | 152536.96 / 73805.09 | 253672.24 / 132464.27 | 251847.46 / 127651.22 |
| `[1,4,2,64,64,16]` | 387360.14 / 218736.78 | 376681.63 / 207394.00 | 618024.11 / 301025.21 | 624034.34 / 297291.21 | 1010746.85 / 534023.32 | 991440.42 / 507921.07 |
| `[2,4,2,16,32,16]` | 133284.13 / 76187.33 | 128467.27 / 73187.21 | 218439.11 / 104172.56 | 218545.72 / 103003.83 | 352363.27 / 180321.71 | 360819.85 / 175654.03 |
| `[1,4,1,32,32,16]` | 98548.96 / 55412.70 | 96071.25 / 53482.93 | 156907.67 / 77814.82 | 152815.28 / 74588.59 | 252766.31 / 131583.90 | 247593.38 / 126980.74 |

At T=64, median online time was 47.17% lower for joint dispatch and
48.77% lower for joint invoke. The smallest online/reference median
ratio among the joint dispatch cases was 0.511749 and the largest
was 0.606583. All timed pairs in this run favored online. Across all
cases the observed pair ratios ranged from 0.373843 to 0.906043.
These are sample ranges from one machine and one input recipe.

Clang's static frame report showed 536 bytes for forward computation,
984 bytes for the backward head helper, 200 bytes for numeric validation,
and 8,376 bytes for the separately invoked large-input backward preflight.
These are function frames. They exclude called frames and are not
measurements of process memory. Two archive builds at the measured baseline (`5cb41d4a`) produced the same
SHA-256 `27a99413b0e47a08949b40f32e25c7ac4c8e496be47a4acf2a4ba9b0af616783`,
with provider source SHA-256
`b11a709b7c31d5b32e6988c599adad9d21034dcb60c4ba7d0d965b9a681f341e` and full run
log SHA-256
`cdb442ea7a39cbe15d07b7f7f55a81be3ace2a462f4a6642a1c446e01db15d76`. A subsequent
direct-validation alias-hardening commit updated `aliases_table`/`aliases_call`
only (provider source SHA-256
`f3685936bd208bb4696868a6f26b5eb1486a2e0ff6c95afe725784c4293e594e`, reproducible
archive SHA-256
`4c59b935e99b84b3401538d43f17c15675c62f5fee286c4149c3b0a97e1eaa91`) and
re-verified the full conformance, sanitizer, and 864-sample benchmark suite in
`eshkol-r0-debug:20260928`.

The subsequent malformed ABI-prefix and borrowed-buffer closure passed
36,016 paired comparisons and 1,404 central gradient checks in both regular
and ASan/UBSan/LSan builds with Clang 21.1.8, plus the archive symbol audit
and C++17 linkage check. The timing table above predates that closure. A
current-source benchmark was not completed because the shared measurement
lock remained occupied; these timings are not a performance claim for the
focused integration candidate.

### Reproduce

From the worktree root, bind-mount the worktree and shared Git directory.
The example uses the default user mapping of the measured rootless Docker
installation and pins CPU 6.

```bash
docker run --rm --network none --cpuset-cpus 6 \
  -v "$PWD:$PWD" \
  -v /home/gabe/eshkol-transformer/.git:/home/gabe/eshkol-transformer/.git:ro \
  -w "$PWD" -e PYTHONDONTWRITEBYTECODE=1 eshkol-r0-debug:20260928 \
  bash -ec 'CC=clang-21 CXX=clang++-21 bash scripts/test-pa4-wider.sh
    python3 -m unittest -v tests.q0.test_python_isolation
    python3 -m unittest -v tests.ci.test_attention_predecessor_pins
    bash scripts/check-ci-topology.sh'
```

## Paired A2 joint execution

`make test-pa4-wider-joint` links current A2, Wider reference and Wider
online into one executable. It runs the ten singleton CPU-f32 shapes in
A2's discovered K1 capability in lexicographic order. Each arm uses the
same Wider fixture inputs, mask and positions. The `[1,4,2,3,3,2]` case
also masks its last query row.

Each iteration dispatches forward, derives `dO[i] = 0.5 * O[i] + c[i]`
using that arm's output, and dispatches backward. The dyadic coefficients
come from fixture seed 101. This is the gradient of the separable test
loss `sum(O[i]^2 / 4 + c[i] * O[i])`. Forward and backward use the same
Q, K and V but disjoint output and gradient buffers.

The check compares every word of O, dO, dQ, dK and dV against A2. Wider
reference must match exactly. Wider online reports bit differences and
must meet the existing `3e-7 + 3e-6 * max(abs(A2), abs(online))` absolute
tolerance. Online backward must also match A2 bit for bit when it receives
the same A2 dO. For each arm, nonfinite dO on the empty query row must
fail backward with all four output buffers intact. Restoring dO must
reproduce the certified bits.

On an otherwise idle host, `taskset -c 6 bash scripts/test-pa4-wider-joint.sh
--time` checks all ten shapes before timing. For each shape it pairs A2
with Wider reference, then A2 with Wider online. Each matchup uses
12 pairs alternating AB and BA, with A2 as A. Each batch uses 100
warmup iterations and 1,000 timed iterations, and its final O, dO, dQ, dK
and dV must match that arm's checked bits. The timer includes both K1
dispatches, dO calculation, and loop and clock overhead. The script
prints all batch times, per-shape total-time ratios and order-specific
ranges, and fixed-mix total-time ratios. These times describe standalone
attention on the ten common shapes.

### Paired result, 2026-11-27

Regular and ASan/UBSan/LSan checks passed with Clang 21.1.8 and 22.1.8.
All 816 words matched between A2 and Wider reference. Online differed on
166 words and met the tolerance everywhere. Its largest absolute difference
was `1.1920929e-7` (dV). Online backward matched A2 on all 456 gradient
words with the same A2 dO.

The timing run used clean commit `1c2d88e442651e26cf5531912804273c78a0d825`
and tree `e202b7540981485a522e7889dc88de1d8b5df572` in the Ubuntu 22.04.5
image pinned above, with Clang 21.1.8, `-O2 -ffp-contract=off -fno-lto`,
and CPU affinity 6 on an AMD Ryzen 7 3700X running Linux
`7.2.7-1-cachyos`. The starting host load averages were 6.89, 7.93 and
7.75. CPU 6 and its SMT sibling CPU 14 were 16.0% and 11.9% busy in the
three-second pre-run sample. CPU 14 averaged 7.5% busy over the container
run. CPU frequency and other host activity were uncontrolled.
SHA-256 of the full timing log is
`4b961cb41868bbed3573251e18206fb7911cf208632698d662d4045a6b468830`.

| Shape `[N,Hq,Hkv,Tq,Tk,Dh]` | Reference / A2 | Online / A2 |
|---|---:|---:|
| `[1,2,2,1,1,1]` | 1.171337 | 1.068851 |
| `[1,2,2,1,2,1]` | 0.958145 | 0.914183 |
| `[1,2,2,1,2,2]` | 0.780393 | 0.738386 |
| `[1,2,2,2,2,1]` | 0.855047 | 0.765798 |
| `[1,2,2,2,2,2]` | 0.658684 | 0.607448 |
| `[1,4,2,1,1,2]` | 0.867875 | 0.746881 |
| `[1,4,2,3,3,2]` | 0.420940 | 0.369896 |
| `[2,4,2,1,3,2]` | 0.333920 | 0.285059 |
| `[2,4,2,2,3,4]` | 0.140967 | 0.098970 |
| `[2,4,2,3,3,2]` | 0.230341 | 0.172156 |
| Equal-count mix | 0.352313 | 0.294181 |

Ratios divide all Wider batch time by all A2 batch time in each matchup.
A2 was sampled separately for reference and online. All 240 pairs
contributed. Across individual pairs, reference/A2 ranged from 0.139554
to 1.330245 in AB and 0.138864 to 1.433661 in BA. Online/A2 ranged from
0.087413 to 1.191973 in AB and 0.082938 to 1.153703 in BA. Both Wider
variants took more total time on the smallest shape. The timing includes
the different provider preflights. A2 evaluates arithmetic during
preflight, while the bounded values in this fixture take the Wider
finite-scan path. These results characterize joint K1 dispatch on this
host and shape mix.

## Wider-sequence MOD5 block and O2 AdamW qualification

`make test-pa4-wider-scaling-o2` (`scripts/test-pa4-wider-scaling-o2.sh`)
builds and runs `tests/pa4_wider/test_pa4_wider_scaling_o2.c` against the
linked `libeshkol_transformer_pa4_wider.a` and `libeshkol_transformer_mod5.a`
archives at `-O2` (with repeat execution) and direct sources under
ASan/UBSan/LSan (`detect_leaks=1:halt_on_error=1`), requiring byte-identical
stdout across all three runs.

Each configuration composes a multi-head causal transformer block using K1
`MOD5` `kernel.rmsnorm` and `kernel.swiglu` tiled across verified MOD5 row
shapes (`[1,8,16]`, `[2,8,16]`, `[2,8,32]`, `[1,16,32]`, `[1,16,64]`), Q/K/V/O
and FFN dense projections, `PA4-Wider` (`reference` vs `online`) causal
attention, residual connections, an 8-way LM head (`W_LM`) with cross-entropy
loss, `I2` gradient plans, and 6-step linear-schedule `O2` AdamW updates
(`warmup=2`, `total=6`, `min_ratio=0.25`, `lr=0.015625`, `beta1=0.875`,
`beta2=0.96875`, `eps=2^-20`, `weight_decay=0.015625`).

### Qualification contract and measured results (pinned Clang 21.1.8)

The following measurements were verified on pinned Ubuntu 22.04.5 LTS / Clang
21.1.8 inside `eshkol-checked-promotion-llvm21:20260922`
(`sha256:f31d1db76958339e...`) across `-O2`, repeat `-O2`, and ASan/UBSan/LSan
(`detect_leaks=1:halt_on_error=1`) with byte-identical stdout, matching earlier
host Clang 22.1.8 compatibility runs to every reported digit.
`native/pa4_wider_attention_provider.c` required no changes.

- **Step-0 forward/backward contract**: Every element of attention `O`, block
  `logits`, `dQ/dK/dV`, all 10 block parameter gradients (`dW`), and f32 `loss`
  met the strict `3e-7 + 3e-6 * max(abs(ref), abs(online))` tolerance across
  all five shapes. Isolated `online` backward given `reference` `dO` matched
  `reference` `dQ`, `dK`, and `dV` bit-for-bit on every shape.
- **Online-softmax branch coverage**: Both online-softmax paths (running-max
  rescale and non-rescale) executed on every shape, including `T=16, 32, 64`.
- **Central finite-difference checks**: 912 Richardson-extrapolated two-step
  central finite-difference checks (`h = 2^-6, 2^-7`) across `T4_MHA`,
  `T8_GQA`, `T16_GQA`, and `T32_MQA` (84 full-block parameter/input coordinates
  plus 30 direct attention Q/K/V coordinates per provider per shape) passed
  with tolerance `3e-5 + 2e-3 * abs(analytic)`. Measured maxima across all 912
  checks: full-block `5.032e-06` (`reference`) / `5.212e-06` (`online`); direct
  attention Q/K/V `2.116e-06` (`reference`) / `2.985e-06` (`online`).
- **Multi-step O2 AdamW drift (6 steps)**: All five configs decreased loss,
  maintained identical `completed_updates` and linear `schedule_factor` bits,
  exercised nonzero `exp_avg`/`exp_avg_sq` on all 10 parameters, and stayed
  within `2e-5 + 2e-4 * max(abs(ref), abs(online))` across weights, moments,
  logits, gradients, and loss.

| Config | `[B,Hq,Hkv,T,T,Dh]` | Online branches (rescale / non-rescale) | Step-0 `O` max abs | 6-step `W` max abs / rel | 6-step `exp_avg` max abs | 6-step `exp_avg_sq` max abs | 6-step `loss` ref -> final (`diff`) |
|---|---|---:|---:|---:|---:|---:|---|
| `T4_MHA` | `[2,4,4,4,4,4]` | 132 / 156 | `2.980e-08` | `1.192e-07` / `2.992e-05` | `5.588e-09` | `4.657e-10` | `2.006391 -> 1.693543` (`0.000e+00`) |
| `T8_GQA` | `[2,4,2,8,8,4]` | 378 / 966 | `1.192e-07` | `1.192e-07` / `2.469e-04` | `6.519e-09` | `1.746e-10` | `2.014438 -> 1.758459` (`0.000e+00`) |
| `T16_GQA` | `[2,4,2,16,16,8]` | 1,235 / 4,525 | `1.192e-07` | `2.511e-06` / `2.606e-03` | `3.446e-08` | `3.783e-10` | `2.273187 -> 1.321107` (`2.384e-07`) |
| `T32_MQA` | `[2,4,1,32,32,8]` | 3,266 / 20,542 | `1.192e-07` | `1.952e-06` / `1.082e-03` | `7.101e-09` | `2.619e-10` | `2.343891 -> 1.768689` (`2.384e-07`) |
| `T64_GQA` | `[2,4,2,64,64,8]` | 8,678 / 88,090 | `1.788e-07` | `9.790e-06` / `5.950e-04` | `2.020e-08` | `1.746e-10` | `2.195042 -> 1.762881` (`0.000e+00`) |

- **Negative and failure-atomic boundary checks + clean retry**: At `T16_GQA`
  and `T64_GQA`, both `reference` and `online` injected 13 boundary faults
  after 2 active AdamW steps (malformed mask byte on forward/backward,
  out-of-bounds `T=65` on both direct `validate_call` and K1 dispatch for
  forward/backward, mismatched Q/K/V shapes, and `NaN`/`+Inf`/`-Inf` in
  `Q`/`K`/`V`/`dO`). Every fault rejected with structured K1 error metadata,
  left output sentinel bytes untouched, preserved live parameter bits,
  `ET_F32_GRADIENT_ABSENT` metadata, `O2` moments/options/counters/schedule,
  and `O2`/`I2` live object counts bit-for-bit, and clean retry matched an
  uninterrupted twin model bit-for-bit.

### Reproduce wider-sequence O2 qualification

```bash
CC=clang-21 CXX=clang++-21 make test-pa4-wider-scaling-o2
```

`make test-pa4-wider-scaling-o2` is an opt-in local gate for CPU-f32
`MOD5` + `PA4-Wider` (`T <= 64`, `Dh <= 16`) + `I2` + `O2` AdamW qualification.
Hosted CI admission, Eshkol AOT / TR3 trainer integration, `T > 64` scaling,
default A2/PA4 dispatch, and throughput benchmarking remain separate.
