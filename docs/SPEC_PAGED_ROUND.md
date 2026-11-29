# Speculative decoding with paged K/V

`et_spec_paged_round_greedy_v1` and `et_spec_paged_round_stochastic_v1` in
`include/eshkol_transformer/spec_paged_round_abi.h` compose the accepted SPEC5
verifiers (`et_spec_verify_greedy_v1` and `et_spec_verify_sample_v1`) with the
PKV5 sequence ownership APIs in an opt-in C11/C++17 leaf.
`make build-spec-paged-round` builds
`build/spec_paged_round/libeshkol_transformer_spec_paged_round.a`, which exports
exactly `et_spec_paged_round_greedy_v1` and `et_spec_paged_round_stochastic_v1`.
Link that archive before the existing SPEC5 and PKV5 core archives and `-lm`.
The existing `scripts/build-spec-decode.sh` and `scripts/build-paged-kv.sh`
build those core archives without running Eshkol AOT tests.

## Common round contract

The caller supplies two distinct model-scoped paged pools and live parents at
the same token position. The caller binds each parent to the same token
prefix, and provides each producer's K/V for all `K` candidate tokens plus
`[K + 1, V]` target logits. Logit row `i` predicts the next token after the
parent and the first `i` candidate tokens. Each pool can have a different K/V
geometry. The per-side candidate layout is
`[K, num_layers, num_kv_heads, head_dim]` in binary32.

The coordinator forks both parents, stages the candidate suffixes, runs the
selected SPEC5 verifier, and truncates both children to the accepted length. If
there is a correction or bonus, the callback receives read-only views of the two
truncated children and the token and position to compute. It returns one K/V
token per model in caller-owned scratch that remains valid and unchanged until
the round returns. The round calls it once for a correction or bonus even if
that token is EOS. When EOS itself was accepted from the draft, truncation is
sufficient and callers can omit the callback (`recompute == NULL`).

On success both returned child IDs are caller-owned, and both child caches
contain the entire emitted suffix. Parents remain caller-owned. Callers can
publish new model state after success. The callback may stage private model
state and scratch. It must leave both pools and externally visible model state
untouched, return normally, and release the temporary prefix views when it
returns. Calls require exclusive use of both pools and disjoint backing storage
for the pools, round result, and caller inputs.

## Stochastic round contract (`et_spec_paged_round_stochastic_v1`)

`et_spec_paged_round_stochastic_v1` accepts
`et_spec_paged_round_stochastic_request_v1` and writes the standard
`et_spec_paged_round_result_v1`:

- **Draft and target logits**: `draft_logits` holds `[K, V]` finite binary32
  logits (`draft_logit_count == K * V`) where row `i` is the draft distribution
  that produced `draft_tokens[i]`. `target_logits` holds `[K + 1, V]` finite
  binary32 logits (`target_logit_count == (K + 1) * V`). `draft_logits`,
  `target_logits`, `draft_tokens`, and the request/result structs must be
  properly aligned and pairwise disjoint.
- **Sampling parameters (`et_spec_sampling_params_v1`)**:
  - `temperature`: finite binary64 `>= 0.0` (`+0.0` selects canonical greedy
    one-hot distributions; negative values and `-0.0` fail with
    `ET_SPEC_PAGED_ROUND_ERR_VERIFY` / `ET_SPEC_ERR_PARAM`; `NaN`/`Inf` and
    overflowing scaled logits fail with `ET_SPEC_ERR_NONFINITE`).
  - `top_k`: integer in `[1, V]` (otherwise `ET_SPEC_ERR_PARAM`).
  - `top_p`: finite binary64 in `(0.0, 1.0]` (`<= 0.0`, `-0.0`, or `> 1.0` fail
    with `ET_SPEC_ERR_PARAM`; `NaN`/`Inf` fail with `ET_SPEC_ERR_NONFINITE`).
  - `eos_token_id`: in `[0, V)` or `ET_SPEC_NO_EOS` (otherwise
    `ET_SPEC_ERR_TOKEN_RANGE`).
- **Explicit deterministic RNG (`et_spec_rng_state_v1`)**: `rng` supplies the
  SplitMix64 `(seed, counter)` state (`counter <= UINT64_MAX - (K + 1)`,
  otherwise `ET_SPEC_ERR_BOUNDS`). On success, `out->verification.rng_draws`
  and `out->verification.next_rng` report the exact SplitMix64 draws consumed
  and updated counter state, matching standalone `et_spec_verify_sample_v1`.
  Callers advance their own RNG state from `out->verification.next_rng` only
  after `ET_SPEC_PAGED_ROUND_OK`.

## Transactional rollback guarantees

Any error (argument/alignment error, prefix length mismatch, invalid sampling
parameters, non-finite draft/target logits or K/V, RNG counter overflow,
sequence or block pool exhaustion, or callback failure) leaves `*out`
byte-for-byte unchanged, leaves caller inputs (including `request->rng`)
untouched, and releases all temporary child sequence IDs and live block
references in both pools. Existing live sequences retain their exact lengths,
block tables, refcounts, and K/V contents so a subsequent retry succeeds
cleanly. Staging can increment cumulative CoW telemetry and write bytes that
remain in freed blocks. The returned `et_spec_paged_round_status_v1` identifies
the failing cache, verifier, or callback and preserves its underlying status
code.

## Verification

Run the combined greedy and stochastic gate with pinned Clang 21 inside
`eshkol-checked-promotion-llvm21:20260922`:

```bash
CC=clang-21 CXX=clang++-21 bash scripts/test-spec-paged-round.sh
```

`make test-spec-paged-round` (`scripts/test-spec-paged-round.sh`) runs:

- `scripts/build-spec-paged-round.sh` archive build and exact two-symbol audit
  (`et_spec_paged_round_greedy_v1`, `et_spec_paged_round_stochastic_v1`).
- `tests/spec_paged/test_spec_paged_round.c` (greedy): full acceptance, first
  and later rejection, all three EOS paths, malformed inputs and callback K/V
  spans, second-pool slot and block exhaustion, callback failure, and retry
  after a late second-pool append fails.
- `tests/spec_paged/test_spec_paged_round_stochastic.c` (stochastic): bitwise
  parity of emitted tokens, `rng_draws`, `next_rng`, and both models' child K/V
  pages against standalone SPEC5 (`et_spec_verify_sample_v1`) + PKV5 reference
  replay across full acceptance/bonus, first and mid-horizon rejection, all
  three EOS paths, `temperature = +0.0`, and chained multi-round decoding; plus
  negative tests for invalid sampling parameters (`temp < 0`, `-0.0`,
  `top_p <= 0`, `top_p > 1`, `top_k` bounds, `NaN`/`Inf`, scaled overflow),
  non-finite draft/target logits and K/V, RNG counter overflow, aliasing, pool
  exhaustion, callback failure, rollback verification, and clean retry.
- Optimized (`-O2` archive linkage) vs ASan/UBSan/LSan (`-O1 -g
  -fsanitize=address,undefined` with leak detection) output parity for both
  fixtures, plus C++17 (`-std=c++17`) header layout and linkage checks for both
  entry points.

## Scope and limitations

The API consumes caller-supplied CPU binary32 logits and K/V within SPEC5
bounds (`1 <= K <= 16`, `2 <= V <= 4096`) and default IEEE-754 round-to-nearest
FP environment. The [live G3-C4 witness](SPEC_LIVE_MODEL_WITNESS.md) supplies
private draft and target producers and a recompute callback within its bounded
CPU-f32 fixture. GPU support and public generation dispatch remain outside this
leaf.
