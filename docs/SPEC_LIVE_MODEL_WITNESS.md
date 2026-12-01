# Speculative decoding with live G3-C4 model forwards

`make test-spec-live-model` runs two opt-in native C11 witnesses that exercise
[`et_spec_paged_round_greedy_v1`](SPEC_PAGED_ROUND.md)
(`tests/spec_live/test_spec_live_model.c`) and
[`et_spec_paged_round_stochastic_v1`](SPEC_PAGED_ROUND.md)
(`tests/spec_live/test_spec_live_model_stochastic.c`) with real draft and
target forwards from the private G3-C4 CPU-f32 model. Each model has one layer,
two K/V heads of width two, a 256-token vocabulary, four total positions
(`CAPACITY = 4`), a separate paged pool (`block_size = 2`), and an
uninterrupted A2 control.

## Greedy witness (`tests/spec_live/test_spec_live_model.c`)

Each greedy case starts with one prompt token, uses a proposal horizon `K` of
one or two, and configures each pool with four physical blocks of two slots and
two live sequence slots.

The draft greedily proposes tokens from its own live logits. Both private
candidate producers start from their model's paged parent and forward those
tokens. The request carries each producer's contiguous binary32 K and V spans
of shape `[K,1,2,2]` and the target logits of shape `[K+1,256]`. The target row
at index zero follows the prompt; subsequent rows follow each candidate in
order. G3-C4 selects each proposal from the draft row that produced it; only
the initial prompt uses a one-hot token carrier.

The coordinator forks both parents, stages the candidates, verifies them, and
truncates its children. The callback reads the retained child prefixes by head
and position and checks that only the live prefix blocks remain. It stages the
copied K/V as `[1,2,length,2]` in the private A2 caches of two scratch
generators created before each attempt, forwards the correction or bonus using
the preceding target logit row, returns one `[1,2,2]` K/V token per model, and
saves the new logits in caller-owned scratch. The witness checks that the G3-C4
transport registry head stays unchanged across the coordinator call, then
closes both scratch generators. On success the coordinator returns both child
sequence IDs with the new K/V appended. Where capacity permits, the witness
uses the returned children and new target logits for a greedy continuation in
both models.

The independent controls drive each model using the target's greedy token at
every position. Both models' K/V and logits match the controls bit for bit at
the accepted prefix, correction or bonus, and continuation. The target's four
control rows also match an independent G3-C4 full-prefix forward. All greedy
G3-C4 frames preserve their RNG words, and SPEC5 reports zero draws. Prompt
anchors retain their K/V through copy-on-write.

In the late rejection case, the callback finishes both real forwards and
returns an injected error (`-17`). The witness checks the result bytes, both
parent block tables and K/V, and all physical block refcounts before retrying
the same request successfully. Cumulative copy-on-write telemetry counts both
attempts. All cases verify pool accounting through final cleanup.

The target uses seed 1729 and prompt token 71. Draft seed 38 agrees on the
first proposal and diverges on the second. Full two-proposal acceptance uses a
separately initialized draft with the target seed.

| Case | Proposed | Accepted | Emitted | Continuation forwards per model |
| --- | ---: | ---: | ---: | ---: |
| Late rejection | 2 | 1 | 2 | 1 |
| Bonus and continuation | 1 | 1 | 2 | 1 |
| Full acceptance | 2 | 2 | 3 | 0 |

## Stochastic witness (`tests/spec_live/test_spec_live_model_stochastic.c`)

The stochastic live witness drives real G3-C4 draft (seed 38 or matching seed
1729) and target (seed 1729) forwards through
`et_spec_paged_round_stochastic_v1`, sampling each live draft proposal with
`et_spec_sample_token_v1` and forwarding each chosen token through G3-C4 using
a one-hot carrier so G3-C4's private RNG words stay unchanged and SplitMix64
counter state is owned exclusively by SPEC5.

Across varied `(temperature, top_p, top_k)` settings and deterministic
SplitMix64 `(seed, counter)` states, the witness verifies:

- **Single-round stochastic outcomes**:
  - Matching weights (`q == p`, `T = 0.80, top_p = 0.90, top_k = 32`):
    guaranteed full accept + bonus (`proposed = 2, accepted = 2, emitted = 3,
    draws = 3`).
  - Distinct weights (`q != p`): full accept + bonus (`T = 0.75, top_p = 0.90,
    top_k = 64`), mid-draft rejection + correction + continuation (`T = 1.15,
    top_p = 0.85, top_k = 48`), first-token rejection + correction + 2-step
    continuation (`T = 0.50, top_p = 0.95, top_k = 16`), and greedy limit
    (`temperature = +0.0, top_p = 1.0, top_k = 256`).
- **All EOS stopping and truncation paths**:
  - Early draft EOS accepted at position 0 (`recompute == NULL`, truncates
    rejected candidate 1, `draws = 1`, callback skipped).
  - Final draft EOS accepted at position 1 (`recompute == NULL`, bonus draw
    skipped, `draws = 2`, callback skipped).
  - EOS emitted as rejection correction (`recompute` invoked once for the EOS
    token).
  - EOS emitted as bonus token (`recompute` invoked once for the EOS token).
- **Chained multi-round decoding**:
  - Distinct weights 2-round chain: Round 1 (`K = 1`, rejection -> length 2
    exact full-block boundary) followed by Round 2 chained from Round 1 child
    sequence IDs and `r1.verification.next_rng`, asserting zero-CoW block
    sharing (`shared_blocks == 1, cow_copies == 1`) and exact cumulative
    SplitMix64 counter advancement.
  - Matching weights 2-round chain reaching full `CAPACITY = 4`: Round 1
    accept + bonus (length 3) followed by Round 2 chained draft EOS with
    `recompute == NULL` (length 4).
- **Bitwise parity**: Every case asserts bitwise equality of emitted tokens,
  `accepted_count`, `emitted_count`, `rejected`, `eos_hit`, `rng_draws`, and
  `next_rng` against standalone `et_spec_verify_sample_v1`; bitwise equality of
  committed paged K/V and post-round/continuation logits against uninterrupted
  live A2 controls for both models; and bitwise equality of committed dense
  logit rows `[0 .. committed_len - 1]` against independent G3-C4 full-prefix
  forwards (`et_g3c4_private_full_prefix_forward_v1`) for both target and
  draft.
- **Negative tests, transactional rollback, and clean retry**: On live G3-C4
  draft/target state, exercises invalid sampling parameters (`temperature < 0`,
  `-0.0`, `NaN`, `±Inf`, subnormal `DBL_TRUE_MIN` scaled overflow; `top_p <= 0`,
  `-0.0`, `> 1`, `NaN`, `Inf`; `top_k == 0`, `top_k > V`; out-of-range
  `eos_token_id`; SplitMix64 counter overflow), injected non-finite draft and
  target logits (`NaN`, `±Inf`), target sequence-slot exhaustion
  (`ET_PAGED_KV_ERR_OOM_SEQS`), mid-staging target block exhaustion
  (`ET_PAGED_KV_ERR_OOM_BLOCKS`), and live recompute-callback failure (`-17`).
  Each failure asserts byte-identical `*out` sentinel, caller `request.rng`,
  parent block tables, parent K/V, all physical block refcounts, and G3-C4
  transport registry head; freeing blockers and clearing the injected callback
  error then retries the exact same request to success with full bitwise
  parity.

## Verification

`make test-spec-live-model` (`scripts/test-spec-live-model.sh`) compiles both
witnesses with strict C11 flags and compares stdout across two `-O2` runs and
two `-O1 -g -fsanitize=address,undefined` runs (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`,
`UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`):

```bash
CC=clang-21 CXX=clang++-21 make test-spec-live-model
```

Pinned Ubuntu 22.04.5 LTS / Clang 21.1.8 replay inside
`eshkol-checked-promotion-llvm21:20260922` (`sha256:f31d1db76958339e...`,
matching the `SPEC_PAGED_ROUND` gate) passed both witnesses with byte-identical
stdout across `-O2`, repeat `-O2`, and ASan/UBSan/LSan (`detect_leaks=1`):

- Greedy witness: late rejection (`2/1/2`, 1 continuation), callback rollback
  and retry, bonus and continuation (`1/1/2`, 1 continuation), and full
  acceptance (`2/2/3`, 0 continuation).
- Stochastic witness: matching and distinct full accept + bonus (`2/2/3`, 3
  draws), all four EOS paths (bonus token `2/2/3` / 3 draws, early draft with
  `NULL` recompute `2/1/1` / 1 draw, final draft with `NULL` recompute `2/2/2`
  / 2 draws, and rejection correction `2/1/2` / 3 draws), mid-draft rejection +
  correction (`2/1/2`, 3 draws, 1 continuation), first-token rejection +
  correction (`2/0/1`, 2 draws, 2 continuations), `temperature = +0.0` greedy
  limit (`2/1/2`, 3 draws, 1 continuation), both chained 2-round sequences
  (full capacity `total_len=4, total_draws=3` and distinct `total_len=3,
  total_draws=4`), and transactional parameter/nonfinite/pool/callback rollback
  with clean retry.

## Scope and limitations

Both witnesses remain an opt-in local gate using the in-process C round ABI
over the bounded G3-C4 CPU-f32 fixture (`CAPACITY = 4`, `VOCAB = 256`,
`K in {1, 2}`), copying K/V between PKV5 and A2 for private attention. Hosted
CI admission, public generation dispatch, direct paged attention kernels,
larger production sequence lengths, accelerator execution, and throughput
remain outside this gate.
