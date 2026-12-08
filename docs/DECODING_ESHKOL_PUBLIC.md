# Wave 5 Public Eshkol Decoding Package (`transformer.decoding`)

This document describes the installed Eshkol-native Wave 5 public decoding package (`lib/transformer/decoding.esk`) and its opaque handle-owned C11 bridge (`include/eshkol_transformer/decoding_eshkol_bridge.h`, `native/decoding_eshkol_bridge.c`).

## Architecture and Files

- **Public Eshkol module**: `lib/transformer/decoding.esk` (`(require transformer.decoding)`)
- **C11 bridge header**: `include/eshkol_transformer/decoding_eshkol_bridge.h`
- **C11 bridge implementation**: `native/decoding_eshkol_bridge.c`
- **Compiled AOT test suite**: `tests/decoding/test_decoding_eshkol_public.esk`
- **Verification runner**: `scripts/test-decoding-eshkol-public.sh`

The bridge links directly against the existing Wave 5 native C11 implementations without modifying them:
`native/paged_kv.c`, `native/beam_search.c`, `native/constrained_decode.c`, `native/constrained_beam.c`, `native/spec_decode.c`, `native/spec_paged_round.c`, and `native/t2_bpe_trainer.c`.

## Handle Ownership and Fail-Closed Error Contract

- All native objects (PKV5 pools, CD5 DFAs, BCD5 constrained beams, and SPEC5 speculative round sessions) are stored in a bounded 64-slot handle table (`ET_DECODING_ESHKOL_MAX_HANDLES = 64`).
- Handles are positive 64-bit exact integers encoding a magic tag (`0x57`), domain kind, 16-bit monotonically incremented generation, and slot index.
- Invalid, zero, negative, wrong-kind, released, or double-freed handles fail closed with `decoding-err-invalid-handle` (`-1001`).
- Non-integer or malformed Scheme arguments fail closed before crossing the FFI boundary (`decoding-err-invalid-handle` or `decoding-err-invalid-arg`).
- Every successful handle creation increments the process-wide live handle counter (`decoding-live-handles`); every successful destroy decrements it. Clean teardown requires `(decoding-live-handles) == 0`.

### Exported Status Constants

| Scheme Symbol | C Constant | Value | Meaning |
| --- | --- | --- | --- |
| `decoding-ok` | `ET_DEC_OK` | `0` | Success |
| `decoding-err-invalid-handle` | `ET_DEC_ERR_INVALID_HANDLE` | `-1001` | Invalid, wrong-kind, released, or double-freed handle |
| `decoding-err-invalid-arg` | `ET_DEC_ERR_INVALID_ARG` | `-1002` | Invalid argument, shape, range, or duplicate/malformed choices |
| `decoding-err-capacity` | `ET_DEC_ERR_CAPACITY` | `-1003` | Handle table, sequence table, or sequence capacity exhausted |
| `decoding-err-state` | `ET_DEC_ERR_STATE` | `-1004` | Operation disallowed in current object state |
| `decoding-err-nomem` | `ET_DEC_ERR_NOMEM` | `-1005` | Host allocation failure |
| `decoding-err-oom-blocks` | `ET_DEC_ERR_OOM_BLOCKS` | `-1006` | Paged-KV physical block exhaustion (rollback-safe) |
| `decoding-err-nonfinite` | `ET_DEC_ERR_NONFINITE` | `-1007` | Non-finite logit or tensor value rejected atomically |
| `decoding-err-no-valid-tokens` | `ET_DEC_ERR_NO_VALID_TOKENS` | `-1008` | Zero admissible tokens after DFA masking / beam processors |
| `decoding-err-callback` | `ET_DEC_ERR_CALLBACK` | `-1009` | Speculative recompute callback failure (rolled back) |
| `decoding-err-underlying` | `ET_DEC_ERR_UNDERLYING` | `-1010` | Other underlying native error |

## Exported Scheme API (`transformer.decoding`)

### Global Teardown

- `(decoding-live-handles)` -> count of currently live native handles (`>= 0`).

### Pillar 1: PKV5 Context-Bound CoW Paged KV

- `(pkv-pool-create block-size num-blocks max-blocks-per-seq n-kv-heads head-dim ctx-tag)` -> positive pool handle or negative error. Creates a single-layer context-bound pool via `et_paged_kv_create_with_prefix_context_v1` with deterministic fingerprints derived from `ctx-tag`.
- `(pkv-pool-destroy! pool)` -> `decoding-ok` or negative error.
- `(pkv-seq-alloc! pool)` -> `seq-id >= 0` or negative error.
- `(pkv-seq-fork! pool parent-seq-id)` -> CoW child `seq-id >= 0` sharing all physical blocks via refcount increment (zero copies at fork).
- `(pkv-seq-append-token-pattern! pool seq-id pattern-seed)` -> appends deterministic finite binary32 K/V tensors via `et_paged_kv_append_token`; performs atomic CoW block split when `refcount > 1`, and fails atomically with `decoding-err-oom-blocks` on block exhaustion.
- `(pkv-seq-truncate! pool seq-id new-len)` -> truncates sequence length, freeing tail blocks cleanly.
- `(pkv-seq-free! pool seq-id)` -> releases sequence and decrements block refcounts.
- Inspection: `(pkv-pool-used-blocks pool)`, `(pkv-pool-free-blocks pool)`, `(pkv-pool-active-seqs pool)`, `(pkv-pool-cow-copies pool)`, `(pkv-seq-len pool seq-id)`, `(pkv-seq-phys-block pool seq-id logical-block)`, `(pkv-block-refcount pool block-id)`, `(pkv-seq-read-k0-bits pool seq-id pos)`.

### Pillar 2: CD5 / BCD5 Byte-DFA Constrained Beam Search (Native T2 BPE Vocab)

- `(cd-dfa-compile-choices choices)` -> compiles a non-empty proper list of non-empty strings (containing no NUL or `|`) into a byte-level CD5 DFA (`et_cd_dfa_compile_literal_choices`) paired with a deterministic native T2 BPE vocabulary (`et_t2_bpe_train` with `ET_T2_BPE_SPECIAL_EOS`).
- `(cd-dfa-destroy! dfa)` -> releases DFA handle.
- `(cd-dfa-vocab-size dfa)`, `(cd-dfa-eos-id dfa)`, `(cd-dfa-find-token dfa token-str)` -> vocabulary inspection helpers.
- `(cd-beam-create beam-width eos-id dfa)` -> creates an independent constrained beam search handle (`1 <= beam-width <= 8`, `eos-id` must match the DFA's T2 EOS ID). Owns independent cloned DFA, T2 tokenizer, and `et_cd_vocab_index`, so destroying `dfa` afterward is safe.
- `(cd-beam-destroy! beam)` -> releases constrained beam handle.
- `(cd-beam-step-pattern! beam preferred-token-id forbidden-boost-token-id inject-nonfinite)` -> calls `et_constrained_beam_step_v1` over contiguous CPU binary32 logits (`preferred-token-id` boosted to `+6.0f`; optional `forbidden-boost-token-id >= 0` boosted to `+50.0f` to verify DFA masking; `inject-nonfinite` in `{0=finite, 1=NaN, 2=+Inf, 3=-Inf}` to verify atomic zero-mutation rejection).
- Inspection and finalization: `(cd-beam-active-count beam)`, `(cd-beam-finished-count beam)`, `(cd-beam-steps-done beam)`, `(cd-beam-is-done beam)`, `(cd-beam-best-gen-len beam)`, `(cd-beam-best-token-at beam gen-index)`, `(cd-beam-finalize-check beam)` (finalizes via `et_beam_finalize_v1`, decodes generated tokens through `et_t2_bpe_decode`, and checks exact acceptance via `et_cd_dfa_accepts_bytes`).

### Pillar 3: SPEC5 Greedy Paged-KV Speculative Round

- `(spec-round-create block-size num-blocks prefix-len)` -> creates two distinct context-bound paged-KV pools (draft and target) prefilled with `prefix-len` deterministic tokens.
- `(spec-round-destroy! spec)` -> frees any pending children, frees parents, and destroys both pools.
- `(spec-round-step! spec horizon match-count fail-callback)` -> invokes `et_spec_paged_round_greedy_v1` with `horizon` draft tokens and `match-count` matching target argmax rows (`match-count == horizon` exercises full-accept+bonus; `match-count < horizon` exercises mid-draft-reject+paged-truncate+correction). When `fail-callback == 1`, the recompute callback returns `-42` and the round fails with `decoding-err-callback` while rolling back temporary children and preserving exact parent block/refcount state.
- `(spec-round-commit! spec)` / `(spec-round-discard! spec)` -> commits the pending round's draft/target children as new parents (freeing old parents) or discards the pending children.
- Inspection: `(spec-round-proposed spec)`, `(spec-round-accepted spec)`, `(spec-round-emitted spec)`, `(spec-round-rejected spec)`, `(spec-round-emitted-token spec idx)`, `(spec-round-parent-len spec)`, `(spec-round-child-len spec)`, `(spec-round-target-used-blocks spec)`, `(spec-round-target-active-seqs spec)`, `(spec-round-target-block0-refcount spec)`, `(spec-round-draft-used-blocks spec)`, `(spec-round-draft-active-seqs spec)`, `(spec-round-draft-block0-refcount spec)`.

## Verification

Run inside the pinned Ubuntu 22.04 LLVM 21 / `eshkol-run` (`fe9dfd52`) container with no `rg`, `docker`, or Python runtime dependency:

```bash
CC=clang-21 bash scripts/test-decoding-eshkol-public.sh
```

The runner:
1. Validates C++17 header ABI compatibility with `clang++-21 -std=c++17 -Wall -Wextra -Werror -Wpedantic`.
2. Compiles `native/decoding_eshkol_bridge.c` and all seven Wave 5 C11 libraries at `-O2` with strict C11 IEEE-754 flags.
3. Compiles `tests/decoding/test_decoding_eshkol_public.esk` importing `lib/transformer/decoding.esk` via `eshkol-run --strict-types --optimize 0 --no-stdlib` and verifies identical stdout and empty stderr across normal and repeat runs.
4. Compiles the Eshkol test object with `--compile-only --emit-depfile` (verifying `lib/transformer/decoding.esk` is in the depfile) and links it against ASan+UBSan+LSan-instrumented C11 objects (`-fsanitize=address,undefined -fno-sanitize-recover=all`), verifying zero leaks, empty stderr, and byte-identical stdout versus normal/repeat runs.

Exact measured pass line:

```text
DECODING-ESHKOL-PUBLIC-PASS: pkv_cow=1 pkv_oom=1 cd_beam_steps=3 cd_nonfinite_rejected=3 spec_full=2/2/3 spec_reject=2/1/2 spec_cb_rollback=1 live_handles=0
```

## Bounded Scope and Measured Limitations

- **CPU binary32 execution only**: All PKV5, CD5/BCD5, and SPEC5 calls run on CPU binary32/binary64 native kernels; no GPU backend or mixed-precision claims are made.
- **Process-local handle table**: The 64-slot handle table is single-threaded and process-local (not thread-safe for concurrent multi-threaded mutation).
- **Bounded bridge shapes**:
  - `pkv-pool-create` fixes `num_layers = 1` and `max_seqs = 32` and synthesizes deterministic K/V patterns via `pkv-seq-append-token-pattern!`.
  - `cd-dfa-compile-choices` encodes choices with `|` as the C-bridge delimiter, rejecting choices containing `|` or NUL, and trains a bounded T2 BPE vocabulary (`target_vocab_size = 264`, `min_frequency = 2`, `ET_T2_BPE_SPECIAL_EOS`).
  - `cd-beam-create` fixes `max_new_tokens = 16`, `min_new_tokens = 0`, `early_stopping = 1`, `length_penalty = 1.0`, `repetition_penalty = 1.0`, and uses pattern-driven logits (`cd-beam-step-pattern!`).
  - `spec-round-create` / `spec-round-step!` drive greedy speculative rounds (`et_spec_paged_round_greedy_v1`) over fixed draft (`1x1x2`) and target (`2x2x1`) KV widths with `vocab_size = 16` and deterministic candidate/recompute KV generation; stochastic speculative sampling and live model-backed forward callbacks are outside this bridge's scope.
