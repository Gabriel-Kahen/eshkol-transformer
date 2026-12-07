# Opt-in native constrained beam step

Include `eshkol_transformer/constrained_beam_abi.h` and link
`native/constrained_beam.c` with the native [BEAM5](BEAM_SEARCH_DECODING.md)
and [CD5](CONSTRAINED_DECODING_FSA.md) cores. Initialize the caller-owned beam
with `et_beam_init_v1` and build the CD5 vocabulary index using the candidate
producer's token bytes and EOS ID. Keep that index alive and use it throughout
the search. An application can build against the three native sources with the
same floating-point flags as the gate.

```sh
clang-21 -std=c11 -O2 -ffp-contract=off -fexcess-precision=standard \
  -fno-fast-math -I include application.c native/constrained_beam.c \
  native/beam_search.c native/constrained_decode.c -lm -o application
```

Call `et_constrained_beam_step_v1` with dense row-major CPU F32 logits. Supply
one row per active beam, in the current order returned by BEAM5, and one column
per vocabulary token ID. The vocabulary size and EOS ID must match across the
beam and index. Re-read the active hypotheses after each successful step to
prepare the next rows. Use `et_beam_finalize_v1` after BEAM5 reports completion.

The DFA begins at its start state on each hypothesis's generated suffix. Prompt
tokens remain in the BEAM5 repetition and n-gram histories. Each active suffix
must remain a legal prefix, and any retained completion must end in admissible
EOS. CD5 excludes forbidden candidates and permits EOS only from accepting
states. BEAM5 processes the remaining logits and computes its existing
binary64 per-row log-softmax before adding each candidate's log probability to
its parent. Beam order, tie-breaking, EOS ranking, Wu length penalty and
stopping follow BEAM5. A budget-limited unfinished hypothesis denotes a
reachable prefix and may require more tokens to satisfy the grammar.

The step is atomic across the full caller-owned beam object, including its
scratch bytes. An invalid or completed beam or an inadmissible history returns
`ET_BEAM_ERR_STATE`. Invalid geometry returns `ET_BEAM_ERR_INVALID_ARG` and
beam/logit overlap returns `ET_BEAM_ERR_ALIASING`. Nonfinite raw values are
rejected even on forbidden columns. If any row has no candidate after CD5 or
BEAM5 masks, the step returns `ET_BEAM_ERR_NO_VALID_TOKENS`. Input storage and
the index are borrowed for the call.

The native leaf follows BEAM5's limits of 8 beams, 4096 vocabulary tokens, and
256 total tokens per hypothesis. It stages a fixed-size binary64 matrix, one
F32 row, and one BEAM5 state on the calling thread's stack. The optimized
pinned x86-64 build requires 378,808 bytes (about 370 KiB) of automatic storage for the wrapper
frame, plus the called functions' frames. The leaf does not allocate on the heap. It consumes caller-provided
logits and has no model, tokenizer, G3, CLI or AOT dispatch integration.

Run `CC=clang-21 CXX=clang++-21 make test-constrained-beam` on the repository's
Ubuntu 22.04 / Clang 21.1.8 image
`sha256:68e2e292a255c9b42206e2298d12770aea7594ff9b82219460cb27ee28dbdc99`.
The gate checks the C++ header and native object symbols, then runs optimized
and sanitizer tests for cross-row branching, normalized scores, processor
ordering, completion, failure atomicity, and the maximum supported geometry.

## Live CPU witness

On the same image, run `CC=clang-21 CXX=clang++-21 make test-beam-cd-live-cpu`.
This development fixture sends dense F32 logits from a one-block AC4/MOD5
causal forward with shape `[2,3,4]` to the native step. The CD5 index uses all
260 token spellings and the EOS ID from a native T2 tokenizer. On each
successful step, the witness compares the entire beam object byte for byte
against a separate beam advanced by manual CD5 replay, masking, and BEAM5.
An independent score calculation and T2 decoding check the ranked split and
merged token paths to EOS.

A NaN in a forbidden column of the second live row and minimum-length
suppression on the EOS-only row leave the full beam and prior generation output
untouched. An exhausted budget with no EOS completion also leaves prior output
untouched. The gate compares optimized, repeat, and ASan/UBSan/LSan output.

## Copy-on-write paged-KV GQA witness

Run `CC=clang-21 bash scripts/test-paged-kv-constrained-beam.sh` (verified on
`eshkol-checked-promotion-llvm21:20260922` with `clang-21` and failing
`rg`/`docker` shims) to exercise `tests/beam_cd/test_paged_kv_constrained_beam.c`,
which composes a single-producer PKV5 pool (`block_size = 2`, context-bound
prefix key registration), a real MOD5 GQA block (`4` query heads / `2` KV
heads, width `16`, head dimension `4`) with a deterministic CPU-F32 LM head over
the native `260`-ID T2 BPE vocabulary, and `et_constrained_beam_step_v1` with a
compiled multi-byte choice DFA (`{"ab1", "ab2", "ac1d", "da1"}`) across `3`
beams and `4` decode steps crossing `2` page boundaries.

- **Copy-on-write sharing and refcount accounting**: cloning the `3`-token
  shared prompt (`1` full prefix block + `1` partial tail block) across `3`
  active beams keeps `cow_copies == 0` with `refcount == 3` on both prefix
  blocks; diverging beam appends trigger `2` CoW splits on the shared partial
  tail at step 1 and `1` more CoW split at step 3 (`cow_copies == 3` total)
  while the full prompt prefix block stays zero-copy shared (`refcount ==
  active_beams`) throughout. Pruned (`1`) and EOS-finished (`4`) beam sequences
  are released immediately, returning `used_blocks`, `active_seqs`,
  `shared_blocks`, `prefix_cached_blocks`, and every physical block refcount to
  `0` at teardown.
- **Dense full-prefix MOD5 replay parity**: an independent dense full-prefix
  MOD5 GQA constrained-beam reference (`kernel.variant-attention` on
  `[1,4,2,8,8,4]` without KV caching) runs side by side on every step and
  matches selected active and finalized beam token sequences (covering both
  merged multi-byte and split single-byte paths to accepting EOS) and every
  byte-DFA state transition exactly, with measured max absolute error
  `9.53674316e-07` on logits (bound `2e-6`) and `2.86081005e-07` on beam
  log-probabilities/scores (bound `1e-6`).
- **Failure atomicity and retry**: the witness verifies zero-mutation rejection
  and clean same-step retry on a nonfinite logit in a forbidden column at step
  2 (`ET_BEAM_ERR_NONFINITE`), live PKV5 pool exhaustion during step 2 beam
  expansion (`ET_PAGED_KV_ERR_OOM_BLOCKS` with atomic rollback of staged forks
  and byte-identical active beams, block tables, refcounts, and KV vectors),
  EOS-suppressed accepting rows (`ET_BEAM_ERR_NO_VALID_TOKENS`) and DFA-dead
  history (`ET_BEAM_ERR_STATE`) at step 3, plus a dedicated `2`-block tight-pool
  CoW OOM and in-place recovery check.
- **Determinism and sanitizers**: the runner compiles `-O2 -ffp-contract=off
  -fno-lto` and ASan+UBSan+LSan (`detect_leaks=1:abort_on_error=1:halt_on_error=1`),
  verifies empty stderr and byte-identical stdout across normal, repeat, and
  sanitized runs, and emits `PAGED-KV-CONSTRAINED-BEAM-PASS`.
- **Remaining open items**: this witness is a standalone native CPU-F32
  composition fixture (`1` layer, `MAX_SEQ = 8`, `VOCAB = 260`); multi-layer
  G3/CLI/AOT dispatch wiring and GPU paged-KV constrained beam execution remain
  outside this slice.
