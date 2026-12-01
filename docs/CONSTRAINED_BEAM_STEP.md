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
pinned x86-64 build requires 378,808 bytes (about 370 KiB) of automatic storage
for the wrapper frame, plus the called functions' frames. The native step does
not allocate on the heap. It consumes caller-provided logits and has no model,
tokenizer, G3, or CLI dispatch integration.

## Opt-in Eshkol AOT bridge

For compiled Eshkol AOT callers (`--strict-types --optimize 0 --no-stdlib`),
include `native/constrained_beam_eshkol_bridge.h` and link
`native/constrained_beam_eshkol_bridge.c` alongside the BEAM5 AOT bridge and
native BEAM5, CD5, and constrained-beam archives:

- `libeshkol_transformer_constrained_beam_aot.a` (`native/constrained_beam_eshkol_bridge.c`)
- `libeshkol_transformer_constrained_beam.a` (`native/constrained_beam.c`)
- `libeshkol_transformer_beam_search_aot.a` (`native/beam_search_eshkol_bridge.c`)
- `libeshkol_transformer_beam_search.a` (`native/beam_search.c`)
- `libeshkol_transformer_constrained_decode.a` (`native/constrained_decode.c`)

```sh
eshkol-run --strict-types --optimize 0 --no-stdlib \
  -L build/constrained_beam -L build/beam_search -L build/constrained_decode \
  --lib eshkol_transformer_constrained_beam_aot \
  --lib eshkol_transformer_constrained_beam \
  --lib eshkol_transformer_beam_search_aot \
  --lib eshkol_transformer_beam_search \
  --lib eshkol_transformer_constrained_decode \
  tests/constrained_beam/test_constrained_beam_aot.esk \
  -o constrained-beam-aot
```

The bridge accepts raw `void *` buffer and handle pointers so Eshkol FFI
addresses (including misaligned `ptr-add` values) are validated fail-closed
without misaligned-pointer UB:

- **Opaque CD5 index lifecycle (`et_cd_status`)**:
  `et_cb_aot_index_create_literal_choices` and
  `et_cb_aot_index_create_from_artifact` validate alignment, bounds
  (`2 <= vocab_size <= 4096`, `1 <= num_choices <= 256`,
  `token_len <= 256`), and output-cell disjointness, preserving
  `*out_index_cell` untouched on any error. Inspect live handles with
  `et_cb_aot_index_{vocab_size,eos_token_id,num_states,live_states,start_state}`
  (returning `-1` on invalid handles) and destroy each handle at most once with
  `et_cb_aot_index_destroy`.
- **Constrained beam step dispatch (`et_beam_status`)**:
  `et_cb_aot_step` validates pointer alignment, handle magic, non-negative
  dimensions, and handle/beam/logit disjointness before delegating to
  `et_constrained_beam_step_v1`. It performs zero heap allocations and preserves
  the full caller-owned `et_beam_state_v1` byte for byte on any error.
- **Checked buffer & bit-inspection helpers**:
  `et_cb_aot_store_f32`, `et_cb_aot_load_f32`, `et_cb_aot_store_u8`,
  `et_cb_aot_load_u8`, `et_cb_aot_copy_bytes`, `et_cb_aot_bytes_equal`, and
  `et_cb_aot_f64_bits`.

### Gate and verified limitations

Run `CC=clang-21 CXX=clang++-21 make test-constrained-beam` (or
`bash scripts/test-constrained-beam.sh`) on the repository's pinned Ubuntu 22.04
/ LLVM 21.1.8 toolchain (`toolchain/eshkol.lock`). The gate verifies:

1. Deterministic static archive builds (built twice from fresh directories and
   compared byte for byte) and exact `nm` export/import symbol audits for both
   `constrained_beam.o` (zero heap allocation) and
   `constrained_beam_eshkol_bridge.o`.
2. C++17 header compilation and linkage across both
   `eshkol_transformer/constrained_beam_abi.h` and
   `constrained_beam_eshkol_bridge.h`.
3. Optimized (`-O2`, with `--wrap=malloc/calloc/realloc/free` enforcing zero
   heap allocation inside `et_cb_aot_step`) and ASan/UBSan/LSan
   (`detect_leaks=1:halt_on_error=1`) native C11 tests covering cross-row
   branching, normalized scores, processor ordering, completion, artifact
   parsing/tamper rejection, failure atomicity, and maximum geometry.
4. Two fresh pinned Eshkol AOT compilations
   (`--strict-types --optimize 0 --no-stdlib`) of
   `tests/constrained_beam/test_constrained_beam_aot.esk`, verifying
   **byte-identical ELF** binaries, identical stdout, bit-exact IEEE-754
   binary64 score parity against the native C oracle, and atomic
   beam-preservation negatives (forbidden-column NaN/+Inf/-Inf, invalid active
   and finished histories, aliasing, misaligned pointers, mismatched index,
   exhausted budget, `ET_BEAM_ERR_NO_VALID_TOKENS`) leaving caller beam state
   intact for clean retry.

Verified limitations:

- Bounded to BEAM5 geometry (`1..8` beams, `2..4096` vocabulary tokens,
  `<= 256` total sequence tokens per hypothesis).
- Index creation allocates heap storage for the handle and CD5 tables (caller
  must call `et_cb_aot_index_destroy`); `et_cb_aot_step` performs zero heap
  allocations.
- Consumes caller-provided CPU binary32 logits and caller-supplied grammars;
  public model forward, tokenizer, G3, and CLI dispatch remain separate.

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

## Live model + T2 bridge witness

`make test-constrained-beam-bridge-live`
(`scripts/test-constrained-beam-bridge-live.sh`) runs
`tests/constrained_beam/test_constrained_beam_bridge_live.c` to extend the
opt-in Eshkol AOT bridge surface (`native/constrained_beam_eshkol_bridge.{h,c}`
+ `native/beam_search_eshkol_bridge.{h,c}`) with a live CPU-f32 model and
native T2 BPE vocabulary witness:

- **Native T2 vocabulary -> dual bridge indexes**: Trains a deterministic
  261-token byte-level BPE model (`et_t2_bpe_train`: 256 base bytes, two
  multi-byte merges `"ab"` and `"de"`, plus `BOS`/`EOS`/`PAD`), packs all 261
  token spellings, and builds two `et_cb_aot_index` handles over the literal
  choice grammar `{"ab", "ac", "ade"}` — one via
  `et_cb_aot_index_create_literal_choices` and one via an `ETCD1000` SHA-256
  binary artifact round-trip (`et_cd_dfa_serialize` ->
  `et_cb_aot_index_create_from_artifact`).
- **Live 2-layer GQA AC4/MOD5 CPU-f32 forward -> zero-allocation bridge step**:
  Drives a 2-layer grouped-query causal transformer (`[2, 3, 8]`, `Hq=4`,
  `Hkv=2`, `Dh=2`) through `et_ac4_run_v1` at every decoding step to produce
  dense CPU binary32 per-beam logits (stored via `et_cb_aot_store_f32`) where
  forbidden byte `'x'` and premature `EOS` dominate raw logits. Every live
  forward, `et_cb_aot_step`, and `et_beam_aot_*` inspection runs under a
  linker-enforced zero-allocation trap
  (`-DET_CB_WRAP_ALLOC -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free`).
- **Multi-step branching & bit-exact binary64 parity**: Verifies multi-step
  branching across first-step multi-byte merges (`"ab"`), split-byte tokens
  (`'a'`, `'b'`/`'c'`), and second-step multi-byte merges (`"de"`) to `EOS`
  under both `length_penalty = 0.0` and `1.0`. At every step and finalization,
  the literal-choice bridge beam, the `ETCD1000`-artifact bridge beam, and a
  manual `CD5` + `BEAM5` control beam match byte for byte
  (`et_cb_aot_bytes_equal`), and every active log-probability, raw sum, and Wu
  score matches an independent binary64 oracle bit for bit via
  `et_cb_aot_f64_bits`. Decoded suffixes are verified lossless via
  `et_t2_bpe_decode` and accepted by `et_cd_dfa_accepts_bytes`.
- **Rollback-safe negatives & clean retry**: Verifies zero-allocation
  fail-closed rejection and byte-for-byte state preservation across live
  injected `NaN`/`+Inf`/`-Inf` on both forbidden and allowed columns
  (`ET_BEAM_ERR_NONFINITE`), tampered payload/trailer and truncated `ETCD1000`
  artifacts (`ET_CD_ERR_CHECKSUM` / `ET_CD_ERR_TRUNCATED`), `logits`/`index_handle`
  (exact and +4 byte partial offset), `state`/`index_handle`, and `logits`/`state`
  aliasing (`ET_BEAM_ERR_ALIASING`), mismatched geometry
  (`ET_BEAM_ERR_INVALID_ARG`), post-completion stepping (`ET_BEAM_ERR_STATE`),
  `min_new_tokens` EOS suppression (`ET_BEAM_ERR_NO_VALID_TOKENS`), and
  exhausted budget (`max_new_tokens = 1`) publishing zero completions without
  touching prior output. After aliasing, geometry, and non-finite rejections on
  the live step, retrying with valid live logits on the preserved beam state
  completes with bit-exact parity to the unperturbed run.

Verification command:

```sh
CC=clang-21 CXX=clang++-21 make test-constrained-beam-bridge-live
```

Pinned Ubuntu 22.04.5 LTS / Clang 21.1.8 replay inside
`eshkol-checked-promotion-llvm21:20260922` (`sha256:f31d1db76958339e...`)
passed `-O2` (with `--wrap` zero-alloc enforcement), repeat `-O2`, and
`-O1 -g -fsanitize=address,undefined`
(`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`,
`UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`) with exact byte-for-byte
stdout parity across both `alpha = 0.0` (`fin=3`, `h0="ab"`, `h1="ade"`,
`score=-4618375247822405600` / `-4614040748364880319`) and `alpha = 1.0`
(`score=-4619349757749133285` / `-4615703865694192463`) and all rollback-safe
negatives and clean retries (`LIVE_BRIDGE_NEGATIVES PASS`). On the same pinned
image, `CC=clang-21 CXX=clang++-21 make test-beam-cd-live-cpu` also passed
optimized, repeat, and ASan/UBSan/LSan stdout parity.

Scope boundary: `make test-constrained-beam-bridge-live` and
`make test-beam-cd-live-cpu` are opt-in local Makefile gates validating native
and AOT bridge composition over CPU-f32 `AC4`/`MOD5` forwards and native `T2`
vocabularies; hosted CI admission, public CLI, and `G3` end-to-end generation
dispatch remain separate.
