# SPEC5 + PKV5 + MOD5 GQA Direct Paged-Attention Speculative Decoding Witness

`scripts/test-spec-mod5-gqa-paged.sh` runs a native C11 CPU-f32 witness
([`tests/spec_live/test_spec_mod5_gqa_paged.c`](../tests/spec_live/test_spec_mod5_gqa_paged.c))
that composes live `MOD5` GQA (`4Q / 2KV`) draft and target models with
model-scoped `PKV5` paged KV pools and direct paged causal GQA decode attention,
driven through [`et_spec_paged_round_greedy_v1`](SPEC_PAGED_ROUND.md). Unlike
the earlier G3-C4 witness ([`SPEC_LIVE_MODEL_WITNESS.md`](SPEC_LIVE_MODEL_WITNESS.md)),
this witness never copies K/V into an A2 cache; both draft and target models
read their paged K/V directly via `et_paged_kv_decode_attention_v1`.

## Contracts and Model Geometry

- **MOD5 primitives**: Discovered via `et_mod5_kernel_provider_v1()` and
  dispatched through `et_kernel_runtime_dispatch`:
  - `kernel.rmsnorm` (`rmsnorm.forward`, `f32`, `cpu`, `[1, 8, 16]`, `eps = 1e-4`)
  - `kernel.swiglu` (`swiglu.forward`, `f32`, `cpu`, `[1, 8, 32]`)
  - `kernel.variant-attention` (`variant-attention.forward`, `f32`, `cpu`,
    `[1, 4, 2, 8, 8, 4]`, causal mask) for the independent dense full-prefix
    oracle replay.
- **Model architecture**: Single-layer pre-norm GQA transformer block with
  `vocab = 32`, `max_seq = 8`, `width = 16`, `q_heads = 4`, `kv_heads = 2`,
  `head_dim = 4` (`attn_scale = 0.5`), `ffn_width = 32`, `num_layers = 1`, and
  proposal horizon `K = 2`. Non-degenerate GQA behavior is verified on every
  scenario by asserting that query heads sharing each KV group produce distinct
  attention outputs.
- **PKV5 pools**: Each model owns a dedicated pool created with
  `et_paged_kv_create_with_prefix_context_v1` (`block_size = 2`, `num_blocks = 16`,
  `max_blocks_per_seq = 4`, `max_seqs = 8`, distinct per-model
  `et_paged_kv_prefix_context_v1` fingerprints). Prefix-context isolation is
  verified on full block 0 (`ET_PAGED_KV_OK` for own context;
  `ET_PAGED_KV_ERR_CONTEXT` for opposite-model context).
- **SPEC5 round coordinator**: Each round stages `K = 2` draft proposals and
  `K + 1 = 3` target logit rows on forked temporary sequences using
  `et_paged_kv_decode_attention_v1`, releases the staging sequences, and invokes
  `et_spec_paged_round_greedy_v1`. The `recompute` callback verifies the
  truncated child length and physical block count `(position + 1) / 2`, returns
  the single-token K/V span for the correction or bonus token, and after the
  coordinator appends it, the witness runs `et_paged_kv_decode_attention_v1` on
  the returned child sequences to produce continuation logits.

## Scenarios and Seeds

All models use deterministic `splitmix64` CPU-f32 weights with `#pragma STDC FP_CONTRACT OFF`:
- Target model: seed `1729`.
- Aligned draft model (Scenario 1): perturbed from target with seed `172901`,
  amplitude `0.002` (verified distinct K/V from target).
- Divergent draft model (Scenarios 2 & 3): independent model with seed `26`.

| Scenario | Prompt | EOS ID | Rounds (`proposed/accepted/emitted`) | Page transitions | Key checks |
| --- | --- | --- | --- | --- | --- |
| 1. Full acceptance + bonus + continuation | `[1]` | none | R1 `2/2/3`, R2 `2/2/3` (`final_len=7`) | `1 -> 4 -> 7` (pages 0..3) | Zero CoW copies across full-page boundary (`len=4 -> 7`, `shared_blocks=2`); prefix-context isolation; prompt anchor CoW preservation |
| 2. Mid-draft rejection + truncate + retry + continuation | `[12]` | none | R1 `2/1/2`, R2 `2/1/2` (`final_len=5`) | `1 -> 3 -> 5` (pages 0..2) | Rejected tail block truncated before callback; callback error `-29` rollback + retry bitwise identical to uninterrupted control; prompt anchor preserved across both rounds |
| 3. Immediate rejection at token 0 + EOS termination | `[0, 0]` | `28` | R1 `2/0/1`, `eos_hit=1` (`final_len=3`) | `2 -> 4 -> 2 -> 3` (page 0 shared, page 1 freed then reallocated) | Zero CoW copies on full page 0 (`shared_blocks=1`, `used_blocks=2`); no over-emission past EOS |

## Measured Dense-vs-Paged Parity, Rollback, and Teardown

Across all three scenarios, the witness compares direct paged speculative
execution against an independent dense full-prefix MOD5 GQA replay
(`kernel.variant-attention`):

- **Emitted token parity**: Every emitted token matches dense full-prefix target
  greedy decoding identically across all 3 scenarios.
- **K/V readback parity**: `30` logical token positions (`kv_tokens=30`) across
  both draft and target pools match the dense replay K/V tensors bitwise via
  `et_paged_kv_read_token`.
- **Attention & logit parity**: `20` attention and logit rows (`rows=20`) pass
  strict finiteness checks, exact greedy argmax equality, and tight error bounds:
  - Measured `max_attn_err = 1.1920929e-07` (bound `<= 1.0e-6`)
  - Measured `max_logit_err = 1.43051147e-06` (bound `<= 2.0e-6`)
- **Callback failure rollback & retry**: In Scenario 2 Round 1, injecting
  callback error `-29` returns `ET_SPEC_PAGED_ROUND_ERR_RECOMPUTE` with
  `code = -29`, leaves the `0xA5`-filled result buffer untouched, and preserves
  draft and target parent lengths, block tables, all `16` physical block
  refcounts, cached K/V vectors, and live pool stats (`active_seqs`,
  `used_blocks`, `free_blocks`, `shared_blocks`, `prefix_cached_blocks`).
  Retrying the same request yields bitwise-identical emitted tokens,
  continuation logits, and final K/V tensors compared to an uninterrupted
  two-round control.
- **Exact `0`-block teardown**: After freeing all sequences at the end of every
  scenario, both pools assert `active_seqs == 0`, `used_blocks == 0`,
  `free_blocks == 16`, `shared_blocks == 0`, `prefix_cached_blocks == 0`, and
  `refcount == 0` for every physical block `0..15`.

## Verification

Verified in the pinned Ubuntu 22.04.5 LTS / LLVM 21.1.8 container
`eshkol-checked-promotion-llvm21:20260922`
(`sha256:f31d1db76958339e6ebd2a2f667052cdb85aeb5229914ffb10ac4fcdc6db22e6`)
with `--network none`, read-only workspace mount, and failing `rg`, `docker`,
and `python3` shims:

```bash
CC=clang-21 bash scripts/test-spec-mod5-gqa-paged.sh
```

The script compiles optimized (`-O2 -ffp-contract=off -fno-lto`) and
ASan+UBSan+LSan (`-O1 -g -fsanitize=address,undefined`,
`ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1`) C11 binaries
with `-Wall -Wextra -Werror -Wpedantic`, enforces byte-identical stdout and
empty stderr across normal, repeat, and sanitizer runs, and emits:

```text
SPEC5-MOD5-GQA-PAGED-PASS: normal, repeat, and ASan+UBSan+LSan byte-identical with empty stderr
```

Python isolation check:

```bash
python3 -m unittest tests/q0/test_python_isolation.py -v
```

## Bounded Scope and Limitations

- In-process native C11 CPU-f32 witness using synthetic deterministic single-layer
  weights and fixed MOD5 primitive tensor shapes (`[1, 8, 16]`, `[1, 8, 32]`,
  `[1, 4, 2, 8, 8, 4]`).
- Greedy verification only (`et_spec_paged_round_greedy_v1`, `rng_draws == 0`);
  stochastic speculative verification, multi-layer models, public Eshkol
  generation/FFI integration, quantized weights, GPU execution, and throughput
  benchmarking remain outside this gate.
