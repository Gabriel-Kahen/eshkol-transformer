# MOD5 training, C1 checkpoint, and IO5 round trips

The test executable writes a D1 1.0 manifest and one checksummed
`shard-0000000000000000.ets` with vocabulary size 16 and fixture tokenizer
identity `mod5-e2e-token-v1`. Each training or evaluation process uses the
trusted D1 validators to read the manifest and the shard via bounded native
I/O. It consumes the validated shard bytes directly. The sequence
`1 4 1 5 9 2 6 5 3` gives eight input tokens and their eight next-token
targets. The repeated input token also exercises accumulation in the
embedding gradient.

The Eshkol AOT decoder uses one bias-free pre-norm block with residuals,
four query heads, two key/value heads and a head width of four. It uses
causal attention across the full eight-token context. MOD5 RMSNorm,
SwiGLU and GQA forward and backward dispatch through the existing native
K1 provider. Eshkol tensor operations implement the embedding lookup,
projections, rowwise log-sum-exp mean cross-entropy, gradient composition
and SGD with learning rate 0.25. RMSNorm uses epsilon 0.125. Each update
rounds the weights to binary32 before the next forward pass. The tied
variant uses one shared live tensor and sums the
embedding and output-projection gradients before its update.

## C1 contract

| Canonical path | Shape |
|---|---|
| `blocks.0.attention.key.weight` | `[8,16]` |
| `blocks.0.attention.output.weight` | `[16,16]` |
| `blocks.0.attention.query.weight` | `[16,16]` |
| `blocks.0.attention.value.weight` | `[8,16]` |
| `blocks.0.ffn.down.weight` | `[16,32]` |
| `blocks.0.ffn.gate.weight` | `[32,16]` |
| `blocks.0.ffn.up.weight` | `[32,16]` |
| `blocks.0.norm1.weight` | `[16]` |
| `blocks.0.norm2.weight` | `[16]` |
| `head.weight` | `[16,16]` |
| `norm_final.weight` | `[16]` |
| `token_embedding.weight` | `[16,16]` |

Matrices use `[output,input]` row-major order. C1 stores CPU F32 parameters
through the trusted P1 state and production `i2-dense-cpu-f32-v1` codec.
The tied checkpoint declares a C1 head/embedding alias group and stores
matching payloads at both paths. The loader checks the ordered paths, kind,
shape, dtype, device, layout, finite values, and permitted alias topology.
For the tied variant, it also checks the exact bits of both payloads before
restoring the shared live tensor. The canonical model profile supplies the
parameter names and topology. The C1 file carries its own format version
and provider identity.

## Proposed width-16 C2 gate

[PR #266](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/266)
merged the V=16 native storage proof as `7f8933034`. It admits the private
I2 1.2 descriptor and its `[8,16]`, `[16,16]`, `[16,32]` and `[32,16]`
copy rows. [PR #265](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/265)
merged the separate width-four C2 witness as `e34a6a8e3`, exercising nine
parameters and 18 moments through the standard K2 profile. The
[V=256 storage-copy candidate](#v256-storage-copy-candidate) passed focused
native tests. Opt-in K2 work follows its admission.

K2 admission alone cannot qualify a coherent C2 image for the V=16 decoder.
[`c2-d2-cursor-pair-internal`](../native/c2_d2_cursor_pair_extension.esk)
requires a canonical T1 or T2 fingerprint and a vocabulary of at least 256.
The [native C2 parser](../native/c2_checkpoint_format.c) recognizes those
fingerprint families and requires the cursor vocabulary to equal canonical X1.
The V=16 D1 fixture uses `mod5-e2e-token-v1`. C2 qualification of that exact
fixture would require a separately accepted tokenizer and cursor contract.

Use the existing [V=256 scoring geometry and T1/D1 binding](EVAL5_BENCHMARKS_CONTAMINATION.md#measured-v256-compiled-scoring-witness)
for the proposed CPU-f32 C2 fixture. That witness establishes C1 evaluation
on the geometry. Keep the block and final norm roster above. The head and
embedding each become `[256,16]`. Use a genuine T1 byte
tokenizer, a D1 corpus bound to its owner fingerprint, and current and epoch-start
cursors from the accepted D2 reader. Canonical X1 should declare vocabulary 256,
context 8, hidden width 16, one layer, four query heads, two KV heads, head
width 4, deterministic CPU f32, accumulation one, and the Philox key as
`run.seed`. Check those values and the model profile's fixed FFN width 32,
exact paths, shapes and permitted tie explicitly. Generic C2 checks cursor
vocabulary and the Philox key against X1, and checks O2 against C1. The MOD5
geometry-to-roster comparison belongs in the explicit profile gate because
X1 1.0 lacks FFN and tie fields and generic C2 does not enforce a model-specific
roster.

The [continuation input fixture](#v256-c2-continuation-input-fixture) supplies
the tokenizer, training corpus, X1 input, and independent cursor expectations.
It follows the width-four witness's two-update prefix and four-update suffix.

Both variants have 12 logical C1 entries. The untied variant has 12 unique
parameters and 24 O2 moments, for 36 staged descriptors. The tied variant has
equal-bit payloads at both paths and one logical `head.weight` /
`token_embedding.weight` alias group. `head.weight` is the canonical O2 path.
It has 11 unique parameters and 22 moments, for 34 staged descriptors. C1 LOAD
adopts distinct detached carriers per entry plus logical alias metadata. A
live tied receiver would use one shared parameter and sum both gradient
contributions into it. Each canonical parameter needs one O2 group assignment
and two same-shape moments. The accepted I2 decode and SAVE copy seams and
O2 reconstruction builder take bounded ranks and extents. This source supports
reusing the detached owner path with the new shapes. Exact width-16 owner
transfer, moment bytes, group options, schedule and release still need runtime
evidence.

The focused `scripts/test-mod5-v256-c2-inputs.sh` gate resolves X1 through the
compiled Eshkol resolver and loads the serialized T1 identity through the
trusted tokenizer loader. It checks all six native D2 input, target and mask
views, compares the seven real cursor snapshots against the independent D2
oracle, and seeks a separately opened reader to the two-update split for
four byte-exact cursor and row replays. Compiled input verification, training
and C2 owner restoration remain pending.

The private MOD5 V256 transfer bridge uses the same C1 path order to move
exact binary32 parameter bits and prepare one normalized I2 gradient plan.
The tied layout sends eleven distinct destinations and routes the decoder's
already summed gradient to canonical `head.weight`. The transfer gate
checks all 10,544 untied and 6,448 tied words, rejects mismatched shapes,
duplicate destinations, nonfinite gradients and stale contribution ordinals,
and checks that rejected batches preserve all gradient state. The live
Eshkol decoder and AdamW composition remains pending.

### Order of admission and evidence

1. After #266 is admitted, extend the opt-in native proof with the exact
   `[256,16]` CPU-f32 `storage.copy` row and an audited provider identity and
   report for the V=256 fixture. Match the roster above with those two path
   substitutions. Check byte-exact copies, `[16,256]` and other unlisted
   shapes, same-byte mismatched views, and untouched output on failure. Pin
   the report bytes and hidden symbol inventory. Keep ordinary I2 1.1 and
   its existing report and dispatch.
2. After that native proof, admit explicit K2 profile selection through one
   reviewed aggregate with a fixed private resolver. Audit the descriptor,
   all eleven live K1 rows, and the Eshkol report and entries before publication.
   Keep `(capability-discover)` on the default profile. Bind an opt-in report
   to its exact factory, process, live generation and profile, and require
   that native K1 matching and returned entry snapshots use the same profile.
   Preserve the authenticated factory and generation checks on requests and
   entries. In particular, the current `capability-request` constructor
   ensures the default runtime, so profile admission must prove that request
   creation cannot silently switch the selected report's runtime. Profile
   choice comes from the trusted opt-in path. The checkpoint's persisted I2
   provider ID remains data. Each fresh process must discover and audit its own
   runtime. Under the existing serialized fork contract an inherited parent
   report is invalid. A failed audit publishes no candidate runtime. Pin the
   opt-in source closure, defined and undefined symbols, exports and strings
   separately from the
   ordinary aggregate. Keep provider accessors and resolver authority private.
3. After the #265 and #266 predecessors and both profile steps are admitted,
   exercise real tied and untied V=256 images with
   `(checkpoint-load path policy capability-report)`,
   `(checkpoint-save! state path policy options)` and
   `(trainer-state-release! state)`. Start with a genuine MOD5 decoder roster
   and an O2 update-boundary snapshot with nonzero moments. In a fresh OS
   process, match the authenticated report to the explicit profile and check
   the validated staged roster and controls before I2/O2 reconstruction.
   Preserve the C2 loop that calls `(capability-request 'storage.copy 'f32
   'cpu shape #t)` and `(capability-require report 'tensor.f32 request)` for
   each model and moment descriptor.
   Use the existing C2 owner composition, verify all component bits and
   alias topology, re-save byte-identically and verify idempotent release and
   rejection of released-owner use. SAVE has no report argument. Its accepted
   authority is the exact idle C2 owner and its scoped component borrows.
4. Require pre-reconstruction rejection of forged, stale and wrong-profile
   reports, unlisted shapes and valid-checksum mutations of the roster, tie,
   moment shape, optimizer group coverage, X1 geometry and tokenizer/cursors.
   Preserve staged C2 errors such as `corrupt-data` for inconsistent alias
   payloads and `shape-mismatch` for inconsistent moment extents. Preserve
   `invalid-argument` for forged reports, `invalid-state` for stale generations
   or origins, and `unsupported` for genuine K1 no-matches. Reject a genuine
   wrong-profile report as `unsupported` before shape matching. Exercise the
   profile check with an overlapping shape such as `[16]`. Test the model
   roster check with a structurally valid alternate path or tie whose O2
   records still agree, so generic C2 validation cannot mask that check.
   Keep staging cleanup and zero reconstruction on these paths. Check partial
   reconstruction rollback, no publication on rejected SAVE, and the default
   K2/C2 package gates alongside the opt-in closure. Seal the supported receipt
   against the exact source and artifact. A subsequent continuation gate can
   qualify a restored live receiver and a matched training suffix.

### V256 C2 continuation input fixture

Run `python3 -m tests.mod5.mod5_v256_c2_fixture build DIR` with a fresh
directory and use `verify DIR` to verify it. The fixture contains the
canonical raw T1 tokenizer, six original nine-byte training documents,
and one checksummed D1 shard per document. Unpacked D2 at batch size one
and context eight produces six independent rows. All eight next-token
targets contribute to the loss in every row. The fixture uses no data shuffle.

The live witness should resolve `config.json` with X1 and compare the
canonical result to `expected-x1.json`. Its fixed `run.seed` is 1729,
the Philox key. Open the live D2 reader with the settings in
`fixture.json`, then capture its epoch-start cursor at ordinal 0 and
its current cursor after two updates. The record gives independent cursor
hashes through ordinal 6 for comparison with that reader. The fixture
tests exercise the data formats, row boundaries, masks and oracle seek.
Live X1 and D2 integration, tied and untied C2 LOAD/SAVE, and the training
suffix remain runtime gates.

### V256 cross-entropy gradient witness

The bounded [gradient test](../tests/mod5/test-mod5-v256-gradient.sh) uses
the accepted MOD5-C decoder and the EVAL5 V256 tokenizer, D1 split and C1
roster. It reads the first validated held-out document as eight next-token
rows with full loss weight. The untied image has separate `[256,16]` head
and embedding tensors. The tied image uses the same roster, equal payloads
and the canonical head/embedding alias group.

The gradient test runs the real decoder backward on both models. It
compares the separate head and embedding contributions on the shared
weights with the decoder's tied result across all 4,096 elements. The
combined gradient is placed at `head.weight` and the alias slot is cleared.
Central differences perturb the untied head or embedding alone and both
uses of the shared tensor together. A binary64 oracle built on the
independent EVAL5 forward reference checks both losses and seven
preselected nonzero coordinates, including source and target IDs above
127. Each tied coordinate has nonzero contributions from both paths.

On the pinned Ubuntu 22.04 and LLVM 21 toolchain, run the test with
`MOD5_V256_GRADIENT_AOT_SLOT=1 bash tests/mod5/test-mod5-v256-gradient.sh FRESH_EVIDENCE_DIR`
in an assigned build slot. The gate runs the compiled witness twice and
compares its transcripts. The compiler-free fixture and oracle checks are
complete. The supported AOT result and independent review remain open,
along with K2 profile admission and C2/optimizer continuation.

## IO5 gate

| Route | Import selection |
|---|---|
| Mapped HF safetensors | Embedded `eshkol-mod5-v1` metadata |
| Plain HF safetensors | Explicit HF scheme, MOD5 profile, provider and tie if applicable |
| Sharded HF safetensors | `model.safetensors.index.json` with multiple shards bounded at 3,000 bytes |
| Mapped GGUF v3 | Embedded `eshkol-mod5-v1` metadata |
| Plain GGUF v3 | Explicit GGUF scheme, MOD5 profile, provider and tie if applicable |

For both variants, all five restored C1 files must match the trained
checkpoint byte for byte. Each restore runs in a fresh AOT process and
must reproduce the live training process's final binary64 loss bits and
SHA-256 over the row-major little-endian binary32 logits. A correctly
checksummed model with a different head weight must produce a different
evaluation. The gate also checks D1 corruption and out-of-range token IDs,
IO5 corruption and invalid rosters, and live C1 checksum, roster and
shape rejection. Plain external formats rely on explicit import metadata
and validate structure. Checksum rejection applies where an expected
checksum is available.

The two tagged MOD5 safetensors routes cast the trained weights to F16 or BF16
and restore F32 C1 for evaluation. They cover both tied and untied variants.
The gate compares every restored path, shape and alias against the source.
Each restored model produces a changed logits digest, repeatable in a second
fresh process. Test limits for the maximum absolute weight error and absolute
mean evaluation loss change are 0.001 and 0.002 for F16, and 0.008 and 0.010
for BF16. See the [wire contract](IO5_QUANTIZED_INTERCHANGE.md#tagged-mod5-safetensors).

## Running and measured results

Run `bash scripts/test-mod5-e2e-io5.sh` with the pinned toolchain on Ubuntu
22.04 x86-64. The script builds twice with `--strict-types --optimize 0
--no-stdlib` and fresh build and cache directories, compares the ELF bytes,
and records the SHA-256 values and training traces.

The replay on main `d0b1adb228842ee2cd3c018f3374fedb8aa902bb` used
`eshkol-r0-debug:20260928` with network disabled, Ubuntu 22.04,
Clang/LLVM 21.1.8, and Eshkol
`fe9dfd5241a1f4c4f58dee8442f44e4ff95e55b9`. The untied model passed
12 numerical gradient samples and the tied model passed 11, one selected
coordinate per distinct live parameter. Both loss traces decreased on every
SGD step. All four end-to-end tests passed, including the ten IO5 round trips.

| SGD step | Untied mean loss | Tied mean loss |
|---:|---:|---:|
| 0 | 2.7694186496899564 | 2.855940798976941 |
| 1 | 2.7055240010175532 | 2.7925579130843405 |
| 2 | 2.6426960779905033 | 2.7404191715469755 |
| 3 | 2.5774006572314039 | 2.6901400330723062 |
| 4 | 2.5065263322588809 | 2.6354853481382041 |
| 5 | 2.4271715651356338 | 2.572202382986108 |
| 6 | 2.3366342245822134 | 2.4982455354921957 |
| 7 | 2.2326951496564007 | 2.4144605056984192 |
| 8 | 2.1143023941731909 | 2.3239122359837445 |
| 9 | 1.9824969699220847 | 2.2288863223227557 |
| 10 | 1.8408352730164956 | 2.1292195400083935 |
| 11 | 1.6945738379979245 | 2.0254713480357975 |
| 12 | 1.5492397748056204 | 1.923272295153039 |

| Artifact or payload | SHA-256 |
|---|---|
| Both AOT ELF builds | `ae7a1912c69354e3a0b672b9eb9313ea514078c7ac734f854b7e8661edcee4e4` |
| Untied C1, including all five restores | `362ad110daf3856879bdab074dc6b257771040b04a93901a05c95e435836bc87` |
| Tied C1, including all five restores | `44148061ce9129e8931a346a6604c12165b8186e597a19faed37cd33b8f01a41` |
| Untied evaluation logits | `48fea377772ead7ca60fa5deea440a209a894af54cb59e3a55ae89b880c08171` |
| Tied evaluation logits | `5db767f0ab9f65c3122fda29db9e5109d281c8f66ed8916bb161acc1b76feb83` |

The exact binary64 final losses are `0x1.8c9afa5673d9fp+0` (untied) and
`0x1.ec5b92b8fc339p+0` (tied).

To use an executable produced with the same flags, run these commands from
a working directory where it can write and read the fixture:

```sh
mkdir corpus
./mod5-e2e --mode write-corpus corpus
./mod5-e2e --mode train-save trained.etcp
./mod5-e2e --mode load-eval trained.etcp
```

Pass `--tied` after the output path to train with shared weights. Evaluation
selects the variant from the checkpoint alias group.

This gate covers a single deterministic D1 window and this decoder shape on
the pinned CPU toolchain. The checkpoint persists model weights and logical
ties. Training resume, optimizer state, alternate devices, and execution by
HF or GGML model runtimes require separate validation.

## Trained Q8_0 GGUF scoring

The same gate exports both trained variants as tagged `eshkol-decoder-v1`
GGUF with explicit F32 fallback, then imports to C1 and scores the D1 window
in fresh CPU F32 processes. The `[16,32]` FFN down projection occupies 16
Q8_0 blocks (544 bytes). The eight other matrices and three RMSNorm vectors
retain their exact F32 bits. Tensor payloads total 9,952 bytes versus 11,456
bytes for F32. The importer restores each variant's C1 alias topology,
including both head and embedding paths of the tied model.

The test independently inspects the wire descriptors, scales and signed
quants, then checks the decoded weights, repeatable scores, changed logits
digests and mean-loss drift. A corrupt quant byte must fail import before
creating a C1 file or replacing an existing one.

Ubuntu 22.04 with Clang/LLVM 21.1.8 produced byte-identical AOT executables
from two fresh builds of source tree `02964ade`. All six MOD5 end-to-end
tests passed, including the F16 and BF16 safetensors routes and both Q8_0
scoring cases. The Q8_0 gate requires nonzero absolute mean-loss drift of
at most 0.01 for both variants.

| Variant | Imported mean loss | Absolute mean-loss drift | Maximum absolute weight delta |
|---|---:|---:|---:|
| Untied | 1.5492229154686037 | 1.686e-5 | 5.924e-4 |
| Tied | 1.9232759077819499 | 3.613e-6 | 5.590e-4 |

## Width-16 C2 storage prerequisite

The native opt-in proof covers the fixture's 16-token vocabulary, width 16,
FFN width 32 and key/value width 8. All 12 logical C1 paths use `[16]`,
`[8,16]`, `[16,16]`, `[16,32]` or `[32,16]`. The rank-one row already covers
`[16]`. The private I2 1.2 descriptor with evidence
`I2:bounded-exact-f32-storage.copy-v3` appends the four exact matrix rows to
I2 1.1. It advertises deterministic CPU-f32 `storage.copy` through K1 ABI
1.0. Dispatch uses the existing dense, zero-offset, non-overlapping copy
preflight and copies the bytes without reinterpretation.

Run `scripts/test-mod5-width16-storage-copy.sh [evidence-directory]` for the
native and sanitizer proof. It checks the merged fixture's roster, both exact
descriptors and K1 reports, legacy and width-16 copies, and unchanged buffers
on unlisted shapes and an equal-byte mismatched view. The opt-in build exposes
one hidden accessor. The canonical accessor still returns I2 1.1 and the
existing K2 audit rejects both I2 1.2 and attempts to relabel its descriptor.
Default K2 rejects all four new matrix requests at the capability check used
by C2 before reconstruction.

The next gate is an independently reviewed K2 profile with fixed provider
selection and an exact native descriptor, live K1 row and Eshkol report audit.
The report must authenticate its process, live generation and provider profile
when the existing public C2 LOAD path requires each authenticated staged model
and optimizer descriptor. The supported C2 witness must prove tied and untied
LOAD, byte-identical SAVE, owner release, and early rejection of a forged or
stale report, a report from the default profile, and unlisted shapes. Native
storage admission alone does not establish optimizer or training resume.

### V=256 storage-copy candidate

The [V=256 scoring fixture](EVAL5_BENCHMARKS_CONTAMINATION.md#measured-v256-compiled-scoring-witness)
keeps this decoder's width-16 block and uses the canonical T1 byte tokenizer.
Its head and embedding both have shape `[256,16]`. The private flag
`ET_I2_PRIVATE_MOD5_WIDTH16_V256_STORAGE_COPY` adds that exact row through
`et_i2_private_mod5_width16_v256_storage_provider_v1()`. The hidden accessor
returns `eshkol-transformer-f32` version `1.3`, evidence
`I2:mod5-v256-exact-f32-storage.copy-v1`, and K1 ABI 1.0. Its deterministic
`tensor.f32/storage.copy` row includes the complete I2 1.2 shape set plus
`[256,16]`. The I2 1.1 and V=16 I2 1.2 descriptors both reject the added
shape, including when built in the same object as I2 1.3.

Run `CC=clang-21 bash scripts/test-mod5-width16-storage-copy.sh --v256
[evidence-directory]` on the supported Ubuntu 22.04 x86-64 toolchain. The gate
checks the generated V=256 roster, all admitted rows, byte-exact copies and
untouched buffers on transposed, neighboring and equal-byte mismatched shapes.
It pins standalone object symbols and rejects both opt-in descriptors at the
default K2 audit, including relabeled variants. The optimized, repeated and
ASan/UBSan/LSan V=256 K1 reports are 3,225 bytes with SHA-256
`50e09d8e0bf757492e1a0c10aacaf58ba124d18f6e48b65cf3f21f41dd288ab6`.
The combined build also checks the original I2 1.1 and I2 1.2 report hashes.
Explicit K2 profile admission and tied/untied C2 LOAD/SAVE remain separate gates.


## Live V256 decoder and AdamW witness

The opt-in witness reuses the pinned V256 decoder, C1 initial weights, and
tied-gradient check from the EVAL5 and gradient generators. Its dataset
comes from the existing V256 T1/D1/D2 fixture. The witness checks the
tokenizer artifact SHA-256 and parses those same bytes through the D2
aggregate's T2 owner. Each profile opens a fresh D2
reader and consumes six full eight-token batches. The live borrowed input
and target views supply the decoder tensors. The runtime checks each full
mask and records the D2 cursor and token bytes for independent verification.

The untied profile enrolls 12 P1 destinations. The tied profile enrolls
11 distinct destinations and gives the embedding path the canonical
`head.weight` handle. It checks both backward contributions before sending
their sum to that head. The test uses the existing atomic I2 gradient
transfer with one already-normalized contribution per destination and
checks the stored payload and metadata. It uses the accepted dense CPU-f32
O2 AdamW step, clears gradients, and rebuilds every decoder tensor from
native parameter bits before measuring post-update loss.

The guarded runner retains the transcript and the complete native
parameter, gradient, first-moment and second-moment words per update.
Its independent verifier checks both losses for every row against the
MOD5 forward oracle and checks each output word against the fixed binary32
AdamW recurrence. Two fresh processes per profile must produce identical
transcripts and bit traces. This gate covers live training and a C1 initial
model. It precedes the K2 profile binding, C2 continuation, and release
qualification.

```bash
python3 -B -m unittest tests.mod5.test_mod5_v256_decoder_adamw
MOD5_V256_DECODER_ADAMW_SLOT=1 bash tests/mod5/test-mod5-v256-decoder-adamw.sh /absolute/fresh-evidence
```

The source, native adapters and evidence verifier have local checks. The
supported AOT gate needs an assigned build slot.

## V256 tied and untied O2 continuation witness

Run `CC=clang CXX=clang++ bash scripts/test-mod5-v256-o2-continuation.sh` to
exercise the native C11 width-16 V=256 MOD5 -> I2 -> O2 continuation witness
in `tests/mod5/test_mod5_v256_o2_continuation.c`. The runner builds
`build/mod5/libeshkol_transformer_mod5.a` via `scripts/build-mod5.sh`, runs an
`-O2` binary with `-ffp-contract=off -fno-fast-math -fexcess-precision=standard
-frounding-math`, repeats the binary under AddressSanitizer,
UndefinedBehaviorSanitizer, and LeakSanitizer (`detect_leaks=1:halt_on_error=1`),
and compares stdout byte for byte.

Both variants share the canonical V=256 width-16 decoder geometry (1 layer,
hidden width 16, FFN width 32, 4 query heads, 2 KV heads, head width 4, context
8, RMSNorm epsilon 0.125, causal GQA attention, SwiGLU) and train over the six
deterministic eight-token documents from `tests/mod5/mod5_v256_c2_fixture.py`
starting from the pinned V=256 initial weights:

- **Untied**: 12 unique parameters (10,544 binary32 words), including separate
  `[256,16]` `head.weight` (slot 9) and `[256,16]` `token_embedding.weight`
  (slot 11).
- **Tied**: 11 unique parameters (6,448 binary32 words), sharing canonical slot 9
  `head.weight` (`[256,16]`) and summing embedding and output-head gradients
  into that single destination.

Each update runs MOD5 forward/backward through `et_mod5_kernel_provider_v1()`,
commits gradients atomically through `tests/mod5/mod5_v256_c2_transfer.c`
(`et_mod5_v256_test_gradient_transfer_v1`), and steps O2 binary32 AdamW with
per-parameter options, positive weight decay, global-L2 gradient clipping
(`clip_max = 0.5`), and a linear warmup/decay schedule (`warmup = 4`,
`total = 6`, `minimum_ratio = 0.25`, schedule factors `0.25 -> 0.50 -> 0.75 ->
1.00 -> 0.625 -> 0.25`). At update 2, the witness snapshots all parameter bits,
`exp_avg` and `exp_avg_sq` moment bits (asserting every parameter has nonzero
moments), per-parameter options, completed update count, schedule factor, and
forward logits/loss; releases the source snapshot; reconstructs a detached
`et_o2_optimizer_state` via the C2 O2 reconstruction seam; creates a fresh
recipient with distinct `et_f32_parameter` handles and a distinct constant,
unclipped optimizer; loads the detached state; releases it; and continues for
four more updates (updates 3 through 6). Weights, `exp_avg`, `exp_avg_sq`,
options, completed update counts, schedule factors, all 2,048 binary32 logits,
and binary64 loss bits must match the uninterrupted 6-update run bit-for-bit at
the split boundary and after every continuation update.

Before continuation, the witness runs central finite-difference gradient checks
(`step = 1/512`) across all 12 untied slots and all 11 tied slots, including
repeated-token (`34`) `[256,16]` embedding/head gradient accumulation, explicit
decomposition of tied `head.weight` into nonzero head-only + embedding-only FD
contributions, and zero-embedding verification on target-only token `255`.

Negative coverage verifies:

- Tied vs. untied roster count mismatch on `et_o2_optimizer_load_state_v1`
  (`ET_O2_STATUS_SHAPE_MISMATCH`), leaving recipient state bit-exact intact.
- Wrong `[256,16]` shape/stride (`[16,256]` transposed and `[4096]` rank-1 at
  `head.weight`, plus `token_embedding.weight` for untied) rejected by both
  `et_o2_optimizer_load_state_v1` and `et_mod5_v256_test_gradient_transfer_v1`,
  and mismatched element count rejected in `et_o2_optimizer_state_reconstruct_set_v1`.
- Tampered O2 moments (`NaN` / negative `exp_avg_sq`, `+Inf` `exp_avg`),
  tampered O2 options (`beta1 = 1.0`, negative `lr`, `clip_max = 0`, `NaN`
  weight decay on a live state), pre-commit reconstruction failpoint rollback,
  and released detached state reuse (`ET_O2_STATUS_INVALID_STATE`), with
  `et_o2_test_live_counts_snapshot_v1` verifying exact live-count restoration.
- Injected non-finite gradients (`NaN` / `+Inf` rejected atomically at I2
  transfer, and overflowing-norm `FLT_MAX` pairs rejected at
  `et_o2_optimizer_step_v1` with `ET_O2_STATUS_INVALID_STATE` /
  `ET_O2_CODE_NONFINITE`) leaving live weights, live moments, counters, schedule
  factor, and live counts bit-exact untouched prior to `zero_grad` and clean
  continuation retry.

Host CachyOS Clang 22.1.8 compatibility-only measurements (pinned Ubuntu 22.04
Clang 21 container replay pending host `/run/user/1000` inode cleanup):

| Variant | Unique parameters | Total words | Clipped steps | Doc-0 mean loss (step 0 -> 6) | Final doc-0 binary64 loss bits |
|---|---:|---:|---:|---:|---|
| Untied | 12 | 10,544 | 4 / 6 | `5.540828101 -> 5.359739106` | `0x4015705f72c099da` |
| Tied | 11 | 6,448 | 3 / 6 | `5.570804470 -> 5.415196086` | `0x4015a92929acfaa6` |

Explicit scope limits: this witness is an in-process native C11 component
continuation proof (MOD5 -> I2 -> detached O2 reconstruction/reload). Full
Eshkol AOT C2 file LOAD/SAVE continuation with K2 V=256 profile binding,
cross-process D2/X1/RNG resume, and pinned Ubuntu 22.04 Clang 21 container
qualification remain separate gates.

## V256 tied and untied Eshkol C2 continuation witness

The opt-in Eshkol C2 continuation witness (`tests/mod5/mod5_v256_c2_witness.esk`,
`tests/mod5/mod5_v256_c2_witness_bridge.{h,c}`, and `scripts/test-mod5-v256-c2.sh`)
composes the canonical C2 aggregate (`native/c2_wave2_root.esk`), the explicit
V=256 K2 storage profile (`native/k2_mod5_v256_extension.esk` compiled under
opt-in `-DET_K2_PRIVATE_MOD5_V256 -DET_I2_PRIVATE_MOD5_WIDTH16_STORAGE_COPY
-DET_I2_PRIVATE_MOD5_WIDTH16_V256_STORAGE_COPY`), the MOD5 V=256 staging policy
(`native/c2_mod5_v256_stage_policy.esk`), the `tests/mod5/mod5_v256_c2_fixture.py`
T1/D1/D2/X1 inputs, `tests/mod5/mod5_v256_c2_transfer.c`, and the MOD5 K1
provider (`et_mod5_kernel_provider_v1()`). Default `K2` and ordinary `C2` builds
remain untouched.

### Contract

- **Untied variant (12 unique parameters / 36 staged descriptors / 126,528 payload bytes)**:
  12 logical C1 entries (`[8,16]`, `[16,16]`, `[16,32]`, `[32,16]`, `[16]`, and
  separate `[256,16]` `head.weight` and `token_embedding.weight`) plus 24 O2
  moments (`exp_avg` and `exp_avg_sq`), organized into two O2 groups (matrices
  with weight decay `0.015625f` and RMSNorm vectors with weight decay `0.0f`),
  global-L2 gradient clipping (`clip_max = 0.5f`), and a linear warmup/decay
  schedule (`warmup = 4`, `total = 6`, `minimum_ratio = 0.25f`, factors
  `0.25 -> 0.50 -> 0.75 -> 1.00 -> 0.625 -> 0.25`).
- **Tied variant (11 unique parameters / 34 staged descriptors / 93,760 payload bytes)**:
  12 logical C1 entries with one canonical `head.weight` /
  `token_embedding.weight` alias group storing equal-bit `[256,16]` payloads at
  both paths and summing both gradient contributions into canonical
  `head.weight`, plus 22 O2 moments.
- **Admission and restoration**: `c2-checkpoint-load-with-admission-internal`
  verifies every staged model and moment descriptor against
  `k2-mod5-v256-request` / `k2-mod5-v256-require` (authenticating the V=256
  report and rejecting ordinary/forged reports before shape matching) and runs
  `c2-mod5-v256-check-stage!` before any I2 or O2 reconstruction. The receiver
  then checks exact T1 tokenizer identity, canonical X1 bytes and fingerprint,
  and D2 epoch-start cursor match against its freshly opened D2 reader, asserts
  nonzero `exp_avg` and `exp_avg_sq` for every canonical parameter and equal-bit
  tied payloads, seeks D2, reconstructs a detached O2 owner, restores a fresh
  live receiver initialized with a distinct constant-schedule unclipped config,
  and verifies idempotent `c2-public-trainer-state-release!`.
- **Continuation equivalence**: for both untied and tied variants, both
  in-process (`live`) and fresh OS processes (`uninterrupted` 6 updates vs.
  `produce` 2 updates -> fresh-process `resume` 4 updates) must produce
  byte-identical C2 checkpoint files (`split`/`2.c2`..`6.c2`), exact D2 cursor
  bytes matching `fixture.json`'s independent oracle across ordinals `0..6`,
  exact O2 schedule factors and completed-update counters, and exact binary64
  loss bits and all 2,048 binary32 logit bits at every shared boundary and
  post-update-6 doc-0 evaluation.
- **Negative coverage (zero model decode, clean staging release, untouched files)**:
  - Forged K2 report (`invalid-argument`), genuine default K2 report on V=256
    and overlapping `[16]` checkpoints (`unsupported` before shape matching),
    and ordinary public `c2-public-checkpoint-load` on V=256 images (`unsupported`).
  - Tied-vs-untied C2 reload mismatch (`shape-mismatch` in stage policy).
  - Invalid `[16,256]` transposed geometry (`unsupported` in V=256 K2) and
    non-MOD5 `[16]` roster (`shape-mismatch` in stage policy).
  - Corrupted C2 checksum / 1-bit flip (`corrupt-data`).
  - Mismatched X1 `run.seed` (`1730` vs. `1729`), mismatched D2 corpus manifest
    (alternate D1 corpus), and valid-checksum mismatched T1 byte tokenizer
    fingerprint (all rejected before live restore with pre-existing output
    sentinel files preserved untouched).
  - Released-owner SAVE rejection (`invalid-state`) and no-overwrite existing
    file rejection (`io`), preserving existing checkpoint bytes.

### Build, test command, and execution status

Run on the pinned Ubuntu 22.04 x86-64 / Clang 21.1.8 / Eshkol `fe9dfd52`
toolchain (set `MOD5_V256_C2_EVIDENCE_DIR` to an empty absolute directory to
retain a sealed receipt):

```bash
bash scripts/test-mod5-v256-c2.sh
```

Execution status:

- **Pinned Ubuntu 22.04 / LLVM 21.1.8 / Eshkol `fe9dfd52` AOT-verified**:
  - Replay container: `eshkol-checked-promotion-llvm21:20260922`
    (`f31d1db76958`) with `--network none --memory=6g`, Ubuntu 22.04 x86-64,
    Clang/LLVM `21.1.8`, and Eshkol `fe9dfd5241a1f4c4f58dee8442f44e4ff95e55b9`
    (`eshkol-run` SHA-256
    `55a552fbf25a2c26daf2f951ad4ff0a9259228ba41f88bed70083849444683b2`).
  - Clean verified source snapshot: commit
    `9ce7f16967ee5b6e50cde332da3b62f27b41f7b7` (tree
    `f41fdf20ae693dde92756eda1c7df3af7d2df8c3`), sealed evidence `SHA256SUMS`
    digest `c10c7f4260ced7838efb17a4da0d3c36e0df2854da9e5c310569f5fbdf94591f`.
  - Gate summary: `MOD5/V256-C2 PASS untied (36 tensors) + tied (34 tensors):
    2 live + 24 fresh-process runs, 14 exact C2 + 14 exact loss + 14 exact
    logit + 16 exact cursor comparisons, 14 no-output rejections` (exit 0, empty
    stderr across native build, bridge test, Eshkol AOT compile, and all 26
    live/fresh runs).
  - Built binaries:
    - AOT ELF (`mod5-v256-c2`, `73,833,688` bytes):
      `bdb1fafda064e3adf9d2ee82c2943ac3be52fd5b76bedab73d01631d06655bdb`
    - Native archive (`libmod5_v256_c2_witness.a`, `564,296` bytes):
      `f709549c24e16e753251f53593f1293fb5c2389e8afcab9a92258d7a82e9b183`

| Variant | Staged tensors | Payload / C2 bytes | Live checks | Split `2.c2` SHA-256 (exact across `split`/`loaded`/`receiver`/`uninterrupted`/`produce`/`resume`) | Final `6.c2` SHA-256 (exact across `source-6`/`receiver-6`/`uninterrupted`/`resume`) | Doc-0 mean loss (`update 1 -> post-update 6`, binary64 bits) | Final doc-0 logits SHA-256 |
|---|---:|---:|---:|---|---|---|---|
| Untied | 36 (12 params + 24 moments) | `126,528` / `133,000` | 262 | `a0a130504b1d5c73ff9ddd1182b867747d318fe4df80023fc76767b42cf3ac79` | `4b00ff83ac32573ab72c8e1b51581b46c7947c4d3f8cb5e9141376ef73b5934d` | `5.540828100567890 -> 5.364017283124280` (`0x401629ced772c99d -> 0x401574c0f258ca4c`) | `0179f639b38ecee0496071c55191c5ec34a524cc95487da6eff8d507a53c6b59` |
| Tied | 34 (11 params + 22 moments) | `93,760` / `100,079` | 260 | `b5c97b4f2194ca113ad1c85e2f0ae385df49b4b4fe70c51947f4fa258a4e499a` | `11af8d319f510fded3128d139a148f34a608e5f5100970d06746a813fefd4dc7` | `5.570804470485649 -> 5.418391935022394` (`0x40164880f79495f9 -> 0x4015ac6eef77534b`) | `2146de9a05356b8e0481b5e6e60a03e74bdb19194ded7d2cdd421e2217e8b643` |

  - Negative-case summary:
    - In-process live rejections (both variants, zero model decode, zero owner
      publication, clean staging release): forged K2 report (`invalid-argument`),
      genuine default K2 report on V=256 and overlapping `[16]` checkpoints
      (`unsupported`), ordinary public C2 LOAD on V=256 (`unsupported`),
      tied/untied mismatch (`shape-mismatch`), non-MOD5 `[16]` roster
      (`shape-mismatch`), transposed `[16,256]` geometry (`unsupported`),
      released-owner SAVE (`invalid-state`), and no-overwrite existing-file SAVE
      (`io`).
    - Fresh-process resume rejections (14 total, 7 per variant, empty stderr,
      single-line diagnostic, pre-existing `.sentinel` file preserved
      byte-exact): `reject-corrupt` (`exit 2`, `corrupt-data` at checksum offset
      `132968` untied / `100047` tied), `reject-wrong-tie` (`exit 2`,
      `shape-mismatch`), `reject-transposed` (`exit 2`, `unsupported`),
      `reject-overlap` (`exit 2`, `shape-mismatch`), `reject-x1` (`exit 1`, X1
      identity), `reject-d2` (`exit 1`, D2 epoch-start cursor), and `reject-t1`
      (`exit 1`, T1 tokenizer identity).
  - Standalone C11 bridge test `tests/mod5/test_mod5_v256_c2_witness_bridge.c`
    also passed inside the pinned Clang `21.1.8` build (matching the native O2
    continuation witness's per-slot-delta doc-0 binary64 loss bits
    `0x4015705f72c099da` untied and `0x4015a92929acfaa6` tied) as well as under
    host CachyOS Clang 22.1.8 ASan/UBSan/LSan.
