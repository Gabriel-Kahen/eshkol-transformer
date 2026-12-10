# Development roadmap

Status values: `planned`, `active`, `blocked`, `review`, `complete`.

## Current integration

- [PR #303](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/303)
  (`6f9387a3`, [27/27 required CI `47404677461`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47404677461)),
  [PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304)
  (`27eab184`, [26/26 required CI `47392694479`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47392694479)),
  and [PR #308](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/308)
  (`16c7d622`, [26/26 required CI `47416529840`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47416529840),
  incorporating PRs #305–#307 and #309) are merged on `main`:
  1. `tr3-public-installed` (public `transformer.trainer`, true-f32
     `metrics-ref`, `trainer-evaluate!`, one-batch overfit, held-out
     improvement, and fresh-process exact resume) is admitted to required CI
     (PR #303).
  2. [C2 handler-order #121](C2_HANDLER_ORDER.md) and
     [E3-P1 final-runtime #108](E3_P1_MODES.md) gates are sealed on `fe9dfd52`
     with clean exit-0 receipts and live `nm`/provenance checks, alongside
     `CLI3` resumed (`1+1`) vs uninterrupted (`2`) cross-command parity
     (PR #304). Together PR #303 and PR #304 close `C2` (#121), `E3-P1`
     (#108), `W3-GUARD`, `G3-C4-NATIVE`, `G3-C4 Step 4a static checker`,
     `G3-C4 Step 5/8A gate repair`, and `TR3-METRICS` as `complete`.
  3. The complete `G3-C4` `P2/G2` multi-token (`1..2` + EOS) stack in
     [G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md](g3/G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md)
     and [G3_C4_P2_G2_PUBLIC_PACKAGE.md](g3/G3_C4_P2_G2_PUBLIC_PACKAGE.md) is
     merged on `main` (PRs #304 and #308): call-bound A2 read/staged leases,
     private Eshkol terminal close (`checks=3199` native, `104` AOT), detached
     logical I1 clone (`2884`+`398` native, `115` AOT), opt-in facade (`2037`
     native, `109` AOT), C1 save/reload & trained-weight witness (`in-process
     checks=207`, `fresh-process parity cases=6`), localized installed public
     `G3-G` `P2/G2` package (`lib/transformer/generation_p2g2.esk` with 15
     public wrappers including `p2g2-model-save-checkpoint!` /
     `p2g2-model-load-checkpoint!`, dedicated `scripts/build-e1b-consumer-g3g-p2g2.sh`
     preserving M3 predecessor SHA-256 pins, two-build byte-identical
     `libeshkol_transformer_g3g_p2g2.a` sha256 `db5f4478...`, `checks=173`
     across normal/repeat/ASan+UBSan+LSan, 0 private symbol leaks), and public
     Eshkol-native `CLI3` `P2/G2` executable (`src/eshkol_transformer/cli_p2g2.esk`
     with `checkpoint-save-p2g2` and `generate-p2g2 --checkpoint`,
     `positive=22 negative=48` across normal/repeat/ASan+UBSan+LSan, 0 private
     symbol leaks). Zero installed P1/G1/CLI3 drift.
- **E3 R1 Stage 3 partial-pin denial** at site 4, ordinal 7, occurrence 1
  passed independent result review on `ed78bebb` / tree `c86f30d0`.
  The [qualified-host receipt](e3/E3_STAGE3_ADMISSION_20261115.md#accepted-qualified-host-stage-3-receipt)
  records the corrected 172 non-instrumentation and 59 ASan imports, all eight
  normal/repeat/poisoned/sanitized runtime cases, and the 173-file seal.
  [PR #314](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/314)
  ported the gate and five-site fault test infrastructure to `main` (`ef91ac71`).
  [Required CI](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47692605286)
  covered the native E3 and partial-pin tests. The combined
  compiled gate on the current source closure still needs a qualified run with
  at least 32 GiB free on the evidence filesystem. The remaining E3 §9 cuts
  and complete-call retention are open.

- **E3 R1 Stage 8 CE preinvoke** has a guarded source candidate for site 5,
  ordinal 0, occurrences 1 and 2. The existing native gate proves that the
  denied CE dispatch is skipped and that occurrence 2 follows a completed
  batch. The [bounded AOT matrix](e3/E3_SECTION9_COMPILED_ACCEPTANCE_MATRIX.md#bounded-stage-8-ce-preinvoke-candidate)
  is pending qualified execution and result review.

- **E3 R1 Stage 9 L3S preinvoke** ports the historically reviewed site 6,
  ordinal 0 selector for occurrences 1 and 2. The native witness checks
  completed CE, zero L3S dispatch at denial, and a completed prior batch for
  occurrence 2. The [bounded AOT matrix](e3/E3_SECTION9_COMPILED_ACCEPTANCE_MATRIX.md#bounded-stage-9-l3s-preinvoke-candidate)
  is pending qualified execution and result review.

- **E3 R1 Stage 10 correctness preinvoke** ports the independently reviewed
  site 7, ordinal 0 selector for occurrences 1 and 2. The native witness
  requires successful L3S reduction and zero correctness dispatch at denial.
  The [bounded AOT matrix](e3/E3_SECTION9_COMPILED_ACCEPTANCE_MATRIX.md#bounded-stage-10-correctness-preinvoke-candidate)
  is pending qualified execution and result review.

- **E3 R1 Stage 11 accumulation preinvoke** ports the independently reviewed
  site 8, ordinal 0 selector for occurrences 1 and 2. The native witness
  checks completed correctness, zero accumulation dispatch at denial, and
  exact preservation of both sum banks and count pairs.
  The [bounded AOT matrix](e3/E3_SECTION9_COMPILED_ACCEPTANCE_MATRIX.md#bounded-stage-11-accumulation-preinvoke-candidate)
  is pending qualified execution and result review.

- **E3 R1 Stage 12 publication precommit** has a guarded source candidate
  for site 2, ordinal 0, occurrence 1. The native predecessor exercises
  the denial before the first write and compares all six publication
  sentinels. The [bounded AOT matrix](e3/E3_SECTION9_COMPILED_ACCEPTANCE_MATRIX.md#bounded-stage-12-publication-precommit-candidate)
  adds independent-twin retry and is pending qualified execution and result
  review.

- **E3 M1 wrong-target and mean-of-means** has a
  [bounded packed-single gate](e3/E3_SECTION9_COMPILED_ACCEPTANCE_MATRIX.md#bounded-m1-packed-single-gate)
  that checks the full mutant frames and exact first numerical errors.
  All six packed-single runs reproduced the sealed historical F outputs. Fresh
  linked current-tree compilation and its result review remain pending.

- **E3 M2 sum-order and padded-position** uses the same frozen three-batch
  packed-single corpus for both [bounded numerical gates](e3/E3_SECTION9_COMPILED_ACCEPTANCE_MATRIX.md#bounded-m2-sum-order-and-padded-position-gates).
  Both historical compiled mutations have independently accepted results.
  The gates require the exact third-batch numerical error, empty stdout and
  no mutant transcript. Fresh linked current-tree qualification and the
  rest of the M2 matrix remain open.

- **E3 M2 capacity denominator and early exponential** has
  [two test-only modes](e3/E3_SECTION9_COMPILED_ACCEPTANCE_MATRIX.md#bounded-m2-capacity-denominator-and-exp-before-global-gates)
  on the same three real packed-single batches. Their archived witnesses
  isolate the final-row weight and final perplexity respectively. Fresh
  linked current-tree qualification remains subject to the 32 GiB guard.

- **E3 M2 missing batch and second normalization** has
  [two bounded gates](e3/E3_SECTION9_COMPILED_ACCEPTANCE_MATRIX.md#bounded-m2-missing-batch-and-second-normalization-gates)
  for a dropped third K1 update and a second division by global weight.
  The historical evidence covers both individual mutations on genuine
  packed-single inputs. Fresh linked current-tree qualification remains open.

- PR #265's installed CLI3 artifact `15173825352` from run `45941244549`,
  attempt 1, passed offline Ubuntu 22.04 x86-64 replay on exact accepted tree
  `e0dae2e168700c2416a8f7f32efd5f6801f9fe0c`. The executable SHA-256 is
  `cd1360b45ff7919eecba2e83b96167768d4cdd42fef115967f8865f0c2429611`.
  The uninterrupted, 1+3, and chained one-update paths produced the same
  four-update C2 checkpoint, SHA-256
  `67ee14d747dfbaafeba1218eb03522b839c3d3339cd07290dc54eeefe12846ab`.
  Five installed D1 and ten installed DATA4 tests passed. The independent
  replay omitted three DATA4 fault-injection cases and covers the fixed
  CPU-f32, context-two, byte-tokenizer profile with one-byte generation.
  [Hosted CLI3 job](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45941244549/job/140315873781)
  [Artifact](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45941244549/artifacts/15173825352)
  [Replay record](CLI3_FIXED_BINARY_ARTIFACT.md#current-accepted-scope)

- The [proposed V=256 MOD5 C2 gate](MOD5_E2E_C1_IO5.md#proposed-width-16-c2-gate)
  uses the admitted I2 1.3 exact native storage descriptor for `[256,16]`.
  The opt-in K2 candidate audits the eleven-row K1 report in its own slot.
  All 22 pinned [K2 witness checks](K2_CAPABILITY_FACADE.md#private-mod5-width-16-v256-profile)
  passed. Hosted admission is pending. The
  [input fixture](MOD5_E2E_C1_IO5.md#v256-c2-continuation-input-fixture)
  supplies six full-context rows, canonical X1 expectations, and independent
  D2 cursor hashes for the two-update prefix and four-update suffix.
  The [independent V256 gradient witness](MOD5_E2E_C1_IO5.md#v256-cross-entropy-gradient-witness)
  stages full-mask `T=8` cross-entropy, separate head and embedding gradients,
  and canonical tied accumulation with seven preselected finite differences.
  The compiler-free fixture and oracle checks pass. Supported AOT execution
  and independent result review remain pending.
  A source-private C2 candidate shares the guarded load path and validates
  the exact model, optimizer and X1 roster before reconstruction. Its
  private-profile binding and live load and continuation gates remain open.
  The [live V256 decoder and AdamW witness](MOD5_E2E_C1_IO5.md#live-v256-decoder-and-adamw-witness)
  stages six exact T1/D1/D2 rows through the pinned backward pass, canonical
  I2 transfers, native O2 updates and decoder weight refresh. Focused source,
  native adapter and independent evidence-verifier checks passed. The
  supported AOT run remains pending.

- [PR #259](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/259)
  merged the MOD5 gradient-storage witness, private C2 SHA span experiment,
  and V256 EVAL5 input-binding and live-scoring witness at `443dad4b` on
  exact tree `443b4fdc`. All
  [26 required jobs](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45883398570)
  passed on that tree. Live contamination-audit and benchmark-manifest
  composition remain open.

- The private C2 model checksum and opt-in P1 compiler pairing landed
  together at `513d2ede`/tree `a00f1033`. Both the C2 candidate and the
  combined tree passed 26 required jobs. The combined run used the default
  serial P1 schedule. The downloaded CLI3 binary passed the fixed-profile
  replay on the same source tree.
  [C2 PR #254](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/254)
  [Combined PR #255](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/255)
  [Required run](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45773952998)
  [Artifact record](CLI3_FIXED_BINARY_ARTIFACT.md)
- [PR #253](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/253)
  admitted the fixed CPU-f32 MOD5-C live training and lossless interchange
  witness at `46204807`/tree `5e5848da`. The tied and untied variants each
  ran 12 SGD updates and crossed five lossless IO5 routes with byte-identical
  C1 checkpoints and exact fresh-evaluation bits. All
  [26 required jobs](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45755755178)
  passed, and the
  [main run](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45764903430)
  reused the exact-tree evidence. The opt-in
  [MOD5/O2 continuation gate](MOD5_O2_CONTINUATION.md) covers exact CPU-f32
  AdamW component continuation on the native MQA and GQA block fixtures.
  Fresh-process MOD5 checkpoint resume and additional device,
  dtype, and quantized paths remain open.
- The [width-16 MOD5-C storage proof](MOD5_E2E_C1_IO5.md#width-16-c2-storage-prerequisite)
  exercises a private I2 1.2 descriptor for the four missing matrix shapes.
  The ordinary I2 1.1 build retains its original direct storage-copy
  dispatch. Capability-driven shape dispatch requires the private build flag.
  Default K2 rejects those requests and the candidate descriptor. The K2
  profile contract and supported C2 LOAD/SAVE qualification remain open.
- The [width-16 V=256 storage-copy candidate](MOD5_E2E_C1_IO5.md#v256-storage-copy-candidate)
  adds the exact `[256,16]` head and embedding row through a separate hidden
  I2 1.3 descriptor. The pinned native replay covers the synthetic bit-copy
  contract and exact reports. K2 profile admission remains open.
- [PR #251](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/251)
  merged the lossless MOD5 model mapping and live C1 interchange witness,
  the downloaded CLI3 artifact runner, and #249's three development witnesses
  at `d0b1adb2`/tree `ab9a1e2f`. All 26 required hosted jobs passed.
  The main run reused the exact-tree evidence, and the downloaded CLI binary
  passed its independent Ubuntu replay. [Artifact record](CLI3_FIXED_BINARY_ARTIFACT.md)
- Commit `738a4c19` admitted the standalone AC4 and MOD5-B AOT gates
  and the Wave 5 CI evidence reuse fix from
  [PR #248](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/248).
  Exact tree `06312986` passed 26 required hosted jobs. AC4 and MOD5-B
  also passed the focused native gates on pinned Ubuntu 22.04.
- The tested tree `cd85d8f2` at `c96697ef` contains the changes from
  [PRs #243–#247](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/247).
  Each PR passed 26 required hosted jobs on its exact head. The supported
  CPU-f32 CLI has an accepted fixed-profile four-update resume witness:
  uninterrupted, one-plus-three, and chained one-update C2 checkpoints match
  byte for byte. The [binary verification record](CLI3_FIXED_BINARY_ARTIFACT.md)
  identifies the tested executable and hosted artifacts. General resume,
  multi-token/EOS generation, and CPU-v1 admission remain open.
- The installed [DATA4 v2 report commands](DATA4_INSTALLED_REPORT.md) bind
  reports to the exact D1 manifest bytes. [PR #245](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/245)
  passed required CI and a downloaded-binary walkthrough including a
  same-summary report-swap rejection. Legacy v1 reports require regeneration.
- [PR #244](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/244)
  admitted six opt-in standalone foundations (MOD5, MP4, PA4-Wider, EVAL5,
  DIST5, AMD4) with a passing six-gate hosted diagnostic and required CI.
  [PR #246](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/246)
  admitted six opt-in corpus/generation tools with their passing hosted
  diagnostic and required CI. Default trainer/device dispatch and live model
  integration are outside those bounded contracts.
- [PR #243](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/243)
  admitted lossless mapped/sharded IO5; [PR #247](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/247)
  admitted bounded F16/BF16 safetensors and F16/Q8_0 GGUF interchange. The
  required IO5 job passed 42 cases and the pinned GGML Q8_0 decoder witness
  at 192 exact F32 bits. The opt-in `make test-io5-live-quantized` candidate
  adds independent external GGUF F16 and safetensors BF16 fixtures for the
  fixed CPU F32 M3 bridge admitted in PR #262. The gate checks the explicit
  IO5 import flags, exact tied C1 readback and drift across all 512 logits,
  and rejects missing mapping arguments and unequal tie values before
  publication. The external gate is limited to `eshkol-m3-v1`.
- The [tagged MOD5 safetensors candidate](IO5_QUANTIZED_INTERCHANGE.md#tagged-mod5-safetensors)
  adds F16 and BF16 IO5 interchange with explicit MOD5 identity, canonical
  rosters and logical ties. Its live MOD5-C gate evaluates restored F32 C1
  weights for both model variants. Quantized GGUF and external MOD5 import
  remain outside this candidate.
- CI topology unit discovery now runs O2's existing exact public facade and
  header-tree pin before the expensive suites. The O2 package command retains
  the same test and expected digest.
- CI topology unit discovery checks all seven predecessor source manifests
  enforced by the required `native-numerics`, `g3n-forward`, `g3s-sampling`,
  and `model-composition` suites. Stale pins fail before suite builds start.
- Full CPU-v1 admission depends on trained save/reload and continuation,
  public terminal generation, and supported E3 numerical and resource
  evidence. The [Wave 3 candidate](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/214)
  tracks the combined gate. The [E3 runner measurement](e3/E3_HOSTED_QUALIFICATION_20261115.md)
  records the resource shortfall on the standard hosted runner. Both one-use
  SAVE and replay packages were prepared and reviewed for the frozen
  [source tree `19506579`](https://github.com/Gabriel-Kahen/eshkol-transformer/tree/4d31964456212f84837387c2ba2bb23803438f69).
  They remain unclaimed. Launch requires at least 16 GiB available memory,
  8 GiB free swap, and 32 GiB free at each Docker and scratch location.
- On accepted `8d185344`, [hosted run 45646675969](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45646675969)
  passed `parameter-state`: 100m16s in the suite, after 2m10s of pinned
  toolchain verification. Its log has a 90m52s gap after the sanitized identity
  build and before the registry proof result. The P1 diagnostic candidate adds
  phase durations across that gap; it does not change assertions or establish
  a runtime reduction. A supported run with the same P1 inputs and these
  markers is needed to localize the cost.
- The exact diagnostic tree `ba0c02b0` at `22a28382` passed one isolated
  Ubuntu 22.04.5 / Clang 21.1.8 `parameter-state` run on 2026-11-25. The
  pinned toolchain check took 34s; the full P1 suite took 96m08s. The
  deterministic compile matrix dominated at 76m42s, followed by package
  builds at 9m51s, runtime/determinism at 6m53s, and the registry proof at
  2m06s. The 110-line compiler timing log recorded a 3,146,840 KiB peak RSS.
  This local timing is characterization, not a hosted CI result or speedup
  claim. The full receipt is sealed at
  `/home/gabe/.codex/evidence/eshkol-p1-exact-phase-run-20261125/SHA256SUMS`.
  An isolated, default-off `P1_TWO_COMPILERS=1` prototype pairs independent
  public object compiles and the trusted test object with the registry AOT.
  Each has a separate cache/output/depfile/log path; timing lines retain their
  format. The heavy pair requires 8 GiB available memory headroom, while the
  169de76c serial peaks for those tasks were 2,784,368 and 3,008,724 KiB.
  Mock overlap, failure-status and child cleanup checks pass. The exact
  `8923e368` tree passed one isolated, network-disabled Ubuntu 22.04.5 / Clang
  21.1.8 `parameter-state` run with `P1_TWO_COMPILERS=1` and the same pinned
  compiler, build cache, limits, and sanitizer settings as the serial case.
  Both repeats, byte comparisons, sanitizer checks, negatives, and registry
  proof passed. The suite took 76m19s, including a 57m27s deterministic compile
  matrix, versus 96m08s and 76m42s in the serial local run. The sampled peak
  container-process RSS sum was 4,667,904 KiB; cgroup memory.peak was
  4,797,132,800 bytes. These are container-wide observations, not a compiler-only
  or serial-memory comparison. Host contention and initial memory differed, so
  this one local comparison is not a hosted speedup claim. Exact receipt:
  `/home/gabe/.codex/evidence/eshkol-p1-two-compiler-exact-20261125/SHA256SUMS`.
- The opt-in two-compiler [hosted diagnostic](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45743747737)
  passed the complete parameter-state suite with the pinned Ubuntu 22.04 and
  Clang/LLVM 21.1.8 toolchain. It checked out `261b8196`/tree `5be22737`.
  The suite ran in 64m17s, including a 49m08s compile matrix. Both scheduled
  heavy pairs passed their 8 GiB pre-launch check. That run measured
  single-compiler peak RSS and initial host headroom.
- The hosted paired and serial diagnostics passed the complete parameter-state
  suite on source `15f2522946b8ee13b9f166967a99f2665263d4d0` and tree
  `672e9da3d40061278e94ca0aa1954e98936afa7e`. The sealed comparison matched
  OS, Ubuntu 22.04 runner image `20261116.365.1`, toolchain and source-input
  identities, toolchain cache key and restore outcome, and all 67 compiler
  commands and exit statuses, including 43 expected failures. The suite step
  took 4,091 seconds paired and 5,166 seconds serial, an observed difference
  of 1,075 seconds (20.8% lower for the paired run). The runs used separate
  hosted machines.
  All six 250 ms paired traces observed overlap. The highest sampled sum
  across both compiler process groups was 7,487,873,024 bytes. The highest
  GNU time peak RSS for a single command was 4,248,352 KiB paired and
  4,271,924 KiB serial. Serial job-wide memory was unmeasured. Compiler
  pairing is opt-in.
  [Paired run 45934920829, attempt 1, job 140295806350](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45934920829/job/140295806350)
  [Serial run 45941958637, attempt 1, job 140318040542](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45941958637/job/140318040542)
  [Trace and comparison contract](https://github.com/Gabriel-Kahen/eshkol-transformer/blob/a2634ddfb33e82d9e3fe0dc169a999cb45294627/docs/P1_PAIR_MEMORY_TRACE.md)
- The required `parameter-state` suite has a candidate for memory-gated
  pairing. It checks for 8 GiB of headroom on the host and through the
  compiler's memory cgroup hierarchy before each paired phase and records
  each selection.
  Below the floor it runs those commands in serial order. Local runs and
  the other required suites default to serial. The candidate preserves the
  current compiler budgets and checks. An exact hosted run must establish
  that the required job completes and records the selected schedules.

## Parallel execution strategy

Work proceeds in dependency-aware waves. Within a wave, workstreams may run in
parallel in isolated worktrees. Contracts merge before downstream implementation.

The Wave 3 runtime pin now selects the fork's merged F32/master composition,
`Gabriel-Kahen/eshkol@fe9dfd5241a1f4c4f58dee8442f44e4ff95e55b9`
([PR #1](https://github.com/Gabriel-Kahen/eshkol/pull/1)). The preceding
`81298b4a` checked-promotion pin and its exact-source gates remain historical
evidence. On the supported Ubuntu 22.04/LLVM 21 image, the new pin passes a fresh
F0 build/configure, two AOT smokes, 41 B0 tests and 107 CI/topology tests. DD-10
module visibility requires explicit trusted X1/C1 helper imports; the new closure
packing requires the exact K2/D2 native readers to use 32-bit capture count and
arity bits 32–47. Their normal and sanitizer native checks pass. Dedicated X1
passes 111 native checks and its package/import/leakage gate; D1 builds and the
A0 declaration/compile fixture gate passes with fresh isolated compiler caches.
The rebuilt C2 aggregate passes its exact 81-definition/75-export/81-string
surface plus the complete public package gate, including load/save/release and
two byte-identical clean rebuilds. R0 executable audit, the other affected
packages and full supported CI still need this exact pin. No workstream status
changes solely from this bounded repin.

On exact `5fc65a0`, hosted PR #131 run `36430441598` exposed a later
`fe9dfd52` trusted-source closure order change in C2 SAVE, LOAD and public,
and the D2 shard-loader's instrumented aggregate. The scoped C2/D2 repin
orders `native/x1_config_private.esk` immediately before
`internal/t2/lib/t2_d1_bridge.esk`; it changes no source or surface counts.
Pinned Ubuntu 22.04/LLVM 21 SAVE/LOAD depfile probes and canonical C2/D2
package builds match the new 27/25/32/18-source manifests, while the old
pins fail exact comparison. The C2 public package gate passes the exact
81/75/81 surface, public LOAD/SAVE/release, isolation and byte-identical
clean rebuilds. The private SAVE gate passes strict Clang/GCC/C++ AOT,
runtime, parser, failpoints and sanitizers; the focused private LOAD gate
passes deterministic AOT/runtime, exact reconstruction and rollback,
parser/reader failpoints, sanitizers and source/symbol closure. D2's
instrumented resource-test aggregate matches its fixture-root-plus-D2
19-source expected closure; the old expected order fails comparison. The C2
D2 cursor-pair pin equals the verified D2 closure plus its extension.
This local repin is not full-CI acceptance.

The same hosted run reached the P1 parameter-state diagnostic overlay and
found its test-only exact provide-tail anchor stale after the accepted
`p1-trusted-surface` append. The overlay now inserts its test control before
that tail. All four diagnostic insertion anchors match the current trusted
source in a focused static probe; hosted `parameter-state` passed in run
`36445662940`.

That exact-head run passed 20 pre-aggregate jobs; `shard-loader` alone failed
because the private TR3-C D2 restore closure still used the old X1/T2 order
after its D2 base pin changed. The private closure now matches the exact D2
base plus its one extension. The seven focused scope tests and the supported
Ubuntu 22.04/LLVM 21 private native, sanitizer and repeated strict-AOT gate
pass. A fresh exact-head hosted run remains the acceptance gate.

The first hosted full-suite attempt on this repin (PR #131, run 36379473716)
exposed exact I2/base-E1B undefined-symbol manifest drift, DD-10 trusted
C1 helper imports in C2 fixtures, and C2 compile-only probes whose
fresh caches sat under the successor compiler's forbidden system temp root.
Scoped repairs retain exact manifests and strict empty-stderr assertions;
the supported local I2/base-E1B, C2 format/state/save/load, and C2 public
package gates pass after rebuilding canonical C2, including byte-identical
canonical/two-clean artifacts. This hosted attempt is failure evidence, not a
passing full-CI gate; the next exact-head run is summarized below.

The second hosted full-suite attempt on PR #131 (`61e1392`, run 36387430536)
ended with eight passing jobs and fifteen failures. The distinct failures are
exact successor-symbol manifest drift in P1 (`eshkol_runtime_fatal`) and the
D1 fault, T1/T2, K2, D2, M3T and M3 aggregates (also
`eshkol_format_float32_bits`), plus forbidden system-temp AOT cache roots in
G3N/G3S. The next local canonical O2 build independently exposed the same two
actual-only symbols. The scoped repair retains package-specific exact
allowlists, moves strict compile-probe caches under ignored `.deps`, gives P1
trusted fixtures fresh per-invocation caches, updates G3C4's lock-derived
supported-SHA fixture, and repins E3-D2's active digest of the reviewed D2
closure-layout source. Supported local exact package rebuilds pass for all
nine affected variants; full contracts-data, G3S, G3N, G3C4, N3K, T1, T2
runtime, M3T and D2 gates pass. Focused E3-D2 source, mutation, native and
identity checks also pass. Full P1 passes with fresh allowed compiler caches,
including deterministic repeats and sanitizer/negative checks. The first
local T2 boundary run reached its private-binding probes but timed out with
the successor's forbidden system-temp AOT cache warning. After moving its
test-local cache root under ignored `.deps`, the full T2 boundary gate passes:
exact production and D1-test surfaces, two-build byte parity, private-binding
and crafted-link negatives, public closure, and Wave 1/2 collision. Oracle-
backed numeric/model suites and new hosted CI remain successor acceptance
gates; R0 is tracked separately.

PR #131's supported `bb992c8` run `36409778534` reached the E3-METRICS
reference stage and rejected its historical `81298b4a` source identity after
the lock moved to `fe9dfd52`. The E3 generator, frozen fixture provenance,
and reference assertion now bind that exact successor commit and lock digest;
the numerical tensors and cases are byte-identical. The complete E3-METRICS
package/reference/native/AOT/sanitizer gate passes locally on Ubuntu 22.04,
LLVM 21.1.8, Python 3.14.6 and PyTorch 2.13.0+cpu. Fresh exact-head hosted CI
remains the acceptance gate.

The same run's parameter-state job exited 124 after the P1 sanitized identity
build, 29m42s later and before any assertion. P1's per-compiler limit was
900 seconds; the supported successor full-cold local gate passed in 93m47s,
with its first large trusted object finishing about three seconds below that
limit. Only parameter-state now receives a 1,200-second compiler bound and a
120-minute job bound. P1 records each compiler's elapsed time, peak RSS and
status in the CI step summary, including failure diagnostics. The exact-head
hosted parameter-state result remains pending; other suite budgets are intact.
The same old-head native-optimizer job passed the O2 package build, then hit
two stale test-only undefined-symbol counts: the successor runtime adds exactly
`eshkol_format_float32_bits` and `eshkol_runtime_fatal` to O2's exact manifest.
The two private-leaf package tests now expect 159 entries; the byte-exact
manifest comparison remains mandatory. Fresh hosted acceptance is pending.

The same old-head canonical-build job reached `benchmark-after-build` after its
clean build and smoke, then rejected the new lock commit at B0's historical
canonical-commit pin. The strict B0 report validator now accepts only the
exact `fe9dfd52` successor identity recorded by the toolchain manifest;
fresh hosted canonical-build acceptance remains pending.

The first supported full-CI attempt on integration head `c27aaf5` exposed a
shared I2 compiler prerequisite: pinned `81298` tried to transfer into the
unpublished tail-body entry of the private construction rollback helper. The
mirrored I2 roots now keep rollback and abort helpers in ordinary call position
(`c74c267`); their return remains `#t` after the same revocation and cleanup.
On a clean supported f31/LLVM 21 image, strict I2 aggregate compilation passed
in 5m12s (2,903,900 KiB peak RSS, zero swaps), and the exact `build-i2.sh`
package/manifest gate passed in 7m08s (4,645,056 KiB peak RSS, zero swaps).
Full affected-suite CI and combined-head acceptance remain pending.

The draft integration PR #126 passed supported hosted run `36030979305` on
pushed `979bd52`: all 23 jobs, including topology, canonical build, native
numerics/optimizer, D2 shard-loader, model composition, G3N/G3S and all six
C2 groups, succeeded. The preceding `36020537251` run on `8169e68` was also
fully green; its strict C2 joint peaks were 460,464/461,148 KiB below the
unchanged 524,288 KiB cap. Reviewed installed E3 fixed-profile evaluation and
8,192-reservation report-edge proof, plus authentic G3 P1/P2 prompt-to-prefill
binding, were pushed through `8c13bbf`. Supported focused gates pass; fresh
exact-head run `36041612097` completed with 20 substantive jobs passing; its
model-composition job failed only at the stale M3 source pin after E3 facade
source changed. Test-only `5fa2d4e` repins the exact current hash, and all
9 M3 tests and predecessor hashes pass locally. Subsequent pushed `38d9c35`
run `36051266612` passed model-composition, parameter-state and the other
completed substantive jobs, but four jobs failed at stale G3S/G3N/L3S/E3
source hashes or the O2 public-header tree pin. Local test-only `af35b1a`
and `0fdcb8c` repin those exact identities; the predecessor lists and four
focused O2 package tests pass. Canonical-build was cancelled by the failed
aggregate. A new exact-head supported CI run is required before broader
acceptance.
Pushed `a9edb9f` run `36074614278` passed 20 jobs, including model
composition, native numerics/optimizer and all six C2 groups. Its canonical
clean-build job reached the final G3-C4 provider but was cancelled at the
configured 75-minute job limit before the smoke/benchmark step; the two
aggregate jobs therefore failed. The measured log shows no compiler/test
failure in that job. The canonical job budget is raised to 120 minutes for
the next exact-head run; full combined acceptance remains pending.
Pushed `45a05dc` run `36088444454` passed 20 substantive jobs, including
canonical build and model composition. Native numerics failed at the N2
source-closure check because the private TR3 raw-symbol `.txt` fixture matched
the broad source scan; the aggregate jobs consequently failed. Test-only
`65136dd` restricts N2 and N3K closure scans to C source/header files, and
both expected closure fixtures plus shell syntax pass locally. A fresh
exact-head run is needed for acceptance of the combined branch.
The later pushed `ef045da` completed exact-head hosted run `36115680360`
successfully: all 21 jobs passed, including canonical build, native
numerics/optimizer, model composition, parameter state, G3N/G3S, and all C2
groups. This accepts that pushed tree only. Subsequent local P1 indexing and
profile commits require their own exact-head CI after the full P1 package gate.
The subsequent pushed `7fcb46f` passed all 21 hosted CI jobs in run
`36144210873`, including the long native numerics and model composition
jobs. This accepts that exact tree only. Pushed successor `7811ea6` includes
the four private G3 output clones, authenticated T1 input copy and TR3 factory
fault witnesses; its exact-head run `36154027055` is in progress. Neither run
accepts a public trainer, evaluator, generator or CLI.
The private G3 Step19A output-reservation candidate `06b6fd2` was
cherry-picked locally at `ee7325d`. Independent review found two failure-
atomicity gaps: abort could discard a non-idle token frame before a borrowed
output prevented destruction, and logits could alias pending owner/I1 storage.
Focused repair `6e60361`/tree `c613080` is integrated as identical six blobs
at `8056e84`; the same independent reviewer approved both fixes. Supported
f31 normal/repeat/ASan+UBSan+LSan output is identical at 1,473 checks,
including non-idle borrow failure/retry, owner/I1 alias cuts and an I1-borrow
allocation cut. Root verified
`g3c4-output-reservation-fix-6e60361-20260924T182604Z/SHA256SUMS`
(`6440cd34...`); merged static, Q0 4/4 and CI 107/107 pass. This remains
private output capacity and lifetime ownership, not public generation.
The reviewed Step20A private numeric output preparation `ab7ae0a`/tree
`bca1cb1` is integrated as identical patch `c8affc1`. Its one independent
reviewer approved the corrected cross-context, readiness and live-I1-borrow
witnesses. The supported f31 normal, repeat and ASan/UBSan/LSan runs each
passed the same 647 checks; root verified
`g3c4-output-prepare-ab7ae0a/SHA256SUMS` (`803c7d15...`) and reran the
647-check gate on the merged tree, with Q0 Python isolation 4/4. It records
G0/G1 staged numeric IDs, cache length and RNG into a pending output without
publishing it. The next reviewed private Step21A `0a3bf2e`/tree `1dfc829`
is integrated as identical patch `f29811e`. It authenticates the pending
owner and binding, borrows the exact output I1, validates G0/G1 IDs, then
copies G1 as eight explicit little-endian bytes to a disjoint caller carrier
and advances ID readiness once. The supported f31 normal, repeat and
ASan/UBSan/LSan gates pass identically at 655 checks, including alias,
active-borrow, allocation, malformed-length, ownership and retry cuts;
merged Q0 Python isolation passes 4/4. Root's single independent review
approved the code and verified
`g3c4-step21a-merged-f29811e-20260924/SHA256SUMS` (`0151774f...`).
Reviewed Step21B `f4b00c2`/tree `cada86c` is integrated as identical patch
`38e7ec5`. The real T1 registry/core decodes G0/G1 raw bytes in place, and
native private readiness authenticates pending output, binding, I1 and raw
byte before advancing text readiness once. Supported f31 normal, repeat and
ASan/UBSan/LSan evidence passed; root verified the source seal
`g3c4-step21b-f4b00c2-20260924/SHA256SUMS` (`fb36b8f6...`). The candidate's
precommit Q0 run missed its newly tracked checker; post-integration Q0 found
that exact development-script admission gap. Test-only `ce4419c` admits the
checker, and merged Q0 4/4 plus the Step21B checker pass. The private rooted
output-envelope/coordinator Step22 `021ef61`/tree `d27bdc0` is independently
reviewed and integrated with identical source as `23a9dde`. It roots the
pending output in the active call ledger before native reservation and invokes
the accepted two-argument real T1 decode coordinator. Supported f31 normal,
repeat and ASan/UBSan/LSan evidence is byte-identical: 51 real G0/G1 route
checks and 21 allocation-cut checks pass, with inherited Step21B and call-entry
regressions. Root verified the source closure and merged Q0 4/4 plus the
Step22 structural checker. Call finalization deliberately rejects after text
readiness until frame prepare/commit and publication are implemented. Public
result, generation loop and save/reload remain pending.
The reviewed private native manual logits reservation Step23A source
`9e9e628`/tree `f3183fd` is integrated byte-identically as `b3295e1`.
It adds only the documented `logits_reserve` entry: active manual calls own
one pending I2 f32 `[1,256]` result, with typed release, abort tombstone,
borrow rejection and allocation-failure cleanup. Pinned f31 normal, repeat
and ASan/UBSan/LSan passed 1,196 checks with 4 I2 and 1 owner allocation
cuts plus inherited Step22/21B/call-entry regressions. Root verified the
`g3c4-logits-reservation-9e9e628-20260924` source closure
(`a7c54e4...`), byte-identical merged source, Q0 4/4 and structural checker.
The reviewed native manual frame-begin Step23B source `0ecac398`/tree
`d4ec9a9` is integrated byte-identically as `865c1ff`. It admits an exact
prefill T1/T2 or decode-after-one-prefix call only with authentic owned input,
pending logits and idle cache, then copies the IDs into an ordinal-zero
private transcript. Failure preserves caller state; abort releases the frame;
prepare-end and finish reject incomplete work. Pinned f31 normal, repeat and
ASan/UBSan/LSan passed 745 checks with allocation and borrow cuts, inherited
Step23A 1,196 checks and Step22 affected gates. Root verified
`g3c4-step23b-b3295e1/seal.txt`, the exact source closure, merged Q0 4/4
and structural checker. The reviewed Step23C source-private ordinal-zero
token-embedding precursor `af9626a`/tree `31f8d0f` is integrated byte-identically
as `9f614fc`. It uses frame-owned `[1,T,4]` scratch, routes T1/decode through
G3-N and T2 through N3K, advances only after successful dispatch, and preserves
the committed cache, pending logits, binding and RNG on a provider failure.
Pinned f31 normal, repeat and ASan/UBSan/LSan each passed 246 checks, with
inherited Step23B (745) and Step23A (1,196) regressions. Root verified
`g3c4-step23c-cf97072/seal.txt`, its exact 170-source closure, structural
checker and Q0 4/4. The reviewed Step23D source-private pre-A2 block
`c7e32b1`/tree `e84b406` is integrated byte-identically as `016abf4`.
Frame-owned actual-T scratch and the accepted G3-N/N3K/N2 providers execute
ordinals 1–9 individually for T1/T2 prefill and decode, with one dispatch per
call, exact next-ordinal checks, candidate-first output and failure retry.
Pinned f31 normal, repeat and ASan/UBSan/LSan each passed 23,040 checks across
three routes and 27 provider cuts; T1/T2 slots 0–9 match the existing whole
forward bitwise. Root verified `g3c4-step23d-67c579e/seal.txt`, its exact
175-source closure, inherited Step23C/B/A gates, merged structural/Q0 4/4 and
CI topology. Ordinal 10 still needs a capacity-2 candidate A2 transaction;
the remaining 11 roles, manual `role_step`, frame prepare/commit and public
result remain downstream.

The isolated Eshkol F32 runtime line now has a reviewed public `float32?` leaf
at `d960add`/tree `7e0e0fd`: supported f31/LLVM21 focused 11/11 twice, F32
53/53, system O0/O2 23/23, and native/AOT/VM sanitizer gates pass; sealed
evidence is `f32-public-predicate-20260924/SHA256SUMS` (`44b28253...`). A
separate sealed `type-of` parity audit on that exact tree found an accepted
contract ambiguity: public native Scheme reports numeric type tags, the C API
reports interned symbols, and the VM reports strings. Its evidence is
`f32-typeof-parity-blocker-d960add-20260924/SHA256SUMS` (`41b92f67...`). A
sealed read-only decision audit, `f32-typeof-contract-decision-d960add-20260924`
(`SHA256SUMS` `c60eef12...`), maps the complete current value surface and
recommends canonical interned symbols. The orchestrator accepted that public
contract in [TR3_F32_SCALAR_RUNTIME_CONTRACT.md](TR3_F32_SCALAR_RUNTIME_CONTRACT.md);
cross-substrate implementation, migration and parity gates remain pending. An
isolated VM F32 hash-key leaf is reviewed below. Neither leaf establishes full
F32 acceptance or changes the transformer runtime pin.
The first runtime-eligible type-symbol prototype passed exhaustive pointer-based
classification but exposed a C ABI boundary: the legacy by-value
`eshkol_type_of` can erase implicit f32 padding bytes before validation. Its
supported reproducer and independent review are sealed at
`f32-type-symbol-runtime-blocker-d960add-20260924/SHA256SUMS` (`90c6708f...`).
The accepted contract now makes versioned pointer-taking
`eshkol_type_of_ref_v1` authoritative for full-carrier canonicality and records
the legacy wrapper's padding-only limitation. The upstream C implementation is
reviewed below; Scheme/VM parity gates remain pending.
A sealed first-pass successor classifier audit on exact `d960add` indexes
4,628 source sites across 227 files and semantically reviews 36 F32-reachable
sites; `f32-successor-classifier-audit-d960add-20260924/SHA256SUMS`
(`80255c0f...`) has a reproducible source-hash verifier. It found a sanitizer-
reproduced P0 16-byte tagged-cons copy defect, native/VM `type-of` mismatch,
and AOT/VM `conjugate` mismatch; VM hash, native/VM `region-open`, and VM scalar
activation gaps also remain. The reviewed tagged-cons repair is recorded below.
The raw inventory is not an exhaustive semantic classification, so it cannot
support full F32 acceptance.
The isolated VM F32 hash-key leaf `ae12e509`/tree `971a4eaa` now passes
independent focused re-review after adding a 16-entry rehash and nested-region
raw-bit witness. Supported f31 Release poison gates 4/4, real ESKB VM suite
666/666, standalone source suite 77/77 and ASan+UBSan+poison VM gates 2/2 pass;
root verified `f32-vm-hash-keys-c27f85eb-20260924/SHA256SUMS` (`c4cc4c38...`).
It remains isolated on predecessor `c27f85eb`. The reviewed predicate/hash
union `c2df68d`/tree `e043f575` on `d960add` preserves both source patches and
passes supported f31 Release 11/11, ASan+UBSan+poison 5/5, C API 675/675 and
standalone VM 77/77; independent review found no blockers. Root verified
`f32-predicate-hash-union-d960add-20260924/SHA256SUMS` (`c1c4ef59...`). The
broader sanitizer VM smoke hit an inherited signed-shift fault in
`vm_compiler.c:3054`; a separate reviewed repair is described below.
Whole-F32 acceptance remains pending.
The reviewed upstream runtime type-symbol leaf `d251cb0`/tree `07882ae`
implements the accepted public pointer API `eshkol_type_of_ref_v1` in the
runtime archive, covering all declared direct/heap/callable/legacy tags,
canonical and malformed f32 bytes, null/unknown controls and interned-symbol
identity. Supported f31/LLVM21 focused CTests 5/5 and ASan+UBSan+LSan
runtime-only tests 2/2 pass; root verified
`f32-type-symbol-ref-v1-20260924/SHA256SUMS` (`17792a7a...`) and independent
review PASS. Legacy by-value `eshkol_type_of` cannot certify padding bytes 4..7;
first-intern OOM was not injected. Native Scheme/VM `type-of` still return the
old types on the `d251cb0` leaf, and the pre-existing source-only
exhaustive-dispatch gate remains red while its compiled test passes. The
reviewed native Scheme AOT/JIT successor `069efba`/tree `418cf89e` adds a
pointer-result adapter around `eshkol_type_of_ref_v1`, stores the original
16-byte carrier, and returns a typed canonical interned Symbol through direct,
first-class, `apply` and `map` routes. Its single independent review PASS and
pinned f31 Release focused 10/10, type suites 21/21/9/9/70/70, native
sanitizer 6/6 and JIT sanitizer 4/4 pass; root verified
`f32-type-symbol-native-20260924/SHA256SUMS` (`398e3229...`). VM `type-of`
and cross-substrate union gates were pending at that leaf. The reviewed VM
successor `95d86f3`/tree `65bf2df` (following `3cc5a5a` on `069efba`)
returns a per-VM cached, evacuation-rooted canonical Symbol for all declared
VM tags 0–34 plus unknown; undifferentiated source/builtin closures report
`procedure`. Root blocked the first candidate because spelling-allocation
failure could return NIL without a VM error. The same independent reviewer
approved the corrected fatal-error path and deterministic injected failure
witness. Supported f31 Release and ASan+UBSan focused suites pass 4/4 each,
standalone source 77/77 and VM C API 685/685; root verified
`f32-type-symbol-vm-20260924-r2/SHA256SUMS` (`d16d3d83...`). Both type-symbol
leaves are still awaiting cross-substrate union gates; no transformer runtime
pin changed.
The independently reviewed VM callable-kind follow-on `8295121d`/tree
`5f73500` records compiler-authored `lambda-sexpr`, captured `closure`, and
explicit builtin `primitive` kinds, preserving unmarked/legacy callables as
`procedure`. The kind survives ESKB, region evacuation and parallel clone;
source lambdas and captured closures now match native type-of semantics in
focused tests. Supported f31 Release focused 6/6, sanitizer focused 5/5,
and standalone source 77/77 pass; root verified
`f32-type-callable-vm-20260924/SHA256SUMS` (`f1b5a8e1...`) and the one
independent reviewer PASS. Broader `mixed_types_stress` reaches a pre-existing
undefined `compose` lookup after its callable checks; the broader sanitized
introspection path hits an unchanged VM compiler signed shift. The leaf is
isolated pending successor-union composition and does not clear whole-F32.
The separate reviewed tagged-cons transport repair `2904b94`/tree `01b89bd6`
copies all 16 tagged-value bytes through construction, setters/getters, batch
and region escape paths, with overlap-safe self-store. Supported f31 Debug
ASan+UBSan and Release focused CTests each pass 4/4; an immutable baseline with
test-only poisoned arena reuse fails as expected. Independent re-review PASS;
root verified `f32-tagged-cons-transport-20260924/manifest.json`
(`8dadd5c7...`). Its by-value getter byte proof is specific to the pinned ABI.
The three reviewed predicate/hash, C type-symbol, and tagged-cons leaves are
composed in clean isolated Eshkol commit `602876a`/tree `24cc0a1`. Both imported
leaf patch IDs match exactly; the sole independent union review approved the
combined changes. Supported f31/LLVM21 poisoned Release matrix 19/19 and
ASan+UBSan matrix 13/13 pass; direct VM C API 675/675, standalone 77/77 plus
hash-region witness, imported leaf tests and compiled exhaustive dispatch pass
in both builds. Root verified
`f32-runtime-union-c2df68d-20260924/SHA256SUMS` (`8965e26e...`). The
pre-existing source-pattern exhaustive gate and the inherited VM compiler
UBSan signed shift remain separate at this exact union tree; this union is not
full F32 acceptance and does not
change the transformer runtime pin.
The separate reviewed native/VM `region-open` F32 size leaf `4cf63f4`/tree
`774ba8e` promotes canonical F32 like representable DOUBLE in lone and second
size positions, rejects malformed/folded native carriers before handle
mutation, and rejects non-finite or `>=2^64` float sizes on both substrates
before the previously undefined integer conversion. Supported f31 Release and
ASan+UBSan focused gates pass 2/2 each, with VM source 77/77; root verified
`f32-region-open-parity-20260924/SHA256SUMS` (`28f14c97...`) and approved the
single focused review. VM bookkeeping handles do not retain accepted size
hints, so helper and successful dispatch are separate witnesses. This remains
isolated and does not establish full F32 acceptance.
The separate reviewed VM scalar activation leaf `e6eba88`/tree `45f8a8f`
accepts canonical F32 at scalar FIDs 462–468, returns the same result kind as
binary64, rejects folded unknown tags, and canonicalizes promoted NaNs to the
accepted binary64 quiet-NaN bits. Supported f31 Release focused gates pass
3/3, ASan+UBSan 2/2, direct VM C API 734/734 and standalone source 77/77 in
both builds; root verified
`f32-vm-scalar-activations-d960add-20260924/SHA256SUMS` (`490c9feb...`)
and approved the single focused review. The existing scalar fallbacks in
FIDs 463 and 466–468 remain; this isolated leaf is not full F32 acceptance.
The reviewed isolated unity-VM literal-pack repair `efb6ba0`/tree `146402c`
uses unsigned 64-bit shifts and byte-preserving constant storage for the
string, record-name, helper-symbol and ordinary quoted-symbol pack paths;
FID 100/101 unpack uses logical unsigned shifts. The single independent
reviewer blocked the first candidate for an omitted quoted-symbol path and
approved the amended commit after replaying its high-eighth-byte UBSan
reproducer with exact output and no finding. Supported f31 Release and
ASan+UBSan+LSan standalone source gates each pass 80/80 plus CTest 1/1;
root verified `f32-vm-string-pack-ubsan-efb6ba0d-20260924/SHA256SUMS`
(`1b8cc21d...`). The excluded legacy standalone compiler is outside this
unity-VM repair, and the leaf has not yet joined the runtime union.
The bounded read-only classifier audit on immutable `d960add` exhaustively
disposes 227 raw indexed sites in `runtime_regions.cpp` and
`runtime_arena_core.cpp` as 224 exact groups: two accepted, 200 unreachable
and 22 defect rows in four groups. Supported f31 sanitizer reproduction proves
that mixed-root evacuation at `runtime_regions.cpp:1960-1961` loses canonical
and malformed F32 carrier bytes while a regional pointer promotes; lone
controls pass. The same by-value `evac_value`/`evac_assign` chain reaches 16
nested tagged-slot sites, so they too require full-byte staging and witnesses.
`region-close` direct struct assignments lack a portable
full-carrier guarantee even though the pinned poisoned canonical witness
passes. The baseline `region-open` defect is separately repaired by reviewed
`4cf63f4`. Root verified
`f32-region-classifier-audit-d960add-20260924/SHA256SUMS` (`81252613...`);
a separate byte-preservation repair is active. This covers only the two
indexed source files, not the whole-runtime exhaustive classifier requirement.
The separate reviewed full-carrier region repair `da9ce5e`/tree `ac497df`
replaces by-value evacuation with in-place tagged roots and bytewise nested
slot/publication copies, including one/many-value `region-close`. Supported
f31 Release and ASan+UBSan focused region/promotion gates pass 3/3 each;
canonical and malformed mixed-root, nested-cons and close witnesses pass.
Root independently verified
`f32-region-full-carrier-20260924/SHA256SUMS` (`d1e6ef67...`) and approved
the single focused review. A broader Release emergency stable-identity test
fails identically on exact parent and candidate outside the changed region
path; the baseline and candidate logs are sealed. Complete nested-container
coverage, union gates and whole-F32 acceptance remain pending.
An isolated provisional successor union `8b872aff`/tree `68ebef7` composes
seven reviewed leaves onto `602876a`, including type symbols, region-open,
scalar activations, conjugate, VM signed-shift, and full-carrier evacuation.
Root independently checked the clean tree, source/evidence seals, conflict
resolutions and integration-only test changes. Supported f31 Release passes
F32 59/59, focused 7/7 and standalone VM 80/80; sanitizer passes F32 59/59,
LSan-on focused 11/11 and standalone VM 80/80. The sealed evidence is
`f32-runtime-successor-union-8b872aff-20260924/SHA256SUMS` (`fd71d433...`).
This is a composition acceptance, not a runtime repin or whole-F32 acceptance:
VM callable subtypes still collapse to `procedure` where native reports
`lambda-sexpr`/`closure`; exhaustive nested-container and operation matrices
also remain open.
The reviewed pair/vector transport witness was composed onto this successor as
`9999087d`/tree `035abe7`; the reviewed callable-kind leaf was then composed
as `2cab6a0c`/tree `85c723b`, so compiler-authored VM closures now retain
their native callable subtype in this provisional union. Root verified both
sealed compositions, clean source and supported f31 Release and
ASan+UBSan+LSan gates. On the callable composition, direct VM C API passes
815/815, focused gates 7/7 and standalone source tests 80/80 in both modes,
without sanitizer diagnostics. Evidence:
`f32-vm-transport-union-compose-9999087d-20260924/SHA256SUMS`
(`bb994fd...`) and
`f32-vm-callable-union-compose-2cab6a0c-20260924/SHA256SUMS`
(`8a8b899c...`). Unary operation composition and whole-F32 acceptance remain
pending; the transformer runtime pin is unchanged.
The separately reviewed test-only direct VM pair/vector transport witness
`27c2ed84`/tree `8fe4a27` preserves eight exact F32 bit patterns through
real container storage, regional evacuation and the public raw-bit inspector.
Wrong-tag, wrong-container and invalid-index controls pass. Supported f31
Release and ASan+UBSan+LSan focused runs each pass 733/733; root verified
`f32-vm-transport-witness-27c2ed84-20260924/SHA256SUMS` (`b81ba2e8...`).
It changes no production API; its reviewed composition is recorded above.
Closure/upvalue, continuation, exception and hash transport are still
unwitnessed.
The sealed read-only operation inventory on reviewed union `602876a` lists
every source-visible DOUBLE spelling, AOT/JIT and VM routes, result-kind and
missing witness. It identifies concrete gaps: unary `+`/`*`/min/max can leak
F32, direct VM unary `/` returns its input, VM `sign` and `numerator` silently
interpret F32 as zero, native/VM rational operations differ, and some native
elementary spellings lack VM routes. Root verified
`f32-operation-matrix-602876af-20260924/SHA256SUMS` (`fea57bf3...`) and
reran its exact-source query. A bounded unary route repair is active; the
inventory is not operation acceptance evidence. The reviewed scalar
activation leaf exposes an existing VM scalar path but lacks native public
parity, so it does not close this matrix.
Root independently approved the isolated unary route leaf `be721d90`/tree
`3c27466`: native direct/first-class `+`, `*`, `/`, direct unary min/max, and
VM direct unary `+`, `*`, `/` now promote canonical F32 to the established
DOUBLE result, with malformed/folded native rejects and non-F32 controls.
Supported f31 focused Release and ASan+UBSan+LSan gates pass 6/6 each;
`first_class_variadics_vm_smoke` passes in Release. Root verified
`f32-unary-routes-be721d90-20260924/SHA256SUMS` (`fb2edd52...`).
The reviewed unary leaf is composed onto the provisional F32 successor as
`1240e906`/tree `4a58de1`. The first composed test run found three DOUBLE
baseline controls supplying 2.5 while expecting unary results for 2.0; the
narrow correction changes only those selectors, not production code. Root
verified `f32-unary-union-1240e906-final-20260924/SHA256SUMS`
(`0156a261...`) and pinned f31 Release and ASan+UBSan+LSan: direct VM C API
916/916, standalone source 80/80 and focused AOT/JIT/VM 6/6 in both modes.
Build-time AOT generation initially exposed pre-existing frontend AST leaks;
final test execution used leak detection with the repository's scoped
suppression file and produced no sanitizer finding. Public VM unary min/max
still leak through generic CALL arity handling, and the known VM compiler
signed-shift repair remains a separate reviewed leaf. This composition is
not gap-5 or whole-F32 acceptance and does not change the transformer pin.
The reviewed VM closure-arity leaf `e496bec5` checks fixed and dotted
minimums at CALL, TAIL_CALL and the native callback. Its first composition
`2f145974` onto `1240e906` regressed legal fixed 256-parameter calls and
unary DOUBLE `min`/`max`. The isolated successors `c4769a96` and `4abe64a1`
repair both with source/ESKB 255/256/512 and unary controls; their individual
seals are `f32-unary-arity-width-20260924/SEAL.sha256` (`3866e3c...`
manifest) and `f32-unary-minmax-20260924/SEAL.sha256` (`c6960ef...`
manifest). The separately reviewed VM F32 unary min/max leaf `af2f4e79`
returns DOUBLE from direct and stored first-class calls with signed-zero and
canonical NaN controls; the VM `sign`/`numerator` leaf `02b02539` promotes
F32 for `sign` and explicitly rejects F32 `numerator` instead of silently
returning zero. Root composed them onto the compatible arity successor as
`4b0fd02a`/tree `01f3ee0`: pinned f31/LLVM 21 Release and
ASan+UBSan+LSan affected suites each pass 14/14, including native unary
AOT/JIT, VM source/ESKB arity, type, first-class calls and prelude freshness.
Root verified the sealed composition at
`f32-unary-arity-minmax-union-a55f58c8/SHA256SUMS` (`0c14296...`). Native
and VM DOUBLE `numerator` result kinds disagree, native `sign` is absent,
generated record callable metadata and ESKB v1 named high-arity export remain
unresolved. The switch fallback compiles but lacks supported dynamic proof.
This is a provisional runtime successor, not whole-F32 acceptance or a
transformer pin change.
The upstream Eshkol F32 composition is now pushed as draft PR
[#1](https://github.com/Gabriel-Kahen/eshkol/pull/1) at `b8a1a82c`. Its
source cut `79074607` passed a pinned local full run of 46/46 suites and
844/844 tests. Combined core and source-compatible quantum traces passed the
execution-backed 1,110/1,110 surface gate with zero deficit and zero
high-risk uncovered constructs; the policy, sidecar and deficit ledger are
committed. Root verified the sealed evidence at
`f32-coverage-79074607-20260925/SHA256SUMS` (`a9781b3e...`). Exact-head
hosted CI `36145227115` is pending across the platform matrix. The
transformer runtime pin remains `81298b4a`; whole-F32 acceptance and a
tested repin have not occurred.
The separate reviewed native AOT/JIT and VM `conjugate` leaf
`e1394ee`/tree `66e4fa7` promotes canonical F32 to the existing DOUBLE
result kind, rejects malformed/folded native carriers, preserves VM INT/FLOAT
scalar identity and retains complex conjugation. Root's single independent
review blocked an initial VM scalar-kind mismatch, then approved the revised
leaf after DOUBLE/INT baseline witnesses. Supported f31 Release and
ASan+UBSan+LSan focused gates each pass 6/6; root verified
`f32-conjugate-e1394ee5-final-20260924/SHA256SUMS` (`e0507204...`). The leaf
has not yet been composed with the runtime union or accepted as full F32.
The sealed generic E3 dependency audit on exact `9bbb3ff`,
`e3-generic-dependency-audit-9bbb3ff-20260924T184109Z/evidence-files.sha256`
(`49195ba6...`), confirms the installed diagnostic facade and private E3
selected-bit seam do not supply A0 `trainer-evaluate!` or `metrics-ref`.
True-f32 runtime acceptance/repin is the first hard dependency; then TR3 metrics
authority, public trainer creation, evaluation projection and checkpoint
admission follow. The [TR3 metrics proposal](TR3_PUBLIC_METRICS_PROPOSAL.md)
has been reconciled locally with the integrated 22-slot lease and implemented
E3 seam at `8651c94`; independent review approved the exact source/doc facts,
sealed at `tr3-metrics-doc-review-692b0a9-20260924T184736Z/evidence-files.sha256`
(`5ef8df83...`). This remains a design and dependency correction, not a public
metrics implementation.

## Wave 0 — contracts and verification foundation

| ID | Workstream | Depends on | Acceptance evidence | Status |
|---|---|---|---|---|
| F0 | Package layout, build/test entry points, CI matrix | — | [Accepted CI-E2 full-coverage engine](CI_EFFICIENCY.md): all 16 suites and 23 commands, separate native optimizer, six disjoint C2 groups, canonical build/smoke/benchmark, audited prerequisite plans, strict original-evidence reuse, supported exact-tree CI 35407378830, independent approval, PR #82 merge, and successful 18-second main reuse | complete |
| A0 | Public API, shapes, dtype/device, error and ownership contracts | — | Reviewed specification and compile-only API fixtures | complete |
| R0 | Audit Eshkol tensor/autodiff/runtime capabilities | — | Executable capability probe and gap report with no inferred support | complete |
| Q0 | Test harness and frozen reference-oracle format | — | [Deterministic harness, frozen fixture, and passing compiled parity](Q0_VALIDATION.md) | complete |
| B0 | Benchmark and memory-measurement harness | F0 | [Versioned/checksummed smoke and accepted-A2 CPU-f32 attention benchmark contracts](BENCHMARK_FORMAT.md). The attention foundation covers all ten admitted shapes in forward and backward, with separate dispatch timing and fresh-process RSS; independent source review and [PR #219](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/219) integration are complete. [Hosted PR CI](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/43743833642) passed 24/24 checks on the exact merge tree; [merged-main CI](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/43922467842) succeeded by exact-tree reuse, with the full suites skipped. Focused merged-main `make test-b0` passed 50/50 tests, including 20 real attention cases. Full-count latency/RSS measurements remain CachyOS compatibility-only; they establish no supported-lane performance, PA4 speedup, memory improvement, or admission of draft #215 | complete (smoke and A2 benchmark foundation) |

Local F0 warm-bootstrap follow-up: after the required full pinned CMake configure,
bootstrap restores `generated/eshkol/build_config.h`'s prior mtime only when its
final bytes match the pre-configure file. In writable same-path copies of the
verified pinned tree on Ubuntu 22.04/Clang 21, a warm `make toolchain` took
0.57 seconds with no Ninja work; changing the cached host C++ driver changed
the header and rebuilt six edges in 31.34 seconds. A fresh changed-input replay
using final source commit `0d8bd51a` rebuilt the same six edges in 32.17 seconds
and passed the unchanged provenance gate; its checked receipt is
`/home/gabe/.codex/evidence/eshkol-f0-integration-preflight-20261125/SHA256SUMS`.
The [matched warm replay](../toolchain/README.md#local-f0-warm-replay) ran
`8d185344` and `0d8bd51a` from fresh copies of the same seed at the
same paths in one supported image. CMake generated identical final header
bytes in both runs. Only the fixed bootstrap restored the original mtime
before Ninja. The predecessor ran six build commands in 35.89 seconds
total. The fix ran zero in 0.71 seconds total. Both passed provenance
verification. The receipt is
`/home/gabe/.codex/evidence/eshkol-f0-matched-warm-replay-20261127/SHA256SUMS`.
The CI cache key hashes both changed bootstrap scripts, so the first candidate
job without an exact matching cache builds cold; later jobs can restore a cache
once a successful job saves it. Concurrent jobs may also miss before that save.
The pinned Eshkol source and workflow predecessor pins match current main.
[Hosted F0 evidence](CI_EFFICIENCY.md#hosted-toolchain-cache) records an exact-key
restore and zero Ninja build commands in all 44 cache-backed jobs across PRs #259
and #262, including 27 jobs on the historical rebuild's runner image. The cause
of that rebuild remains unknown, and attributable hosted wall-time savings remain
unmeasured.

The B0 supported attention report-v2 extension and explicit manual CI mode passed
independent source/test/report review. Exact-head supported diagnostic run
`43930911395` passed 60 forward/backward measurements across ten shapes, and
ordinary full CI run `43930811027` passed all required checks at `9af5513d`.
The measured result is bounded to that supported candidate. PR #233 merged
the unchanged report-v2 into main at `f0f56a8a`; its exact-head run
`43952346894` and merged-main run `43965845021` each passed 25 required jobs
with two intended diagnostic skips. PA4 speed/memory improvement and full
CPU-v1 admission remain open.

The F0/CI-E2 evidence-selector follow-up addresses a docs-only main push that
started duplicate full suites: the successful base run `43965845021` contained
two intentionally skipped non-admission diagnostic jobs, which the selector
treated as failures. Run `43987784585` was canceled after the topology log
identified the cause.
The merged change accepts exactly those two skipped diagnostics as a pair
while requiring every supported suite, evidence job and final aggregation to
succeed. PR #235's exact-head run `43994037539` passed all 25 required jobs
with only the two intended skips. It merged as `d8683df2c`; merged-main run
`44004869823` reused that exact PR evidence, skipped the full suites, and
passed the final gate. The five-job main-run shape also includes both skipped
optional diagnostics. PR #237 now accepts that exact shape for a documentation
base and verifies the original merged PR's full exact-tree CI evidence. Its
exact-head run `44119689208` passed all required jobs; it merged as
`fd8329252`, and merged-main run `44136572284` reused its PR evidence and
passed. Local CI tests (132), topology, and a live documentation-base selector
check against `fd8329252` pass.

The CI-E2 Wave 5 inventory follow-up accepts exactly the historical A2/DATA4
skipped pair, the current A2/DATA4/Wave 5 skipped trio, or the earlier empty
optional inventory in full and collapsed runs. Supported full-run job names and
counts remain exact; active, successful, or failed diagnostics cannot supply
evidence. The completed #246 PR run `45718653493` was verified read-only against
merged main tree `8146d3d7f9931a41456228cd5dbf35a5e6f7dded`. PR #248
merged this fix at `738a4c19` after
[required CI 45735042703](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45735042703) passed on the exact tree.

PR #235's exact-head full run `43989331852` failed in the unchanged D2
shard-loader suite: the 8,192-batch large resource process crossed its
300-second watchdog, while the prior merged-main run `43965845021` passed the
same suite. The sealed log cannot distinguish slow progress, a stalled probe,
or runner contention because it lacks per-probe timing. The bounded follow-up adds
30-second CPU/RSS/FD observations and a 450-second finite limit only for the
large probe and matching retained-arena horizon; small/topology limits and
all exact resource assertions remain. The exact-head shard-loader job
`133741657046` passed: its large probe completed in 167 seconds, with rising
CPU ticks and bounded RSS/FD samples; the 1,024- and 8,192-batch arena
readings both equaled 5,570,560 bytes. This pass does not establish that the
longer limit was necessary or diagnose the earlier timeout. The bounded CI
repair does not admit CPU-v1.

The docs-only merged-main run `44138019434` at `3b92e6466` failed its CI
topology job before the full suites ran: the D2 probe diagnostic test required
`elapsed=301s`, while Bash reported `302s` after its synthetic clock advanced.
A test-only follow-up checks that elapsed time crosses each 300- or 450-second
limit, and that the periodic sample reaches 30 seconds, without changing the
D2 runner or resource assertions. Local CI tests (132) and topology passed.
PR #238's full hosted run `44140870348` passed, and merged-main run
`45066941452` at `dfd881c5d` reused the exact-tree evidence.

The optional resource-only D2 phase landed as
`make test-ci-dataset-resources-after-build`. It
uses the current 300/450-second limits and D2 observer, exact counters,
topology, and retained-arena assertions. The pinned compiled run of port
`c7a31ed5` passed all four resource probes in 1, 187, 86, and 12 seconds.
The process FD peak was four, and the retained arena was 5,570,560 bytes at
both 1,024 and 8,192 iterations. The standard shard-loader and aggregate
checks passed on the integrated tree.
[Hosted results](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45068055065)

The historical R0 row remains complete. [Successor-pin R0 adoption](audits/R0_ESHKOL_CAPABILITY_AUDIT.md)
is in **review**: the `fe9dfd5` supported-image audit traced inherited AOT
exit and JIT startup timeouts under the 2 GiB probe cap to OpenBLAS worker
allocation and shutdown. Explicit single-thread OpenBLAS preserves that cap;
focused activations and attention pass AOT/JIT parity with a separate
180-second JIT ceiling. The one full supported AOT/JIT inventory completed
183 command rows and exited 1 with 38 counted failures: autodiff and RMSNorm
gaps, a historical RNG mode-parity assertion, malformed negatives that
succeed, and two signal-139 negatives. Attention-gradient and
malformed-reshape failures also reproduce on the prior runtime pin; remaining
non-RNG old-pin outcomes are untested.
The RNG assertion was subsequently traced on both runtime pins to the probe's
raw `srand48` call being overwritten by the first `random` time seed; changing
only that call to documented `set-random-seed!` passes focused AOT/JIT repeats
with the same parity assertion. The original 38 count remains recorded. One
full supported rerun on the corrected `d592eae` tree completed the same 183
command rows and exited 1 with 37 counted failures: zero command-status
deltas, byte-identical assertion logs, and only the RNG parity line removed.
Those 37 counted failures remain unresolved, so the successor R0 gate stays
in **review** with both runs sealed in the audit.

## Wave 1 — independent foundations

| ID | Workstream | Depends on | Acceptance evidence | Status |
|---|---|---|---|---|
| E1 | [Shared structured-error construction and accessors](ERROR_CONTRACT.md) | A0, Q0 | 112 construction/accessor/ownership/forgery/negative checks, repeated AOT/JIT parity, and declared-public-boundary gates | complete |
| E1B | [Separately compiled fixed-arity raise-only consumer boundary](E1B_CONSUMER_BOUNDARY.md) | E1 | Fresh-cache mixed-facade AOT identity plus closure, arity, localization, exact defined/undefined-symbol allowlists, determinism, and artifact evidence | complete |
| P1 | [Named parameter tree, buffers, modules, state dictionaries](P1_MODULE_STATE.md) | A0, R0, Q0, E1, E1B | One 24-definition/18-export registry-owning package, 419 structural/ownership/atomicity checks, 405 native identity/failpoint/cross-role checks, 169 registry/error-mapping/topology/name-bound checks, exact manifests, import-both/fresh-cache negatives, sanitizers, deterministic AOT, and supported CI | complete |
| T1 | [Byte tokenizer, special tokens, fingerprints and format](TOKENIZER_FORMAT.md) | A0, Q0, E1/E1B, I1, X1, P1, D1, C1 | Exhaustive byte/UTF-8 and special-token semantics, canonical-format/fingerprint negatives, all-registry retention/complexity evidence, exact-max and exact/one-over optional-header public-AOT RSS/time checks, exact-i64 shell lifetime and sanitizers, C1 policy/atomic-I/O checks, exact 47-global aggregate boundary, deterministic fresh-AOT evidence, production Python isolation, independent approval, supported CI, and merge-commit retest | complete |
| D1 | [Versioned token-shard format and corpus writer](TOKEN_SHARD_FORMAT.md) | A0, Q0, E1 | Deterministic/reference/corruption/boundary groups; checked partial-write/ENOSPC/EIO/close-failure cleanup with no visible manifest; summary mutation/vector-copy/constructor/receiver-forgery; fresh-cache source/object/AOT plus symbol/depfile/crafted-link public-boundary gates; and supported CI | complete |
| K1 | Native kernel ABI/capability layer | A0, R0, Q0 | [Versioned ABI, canonical unverified baseline, and 596 conformance/unsupported/malformed-call checks](K1_KERNEL_ABI.md) | complete |
| I1 | Exact signed-i64 dense CPU tensor container and bounded K1 storage-copy provider | A0, R0, Q0, E1, K1 | [ABI 1.0 ownership/layout contract, exact boundary round trips, malformed/failure-atomic checks, sanitizers, and canonical-pin AOT interop](I1_I64_TENSOR.md) | complete |
| C1 | [Versioned checkpoint container and atomic I/O](CHECKPOINT_FORMAT.md) | A0, P1, Q0, E1/E1B | 245 logical-state/ownership/error checks, 1012 bounded adversarial parser/validator cases, deterministic repeated AOT bytes, native failpoint/ABI/sanitizer gates, atomic old-or-new publication evidence, independent approval, supported CI, and merge-commit retest | complete |
| X1 | [Declarative configuration and resolved-run manifests](CONFIG_FORMAT.md) | A0, Q0, E1, E1B | 111 native semantics, 11 reference/isolation checks, source-before-overlay admission, deterministic fresh object/AOT builds, both E1 import orders, exact 12-export/95-undefined artifact admission, private-source/symbol leakage negatives, and supported CI | complete |

## Wave 2 — model and training primitives

The accepted [CI-E2 follow-up](CI_EFFICIENCY.md#ci-e2--native-critical-path-and-main-push-reuse)
is tracked separately in issue #81. It changes CI scheduling/evidence selection,
not the accepted Wave 2 runtime scope, and starts no Wave 3 task.

The original Wave 2 component contracts below are accepted. The bounded
[C2/P1 handler-order correction #121](C2_HANDLER_ORDER.md) is active. Its final
runtime allocation witness and focused owner/LOAD gates pass; transformer commit
`beb5821` is frozen and independently approved. Pin adoption, the full affected-gate
union and supported integration remain pending.
Wave 3 resumed on September 19 at
04:30 EDT by user direction; M3T and bounded M3 model composition
are accepted. Downstream evaluation, generation and training require the remaining
composition contracts. C2 completion does not prove a live trainer trajectory or
generation, and Wave 3 remains incomplete.

| ID | Workstream | Depends on | Acceptance evidence | Status |
|---|---|---|---|---|
| P1L | [Release-capable provider/state ownership correction](P1_MODULE_STATE.md) | P1, E1B, C1, T1 | Provider 2.0 exact-once clone ownership, explicit idempotent state release, scoped read-only state-backed handles, callback-defect/failure cleanup, exact P1/C1/T1 aggregate manifests, sanitizers, deterministic fresh-AOT negatives, and supported CI | complete |
| I2 | Shared dense CPU-f32 tensor, P1 value/gradient, and atomic-mutation substrate | P1L, K1, Q0, E1/E1B, R0 | [ABI 1.0 exact-bit storage, borrowed K1 views, P1-bound accumulated gradients, whole-batch preflight/commit, sanitizers, packaging negatives, and deterministic AOT evidence](I2_F32_TENSOR.md) | complete |
| K2 | [Process-local A0 capability facade over exact K1/I2 discovery](K2_CAPABILITY_FACADE.md) | A0, K1, E1/E1B, I2 | Twelve unchanged A0 operations; exact 11-row audited report; 59-global/53-export aggregate; independent approval, supported blocking/exhaustive CI, identical-tree merge and focused merged-main retest | complete |
| T2 | [Deterministic BPE training and streaming encode/decode](BPE_TOKENIZER_FORMAT.md) | T1, D1 | Canonical repeated artifacts and order/partition-invariant merges; all-byte/raw/strict/F0-F4/special whole-stream parity; exact 65,536-byte/73,728-ID ceilings including 73,728 one-ID chunks and one-over negatives; compiled parser/D1 corrupt-data negatives; deterministic localized object/archive/evidence/AOT boundary suite; exact aggregate manifests; production Python isolation; independent review; supported CI; and merged-main retest. At exact `5fc65a0` with pinned `fe9dfd5`/LLVM 21.1.8, production and D1-test depfiles move `native/x1_config_private.esk` immediately before `internal/t2/lib/t2_d1_bridge.esk`; both updated manifests match byte-for-byte and both prior pins reject. Local T2 reference 25/25, CI structure 107/107, and the supported production package gate pass. The supported T2 boundary gate passes on the combined verification tree with the reviewed C2/D2 source pins and canonical D2 prerequisite, including exact 47/41 and 48/42 surfaces, deterministic artifacts, hostile-path and public-caller checks. | complete |
| D2 | [Memory-bounded shard loader, batching, packing and cursor state](D2_SHARD_LOADER.md) | D1, T1, Q0 | Accepted ten-key config and 11-operation surface; exact CPU `17*N*T` carrier/lifetime; packed/unpacked shift and bool masks; unbiased bounded-window shuffle; `ESHKDCU1` exact resume; corrupt/resource/sanitizer/AOT/58-global/52-export gates; independent D2-R, supported CI, identical-tree merge, and merged-main retest. After hosted PR #126 run `36009739388` passed the semantic/resource gates but tripped the non-diagnostic raw-byte oracle scan, the test-only isolation checker now bounds raw dependency markers, preserves source/symbol/link checks, and reports the artifact, channel, and match. Four focused mutation checks and all exact rebuilt delivered artifacts pass; hosted PR #126 run `36020537251` on pushed `8169e68` passes the full shard-loader suite with the hardened isolation check | complete |
| N2 | [Embedding, linear, normalization, activations, dropout, residuals](N2_PRIMITIVES.md) | P1L, K1, Q0, I1, I2 | Exact-row carrier-backed forward/VJP parity, scaled numerical gradients, Philox bit determinism, failure atomicity, native lifetime, private AOT, ABI/isolation manifests, sanitizers, independent review, and supported CI | complete |
| A2 | Causal attention, masks, RoPE and KV-cache primitives | P1, K1, Q0 | Masking, forward/backward and cache parity tests | complete |
| L2 | [Fused indexed token cross-entropy](L2_INDEXED_CROSS_ENTROPY.md) | K1, Q0 | Explicit carrier-neutral K1 provider, stable per-token f32 loss, direct-backward/oracle/finite-difference parity, adversarial failure atomicity, deterministic Eshkol AOT, sanitizer and isolation gates | complete |
| O2 | [AdamW, parameter groups, clipping, accumulation and schedules](O2_OPTIMIZER.md) | P1L, Q0, I2 | Exact 1,365-parameter/group boundary; accumulated-gradient, clipping, AdamW and schedule parity; atomic step/load; releasable logical-state continuation; exact 53-global/six-wrapper aggregate; 6,201 adversarial checks, sanitizers, independent review, supported blocking/exhaustive CI, identical-tree merge and bounded merged-main retest. Reviewed test-only repair `2a9f368` makes the TR3-O defined-symbol query portable to supported Ubuntu 22.04/GNU nm 2.38 without changing assertions or runtime scope; four focused package tests and the full TR3-O gate pass on the supported host. After accepted private A2 Step12A changed the header tree, hosted run `35999574298` reached and passed the long O2 build but failed only the stale header-tree test pin; test-only `ecbd0a6` repins the exact new tree and all four focused O2 package tests pass locally. Fresh hosted O2 rerun is pending | complete |
| C2 | [Detached full training-state checkpoint schema](C2_TRAINING_STATE.md) | C1, D2, O2, X1, K2 | Accepted C2 1.0 component continuation and atomic-file publication: exact 81-global/75-export/81-string boundary, authenticated carriers, exact-bit LOAD/SAVE ownership, failure atomicity, deterministic packaging, flat 1,024/8,192 root retention, and final joint 64-tensor runs at 521,500/521,576 KiB below 524,288 KiB. PR #79 merged as `cbd0929`; PR #77 merged to main as `913cdf4097db09d6c33769e9b0968c01ce0e1f55`; reviewed, tested, and merged states share tree `512a3355cea79583d73b49f690a46478fb1c772c`. Supported run 35393213200 passed all 15 suites/23 commands plus smoke/benchmark, and acceptance 35401088338 reused the verified exact tree successfully. TR3 retains joint live restore/full trajectory and G3 generation proof; [issue #121 handler-order correction](C2_HANDLER_ORDER.md) is in progress: source-order/mutation tests, the exact 5/6/11 final-runtime allocation witness, and focused owner/LOAD gates pass; transformer commit `beb5821` is frozen and independently approved. The reviewed handler-order source is present in the Wave 3 integration branch. On exact clean `7ae5c37` with pinned `81298`/f31, fresh supported P1 handler/LSan, C1 native/sanitizer/AOT, four-image C2 SAVE and canonical C2 public/package/retention gates passed; public retention was 6,356,992 bytes at both 1,024 and 8,192 iterations, slope zero. Sealed public evidence is `c2-121-public-retry-root-7ae5c37-20260924T074300Z` (`SHA256SUMS` `875c3717...`). The scoped exact-7ae5c37 operational gate failed its strict <524,288 KiB peak target at 527,828 KiB; hosted PR #126 corroborated an old-head joint peak of 525,980 KiB. The 1,024/8,192 public-retention slope and production C2 bytes stayed unchanged. A test-only dedicated joint AOT witness preserved the same 26 assertions and 33-file source closure but still peaked at 524,952 KiB, 664 KiB over the unchanged cap; it was not integrated. An isolated byte-preserving C1 SHA-256 streaming repair `daeac8b` avoids copying each complete checkpoint input block and was integrated as the identical source blob at `cfb878e`. Fourteen supported known-answer/boundary cases, canonical four-image SAVE, fresh public/package/retention, and the strict joint operational gate pass. The two joint AOT peaks were 463,836 and 463,692 KiB, leaving 60,452 and 60,596 KiB under the unchanged 524,288 KiB ceiling; both 26-check runs preserved exact bytes and ownership counters. The isolated joint evidence is sealed at `c2-sha-streaming-joint-daeac8b-20260924T100039Z` (`SHA256SUMS` `3974ae27...`). Hosted PR #126 run `35989961605` on pushed `dbc4112` now passes the full C2 operational suite after the shared D2 repair: two joint runs peaked 460,520/460,576 KiB, 63,768/63,712 KiB under the unchanged 524,288 KiB cap, and file/metadata/tensor/count/corrupt, exact/one-over, admission-failure, strict Clang/GCC/C++, sanitizer and byte-lifecycle gates passed. C2 public, SAVE, LOAD, format and state suites in the same run are green. Hosted PR #126 run `35999574298` on pushed `a914540` also passes all six C2 matrix groups, including the strict operational suite; its aggregate still fails only separately scoped A2/O2 exact test pins now repaired locally. Hosted PR #126 run `36009739388` on pushed `46d5c31` also passes C2 SAVE/LOAD/format/state and the strict operational suite; its two joint peaks are 460,776/460,800 KiB, below the unchanged 524,288 KiB cap. Fresh hosted PR #126 run `36020537251` on pushed `8169e68` passes all six C2 matrix groups again, including strict operational joint peaks 460,464/461,148 KiB below 524,288 KiB; D2 shard-loader and the prior symbol-manifest failure paths also pass. All 23 jobs in that supported run completed successfully. Newer supported run `36030979305` on `979bd52` passed all 23 jobs, including all six C2 groups; [PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304) (`27eab184`, [26/26 required CI `47392694479`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47392694479)) sealed the `fe9dfd52` handler-allocation gate and closes #121 | complete |

C2-only nested-C1 SHA trial: an isolated C1 leaf passes a private digest callback through the tensor-record and whole-container encode preimages and exposes it only to a new private C2-owner entry. Existing C1/C2 entry points, default SHA, decode, and C1 1.0 bytes remain unchanged. The focused C1 gate passes 276 logical checks, repeated AOT parity, 1,012 adversarial cases, native sanitizer and package-isolation checks under the pinned toolchain; independent source-and-test review found no blocker. The separately implemented native delegate, cross-package symbol manifests, composite C2 gate, hosted CI, and admission remain orchestrator-owned.
The composed C2 candidate delegates the owned model encoder's two existing digest preimages to the private C2 native SHA-256 helper. Focused native parity and rejection checks passed with sanitizers. On pinned Ubuntu, the C2 model gate preserved exact C1 bytes, the installed CLI3 command gates passed, and the one-compiler joint checkpoint gate passed 26 checks in 143.671 seconds with two byte-identical 16 MiB outputs. The `8204e315` C2 package gate passed deterministic rebuilds, public load/save/release, exact 81 globals, 75 exports and 81 name strings, and the original undefined-symbol list. On a matched exact-candidate fixture pair, native and scalar joint elapsed were 140.908 s and 880.920 s with byte-identical outputs and 47,744 KiB higher native peak RSS. The native arm ran first, and background host activity was uncontrolled. [Private SAVE contract](C2_CHECKPOINT_SAVE_PRIVATE.md)
The [C2 SHA span experiment](C2_SHA_SPAN_EXPERIMENT.md) hashes the tensor and container preimage components directly in a test-only helper. Digest parity and rejection checks pass in optimized and sanitized builds, and the ordinary format object matches its predecessor byte for byte. The C1 callback and SAVE behavior retain their existing contracts. Runtime memory and throughput for a composed span path remain unmeasured.
An isolated historical TR3 audit on the exact C2 SHA descendant `8204e315` reconciles the two private source-closure orders and private object, linked, and factory symbol inventories. The package-mode and linked private gates pass under their respective exact compiler pins; the linked gate also verifies the pinned runtime archive. The linked dynamic export boundary is unchanged. The private-root gate compiles and matches its object inventories but its runtime fixture raises an unhandled user exception. The factory compiles and links, but its success probe returns internal status at the D2 open stage before inventory comparison. Factory and private-root functional compatibility, supported composite gates, and hosted qualification remain pending. The [sealed local receipt](/home/gabe/.codex/evidence/eshkol-transformer/tr3-c2-historical-package-20261126/RESULTS.md) records the exact partial results. Both failing runtime outputs reproduce on current baseline `46204807` using the same compiler and archive bytes. The factory result is exactly status 12, stage 4, reason 0 with a null handle on both revisions. The private-root fixture and user exception match byte for byte. A baseline stderr probe caught the exception in K2 capability discovery before the first D2 call. The historical compiler packs fixed closure arity at bit 16 and current K2 requires bit 32. The separately reproduced factory D2 result remains unclassified at the inner operation. A separate supported fe9 scratch replay passed K2 and D2, then caught the old reference fixture passing a three-field TR3 tokenizer identity to the two-field C2 contract. Projecting the two accepted fields in that scratch fixture passed all 151 private-root checks on exact C2 candidate `e3280e3b`, including snapshot, SAVE, LOAD, and exact checkpoint-byte checks.

C2 operational follow-up: PR #204's old-head clang-b joint run timed out at the
unchanged 1,800-second watchdog after clang-a's 26-check pass. The inner operation
was not observable. Independently reviewed test-only progress witness `1abf0fd7`
records bounded joint LOAD/SAVE phase markers and prints them on failure. Codes
1/2 bracket LOAD; 10-16, 20-26 and 30-36 cover the three SAVE calls (0 begin,
1 borrow, 2 preflight, 3 measure, 4 encode, 5 publish, 6 return); 40/41 mark
release and completed checks. The writer creates a single-link regular file and
caps evidence at 32 records/2,048 bytes; unsafe or unavailable evidence is
reported explicitly. The 1,800-second limit, checks and resource thresholds are
unchanged. Current-main union review and a supported diagnostic run remain gates;
the old-head failure does not establish current-main runtime behavior.

## Wave 3 — first complete language model

| ID | Workstream | Depends on | Acceptance evidence | Status |
|---|---|---|---|---|
| N3K | [Bounded diagnostic numerical primitives and initializer](N3K_PRIMITIVES.md) | N2, A2, K1, I1, I2, Q0 | 31 exact operation/row pairs; independent VJP/bit/negative/carrier tests, private AOT and sanitizers; independent N3K-R approval, supported CI 34222643674, PR #67 merge and focused merged-main retest | complete |
| M3 | [Fixed-profile decoder-only model composition](M3_MODEL.md) | M3T, N2, A2, P1 | #85; bounded immutable-output/graph and 14-parameter contribution contract; independent M3-R approval 5747957422, supported full CI 35465971406 (18 suites / 25 commands), PR #88 merge `aa9e78f` at reviewed tree `7d81855be5ad35a44e74a708642668f8d789ebff`, verified main evidence reuse and focused merged-main native/oracle/package/public-AOT/lifetime checks. [Issue #117 guard-order follow-up](M3_CALL_GUARD_ORDER.md) is frozen at `dda768b` / tree `b8accc6`; its final runtime-`81298b4a` manifest-bound allocation-failure witness passed and `/root/c4_final_review` approved the implementation/test/docs aggregates. The identical source/witness files are on main at `c9dce36`, and the project pin has advanced to descendant `fe9dfd52`. The supported fe9 handler-allocation witness passed at `70e8293` with sealed evidence `m3-guard-fe9-witness-70e8293-20260929-a/SHA256SUMS` (SHA256 `204b790f...`), proving idle state, untouched prepublication body, exact condition-5 delivery and normal retry. PR #156 passed the supported model-composition gate; PR #159 passed all 23 supported CI checks at tree `1eefefb`, identical to then-main `a51ab96`. The older 81298 witness remains historical. [Retention evidence](M3_RETENTION_GATE.md) preserves the original timeout and cumulative costs; no full-training or flat-memory claim | complete |
| M3T | [Bounded production Eshkol transport/lifetime contract](M3T_TRANSPORT_PROPOSAL.md) | N3K, N2, A2, I1, I2, P1L, E1B | #68; [accepted implementation and evidence](M3T_TRANSPORT.md); restricted 85-global sibling; independent M3T-R approval, supported full CI 35441033357, identical-tree PR #84 merge `f501609`, and focused merged-main retest; no model-completion claim | complete |
| SHARED-R2 | [Bounded I2/K2/C2 persistence admission](SHARED_R2_PERSISTENCE.md) | I2, K2, C2, M3 | #114; source-approved candidate `8047cec` keeps K1 ABI 1.0 and C2 bytes, adds only the five exact rank-two storage-copy shapes, exact K2 live descriptor/report audits, installed-facade M3 public load/save/release, and a C4 schema witness. Independent source/gate review approved tree `e8093079`; full I2/K2/C2 owner gates pass on the unsupported LLVM 22 compatibility host, including flat 5,832,704-byte public C2 retention at 1,024/8,192 iterations. Accepted through [PR #124](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/124), merge `f74fede`, after supported full CI `35925066612` passed all 19 suites/34 commands; the merge preserves the exact tested tree and main run `35933002462` verified evidence reuse | complete |
| L3S | [Bounded masked-objective reduction and explicit seeds](L3S_MASKED_OBJECTIVE.md) | L2, K1, Q0; I1/I2 for evidence | #87; accepted six-operation CPU-f32 `[1,2]` contract; independent L3S-R approval 5770338523, supported full CI 35531132634 (18 suites / 26 commands), PR #91 merge `fe249316`; only intervening accepted G3 Markdown differs from the tested candidate; focused merged-main gate and leak checks passed; fresh combined-main CI 35680925863 passed all 18 suites / 26 commands at exact merge/tree `fe249316`/`902d4645`. Reviewed repair `a6d8851` admits the exact TR3-B consumer after supported integration run 35916891673 exposed only the missing inventory row; the repaired package audit passed under Clang 21.1.8 and the pinned full L3S gate passed on the unsupported LLVM 22 compatibility host | complete |
| E3 | [Loss, perplexity, token accuracy and validation runner](E3_EVALUATION_PROPOSAL.md) | M3/M3T, D2, L2/L3S; shared guard and bool metrics accepted; private P1/D2 source staged, root union pending | #99; the shared-call implementation, E3-METRICS and E3-D2 prerequisite union is accepted at merged `33a54ef` after supported 19-suite/29-command CI and focused merged-head checks. The exact nine-file deterministic reference/oracle toolkit from `37a8078` remains development-only. The exact five-file bounded native-frame leaf from `38fb989` is independently source-approved; root authenticated its supported normal and ASan/UBSan/LSan runs, each reporting 4,381 checks. The independently approved six-file parity leaf from `e086a61` has supported five-case normal/sanitizer/repeat evidence across all 21 roles and strict metrics. The exact native frame/parity integration is accepted and merged through PR #124 as `f74fede`, tree `64ac6cdc`, after independent review and supported CI `35925066612` passed all 19 suites/34 commands. Main run `35933002462` verified reuse of that exact-tree evidence. The reviewed closed private transaction `6b12422` plus authority fix `aa0adb`, private package `d876369`, and E3-owned selected-metric-bit accessor `38e43d0` are source-staged in the integration branch. The package leaf passed authenticated f31/81298 private package integrity, five genuine-corpus packed/unpacked poisoned-runtime cases with D2 cursor restoration, and native frame normal/sanitizer 4,381-check gates. The accessor leaf and root-composed native normal/sanitizer rerun each passed 4,434 checks. The accessor package relink and root combined E3/CLI3 package and CI gates, public evaluator API, runtime-pin adoption, guard integration and full evaluator acceptance remain pending. An isolated P1 active-enrollment-chain candidate `5baedaf` passed supported private build/package and 1,024 successes in 387.37 seconds, but functional 2,048 successes took 1,791.55 seconds (2.312x normalized rate), exceeding the predeclared 1.25x near-linear guard; 4,096/8,192 were not run. Sealed evidence is `e3-diagnostic-scaling-5baedaf-f31-d5c23f-20260924T085811Z` (`index.sha256` `c84451f0...`). A sealed 60-sample read-only profile found 50 `m3_call_foreign_storage` stacks, 49 `ranges_overlap`, 40 M3 pin checks, and zero P1 E3 mode stacks (`e3-diagnostic-profile-5baedaf-20260924T095328Z`, `index.sha256` `5246b29d...`). The independently reviewed shared retired-control AVL plus malformed-index guard and exact 73-slot P1 active-enrollment composition are preserved on clean isolated `375d6f3`/tree `deefd7b`. Its supported full P1 gate passed under the exact 900-second per-compile bound (52m48.78s, 3,900,048 KiB peak RSS); sealed `e3-p1-compose-375d6f3-p1-900-20260924T105958Z/SHA256SUMS` is root-verified. The fresh private E3 package passed single success/EOS, success horizons 1,024/2,048/4,096/8,192, failure horizons 1,024/8,192 and the 8,193 cap. Observed normalized success-rate maximum was 1.019469 under the predeclared 1.25 guard; 8,192 success took 190.60 seconds and 504,908 KiB RSS. Sealed `e3-diagnostic-scaling-375d6f3-f31-d5c23f-20260924T115354Z/evidence-files.sha256` is root-verified. Arena deltas are total only, with attribution among reachable reports, unreachable staging and inherited tombstones unmeasured. The selective 3-commit current-root replay `cc78efd` → `8a85118e` → `4b7f9c4` was independently source-approved and passed supported f31/LLVM21 network-none G3N/G3S plus complete E3 base/package/runtime on that exact tree: success 1,024/2,048/4,096/8,192, failure 1,024/8,192, EOS, cursor/key/foreign negatives and the 8,193rd cap. The 242-file seal `e3-current-root-supported-4b7f9c4-20260924T131728Z/evidence-files.sha256` (`b694c670...`) is root-verified. Exact commits are integrated onto newer private G3 Step15 root as `ca21861` → `d9e4d56` → `d8632ae`; local 15 G3 static, 11 E3 source/package, 8 O2/Q0, 107 CI/topology and G3N/G3S/N3K hash manifests pass. The exact Step15 affected union on clean detached `d8632ae2`/tree `b7f8ea97` passed supported f31/LLVM21 network-none K1/I1/I2/N2/N3K/A2/G3N/G3S and full E3 base/diagnostic package/runtime. G3N passed in 17.73 seconds/137,648 KiB, G3S in 17.88 seconds/141,744 KiB, and the E3 union in 1,432.24 seconds/5,210,992 KiB. Actual E3 success/EOS, cursor/key/foreign negatives, success horizons 1,024/2,048/4,096/8,192, failure horizons 1,024/8,192 and embedded 8,193 cap all passed. Success arena deltas were 48,807,032/88,931,448/169,180,280/329,677,944 bytes; failure deltas 48,975,408/331,681,328 bytes. Root verified all 233 files under `e3-step15-supported-d8632ae-20260924T135605Z/evidence-files.sha256` (index SHA-256 `461869670fc5dc662edefd8af267d717329a97b6d424351393ec96d28d0a0973`). The independently reviewed three-commit retention-attribution leaf `8c6c628` → `b88387a` → `6919dd1` is integrated as identical source/test blobs at `2b9f961` → `150ed1b` → `1a90eb8`. Its exact f31/LLVM21 network-none supported gate passed static 15/15, base/diagnostic package and runtime, EOS/key negatives, success horizons through 8,192, failure 1,024/8,192, poisoned runtime and 8,193 cap in 1,373.46 seconds/5,222,484 KiB. Per call, success retains 224 bytes of reachable report authority and 64 bytes of unreachable envelope; failure leaves the full 288-byte promoted graph unreachable. The inherited post-reservation transaction bucket is 2,240 bytes per call. At 8,192, success measured reachable 1,835,008, unreachable staging 524,288 and inherited transaction 18,350,080 bytes; failure measured reachable 0, unreachable staging 2,359,296 and inherited transaction 18,350,080 bytes. The outer witness remainder is measured separately. Root verified all 171 files in `e3-retention-attribution-6919dd1-20260924T151831Z/evidence-files.sha256` (`ed53012d...`). The inherited bucket includes E3/P1/I2 controls and failure-side error retention, without object-level tombstone tracing. This remains test-only/source-private. The independently reviewed bounded installed facade `2ec331c`/tree `cdbd806` is integrated as identical source/package/test blobs at `22c35f2`. Its supported f31/LLVM21 network-none base, private-diagnostic and installed-public packages pass, with exact 101 exports/107 globals/168 undefined symbols, 30 Eshkol/57 native sources and nine facades. Public `transformer.evaluation` exposes only `diagnostic-evaluate-fixed!`, `diagnostic-evaluation-f32-bits` and `diagnostic-evaluation-count`; a genuine model/tokenizer/dataset caller measured loss/mask/perplexity/accuracy bits 1085366897/1084227584/1132430055/0 and token/batch counts 5/3. Success/EOS cursor bytes, structured EOS error, foreign report/key negatives, prior report validity after failure, depfiles, localization and predecessor code/data/symbol identity pass. Root verified all 232 files in `e3-public-facade-2ec331c-final-20260924T171734Z/evidence-files.sha256` (`7ad76adc...`) and merged private/public static 20/20, Q0 4/4 and CI 107/107. This is the fixed diagnostic model/profile/canonical byte tokenizer only, with no rank-zero report, generic checkpoint evaluation, trainer-evaluate! or installed retention statistics. The test-only installed report-edge source `d9a3779` is integrated byte-identically at `b47f769`: one poisoned process accepts exactly 8,191 public reports and one charged EOS failure, then rejects the 8,193rd reservation before cursor mutation or public result. Root reviewed its public-only source, passed merged static 4/4, and verified all 115 files in the pinned f31/LLVM21 supported gate `e3-public-quota-d9a3779-20260924T175043Z/evidence-files.sha256` (`b1e400b9...`); the installed quota runtime passed in 616.63 seconds/5,200,280 KiB peak RSS. This is fixed-profile diagnostic proof only. Installed public `trainer-evaluate!` and true-f32 `metrics-ref` are now admitted to required CI through [PR #303](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/303) (`6f9387a3`, [27/27 required CI `47404677461`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47404677461)). The bounded qualified-host E3 R1 Stage 3 partial-pin sanitizer gate (`site=4, ordinal=7, occurrence=1`, absent + present gradients, same-authority retry against an independent twin, mixed-17 preservation, teardown, normal/repeat/poisoned/ASan+UBSan+LSan 8/8 exit `0`) passed on reviewed `ed78bebb` / tree `c86f30d0` (173 sealed files, `SHA256SUMS` `83010727...`, `oom=0`, `oom_kill=0`, independent result review `ACCEPTED`) and is now ported onto `main` together with the 5-site native fault-cut hooks (`test-e3-native-frame.sh` 22,223 checks + K1 cleanup mutant, `test-m3cg-native.sh` 14 partial-pin prefixes, zero production drift) through [PR #314](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/314) (`ef91ac71`, [28/28 required CI `47692605286`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47692605286); supersedes PR #312). Direct `fe9dfd52` measurement also established that `failure-arena-bytes` at iteration 512 is caused by an upstream 72-byte root-arena allocation per `raise` inside `with-region` (non-raising calls retain 0 global-arena bytes). Full E3 §9 admission (remaining compiled stage cuts/ordinals, upstream `raise` root-arena retention fix for 1,024/8,192 complete-call retention, and wider profiles beyond `N1/T2/V256/D4`) remains pending | active |
| E3-D2 | [Canonical-byte identity and native idle prerequisite](e3/E3_D2_PREREQUISITE.md) | T1, D1, D2; merged PR #104 contract | #106; exact one-form hash-pinned source variant, authentic T1 admission and native idle 0/1/2; private compiled closure, lifecycle, provenance and sanitizer gates; byte-preserving prerequisite union passed supported CI 35744832879 and merged as `33a54ef7`; focused merged-head component, closure, topology and isolation gates passed. Frame-bound restoration, staging, rollback and full E3 composition remain deferred | complete |
| E3-P1 | [Canonical fixed-model mode restoration](E3_P1_MODES.md) | Accepted E3/P1 contract; checked-promotion upstream prerequisite | #108; lexical64..68 preserves first64/public surface. Frozen runtime81298 focused Ubuntu22/LLVM21 evidence passes unchanged O0 ordinary749 checks, O2 poisoned short-region lifetime and genuine comparator reentry, allocation-disabled tails, exact flat1,024/8,192 reuse counters, and all six constructor plus six checked-promotion bind failpoints with retry. Independent final review approved `95dcec4`; root verified the frozen compiled-input hashes and captured outputs. [PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304) (`27eab184`, [26/26 required CI `47392694479`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47392694479)) sealed the `fe9dfd52` final-runtime exit-0 receipt (O0 749, O2 1,075, flat 7,602,176 B @ 1k/8k, 6+6 failpoints) and closes #108; full E3 composition remains tracked in `E3` | complete |
| G3 | Greedy, temperature, top-k/top-p generation with KV cache | M3, T1, A2 | #89 [bounded design and compiled reachability](G3_GENERATION_PROPOSAL.md), decision 5748532295; G3-N, G3-S and shared guards are accepted in the Wave 3 integration branch. [Readiness checklist](g3/G3_T_READINESS.md) supplies pending consumer witnesses only. The bounded G3-C4-N provider is accepted separately below. The independently approved source-private Step16A P1 numerical prefill candidate `8e14106`/tree `051fb5e` is integrated as identical eight blobs at `03e25a0`; root verified `g3c4-prefill1-step16a-8e14106-20260924T225000Z/seal.sha256` and all 16 merged structural contracts. Supported f31/LLVM21 normal/repeat/sanitizer evidence reports 19,295 checks, authentic T1 21-role forward, bit-exact P1 row against accepted T4 row zero, actual K/V position one with keep mask {1,0,0,0}, 21 dispatch, 11 A2 allocation and two runtime-discovery allocation cuts, with old authority and caller output preserved on failure. The independently approved source-private Step17A P2 numerical prefill candidate `9c5b4b6`/tree `a5616f6` is integrated as identical eight blobs at `2b4dabf`, with the exact development-only checker admission at `d9105d6`. Root verified `g3c4-prefill2-step17a-9c5b4b6-20260924T235000Z/seal.sha256`, all 17 merged structural contracts, Q0 4/4 and CI 107/107. Supported f31/LLVM21 normal/repeat/sanitizer evidence reports 19,748 checks, authentic T2 21-role forward, bit-exact P2 last row against accepted T4 row one, two real K/V positions with keep mask {1,1,0,0}, 21 dispatch, 11 A2 allocation and two runtime-discovery cuts, with old authority and caller output preserved on failure. The independently reviewed private Step18A prompt-prefill adapter `90b64db`/tree `37546a3` is integrated as identical eight blobs at `f29ba00`. It authenticates the Step15 owner and rejects invalid P/G or P+G>2 before acquisition/pinning; scoped I1 borrows route exact P1/P2 IDs only to the genuine numerical leaves. Supported f31/LLVM21 normal/repeat/sanitizer runs are byte-identical with 18,373 checks, two routes, five pre-acquire cuts, 42 numerical cuts and three borrow cuts, preserving cache/binding/RNG/output/call state on failure. Root verified `g3c4-prompt-prefill-step18a-90b64db-20260925T001500Z/SEAL.sha256` (`c8364976...`) and merged structural/Q0 4/4/CI 107/107 gates. The bounded `C=4` `P2/G2` multi-token (`1..2` + EOS) generation stack, C1 save/reload and trained-weight witness, installed localized public `G3-G P2/G2` package (`lib/transformer/generation_p2g2.esk`, 15 boxed public wrappers, zero private leaks), and required CI suite `g3g-p2g2-public` are now merged through [PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304) (`27eab184`), [PR #308](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/308) (`16c7d622`), and [PR #311](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/311) (`26ac468b`, [28/28 required CI `47560392552`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47560392552)). The installed `G3-G` manual public generation package (`g3g-manual-public`, covering public A0 `generator-prefill!`, `generator-decode-step!`, `generation-token-input-create`, `diagnostic-generation-logits-bits`, and C4 `P2/G1` dispatch) is also admitted to required CI (26 shared suites / 41 full commands) through [PR #315](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/315) (`83705543`, [29/29 required CI `47693100168`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47693100168)). Public `C=4` manual `prefill!` and `decode-step!` (`p2g2-generation-token-input-create`, `p2g2-generator-prefill!`, `p2g2-generator-decode-step!`, `p2g2-generation-logits-f32-bits`, `p2g2-generator-cache-length`, 20 total exports in `lib/transformer/generation_p2g2.esk`, `G3G-P2G2-PUBLIC-PASS: checks=243` proving bit-exact greedy parity `[31, 209]`, full `0->4` cache trajectories, stale-binding and capacity-4 rejections, detached logits survival across generator close and checkpoint reload, and normal/repeat/ASan+UBSan+LSan parity) are now merged and verified in required `g3g-p2g2-public` CI through [PR #317](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/317) (`b76de49a`, [29/29 required CI `47715028376`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47715028376)). Broader G3 acceptance beyond `C=2`/`C=4`/`N=1`/raw-byte EOS (`C>4`, `N>1`, BPE/named-special EOS) remains pending | active |

| G3-N | [Exact T1 forward numerical provider](G3N_PRIMITIVES.md) | K1, Q0, I1, I2, N2, N3K, A2, PR #92 | #93; ABI 1.0 six capabilities/seven operations/eleven pairs; independent G3-N-R approval 5771670331, supported full CI 35681252651 attempt 2 (19 suites / 27 commands), PR #97 merge `ca3880f` and root focused merged-head retest 5771719405. [Provenance](G3N_PRIMITIVES.md#integration-provenance) retains the initial P1 timeout/sole retry and distinct candidate/merged trees; no model/generation claim | complete |
| G3-S | [Bounded deterministic native sampler](G3S_SAMPLER.md) | K1, Q0, I1, I2, N2, N3K, A2; accepted PR #92 | #94; exact greedy/categorical ABI1.0 from PR #96 head `4a7ecdc` accepted into Wave 3 integration as reviewed merge `37d3b05`, tree `551c192`. Provider/header blobs are unchanged; only the accepted predecessor source hash was repinned. Supported exact-head CI and fresh pinned LLVM21 union gate passed: 59,028 numerical and 37,796 adversarial checks, 23/23 mutation rejects, package/private AOT/stack/ABI checks, and ASan/UBSan with leak detection; sealed evidence `g3s-merge-37d3b05-20260924T074900Z` (SHA256SUMS `f95d0106...`). Twenty-suite/35-command topology and 73 static CI checks passed. No G3-T/public generation claim | complete |
| W3-GUARD | Checked-allocation cleanup ordering | M3 shared calls, C2 state borrows, runtime repair #108 | [M3 call guard #117](https://github.com/Gabriel-Kahen/eshkol-transformer/issues/117) has independently reviewed source plus passing ordinary and final-runtime handler-failure evidence. [C2 cleanup ordering #121](https://github.com/Gabriel-Kahen/eshkol-transformer/issues/121) covers eight audited C2 handler-setup windows plus the concrete P1 owned-release setup prerequisite; its exact 5/6/11 final-runtime witness and focused owner/LOAD gates pass. The isolated union adds the exact reserve dependency to all ten P1-containing aggregate manifests. M3 #117 (PR #159), C2 #121, and E3-P1 #108 are all merged on `fe9dfd52` through [PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304) (`27eab184`, [26/26 required CI `47392694479`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47392694479)) with `eshkol_runtime_reserve_exception_handlers_v1` verified across all P1-containing manifests | complete |
| G3-C4-N | [Four-position generation numerical provider](G3C4_PRIMITIVES.md) | K1, accepted N2/N3K/A2/G3-N numerical contracts | 28 bounded operation/shape pairs implemented at `b04edf0`; independent source and exact integration reviews approved. [PR #122](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/122) merged as `0342932`, tree `df022486337c92a560147bf1f0d3a9f7a901b5b8`, identical to the reviewed candidate and authenticated supported CI 35799381054 attempt 2: all 19 suites/30 commands, evidence and final aggregation passed. C4 numerical/ABI/two-fresh-AOT/sanitizer gates passed with leak detection. This completes the bounded numerical provider; full C4 model, continuation and generation persistence remain separate dependencies | complete |
| G3-C4-NATIVE | [Seeded native owner and fixed-14 pin integration](WAVE3_G3_I2_NATIVE_INTEGRATION.md) | G3-C4-N, N3K, I2, M3/M3T | Root accepted the bounded native-only parent `25a700b` / tree `f0f6c150` after exact blob, supported owner/pin/C2 closure, and independent review. This integration-preparation candidate composes the independently approved and supported I2 restore sibling `e20677f`, preserving SHARED-R2 and one inherited I2 registry; the pin ordinary-object baseline advances to that sibling. Both exact combined native gates pass on supported Clang 21/GCC 11, including normal, repeat, sanitizer, symbol, object, restore, owner, pin, and C2 checks. Root independently audited and accepted the bounded combined native source `3928fc0` / tree `66ff3019`; package/AOT/full CI remain pending. No active model seam, construction bridge, Eshkol/P1 construction, O2 restore, transport, cache, sampler, public API, package manifest or CI registration is added. Merged on `main` (`25a700be` lineage) and continuously exercised by required `cli3-commands` and the merged `P2/G2` stack ([PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304), `27eab184`) | complete |
| G3-C4 I2 construction bridge | [Private construction-admission bridge contract](g3/G3_C4_I2_CONSTRUCTION_BRIDGE_LEAF_CONTRACT.md) | Accepted G3-C4 native union; existing I2 package bridge | The accepted two-function conditional I2 wrapper preserves the I2 restore/R2 lineage. The independently reviewed successor lineage implements the P1 prepared split, sole 12-slot C4 model authority, atomic seeded construction, fixed C4 A2 cache context, authenticated active-call tuple, native generator/RNG ownership, and private one-registry Step 6A call-entry/empty-commit witness. Root verified the 5,077-file sealed supported LLVM 21 preflight for exact isolated candidate `780a64d` (including model-authority 25, call-entry 66, allocation 135, publication 17, retention 1,024/8,192, and native generator checks) and integrated it at `98a2ab8`, tree `f171e67`. Combined-head static contracts, 107 CI checks, four Q0 checks, and 20-suite/35-command topology pass. The independently reviewed [Step 7A provider-route leaf](g3/G3_C4_PROVIDER_ROUTES_STEP7A_CONTRACT.md) at `730e5b7`/tree `bebc884` is integrated at `da79636`/tree `78325a7`: it stages and atomically admits the exact G3-C4 full-prefix rows and both actual G3-S sampler rows during private generator construction without invocation or exported API. Supported f31/LLVM 21 normal, repeat, ASan/UBSan/LSan, 79 focused checks, symbol/macro/closure audits and four Q0 checks pass; sealed evidence is `g3c4-step7a-provider-routes/final-730e5b7` (`SHA256SUMS` `8878b39f...`), root verified. Merged-head 107 CI, four Q0, six G3 source contracts, and 20-suite/35-command topology pass. The independently reviewed [Step 8A fixed full-prefix leaf](g3/G3_C4_FULL_PREFIX_FORWARD_STEP8A_CONTRACT.md) at `c96714b`/tree `8113d10` is integrated at `7ce6dd6`/tree `c3e0443`: it consumes the admitted C4 runtime through the exact 21-role T=4 schedule and candidate A2 transaction, aborts that transaction on success, and publishes logits only after complete success. Supported f31/LLVM 21 normal, repeat and ASan/UBSan/LSan gates passed 2,475 checks, six A2 allocation cuts, token sensitivity, 21-site supplemental first-error/atomicity review, exact closure/symbol audits and four Q0 checks; sealed evidence is `g3c4-step8a-full-prefix/final-c96714b` (`SHA256SUMS` `b376b44e...`), root verified. Merged-head 107 CI, four Q0, G3 source contracts and 20-suite/35-command topology pass. The independently reviewed [Step 9A private sampler transport](g3/G3_C4_SAMPLER_TRANSPORT_STEP9A_CONTRACT.md) at `209a335`/tree `be43c84` is integrated at `c70e09b`/tree `7be4016`: it extracts the owned last logits row, dispatches the exact G3-S greedy/categorical schema under an authenticated one-token generation call, and returns speculative token/RNG without mutating generator RNG, cache, policy, call, or results. Supported f31/LLVM 21 static, normal, repeat, ASan/UBSan/LSan, 371 checks, both modes, exact closure/symbol/macro/Q0 gates pass; sealed evidence is `g3c4-step9a-sampler/final-209a335-r3` (`SHA256SUMS` `580a6bba...`), root verified. Merged-head 107 CI, four Q0, G3 static and 20-suite/35-command topology pass. The independently reviewed [Step 10A private token frame](g3/G3_C4_TOKEN_FRAME_STEP10A_CONTRACT.md) at `2aea957`/tree `c3f7cc8` is integrated at `23637ae`: it owns one speculative sampled token and pending A2 append, stages matching finite `[1,2,1,2]` K/V, and commits cache, token, RNG and budget through an infallible tail. Supported f31/LLVM21 static, normal, repeat, ASan/UBSan/LSan, 400 checks, six sampler dispatches, exact closure/symbol/macro and Q0 gates pass; sealed evidence is `g3c4-step10a-token-frame/final-2aea957` (`SHA256SUMS` `7c2ef717...`), root verified. The independently reviewed [Step 11A private one-token numerical forward](g3/G3_C4_TOKEN_FORWARD_STEP11A_CONTRACT.md) at `4e2d092`/tree `25b72a8` is integrated at `8e99d67`: it composes the accepted G3-N, N2 and G3-C4 T=1 rows, captures committed A2 position before append, stages actual candidate-derived K/V, attends over the pending cache, and leaves the Step 10A frame ready for joint publication. Supported f31/LLVM21 normal, repeat, ASan/UBSan/LSan gates passed 10,388 checks, exact 21-role routing, 31 failure cuts with first-error and caller-state atomicity, four-row bit-exact parity against the accepted T=4 provider, exact closure/symbol audits and four Q0 checks; sealed evidence is `g3c4-step11a-token-forward/final-4e2d092` (`SHA256SUMS` `f45bf480...`), root verified. The independently reviewed [Step 12A private P3 prefill](g3/G3_C4_PREFILL3_STEP12A_CONTRACT.md) at `492a4b4`/tree `070c597` is integrated at `3a0b3f6`: it runs the real 21-role T=3 schedule into an unpublished A2 cache, atomically replaces cache and a 14-identity/4,768-byte parameter snapshot, rejects stale continuation and complete cache/parameter storage overlap. Supported f31/LLVM21 network-none normal, repeat and ASan/UBSan/LSan passed 19,148 checks, including row-two and later fourth-token parity with accepted T=4, 21 dispatch cuts, 11 A2 cuts, discovery, stale binding and alias failures; four Q0 and exact source checks pass. Sealed `g3c4-step12a-prefill3/final-492a4b4` (`SHA256SUMS` `a7dae791...`) is root-verified. Local integrated source blobs match the reviewed candidate; 107 CI, 12 G3 source checkers, focused Q0 isolation and topology pass. The independently reviewed [Step 13A private last-logit frame](g3/G3_C4_LAST_LOGIT_FRAME_STEP13A_CONTRACT.md) at `58337c1`/tree `4775dbe` is integrated at `9ae1eaf`: it dispatches accepted G3-S greedy/categorical `[1,256]` schema from a real last-logit row, releases the A2 borrow, and opens the accepted Step10A pending frame without inventing a `[1024]` carrier or publishing state. Supported f31/LLVM21 normal, repeat and ASan/UBSan/LSan gates pass 4,348 checks, exact P3→sample→Step11→publish parity with T4, dispatch/allocator/alias/stale/nonfinite/exhausted cuts, exact object-symbol delta and four Q0 checks; sealed `/tmp/g3c4-last-logit-frame-evidence-58337c1-final/SHA256SUMS` (`a569bd8a...`) is root-verified. Local integrated blobs match the candidate; 107 CI, 13 G3 source checkers, four focused Q0 isolation tests and topology pass. The independently reviewed [Step 14A private T1/eval admission](g3/G3_C4_T1_EVAL_ADMISSION_STEP14A_CONTRACT.md) at `cad7cf5`/tree `7343209` is integrated at `a13d87f`: it retains an exact same-aggregate baseline T1 shell in generator slot 6, authenticates the V256 profile/fingerprint and P1 eval mode before construction and before/after private native call admission, and preserves rollback/close on drift. No raw T1 pointer crosses into C. Supported f31/LLVM21 inherited call-entry gate passed 66 semantic, 135 allocation/handler, five publication cuts, 1,024/8,192 retention and native regression; Step14A passed 29 identity/stale/alias/rollback checks normal/repeat/ASan/UBSan/LSan with identical output. Sealed `g3c4-t1-eval-admission-cad7cf5-20260924/SHA256SUMS` is root-verified. Local integrated blobs match reviewed candidate; 107 CI, 14 G3 source checkers, four focused Q0 isolation and topology pass. The independently reviewed [Step 15A private authenticated prompt owner](g3/G3_C4_PROMPT_T1_BORROW_STEP15A_CONTRACT.md) at `e7c7921`/tree `d68cc92` authenticates exact same-aggregate sealed T1 inputs and synchronously copies P1/P2 byte IDs into independently owned I1 `[1,P]` storage, with typed release and no retained T1 lease or invented raw-borrow API. Supported f31/LLVM21 network-none normal, repeat and ASan/UBSan/LSan gates pass 72 focused checks, 3/1 Eshkol allocation cuts and 1,024/8,192 bounded retention using one reused P2 shell; the unskipped Step14/Step6 regressions, 15 G3 checkers and four Q0 checks pass. Sealed evidence is `g3c4-prompt-t1-borrow-e7c7921-20260924/SHA256SUMS` (`14ae1fd9...`); independent review approved with no remaining findings. A read-only source-grounded audit on clean `1cd4d74` found the accepted Step15 input owner admits only P1/P2 while Step12 prefill is fixed P3 across its 21-role schedule, cache length, binding and last-logit row; padding or a direct adapter would fabricate token/K/V state. Sealed `g3c4-prompt-prefill-bind-blocked-1cd4d74-20260924/manifest.sha256` is root-verified. The genuine private P1/P2 prefill, call-bound A2 read/staged leases, P2/G2 multi-token + EOS terminal close and detached I1 clone, C1 save/reload + trained-weight witness, installed localized public `G3-G P2/G2` package (`lib/transformer/generation_p2g2.esk`), and required CI admission (`g3g-p2g2-public`) are now complete and merged through [PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304) (`27eab184`), [PR #308](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/308) (`16c7d622`), and [PR #311](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/311) (`26ac468b`, [28/28 required CI `47560392552`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47560392552)) | complete |
| G3-C4 Step 4a static checker | [Accepted context/cache contract](g3/G3_C4_CONTEXT_CACHE_STEP4A_CONTRACT.md) | G3-C4 native owner | The independently reviewed `a944e72d` checker tokenizes `#if` conditions before evaluation and rejects unsupported bare macro expansion. Host-preprocessor leak regressions and static checks pass. The corrected one-use package B passed sealed preflight and compiled object, header, context/cache and native-owner gates with independent result review. Merged via PR #208 (`a944e72d`) and verified on `main` (`check-g3c4-context-cache.py` and `test_context_cache_checker.py` 8/8 pass) | complete |
| G3-C4 Step 5/8A gate repair | [Active call](g3/G3_C4_ACTIVE_CALL_STEP5_CONTRACT.md), [fixed full-prefix forward](g3/G3_C4_FULL_PREFIX_FORWARD_STEP8A_CONTRACT.md) | G3-C4 Step 4a context/cache | The Step 5 structural projection excludes the later private P2/G2 terminal block under its exact positive feature guard and retains feature-off arms. The Step 8A gate passes on pinned Ubuntu 22.04/LLVM 21 in normal, repeat, and sanitizer modes with 2,475 checks, 21 dispatches, and six allocation cuts. Merged on `main` (`3c31003f`) and extended for A2 call-bound leases in [PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304) (`27eab184`, [26/26 required CI `47392694479`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47392694479)) | complete |
| TR3-F32 | [True-binary32 scalar runtime prerequisite](TR3_F32_SCALAR_RUNTIME_CONTRACT.md) | A0, R0 | Accepted bounded implementation contract for canonical native/VM/FFI scalar bits, explicit f64 arithmetic promotion, regions and parity. Isolated Eshkol native/FFI representation source `f52bbed7` plus shared-export fix `db0e83b5` / tree `aca2ad0` is independently reviewed; supported immutable f31/LLVM21 Release focused CTest 5/5 and fresh ASan+UBSan native 4/4 passed. The subsequent raw LLVM/HoTT/VM transport slice `ceb1f746` / tree `ec33f62` passed two targeted source reviews. Its separate supported Release gate passed 8/8 plus HoTT 15/15; strict ASan+UBSan passed 6/8 plus HoTT 15/15, with preserved unrelated VM misaligned-access and parser `strdup` leak failures in two broad binaries. Root verified source, log and artifact manifests. The separate upstream Eshkol runtime lineage has independently reviewed allocator/LLVM extern/equality/hash/formatting leaves, then negative persistence `d0fa393a` (native/VM KB and ESKB v1 reject unsupported f32) and negative generic JSON `5fa58a4` (native/VM direct and nested f32 reject before output/file publication). Supported f31/LLVM21 JSON gates passed focused Release 7/7, existing JSON 3/3, f32 label 32/32, strict native/AOT/VM sanitizer 5/5 and JIT sanitizer 2/2 with the known frontend leak-detector limitation; evidence `f32-json-20260924/logs.sha256` (`7076dac9...`). The independently reviewed upstream normalization repair `e6aa1db`/tree `b64bc16` uses one canonical f32-to-f64 lowering for raw/tagged values, admits exact f32 batch/layer normalization scalars, and rejects active AD f32 before node construction. Its sealed supported f31/LLVM21 dependency-clean 1/1, Release 7/7, f32 label 38/38, cache-disabled O0/O2 JIT, and sanitizer gates pass (`f32-normalization-20260924`, `SHA256SUMS` `9050ad65...`), root verified. The independently reviewed bounded workspace repair `9b1da2a`/tree `9b8d67e` promotes exact f32 salience before softmax and rejects malformed tag 11 before mutation. Supported f31/LLVM21 Release focused 5/5, full f32 label 43/43, existing O0/O2 workspace regressions, and native/AOT/JIT sanitizer gates pass; sealed `f32-workspace-20260924/SHA256SUMS` (`ed0fae29...`) is root-verified. The independently reviewed bounded system-int repair `2018aef1`/tree `8c3bd93` rejects exact tag 11 before integer/resource lookup or mutation, while `format-relative` alone canonically promotes f32 then uses the existing f64-to-int64 truncation. Supported f31/LLVM21 focused Release 5/5, full f32 label 48/48, event-loop regression, native direct sanitizer, AOT O0/O2, and cache-disabled JIT O0/O2 gates pass; sealed `f32-system-int-20260924/SHA256SUMS` is root-verified. Live WebSocket service was not fabricated; nonfinite format-relative remains an existing DOUBLE-cast limitation. The independently reviewed bounded ISO time repair `218886ce`/tree `744e870` validates canonical finite in-range f32 before `gmtime` or publication and then uses the historical f64 truncation path. Supported f31/LLVM21 focused Release 5/5, full f32 label 53/53, VM date/time 7, native time API 15/15, AOT O0/O2 sanitizer 3/3, and cache-disabled JIT O0/O2 2/2 gates pass; sealed `f32-time-format-20260924/SHA256SUMS` is root-verified. Historical DOUBLE nonfinite/out-of-int64-range behavior and platform-limited `gmtime` remain outside this leaf. The independently reviewed bounded `allow-sleep` repair `bee408ff`/tree `18855f8` rejects exact f32 before inhibitor-handle lookup or mutation; a same-process witness preserves the live handle for exactly one release. Supported f31/LLVM21 Release focused 5/5, full f32 label 53/53, VM system-info T1-T6, and AOT/JIT O0/O2 sanitizer gates pass; sealed `f32-allow-sleep-20260924/SHA256SUMS` is root-verified. Windows ordering is source-verified only. The independently reviewed bounded `process-wait` repair `20e3c597`/tree `7cfa56e` rejects exact f32 before PID extraction or process wait; a real-child public witness proves the INT64 wait still receives status 7 after the f32 rejection. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, VM process/system regressions, AOT and cache-disabled JIT O0/O2 sanitizer gates pass; sealed `f32-process-wait-20260924/SHA256SUMS` is root-verified. Windows ordering is source-verified only. The independently reviewed bounded `poll-fd` repair `88fc06bc`/tree `b9e1ed0` rejects exact f32 descriptor or timeout before raw extraction or poll; a real ready-pipe witness proves the alias cannot report readiness while the INT64 descriptor still can. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, language surface O0/O2 23/23, AOT and cache-disabled JIT O0/O2 sanitizer gates pass; sealed `f32-poll-fd-20260924/SHA256SUMS` is root-verified. Windows no-op path is source-verified only. The independently reviewed bounded `file-chmod` repair `2b9a562f`/tree `6b2c04c` rejects exact f32 mode before path/capability lookup or filesystem mutation; real-file O0/O2/JIT witnesses preserve 0644 after f32 rejection then admit INT64 0600. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, language surface O0/O2 23/23, AOT and cache-disabled JIT sanitizer gates pass; sealed `f32-file-chmod-20260924/SHA256SUMS` is root-verified. Windows no-op path is source-verified only. The independently reviewed bounded `process-kill` repair `fdefda7e`/tree `a319165` rejects exact f32 PID or signal before raw extraction/OS action, with a readiness-handshaked real-child delivery witness and bounded cleanup. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, language surface O0/O2 23/23, signal/subprocess regressions 2/2, and native/AOT/JIT sanitizer gates pass; sealed `f32-process-kill-20260924/SHA256SUMS` is root-verified. Windows no-op path is source-preserved only. The independently reviewed bounded `process-kill-tree` repair `d6bec5c`/tree `afde2dc` rejects exact f32 PID or signal before either OS action. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, real process-group delivery, signal/subprocess 2/2 and native/AOT/JIT sanitizer gates pass; sealed `f32-process-kill-tree-20260924/SHA256SUMS` is root-verified. Windows non-f32 behavior is source-preserved only. The independently reviewed bounded `process-setpgid` repair `52bfac9`/tree `b5f56a3` rejects exact f32 PID or PGID before OS mutation. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, real child-group controls, signal/subprocess 2/2 and native/AOT/JIT sanitizer gates pass; sealed `f32-process-setpgid-20260924/SHA256SUMS` is root-verified. Windows non-f32 source behavior is preserved only. The independently reviewed bounded `process-read-nonblocking` repair `4679ead`/tree `ba92403` rejects exact f32 FD or max bytes before flag change, allocation or read; real O0/O2 pipes retain all bytes on rejection. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, process-tree/signal regressions and native/AOT/JIT sanitizer gates pass; sealed `f32-process-read-nonblocking-20260924/SHA256SUMS` is root-verified. Windows/WASM non-f32 source paths are preserved only. The independently reviewed bounded `socket-send` repair `5ee5247`/tree `1e0cfd8` rejects exact f32 descriptor before payload extraction or send; real AF_UNIX O0/O2 witnesses preserve peer non-readiness and then deliver exact INT64 bytes. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess regressions and native/AOT/JIT sanitizer gates pass; sealed `f32-socket-send-20260924/SHA256SUMS` is root-verified. Windows/WASM non-f32 source paths are preserved only. The independently reviewed bounded `socket-recv` repair `b440eec`/tree `40fae18` rejects exact f32 descriptor or maximum before queue/flag mutation; real AF_UNIX O0/O2 witnesses preserve all bytes and recover exact payloads through INT64. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess regressions and native/AOT/JIT sanitizer gates pass; sealed `f32-socket-recv-20260924/SHA256SUMS` is root-verified. Windows/WASM non-f32 source paths are preserved only. The independently reviewed bounded `socket-close` repair `b3db4f5`/tree `f6e0221` rejects exact f32 descriptor before close; real AF_UNIX O0/O2 witnesses preserve endpoint liveness, deliver exact bytes, then close through INT64 and confirm EBADF. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess regressions and native/AOT/JIT sanitizer gates pass; sealed `f32-socket-close-20260924/SHA256SUMS` is root-verified. Windows/WASM non-f32 source paths are preserved only. At that clean commit, `term-set-scroll-region` still accepts f32 aliases for top/bottom and emits exact DECSTBM escape bytes on real PTYs at O0/O2; the independently reviewed counterexample is sealed at `f32-term-scroll-counterexample-20260924/SHA256SUMS`, root-verified. The independently reviewed `term-set-scroll-region` repair `db74c1b8`/tree `97e89ec` rejects f32 top then bottom before raw reads, range/TTY checks, escape output or wrapper assignment. Fresh real PTYs prove zero-byte rejection and exact six-byte INT64/raw-DOUBLE controls at O0/O2; supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess 2/2, native/AOT sanitizer 3/3 and JIT sanitizer 2/2 pass. Root verified `f32-term-scroll-20260924/SHA256SUMS` (`90640fcc...`). The next clean real-file/live-watcher counterexample proves `fs-watch-poll` f32 timeout aliases consume the exact event; root verified `f32-fs-watch-poll-counterexample-20260924/SHA256SUMS` (`ffceb81e...`). The independently reviewed `fs-watch-poll` repair `bcca8e44`/tree `ae16d2f` rejects f32 timeout before watcher lookup/snapshot/event consumption. Real-file O0/O2 witnesses preserve the pending event for same-handle INT64 recovery; supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess 2/2 and native/AOT/JIT sanitizer gates pass. Root verified `f32-fs-watch-poll-20260924/SHA256SUMS` (`af58496d...`). At that clean commit, the next source-order `fs-unwatch` real-watcher counterexample proves f32 slot aliases remove a live watcher and discard the pending event; root verified `f32-fs-unwatch-counterexample-20260924/SHA256SUMS` (`e8ef228f...`). The independently reviewed `fs-unwatch` repair `81e5fa33`/tree `9b6211b` rejects f32 slot before watcher deletion or event loss. Real-file O0/O2 witnesses preserve the pending change for same-handle INT64 recovery and release; supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess 2/2 and native/AOT/JIT sanitizer gates pass. Root verified `f32-fs-unwatch-20260924/SHA256SUMS` (`71ba2203...`). At that clean commit, the next source-order `string-truncate-display` counterexample proves f32 2.0 raw width 1,073,741,824 returns `abcdef` instead of INT64 2 result `..`; root verified `f32-string-truncate-display-counterexample-20260924/SHA256SUMS` (`0ca86a74...`). The independently reviewed `string-truncate-display` repair `5075edb6`/tree `eb85c1d` rejects f32 width after existing null-input precedence but before raw width/substring/allocation/output mutation. Public O0/O2 and native controls preserve INT64 width2 and raw DOUBLE word2 result `..`; supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess 2/2 and native/AOT/JIT sanitizer gates pass. Root verified `f32-string-truncate-display-20260924/SHA256SUMS` (`a1ca5fc6...`). The next source-order `string-index-of` start counterexample proves canonical f32 payload word2 aliases integer start2 and changes the returned match; root verified `f32-string-index-of-counterexample-20260924/SHA256SUMS` (`bab7ec36...`). The independently reviewed `string-index-of` repair `529c3535`/tree `9d8602f` rejects f32 start after existing haystack/needle invalid-input precedence but before raw index/search/output mutation. O0/O2 public/native controls preserve INT64 starts0/2 and raw DOUBLE word2; supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess 2/2 and native/AOT/JIT sanitizer gates pass. Root verified `f32-string-index-of-20260924/SHA256SUMS` (`b236ad08...`). Bounded direct-read inventory now finds one shared string-pad helper, two remaining direct raw numeric reads and four exposed argument positions in `system_builtins.c`; it is not a whole-program closure claim. The next `string-pad-left/right` width counterexample proves f32 3.0 becomes raw width 1,077,936,128 and clamps to a million-character result rather than INT64 width3 result `007`; root verified `f32-string-pad-width-counterexample-20260924/SHA256SUMS` (`5142be00...`). The independently reviewed shared `string-pad-left/right` width repair `795ae8bd`/tree `34f67f1` rejects f32 width after existing input precedence but before clamp/codepoint/allocated result. O0/O2 public/native controls preserve INT64/raw DOUBLE width3 results `007`/`700`; supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess 2/2 and native/AOT/JIT sanitizer gates pass. Root verified `f32-string-pad-width-20260924/SHA256SUMS` (`8f8dca65...`). Bounded direct-read inventory in `system_builtins.c` now has one unguarded shared codepoint read exposed by two public wrappers; it is not whole-program closure. The next O0/O2 counterexample proves f32 codepoint48.0 reads raw 0x42400000 and silently pads spaces rather than the INT64 codepoint48 `0` result; root verified `f32-string-pad-codepoint-counterexample-20260924/SHA256SUMS` (`f3bf924f...`). The independently reviewed shared string-pad codepoint repair `5946fd9d`/tree `e8770eb` rejects f32 only when padding is required, after input/width precedence and before raw codepoint/fallback/allocation. Public/native O0/O2 controls preserve INT64/raw DOUBLE codepoint48 `007`/`700`; supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess 2/2 and native/AOT/JIT sanitizer gates pass. Root verified `f32-string-pad-codepoint-20260924/SHA256SUMS` (`f65bca77...`). The sealed bounded direct-read inventory in `system_builtins.c` is not closed: file-lock and file-unlock each still read one unguarded descriptor payload; all other classified direct tagged numeric reads in this translation unit are guard-dominated or non-exposed. This is not a whole-program proof. The independently reviewed `file-lock` descriptor repair `af6dbe56`/tree `3cbf650` rejects f32 before the raw fd/fcntl/output, while INT64 and historical raw DOUBLE controls preserve Linux advisory-lock behavior. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess 2/2 and native/AOT/JIT sanitizer gates pass; root verified `f32-file-lock-20260924/SHA256SUMS` (`fc6bdd44...`) and its real-lock before-state seal (`c06e28e5...`). The bounded direct-read inventory now has one unguarded resource read in this translation unit: file-unlock descriptor, one public position. A separate real parent/child advisory-lock O0/O2 counterexample proves f32 alias unlocks the live lock and permits child acquisition; root verified `f32-file-unlock-counterexample-20260924/SHA256SUMS` (`8268524f...`). The independently reviewed `file-unlock` descriptor repair `c27f85eb`/tree `a34b595` rejects f32 before raw fd/fcntl/output, preserving a real held lock on canonical and malformed failure; same-handle INT64 unlock then releases it. Supported f31/LLVM21 focused 5/5, full f32 label 53/53, O0/O2 system 23/23, signal/subprocess 2/2 and native/AOT/JIT sanitizer gates pass; root verified `f32-file-unlock-20260924/SHA256SUMS` (`1af667f1...`). The sealed bounded direct tagged numeric payload inventory is now closed for audited integer/resource positions in `lib/core/system_builtins.c`. It does not prove whole-program, VM, persistence, AD, accelerator or full-F32 closure; format-relative and ISO-8601 quantities remain separately documented. A sealed read-only contract audit on clean `c27f85eb` finds the bounded system source closure insufficient for full F32 acceptance: public source-level `float32?` is missing; native/AOT and VM `type-of` disagree; VM hash-key operations reject F32; the exhaustive successor-era classifier/dispatch audit, full admitted-operation parity table, exact-bit closure/continuation/exception/VM egress witnesses, flat allocation-count and prior-runtime symbol-absence measurements, two fresh deterministic AOT builds and consolidated supported-host gate remain pending. Root verified `f32-contract-gap-audit-c27f85eb-20260924/SHA256SUMS` (`f3413eef...`). Contract deferrals for positive persistence/AD/accelerators remain deferrals, not gaps. The F32 head is a clean partial baseline, not an accepted F32 side for the TR3-guard union. Full upstream acceptance, F32/guard runtime union and transformer runtime-pin adoption remain pending. No positive f32 persistence or full F32 claim | active |
| TR3-METRICS | [Public trainer metrics successor design](TR3_PUBLIC_METRICS_PROPOSAL.md) | E3, TR3-F32, TR3 lease | Accepted design for one source-private metrics authority, exact f32-bit/i64 result schemas, measured linear process-lifetime retention and E3-owned selected-bit projection after successful evaluation; true-f32 `metrics-ref` across all three schemas (`step`, `train`, `evaluation`) is now admitted to required CI through [PR #303](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/303) (`6f9387a3`, [27/27 required CI `47404677461`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47404677461)) | complete |
| TR3 | [Trainer state machine and exact resume](TR3_P1_FIXED_SET.md) | M3, L2, O2, D2, C2, E3, SHARED-R2, TR3-F32 | #116 [private objective bridge candidate](TR3B_OBJECTIVE_BRIDGE.md) is preserved from exact source `071abb72` with independent approval and a passing supported Ubuntu 22.04/LLVM 21.1.8 focused gate. The bounded P1 slots69/70 fixed-set leaf preserves the accepted E3 prefix and public surface with exact zero-allocation/count/retention evidence and independent review. [#119 private O2 update-and-clear candidate](TR3_O_OPTIMIZER_TRANSACTION_PROPOSAL.md) is preserved from exact implementation source `783dc576` with local atomicity, numerical, lifetime and CI-registration evidence; independent review approved the exact `2006cde` B/O integration. The accepted [TR3-C live restore contract](TR3_C_LIVE_STATE_CONTRACT.md) now has bounded checked-I2 cleanup and feature-local private D2 restore leaf seams with focused sanitizer, symbol-isolation, strict-AOT, lifecycle, and independent-review evidence. The independently reviewed [source-grounded joint composer plan](TR3_C_JOINT_RESTORE_IMPLEMENTATION_PLAN.md) maps exact C2/D2/I2/O2 APIs, ownership transfers and commit/abort order. The independently reviewed 22-slot lease successor now owns epoch-start/RNG/T/U/E and narrow restore enter/recheck/abort/commit-controls/finish transitions. Exact production-OFF de0b249 supported O0 and O2 allocation-failure matrices each pass 1,280 cases/65,235 checks with byte-identical case statuses after the rooted D2 u64-limit repair; O2 compiled under the pinned 1,200-second bound in 1,105.48 seconds, 5,483,212 KiB peak RSS and zero process swaps. Sealed O0/O2 evidence is `tr3-c-lease-o0-full-8b102ed-20260924T071200Z`/`tr3-c-lease-o2-full-a190ca4-20260924T040000Z`. Reviewed lease/D2 source is integrated at `8f64aad`. The independently reviewed partition-2 private bindings are integrated at `b428da3`: fixed hidden I2/O2 source ABI adapters, exact O2-plan-as-I2-authority, and assignment-only transfer of all 28 O2 stage wrappers. After repairing sealed-tail transitive fallibility, focused source contracts, 340-check Clang/GCC and sanitizer/symbol-isolation gates, nine source-ledger runtime checks, and strict exact-81298 package compilation passed; sealed evidence is `tr3-c-restore-bindings-5a0b9e6-20260924T143000Z` (`SHA256SUMS` `cf5e86a4...`). The independently reviewed private partition-3 composer `dff93fb` is source-staged in the integration branch at `530f470`: it stages the accepted C2 borrow into 14 parameter and 28 moment owners, ends active P1 tensor access before C2 borrow shutdown, prepares D2/O2/I2 in fixed order, authenticates the exact native O2 plan through the 22-slot lease, and uses a checked assignment-only irreversible tail. Its sealed `tr3-c-joint-composer-dff93fb-20260924T050500Z` evidence (`SHA256SUMS` `9b340e91...`) records 34 focused source tests, the Clang/GCC/sanitizer binding gate, and exact-81298 O0 aggregate compilation (94.84 seconds, 4,652,876 KiB peak RSS, zero swaps). The independently reviewed authentic joint-restore repair `a8c6dd0` authenticates the full 15-path tied P1 projection, stages its 14 primaries, normalizes C2 expanded cursor fields 3/4 to lease-owned bytevectors, and compares canonical X1 bytes with the accepted D2 comparator. Root integrated the exact four source/test blobs at `5b3a31b`, tree `5788e8b`, and reran the genuine supported f31/81298 strict-AOT gate on that clean combined tree: 67 checks, all 42 tensor bytes and controls match after restore, injected last-recoverable O2-check abort preserves the receiver, and same-owner retry succeeds. Compilation took 95.06 seconds and 4,800,592 KiB peak RSS with zero swaps; runtime took 0.29 seconds and 79,444 KiB peak RSS with zero swaps. Sealed root evidence is `tr3-c-joint-root-5b3a31b-20260924` (`SHA256SUMS` `b6805ffa...`). The bounded actual-transaction O0 failure-cut gate at isolated test-only `b8a1372` passed 1,905 arena cut cases/76,200 checks with receiver/source byte preservation and same-owner retry, then stopped at the first genuine counterexample: arena-string allocation denial at cross-validation ordinal 1,905 caused runtime SIGSEGV before recovery. Sealed evidence is `tr3-c-joint-alloc-o0-b8a1372-20260924T110000Z` (`SHA256SUMS` `31367be7...`). Read-only attribution on both exact production-OFF `de0b249` and final runtime `81298` found a shared upstream AOT string-copy null-allocation bug: `eshkol_utf8_substring` returns null, while `StringIOCodegen::substringImpl` packs it without the existing constructor-allocation check, then a null-minus-eight header read faults. The required O2 config deep copy is correct; transformer source remains unchanged. Sealed diagnosis is `tr3-c-joint-alloc-1905-attribution-20260924T113500Z` (`SHA256SUMS` `ba1f0e1f...`). The independently reviewed isolated upstream repair `b28f43f`/tree `cdf5735` adds the existing constructor-allocation guard before pointer packing; five strict-AOT/emergency/IR tests pass (`eshkol-string-allocation-guard-b28f43f-20260924T122500Z`, seal `ff49d51b...`). A production-OFF guarded runner passed ordinal 1905 with 40 preservation/ownership/retry checks (`tr3-c-joint-ordinal1905-c8c4ce2-b28f43f-20260924T121500Z`, seal `a1134ebf...`), then passed arena cuts 1906–2198 (293 cases/11,720 checks) before stopping at a new genuine arena-header denial/SIGSEGV at ordinal 2199 (`tr3-c-joint-arena-resume1906-c8c4ce2-b28f43f-20260924T122000Z`, seal `e63ba80d...`). The guarded runtime and transformer test-only manifest repin remain isolated; root verified all seals. Ordinal 2199 was attributed to upstream `string->utf8` packing a null denied allocation before a length store/copy. Independently reviewed Eshkol guard `71cbd69a`/tree `f64e00d` inserts the existing constructor-allocation check, passes seven focused f31/LLVM21 strict-AOT/IR tests, and leaves production archive bytes unchanged (`eshkol-string-utf8-allocation-guard-71cbd69-20260924T132000Z`, seal `67bb53b5...`). Isolated transformer test-only repin `da5f139` passed ordinal 2199 with 40 preservation/ownership/retry checks (`tr3-c-joint-ordinal2199-da5f139-71cbd69-20260924T133000Z`, seal `a4141912...`), then stopped at the next arena-header denial/SIGSEGV at ordinal 2200 (`tr3-c-joint-arena-resume2200-da5f139-71cbd69-20260924T133500Z`, seal `4493141d...`). Root verified the source and ordinal-2199 evidence seals. Distinct upstream `utf8->string` null-allocation guard `bce74b4`/tree `0f07e7a` passed seven supported strict-AOT/IR checks; isolated ordinal 2200 then passed 40 checks and cuts 2201–2436 passed 236 cases/9,440 checks (`tr3-c-joint-arena-resume2201-849b156-bce74b4-20260924T142500Z`, seal `64a53990...`). Independently reviewed upstream `make-bytevector` guard `cb8abee`/tree `e29c4c3` passed nine focused checks; isolated ordinal 2437 passed 40 checks and cuts 2438–2474 passed 37 cases/1,480 checks (`tr3-c-joint-arena-resume2438-d07025b-cb8abee-20260924T152500Z`, seal `b2c0f6d9...`). Root verified both source and ordinal/resume seals. Ordinal 2475 was an upstream escaped mutable-capture allocation null-store defect. Independently reviewed closure-capture guard `36b0c2b`/tree `ef1b079` preserves conditional initializer and intervening branch writes while checking the 16-byte capture box before pointer use; supported f31/LLVM21 O0/O2 semantic/emergency/IR gates pass 11/11 (`eshkol-closure-capture-allocation-guard-36b0c2b-20260924T164500Z`, seal `b8528c45...`). Isolated ordinal 2475 passed 40 checks; 2476–2504 passed 29 cases/1,160 checks before the next denied 48-byte arena-closure allocation/SIGSEGV at ordinal 2505 (`tr3-c-joint-arena-resume2476-d39f33d-36b0c2b-20260924T170500Z`, seal `fc8c9e34...`). Root verified source/ordinal/resume seals. Ordinal 2505 was a capturing-lambda closure allocation followed by an offset-eight env read through null. Independently reviewed upstream guard `b6ff508`/tree `9072c74` covers capturing and zero-capture constructors before pointer use; supported f31/LLVM21 O0/O2 emergency/IR gates pass 13/13 (`eshkol-lambda-closure-allocation-guard-b6ff508-20260924T180000Z`, seal `38f6e1ed...`). Isolated ordinal 2505 passed 40 checks and cuts 2506–2742 passed 237 cases/9,480 checks before the next denied 32-byte arena-string allocation/SIGSEGV at ordinal 2743 (`tr3-c-joint-arena-resume2506-1bdef05-b6ff508-20260924T182000Z`, seal `ac424ec5...`). Root verified source/ordinal/resume seals. Ordinal 2743 was upstream `codegenSymbolToString` packing a denied arena-string allocation. Independently reviewed one-line guard `bba111d`/tree `6a018de` passes supported f31/LLVM21 O0/O2 emergency/IR 15/15; isolated ordinal 2743 passes 40 checks (`tr3-c-joint-ordinal2743-c6fb42a-bba111d-20260924T194500Z`, seal `dead5ebd...`). The next exact cut 2744 immediately denies a length-64/request-80 arena-string allocation and faults (`tr3-c-joint-arena-resume2744-c6fb42a-bba111d-20260924T200000Z`, seal `aeae37f1...`). Root verified source/ordinal/resume seals. The independently reviewed upstream `number->string` null-allocation guard `65db8d6`/tree `7e4f5b4` passes supported f31 O0/O2 emergency/IR 17/17; isolated ordinal 2744 passes 40 checks. Next cut 2745 denied a length-24/request-40 arena string. The independently reviewed upstream `string-append` guard `9e52e1a`/tree `926da9f` checks allocation before GEP/memcpy; supported f31 O0/O2 semantic/emergency/IR 19/19 and isolated ordinal 2745 passes 40 checks. Cuts 2746–3331 pass 586 cases/23,440 checks; exact cut 3332 denies a length-65/request-80 arena string and faults. Root verified `eshkol-string-append-allocation-guard-9e52e1a-20260924T230000Z/SHA256SUMS` and `tr3-c-joint-arena-resume2746-d5ad553-9e52e1a-20260924T235000Z/SHA256SUMS`; the independently reviewed upstream `make-string` guard `ae214210`/tree `5534420` checks allocation before memset/pack. Supported f31 O0/O2 runtime, IR mutant and checked-promotion 34/34 pass; isolated ordinal 3332 passes 40 checks. Cuts 3333–3398 pass 66 cases/2,640 checks; exact cut 3399 denies an arena-header request320/object312 and faults during cross-validation. Root verified `eshkol-make-string-allocation-guard-ae214210-20260925T010000Z/SHA256SUMS`, `tr3-c-joint-alloc-3332-ae214210-20260925T013000Z/SHA256SUMS`, and `tr3-c-joint-alloc-resume3333-ae214210-20260925T014000Z/SHA256SUMS`; the independently reviewed upstream `bytevector-copy` guard `d9e6908`/tree `3c8e7d0` checks allocation before copying/packing. Supported f31 O0/O2 runtime, IR mutant and checked-promotion 36/36 pass; isolated ordinal 3399 passes 40 checks. Cuts 3400–3412 pass 13 cases/520 checks; exact cut 3413 denies an arena-vector capacity-8/request-144 allocation and faults during cross-validation. Root verified `eshkol-bytevector-copy-allocation-guard-d9e6908-20260925T023000Z/SHA256SUMS`, `tr3-c-joint-alloc-3399-d9e6908-20260925T030000Z/SHA256SUMS`, and `tr3-c-joint-alloc-resume3400-d9e6908-20260925T031500Z/SHA256SUMS`; the independently reviewed upstream Scheme-vector `vector-copy` guard `29b9b0a`/tree `6bbddf3` checks allocation before length store, copy and packing. Supported f31 O0/O2 denial/retry and IR mutant gates plus checked-promotion 38/38 pass; exact ordinal 3413 passes 40 checks. Cuts 3414–3450 pass 37 cases/1,480 checks and 3451–4437 return authenticated `END`; the repeated arena census is exactly 3,451 allocation sites and ends at the irreversible tail. Root verified `eshkol-vector-copy-allocation-guard-29b9b0a-20260925T043000Z/SHA256SUMS`, `tr3-c-joint-alloc-3413-29b9b0a-20260925T050000Z/SHA256SUMS`, and `tr3-c-joint-alloc-resume3414-29b9b0a-20260925T051500Z/SHA256SUMS`. The distinct O0 `f32` class is now fully enumerated on the same exact pins: 282 authenticated recoverable cuts at ordinals 0–281, first authenticated `END` at 282, 283 cases/11,308 checks, zero process failures, receiver/source preservation and same-authority retry. Root verified `tr3-c-joint-f32-complete-29b9b0a-1aa6b08-20260924T141000Z/SHA256SUMS` (`a3d65060...`); no code repair was needed. O0 `i2` is also complete on the exact pins: 86 authenticated recoverable cuts at ordinals 0–85, first `END` at 86, 87 cases/3,468 checks, zero process failures, exact receiver/source byte and ownership preservation, and same-authority retry. Root verified `tr3-c-joint-i2-complete-29b9b0a-1aa6b08-20260924T143200Z/SHA256SUMS` (`0598c327...`); no repair was needed. The final O0 `o2` class is complete too: ordinal 0 has an authenticated typed `internal` allocation failure with exact receiver/source preservation and same-authority retry; ordinal 1 is first `END`, 2 cases/68 checks/zero failures. Root verified `tr3-c-joint-o2-complete-29b9b0a-1aa6b08-20260924T144800Z/SHA256SUMS` (`a9e5cd39...`). All four O0 classes are closed on exact isolated pins: arena 3,451 cuts, f32 282, i2 86, o2 1; no root toolchain pin changed. The joint O2 optimized allocation matrix also closes on the same isolated guarded runtime/source pins: independently reviewed test-only selector `875f16c`/tree `68da887` defaults to unchanged O0 and chooses supported O2 with a manifest-pinned 1,200-second compiler bound and exact 1,200-byte diagnostic hash. Supported f31/LLVM21 O2 passed 3,824 cases/152,912 checks with zero process failures: arena 3,451 recoverable cuts then END at 3,451; f32 282 then END at 282; i2 86 then END at 86; o2 1 then END at 1. Every recoverable cut preserved receiver/source bytes and ownership and passed same-authority retry. The optimized compile took 18:57.39 and peaked at 6,743,552 KiB RSS with zero swaps. Root verified `tr3-c-joint-o2-full-875f16c-20260924T150000Z/SHA256SUMS` (`43c76e3f...`). The test selector and upstream guarded runtime remain isolated; root runtime pin is unchanged. The bounded [private snapshot-to-checkpoint publication seam](TR3_C_SNAPSHOT_SAVE.md) composes an exact C2 owner, uses accepted C2 SAVE, and releases that owner on success and writer failure; its focused supported gate passes deterministic bytes and malformed/precommit/postcommit cleanup cases. The bounded [private checkpoint-to-live restore seam](TR3_C_CHECKPOINT_RESTORE.md) uses accepted capability-gated C2 LOAD and joint restore with exact detached-owner release; focused compiled evidence covers checksum/torn/malformed files, forged K2 report, X1 receiver mismatch, and all 42 restored tensor/control images. The [private trainer load-state result-cell entry](TR3_C_PRIVATE_LOAD_ENTRY.md) now delegates to the accepted joint transaction and proves malformed/busy/rollback and exact-image behavior under a supported strict-O0 gate; public trainer wiring still requires a public trainer constructor and package identity. Public trainer, exact resume and #121 final acceptance remain pending. The [bounded I2 restore candidate](TR3_I2_RESTORE_INTEGRATION.md) selectively replays accepted `154d9c3` while preserving the shared provider; its exact-union supported native gate and independent integration review passed at `b3e8464`; broader runtime/package and trainer acceptance remain pending. The independently reviewed [development reference](TR3_REFERENCE_INTEGRATION.md) from `cc474900` is preserved exactly: 33 trajectory points, 14 parameters, 28 moments, weighted held-out and D2 cursor/EOS cases, with strict checksum/type validation; this supplies no native training or resume proof. The bounded TR3-B/O prerequisite union is merged through PR #124 at `f74fede` after supported CI `35925066612` and exact-tree evidence reuse. The [bounded native O2 restore integration](TR3_O2_RESTORE_INTEGRATION.md) at `2aeefad` passed independent review and supported O2/I2/G3/C2 coexistence checks; it preserves linear terminal-control retention and adds no joint trainer transaction. Shared D2 boundary repair `63756bd` preserves same-aggregate invalid-argument errors and admitted typed allocation failures; its supported compiled public gate passed 24 checks. The independently reviewed scoped lease failure runner at `7c83038` passed both canonical O0/O2 matrices on production-OFF de0b249: each 1,145 cases/54,921 checks, identical case status, authenticated evidence; O2 admitted only the exact pinned LLVM vectorization diagnostics. The accepted lease-successor allocation diagnosis requires the width-8 D2 cursor store to reuse the rooted `d2-core-u64-space`; after review its affected-gate union must include E3 because the active E3 run remains pinned to the preceding exact tree and is not repinned in flight. The installed public `transformer.trainer` package (`tr3-public-installed`: joint restore, one-batch overfit, held-out improvement, fresh-process resume, `trainer-evaluate!`, and true-f32 `metrics-ref`) is now admitted to required CI through [PR #303](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/303) (`6f9387a3`, [27/27 required CI `47404677461`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47404677461)). The 1,024/8,192 retention-cycle horizons (`test-tr3-retention-cycle.sh` CPU-bound linear P1 shell scan) and wider profiles beyond `N1/T2/V256/D4` remain pending | active |
| CLI3 | Corpus, tokenizer, pretrain, evaluate, generate and inspect CLIs | T2, TR3, G3, X1 | The bounded six-command CLI3-A source from clean `392fac8` is selectively integrated at `62fa411`: tokenizer byte/train-bpe/inspect, corpus build/inspect and checkpoint inspect. Root verified all 21 CLI paths against that candidate and the 1,204 non-CLI base paths against `fc924df`. On the supported immutable Ubuntu 22/Clang 21 image with authenticated runtime `81298`, two fresh network-disabled builds produced 16 byte-identical regular files. The exact 8-global/2-export/83-string/34-source/36-formatter/54-native/157-undefined boundary, 35 public E1B AOT checks, six-command behavior/artifact/grammar/I/O tests, formatter-to-production negative, and genuine condition-5 handler-allocation plus published-shard rollback/static-fallback witness passed; root verified the 83-file evidence manifest. This accepts the bounded CLI3-A source and gate, not the root aggregate CI or full CLI3. The bounded fixed-profile pretrain/evaluate CLI3-B source is independently reviewed at `b035ca5`/tree `22340a4` after merged TR3 fresh-process head `efc2e714`. On the pinned fe9/Clang 21 image, two network-disabled builds of identical production source `7c9ef1b` passed exact source/native/export/undefined/public-string manifests and produced 16 byte-identical files; the final full CLI suite passed artifact/grammar and negative cases, fresh-process checkpoint identity, held-out evaluation, and independent O0/O2 raw-observation binary32 loss replay. The 66-file seal is `cli3b-gate-d30f4b0/SHA256SUMS` (`ec8525fd...`). CLI3-B merged through [PR #160](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/160) as `b247016e`, with exact-head hosted run [36578080741](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/36578080741) green. The test-installed one-byte `generate` successor merged through [PR #168](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/168) as `7c38d386`, and the bounded production CPU f32 successor merged through [PR #169](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/169) as `219014ad`; their exact-head hosted runs [36664638712](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/36664638712) and [36754257816](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/36754257816) passed. The focused CLI3 command gate is registered in required CI. The exact `18693b4` compiled J result and independent review passed production generation and cross-command checks for the fixed CPU f32, byte-tokenizer, context-two one-byte profile; the combined PR #233 exact-head and merged-main CI runs (`43952346894`, `43965845021`) passed the required CLI3 commands gate. The merged-main binary artifact `14278541470` passed independent outer/inner checksum, source-identity and fixed-profile fresh-container walkthrough checks (byte tokenizer, six-byte corpus, one update, greedy/categorical one-byte generation). PR #243 merged the fixed-profile four-update continuation on `417918d0`/tree `4478b10e` after [exact-head run 45702533296](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45702533296) passed 26 required jobs; [merged-main run 45717837006](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45717837006) reused exact-tree evidence. The downloaded binary repeated the continuation witness in a fresh network-disabled Ubuntu 22.04 container. [PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304) (`27eab184`) added resumed (`1+1`) vs uninterrupted (`2`) cross-command parity to required `cli3-commands` CI; [PR #308](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/308) (`16c7d622`) and [PR #311](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/311) (`26ac468b`, [28/28 required CI `47560392552`](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47560392552)) added and admitted to required CI the public Eshkol-native `eshkol-transformer-p2g2` executable (`checkpoint-save-p2g2` + `generate-p2g2` with `--model-seed` / `--checkpoint`, multi-token `1..2` + EOS, `positive=22 negative=48` across normal/repeat/ASan+UBSan+LSan). General CLI3 resume beyond fixed-profile `--max-updates 1..4` and wider profiles beyond `C=2`/`C=4` remain open | active |

The current-main CLI3-B test fixture now checks canonical C2 bytes after four
uninterrupted updates against fresh-process `1+3` and `1+1+1+1` resumes. It
checks invocation-delta JSON and documented C2 header token/update/epoch
counters at each checkpoint while retaining the existing two-update and
malformed/mismatch cases. Candidate `63aec93d` passed a fresh pinned,
network-disabled Ubuntu 22.04/LLVM 21 build and the focused CLI3-B executable
gate (`cli3b-exact-63aec93d-20261125-fresh/SHA256SUMS`). This remains a
fixed-profile continuation witness; hosted integration remains pending.

The [fixed CPU CLI3 runtime baseline](CLI3_FIXED_RUNTIME_BASELINE.md) replays
the verified #255 artifact in five fresh-output trial pairs. It records
process latency and peak RSS for four-update pretrain and three-update resume,
with separate receipts for exact checkpoint equality and generated files.

The [D1 corpus validate command slice](CLI3_CORPUS_VALIDATE.md) is staged from
`93ea6258` on this current-main source union. It adds a standalone Eshkol-native
`corpus validate` executable and a retained-evidence gate with source,
toolchain, and checkout pins. The [installed-dispatch source audit](CLI3_CORPUS_INSTALLED_DISPATCH_BLOCKER.md)
identified the former public D1 package and command-contract blocker. A
[source-only public D1 link and dispatch candidate](CLI3_PUBLIC_D1_LINK_CONTRACT.md)
stages the validator, six read-only summary accessors, and one shared public
command handler for the installed app. The installed entry intercepts only
`corpus validate`; the required production-generate gate now checks its
command contract and the existing commands. Exact-tree compiled package,
installed runtime, and hosted gates remain pending. Source-only tests cover
evidence-path and dirty checkout rejection. The exact composed head has not
passed the compiled D1 and command gate; this does not establish full CLI3
acceptance. The required CLI3 suite's
production-generate and cross-command gates now retain evidence in separate
directories so their identically named output files cannot overwrite each other.
The single-build CI candidate passes the production gate's fresh executable to
the cross-command gate and checks its SHA-256 before and after the command
witness. The standalone cross-command entry still builds fresh. The supported
reuse-path cross-command test passed in 9.670 seconds with the verified retained
CLI3 binary. The artifact packager now requires matching production and
cross-command binary receipts before publication. Hosted timing remains pending.
Draft PR #202's first hosted run `38256561519` stopped at Q0 Python isolation
because the D1 facade staging helper was under `scripts/`. The unchanged
development-only helper now resides under `tests/cli3/`, with its build and
source-test references updated. Focused Q0/CLI3 source tests and CI topology
pass; the revised exact-head hosted and compiled gates remain pending.
The next hosted run `38259465352` passed Q0 topology but its CLI3 command job
stopped before installed runtime: the pinned Eshkol runner does not emit a
depfile for executable output. The source-only repair obtains each app or
standalone command import graph from an object-mode compile before producing
its executable. Exact-head hosted and compiled validation remain pending.
The audited-object experiment on the pinned Ubuntu 22.04/LLVM 21 toolchain
failed to resolve seven runtime references when linking the production CLI3
archive. Repeating the runtime archive linked and passed the fixed-profile
resume gate but omitted 609 dynamic exports present in the source-mode link.
The production build retains the audited depfile and source-mode executable link.
Run `38270239683` at `d17e1961` passed topology and built the source-composed
CLI3 package, then its command job failed after the build without identifying
the failing assertion: the production-generate driver retained redirected
output only on the runner. A bounded diagnostic follow-up reports each phase,
the failing status, and at most 4096 bytes from each current stdout/stderr
evidence file. It changes no command or oracle; a fresh exact-head hosted run
must identify the failure before a behavior repair can be reviewed.
That run identified the `six-command-suite` formatter-private link as the
failure, after the installed D1 validator, pretrain, generation oracles, and
negative cases passed. The formatter fixture still built the older two-export
archive and imported the full D1/D2 facade while linking the current app.
Its source-only repair keeps the same private formatter assertions, admits
exactly the installed read-only D1 public exports in that fixture archive,
and stages the same checked D1 projection for its app compile. The subsequent
hosted result is recorded below.
Run `38294256092` at `f44cec54` passed the CLI3 command suite, including the
formatter fixture. Its separate model-composition job then rejected a changed
SHA-256 of `scripts/build-e1b-consumer.sh`, whose bytes are pinned by M3's
predecessor-source contract. A bounded follow-up restores that builder byte
for byte and links the unchanged two-export formatter archive to a test-only
dispatch entry. The installed app and its D1 command are already exercised
before this private formatter fixture; the same formatter assertions and
`--version` oracle remain. Exact-head hosted validation is pending.

The isolated CLI3 cross-command test script `scripts/test-cli3-cross-command-chain.sh`
is prepared for a fresh production-root build. It creates one byte tokenizer,
training and held-out D1 corpora, and a new fixed-profile C2 checkpoint, then
inspects, evaluates, and generates from that same checkpoint in separate
processes. It checks exact X1/T1/C2 identities, unchanged checkpoint bytes,
fixed-profile and cross-config rejection, and corrupt-checkpoint diagnostics.
The test is registered after the production generate gate in the required
CLI3 CI suite. The accepted J result (`/home/gabe/.codex/evidence/eshkol-transformer/cli3-union-j-result-independent-review-20261012-a/VERDICT.md`)
validates both compiled gates on exact source `18693b4` (tree `3a7f76e5`)
for the fixed CPU f32, byte-tokenizer, context-two one-byte profile. It does
not validate this current-main union or establish full CLI3 acceptance.

The first exact `a43d1f3` CLI3 union gate compiled the bootstrap package but
stopped while checking native depfiles: the CLI3 path policy rejected an
authentic pinned Eshkol header outside the repository before the existing
runtime-source normalization could admit it. An isolated source-only policy
repair admits dependencies under that exact authenticated runtime root while
preserving traversal and symlink rejection for each root. Focused policy tests
and the compiled J production-generate/cross-command gates pass on repaired
source `18693b4`; composed-head compiled and hosted exact-head checks remain open.

The test-only CLI3/G3-G checkpoint-to-generation prerequisite has passed its
exact fe9/f31 supported linked/runtime gate at `ab479f5`/tree `1102384`.
Its single registry composes the accepted CLI3/TR3 C2 root with the public
G3-G C2 P1/G1 suffix. A fresh CLI3 pretrain checkpoint is capability-gated
through public C2 LOAD and TR3 restore into the exact M3T model; authentic
T1 input then drives public G3 output owners. A public M3 logits argmax is the
one-byte greedy oracle. Normal and repeat public runtime, CLI3 tokenizer,
corpus, and one-update pretrain passed; all 40 files in
`/home/gabe/cli3-generate-prerequisite-mainc963-fe9-ab479f5-evidence/SHA256SUMS-RUN`
are sealed by SHA-256 `908cd34b94aaea6990fe0f336315d225eb7fe95513bf1cd15b822d8d22b063d2`.

The isolated command successor passed its exact fe9/f31 supported gate at
`b6f2c6d`/tree `203297f4`. Its test-installed `generate` dispatcher accepts
one raw prompt byte, explicit greedy or seeded categorical policy, and emits
one generated byte as hex JSON. Both modes matched the public oracle and
repeated byte-identically. Malformed prompt, sampling, seed, corrupt/torn and
wrong-kind C2 cases passed, as did the predecessor six-command compatibility
suite, including the formatter package rebuild. The successor retains the
reviewed 147-export/153-public-string test aggregate; the canonical CLI3
formatter manifest now includes eight accepted, localized TR3 M3 wrapper
strings (139 strings, two CLI3 exports, eight defined globals). All 63 files
in `/home/gabe/cli3-generate-command-mainc963-fe9-b6f2c6d-evidence/SHA256SUMS-RUN`
are sealed by SHA-256 `3989f5bef0774a5b1131b3a3cc0554dcb7562c59ee5fc24def6ceaea109dce8a`.

This test-installed acceptance is limited to the fixed CPU f32 diagnostic
profile and one-byte prompt/output. The production successor and its linked
gate are recorded below; broader G3 generation, E3 coexistence beyond this
bounded aggregate, and hosted exact-head CI remain separate gates.
PR #168's checksum-only repair passed all 23 hosted checks at `e3e16eb` and
merged as `7c38d386`. The test-installed scope above is unchanged.

The production CLI3 one-byte successor at `b0c7f3d`/tree `f32c7465` passed
its pinned fe9/f31 Clang 21 build and runtime gate. Compiler-selected
manifests match 85 Eshkol sources, 99 native sources, two exports, 139 public
strings, and 177 undefined symbols; the CLI retains eight defined globals.
Greedy `c5` and categorical `80` match the independent public oracle and
repeat byte-identically. Malformed input/checkpoint cases, unchanged C2
checkpoint bytes, and the preceding six-command CLI suite pass. The 59-file
evidence seal is
`/home/gabe/cli3-production-generate-main7c38-fe9-b0c7f3d-evidence/SHA256SUMS-RUN`
(`5b34561eaeebd67ed4f677a692327888b61ae8cc562316bd2d637c7d694786fc`),
independently reviewed. This supports only the fixed CPU f32, one-byte
diagnostic profile. The isolated candidate was pending hosted CI at that
handoff; its fixed-profile successor is now merged through PR #233 with
exact-head and merged-main CI runs `43952346894` and `43965845021` passing.
EOS, multi-token generation, GPU, and general profiles remain open.

The [fixed-profile CLI3 binary artifact record](CLI3_FIXED_BINARY_ARTIFACT.md)
preserves the original PR #233 gate: it packaged the exact executable exercised
by the production command gate, recorded source/toolchain/package identity, and
performed a fresh-location version/tokenizer smoke before supported CI upload.
Focused source/CI tests passed locally. The merged-main run `43965845021` uploaded artifact `14278541470`;
independent download verified its outer and 24 inner hashes, tested-binary
receipt, source identity and fixed-profile fresh-container walkthrough. This
historical artifact supplied no trained SAN, EOS, continuation, or CPU-v1
admission. PR #243 subsequently admitted the bounded four-update continuation;
broader SAN, EOS, and CPU-v1 admission remain open.

The optional [downloaded CLI3 artifact runner](CLI3_DOWNLOADED_ARTIFACT_RUNNER.md)
checks the exact archive inventory and member types, streams the executable,
and rechecks the extracted hashes before replaying the fixed profile. It
accepts a clean checkout at the exact source tree and verifies the recorded
build commit's tree when that commit exists locally. A
network-disabled Ubuntu 22.04 replay of the DATA4 v2 artifact from run
`45718652932` passed report binding, checkpoint continuation, evaluation, and
one-byte generation. Focused local checks also reject incorrect archive
structure and malformed generation with ambient Python optimization enabled.

The Wave 3 production CLI3 `generate` candidate moves the reviewed fixed
CPU-f32 P1/G1 command into an exact installed CLI3 successor tuple. It retains
the executable's dispatch/fallback ABI (two exports, eight globals), uses the
same T2 tokenizer registry and one E3/G3-T M3 owner, and pins 85 Eshkol and
99 native source rows plus the 139-string and 177-undefined boundaries. A
focused host contract suite checks the exact tuple, near-match rejection,
single native owner and trainer-release ordering. The supported linked gate
and independent evidence review passed as recorded above. This candidate
adds no EOS control, multi-token continuation, general profile, GPU or new
resume behavior.

The bounded [TR3 one-batch overfit](TR3_ONE_BATCH_OVERFIT.md) and
[disjoint held-out improvement](TR3_HELDOUT_IMPROVEMENT.md) witnesses are
accepted locally at `328f049`/tree `55f84c0` against merged main `a51ab96`.
Eight accepted M3 public entries route through the installed trainer lease
gates in the same registry. Independent source/tests and post-exit evidence
reviews approved the exact head. Its pinned fe9 linked gate exited zero with
exact 66-source/33-native package manifests, all twelve fresh-process
resume cases at accumulation 1/2/3, and genuine public CPU-f32 training:
one-batch loss fell from 5.57905149 to 2.21726823e-05 after 32 updates,
with changed and restorable public forward state; disjoint held-out loss fell
from 5.54273176 to 4.08261538 after 32 updates, preserving D2 cursors and
prior metrics. The 293-file post-exit seal is
`tr3-overfit-heldout-main-a51-328f-20260929/FINAL_SHA256SUMS` (SHA256
`f9989dd27a87a10dee4779255842755b367383ada6bf27b1d28d11dd758bc9d2`).
Hosted integration and broader stochastic/general-profile TR3 acceptance
remain open.

The [E3 single-invocation horizon leaf](e3/E3_SINGLE_INVOCATION_HORIZON.md)
adds a generated genuine D1/D2 1,024/8,192-batch public-caller test with a
last-batch shard-read failure and same-authority retry. Independent source/tests
and evidence reviews approved the exact `b4baeb6`/tree `fa848ea` fe9/f31
supported gate: package, closure, executable, and poisoned 1,024/8,192 runtime
passed. The 8,192 process completed in 3,004.26 seconds/160,948 KiB, with the
expected late traversal fault, full 8,192-batch/16,384-token retry, exact
mask-weight bits, positive loss, and root-arena failure/retry deltas of
8,976/7,408 bytes. The 1,024 process passed in 388.47 seconds/160,792 KiB.
All 98 files verify under
`e3-horizon-b4baeb6-fe9-f31-20260929-prepared/SHA256SUMS-RUN` (SHA-256
`59268e06...`). Earlier 8,192 timeouts on the large-first-shard fixture remain
historical, not passes. The 3,600-second bound and 512 MiB RSS ceiling remain.
It does not close the other E3 §9 retention, mode, gradient, and sanitizer
obligations.

The [E3 in-call mode and graph observation contract](e3/E3_MODE_GRAPH_OBSERVATION_CONTRACT.md)
now has a bounded [source candidate](e3/E3_MODE_GRAPH_SOURCE_CANDIDATE.md).
Its P1-owned test variant reads all 17 modes through the authentic E3 token;
the noninstalled E3 tuple observes real M3 capture, enrollment, release and
live graph records during a call. The accepted `d2b47a8`/tree `539a09ce`
fe9/f31 gate passed canonical and six closed mode/graph packages, 175 normal
and 223 sanitizer imports, byte-identical fresh builds, compiled normal,
repeat, poisoned and sanitizer cases with absent/present gradients, and real
missed-child and graph-create mutant rejection at the in-call assertions.
Enter-write-only exited 134 before success. Its 405-file supported seal is
`e3-mode-graph-d2b47a8-fe9-f31-20261003-prepared-i/SHA256SUMS-RUN`
(`60dfa849257d0cf1b5160aa0ac3ea2407e29fce8ef3b664a57f3a62ad5d9ec16`).
The shell's expected abort diagnostic appears in Docker stderr; ordinary
compiled case stderr is empty. The separately scoped `3db0f94`/tree
`cab4d7ec` candidate on main `90f3c420` passed its own full fe9/f31 gate:
canonical and six closed packages, exact 175 normal and 223 sanitizer imports,
byte-identical fresh objects and runtimes, and 12 compiled absent/present
gradient cases across normal A/B, poisoned, sanitizer, missed-child and
graph-create variants. The actual 17-mode observer and M3 graph event counts
survived success, later D2 failure and same-authority retry; both compiled
mutants died at their specific in-call assertions, and enter-write-only exited
134 before success. All 405 files verify under
`e3-mode-graph-scoped-3db0f94-fe9-f31-20261003-prepared-j/SHA256SUMS-RUN`
(`b6550c62aa9e1c39e426a5e5819383710692f58fba88b3666d226734f6870a10`).
The expected abort diagnostic appears in Docker stderr; ordinary/sanitized
compile and runtime stderr is empty. Its current-main `5520dfe` union changes
only unrelated G3 RNG code/tests and documentation outside the seven package
source/native closures and depfiles; hosted CI and merge remain pending.
The supported mode/graph gate did not include retention or numerical test
candidates. A scoped source integration adds the separate complete-call
retention tuple and strict 1,024/8,192-call normal A/B, poison A/B and
sanitizer runner with gradients absent/present. The frozen `091461f2` prepared
retention J gate was not run. The supported retention attempt on frozen
`d9328ce` built its packages but stopped at the first strict-AOT executable:
under `--no-stdlib`, the private `retention_runtime.esk` used unavailable
`length` and `list-ref` functions. This isolated successor reuses the existing
private runtime's `car`/`cdr` argument traversal while preserving the retention
assertions and full 20-case matrix. Its sanitizer manifests are still
provisional pending fresh actual compiler diagnostics; the earlier retained
readelf DWARF warnings have no clean-stderr or runtime acceptance claim.
Fresh supported retention and affected mode/graph gates on this exact composed
tree remain required. A further [numerical transcript source
candidate](e3/E3_NUMERICAL_TRANSCRIPT.md) composes the authentic three-batch
observer and two accepted compiled mutants onto that combined source, and
adds a third final-loss second-normalization mutant. Its source and static
tests require independent review, then a fresh supported numerical gate.
The changed native frame, metrics provider and shared builder also require
full affected mode/graph and 20-run retention gates on the exact integrated
tree. The prior 75-file numerical seal applies only to `8dafe8cb`; broader
§9 and public-path acceptance remain pending. A separate five-case private
numerical transcript source candidate extends the noninstalled runtime and
strict parser to all five existing authentic D2 layouts, with independent
role/CE/state/final verification and byte equality for identical packed
emissions. Its three compiled mutants remain on packed-single. Local parser
and shell checks do not substitute for independent source/test review or a
fresh supported compiled gate; this extension has no runtime evidence yet.
An isolated all-correct/all-wrong source candidate adds two fixed raw V256
six-byte D1 corpora, authentic packed D2 rows, seed-1729 M3 selection proof,
and a separate two-case private numerical runner. The new versioned manifest
checks exact IDs, physical hashes, cursor identity, row/mask/count and declared
class; the compiled gate is scoped to these two cases across normal A/B,
poison and sanitizer with 21 roles, CE, exact accumulation, six final outputs
and accuracy 1.0/0.0. The existing five-case corpus, schema and transcripts
are unchanged. Independent source review and a supported compiled run are
pending; the local mathematical reference is not compiled E3 evidence.
An isolated test-only wrong-vocabulary-axis candidate adds one numerical-tuple
mutant that reads the existing `[1,2,256]` binary32 logits at `[V,T]` stride 2
instead of `[T,V]` stride 256. The exact all-correct D2 rows include final
padding input `[31,0]`; the corrected two-repeat mathematical audit yields
normal accuracy 5/5 and wrong-stride accuracy 0/5. The candidate's private
compiled runner requires all 63 role records, unchanged logits/CE/reduction
and counters, then rejection at the strict `correct_f32` check with no mutant
transcript publication. A test-only negative classifier now requires canonical
exit 1, empty validator stdout, exact expected diagnostics (with only the
pinned two-line NumPy warning admitted), retained raw traceback/source context,
and absent transcript; timeouts, crashes, extra output and other exceptions
fail closed. The production/default profile and frozen corpora are
unchanged. Independent source review and a supported compiled mutant run are
pending; mathematical reachability alone is not a compiled mutant kill.
The isolated E3 private sanitizer source candidate reuses the reviewed
streaming, reversible ASan IR helper byte-for-byte. Only exact noninstalled
retention, mode/graph and numerical sanitizer tuples select the derived IR;
normal and public/default builds retain the original compile input. The
source-pinned helper and verifier compare the raw and derived IR, retain both
with a receipt, and require generated-object `__asan_report` imports before
native linking. This is address instrumentation of Eshkol IR, not evidence of
Eshkol frontend UBSan coverage. Actual emitted sanitizer imports and the
existing exact test manifests still need a fresh supported diagnostic run and
independent review before any sanitizer or §9 acceptance claim.

The pinned `32484f6` numerical compiler diagnostic stopped before runtime on
the exact sanitizer import delta. Its retained Clang 21 objects replace
`memcpy`, `memmove`, and `memset` imports with the corresponding `__asan_mem*`
interceptors; raw and derived IR retain the LLVM memory intrinsics. Independent
discovery review accepted the attribution, and a bounded manifest correction
adds these three absent names with a real compiler-lowering regression probe.
The 112-file discovery seal is
`e3-streaming-asan-imports-32484f6-fe9-f31-20261004-prepared-b/SHA256SUMS-DISCOVERY`
(`5cfc20c6...`). This is compiler discovery only. Exact source review and a fresh
supported compiled runtime gate remain required; no sanitizer acceptance is
claimed, and the independent upstream foreign-pointer repair remains pending.

A bounded E3 uniform-tie candidate uses a checksummed C1 zero-state
container for the real seed-1729 M3 model before frame binding. Its dedicated
noninstalled tuple retains the ordinary E3 entry and compares all 21 emitted
roles, CE, state, four metrics, counts and saved D2 cursor against a separate
six-zero-byte D1/D2 reference. The `>=` last-tie mutant and five I2 fault/census
hooks are confined to the test build. Checksum, provider, shape and tie
rejection plus an authentic copy-builder preparation allocation failure must
preserve original parameter identities, values and owners before a successful
zero-state retry. The current port carries the file paths through the boxed
private call, checks the first model's initializer successor, and matches the
driver's 34-byte D2 cursor limit. Re-execution of the sealed historical
`1d916ffd` binaries against the corrected Q0 oracle produced matching
normal/repeat, poison and sanitizer comparison reports. All 1,536 logits
were zero per run. The last-tie binary changed accuracy from 1 to 0 with
identical role words and non-correctness outputs. Fresh package and linked
qualification on the current source closure remains pending.

The separate E3 N3 zero-model source candidate on the exact `a64caf9a7`
union uses the registered M3 tree's 14 unique CPU/f32 owners and one
head/embedding tie. A noninstalled root decodes 4,736 zero bytes through I2,
immediately unwraps and commits the returned plan before E3 frame binding,
then observes genuine D1/D2 all-correct, all-wrong and mixed target streams.
The two-field ordinary E3 driver remains unchanged. Focused offline source
tests pass. The first independent exact-head review held source acceptance:
its negative driver used a forged foreign handle and an ordinary duplicate
destination, and host tests missed numeric and cleanup mutants. A focused
source repair now uses a second real rooted M3 owner for foreign handle/tree
checks, both authentic tied head paths with distinct I2 sources for duplicate
destination, same-byte-count wrong rank/geometry and malformed decoder
variants; offline numeric and prepare/cleanup mutation tests pass. A further
test-only negative now aborts an unpublished I2/P1 staged construction and
passes its authentic tombstoned handle through the zero input admission's P1
shape accessor before any carrier lookup or I2 prepare. This is a stale P1
construction handle, not a retired sealed-M3 handle. An additional zero-only,
one-insertion P1 source overlay now exercises path, shape and tied-binding
projection mismatch through private slot 70, including a deliberate thrown
condition. It pins canonical and emitted hashes, restores the exact old raw
object before any model observer, and rechecks the full P1 projection before
the ordinary unchanged-state and fresh-load retry. This is source-only P1
projection evidence, not native M3 graph or rollback proof; bounded source
review accepted it, while compiled witnesses remain pending. The initial
source candidate lacked emitted sanitizer import manifests. Pinned Q0 oracle
generation, generated AOT postprepare review,
fresh normal/repeat/poisoned and sanitizer runtime gates remain pending. This candidate does not establish
N3 or E3 §9 compiled acceptance. A dedicated, manually dispatched
Ubuntu-22.04/LLVM-21 zero-only inventory-discovery harness is source-staged:
it retains the ordinary package authority checks, emits actual compiler
closure and normal/sanitized import inventories into checksummed evidence, and
never publishes an admitted object. Focused offline policy tests pass, and
independent source and test review accepted the exact `c4978ee` candidate.
[PR #206](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/206)
merged the manually dispatched workflow into `main`. The first hosted
[discovery run](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45948199739)
on `fa746a626` stopped at normal Eshkol AOT. Its manifest listed three hidden
generated-source scratch copies that the uploader omitted. Their visible
evidence copies verified. The workflow now moves private builder scratch
outside the artifact root before sealing the visible evidence. The repaired
[hosted run](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45953148614)
completed normal and sanitizer discovery on `686296ef`. Its
[artifact](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45953148614/artifacts/15178933242)
matched the hosted ZIP hash and all 139 sealed files. The later linked
`31ce137fa` inventory removed exactly the three I2 test imports in both
modes. The sanitizer instrumentation list matches exactly. The compiled
zero-control runtime gates and E3 §9 qualification remain pending.
PR #206's hosted CI run `38445613534`
stopped at Q0 Python isolation because the pinned, noninstalled zero P1 overlay
generator was missing from the exact development-script allowlist. The focused
Q0 and zero-control source tests pass after its exact path and near-miss checks
were added; a fresh exact-head hosted run remains pending.

Hosted zero-inventory discovery run `45948199739` reached normal AOT on
`fa746a626` and stopped on two P1 registry names outside their lexical scope.
The source repair moves the same live/dead module and handle count into the
pinned zero-only P1 overlay. The negative driver still compares both counts
before capture and after restoring and rechecking the projection. The overlay
returns only the two counts. Compiled runtime qualification remains pending.

The isolated N3 zero-package linkage candidate enables the existing I2 test
provider in the exact noninstalled zero bridge and requires the allocator
failpoint, allocator reset and live-builder census as local definitions after
the aggregate link. The focused bridge checks cover the zero and uniform
tuples and verify that ordinary E3 builds omit those definitions. The guarded
f31/LLVM 21 [PR #280](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/280)
discovery on `31ce137fa` and tree `9dcb7f7a5365` found one local definition of
each I2 hook in both ELF objects. The exact emitted lists now pin 175 normal
undefined symbols, 170 sanitizer noninstrumentation imports and 58 sanitizer
instrumentation imports. The sealed discovery receipt SHA-256 is
`46741a0cea7960df13369c4e35f543e1006a250a2d06e8384030bc5011a1f989`.
The supported `b1d2bf62` gate reached pinned Q0 and stopped at the first
oracle generation because the accuracy check used the final corpus name for
every case. The oracle now checks each corpus against its own controlled
targets. Two pinned Python 3.14.6 and PyTorch 2.13.0+cpu generations produced
byte-identical validated bundles and preserved the original D1 corpus files.
The all-correct, all-wrong and mixed f32 accuracy words are `3f800000`,
`00000000` and `3f19999a`, respectively, with D2 masks `11`, `11`, `10` in each
case. The supported `ecbe60182` gate passed oracle replay, canonical and
zero-package checks, and normal and sanitizer binary repeat comparisons. Its
first runtime case stopped at the mode snapshot. A diagnostic on the same
compiled sanitizer ELF located the null read at a fixture lookup of an unused
M3 transport field. The zero-only mode snapshot and topology shell comparison
now obtain all 17 existing module shells from the authenticated P1 fixed-set
capture. All 24 positive runs passed in normal, repeated and sanitized
binaries, with observed transcripts matching the pinned oracle. The first
negative case trapped in the boxed bridge because the two-slot scenario
lacked its one-slot wrapper. The development entry now supplies the
wrapper. Full negative replay remains pending.

A bounded N3 target-offset source extension adds two generated, checksummed
three-byte D1 corpora, `(3,197,0)` and `(3,197,7)`. Their packed D2 row has
the same `[3,197]` inputs and `11` mask and differs only in the second target.
The seeded development oracle checks actual M3 logits and requires different
second-position CE; a separate runtime source calls the unchanged canonical
two-field E3 entry once per corpus. Focused offline D1/D2 and source-boundary
tests pass. The exact `7bb38a56c` source/tree `370b63652629` passed the bounded
F target-offset compiled gate: duplicate pinned Q0 corpus generation, real
private AOT normal/repeat/poison and sanitized runs, complete one-row numerical
observations, and wrong-target rejection. The independent F result review is
`e3-n3-f-independent-gate-result-review-20261014.md` (SHA-256
`825ed5cc7fe3b44e16915e3716ef76b3ccf4454eb01aad749388689057b8f1db`).
[PR #209](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/209)
merged the independently reviewed source union. The later exact
`b482c9b4` / tree `039d1b2c` gate independently passed the same bounded
compiled target-offset witness, with a 324-file seal `51a5df8b...`. The
current stack replays retained observations through its oracle and parser.
Fresh compiled qualification still requires the current E3/C1/native
closure and the guarded scratch floor.

The separate [N3 target-offset observation contract](e3/E3_N3_TARGET_OFFSET_OBSERVATION.md)
now specifies the one-row numerical frame, all 21 M3 roles, CE, reductions,
state, six caller outputs, D2 saved/restored cursor, corpus identity and raw
stdout provenance for each target. A strict versioned parser and independent
M3 comparator have source tests for malformed, duplicate, missing and
wrong-target records. The first one-use compiled gate stopped at the first
parsed case because the private driver used D2 maximum batch bytes 34 while
the reference cursor used the 1,048,576 default. The `7bb38a56c` fixture
aligns that limit with the unchanged driver and tests cursor configuration
parity. Its fresh F gate passed and was independently accepted for the bounded
target-offset witness. Failed A–E raw and decisions remain preserved. Neither
that result nor the current-stack replay admits all of N3 or E3 §9.

A separate noninstalled E3 overflow tuple is a source candidate for a genuine
stage-12 finalization boundary. It loads a checksummed C1 state into one fresh
model before its authentic frame bind, uses the fixed D1 `0304`/D2 padded row,
and checks finite gamma 22.125 against overflow gamma 22.25 in separate process
invocations. The overflow invocation repeats rejection on its unchanged model,
frame and corpus authority while checking six caller outputs, cursor, mixed
17-mode token, all 14 model/gradient owners, initializer, 29 retention probes,
arena and dataset closure. The ordinary retention entry and its 20 cases are
unchanged. Local fixture and transcript-classifier tests do not prove compiled
reachability, rollback or §9 acceptance; supported normal/repeat/sanitizer
execution, emitted import closure and full IR review remain pending.
An isolated test-only clamp-overlay successor pins the production E3 metrics
finalizer hash and changes only its `expf` overflow rejection to `FLT_MAX` in
an owned generated translation unit for the noninstalled overflow tuple. A
strict parser requires the full numerical trace, `E3FINAL`, the fixture's
stage-12 failure marker and canonical abort; the finite control must match
the ordinary tuple byte for byte. Local hash, selector, closure and classifier
controls do not establish a compiled mutant kill. The alternate binary64
calculation with binary32 conversion and the same post-conversion finite
check is observationally equivalent at this boundary. Supported fe9 runtime,
unbuffered-output, import, sanitizer and ordinary-object parity proofs remain
pending.

The current-main source composition from `391f67ea` combines the scoped
retention/numerical, generated-ASan import, uniform-tie, overflow and
clamp candidates with the merged mode/graph source. Its uniform
sanitizer absent-import manifest mirrors the reviewed numerical
Clang 21 memory-intrinsic delta only as a strict candidate; actual
uniform fe9 emission must match or fail closed. The combined metrics
source has rederived exact clamp source/derived hashes; independent whole-tree
source review and supported normal/repeat/sanitizer/runtime gates remain
pending. The overflow tuple also admits only the exact declared retention
region observer supplied by its separately linked test object; other private
imports and tuple near misses remain rejected. This source correction has no
compiled acceptance yet. The upstream typed
foreign-pointer prerequisite remains unresolved; no generated-ASan,
ordinary-object-parity or E3 §9 acceptance is claimed for this union.

The offline retention policy replays check that publication copies both
verified sanitizer inventories byte for byte and that the ordinary exact
undefined-symbol allowlist check precedes E3 private-authority validation
under the zero-discovery guard. Compiled retention acceptance remains pending.

The frozen five-case gate at `2b74b534` built its package variants but
stopped at the first runtime compile on an extra closing parenthesis in the
argument check; no numerical runtime or mutant verdict was produced. The same
syntax defect exists in the correctness driver. An isolated test-only successor
removes that one character from each driver and checks complete source parsing
with malformed-close controls. The frozen failed evidence is preserved at
`e3-numerical-five-case-2b74b53-fe9-f31-20261004-prepared-a/SHA256SUMS-FAILED`
(`cdb4d3cd...`). Independent source review and a fresh supported compile/runtime
gate remain required; static parsing does not prove E3 numerical acceptance.

The [E3 §9 compiled acceptance matrix contract](e3/E3_SECTION9_COMPILED_ACCEPTANCE_MATRIX.md)
is a docs-only candidate for the remaining private numerical, compiled-mutant,
failure and rollback gates. It tracks authentic D2/model reachability separately
from direct-provider-only cases and names the missing noninstalled model-control
and stage-selective fault/observer seams for review. It provides no new runtime
proof or §9 acceptance; numerical, mode/graph and complete-call retention gate
verdicts remain prerequisites before the full matrix is implemented and run.
The first [mathematical three-batch M2 sum-order witness](../tests/e3_reference/sum_order_witness_v1.json)
failed the one-use df9546 compiled C gate: compiled CE rounded both groupings
to `41dcde82`. The successor [compiled witness](../tests/e3_reference/sum_order_witness_v2.json)
uses SHA-domain candidate 3, pinned by four actual native observations. Its
compiled CE numerators give serial `41de3b31` and grouped `41de3b30`;
the PyTorch reference for this candidate has equal groupings. The failed
one-use df9546 C evidence remains preserved. The [noninstalled sum-order mutant
source](e3/E3_SUM_ORDER_MUTANT_SOURCE.md) prepares an exact packed D1 resource,
a test-only third-batch K1 operand regrouping, and a private AOT gate requiring
the first actual difference at `state_f32[0]` with no rejected transcript.
The independent compiled RESULT review at
`/home/gabe/.codex/evidence/eshkol-transformer/e3-sum-order-ad4ad9ac-a-independent-result-review-20261014/REVIEW.md`
(SHA-256 `a58151c84401527909d63b2fb6f2d3cf5c4fc86b28c9008883e24b835fd5a26f`)
accepts only the exact noninstalled M2 sum-order subgate on
`ad4ad9acdd912d8a28343f0c5ee125e6adaa2ebe`/tree
`aa17f1bf8f457a325cd1b5614018a16a61fdbf32`. The fresh supported gate
exited 0: genuine three-batch normal,
repeat, poison and ASan/UBSan runs matched the frozen compiled CE words, and
all four mutant runs first diverged at the third-batch numerator and rejected
without publishing a transcript. The other M2 numerical mutants and the full
E3 §9 acceptance matrix remain open; this result does not establish installed
or public E3 behavior or GPU execution.
The separate noninstalled M2 padded-position source candidate reuses the same
authentic three-row packed D1/D2 witness. Its test-only frame variant supplies a
local `11` mask to both final-row L3S reduce and E3 correct while retaining the
emitted `10` row and frame mask. A strict verifier requires normal M3 roles,
CE, rows and serial state first, then the mutant's oracle-derived final L3S
numerator/weight, correct count, accumulated state and final metrics; the
oracle identifies `reduction_f32[0]` as the first changed word. The gate kills
only at that final-row reduction mismatch and publishes no mutant transcript.
The first one-use padded-position gate on `ea52ada` exited 1 while building
`mutant-a`: two mutant-local `const unsigned char[2]` masks could not be
assigned to the writable `void *` tensor-view field under strict Clang.
The sealed raw evidence and independent HOLD review remain at
`/home/gabe/.codex/evidence/eshkol-transformer/e3-m2-padded-ea52-static-20261014-a/result/`
(review SHA-256 `6679ce1400293008bf3ded35794d6527b7f5fd585c53fe7a2fd1283c9113dbbb`).
The bounded source repair made only those local masks writable and added a
strict compiler qualifier check; that failed gate supplied no admission.
The subsequent one-use gate on `91d5e96` also exited 1: the mutant reached
final counters `(6, 3)`, but the shared numerical runtime `sum-order` case
asserted `(5, 3)` before parsing or oracle comparison. The independent HOLD
review is preserved at
`/home/gabe/.codex/evidence/eshkol-transformer/e3-m2-padded-91d5-static-20261014-a/INDEPENDENT-GATE-FAILED-RAW-REVIEW.md`
(SHA-256 `f0333078989ac79871873c1dde2b4cee963853f813799818c1db27e4f0c1af6d`).
The independently source-reviewed `aa3fbd41` successor gives mutant variants
a distinct `(6, 3)` runtime case while normal variants keep `(5, 3)` and both
retain the cursor-byte equality assertion. The source ACCEPT is
`/home/gabe/.codex/evidence/eshkol-transformer/e3-m2-padded-aa3fbd41-source-review-20261014/INDEPENDENT-SOURCE-ACCEPT.md`
(SHA-256 `a7b4dbb4c6b6100f8cd0b1dcd2e25493a6056b40af39d62a0237b248b22a66a7`).
Its separate one-use compiled gate
exited 0 and passed normal/repeat, poison and ASan/UBSan runs on the genuine
three-row D2 masks `11, 11, 10`. The first changed numerical word was the
third-row `reduction_f32[0]`; four mutant oracle runs rejected at that row
without publishing a transcript, while four normal runs produced transcripts.
The independent bounded compiled-result ACCEPT is
`/home/gabe/.codex/evidence/eshkol-transformer/e3-m2-padded-aa3fbd41-independent-compiled-review-20261014.md`
(SHA-256 `e242b9538ee07434a6381e410d706e7426c37db278fa7a470c4d19fa4f08f4e9`);
all 421 raw-result entries are sealed by
`/home/gabe/.codex/evidence/eshkol-transformer/e3-m2-padded-aa3fbd41-gate-all-raw-20261014.json`
(SHA-256 `6532c72dcf405d93a0e89471179a995e14197cf33675eeba097e53cb7df56df1`).
This accepts only the noninstalled, test-only padded-position M2 subgate.
The remaining M2 mutants and full E3 §9 admission matrix remain open;
installed/public E3 behavior and GPU execution are not established. This
current-main source/docs union still needs independent review and hosted
exact-head validation before integration.
The 7eeaa03 current-main M2 union added the padded-position test selector to
`scripts/build-e1b-consumer.sh`, changing its source bytes. Hosted model
composition failed only the M3CG predecessor checksum. This bounded successor
repins that one script hash; independent review and fresh hosted exact-head
validation remain required before integration.
The test-only retention driver now snapshots all 14 parameter value and gradient
word arrays plus three metadata fields before its first evaluator call, after
optional fixed gradient seeding, and compares that original image after each
completed warmup, calibration, success and retry call. The evaluator's measured
region-byte interval is unchanged. Source mutation controls check the baseline
order and comparison topology; a compiled first-call bit-mutation witness and
supported complete-call gate remain pending, so this is not §9 acceptance.
An isolated noninstalled first-evaluation mutant tuple now derives a private
driver mechanically from that baseline and replaces only the E3 frame test
object with a feature-gated, fixed one-shot helper. Source controls cover
absent-to-present, seeded gradient-bit and metadata changes, tuple isolation,
the prehook baseline check, and readback before the first comparison. Its
normal and sanitizer manifests are candidate inputs; no mutant has been
compiled or run, so first-call detection, manifest closure, normal/repeat,
poison and sanitizer results remain pending independent review and a fresh
supported gate. The original retention tuple and production sources remain
unchanged.
An additional test-owned native harness now specifies real M3 owner creation,
stale/foreign/active/owner-state/gradient-state/contribution-count denials,
unchanged full-model images on denied calls, a successful one-shot mutation
and second-call denial, plus a feature-off object-symbol check that requires
the symbol tool itself to succeed. This harness is source-only and has not
been compiled or executed; its native and first-evaluator verdicts remain open.
Malformed gradient-tensor geometry is not fabricated through a new private
setter: the sealed fixed M3 owner exposes no reviewed geometry mutation seam.
The composed source now includes current main `09f7ed52`, accepted first-call
control `948b8067`, and the four exact correctness-control blobs from
`78604fa`. `scripts/test-e3-first-eval-detector.sh` stages a fresh one-use
supported gate: it requires the independent correctness, unmodified 1024/8192
retention, and native-owner controls, then builds and compares normal A/B and
sanitized noninstalled mutant packages and AOT images. For all three one-shot
gradient mutations it requires failure at the first post-evaluation
`success-model-image` comparison under normal, repeat, poisoned and sanitizer
profiles, retaining raw streams, exit codes, hashes and toolchain provenance.
This is source preparation only; no compiled result or §9 proof is claimed.
The sealed K first-evaluation run at `268ab285` failed its first correctness
parser gate because the reference cursor encoded the D2 default
`maximum_batch_bytes=1048576` while the compiled driver requested `34`.
The observed caller cursor was restored byte-for-byte. The isolated source
repair sets the correctness reference to `34` and tests both manifest cursor
identity and rejection of the old-default mismatch by the strict compiled
result parser. A fresh independent source review and distinct one-use compiled
gate remain required; K is retained as failed evidence, not numerical proof.
The sealed L one-use run at `73226322` passed normal A/B three-batch correctness
but failed sanitized correctness during P1 provider registration in module
initialization, before E3 evaluation. Its generated borrow check read seven
bytes before a native P1 token when the active-shell guard held a raw pointer.
The isolated [source diagnosis and repair](e3/E3_L_SANITIZER_DIAGNOSIS.md)
stores that pointer inside a managed vector. The deterministic noninstalled P1
mode variant and all four mode-graph outputs are repinned to that source; their
12 source/negative tests and focused P1 checks pass, but no new compiled or
sanitizer execution has run. L remains failed evidence and the
first-evaluation detector and E3 §9 verdicts remain open.
The sealed M one-use run at `da18af73` failed sanitized all-correct setup in
`e3-frame-bind!`, before first evaluation: ASan observed a one-byte read seven
bytes before an opaque P1 token during canonical model readback. Generated IR
shows a borrow check on the old `model` binding for `set! model`; the new
isolated source candidate reads the canonical entry into fresh lexical
bindings and reads rollback's setup box from that entry. Its focused offline
source regression checks the binding shape. Compiler-only causation and a
passing sanitizer result remain unproven; independent source review, compiled
IR inspection and a fresh authorized one-use gate precede §9 acceptance.
The sealed N one-use run at `f7ebcd6d` passed the correctness gate but exited
74 before retention began: the detector invoked
`scripts/test-e3-complete-call-retention.sh` directly while Git recorded that
script as nonexecutable (`100644`), producing exit 126. The retained run seal is
`e3-section9-first-eval-oneuse-f7eb-20261013-n/run/SHA256SUMS-RUN`
(SHA256 `a1ac2bfc9f5ffe2acbcfcfb6a22cfab57bdf127d869c264868312bd8b1d26ed6`).
This isolated source repair marks the retention script executable and checks
its mode before the detector begins the expensive controls. N remains failed
evidence; independent review and a fresh one-use runtime gate precede §9
acceptance.
A bounded source-only E3 union on current main `6f6ef9ad` replays the reviewed
`efe11be7` delta while retaining main's CLI3/G3-R work and the original E3
corpus. The Q0 allowlist and M3CG predecessor manifest are combined from the
actual tree; nine affected source checksum gates and focused offline source
checks pass. Three stale E3 test assertions were refreshed to match the
existing first-evaluation tuple. Independent source/tests review accepted this
exact union. The pinned PyTorch-dependent reference test, supported
compiled/sanitizer gates, and §9 matrix remain open; this source union does not
establish E3 admission.
The first-evaluation source test pins the current canonical `e3_frame.c` at
SHA-256 `0e3e18952f11d736fd46d9c914a30310d9f9d54aa7e4be53c468c64829fc79ae`.
Both retention tuples leave the guarded zero-model (PR #206), sum-order
(PR #207), and padded-position (PR #211) additions disabled.
The separate [host-monitor first-error candidate](e3/E3_HOST_MONITOR_FIRST_ERROR.md)
records a bounded guest-relative cause for a transient unsafe-output scan;
its successor now uses no-follow descriptor traversal, postscan identity
checks, and fail-closed Linux move watches on the root path and subtree.
Eighteen offline tests reject the
sealed symlink and persistent/transient move-out negatives, but no one-use
launcher has consumed this source. It is not an atomic snapshot or general
proof against concurrent mutation; L's sealed failure and prerequisite remain.
A separate Q0 isolation successor admits only the exact noninstalled
`generate-e3-overflow-clamp-overlay.py` development helper, correcting the
inherited missing allowlist entry. All four isolation tests pass with added
suffix, sibling, nested and runtime-directory rejection cases; the existing
clamp overlay source/negative tests also pass. Independent review remains the
integration gate. This does not change the monitor or establish compiled,
sanitizer or E3 §9 acceptance.

The [E3 idle real-model control contract](e3/E3_IDLE_REAL_MODEL_CONTROL_CONTRACT.md)
specifies a test-only use of existing I2 checkpoint decode and whole-batch load
for all 14 authentic M3 parameter owners before frame binding. It preserves the
current two-field private scenario, the single tied head/token-embedding owner,
and immediate commit after successful prepare. Integration and compiled proof
remain pending; this contract does not discharge any §9 numerical or rollback row.

The [E3 N1 current-main source union](e3/E3_N1_BA4954_UNION.md) carries the
independently accepted generated-resource contracts, Python tools and tests
from `5dc1e475` onto main `ba4954d2`, including the actor census, role
no-spawn filter and ancestor-symlink readback repair. A repository-destination
guard preserves the synthetic-only contract when an isolated worktree lies
under `/tmp`. Focused N1 host tests (112 private, 24 broker), 107 CI source
tests and CI topology pass. This is source-only generated evidence: protected
custody, real OCI read, trusted actor closure, the 30-second/256-MiB attempt
predicate, compiled E3 and full §9 acceptance remain **HOLD**.

The source-private I2/f32 storage-overlap prerequisite for detached G3-C4
P2/G1 copy-out is independently reviewed at `2f50ab7`/tree `7e048ce`.
Its supported fe9 normal/repeat/sanitizer gate passed, including retained
closed-generator model storage, two-model overlap, active borrow, malformed
spans and feature-off checks; the 49-file seal is
`i2-private-storage-overlap-clang21-2f50ab7-20260929-a/SHA256SUMS`.
It adds no public I2 API.

The [private C4 P2/G1 pending-transcript contract](g3/G3_C4_P2_G1_PROPOSAL.md) has an isolated implementation candidate under independent source-and-test review. A separate native feature macro and source-private Eshkol reservation gate admit only P2/G1 pending output, using existing P2 prefill, position-two token frame and P3 same-provider numeric reference; the call ABI is unchanged. The supported fe9 normal/repeat/sanitizer gate passed 4,477 native checks, feature-off rejection, Eshkol pending-end rejection, bitwise run parity, and an independent G3-S/Philox sampled-ID oracle; sealed evidence is `g3c4-p2g1-pending-fe9-20260928-d`. The independently approved [private native frame/output-publication contract](g3/G3_C4_P2_G1_FRAME_PUBLICATION_PROPOSAL.md) is implemented at reviewed `1a2b0b6`/tree `af0a90e`: its supported fe9 normal/repeat/sanitizer gate passed 5,049 cumulative native checks per mode, P3 logits/K/V parity, and the independent G3-S/Philox oracle; sealed evidence is `g3c4-p2g1-publication-fe9-20260928-c`. The independently approved [private Eshkol shell/raw-byte publication contract](g3/G3_C4_P2_G1_SHELL_PUBLICATION_PROPOSAL.md) has an isolated source-and-test implementation candidate: a sibling call scope retains one pending output, decodes one raw V256 byte, preflights mutable carriers, then seals the native and Eshkol owner states after joint frame commit. The exact source head `da5c7de`/tree `a8eebb5` passed independent source-and-test review and the supported fe9 normal/repeat/sanitizer shell gate: 5,049 native checks per mode, six authentic Eshkol witnesses, bitwise repeat and an escaped-ledger fail-stop; all 67 files in `g3c4-p2g1-shell-fe9-20260928-e/SHA256SUMS` verify. This integration preserves the reviewed source and tests byte-for-byte; hosted integration remains pending. Public package result, general loop and CLI3 `generate` remain later gates. M3T/diagnostic-C2 remains fixed at context two.

The [private P2/G1 copy-out contract](g3/G3_C4_P2_G1_COPYOUT_PROPOSAL.md)
is independently source-and-test reviewed at `6100465`/tree `344dd58`.
The supported fe9 normal/repeat/sanitizer gate passed 6,626 native checks,
the independent two-mode G3-S/Philox oracle, and 64 Eshkol checks with
raw/staging/RNG/result allocation cuts, post-native decode rejection,
scratch scrub and same-output retry; normal/repeat/sanitizer results match.
The 20-file seal is
`g3c4-p2g1-copyout-clang21-6100465-20260929-a/SHA256SUMS`.
This remains a source-private `(P,G,N)=(2,1,1)` detached snapshot; EOS,
repeated decode, N>1, a public generator and CLI3 `generate` are not provided.

The local copy-out/#155 shell/#157 I2 composition at `123505d`/tree
`2c33457` preserves all independently reviewed production and test blobs.
Independent integration review approved its registry, closure, ownership and
feature-macro boundaries. The exact-head supported fe9 Clang 21 gate passed
6,626 native checks in normal and sanitizer modes and 64 Eshkol checks in
normal, repeat and sanitizer modes, with identical output, feature-off and
independent G3-S/Philox oracle.
All 21 files verify under
`g3c4-copyout-union-fe9-123505d-20260929-a/SHA256SUMS` (seal SHA-256
`3664752479150b9d41d136872bdefccfab9a3fa01ad1482e2a718bec776cb2fa`).
Three independently reviewed checker-only commits update inherited Step 5,
token-frame, prompt/prefill and output-reservation projections for accepted
later private features, while preserving synthetic negative rejection. All
37 G3-C4 structural checkers now pass on the composed tree; production and
runtime test blobs remain identical to the gated `123505d` tree. #155 and
#157 are merged. The later copy-out integration passed 23/23 hosted checks
on exact reviewed head `0972bed`/tree `11b7779` and merged as
[#158](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/158) at
`c7b0cc9`.

The independently reviewed [public C4 model/input authority contract](g3/G3_C4_PUBLIC_MODEL_INPUT_AUTHORITY_PROPOSAL.md)
is the next additive `diagnostic-c4` package leaf. Its isolated implementation
candidate composes the accepted private C4 model/input registries into the
existing C2 owning archive, exposes seeded model creation and exact P2 T1-to-I1
input copy, and extends only exact C4 input release. The isolated integration
with the reviewed T1/I1 exact-pair seam moves public P2 admission into a
source-private validated reader before I1 allocation; the original private
P1/P2 constructor remains available. Its new linked corruption/borrow and
allocation witnesses, installed package normal/repeat, supported sanitizer,
and independent source-and-test review passed at `9581b8a`/tree `fb3882d`.
The pinned Clang 21 gate captured both underlying runner exits as zero and
verified the 137-file
`g3c4-public-model-input-validated-clang21-9581b8a-20260929-b/SHA256SUMS`
seal. The reviewed integration with #158 repinned five predecessor manifests
and passed the pinned Clang 21 installed/linked gate at `3c5e584`/tree
`ddd06ba` (138-file seal). The bounded model/input leaf merged through
[#159](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/159) at
`a51ab960` after exact hosted CI. That leaf alone adds no public C4
generator or result.

The source-private [T1/I1 exact-pair prerequisite](g3/G3_C4_T1_I1_EXACT_PAIR_PREREQUISITE.md)
is independently reviewed and passed a supported pinned-fe9 normal/repeat/
sanitizer gate at `3e03e1c` (54-file seal). It binds each live sealed T1 to
its birth I1 tensor/borrow/view/storage, validates the current descriptor
before copying byte IDs, and adds feature-gated corruption and whole-pair-swap
negatives. The composed public C4 input candidate passed its own
malformed-input and ownership gate at `9581b8a` as described above. Neither
the private prerequisite nor that gate establishes public C4 generation.

The next isolated source-private P2/G1 producer
uses the accepted caller-owned C4 input for genuine P2 prefill, last-logit
sampling, one-token forward, and exactly one existing shell publication.
The independent source-and-test review and supported pinned-fe9 normal,
repeat and sanitizer gate passed at `9f41d1a`/tree `b31e5fb`: two authentic
P2 prompts, 30 linked coordinator checks and rollback/retry; its 30-file
seal is `g3c4-p2g1-coordinator-clang21-9f41d1a-20260929-a/SHA256SUMS`.
This producer alone does not admit a public C4 generator or result. The
reviewed [exact-owner output adapter contract](g3/G3_C4_P2_G1_PUBLIC_OUTPUT_ADAPTER_PROPOSAL.md)
requires source-private rank-one I1 clone ownership and an exact borrowed-view
device check. Current retained
I1 storage is CPU-only with no device field, so A0's non-CPU retained-state
branch is unreachable through this fixed public profile; a test-only
in-borrow injection witnesses defensive `device-mismatch` mapping.
The source-composed C4 result-owner adapter is independently reviewed and
supported-gated at `031ea3d`/tree `3ade857`. The one-archive candidate at
`68c4f9c` composes that adapter, the accepted private coordinator and the
merged #159 model/input leaf. It routes only exact C4 identities through the
existing public operations and accepts an authenticated published result RNG
as a copied constructor source. Its exact C4 branch enables the pending gate
after native P2/G1 preflight; C2 capacity remains two. The installed caller
exposed a C2/C4 output binding collision and a stale one-shot test assertion;
both have focused reviewed repairs. The exact supported installed
normal/repeat and source-composed native normal/repeat/sanitizer gate passed;
the fixed public C4 P2/G1 leaf merged through #163 at `3dd901b`/tree
`b5c11cb` after 23/23 hosted checks. It adds no EOS, `G>1` decode,
persistence or CLI3 `generate`. A [source-private fixed P2/G2 contract](g3/G3_C4_P2_G2_PRIVATE_GENERATION_PROPOSAL.md)
is independently reviewed before any budget-two implementation. It
requires an internal first-token commit without partial output, a second
position-three frame, and EOS-aware logical output length; no public P2/G2
admission follows from the existing one-token profile. A source-private
first-frame candidate now isolates native budget-two policy/call/P2 preflight
and staged position-two forward behind a feature macro. Budget-two numerical
prefill is reachable only through the authenticated prompt-I1 borrow route;
the standalone raw-pointer P2 prefill retains budget-zero/one admission. The
candidate retains pending-output rejection and claims no commit, EOS or G2
output. Independent source and test review approved `3b905829`/tree
`ef7e7c9`; its pinned fe9/Clang 21 native linked normal/repeat and
ASan+UBSan+LSan gate passed 2,368 first-frame checks per mode, the 4,477-check
feature-off predecessor, and the independent G3-S/Philox oracle. The sealed
23-file evidence is `g3c4-p2g2-first-frame-clang21-3b90582-20260929-c/`
`SHA256SUMS` (`bfdbb5892b05...`). This remains a private first-frame leaf:
no second decode, EOS, G2 output, public API or CLI claim. The next isolated
[private prefix candidate](g3/G3_C4_P2_G2_PREFIX_COMMIT_LEAF.md) adds a
feature-gated position-two K/V and RNG commit
after verifying the staged frame and caller-supplied V256 byte against the
selected ID. Genuine same-aggregate T1 decode provenance remains an Eshkol
gate. The candidate retains selected ID, raw
byte and authentic next logits in the native context while the requested
budget-two output stays pending and unexposed; abort preserves committed
`3/1110` cache and successor RNG. First-token EOS is rejected before commit
until the terminal output contract exists. The independently reviewed source
at `3626fda`/tree `e523e229` passed the supported pinned-fe9/Clang 21
normal, repeat and ASan+UBSan+LSan gate: 301 native checks per mode,
independent G3-S/Philox oracle, exact private-symbol delta, isolated-macro
rejection, and unchanged first-frame 2,368 checks. The 24-file seal is
`g3c4-p2g2-prefix-3626fda-20260930-a/SHA256SUMS` (`7ca07439...`). Genuine
same-aggregate T1 decode, second-token forward, EOS and terminal output remain
later gates. A [proposed Eshkol P2/G2 ownership and T1 prefix contract](g3/G3_C4_P2_G2_T1_PREFIX_OWNERSHIP_CONTRACT.md)
now specifies the missing private budget-two policy/call/output admission,
one-region nonterminal call scope, native sampled-ID carrier through genuine
same-aggregate T1 decode, exact pre/post-prefix rollback and closed commit
tail. It also identifies the required reviewed private native carrier bridge:
Eshkol `ptr` passes a bytevector header, while first-frame native entrypoints
take raw scalar/f32 pointers. That contract was accepted as documentation;
the public P2/G1 and C2 paths remain capped as before.

The [private P2/G2 first-frame carrier bridge candidate](g3/G3_C4_P2_G2_CARRIER_BRIDGE_LEAF.md)
binds the accepted P2 prefill, native last-logit sample, and selected-token
forward through raw native scratch, writing the authentic sampled ID only to
an exact Eshkol bytevector payload after success. Its private macro requires
the prefix feature and f32 storage inspection; carrier geometry and aliases
are checked natively while Eshkol must authenticate the backing owner and
extent before the call. This native leaf does not yet provide the Eshkol
coordinator, same-registry T1 decode, prefix commit, or terminal output.
The independently source-and-test-reviewed `810c08b`/tree `48f7dbd` passed
its pinned fe9/f31 LLVM 21 rootless, network-disabled gate: 972 checks in each
normal/repeat/ASan+UBSan+LSan mode with byte-identical stdout and empty
stderr, independent two-mode Philox oracle, predecessor gates, and exact
private-symbol/feature closure. Both Docker and launcher exited zero; the
verified 44-file seal is
`g3c4-p2g2-carrier-810c08b-fe9-f31-20260930-prepared-b/SHA256SUMS-RUN`
(SHA-256 `d68020558419dc1e3886f7f4df3dca5e8fe3729d5076669b992382a6ef21bc0b`).
Independent evidence review accepted the sealed gate, and [PR #172](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/172)
merged at `7906637`/tree `57022969` after 23/23 hosted checks. Eshkol caller allocation
authentication, genuine same-aggregate T1 decode and the one-region
coordinator/rollback remain separate next gates.

The [private Eshkol P2/G2 ownership admission candidate](g3/G3_C4_P2_G2_ESHKOL_OWNERSHIP_ADMISSION_LEAF.md)
adds an off-default source gate for exact budget-two private policy/call
tuple and `(P,G)=(2,2)` pending output capacity, while the old terminal
scope and public C4 adapter reject budget two. It preallocates two-byte raw
and sixteen-byte staging auxiliaries and keeps the native output pending,
zero and unready. The independently reviewed source at `10469b3`/tree
`4744e099` passed the supported pinned fe9/f31 Clang 21 gate: separate
feature-off and feature-on compiled fixtures passed 4 and 23 checks in each
normal, repeat and ASan+UBSan+LSan mode, with byte-identical stdout and empty
stderr. The P2/G1 pending and native carrier predecessors passed; launcher
and Docker exited zero, and pre/post source pins passed. The 89-file evidence
is sealed at
`g3c4-p2g2-ownership-10469b3-fe9-f31-20261001-prepared-c/SHA256SUMS-RUN`
(SHA-256 `6d99d776625a3e8ed6f19818f51e3865d0e1fd1204ced99f9d0aed1e66bfcf84`);
independent evidence review accepted the seal without findings. [PR #173](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/173)
merged at `dea07ff7`/tree `b4273a74` after 23/23 hosted checks. The public
budget-two guard has source evidence in this leaf, with compiled public
rejection pending separately. At this admission gate, the protected call
record, original auxiliary identity/extent authentication, private prefix
carriers, genuine T1 decode and native prefix commit remained later work;
no generated token or terminal output was claimed.

The [protected P2/G2 ownership scope candidate](g3/G3_C4_P2_G2_PROTECTED_SCOPE_LEAF.md)
adds a private one-region call/child record with independent original-identity
anchors for auxiliary and prefix carriers, and authenticated abort with
in-region I1/A2 lease retry. It also preflights a staged native A2
transaction view before discarding the P2/G2 frame. The independently
reviewed `be63d0a`/tree
`e3a3bedf` passed the pinned fe9/f31 Clang 21 supported gate: separate
feature-off and feature-on fixtures passed 4 and 73 checks in each normal,
repeat and ASan+UBSan+LSan mode, with byte-identical stdout and empty stderr.
Predecessor, oracle, symbol and source-pin checks passed; Docker and launcher
exited zero. The 89-file evidence seal is
`g3c4-p2g2-protected-be63d0a-fe9-f31-20261001-prepared-a/SHA256SUMS-RUN`
(SHA-256 `b23698ceebd621d8ea7d88df46e57ae77dfe5e7f3d4a822f591b68099083b100`);
independent evidence review accepted it. Hosted CI and merge remain pending.
The scope aborts before any prefix commit. Authentic bridge sampling,
same-registry T1 decode and pre/post-prefix rollback remain the next gate.

The stacked [private P2/G2 T1 prefix coordinator candidate](g3/G3_C4_P2_G2_T1_PREFIX_COORDINATOR_LEAF.md)
composes the accepted native first-frame carrier, same-registry T1 raw decode,
and native prefix commit inside that protected region. Its source and compiled
off/on fixtures passed independent source-and-test review at `d8e58859`/tree
`806a7df6`. Its first pinned supported gate stopped at the feature-off link
before either new runtime fixture: the runner omitted exact-pair feature
flags on the real T1 shell/M3 I1 owners and the I1 borrow-view test wrapper
link flag. Its reviewed runner repair, composed with merged parent
`9fc17bcd`, passed the next pinned feature-off Eshkol link/runtime (five
checks), but the enabled fixture stopped at IR generation: a test-only
precommit probe call supplied three operands to a four-argument helper due
to one misplaced lambda close. Its reviewed fixture-only correction reached
the next exact supported gate at `e7aef68`: both compiles were clean,
feature-off passed five runtime checks, and enabled execution emitted both
actual greedy/categorical oracle records before a test observer tried a
normal A2 cache read borrow while a sampled token-frame transaction held
the cache. The fixture now asserts that genuine lease rejection and checks
the committed cache against an independent P2 reference after native abort.
The final repair at `501f8d18`/tree `cdc5933e` passed independent
source-and-test review and its exact supported fe9/f31 Clang 21 gate: off
five checks; enabled normal/repeat/ASan/UBSan/LSan each 273 checks,
byte-identical output and empty compile/runtime stderr; actual two-mode
G3-S/Philox oracle and all predecessor gates passed. Docker/launcher exited
zero and pre/post pins matched. The 134-file evidence seal is
`g3c4-t1-prefix-coordinator-501f8d1-fe9-f31-20261002-prepared-d/SHA256SUMS-RUN`
(SHA-256 `54068de810fd834b7076c887172a0ed364d3d4986c2e5741ece41264c3636822`).
Independent sealed-evidence review accepted this result; hosted integration
remains pending. Second-token, terminal/EOS, public and CLI work remain separate.

The [private retained-logit second-frame carrier](g3/G3_C4_P2_G2_SECOND_FRAME_CARRIER_CONTRACT.md)
is independently source/test approved at `4851e17`/tree `d63ad549`.
It authenticates the committed non-EOS P2/G2 prefix and sole unused pending
output, draws directly from retained next logits, stages the genuine
position-three forward and writes only the selected ID carrier. The original
raw last-logit entry still rejects post-prefix calls. Its exact pinned fe9/f31
Clang 21 gate passed normal/repeat/ASan+UBSan+LSan with 2,965 checks per mode
and byte-identical output, T4 logits/K/V parity, and an independent eight-row
second-draw G3-S/Philox oracle including carry/final/singleton. Lease, alias,
forward-cut, exhaustion, predecessor and private feature-boundary checks pass.
Independent evidence review accepted all 106 files in
`g3c4-p2g2-second-frame-4851e17-fe9-f31-20261002-prepared-b/SHA256SUMS-RUN`
(SHA-256 `6b2c96a4d4b6cc79881d73d9ce9ff4c4ad9a809e27e78e8fa64aa0d9cfb50a5e`).
Hosted exact-head checks passed 23/23 and PR #180 merged at `4b7e7c23`.
It publishes no terminal result, Eshkol T1 decode, public admission or persistence.

The [private EOS-capable first-frame carrier candidate](g3/G3_C4_P2_G2_EOS_FIRST_FRAME_LEAF.md)
adds a guarded genuine first sample/forward route for selected EOS, using
the accepted header/extent/alias and pending-owner carrier contract. It keeps
the original carrier's EOS rejection and leaves EOS in an unpublished READY
frame for a future terminal commit. Exact reviewed source `a9c0e2c`/tree
`4b078fab` passed its pinned fe9/f31 Clang 21 normal/repeat/ASan+UBSan+LSan
gate, each 2,051 pending-only checks with identical stdout and empty stderr.
Both independent two-mode Philox/P3 oracle pairs, predecessor gates and
private symbol/macro/feature-off preprocessor boundaries passed. The 77-file
seal `g3c4-p2g2-eos-first-frame-a9c0e2c-fe9-f31-20261002-prepared-a/SHA256SUMS-RUN`
(`1287d2a520ed7de09c61f87b69b77a1ae13736ef9b737ff4ae924b64ab6e3b2d`)
was independently accepted. Hosted CI/integration remain pending; no EOS
termination, logical-G1 publication, second token or public G2 claim follows.

The [private native P2/G2 terminal](g3/G3_C4_P2_G2_NATIVE_TERMINAL_CONTRACT.md)
commits one genuine first EOS or two genuine sampled IDs with a guarded A2
transaction/cache ownership witness, logical length one or two, final RNG and
detached snapshot. It retains physical output capacity two and a distinct
terminal owner marker; P2/G1 publication remains disjoint. Independently
reviewed `aae70bb`/tree `01d1e855` passed the pinned fe9/f31 Clang 21 native
normal/repeat/ASan+UBSan+LSan gate (4,036 checks each), 17-row independent
second-draw oracle, P2/G1 coexistence (263 checks), prefix/EOS/second-frame
predecessors (301/2,051/2,965 checks), and private feature/symbol boundaries.
Docker/launcher exits and pre/post pins passed. The independently accepted
62-file seal is `g3c4-p2g2-terminal-aae70bb-fe9-f31-20261002-prepared-a/SHA256SUMS-RUN`
(`2e6a74108fa55d4f440661b0322317e9374c3daf0dad6a25da3059700f817d6f`).
Hosted CI and merge remain pending. This is native-private only;
T1-authenticated Eshkol text/result composition, public G2 and continuation
remain downstream.

PR #184's first hosted M3, M3T and G3-S jobs stopped at stale bytewise A2
predecessor pins after the reviewed private terminal witness changed the A2
header and source. The five affected A2 entries and G3-N's dependent N3K
manifest pin now track those exact bytes. The O2 hook acceptance test also
repins its include-tree digest for the same private feature-gated A2 header
addition; its public facade and O2 source remain unchanged. A byte-tokenizer
job lost runner communication without a retained test failure; fresh hosted
CI must resolve that infrastructure result. Hosted rerun and broader PR
acceptance remain pending.

The [TR3 same-aggregate constructor candidate](TR3_PUBLIC_CANDIDATE_PACKAGE.md)
is integrated at `210db84` through `04349f8` and proves an A0 five-receiver
call with X1/T2/D2/M3T/P1/O2 producers in one
non-installed linked package. Its exact `3b0f38d` f31/LLVM21 gate passed with
47 Eshkol sources, 30 native objects, 18 candidate exports, 173 undefined
runtime symbols, and a poisoned genuine caller; the `SHA256SUMS` seal is
`1b12fc91...`. A0 now specifies explicit idle `trainer-release!` as the lease
end: dropping a trainer reference alone does not release, and all five
receivers remain caller-owned and live. A separate non-installed
same-aggregate [release candidate](TR3_PUBLIC_RELEASE_CANDIDATE.md) passed
the exact `38329f9` linked f31/LLVM21 gate: 48 Eshkol sources, 30 native
objects, 21 exports, 173 undefined symbols, and a poisoned caller checking
exact-shell release, busy/forged/repeated errors, re-lease, and public E1
operation mapping. Seal `cd7872e8...` is verified. Public facade installation
and broader trainer acceptance remain pending.

The private G3-C4 ordinal-10 A2 candidate transaction is integrated from
`4f3f5e1` and the handle-pair correction `6e00c29` as `6d36e1b` and
`3ac66ce`. It stages genuine T1/T2/decode KH/VH into a frame-owned candidate,
dispatches the accepted causal-attention provider once, and leaves the
committed cache unchanged until a later frame commit. Supported normal,
repeat, and sanitizer runs each pass 15,760 checks across three routes and
50 allocation cuts; the malformed ordinal-11 handle-pair, provider failure,
borrow-blocked abort, predecessor hashes, Q0 isolation, and merged structural
gates pass. Root sealed the exact candidate evidence at
`g3c4-manual-a2-6e00c296-20260925/SHA256SUMS` (`d82b1804...`). The private
ordinal-11 attention merge from exact source `b02bcf3`/tree `863af66` is
integrated byte-identically at `f3c0c52`: accepted G3-N/N3K head-layout
merge writes frame-owned AT only after one successful dispatch while
preserving the pending A2 transaction. Supported normal/repeat/sanitizer
runs each pass 1,914 checks across T1/T2/decode; provider failure/retry,
candidate and committed-cache invariance, borrowed-logits abort, no added
global symbol, predecessor hashes, Q0, and merged structural gates pass.
Root sealed `g3c4-manual-at-b02bcf3-20260925/SHA256SUMS` (`c85e5d29...`).
The private ordinal-12 attention-out projection from exact source
`63757e1`/tree `e02abb4` is integrated byte-identically at `6c63c0f`:
accepted G3-N/N3K linear uses pinned W_o and writes frame-owned AO only
after a successful dispatch. Supported normal/repeat/sanitizer each pass
1,937 checks across T1/T2/decode, including provider failure/retry, exact
weight identity, staged A2 and committed-cache invariance, and borrowed-
logits abort. No new global symbol, predecessor hashes, Q0, and merged
structural gates pass. Root sealed
`g3c4-manual-ao-63757e1-20260925/SHA256SUMS` (`faafc832...`).
The private ordinal-13 attention residual from exact source `cc89863`/tree
`1ec8ade` is integrated byte-identically at `3823a5f`. It dispatches the
accepted G3-N/N3K residual with X first and AO second, publishes R only
after success, and preserves the pending A2 candidate. Supported normal,
repeat, and sanitizer each pass 1,946 checks across T1/T2/decode, including
bitwise X+AO, injected provider failure/retry, candidate/cache/logits/
binding/RNG invariance and borrowed-logits abort. No added global symbol,
predecessor hashes, Q0 and merged structural gates pass. Root sealed
`g3c4-manual-r-cc89863-20260925/SHA256SUMS` (`e5c3708e...`). The exact-base
private numerical tail `c398b2e`/tree `de73fcb` is integrated byte-identically
at `d653508`: ordinals 14–20 dispatch N2, FU, FG, FD, Y, NF, and tied-head Z
through the accepted G3-N/N2/N3K routes. Pinned normal, repeat, and sanitizer
each pass 10,765 checks across T1/T2/decode with 21 provider failure/retry
cuts; root independently reran the focused gate and verified predecessor
hashes, Q0, structural checks, and identical integration blobs. Sealed root
evidence is `g3c4-manual-tail-c398b2e-20260925/SHA256SUMS`
(`e3e04058...`). The private manual frame prepare/commit continuation from
`a374fc0`/tree `ae5318bb` and exact Q0 allowlist correction `7382b41`/tree
`64460236` are integrated byte-identically at `c99e684` and `0cc147b`.
T1/T2/decode prepare the last 256 logits, recheck pinned bindings and the
staged A2 transaction, then publish the cache/result through a terminal
commit and drain the active call. Independent pinned normal, repeat, and
sanitizer gates each pass 6,055 checks across four routes, including failure
and retry before commit; Q0 passes 4/4 and the merged focused gate passes.
Root sealed `g3c4-manual-frame-commit-7382b41-20260925/SHA256SUMS`
(`417948bd...`). The source-private native 21-role dispatcher
`1a4af6f`/tree `30ad88f` is integrated byte-identically at `fd3534c`.
It authenticates the active manual frame, requires the exact next ordinal,
and delegates to the accepted seven helper groups without owning a new
numerical route or cursor mutation. Independent pinned normal, repeat,
and sanitizer gates each pass 6,199 checks across T1/T2/decode, including
21 provider failure/retry cases; Q0 4/4 and the merged focused gate pass.
Root sealed `g3c4-manual-role-step-1a4af6f-20260925/SHA256SUMS`
(`6bd0b5db...`). The source-private Eshkol manual transport witness from
`4418a0c`/tree `e0953cdc` is integrated byte-identically at `55c9311`.
It composes the accepted C4 owner, call ledger, T1 input and 21 explicit
native role steps through frame prepare/commit, without claiming the authentic
G3-T M3T/C2 package root. Root's pinned normal/repeat/ASan+UBSan runs each
pass 36 checks across P1/P2 prefill, decode and three rollback cases; merged
static and Q0 isolation gates pass. Root sealed
`g3c4-manual-transport-root-4418a0c-20260925/SHA256SUMS`
(`a8a84bd1...`). Public Eshkol role stepping, generation loop,
output/text publication, and save/reload remain pending.
The authentic G3-T M3T/C2 model-admission precursor `59558ba`/tree
`6c9225bf` is integrated byte-identically at `78d3d6f`. It authenticates
the exact live M3T model entry, initializer lineage, fixed 14 P1 handles,
eval mode, and absence of an active workspace without enrolling a generator.
Root's pinned normal/repeat/sanitizer witness passes 24 checks, the source
closure and merged Q0 4/4 pass, and evidence is sealed at
`g3t-model-admission-root-59558ba-20260925/SHA256SUMS` (`ab03f8e1...`).
The source-private native G3-T generator-context leaf `5a8d6c5`/tree
`cfeccbf` is integrated byte-identically at `234a520`. It authenticates
the actual M3T owner, enrolls an empty A2 cache only after allocation,
holds the shared fixed-14 pins during acquired calls, and retains dead
context tombstones after close. Root's pinned merged normal, repeat, and
ASan/UBSan gates each pass 47 checks, with genuine model construction,
wrong-owner/policy rejection, allocation retry, same-model exclusion,
pin drain, and source/Q0 isolation. Evidence is sealed at
`g3t-native-context-root-234a520-20260925/SHA256SUMS` (`fcc2dcfe...`).
The source-private seeded G3-T constructor `824f91e`/tree `5a98260` is
integrated byte-identically at `f8c359e`. It authenticates the fixed M3T
model and raw V256 tokenizer, validates a bounded C2 seed policy, roots the
native context and closes idle generators. Root's pinned normal/repeat/
sanitizer gates each pass 53 checks, sealed at
`g3t-generator-constructor-root-f8c359e-20260925/SHA256SUMS`
(`2e411a88...`). A repeated sanitizer audit observed model-seal failures
before any constructor call in both predecessor (17/100) and candidate
(2/100) binaries; the candidate normal binary passed 100/100. P1's seal and
prepare-eval compared parameter schedule rows structurally, including opaque
native handle pointers. Eshkol deep equality could interpret a handle's nonce
as a bignum limb count. The isolated P1 repair compares handles by identity
and compares path, shape, dtype, device, and ties by value. Its pinned G3-T
constructor gate passes 53 checks, with 0/100 normal and 0/300
ASan/UBSan/LSan fresh-process failures. A focused P1 witness rejects a
different authentic handle with equal metadata and changed metadata with the
same handle. Audit traces are sealed at
`g3t-constructor-sanitizer-audit-824f91e-20260925/SHA256SUMS`; repair
evidence is at `g3t-model-seal-fix-20260925/SHA256SUMS`. Root reviewed the
opaque-handle identity contract and integrated the four implementation/test
blobs byte-identically at `cf5e394`; the verified 21-file seal is
`567a4d36...`.
The isolated [P1/G1 prefill and speculative-sample leaf](g3/G3_T_PREFILL_SAMPLE_LEAF.md)
adds a guarded 21-role source-private prefill, prompt/cache/model binding,
and a speculative G3-S greedy or categorical candidate. Its witness compares
all 256 logits bitwise with independent M3T and exercises precommit,
attention, and stale-profile rollback. A token frame, published output,
continuation binding validation, and public generation remain pending.
The reviewed candidate `c31611c`/tree `99194ff` passed 125 checks in each
normal/repeat/sanitizer witness, 20 fresh sanitizer launches, and bitwise
agreement of all 256 logits with independent M3T. Its sealed evidence is
`g3t-prefill-sample-p1-combined-c31611c-20260925/SHA256SUMS`
(`013a0fba...`). Root integrated the feature, test, and source checker at
`74cff23`, `736f2f0`, and `3496c0d`; the separate candidate P1 repair was
already integrated at `cf5e394`. All in-repo source-closure files match the
candidate except this roadmap; root reran the static checkers and Q0 4/4.
The isolated [sampled-token frame staging leaf](g3/G3_T_TOKEN_FRAME_LEAF.md)
executes the 21-role position-1 append under the committed P1 binding and
holds the A2 K/V append transaction speculative. Its focused witness checks
all 256 position-1 logits bitwise against an independent M3T two-token
forward pass, rejects stale profile and wrong frame/order, and proves failed
attention and abort preserve the prompt cache and pre-call RNG. Final output
readiness, text decode, joint cache/ID/RNG publication and public generation
remain downstream.
Candidate `4a82887` and root integration `02c7b3f` have identical tree
`d4792525`; root source review found no concrete defect. The pinned normal,
repeat and ASan/UBSan/LSan witnesses each pass 146 checks with identical
stdout and empty stderr; Q0 passes 4/4. The exact-tree evidence is sealed at
`g3t-token-frame-root-02c7b3f-20260925/SHA256SUMS`.
The isolated [G1 numeric output preparation leaf](g3/G3_T_OUTPUT_PREPARE_LEAF.md)
reserves exact I1 `[1]` ID storage and copies the completed speculative token
there before recording lengths and successor RNG. Abort checks active I1 borrows
before unwinding the frame and scrubs the unpublished output. G0 admission,
ID-byte staging, T1 decode, text readiness and joint publication remain pending.
Candidate `64c613d` is integrated at `e8d38ea` with byte-identical native
transport; normal/repeat/ASan+UBSan+LSan witnesses each passed 170 checks,
and the root static source contract passes. Evidence is sealed at
`g3t-output-readiness-64c613d-20260925/SHA256SUMS`.

The isolated [G1 ID/raw-text readiness leaf](g3/G3_T_OUTPUT_TEXT_LEAF.md)
stages the pending output's I1 byte ID, decodes it through the authentic
same-package T1 raw decoder, and accepts the decoded byte with once-only
readiness and binding checks. The focused normal/repeat/ASan+UBSan+LSan gate
passes 56 checks per run in the pinned Ubuntu/LLVM21 image. Candidate
`ee29b72` plus the exact Q0 admission correction `727eecd` are integrated at
`0f2fdf7`/`a0b6adc`. Root verified Q0 4/4, the source closure, identical
normal/sanitizer output, and the sealed evidence at
`g3t-output-text-727eecd-20260925/SHA256SUMS` (`48513349...`).

The isolated [G1 final publication leaf](g3/G3_T_FINAL_PUBLICATION_LEAF.md)
adds final frame preparation, resource preflight, joint cache/ID/RNG/output
commit, immediate call finish, and independently releasable output ownership.
Candidate `2355d2c`/tree `a43a709` is integrated byte-identically at
`017a213`. The pinned normal/repeat/ASan+UBSan+LSan witnesses each pass 118
checks with identical stdout and empty stderr. Root reviewed source and tests,
reran the merged-tree pinned normal witness (118 checks), static contracts and
Q0 4/4, and sealed evidence at
`/home/gabe/.codex/evidence/eshkol-transformer/g3t-final-publication-2355d2c-20260925/SHA256SUMS`
(`eb7f3536...`). At that gate, G0, public facade/accessors, generation loop
and CLI remained open.

The isolated [P1/G0 zero-budget leaf](g3/G3_T_ZERO_BUDGET_LEAF.md) runs the
authentic 21-role one-byte prefill and commits a prompt-only A2 cache with a
live empty-ID/raw-text output and unchanged RNG. It preallocates output
ownership before prefill, rejects token-frame/sample/draw paths, and retains
G1's binding, cleanup, tombstone and source-private closure contracts. The
pinned f31/LLVM21 network-none normal/repeat/ASan+UBSan+LSan witness passes
122 checks with identical stdout and empty stderr; all 256 prefill logits
match independent M3T first-row bits. Static source contracts and Q0 pass;
sealed evidence is
`/home/gabe/.codex/evidence/eshkol-transformer/g3t-zero-budget-g0-20260925/SHA256SUMS`.
Candidate `2413189` is integrated as byte-identical source at
`423ef0f`/`da61f54` after independent source/test review. The merged P1
active-record + G0 full pinned gate passes normal/repeat/ASan+UBSan+LSan,
122 checks each with identical stdout, empty stderr, Q0 4/4, and five
static source contracts. Root sealed the merged witness at
`/home/gabe/.codex/evidence/eshkol-transformer/g3t-zero-budget-merged-da61f54-git-20260925/SHA256SUMS`
(`8ee1b6c3...`).
Public facade/accessors, P2 input, generation loop and CLI remain open.

The isolated [P2/G0 zero-budget leaf](g3/G3_T_P2_ZERO_BUDGET_LEAF.md)
adds an exact two-byte-ID input and a read-only `P+G<=2` admission before
pinning. Its genuine 21-role T2 prefill stages both K/V positions in A2 and
publishes the second-position logits, cache length two, empty output, and
unchanged RNG through the existing private G0 tail. P2/G1 and length above
two reject before pins. Supported f31/LLVM21 network-none normal, repeat and
ASan/UBSan/LSan each pass 201 checks with byte-identical output and empty
stderr, including the G1 route compiled into the P2-enabled native object.
The inherited exact-checkout G1 publication witness passes 118 checks. All
six G3-T source contracts and Q0 4/4 pass. This source-private candidate
adds no public facade, accessor, generation loop, or CLI.
Root independently reviewed source and tests, verified the sealed candidate
and G1 evidence (`2b282e30...` and `52f55d93...`), and integrated identical
source at `490b1fd`. Once the new Python source checker became Git-tracked,
Q0 correctly required its exact development-only admission; `c245550`
adds that admission, and the merged Q0 4/4 and P2 static contract pass.
An exact dependency audit at `7ace598` confirms P2/G1 must remain a pre-pin
rejection: the accepted C2 boundary requires `P+G<=2`, A2 holds two positions,
and the G1 append uses absolute position one. P2/G1 needs a reviewed
capacity-three cache/position/attention and output transaction contract before
implementation; sampling without that append would not satisfy G1. No
P2/G1 implementation or compiler proof is claimed from this audit.
A separate public-facade audit at `7ace598` finds the G3-T closure still lacks
a callable P1/G1 generate operation, authentic same-T1 public input adapter,
detached output ID/length/cache-length/RNG clone seams, and the accepted G3-G
facade/package tuple. Public output accessors therefore await an exact G3-G
ownership and error contract plus those upstream transports; the private P1/G1
witness alone cannot justify a public generator or CLI.
The [proposed C2 G3-G public contract](g3/G3_G_C2_PUBLIC_CONTRACT_PROPOSAL.md)
specifies the fifteen-name facade, single-token publication, detached ownership,
error mapping and eight-facade package target for review only. No dependent
runtime or public acceptance follows from this draft. An integrated-source
audit at `6eb8342` records the unimplemented accepted manual kind-3 logits
path and kind-0/1 call/frame semantics, the P2-only pre-acquire prompt
preflight, the unresolved cross-operation cache transitions, and the test-only
P1/G1 schedule as concrete predecessors to the
proposed facade. All five private output accessors are now present; public
E1 mapping, package composition and allocation-cut evidence remain pending.
The [G3-T private ID clone leaf](g3/G3_T_OUTPUT_IDS_CLONE_LEAF.md), integrated
at `86161a2`, implements only the accepted native kind-5 generated-ID copy
and typed release.
Its pinned normal/repeat/ASan+UBSan+LSan focused gate passed 242 checks in
each mode, six source contracts and Q0 4/4; sealed evidence is
`g3t-output-ids-clone-055af2e`. Eshkol result wrapping and public G3-G
remain open.
The [private generated-length clone leaf](g3/G3_T_OUTPUT_LENGTHS_CLONE_LEAF.md),
integrated at `67ed1a8`, adds only the accepted kind-6 I1[1] snapshot with
generated count G and typed release. Pinned normal/repeat/ASan+UBSan+LSan
passes 281 checks each, plus six source contracts and Q0 4/4; sealed evidence
is `g3t-output-lengths-clone-86161a2`. Public accessors stay pending.
The [private cache-length clone leaf](g3/G3_T_OUTPUT_CACHE_LENGTHS_CLONE_LEAF.md),
integrated at `6d4c17f`, adds only the accepted kind-7 I1[1] snapshot of P+G
and typed release. Pinned normal/repeat/ASan+UBSan+LSan passes 320 checks each,
plus six source contracts and Q0 4/4; sealed evidence is
`g3t-output-cache-lengths-clone-d3dfab0`. Public result wrapping remains
pending.
The [private output RNG clone leaf](g3/G3_T_OUTPUT_RNG_CLONE_LEAF.md),
integrated at `65b052b`, adds only the accepted kind-8 inline
i64[4] final RNG snapshot and separate typed release. Its pinned
normal/repeat/ASan+UBSan+LSan gate passes 345 checks each, plus six source
contracts and Q0 4/4; sealed evidence is
`g3t-output-rng-clone-f7b8362`. The four private clones are integrated;
public result wrapping and G3-G remain unaccepted.
The [private T1 input leaf](g3/G3_T_INPUT_FROM_T1_LEAF.md), integrated at
`d3cbad7`, authenticates same-aggregate sealed T1 byte IDs
and copies P1/P2 into a distinct G3-T I1[1,P] owner. Its pinned
normal/repeat/ASan+UBSan+LSan focused gate passes 46,469 checks each, including
1,024/8,192 ownership cycles and seven source contracts; sealed evidence is
`g3t-input-from-t1-70753da`. Tracked Q0 admission at `b494105` passes 4/4
on the integrated tree. The public G3-G adapter and package remain separate
review gates.

The [private RNG constructor leaf](g3/G3_T_GENERATOR_RNG_LEAF.md), integrated
at `a3329c0` from `0b20801`, authenticates a live kind-8 RNG clone
and M3T owner, copies four words into an independent idle generator, and
preserves the seeded route. The pinned normal/repeat/ASan+UBSan+LSan gate
passes 46,491 checks each, with seven source contracts and Q0 4/4;
sealed evidence is `g3t-generator-rng-0b20801-r2`. The G3-G public facade
remains a separate review gate.

The [source-private RNG owner mapping](g3/G3_T_RNG_OWNER_LEAF.md), integrated
at `46a458c` with evidence note `8bca4cd`, uses the accepted
G3-T registry to expose a detached kind-8 output clone and typed release,
with preallocated wrapper publication and cleanup after any post-clone
failure. The pinned normal/repeat/ASan+UBSan+LSan gate passes 46,508 checks
each, with eight source contracts and Q0 4/4; sealed evidence is
`g3t-rng-owner-20e1a1a`. The G3-G public facade and package exports remain
separate gates.

The [private generator RNG input admission](g3/G3_T_GENERATOR_RNG_INPUT_LEAF.md),
integrated at `e3d14f2` with evidence note `f7655a1`, accepts the
eight-pair `:rng` alternative in `g3t-generator-create`, authenticates the
same-aggregate live owner and copies its words through the accepted native
constructor while preserving the seeded route. Focused pinned evidence is
sealed as `g3t-generator-rng-input-750f7c7`: strict type preflight passed;
the constructor and P2 aggregate each passed normal/repeat/ASan+UBSan+LSan
with 53 and 46,540 checks, nine source contracts, and Q0 4/4. The public
G3-G facade and package remain separate gates.

The [source-private owned scalar token input](g3/G3_T_OWNED_TOKEN_INPUT_LEAF.md)
is integrated at `860325a` with evidence note `8b800e6` after the accepted
T1-backed I1 route. It makes the
exact byte-ID `input_from_token` branch own a distinct CPU I1[1,1], hardens
the Eshkol shell publication/cleanup path, and retains inline IDs only as
validated frame staging. Pinned strict type preflight and normal/repeat/
ASan+UBSan+LSan evidence is sealed as `g3t-owned-token-input-6bbc14a`:
46,586 checks per mode, ten source contracts and Q0 4/4. No public G3-G
facade or package tuple is accepted by this candidate.

The [source-private generated-ID wrapper](g3/G3_T_IDS_OWNER_LEAF.md) is
integrated at `e1c9d03` with evidence note `76396c8`, after the accepted
native kind-5 clone. It authenticates live output, preallocates/root-registers
a detached shell and one-element
result list before cloning, and extends typed tensor release to kind-5 IDs.
Strict type preflight and pinned normal/repeat/ASan+UBSan+LSan evidence is
sealed as `g3t-ids-owner-969a348`: 46,626 checks per mode, eleven source
contracts and Q0 4/4. No public G3-G facade, package tuple or CLI is
accepted by this leaf.

The [source-private generated- and cache-length wrappers](g3/G3_T_LENGTH_OWNERS_LEAF.md)
are integrated at `05f7484` with evidence note `146c966` from sealed source
commit `d327232`, after the accepted native kind-6 and kind-7 clones. They
return distinct owned CPU i64[1] shells with values G
and P+G, and extend typed tensor release without changing the input/IDs
routes. The pinned P2 aggregate passed 46,690 checks per normal, repeat and
ASan+UBSan+LSan mode, twelve source contracts and Q0 4/4. No public G3-G
facade, package, N>1 claim or CLI is accepted by this leaf.

The [source-private detached text accessor](g3/G3_T_TEXT_RESULT_LEAF.md)
is integrated at `adfa5ca` with evidence note `c5f558f` from sealed source
commit `e912551`, after the accepted rooted raw-byte
output and T1 decode readiness. It returns a fresh one-element list of copied
raw bytes for P1/G0, P2/G0 and P1/G1 without native or Eshkol owner
enrollment. The pinned P2 aggregate passed 46,702 checks per normal, repeat
and ASan+UBSan+LSan mode, thirteen source contracts and Q0 4/4. No public
G3-G facade, package, N>1 claim or CLI is accepted by this leaf.

The [source-private C2 full-request preflight leaf](g3/G3_T_FULL_REQUEST_PREFLIGHT_LEAF.md)
adds a distinct two-argument P1/P2 admission check for P1/G0, P1/G1 and
P2/G0 before native pins. It preserves the accepted P2-only helper and rejects
P2/G1, overlength prompts, busy owners, and exhausted required categorical
G1 draws without changing cache/RNG/output/call state. The defensive native
acquire path uses the accepted category 2/code 12 for draw exhaustion. This
source candidate `cfab282` passed the pinned network-none normal/repeat/
ASan+UBSan+LSan P2 aggregate with byte-identical 46,733 checks, fourteen
source contracts, Q0 4/4, and production-symbol exclusion of the test hook;
sealed evidence is `g3t-full-request-preflight-cfab282-sealed/SEAL.sha256`
(`dd89fad3...`). This remains a private C2 seam; no G3-G package or public
generation is accepted.

The [source-private native manual logits owner leaf](g3/G3_T_MANUAL_LOGITS_LEAF.md)
adds the accepted kind-3 pending I2 f32 `[1,256]` reservation for active
kind-0/1 manual calls regardless of generation budget, typed release,
borrow-safe abort cleanup, and header/I2
allocation-cut evidence. It does not implement manual numerical scheduling or
successful result publication, public G3-G, package exports or CLI. Source
`983e424` passed the pinned network-none normal/repeat/ASan+UBSan+LSan
aggregate with byte-identical 46,777 checks, fifteen source contracts, Q0
4/4, and production-symbol exclusion of test hooks; sealed evidence is
`g3t-manual-logits-983e424-sealed/SEAL.sha256` (`37854213...`).

The [source-private manual P1 prefill leaf](g3/G3_T_MANUAL_P1_PREFILL_LEAF.md)
is integrated from `07588f8` at `c6a9235`. It routes an authentic kind-0
call and owned P1 input through the existing 21 G3-N/N2/A2 roles into a
prepared A2 cache and detached kind-3 `[1,256]` logits result. The explicit
21-role witness remains test-local; the production G3-M orchestration
signature is the next contract gate. Source `c9e7a32`/tree `39412b8` passed
the pinned network-none normal/repeat/ASan+UBSan+LSan aggregate with
byte-identical 46,827 checks, 16 source contracts, Q0 4/4, and production
test-symbol exclusion. The evidence is sealed at
`g3t-manual-p1-prefill-c9e7a32-20260925/SEAL.sha256` (`4e901c3a...`).
Root independently reviewed the source and verified the sealed blobs against
the integration tree. No public G3-G/package/CLI claim follows.

The [source-private G3-M P1 orchestration leaf](g3/G3_M_PREFILL_P1_LEAF.md)
is integrated at `aec48a9`. The accepted `(g3m-prefill-p1! generator
input)` arity-two seam runs the production 21-role P1 schedule through the
reviewed G3-T native frame, returns detached kind-3 logits, and aborts all
uncommitted failures. Source `143b037`/tree `22475f8` passed the pinned
network-none normal/repeat/ASan+UBSan+LSan aggregate with byte-identical
46,852 checks, 17 source contracts, Q0 4/4 and production native test-symbol
exclusion. Evidence is sealed at
`g3m-prefill-p1-143b037-20260925/SEAL.sha256` (`ffa6d997...`). Root
independently reviewed and byte-matched the tested source. It does not add
manual P2/decode or a public G3-G facade/package.

The [G3-T manual kind-0 P2 transport contract](g3/G3_T_MANUAL_P2_TRANSPORT_PROPOSAL.md)
is accepted for bounded private implementation after independent source review
of the G3-T input owner, T2 role route, A2 view geometry, and G3-C4 predecessor
contracts. It identifies the missing bridge
between the accepted G3-C4 T2 manual route and G3-T's P1-only manual frame:
authenticated owned I1 `[1,2]` admission, 21-role T2 routing, last-row
logits, length-two A2 publication and rollback. The isolated
[G3-T manual P2 native transport candidate](g3/G3_T_MANUAL_P2_PREFILL_LEAF.md)
implements that source-private bridge. Root independently source-reviewed
`fd11d72` / tree `4d100f8`; PR #130 passed all 23 hosted checks and merged as
`86b10ee`. Its pinned
network-none normal/repeat/ASan+UBSan+LSan aggregate passed 46,984 identical
checks, 18 source contracts, Q0 4/4 and production test-symbol exclusion;
the external evidence is in `g3t-manual-p2-native-candidate-20260928`.
The G3-T transport is source-reviewed at `832a709`. The isolated
[source-private G3-M P2 composer candidate](g3/G3_M_PREFILL_P2_LEAF.md)
stacks on that exact head and runs the existing guarded acquire/reserve/21-role/
prepare/preflight/commit/finish sequence with authentic T1-backed P2 input.
Its pinned network-none normal/repeat/ASan+UBSan+LSan aggregate passed 47,016
byte-identical checks, 19 source contracts, Q0 4/4 and production test-symbol
exclusion. Evidence is at `g3m-prefill-p2-candidate-20260928`; root
independently source-reviewed `da0ba38` / tree `ca20699`; PR #132 passed all
23 hosted checks and merged as `846ee52`. It adds no public
generation facade or manual decode.

The [G3-T manual decode transport contract](g3/G3_T_MANUAL_DECODE_TRANSPORT_PROPOSAL.md)
was independently reviewed at `58499c0`. Its isolated
[native candidate](g3/G3_T_MANUAL_DECODE_LEAF.md), `a4f7c53` / tree
`ad87a4e`, extends reviewed manual P2 with an owned `[1,1]` ID, bound P1
prefix, 21-role T1 append and atomic length-two cache/logits commit. Its pinned
network-none normal/repeat/ASan+UBSan+LSan aggregate passed 47,141
byte-identical checks, 20 source contracts, Q0 4/4 and production test-symbol
exclusion; evidence is at `g3t-manual-decode-candidate-20260928`. Root
independently reviewed the source; PR #135 merged as `fedf0be` and its exact
PR head subsequently passed all 23 hosted checks.
The accepted [private wrapper contract](g3/G3_T_MANUAL_DECODE_WRAPPER_PROPOSAL.md)
merged as `893cbc7`. This isolated implementation `f117987` / tree `972087b`
widens kind-1 calls and authentic non-null frame-kind-2 input. Root
independently reviewed its source and 47,194 pinned normal/repeat/sanitizer
checks; PR #137 passed all 23 hosted checks and merged as `189d993`.
The accepted
[private G3-M one-token decode composer contract](g3/G3_M_MANUAL_DECODE_COMPOSER_PROPOSAL.md)
has an isolated candidate `86bd5a5` / tree `0d8912b`: one guarded kind-1
call, owned `[1,1]` input, exact 21-role T1 schedule, A2 `1→2` append,
detached logits and precommit rollback. Root independently reviewed its
source and 47,240 pinned normal/repeat/sanitizer checks, 22 source contracts
and Q0 4/4; its prior head passed all 23 hosted checks. Refreshed hosted
integration CI and merge remain pending. The accepted private
[seeded P1/G1 schedule](g3/G3_M_PRIVATE_SEEDED_P1_G1_PROPOSAL.md) has a
[reviewed implementation leaf](g3/G3_M_PRIVATE_SEEDED_P1_G1_LEAF.md) at
`9029b67` / tree `052fdf9`: a single guarded full-request preflight,
prompt commit, G3-S sample, generated append and atomic final publication.
Its pinned normal/repeat/ASan+UBSan+LSan gate passed 47,330 identical checks,
23 source contracts, Q0 4/4 and production test-symbol exclusion. The
isolated integration head preserves the reviewed source and tests byte for
byte; its prior head passed all 23 hosted checks. Refreshed hosted CI remains
pending. The independently accepted bounded
[public P1/G1 G3-G contract](g3/G3_G_C2_PUBLIC_CONTRACT_PROPOSAL.md)
defines a thirteen-name facade over only that private seeded route. Its
separate single-owner [package candidate](g3/G3_G_C2_PUBLIC_LEAF.md)
has one archive member, eight facades, 100 boxed exports and 106
globals/strings, with fresh-cache AOT and testing-closure fault/sanitizer
evidence. Root independently reviewed `baa08ad` / tree `6a6e164` and
found no blocking source issue; stacked integration and hosted CI remain
pending. No G0/manual facade, continuation or N>1 behavior is claimed.
The bounded [public G0 extension contract](g3/G3_G_C2_PUBLIC_G0_PROPOSAL.md)
was independently accepted at `8b2bd70` / tree `ab67893`. Its isolated
implementation candidate adds a separate fixed G3-G C2 revision-2 package
tuple with the same thirteen facade names and a distinct default artifact
directory, budget-zero P1/P2 routing from
constructor-recorded exact input provenance, and the accepted private G0
schedules. The original P1/G1 package blobs remain unchanged. The isolated source
candidate `1086582` / tree `5ccfa9f` passed its pinned network-none fixed
package build, exact manifests, fresh-cache public AOT normal/repeat, 20
identical v2 testing-closure checks in normal/repeat/ASan+UBSan+LSan,
24 source contracts, Q0 4/4 and production test-symbol exclusion. The
unchanged inherited private G3-T suite passed 47,342 identical checks in
those three modes with 23 source contracts and Q0 4/4, retaining bitwise
P1/P2 M3T logit/K/V parity. A sequential default v1→v2 build left v1's
archive, object and eight facades byte-identical, and its fresh-cache v1
P1/G1 caller passed normal/repeat. Local logs are sealed at
`g3g-public-g0-candidate-20260928`. The final pin-only integration head
`65b1fa35` / tree `0515b5d` preserves G0 source/test/runner blobs and
passes M3CG 9/9 plus its exact SHA manifest. Root independently reviewed
its source and sealed evidence without a blocking finding. Hosted integration
remains pending; no public manual facade, continuation or N>1 behavior is
claimed.

The proposed [G3-R data-only continuation contract](g3/G3_R_DATA_ONLY_CONTINUATION_CONTRACT.md)
is documentation only. Its bounded diagnostic-C2 witness binds a canonical
versioned/checksummed G3 policy, four-word Philox state and full raw-token
history to an immutable C2 checkpoint, then requires fresh-process live-model
restore and no-draw manual cache replay. C2/K2 already admit the listed C4
rank-two storage shapes, and a test-only CLI3/G3-G aggregate reaches a live
M3T restore; neither supplies a typed G3 RNG file import or a G3-R replay/
publication transaction. Full G3-R still requires a separately admitted larger
repeated-decode and later-EOS continuation profile. No persistence implementation
or save/reload equivalence is claimed.

The [private G3-R fixed-record codec leaf](g3/G3_R_RECORD_CODEC_LEAF.md)
stages an in-memory 288-byte encoder/decoder using the existing C1 SHA-256.
It validates the exact policy, G3-S words, history/EOS partition, T1
fingerprint syntax, C2 digest binding and canonical record checksum before
changing caller destinations. The fixture includes independent Python SHA/
layout vectors and malformed/feature-off negatives. The independently
accepted `a7c8a384` / tree `9c54e5e5` supported fe9/f31 gate passed on
2026-10-02 10:38:00–10:38:07 UTC: feature-off 2 and feature-on 49 checks
matched across normal, repeat and ASan+UBSan+LSan, with empty compile and
runtime stderr. Five SHA/layout vectors matched the independent oracle.
The 44-file run is sealed at
`g3r-record-codec-a7c8a38-fe9-f31-20261002-prepared-c/SHA256SUMS-RUN`
(`f865823a22ce457964585a2f1b5cf1e0119c0ac38a51171bca256fd5819b587a`).
The digest is an authenticated C2-image precondition; this leaf does not
perform C2 I/O, live-owner reconstruction, cache replay or continuation.

The proposed [G3-R typed RNG import contract](g3/G3_R_TYPED_RNG_IMPORT_CONTRACT.md)
defines a source-private G3-T kind-8 owner constructor for four exact signed
G3-S words, preserving carry and exhaustion without a seed reset. It records
the existing same-registry `:rng` consumer, pending ledger cleanup, and the
authenticated G3RCV1/C2 pair prerequisite. A source-private
[typed import candidate](g3/G3_R_TYPED_RNG_IMPORT_LEAF.md) now adds the guarded
kind-8 word constructor and closed G3-T wrapper, with native/Eshkol off/on and
independent G3-S oracle fixtures. The independently accepted `8ebed705` /
tree `4217a5e8` supported fe9/f31 gate ran 2026-10-02 10:57:10–11:01:28
UTC with launcher/Docker exits 0 and both pin checks PASS. Feature-off 1,
native C and normal/sanitizer 101 checks passed; normal and sanitizer output
matched, the gate's repeat comparison passed, and compile/runtime stderr were
empty. Three actual imported runs matched the G3-S/Philox oracle and published
clone successors. Repeat logs were not separately retained. Its 29-file seal
is `g3r-rng-import-8ebed70-fe9-f31-20261002-prepared-a/SHA256SUMS-RUN`
(`90c52bf074c7cea0c9ec3004aae08ee331c0de0d05e78c203e72a6482d1e0fbf`).
The separate record codec has also passed its supported gate. This scalar
private kind-8 import does not authenticate a record, restore C2/model/cache/
tokenizer state, replay draws or prove continuation.

The proposed [G3-R restore prerequisites contract](g3/G3_R_RESTORE_PREREQUISITES_CONTRACT.md)
specifies two missing private source witnesses before pair admission: an
ordinary whole-image SHA-256 from the *same authoritative second C2 LOAD
stage* that reconstructs the detached owner, and an authenticated idle G3-T
generator four-word equality predicate to prove manual replay consumes no
G3-S draw. It also bounds the fixed diagnostic-C2 candidate recipe to
external X1/T1/D2 inputs authenticated against loaded C2 controls before
TR3 restore, with candidate-only cleanup and no public LOAD or generation ABI
change. The private signatures bound separate implementation leaves; no pair
loader, live replay, save writer or resumed continuation is accepted.

The C2 native SHA leaf adds a guarded 224-byte private stage
result while retaining the public 192-byte result. Exact source `84113e1f`
passed the pinned fe9/f31 Clang 21 native gate: normal and repeat report 563
checks with byte-identical output and empty stderr; each invocation includes
Clang/GCC/ASan+UBSan parity, an independent whole-image SHA oracle, and the
existing 1,163-check bridge with the feature enabled and disabled. Launcher,
Docker and both runs exited zero; pre/post source/toolchain pins passed.
Independent evidence review accepted the 23-file seal
`g3r-c2-stage-sha-84113-fe9-f31-20261003-prepared-b/SHA256SUMS-RUN`
(SHA-256 `c8ea09325ed743655053f7aa329660d5d20b85e51dc3d26d3482adda5f222124`).
PR #190 merged this native leaf as `9149` after 23 exact-head hosted checks.
The separately accepted private Eshkol stage and owning SHA receipt sources are
now composed onto this main-line native leaf. The stage uses the same guarded
native SHA result; the receipt binds the returned stage and reconstructed owner
in preinstalled lexical cleanup guards, records the SHA from the authoritative
second image, and tombstones the consumed stage sidecar. The isolated receipt
source `188fcc73` passed a supported fe9/f31 normal, repeat and sanitizer
runtime with 49 checks per mode; its native predecessor passed 563 checks and
the Eshkol stage passed 24 per mode. The original receipt D launcher failed
only at IR extraction, and a separately sealed postprocess extraction and
independent full-IR review accepted the retained publication intervals. The
original 455-file run seal is
`g3r-c2-receipt-188fcc7-fe9-f31-20261004-prepared-d/SHA256SUMS-RUN`
(`688cb55044de50421a554580e14b33cbf8e68e004d33558611be1d4331e0e9b6`);
the derivative extraction seal is
`g3r-c2-receipt-188fcc7-ir-postprocess-20261004-prepared-a/SHA256SUMS-RUN`
(`588406ea1f51c0739afec8b16d876824fe80ed04910b15bfb78e3ba0d706bede`).
The sanitizer lane instrumented native sources; generated Eshkol ASan coverage
is not established. This source union retains main's later f32, O2 and P1
native changes. Its exact clean `62554988`/tree `52e231fb` current-main
supported fe9/f31 gate completed with launcher, Docker, pre/post pins and
normal/repeat/sanitizer gate exits zero; each mode reported 49 private receipt
and 24 stage checks, and the native predecessor reported 563. Root verified
the 486-file run seal at
`g3r-c2-receipt-main625-fe9-f31-20261004-prepared-b/SHA256SUMS-RUN`
(`2efbc98808a3efddcfb40c850924d5a392187f9f8d0f0af4c8352dab804a17b6`).
Independent review accepted the narrow compiled private receipt path after
matching all three full IR streams and the 17-body index to the reviewed
isolated run; all-path ownership is not proven.
Hosted integration checks, merge and public acceptance remain pending. This
private receipt does not implement a G3-R pair loader, live replay or resumed
continuation.

The private pair candidate at exact
`c27ebb66ba1b0f030c8bd306cda7506fa4c93b8f`/tree
`b53110d7787c54aeb31b601c40841246d33cf482` composes that
live C2/SHA receipt with the accepted in-memory G3RCV1 decoder. Its private
`g3r-c2-pair-decode-internal!` borrows the receipt, supplies only its copied
same-image SHA to the codec, closes the borrow, then atomically copies the
eight decoded data-only fields to the caller. The source fixture covers a
same-image pair, an independently valid wrong-image digest, torn companion,
short destination, and busy, forged and dead receipts. Source/static checks
pass. Independent source/test review found no implementation defect and its
one static order-check gap was repaired with a mutation case. The earlier
`99315549` compiled gate failed its combined wrong-pair state assertion; that
failure remains preserved. The repair stores borrow and digest cleanup
authority in preallocated cells across the exception handler and separates
destination, receipt status, and C2 live/busy count checks. Its exact-head
pinned fe9/f31 compiled gate passed normal, repeat and native sanitizer modes:
64 identical checks per mode with empty run/build stderr, plus 563 native
predecessor checks and 7/7 static checks. Root and independent review accepted
the bounded source and sealed result at
`g3r-c2-pair-gate-c27ebb66-20261011-prepared-a/SHA256SUMS-RUN`
(SHA-256 `236739e914a29f6f5d7f7e5a4c2e0b71674197e4c8505956e0f0c07b832921ba`).
Native sanitizer coverage does not establish generated Eshkol instrumentation.
Hosted exact-head checks and integration remain pending. This private in-memory
pair admission does not read or publish the companion file, authenticate live
model/tokenizer identity, restore parameters, replay a generator, or discharge
the remaining G3-R C2/SAVE and Wave 3 obligations.

The private idle G3-T RNG equality predicate at exact source `daca071d`
passed the pinned fe9/f31 Clang 21 gate. Its five-argument status-only entry
checks the authentic idle generator's four RNG words without allocation,
borrowing, sampling or mutation; a genuine completed manual commit may keep
its committed cache/binding and detached logits. Feature-off passed one
compiled check; normal and ASan+UBSan+LSan each passed 183 Eshkol checks with
byte-identical output and empty compiler/runtime stderr. Native typed import,
three actual G3-S/Philox reference runs and Q0/static checks passed. The runner
executed and compared a repeat, but its separate stdout was not retained.
Launcher/Docker exits and pre/post pins passed. Independent evidence review
accepted the 30-file seal
`g3r-g3t-idle-rng-equal-daca071-fe9-f31-20261003-prepared-a/SHA256SUMS-RUN`
(`7958a230f3ef2a4f86a0c12477dada4e0ccb040d55f11eb6ed42158239ab16a6`).
Hosted integration is pending. This private predicate does not authenticate a
C2 SHA receipt or pair, reconstruct a candidate, replay history, or prove
resumed generation.

The [G3-R committed-save snapshot prerequisite](g3/G3_R_COMMITTED_SAVE_SNAPSHOT_PREREQUISITE.md)
records the current-main source gap: the live G3-T owner retains policy and RNG
but no committed ordered history, origin/generated/manual partition or latched
EOS terminal state. The source-private output clone is detached and cannot
authenticate that missing history. The next bounded source slice must review
an exact same-owner copyout or registered snapshot contract and maintain the
history at prefill, manual-decode and final-generation commit boundaries under
stable leases, including explicit rejection or rollback of an idle G1 call
aborted after its P1 prefill cache commit. The bounded
[native committed-history owner leaf](g3/G3_R_COMMITTED_HISTORY_OWNER_LEAF.md)
is now ported onto this branch from the independent `0714cac5` source. It
adds feature-gated inline history and policy/RNG copyout, with pending-G1
provenance that rejects an idle post-prefill abort and manual-decode laundering.
Focused native source/core/controlled-transport tests pass locally. It does
not add Eshkol same-aggregate leases or a SAVE writer, and no file-pair
publication or resumed continuation is accepted.

The bounded [private committed-save snapshot candidate](g3/G3_R_COMMITTED_SAVE_SNAPSHOT_LEAF.md)
adds a feature-gated native same-owner copy helper and source-private Eshkol
wrapper on the accepted owner ancestry. It authenticates the registered
generator/model/raw V256 T1 aggregate, pins model parameters, borrows the A2
cache, compares committed length and policy, rejects pending G1 provenance,
and publishes only detached data after checked 136-byte staging. Focused
native normal/repeat/sanitizer and feature-off checks pass. Independent review
and the exact-`97aec234` compiled Eshkol aggregate have also passed their
bounded gates. The exact `4f2abe36` current-main combined-tree gate subsequently
passed normal/repeat/sanitizer, feature-off and Q0 checks with independent
review (`g3r-committed-save-union-4f2abe36-fe9-f31-20261012-prepared-a/SHA256SUMS-RUN`,
`c9094b09...`); PR #203 merged as `86f4eb36`. This is no SAVE admission,
file writer or replay proof.

The follow-on private aggregate candidate on `codex/g3r-committed-save-aggregate`
loads that wrapper with the exact M3/G3-T/G3-M route. A real seeded P1/G1
commit produces the same owner's policy, RNG, ordered raw history and
prompt/generated partition; the fixture checks the 136-byte destination
record against the detached result. Held A2 borrow, busy call, live foreign
model, changed policy/tokenizer, forged and stale owners, short destination,
and idle post-P1 G1 abort all reject without changing the destination.
Pinned fe9dfd Eshkol/LLVM 21 normal, repeat and ASan+UBSan+LSan runs pass 30
checks with identical stdout and empty compiler/runtime stderr; feature-off
symbol absence and Q0 isolation also pass. Independent source/tests review
found no blocker at `97aec234`/tree `fbda548f`; sealed evidence is
`g3r-committed-save-aggregate-97aec234-fe9-f31-20261012-prepared-a/SHA256SUMS-RUN`
(`cc3c5f2e...`). The real aggregate's positive route covers P1/G1; other
partitions and EOS rely on controlled native tests. The exact `4f2abe36`
combined-tree gate passed with 30 byte-identical checks in normal/repeat/
sanitizer profiles; this closes only the private snapshot prerequisite. No SAVE writer,
file-pair publication, restore, replay or resumed continuation is provided.

The reviewed [current-history held SAVE proposal](g3/G3_R_CURRENT_HISTORY_HELD_SAVE_CONTRACT.md)
now accompanies merged main. Its first bounded native prerequisite,
[the F32 bit-witness leaf](g3/G3_R_CURRENT_HISTORY_F32_WITNESS_LEAF.md),
ports exact value and absent-gradient bit baselines under the existing
fixed14 model pins. Focused normal/repeat/sanitizer and feature-off checks
pass locally. Independent source review, sealed M3T roster, O2 hold, current
G3/A2 held 17-word snapshot, compiled union and failure cuts remain gates;
this leaf adds no same-owner writer, SAVE or continuation admission.

The [current-history G3/A2 held-owner leaf](g3/G3_R_CURRENT_HISTORY_HELD_OWNER_LEAF.md)
adds source-private original-owner pins and cache borrow with a checked 17-word
committed-history image. Focused native feature-off, normal, repeat and
ASan+UBSan cuts pass. A held-copy alias repair now rejects overlap with M3
graph/logits controls and separately rostered workspace metadata as well as
foreign model owners, while admitting disjoint output; focused causal and
sanitizer cuts pass. Independent source/tests
review remains open. The O2 prerequisite has an unresolved alias finding and
is excluded from this branch.
Coordinator, post-adoption and partial-O2-claim cuts remain integration gates;
there is no SAVE or continuation admission.

The [private M3 owner-roster prerequisite](g3/G3_R_M3_OWNER_ROSTER_PREREQUISITE.md)
ports the feature-gated registry-backed fourteen-parameter/identity roster
to current main. It rejects unsealed, stale, foreign, incomplete or inconsistent
owners before copying any output. Source and focused native checks are pending
independent review; the roster alone does not pin value/gradient bits, hold O2,
or authorize a G3-R SAVE capture.

The [current-main private provider union gate](g3/G3_R_CURRENT_PRIVATE_UNION_GATE.md)
now has one independently accepted supported-host C run on exact source
`c0f747dc`, accepted C7b fe9/f31 toolchain, and eight compiled Eshkol checks.
The sealed host result is `g3r-current-private-union-run-20261013-c/host/SHA256SUMS-HOST`
(`a7932101...`); independent raw review is
`g3r-current-private-union-c-receipt-independent-review-20261013-a/SHA256SUMS-REVIEW`
(`bb7905f6...`). This closes the bounded private-union runtime prerequisite
only. The O2 issued-pointer provider, SAVE publication/replay, terminal and
public generation, and data-only continuation remain open; the current-main
source/evidence/docs union is still pending integration.
A source-only predecessor-manifest successor updates eight exact rows across
G3-S, G3-N, M3 call-guard, E3 metrics and L3S manifests for the guarded F32
witness and M3 owner-roster additions. Eight feature-off preprocessing
comparisons against the prior pinned `86f4eb36` source agree; all five checksum
gates pass and source-mutation negatives remain rejected. The affected hosted
suites are G3-S sampling, G3-N forward, native numerics and model composition.
Independent review and fresh supported full-suite CI remain integration gates;
preprocessing is not object/runtime equivalence or SAVE admission.

The proposed [G3-R fresh-candidate retirement prerequisite](g3/G3_R_FRESH_CANDIDATE_RETIREMENT_CONTRACT.md)
bounds a private, feature-gated pre-replay teardown for an unpublished
diagnostic-C2 candidate. A sealed M3T owner/initializer cannot use
construction abort, O2 has no live optimizer retire, and TR3 unenrollment
does not free native model or optimizer payloads. The contract requires
complete identity/lease/provider preflight, optimizer-before-model retirement,
sealed P1/I2 graph revocation, and separate accounting for reclaimed native
payload and retained identity tombstones. It is documentation only: no
implementation, supported release gate, full replay rollback or public API is
accepted. G3-T live-generator retirement remains a separate prerequisite for
replay failure cleanup.

The proposed [native O2 moment destroy-readiness prerequisite](g3/G3_R_O2_MOMENT_RETIRE_READINESS_CONTRACT.md)
narrows the first O2 retirement gate. The live optimizer owns 28 ordinary f32
moment tensors and its entry array, but current builder cleanup ignores tensor
destroy errors and f32 has no read-only production destroy preflight. The
contract requires registry-first identity, idle borrow/plan state and exact
backing-allocation provenance before O2 can promise an allocation-free,
fail-stop retirement tail. A feature-gated native f32 producer candidate now
records creation/clone-time backing, checks destroy readiness without a
borrow or authority change, and preflights every feature-on tensor/parameter
free against that backing before the first destructive write. Its focused
supported fe9/f31 Clang 21 normal, repeat and ASan/UBSan/LSan gate at
`637ca102` passed 451 readiness checks per mode with identical output and
empty compiler/runtime stderr. Existing feature-on storage and parameter
suites passed 1,944 and 3,153 checks. Feature-off object bytes match the
pinned baseline; the production feature-on symbol delta is only the private
readiness entry point. Independent review accepted the 114-file seal
`g3r-f32-destroy-ready-637ca102-fe9-f31-20261003-prepared-a/SHA256SUMS-RUN`
(SHA256 `dc7888d8a92067d5d201dd0b7d375a5c36c27be8f1869751018139e142fb5c56`).
The G3N, G3S, L3S, E3-METRICS and M3CG predecessor inventories pin the reviewed
native blobs; the private extension retains measured feature-off object
parity. PR #196 integrated exact independently reviewed head `e8bd168d`
after all 23 checks passed in hosted run `37165451764`; merge `50cfaa84`
retains that reviewed tree. O2 pointer admission alone cannot prove the closed
Eshkol ledger or 14 M3T/P1 associations. The O2 retire path and candidate
cleanup remain pending.

The proposed [O2 error-span provenance prerequisite](g3/G3_R_O2_ERROR_SPAN_PROVENANCE_PREREQUISITE.md)
records a concrete gap before native O2 retirement acceptance: the existing
f32 storage-overlap query follows mutable tensor descriptors and can miss a
still-owned recorded payload after descriptor corruption. A new guarded,
read-only provenance-backed span query needs independent contract and source
review before O2 may write a caller error record while preserving owned state.
The caller must independently supply a null error pointer or an aligned,
writable 264-byte record; the query proves only known-owned-span disjointness.
Hosted PR #197 native-numerics reached L3S and rejected its stale f32
predecessor checksum. The bounded repair updates that one checksum to the
already reviewed query source; provider code and gated query inputs remain
unchanged. Independent repair review and fresh hosted checks are pending.

The independently reviewed private f32 span query uses creation-time tensor
backing records and fails closed for live plan-owned arrays without immutable
extents. Exact source/test head `af987fe2` (tree `47d41967`) passed the pinned
fe9/f31 Clang 21 gate on 2026-10-04: normal, repeat and ASan/UBSan/LSan each
reported 104 query checks and 451 readiness checks, with identical output and
empty positive compile/runtime stderr. Feature-off objects match the accepted
baseline; the only new feature-on symbol is the private owned-span query.
Independent review accepted the full 164-file evidence seal
`g3r-f32-owned-span-af987fe2-fe9-f31-20261003-prepared-b/SHA256SUMS-RUN`
(SHA256 `4ef814b7e0268b8a1c2606e4e07da3e641856841208e49546173e55c7b2635e4`),
including raw dependency closures, symbols, expected private-header negatives
and pre/post pins. Current-main integration preserves all eleven gate input
blobs and updates six predecessor checksum rows for the reviewed native source
and private header. Hosted integration remains pending.

The separate feature-guarded native O2 retirement source `dc3f1e7`/tree
`6376b8c3` has independent source and actual fe9/f31 gate acceptance. Its
179-file seal
`g3r-o2-retire-dc3f1e7-fe9-f31-20261004-prepared-c/SHA256SUMS-RUN`
(`5d48b1ed9e1b07a0c0002b9b4f0bd7a21d5b7884e36d4daefc685bb0fa1a8135`)
records 1,812 checks in each normal, repeat and sanitizer mode, exact
feature-off object parity, private-only preflight/commit symbols, C++ 264-byte
error layout, and terminal fail-stop after the first destructive free. This
isolated composition with reviewed f32 query source still needs independent
integration review and updated-base hosted checks. Native O2 readiness does
not establish the closed Eshkol ledger, graph retirement, public API or full
G3-R candidate cleanup.

The preserved O2 test follow-up from `d76ad4b79` reaches the 13/15-entry
count checks without a diagnostic pointer and the duplicate-entry, same-entry
moment, and all 28 cross-entry moment alias checks with matching fixture
provenance. On main `dfd881c5d`, the host Clang 22.1.8 feature-off object,
symbol and header checks pass, and normal, repeat, and ASan/UBSan/LSan each
pass 1,935 checks. Supported exact-tree integration review and CI remain
pending. The Eshkol ledger and whole-candidate graph are still separate gates.

The proposed [G3-R P1/I2 sealed-graph retirement producer contract](g3/G3_R_P1_I2_SEALED_GRAPH_RETIREMENT_CONTRACT.md)
pins the candidate-aware preseal M3T/I2/P1 handshake and a retained exact
native P1 token roster. Graph preflight admits the candidate's exact live O2
optimizer with its retirement witness; graph commit requires that same O2
tombstone before revoking P1/I2 authority and later M3T f32 payloads. Native
P1 retained-roster admission/revocation is the first separable implementation
gate. This is documentation only; no sealed-graph revoke, candidate cleanup,
public API or full replay acceptance is implemented.

The isolated native P1 retained-roster candidate on
`codex/g3r-p1-candidate-roster` adds feature-gated candidate construction
begin, exact sealed roster retention on ordinary and prepared seal, native
identity preflight/revocation and test-only roster census. Focused host
normal/sanitizer tests and default-off object parity passed; independent
source/tests review accepted the original leaf. The runner now accepts an
explicit fresh evidence directory and retains normal/repeat/sanitizer output,
numeric run exits, compiler diagnostics, default-off parity objects/symbols,
and the expected public-role compile rejection for sealed review. This
runner-only deltas were independently reviewed. The exact code/tests head
`390851bf` (tree `74342d46`) passed the pinned fe9/f31 Clang 21 gate on
2026-10-03: normal, repeat and ASan/UBSan/LSan each returned zero and reported
19 retired tokens with identical output and empty stderr. Default-off public
and trusted objects and symbol lists matched the accepted main baseline;
the feature-on public-role build rejected with exit 1. Root independently
verified the retained 81-file evidence seal
`g3r-native-p1-roster-390851b-fe9-f31-20261003-prepared-b/SHA256SUMS-RUN`
(SHA256 `a558c496cf144b15356d6d0ef3fc487363ee1c3ae9eaba479bd37d28a2914f0f`).
Hosted exact-head CI and merge remain pending.
This native leaf cannot authenticate the Eshkol candidate ledger, M3T
parameter graph or live O2 witness; the candidate-aware I2/P1/M3T adapter
and owner teardown
remain dependent work.

The [conditional public manual tensor/facade proposal](g3/G3_G_C2_PUBLIC_MANUAL_PROPOSAL.md)
now specifies a separate diagnostic-C2 revision-3 tuple: A0's two manual
names would return newly owned authenticated CPU f32 `[1,256]` kind-3 shells,
with a distinct 1,024-byte diagnostic bit readout and typed release. It
follows the accepted fixed-profile M3 logits/readout pattern but does not
claim generic tensor interop or full A0 generality. No public implementation,
export or package is accepted; revision 2's thirteen names and artifacts
remain the installed boundary. Root independently reviewed #138 private
decode source, which merged as `bf6c284` after 23 exact-head hosted checks.
The isolated #143 source-private
[materialization candidate](g3/G3_T_MANUAL_LOGITS_MATERIALIZATION_PROPOSAL.md)
passed a pinned Ubuntu 22.04/LLVM 21 network-none full Eshkol runner at
`a22572e` / tree `2834a68`: 47,358 identical normal/repeat/sanitizer checks,
Q0 4/4 and closed-source checks. Its focused native gate passed 47 identical
checks, with exact feature-on/off private-symbol delta. Commands and logs
are sealed under `g3t-logits-materialize-pinned-a22572e-20260928/`
(`SEAL.sha256` `980c7e46...`). #143 merged into `main` as `9e1ee516` after
23/23 hosted checks (run 36434951609). An isolated revision-3 candidate now
builds the separate 40-source, 53-native-entry, five-provider, eight-facade
manual tuple. Measured inventories are 103 boxed exports, 109 definitions,
109 public-name strings and 166 undefined symbols. Pinned Ubuntu 22.04/LLVM
21 network-none builds produce byte-identical objects through direct,
official and sequential default routes. Fresh-cache installed AOT normal and
repeat compare all 256 P1, T1-backed P2 and one-step decode logit words with
independent M3 output; testing-closure normal/repeat/ASan+UBSan+LSan also
checks independent M3T K/V and masks, owner lifetime, malformed shapes,
borrow and precommit rollback. Sequential v1→v2→v3 default builds preserve
both predecessor objects, archives and facades byte-identically. Evidence is
under `g3g-manual-r3-candidate-20260928/`. Independent source review and
hosted exact-head integration remain required; revision 2 remains the
accepted installed boundary. Generic I2 interop, N>1, P2/repeated decode,
resume and CLI are deferred.

Independent review requested a narrower revision-3 negative closure. Its
testing-only facade fixture now asserts public E1 operation/category/details
for P2 non-byte inline IDs, P2 inline/stored divergence, decode divergence,
and corrupt authenticated kind-3 storage, with predecessor result/cache/pins
unchanged. The exact-source inherited materialization probe asserts malformed
I2 shape, stride and storage return native internal/invariant and leave copy
destination bytes untouched. Device and layout cannot be mutated in this
fixture: `et_f32_tensor_borrow_begin_v1` builds both as fixed literals, the
tensor stores neither field, and the public kind-3 shell exposes no generic
I2 write. Follow-up evidence is under `g3g-manual-r3-negative-final-20260928/`;
independent re-review and hosted exact-head integration remain pending.

The isolated Eshkol F32 numeric safety leaf `5091032b`/tree `71f6897` is
reviewed and composed onto the provisional compiler/runtime line at
`8b937b67`, with roadmap `95630bc6`. Native LCM and VM GCD/LCM/modulo/
quotient reject F32 before unsafe or unreviewed integer-domain paths; the
supported focused Release and sanitizer gates each pass 6/6 on the combined
source. Root sealed the combined logs at
`f32-integer-rational-combined-8b937b67-20260925/SHA256SUMS`
(`89fe8f98...`). The reviewed VM modulo/quotient parity leaf
`b9f90ec9`/tree `90c0a2c` is composed byte-identically on that line at
`527f9fb1`, roadmap `837b7677`: stored DOUBLE paths now match native
floored-modulo and truncated-quotient values/result kinds, and direct/stored
VM canonical F32 uses the checked inexact route. All-INT64/bignum controls
remain pinned; exact-tree Release and sanitizer gates each pass 8/8,
sealed `f32-modulo-quotient-parity-20260924/SHA256SUMS` (`6f9b0041...`).
The exact-base VM inexact remainder-zero correction `b74ab5f`/tree `fa2e455`
is composed byte-identically at `8afd55e`: VM direct/stored F64 and canonical
F32 now raise a catchable error on ±0 divisor like native, while exact
INT64/bignum zero retains its historical fatal VM boundary. Pinned Release
and ASan+UBSan+LSan focused gates each pass 10/10; root verified
`f32-remainder-zero-parity-20260924/SHA256SUMS` (`7e8f6f29...`). The
two-commit `numerator` successor `17289866`/`31ed68f2` is composed
byte-identically at `7bd9cbb7`/`b143176f`; `4e483c89` corrects a stale
inventory row. The VM now matches native non-rational result kinds without
unsafe float-to-int conversion, while native and VM direct/stored canonical
F32 return the checked inexact DOUBLE promotion. Independent pinned Release
and ASan+UBSan+LSan focused tests each pass 7/7 across ABI, VM and AOT/JIT
O0/O2; root verified `f32-numerator-parity-31ed68f2-20260924/SHA256SUMS`
(`3a3999de...`). This is native compatibility, not full R7RS inexact
fraction semantics. GCD/LCM integer-domain policy, other operation gaps,
whole-F32 acceptance and the transformer runtime repin remain pending.
The sealed no-change `gcd`/`lcm` audit on provisional Eshkol `4e483c89`
found that native direct/stored DOUBLE GCD already disagree, both native
and VM truncate fractional DOUBLE inputs, bignum paths diverge, and VM
sanitizer catches an out-of-range float-to-int cast at `gcd 1e300 4.0`.
F32 remains explicitly rejected on these operations until the non-F32
integer domain, result kind, direct/stored parity, and overflow contract
are repaired. Root verified
`f32-gcd-lcm-domain-blocker-4e483c89-20260924/SHA256SUMS`
(`5aa474e5...`). The bounded VM safety prerequisite `46e97186`/tree
`21cf93e` is composed byte-identically on the provisional runtime line
at `312af5e0`: VM direct/stored GCD/LCM now raise catchable errors before
coercing invalid types, fractional/nonfinite/out-of-range DOUBLE,
`INT64_MIN`, unsupported bignums, or overflowing LCM. Valid supported
INT64 behavior and F32 refusal remain; independent pinned Release and
ASan+UBSan+LSan focused gates each pass 2/2. Root verified
`f32-vm-gcd-lcm-guards-46e97186-20260924/SHA256SUMS`
(`b56b0c32...`). Native parity, wide integer semantics and inexact result
kind remain open. The bounded native safety leaf `fcfb14a6`/tree `f31d63f`
is composed byte-identically on the provisional runtime line at
`09e65bf8`. Raw, tagged/stored, and dual-primal GCD/LCM reject invalid
DOUBLE/type/magnitude before conversion, integral stored GCD no longer
fabricates zero, and LCM rejects int64 overflow. Independent pinned
Release and ASan+UBSan+LSan JIT/AOT O0/O2 source matrices pass, as do the
four host-bit F32 route tests in each build; root verified
`f32-native-gcd-lcm-guards-fcfb14a6-20260924/SHA256SUMS`
(`1ce5f97c...`). The subsequent VM exact-wide GCD leaf
`95697c0f`/tree `985b003a` is composed byte-identically on the provisional
runtime line at `f748077a`. VM binary direct/stored GCD now uses the
existing bignum kernel for all-exact INT64/bignum operands, normalizing a
fitting answer back to INT64; mixed wide/inexact operands explicitly reject.
Independent pinned Release and ASan+UBSan+LSan CTest each pass 4/4, with
worker JIT/AOT O0/O2 parity in both builds. Root verified
`f32-gcd-lcm-result-contract-95697c0f-20260924/SHA256SUMS`
(`3487a9c3...`). The bounded non-F32 result-kind leaf `e460d26f`/tree
`8bf82ecd` is composed byte-identically at provisional Eshkol `861f4398`:
accepted integral DOUBLE GCD/LCM now yields inexact DOUBLE across native/VM
direct/stored routes, while exact INT/bignum stays exact. Both substrates
reject mixed bignum/DOUBLE GCD, including the huge-integer/zero case that
previously split into NaN versus infinity. Root's pinned Release and
ASan+UBSan+LSan focused CTest each pass 8/8; worker source JIT/AOT O0/O2
matrices pass 16/16. Root verified
`f32-gcd-lcm-inexact-result-e460d26f-20260925/SHA256SUMS`
(`4e824bea...`). The reviewed exact-wide LCM leaf `4e7f26bd`/tree
`5af729e` is composed byte-identically at provisional Eshkol `e8fbb90b`.
Native tagged and VM binary direct/stored routes now compute exact
INT64/bignum LCM for all-exact inputs with a wide peer, including zero,
negative values, and INT64_MIN mixed with 2^70; a missing native tagged
INT64/INT64 comparison case is repaired. Worker pinned Release and
ASan+UBSan+LSan focused CTest each pass 8/8, with 16 native JIT/AOT O0/O2
fixture executions. Root reviewed the source, verified the exact-tree seal
`f32-exact-wide-lcm-4e7f26bd-20260925/SHA256SUMS` (`9ab09ac5...`), and
repeated both pinned focused CTest groups at 8/8. INT64-only overflow still
rejects, mixed wide/DOUBLE and F32 still reject, and allocation faults were
not injected. At that exact LCM commit, native/VM arity and AD policy,
whole-F32 acceptance, and transformer runtime repin remained pending.
The bounded non-F32 variadic/AD prerequisite `065766e0` then `c8069863`/tree
`f888ff27` is composed byte-identically at provisional Eshkol `d432dc11`.
Native stored and VM direct/stored GCD/LCM now accept zero, one, and three or
more operands without truncation; native duals explicitly reject instead of
fabricating a zero tangent. The first-class native wrapper reads the complete
16-byte tagged cons car at offset zero. Root's merged pinned LLVM21 Release
and ASan+UBSan+LSan focused CTest each pass 17/17, plus six native JIT O0/O2
fixtures in each mode. Evidence is sealed at
`f32-gcd-lcm-root-d432dc11-20260925/SHA256SUMS` (`0eed9b20...`). Canonical
F32 is still rejected; all-INT64 `INT64_MIN`, mixed wide/inexact, reverse-tape
AD-node policy, whole-F32 acceptance, and transformer repin remain open.
The bounded canonical F32 GCD/LCM admission `8cb2c0d8` and root correction
`58cc9a3f` are composed on the provisional Eshkol branch at `e459fbab`/tree
`d1da01d`. Native JIT/AOT and VM direct/stored routes accept finite integral
F32 within the signed-int64 magnitude domain and return inexact DOUBLE;
fractional, nonfinite, out-of-range, malformed, mixed exact-wide/inexact, and
AD inputs reject. The root correction removes two hidden zero fallbacks when
F32 promotion cannot be emitted. Root's pinned LLVM21 Release and
ASan+UBSan+LSan focused CTest pass 16/16 each; the sanitizer runtime tests
retain leak detection, while AOT fixture compilation disables it for known
frontend parser allocations. Evidence is sealed at
`f32-gcd-lcm-root-e459fbab-20260925/SHA256SUMS` (`1a2b3551...`). Broader
Eshkol CI and the transformer runtime repin remain pending.

The independently reviewed [TR3-C private snapshot lease authority](TR3_C_SNAPSHOT_LEASE_AUTHORITY.md)
`00d17cb`/tree `00a0091` is integrated as identical runtime/test source at
`c35bf99`. Exact-parent enter/recheck/abort/finish uses existing trainer slot 4;
supported f31 strict O0 AOT and 110 runtime checks with a 1,024-iteration
zero-growth horizon pass. Root verified
`tr3-c-snapshot-lease-00d17cb-20260924/SHA256SUMS` (`c2a64b13...`), and
merged source contracts pass 26/26. The independently reviewed
[private snapshot composer](TR3_C_SNAPSHOT_COMPOSER.md) is integrated from
`4534b21`/tree `d5cad25` with genuine P1/O2/D2/X1/C2 seams, request-led
ownership transfer, ordered failure cleanup, source preservation, and retry.
Root verified `tr3-c-snapshot-composer-final-4534b21/SHA256SUMS`
(`3cf350f...`), 18/18 focused source and lease contracts, and pinned f31
strict O0 AOT runtime with 27 checks and 42 tensors. Public trainer state,
serialization, restore invocation and resume acceptance remain pending.

The [TR3-C private root closure](TR3_C_PRIVATE_ROOT.md) now source-composes the
accepted lease, snapshot, C2 SAVE/LOAD and result-cell restore under one
identity. Its pinned internal-object gate fixes the 46-source/334-undefined
boundary and exercises a real construct/snapshot/file/restore continuation.
The canonical shared-library package path still fails in the pinned compiler
at `Tail transfer: no public entry` for accepted private functions; bridge,
localization and public trainer construction remain blocked on that boundary.
The documented private `--shared-lib -c` object flavor compiles the same root
with an exact 46-source/2,593-defined/330-undefined boundary and no public
trainer or C ABI thunk. A focused negative gate reproduces all 52 linked-mode
tail-transfer failures. The pinned compiler must bind each tail-body forwarder
to its renamed internal implementation before a C-callable package can be
admitted; public trainer and resume claims remain pending.
The reviewed isolated Eshkol `97c40c9d` fix now permits a
[linked private TR3 package boundary](TR3_C_LINKED_PRIVATE_PACKAGE.md) without
changing the transformer pin. The bounded gate composes the accepted 46-source
root and exact 29-object/66-path native closure, localizes all but the
versioned private initializer bridge, links with no unresolved trusted
authority, and rejects hostile external links to the raw initializer and
private TR3/native symbols. Its linked `.so` now owns the AOT-style
shared-arena setup and E1B-style exception/parallel scope; real `dlopen`
invocation and repeat pass. An injected initializer fixture proves failure
status, raised-value and handler cleanup, reentrant busy, and retry. Real TR3
initializer failure retention is unmeasured, and no C-callable trainer bridge
is accepted; public trainer and resume acceptance remain pending. The
source `4675500`/tree `b5bd6d0` is integrated byte-identically at `675f1de`;
root verified `tr3-dynamic-init-bridge-4675500-20260924/SHA256SUMS`
(`0bf88f01...`) and exact integrated source blobs.
The [private C trainer entry audit](TR3_C_PRIVATE_TRAINER_ENTRY_BLOCKER.md)
finds the real five-operand lease constructor in the compiled root, but no
same-package C producer for its operands. The
[private lease-unenroll seam](TR3_C_PRIVATE_LEASE_UNENROLL.md) removes one
authenticated idle trainer record and returns its five receivers to their
callers without destroying them. A C construct/handle contract remains
pending; no public trainer or resume claim follows from unenrollment.
The follow-on [producer/ownership decision](TR3_C_PRIVATE_TRAINER_ENTRY_BLOCKER.md#producer-and-c-ownership-decision-at-ccf1ab4)
maps all five genuine X1/T2/D2/M3T/O2 source producers. Their separate
contracts do not define one data-only C request, child ownership/cleanup, or
trainer handle/status ABI; CLI3 deliberately leaves `pretrain` flags undefined.
The linked package therefore retains only its initializer export until those
contracts are accepted.
The [private factory/close contract](TR3_C_PRIVATE_FACTORY_CONTRACT.md)
specifies a one-attempt data-only request, X1-derived M3T seed, D2 corpus
identity, fixed O2 paths, failure retention and exact C handle/status behavior.
The isolated implementation now composes authentic same-package producers
through candidate-only `tr3_c_private_factory_root.esk`; the production root
and initializer-only export manifest remain unchanged. On `b0cd341`, the
production linked gate passes its exact 46-source/29-native boundary with two
dynamic-defined symbols (`tr3-linked-production-b0cd341-20260925`), while
the candidate linked gate passes 48-source/30-native construction, lifecycle,
negative probes and four candidate dynamic-defined symbols
(`tr3-factory-candidate-b0cd341-20260925`). Both evidence sets are sealed.
The distinct production `--emit-object` and `--shared-lib -c` gates pass on
`436efad` after exact P1 hash-symbol repins; the latter also pins three
preexisting lease-unenrollment definitions and retains its expected linked
tail-transfer negative. Sealed evidence is `tr3-private-object-436efad-20260925`
and `tr3-private-mode-436efad-20260925`.
The bounded `28cc85a` candidate linked rerun now proves a valid-X1 fixed
profile rejection (`unsupported/X1`), create/close at both X1 seeds 1729 and
2718 through M3T's native initializer-seed check, and an early D2 batch-limit
cut (`invalid-argument/D2`) before filesystem access. Exact symbols and the
candidate export boundary stay unchanged; sealed evidence is
`tr3-factory-profile-seed-d2-28cc85a-20260925`. Model-state bytes and
independent T2 fault injection were not observed in that gate. The focused
`b076f25` candidate gate uses an independently valid D1 corpus with a different T2
fingerprint and correct digest, then proves authenticated
`invalid-argument/D2/raised-e1`, a null handle, consumed attempt, and rejected
close. Successful close through a copied exact handle returns `ok`; repeated
close sees the tombstone. Exact symbols/exports remain unchanged; sealed
evidence is `tr3-factory-tokenizer-mismatch-b076f25-20260925`. The follow-on
`4911711` linked fault probe denies a real T2 arena vector allocation and
observes `internal/T2/raised-e1` with no D2 open. Its separate M3T initializer
allocation cut occurs after one D2 native open, then observes one close and
live count zero. Both return a null handle, consume the attempt and reject
close on the absent handle. This proves D2 native control cleanup, not physical
arena reclamation; the pinned factory harness has no sanitizer mode. Sealed
evidence is `tr3-factory-fault-4911711-20260925` (`eff4c19e2...`). The
`e97c3ea` linked test variant proves a genuine O2 native allocation failure
(`internal/O2/raised-e1`), a real lease-stage arena denial
(`internal/lease/foreign-exception`), and D2 cleanup-failure precedence after
an active borrowed batch makes native close refuse. The latter returns
`internal/M3T-initializer/cleanup-failed` with the first `internal` category
preserved and D2 still live. Successful alias close leaves all six existing
source-root children and D2/O2 native receivers live; an exact repeated close
sees the handle tombstone. Evidence is sealed at
`tr3-factory-o2-lease-cleanup-e97c3ea-20260925` (`82c16e57...`). The `779a4f3`
test uses the accepted native D2 idle preflight to
return authenticated `invalid-state/lease/raised-e1` with D2 cleanup and no
handle. The same unborrowed batch makes close return `invalid-state/close/busy`
without consuming the handle; native release permits close retry and exact
repeat-close tombstone. Sealed evidence is `tr3-factory-busy-779a4f3-20260925`
(`e007ee61...`). Other producer cuts, broader E1 categories, other busy paths,
and an exact merged-union gate remain pending.
The test-only M3T model allocation cut now passes the linked gate:
`internal/M3T-model/raised-e1` after an initializer was retained, with D2
closed and no model published. The full pinned `0a5d1d6` run preserves the
exact symbol boundary; evidence is sealed at
`tr3-factory-model-259f58c-20260925` (`300b1a8b...`).
Root independently reviewed the prior bridge, source wrapper, linked scripts,
fixtures, runtime lifetime and sealed evidence without finding a
blocker. Public trainer/resume status is unchanged.
The [versioned public trainer facet](TR3_PUBLIC_INSTALLED_FACET.md) is
integrated at `7065a13`: canonical `transformer.trainer` adds A0
`trainer-create`
and `trainer-release!` to C2 `trainer-state-release!` only with one new
same-registry TR3 aggregate. The C2 archive stays paired with its exact
pre-TR3 trainer facade, copied into the C2 artifact and selected by the C2
public gate. On `57ca36b`, the full C2 package/public gate passed its
81-global/75-export/81-string boundary and byte-identical rebuilds; the
TR3 installed linked gate passed a 49-source/30-native/22-export boundary
and public trainer caller. Both evidence sets are sealed at
`tr3-public-installed-c2-57ca36b-20260925` and
`tr3-public-installed-linked-57ca36b-20260925`. Ordinary
installed operand producers, step/train/evaluate, state/load and resume
remain outside this facet.
The TR3 installed X1 leaf integrated at `d9799c1` adds the unchanged
six-operation `transformer.config` facade to that same aggregate: parse/resolve were
already present, while validate/canonical/fingerprint/ref receive reviewed
same-package boxed wrappers and private renames. The linked public caller
references all six X1 C entries and the trainer facet; the gate and
exact package measurements passed on `f3827a4` with 49 Eshkol sources,
30 native objects, 69 native paths, 26 exports and 173 undefined symbols.
The poisoned public caller passed all six X1 operations, malformed/forged
negatives and authentic resolved-to-trainer construction. Sealed evidence is
`tr3-public-x1-linked-f3827a4-20260925`. That X1 gate preceded the
T2 and D1/D2 facets below; M3T/P1/O2 installed producers remain separate.
The T2 operand leaf integrated at `189d6ca` adds the unchanged eight-method
`transformer.tokenizer` facade to the same TR3 aggregate. The seven newly
wrapped T2 operations reuse accepted same-package implementations; the
installed caller constructs a byte tokenizer, round-trips bytes, checks
accessors and typed forged-policy load/save failures, then passes that
receiver to `trainer-create`. Successful load/save awaits an installed
same-aggregate C1 policy producer. At the T2 gate, D2/M3T/P1/O2 were
test-local. The pinned `bd5dc8f` linked gate passed with 49 Eshkol sources,
30 native objects, 69 native paths, 4,156 raw definitions, 33 exports and 173
undefined symbols. The poisoned public caller passed with empty stderr;
`tr3-public-t2-linked-bd5dc8f-20260925/SHA256SUMS` is verified.
The D1/D2 installed leaf integrated at `b744e66` copies the unchanged canonical
`transformer.data` facade into the same aggregate, bringing its eight D1
corpus methods and eleven D2 dataset/batch methods through accepted private
renames and boxed wrappers. The caller writes/validates a D1 corpus, opens
and exercises D2 with its installed tokenizer, then passes that authentic
dataset to `trainer-create`. M3T/P1/O2 stay test-local; exact linked
measurements passed on `1a44e42`: 49 Eshkol sources, 30 native objects,
70 native paths, 4,171 raw definitions, 48 exports and 173 undefined
symbols. The poisoned caller passed with empty stderr; sealed evidence is
`tr3-public-d2-linked-1a44e42-20260925/SHA256SUMS`.
The isolated M3T operand facet adds the unchanged 38-entry
`transformer.diagnostic_transport` facade to the same registry-owning aggregate.
The existing initializer/model producer exports gain the other 36 reviewed
same-package boxed operations and private renames. Its ordinary caller uses
the installed facade for model construction, profile and successor initializer,
and checks forged model/initializer identities before the existing live
trainer lease/release cases. The pinned linked gate passed on `df584de` with
49 Eshkol sources, 30 native objects, 84 localized exports, 173 undefined
runtime symbols, and empty poisoned-caller stderr; all files in
`/home/gabe/.codex/evidence/eshkol-transformer/tr3-public-m3t-df584de-20260927/SHA256SUMS` verify. P1 and O2 construction
remain test-local until
their complete canonical facades are installed; this facet makes no public
step/train/evaluate or resume claim.
The stacked P1/O2 installed operand facet adds the unchanged 18-operation
`transformer.module` and six-operation `transformer.optim` facades to the
same aggregate. It reuses the four existing producer exports and adds only
the 20 missing accepted boxed operations/private renames. The ordinary caller
imports both facades, constructs P1 parameters and O2 optimizer from the
installed M3T model, then passes all five installed operands to
`trainer-create`. Forged P1 module/tree and O2 optimizer identities, released
P1/O2 snapshots, and the existing overlapping/busy/repeated trainer release
cases pass. The pinned linked gate on `cd9f6b5`/tree `d52bf931` passed with
49 Eshkol sources, 30 native objects, 104 localized exports, 173 undefined
runtime symbols and empty poisoned-caller stderr; all files under
`/home/gabe/.codex/evidence/eshkol-transformer/tr3-public-operands-cd9f6b5-20260927/SHA256SUMS`
verify. This is an installed construction/lease facet; public step, train,
evaluate, state/load and resume remain separate work.
The successor Eshkol `fe9dfd5` DD-10 import rules exposed missing direct
private imports in the pre-facet installed root. The bounded compatibility
repair declares the existing X1, P1, and C1 dependencies at their consumers;
the P1 trusted generator and structural checks admit exactly one additional
private `p1-trusted-surface` provide while retaining the inherited public
manifest and closure digests. Versioned fe9 source-order and undefined-runtime
symbol manifests preserve the earlier 81298 package tuple and its exact
manifests. `scripts/test-tr3-public-installed-linked.sh` selects the exact
fe9 closure only with `TR3_PUBLIC_INSTALLED_RUNTIME_PIN=fe9` and verifies the
successor compiler/tree, runner, archive and image pins. The pinned strict
source and linked poisoned public-caller gate passed on the pre-facet fe9
tree with 49 sources, 30 native objects and 48 exports. The combined current
installed facet also passed with 49 sources, 30 native objects, 104 exports
and 175 undefined symbols; its 103-artifact seal is under
`tr3-public-installed-fe9-combined-5fc65a0-20260928/SHA256SUMS`.
The installed linked runner now reads each native symbol difference. Both
replacement-object sets passed the pinned comparison, and localizing one
required symbol was rejected. The complete linked gate still needs a fresh
run with this assertion. Public trainer step and metrics API remain separate
gates.
The source-private TR3 step metrics authority now stages a ten-slot record
alongside the lease root and fail-stops on postcommit authority divergence.
On the exact fe9/LLVM21 pin, `scripts/test-tr3-private-metrics.sh` passes 30
runtime checks, vector and promotion allocation denial, and the exit-134
fail-stop probe. Retention measures 336 incremental arena bytes per published
record from 1,024 to 8,192 records; 1,024 rejected staging attempts add
15,679,432 bytes including error delivery. The installed linked gate passes
with 50 sources, 30 native objects, 48 exports, 175 undefined symbols, and
a poisoned public caller on the pre-facet tree. Sealed evidence is under
`tr3-private-metrics-fe9-201331e-20260928/SHA256SUMS` and
`tr3-public-installed-metrics-fe9-201331e-20260928/SHA256SUMS`.
The combined current installed facet passed an exact fe9 metrics linked gate
on `d7ac4d8`/tree `6e0bf4e`: 50 sources, 30 native objects, 104 exports,
175 undefined symbols, and a poisoned caller with empty stderr. Its 103
artifacts verify under
`tr3-public-installed-metrics-combined-d7ac4d8-20260928/SHA256SUMS`
(`bc5a7a97...`). The focused exact-tree gate also passed 30 runtime checks,
allocation denial, fail-stop exit 134 and the 336-byte retention measurement;
its 35 artifacts verify under
`tr3-private-metrics-fe9-combined-d7ac4d8-20260928/SHA256SUMS`
(`2e8667ac...`). The bounded public `metrics-ref` step-record reader is now a
separate candidate: it authenticates the private authority, preserves exact
i64 counters, and converts stored binary32 words through the accepted runtime
f32 scalar ABI. Its focused private and linked installed gates pass on
`f7173b4`/tree `cdacf555`: 42 runtime checks and a 50-source/30-native,
105-global/176-undefined linked package with an authentic same-aggregate
step producer and exact f32 bit probe. Evidence is sealed under
`tr3-public-metrics-ref-private-f7173b4-20260928/SHA256SUMS` and
`tr3-public-metrics-ref-installed-f7173b4-20260928/SHA256SUMS`.
The bounded public `trainer-step!` candidate at `7d1cb74`/tree `e61c4e31`
composes the accepted private finite-D2 step, prepares immutable metrics
before the first parameter write, and returns a public token readable by
`metrics-ref`. Its pinned fe9 linked gate passed with 56 Eshkol sources,
31 native objects, 106 globals and 176 undefined symbols. The poisoned
ordinary caller, authentic two-update A=2 step/fault-cut caller, f32-control
unit and bridge unit passed with empty stderr and exact f32 bits. The 127-file
seal is `tr3-public-step-linked-7d1cb74-20260928/SHA256SUMS` (`cf661c12...`).
A separate same-registry synthetic publication probe measured 336 incremental
arena bytes/result between 1,024 and 8,192 records and read the oldest token
through public `metrics-ref`; its eight-file seal is
`tr3-public-step-retention-7d1cb74-20260928/SHA256SUMS` (`2b906127...`).
The synthetic probe is not an 8,192-update training trajectory. The step
candidate is stacked on the public metrics reader; hosted integration,
train/evaluate adapters and exact resume remain pending.
The bounded installed `trainer-stop-policy` facet adds an immutable
same-aggregate policy identity and private authenticated validation seam.
Each limit is `#f` or an exact positive signed i64 and at least one is set.
The pinned fe9 linked gate passes with 57 Eshkol sources, 31 native objects,
107 localized global definitions and 176 undefined runtime symbols. Its
ordinary caller checks E1 field details and malformed values; the private
same-aggregate probe rejects forged identities and proves returned field
copies cannot mutate policy authority. The evidence seal is at
`/home/gabe/.codex/evidence/eshkol-transformer/tr3-stop-policy-public-20260928/SHA256SUMS`.
The same-aggregate retention witness validates the oldest policy after 8,192
public constructions and checks every retained six-slot record contains only
the tag, self-reference, opaque error token, and three scalar limits: no native
or model graph owner is retained. With caller wrapper storage confined to short
regions, the pinned fe9 arena grows by exactly 224 bytes per policy across
both 1,023 and 7,168 additional constructions. Policies have process-lifetime
roots and no release operation or fixed count cap; memory use therefore grows
linearly with distinct policies until the process arena limit. The focused
gate also rejects an exact limit above signed i64. Its sealed witness is at
`/home/gabe/.codex/evidence/eshkol-transformer/tr3-stop-policy-retention-20260928/SHA256SUMS`.
The bounded finite-D2 public `trainer-train!` candidate composes the private
step transaction and same-aggregate stop policy. Token, update, and epoch
thresholds are invocation deltas measured from counters captured at entry,
as required by the earlier accepted CLI3 contract; global O2 and checkpoint
counters continue. Positive limits are checked after each committed update.
One summary is staged before work, and each candidate physical binary32
weighted numerator/weight and invocation-delta counters is checked before the
private step's first parameter write. A later failed step rolls back only that
step; earlier commits remain, and no partial summary is published. Train
summaries have disjoint `loss`, `mask-weight`, `tokens`, `updates`, `epochs`
keys in the sole metrics registry; existing step tokens retain their schema.
The prior `64a59ff` candidate and seal proved cumulative-limit behavior and
an equal-weight two-update reduction; those semantics are superseded by the
clean `e7041cd` invocation-delta candidate. Its pinned fe9/LLVM21 linked
gate passes with 58 Eshkol sources, 108 globals, 176 undefined symbols and
133 verified artifacts at
`/home/gabe/.codex/evidence/eshkol-transformer/tr3-train-unequal-delta-e7041cd-20260928/SHA256SUMS`
(`d66b78ed...`). Repeated calls with nonzero global counters exercise all
three delta limits. A genuine six-token D2 fixture produces physical update
weights 4 then 3; separately captured public step observations independently
reduce in order to train loss word `1085208079` at weight 7, distinct from
mean-of-means word `1085173978`. The test-only metrics-root inspection shows
one published summary and no retained per-step results for that train call;
the later-step failure publishes no summary. The pinned PyTorch reference
differs by one ULP on the fourth post-update numerator and is checked using
the accepted post-update tolerance, not treated as an exact native oracle.
The bounded fixed-profile train path is merged through PR #161 (`221cc6ae`)
after independent source/test review and 23/23 exact-head hosted checks;
wider profiles remain pending.
The independently approved [explicit interruption contract](TR3_EXPLICIT_INTERRUPT_PROPOSAL.md)
adds a bounded optional same-thread predicate to public `trainer-train!`.
Its public checkpoint and fresh-process composition passed the pinned fe9
linked gate and independent source/test review at `efd23d0`, then merged
through PR #161 after 23/23 exact-head hosted checks.

The bounded public `trainer-state` / `trainer-load-state!` candidate uses the
accepted same-registry TR3-C snapshot and joint-restore entries with private
rooted result cells. A genuine installed fixed-profile caller creates and
releases a detached C2 state, restores an advanced trainer, repeats the next
step, and rejects forged, dead, busy, and authentic X1 run-seed mismatch cases.
The pinned fe9 full linked gate passed before two test-only caller extensions;
its archive is sealed at
`/home/gabe/.codex/evidence/eshkol-transformer/tr3-public-state-load-d50ea6e-20260928/SHA256SUMS`.
The changed ordinary caller and exact f32-bit replay caller pass against that
byte-identified unchanged archive, sealed respectively at
`tr3-public-state-load-mismatch-final-d50ea6e-20260928/SHA256SUMS` and
`tr3-public-state-load-replay-d50ea6e-20260928/SHA256SUMS` under the same
evidence root. A full final-test-tree rerun completed fe9 source compilation
but exited 143 during LLVM object emission; it is not an acceptance run.
The focused TR3-C private load-entry gate compiled, then its unchanged base
joint-restore fixture raised an unhandled user exception before the load-entry
suffix; both failures are retained at
`tr3-public-state-load-private-d50ea6e-20260928/` under that evidence root.
That gate was still selecting the historical 81298 runner, whose closure
environment packing differs from the merged fe9 D2 native check. The
test-only gate now pins the same fe9 compiler tree, runner, runtime archive,
and image as the public installed gate. On the unchanged joint and load-entry
fixtures it passes 67 joint and 137 load-entry checks, including rollback and
exact 42-image restore; evidence is sealed at
`tr3-private-load-fe9-4232666-20260928/SHA256SUMS` under the same root.
Full public exact-resume acceptance, public checkpoint integration, and
independent review remain pending.

An isolated state/train composition candidate combines the public snapshot and
atomic load entries with invocation-delta `trainer-train!` in the same installed
facade, bridge, private root, and symbol/source inventories. The ordinary
caller restores and repeats its next step before exercising train summaries.
Merge conflict, shell/Python syntax, and static package-inventory checks passed
at `55b0f57`; subsequent independent review and the supported fe9 linked gate
passed for that state/train tree.

The bounded installed `trainer-evaluate!` candidate at `9778097`/tree
`2d42c096` composes the accepted E3 evaluator with the same TR3/D2/T2/M3T
aggregate. A private lease witness authenticates the T2-held T1 raw-byte core
at trainer creation without narrowing existing trainer creation; evaluation
admits only a distinct authentic validation dataset with matching V256 D1/D2
identity and E3's fixed traversal profile. E3 restores the validation cursor
and model mode on success and failure, while TR3 publishes exact f32 loss and
mask-weight words and i64 token/batch counters through the sole metrics root.
The pinned fe9 linked gate passed with 64 Eshkol sources, 33 native objects,
108 global definitions and 176 undefined runtime symbols. Its poisoned public
callers cover forged and busy receivers, cursor rollback, repeat publication,
exact accepted E3 loss/weight words and counts, EOS rollback, and retained old
metrics; the existing exact step and bridge checks remain green. The native
gate proves E3's M3/M3T replacements retain every installed defined symbol
and rejects predecessor objects in the link. Its 161-file evidence seal is
`/home/gabe/.codex/evidence/eshkol-transformer/tr3-public-evaluate-20260928-b/SHA256SUMS`
(`9c3257c2...`). The E3 profile remains fixed to N1/T2/V256/D4; that isolated
leaf does not establish wider D2 or three-facet resume composition.

An isolated state/train/evaluate candidate now keeps all three entries in the
same registry-owning package. Its ordinary caller evaluates a held-out dataset,
restores and repeats a training step, then trains with invocation-delta limits
while old evaluation metrics remain readable. The combined fe9 linked gate,
independent source review and wider resume proof remain pending.

The bounded public checkpoint packaging candidate composes the unchanged C2
policy, inspect, metadata, load, save, and release entries with the accepted K2
capability facade in the same TR3 installed aggregate. The installed caller
saves a genuine `trainer-state` result, rejects forged state/report inputs,
loads a detached owner with its verified report, saves byte-identical C2 bytes,
and restores the advanced trainer for the same next numerical update. The
supported fe9 linked gate passed on the reviewed #151 head with 58 Eshkol
sources, 31 native objects, 126 public exports, and 176 undefined runtime
symbols. The final-head evidence
is sealed at `tr3-public-checkpoint-package-20260928/final-head/SHA256SUMS`
(`bb34292b...`) under the project evidence root. This is a candidate
pending integration with the state/train composition and its linked fe9 gate;
it does not claim the wider full-trajectory or fresh-process resume acceptance
gate.

The bounded [public fresh-process resume witness](TR3_PUBLIC_FRESH_RESUME.md)
now runs an ordinary installed-facade caller in separate baseline, checkpoint
producer, and receiver processes for `A=1,2,3`, `K=1`, and a three-update
suffix crossing finite D2 EOS. On the exact #151 base `f85871a`, the supported
fe9 linked gate passes all nine processes, bit-identical public step metrics,
all K/restore/suffix canonical C2 byte comparisons, and corrupt-load and
config-mismatch receiver-preservation negatives. Its 208-file evidence seal
is `tr3-public-fresh-resume-f85871a-20260928-a/SHA256SUMS` (`c9acf59f...`).
The follow-up public fixture uses accepted O2 linear W=2/T=6/R=0.1. A fresh
supported fe9 rerun passes the same nine-process and 15 continuation C2
comparisons, with distinct successive C2 files and four distinct public f32
loss words per accumulation profile. Its 209-file evidence seal is
`tr3-public-fresh-resume-linear-4218b84-20260928-a/SHA256SUMS`
(`252053a8...`); the predecessor constant-schedule seal is preserved.
The separate reviewed private factor gate directly measures the four changing
effective rates. The public API has no factor, moment, RNG-word, or epoch-start
accessor; the fixed no-dropout trainer does not advance RNG counters. This
test-only follow-up awaits narrow independent review and integration.
The combined train-interrupt candidate composes reviewed public C2 resume
and the explicit same-thread interrupt callback on the merged #149/C2 base.
Its installed caller now runs an uninterrupted four-update `trainer-train!`
path, a caller-acknowledged interrupt after one committed update, and a fresh
OS-process C2 load followed by three public train calls for `A=1,2,3`.
The callback publishes ready while train is active; the external driver then
issues the request and observes an acknowledgement. Public state/load probes
reject during polling, with exact K checkpoint and cursor preservation checks.
It compares final and intermediate canonical C2 bytes with the public step
reference and compares each one-update train summary with independent step
metrics. The combined `efd23d0` candidate passed the supported pinned fe9
linked public gate and independent source/test review, with a 230-file seal at
`tr3-public-train-interrupt-resume-fe9-efd23d0-20260929-a/SHA256SUMS`.
The #153 production and test sources matched that gated tree. PR #161 merged
the fixed-profile composition as `221cc6ae` after 23/23 exact-head hosted
checks. The fixed no-dropout profile supports only zero-RNG-state preservation.

The [private single-update composition leaf](TR3_STEP_PRIVATE_COMPOSITION.md)
now combines accepted lease, D2/M3/L2/L3S numerator VJP, and O2
update-and-clear source in one test-only aggregate. Its pinned f31/LLVM21
witness and independent PyTorch checker prove one fixed-profile two-microbatch
update with wrong-weight rejection, abort/retry, gradient clear, and a numerical
key-weight comparison. Source `365a180` plus audit `e461cc2`/tree `cbf8ca09`
are integrated at `d341ae4`/`07ebba1`, with formatting `d821900`. Root reran
the exact merged pinned gate: 21 static loads, 41 runtime checks, key-weight
postupdate maximum absolute difference `1.86e-9`, and a rejected nonfinite
mutant; the 1:26 AOT build peaked at 4,402,264 KiB. Root sealed
`tr3-step-leaf-root-d821900-20260925/SHA256SUMS` (`05bf6a62...`). Trainer
phase/counter publication is still test-owned;
whole-step rollback, EOS replay, metrics, public `trainer-step!`, and resume
acceptance remain pending. The follow-on [private pre-write transaction leaf](TR3_STEP_PRIVATE_TRANSACTION.md)
now binds the fixed-profile step-start cursor, RNG, train-mode witness, and
counters to an authenticated rooted frame, rejects malformed/busy entry, and
supports D2/gradient rollback and O2 prepare/abort before parameter writes.
It does not own the no-fail post-write trainer-control tail or public step.
The bounded [private no-EOS commit tail](TR3_STEP_PRIVATE_COMMIT_TAIL.md)
stages exact token/update controls and frame retirement before O2's accepted
first-write boundary, then performs only primitive no-fail writes after O2
success. Its pinned genuine two-microbatch numerical witness passes, while
EOS/epoch replay, whole-step cleanup beyond the fixed profile, metrics,
public trainer, and resume remain pending.
The [private fixed-profile no-EOS step composer](TR3_STEP_PRIVATE_COMPOSER.md)
now owns the two D2/M3 microbatches, transient releases, pre-write failure
abort, O2 prepare, and the accepted no-fail commit tail in one source-private
operation. Its injected early/mid/precommit and same-trainer retry witness is
bounded to context/accumulation two; EOS replay, general trainer metrics,
public trainer packaging and resume remain pending.
Source `1d0057f`/tree `7a1b3cf` is integrated byte-identically at `f5649ab`.
Root's pinned merged f31/LLVM21 network-disabled gate passes 20 compiled
checks with 27 source loads: early, live-graph midstep, and post-O2-prepare
failure cleanup, same-trainer retry, genuine two-microbatch commit, and an
explicit EOS negative. The independent PyTorch key-weight maximum absolute
error is `1.86e-9`; a nonfinite mutant is rejected. Evidence is sealed at
`tr3-step-composer-root-f5649ab-20260925/SHA256SUMS` (`b78043c9...`).
The follow-on source-private [finite-D2 EOS composer extension](TR3_STEP_PRIVATE_COMPOSER.md)
stages epoch rewinds and proves the accepted global update/epoch/cursor
equation before the first O2 write. Its genuine one- and two-row fixtures
exercise EOS before and between microbatches, multiple boundaries per update,
empty-D2 constructor rejection, and rollback after rewind. Public trainer,
streaming EOS, metrics, C ownership, and full resume equivalence remain pending.
Source `848a143`/tree `45462cb` is integrated byte-identically at `ba726a1`.
Root's pinned merged f31/LLVM21 network-disabled composer gate passes 33
compiled checks with 27 source loads, including an independent two-update
PyTorch key-weight trajectory (maximum absolute error `1.86e-9`) and a
nonfinite mutant rejection. The worker's exact-tree transaction and commit-tail
gates pass 63 and 91 checks. Root evidence is sealed at
`tr3-finite-eos-root-ba726a1-20260925/SHA256SUMS` (`0e092f6a...`).
The bounded [private checkpoint trajectory witness](TR3_PRIVATE_RESUME_TRAJECTORY.md)
now composes accepted TR3-C SAVE, C2 LOAD/joint restore, and the finite-D2
step composer in one source identity. At `K=1, R=1`, a fresh restored trainer's
next EOS-crossing update matches the uninterrupted trainer's 42 tensor images,
RNG/cursors/counters, and final canonical C2 bytes; corruption, X1 mismatch,
and post-rewind retry are negative-tested. The longer supported resume gate
in the TR3-C contract and public trainer remain pending.
Source `9efdc65` is integrated with byte-identical implementation and test
files at `c8b9e94`. Root's merged pinned f31/LLVM21 network-disabled gate
passes 77 compiled checks from the 42-source closure; the uninterrupted and
restored final canonical C2 files match byte-for-byte. Evidence is sealed at
`tr3-private-resume-root-c8b9e94-20260925/SHA256SUMS` (`025e2705...`).
The private successor `172bb8f` is integrated as source at `16c3c47` and
documentation at `c07068a`; it generalizes the finite-D2 composer
to positive configured accumulation with an explicit exact-f32 weight bound.
Its pinned f31/LLVM21 network-disabled compiled trajectory gate passes 167
checks over `A=1,2,3`, `K=1`, and `R=3`: each resumed suffix crosses EOS,
all intermediate 42-tensor/control images and final C2 bytes match, and
injected prewrite failure preserves the checkpoint image for retry. The
`A=1` and `A=3` cases have unequal active-token weights across updates.
The unchanged fixed-`A=2` composer gate also passes 33 compiled checks,
including independent PyTorch numerical and two-update EOS trajectory
oracles (maximum key-weight error `1.86e-9`) and nonfinite mutant rejection;
its seal is `tr3-general-composer-172bb8f-20260925/SHA256SUMS`
(`836d0cf3...`). Resume evidence is sealed at
`tr3-general-resume-172bb8f-20260925/SHA256SUMS` (`a64c79a6...`).
Root's merged pinned composer gate repeats 33 checks and both independent
numerical oracles, sealed at
`tr3-general-composer-root-16c3c47-20260925/SHA256SUMS` (`bdb1a4e5...`).
Root's merged trajectory gate repeats 167 checks and final C2 byte equality,
sealed at `tr3-general-resume-root-c07068a-20260925/SHA256SUMS`
(`b75ff3a1...`).
The [private fresh-process continuation gate](TR3_FRESH_PROCESS_RESUME.md)
runs separate uninterrupted, K-checkpoint producer, and fresh LOAD/restore
processes for `A=1,2,3`, `K=1`, and `R=3`. It compares canonical C2 bytes at K,
after restore, and after every suffix update, and checks corruption, X1
mismatch, and prewrite failure followed by exact retry. Public next-step
metrics/effective-rate observations and the remaining TR3-C §13
failure/environment gates remain pending.
The pinned f31/LLVM21 network-disabled run on clean `15a7c8a`/tree
`68b2d56` passed 246 checks in nine distinct processes and 15 C2 byte
comparisons; its seal is
`tr3-fresh-resume-15a7c8a-20260925/SHA256SUMS` (`f11dc3a6...`).
Root independently reran the same source/tree with the same 246 checks and
15 byte comparisons; the verified 87-file root seal is
`tr3-fresh-resume-root-d835a51-20260925/SHA256SUMS` (`1967e564...`).
Test-only candidate `e569b8b`, with supported fe9 gate pin `5a9a0bd`/tree
`021e58f`, adds a linear O2 schedule and compares native next-update factor
and derived effective binary32 learning-rate bits across 12
uninterrupted/producer/fresh-receiver updates. The pinned gate passed 246
runtime checks in nine processes, 15 canonical C2 byte comparisons, and all
12 effective-rate comparisons; its 42-source compile took 1:52.80 and peaked
at 5,922,716 KiB with zero swaps. Evidence verifies under
`tr3-fresh-lr-fe9-5a9a0bd-20260928/SHA256SUMS` (`2d1e33dd...`). The
historical 81298 gate still fails before the first update with the documented
D2 closure incompatibility. Public next-step metrics and effective-rate
observations remain pending.
The [TR3-C standalone restore provenance audit](TR3_I2_RESTORE_INTEGRATION.md#current-main-standalone-provenance)
confirms that main `443dad4b` matches the accepted Wave 3 F32 objects in all
four pinned comparisons. The [opt-in current-main I2/O2 targets](TR3_I2_RESTORE_INTEGRATION.md#current-main-opt-in-gate)
passed the pinned native gates with the Wave 3 baseline and separate matcher
manifest. The candidate awaits independent review.
The bounded [private TR3-C retention diagnosis](TR3_C_RETENTION_CYCLE_DIAGNOSIS.md)
passes pinned f31/LLVM21 ASan/UBSan/LSan tests at 32 and 128 genuine
snapshot→C2 SAVE/LOAD→joint restore cycles after one P1/C2 identity prewarm,
including pre-seal failure/preservation/retry. Native and Scheme live
authority counts stay flat, while F32 retired controls grow exactly 17,552
bytes per cycle, alongside linear P1/O2/C2/I2 terminal records. Section 13's
1,024/8,192 live-authority horizons remain unproved; the accepted joint plan
already permits linear terminal records and makes no flat-total-memory claim.
Clean `cd2899c`/tree `81a9980` evidence is sealed at
`tr3-retention-cycle-cd2899c-20260925/SHA256SUMS` (`b8280e90...`).
Root attempted the 1,024-cycle ASan horizon on that sealed candidate after
integration. It timed out at 1,200 seconds before the horizon (exit 124,
peak RSS 1,334,512 KiB), so it gives no 1,024-cycle acceptance evidence;
the bounded 32/128-cycle results above remain the measured limit. The
attempt is sealed at `tr3-retention-1024-integrated-20260925/SHA256SUMS`.
The isolated test-only timing successor `b9824e9` passes pinned sanitizer
32/128-cycle gates; at 128, genuine SAVE takes 37.721 s and LOAD/joint
restore 32.418 s of 71.63 s wall. An instrumented 128-cycle profile identifies
the largest self-time hotspot as an append-only P1 shell-registry scan invoked
through the accepted fixed-set recheck during measured joint restore (15.58
of 65.95 sampled CPU seconds). Evidence is sealed at
`tr3-retention-phase-b9824e9-20260925/SHA256SUMS` (`392787c0...`) and
`tr3-retention-gprof-b9824e9-20260925/SHA256SUMS` (`4639f62b...`). A
test-only partition or terminal-registry reset would invalidate the single-
process retention horizon. The 1,024/8,192 live-authority gate remains open;
the next dependency is an accepted runtime identity-indexing contract or a
measured larger runtime budget.
Root integrated that timing and diagnosis at `dc965bc`/`7acfd66`, without
changing the accepted SAVE, LOAD or joint restore path.
An isolated P1 identity-index candidate keeps the append-only shell
registry authoritative and indexes published native shell pointer bits for
exact-identity lookup. It changes no public or native API. Pinned f31/LLVM21
sanitizer retention passes 32/128 genuine cycles with 91/283 checks, flat live
authority counts and exact images; 128-cycle wall time is 54.90 seconds versus
the preceding 71.63-second diagnosis. Focused P1 structural, registry, and
construction AOT tests pass 419, 169, and 23 checks. The canonical generated
root check passes. Root integrated the index at `6027c01`/`223085f`/`07dbc6e`.
The pinned registry-publication IR and poison proof passes after both
publication paths index only the canonical post-barrier shell (`3b81bd5`).
Its first direct 1,024-cycle reuse of the same sanitized binary hit the
pinned runtime's default 1,024 MiB heap ceiling and the 1,200-second time
bound, so it emitted no final census. With `ESHKOL_MAX_HEAP=4G` and a
2,400-second bound, that exact binary passed 1,024 genuine cycles and 2,075
checks: flat live authorities, exact final images, 1,251,758,464 arena bytes,
728.239 seconds SAVE, 872.951 seconds LOAD/restore, 26:45.61 wall, and
2,139,608 KiB peak RSS, with no sanitizer diagnostic. The 8,192 horizon and
practical runtime budget remain open. The full pinned P1 package gate exposed
pre-barrier shell reuse in the original index; the canonical-readback fix
passes focused proof, with a fresh exact-head package gate pending. Evidence is sealed at
`/tmp/p1-index-retention-evidence/SHA256SUMS` (`c6d91e9f...`) for the
default-limit attempt and
`/home/gabe/.codex/evidence/eshkol-transformer/p1-index-retention-1024-4g-20260925/SHA256SUMS`
(`c090b6cd...`) for the passing 4 GiB run. The canonical-readback focused
proof is sealed at
`/home/gabe/.codex/evidence/eshkol-transformer/p1-postbarrier-3b81bd5-20260925/SHA256SUMS`
(`b147066a...`); the 1,024-cycle result predates this repair.
Source `0fdefc8`/tree `df5ccd9` is integrated byte-identically at `4d56381`.
Root's pinned merged gate passes 91 runtime checks with 25 source loads, exact
cursor/RNG/counter publication, key-weight PyTorch maximum absolute error
`1.86e-9`, and a rejected nonfinite mutant. Evidence is sealed at
`tr3-step-commit-tail-root-4d56381-20260925/SHA256SUMS` (`ba79c74d...`).
Source `25673ef`/tree `5cd4abb` is integrated byte-identically at `c7cdf00`.
Root's pinned merged gate passes 63 runtime checks with 23 source loads;
`tr3-step-transaction-root-c7cdf00-20260925/SHA256SUMS` is sealed at
`e6e852da...`. The source-private frame is mutable, so a public trainer
must keep its saved controls opaque or seal them before exposure.
The exact private source `8a29dcf`/tree `43bff41` is integrated with
identical runtime, test, and script blobs at `cc84b49`. The worker's pinned
normal 1,024/8,192 and sanitizer 1,024 runtime gates each pass 133
unenrollment checks, with head/interior/tail unlink, reentry, failure,
re-lease, and constant registry-count cases; the full linked package and
hostile-link gate also passes. Root independently reran the pinned runtime
gate with the same counts and verified all 56 evidence files at
`tr3-private-lease-unenroll-root-8a29dcf-20260925/SHA256SUMS`
(`663c2825...`). Worker final mapping is sealed at
`tr3-private-lease-unenroll-final-8a29dcf-20260924/SHA256SUMS`
(`7eb65cae...`). Physical arena reclamation and parallel registry races
remain unproved.
The source-backed audit `6293a30` is integrated at `858ce0d`, with seal
`tr3-private-trainer-entry-blocker-6293a30-20260924/SHA256SUMS`
(`c52bba5d...`); it adds no runtime entry.

The isolated root integration tree `463a06b` passed its combined supported
E3-private/CLI3-A package and focused runtime gate in the immutable f31
Ubuntu 22.04/LLVM 21 image with networking disabled. E3 private package policy,
localization, hostile link and poisoned-runtime checks passed, with the selected
metric-bit accessor linked `LOCAL HIDDEN`; the root-composed CLI package retained
the 8-global/2-export/83-string/34-source/54-native/157-undefined boundary and
passed six-command, grammar, artifact, I/O-fault and formatter-negative tests.
The E3 artifact used the recovered canonical d5c compiler; the CLI artifact used
the accepted ordinary 81298 compiler. Exact artifacts, logs, inputs and verified
hashes are recorded in
`/home/gabe/.codex/evidence/eshkol-transformer/e3-cli3-root-union-4f6e81b/RESULTS.md`.
This accepts only the bounded root package/runtime union; registered aggregate
CI, public E3 and full CLI3 remain pending.

The bounded [P1 post-index retention profile](P1_POST_INDEX_RETENTION_PROFILE.md)
on `07dbc6e` passes pinned f31/LLVM 21 sanitizer/gprof 128/256 genuine-cycle
gates with 283/539 checks, exact images, and flat live authorities. Wall time
grows 60.03 to 147.59 seconds for twice the cycles; state/module registry
scans and raw-shell/native record lookups all grow superlinearly. No P1 runtime
optimization is accepted from this profile. An active-only record index needs
a publication/release/rollback and authoritative-fallback contract before
implementation; the 8,192-cycle horizon remains open.
An isolated [active-record candidate](P1_ACTIVE_RECORD_INDEX_CANDIDATE.md)
implements that contract for state/module ownership scans. Focused pinned
publication/rollback checks pass 17/23/169 cases; sanitizer 128/256 genuine
cycles pass 283/539 checks in 49.53/112.01 seconds, compared with the older
cross-commit 60.03/147.59-second profile. Root reviewed source and tests and
integrated identical trusted source at `6caae36`. E3/TR3/prepared structural
hash pins were repaired to the separately reviewed E3 active-list,
construction-handle identity, indexed-shell runtime symbols, and I2 rollback
changes; all three checks pass. The full pinned P1 package gate on immutable
`8b5b125` passed with the supported 900-second per-compile allowance:
E1B-integrated packaging, structural/native/registry checks, root-publication
IR and poison proof, sanitizers, negatives, atomicity and determinism. It took
3370.85 seconds, peaked at 3,958,628 KiB RSS, and is sealed at
`p1-full-package-8b5b125-900-20260925/SHA256SUMS` (`ab2fbb1e...`). The
8,192-cycle resource horizon remains open; the cross-commit timing comparison
is not an exact-base performance proof.
The later clean P1 candidate `4a820c1` passed the same full supported package
gate in 3,294 seconds with the 900-second per-compile bound. Root verified its
231-file seal at `p1-active-record-full-package-4a820c1-20260925/SHA256SUMS`;
the trusted P1 source, template, registry test and publication checker match
this integration tree byte for byte. Three inherited structural checkers differ
only in comments or diagnostic wording and pass on integration. This repeat
does not close the genuine 8,192 SAVE/LOAD/joint-restore horizon. A subsequent
1,024 genuine-cycle diagnostic reused the sealed sanitized and profiled binary
without recompilation: 2,075 checks and exact images passed in 16:41.49 at
2,131,032 KiB peak RSS, with 1,251,987,848 arena bytes added. The largest
verified growing self-time samples are P1 raw-to-shell lookup (159.02 s),
state-entry lookup (87.85 s), and native record lookup (85.74 s). The 16-file
seal is `p1-active-record-1024-c4cea48-20260925/SHA256SUMS` (`3a309482...`).
The 8,192 horizon remains unrun pending bounded lookup and resource work.
Hosted CI run `36125833885` on PR #126 exposed three new P1 hash-table
runtime references in the I2 aggregate that its exact undefined-symbol
manifest did not yet admit. The standalone P1 object at `76299fd` matches
its 110-symbol manifest. The 13 source aggregates that load P1 now each
admit those same three runtime references. The exact I2 aggregate rebuilt
at `8dc1e97` and its 157-symbol generated evidence and fresh `nm -u` output
match the manifest byte for byte; sealed evidence is
`i2-index-symbols-8dc1e97-20260925/SHA256SUMS` (`0c20051f...`). Other
aggregate and CI verification remain pending. The earlier integration full P1
gate hit its default 360-second per-compile timeout; the clean candidate's
supported 900-second-bound full rerun above passed.
The isolated [state-tensor/entry raw-identity leaf](P1_ACTIVE_RECORD_INDEX_CANDIDATE.md#state-tensor-and-entry-lookup-leaf)
adds two live advisory record heads for the two largest measured shell lookups,
with exact registry fallback and no native `find_record` change. Its pinned
strict-O0 IR/poisoned publication proof passes 24 checks, the test-only
invalid-index/stage-failure overlay passes 11, and the native normal/sanitized
suite passes 139 failpoint checks; E3/P1, TR3 fixed-set, prepared-split and
generated-root checks pass. The exact clean `83eedb2` full supported P1
package gate passed in 3,701 seconds with 3,983,988 KiB peak RSS: two 419-check
P1 runs, two 169-check registry-atomicity runs, 274 native identity checks,
139 failpoints, 23 construction checks, 24 poisoned publication checks and
11 invalid-index/stage-failure fallback checks. The 232-file seal is
`p1-raw-identity-full-package-83eedb2-20260925/SHA256SUMS` (`44071bc6...`).
The genuine 1,024-cycle SAVE/LOAD/joint-restore continuation passed 2,075
exact-image and flat-live-authority checks in 17:17.86 at 1,988,812 KiB
peak RSS, with 1,258,757,248 arena bytes added and 128.16 seconds in native
`find_record`; the 53-file seal is
`p1-raw-identity-1024-83eedb2-20260925/SHA256SUMS` (`b92b7967...`).
The prior 16:41.49 run provides no overall speed-gain evidence. The 8,192
horizon was held because projected growth exceeds the 4 GiB heap and linear
time exceeds the 2,400-second cap. Further measured retention/lookup work
and integrated exact-head CI remain pending.

The [native exact-token lookup leaf](P1_ACTIVE_RECORD_INDEX_CANDIDATE.md#native-exact-token-lookup-leaf)
adds an allocation-free intrusive AVL to private P1 records while retaining
the append-only chain and full-list fallback as authority. On exact clean
`2a6ece7`, the pinned full supported P1 package gate passed in 1:01:42 at
3,985,304 KiB peak RSS, including 2,828 native-index checks, failpoints,
sanitizers, publication and deterministic rebuilds. The evidence seal is
`p1-native-index-full-package-2a6ece7-20260925/SHA256SUMS`
(`3d7b3224...`). The separate 128/256-cycle samples show faster native
lookup but no overall speed or memory improvement claim; 8,192 cycles
remain unproven.

The [private terminal logical I1 clone contract](g3/G3_C4_P2_G2_LOGICAL_I1_CLONE_CONTRACT.md)
is independently reviewed for an exact logical `[1]` or `[2]` detached owner,
with copied readback and borrow-aware release. The same-registry Eshkol
adapter must still prove the original bytevector backing extent. A scoped
native implementation candidate adds
three feature-gated private clone/copy/release entries and host development
normal, repeat and sanitizer tests for first-EOS `[1]` and two-ID `[2]`
owners, release independence, leases, aliases and failure cleanup. Its
exact source/tests `4a21e6ca`/tree `de3178a3` are independently reviewed.
The pinned fe9/f31 Clang 21 gate passes 398 clone checks per normal, repeat
and ASan/UBSan/LSan run with identical stdout and empty stderr, plus 265
coexistence checks and the terminal predecessor/oracle gates. Independent
evidence review accepted all 90 files in
`g3c4-p2g2-terminal-ids-clone-4a21e6c-fe9-f31-20261002-prepared-a/SHA256SUMS-RUN`
(SHA-256 `378ac9b4ac4d50d7ed7dd648679b21e2b3ddcf57acbdc8acbfd6bf4c99ec58ed`).
Hosted CI and upstream merge remain pending. The native terminal dependency
is reviewed and gated in PR #184; final integration requires its merge gates. Eshkol terminal
publication, public G2 and continuation remain pending.

- **Private Eshkol P2/G2 terminal close contract:**
  [accepted same-call ownership contract](g3/G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md)
  specifies one original pending output entry, a surviving terminal anchor,
  authentic T1/EOS/second-token composition, and a preflighted no-failure close
  after native commit. The native commit and snapshot merged through
  [PR #184](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/184), and
  the native logical I1 clone through
  [PR #189](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/189).
  The next Eshkol gate is the private reservation that binds the constructor's
  original carrier bundle at the sole output entry's first enrollment. The
  [reservation proposal](https://github.com/Gabriel-Kahen/eshkol-transformer/commit/6845bd0a81aad05f169b0c0e85fc8779b43c87a8)
  defines that boundary. [PR #268](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/268)
  admitted the abort-only anchor and carrier prerequisites. The source-private
  [first-enrollment witness](g3/G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md#abort-only-first-enrollment-witness)
  binds the original auxiliary pair to one entry and exercises pre-sampling
  unwind and fixture-held I1 retry. Source checks pass and compiled qualification
  is pending. The source-private
  [constructor retirement prerequisite](g3/G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md#constructor-retirement-prerequisite)
  captures the exact rooted successor and consumes a one-use ticket to scrub
  unselected original carriers while preserving selected text identity and
  bytes. A small pinned harness passes both branches and the fail-stop cases
  with poisoned regions. Full aggregate emitted-code and sanitizer evidence is
  queued. The independent
  [idle owned-input prerequisite](g3/G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md#idle-owned-input-prerequisite)
  rechecks the exact registered owned prompt, raw T1 tokenizer, eval model and
  budget-two generator while idle. Source checks pass and the aggregate gate
  is queued. The
  [native call-bound I1 prerequisite](g3/G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md#native-call-bound-i1-prerequisite)
  retains the original pending output's actual typed borrow and releases it
  while the same call is active. Its native gate exercises lease rejection,
  abort retry, and equal-I1 substitution at prefix and terminal publication.
  A2 committed-read and staged-view call-bound leases, private Eshkol same-call
  terminal close, detached logical I1 clone, and the opt-in `diagnostic-c4-p2g2`
  multi-token (`1..2` + EOS) generation result facade now pass pinned `fe9dfd52`
  strict-AOT (normal, repeat, and ASan/UBSan/LSan) and independent source-and-test
  review. Trained-model P2/G2 save/reload and installed `transformer.generation`
  / `CLI3` P2/G2 dispatch remain the next gates.

- **Private P2/G2 terminal pending-allocation precursor:** The
  [abort-only anchor candidate](g3/G3_C4_P2_G2_TERMINAL_PENDING_ANCHOR_LEAF.md)
  reserves the original output and second/text carriers before sampling. An
  independent lexical root detects paired carrier replacement and changed
  list nodes/successors before abort. On the `c71d39a984` worktree candidate,
  the pinned `fe9dfd5` Ubuntu 22.04/Clang 21 normal, repeat and sanitizer
  fixtures pass 23 private and four feature-off checks with identical stdout
  and empty stderr; seven static mutations pass. The runner's final Git check
  failed because the container lacked the external worktree Git directory;
  host postflight passed. Evidence is sealed under
  `build/g3c4-p2g2-terminal-pending-anchor-20261114/SHA256SUMS` pending
  independent result review and integration. Actual bytevector backing
  extent, allocation failure cuts, same-call EOS/second-token publication,
  detached clones, public G2 and save/reload remain open.

- **Standalone P2/G2 constructor-owned carrier prerequisite:** The
  [private carrier bundle candidate](g3/G3_C4_P2_G2_TERMINAL_CARRIERS_LEAF.md)
  captures all eight literal constructor returns in an inaccessible lexical
  root, authenticates original bundle/carrier identities and fixed extents,
  and provides authenticated scrub/unlink retirement. Pinned normal, repeat
  and sanitizer runs pass 530 identical checks each, including eight guarded
  allocation cuts with earlier-bundle preservation and retry; sixteen
  unguarded cuts match the exact pinned emergency exit 1 diagnostic.
  Unchanged pending/feature-off predecessors pass 23/4 per mode; 22+7 static
  mutations and Q0's four tests pass. Evidence is under
  `build/g3c4-p2g2-terminal-carriers-20261115-attempt3/`; integration remains
  pending. Its development allocator
  witness is evidence only; the production helper never converts carriers
  to native pointers. Existing protected/prefix wrappers and native ABI
  remain unchanged. Composition into the sole native pending output and
  actual terminal close, public G2, trained-G2 sanitizer acceptance and
  save/reload remain open.

  The standalone pending anchor and carrier bundle also passed their original
  pinned Ubuntu 22.04/Clang 21.1.8 gates on the Wave 3 reconciliation
  `12598d3bc01c155eab0eeb89b26c11304ee3fcbd` (tree `d6338d1b`), with
  23 pending, four feature-off, and 530 carrier checks per mode. The
  83-file seal is
  `/home/gabe/.codex/evidence/eshkol-transformer/g3c4-carrier-wave3-12598d3-20261125/SHA256SUMS-RUN`
  (`59496ab79d9a12ea718f83aef319f6da1d491e6da943008f90c6779d20651ba3`).
  The replay on main `443dad4b` uses the same PA4 transitive-header pin
  and passes Q0 isolation. Review found coordinated record/carrier substitution
  and a forged completion tag in the pending probe. The replay binds the
  exact record contents and roots at enrollment and checks completion through
  the private root before unwinding. Both suites now verify and seal the full
  input closure. The Wave 3 compiled receipt applies to its own tree.

## Wave 4 — practical pretraining and performance

| ID | Workstream | Depends on | Acceptance evidence | Status |
|---|---|---|---|---|
| MP4 | [Bounded CPU mixed-precision foundation](MP4_MIXED_PRECISION.md) | TR3, K1 | The independently reviewed opt-in K1 provider and loss scaler passed an isolated-worktree Ubuntu 22.04/Clang 21 `make test-mp4` rerun on exact source `4ad7dbbc`: 65,536 patterns per format, 55,690 oracle casts, 2:1 payload size, a skipped overflow with successful replay, C++17 linkage, ASan/UBSan/LSan, Q0 and CI topology. The [sealed result](MP4_MIXED_PRECISION.md#validation-and-scope) covers the standalone numerical/storage foundation. PR #244 merged this opt-in foundation as `b49d177c`/tree `834349d2` after [six-gate diagnostic 45718653515](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45718653515) and [26-job required CI 45718653477](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45718653477) passed. A separate development-only `make test-mp4-mod5` gate now checks real MOD5 GQA gradients stored and unscaled through f16/bf16 MP4 against f32 SGD, with finite scaled f32 narrow-format rejection distinct from f32 scaling overflow, scaler backoff, skipped master update, recovery, and local optimized/sanitized passes. A standalone [MP4 scaler record](MP4_MIXED_PRECISION.md#loss-scaler-record-v1) adds fixed-size checksummed buffer persistence and verifies bit-exact scaler continuation through growth and backoff. The [live MOD5 replay gate](MP4_MIXED_PRECISION.md#mod5-actual-gradient-composition-witness) matches uninterrupted f16 and bf16 gradient processing and SGD after decoding the scaler record with a pending growth step and copying the in-memory master weights. The opt-in [live native AdamW witness](MP4_MIXED_PRECISION.md#live-mod5-gradient-storage-through-adamw) adds four F16 and BF16 update steps, pre-enrollment overflow rejection, same-target retry, and fresh-process normal/repeat/ASan/UBSan/LSan trace parity. Independent source, test, and pinned Ubuntu 22.04/Clang 21.1.8 runtime review passed with zero blockers on `c1361f7a`, and [PR #319](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/319) admitted `wave4-foundations` (`scripts/test-wave4-foundations-ci.sh`, covering all 10 Wave 4 gates including `test-mp4`, `test-mp4-mod5`, and `test-mp4-mod5-o2`) into the 27-suite / 30-job required CI matrix (`2c2c48c7`/tree `9055f89e`, [30-job required CI 47727921506](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47727921506)). [PR #322](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/322) (`217380a1`/tree `fd03ccd5`, [31-job required CI 47915502849](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47915502849)) admitted the independently reviewed `AC4 + MP4 + O2` live gradient-replay, F16/BF16 dynamic loss scaling, and fresh-process `et_mp4_scaler_record_v1` continuation witness (`scripts/test-ac4-mp4-o2.sh`, `11,712→5,056 B` workspace, `56.83%` saved, `--wrap=0` rejections) into required `wave4-foundations` (`13` gates) and the four-pillar `DIST5 + AC4 + MP4 + O2` witness ([DIST5_AC4_MP4_O2.md](DIST5_AC4_MP4_O2.md)) into required `wave5-native` (`24` gates). TR3/O2 mixed-precision trainer wiring, trainer checkpoint integration, and performance qualification remain open. | active |
| AC4 | [Standalone activation checkpointing candidate](AC4_CHECKPOINTING.md) | TR3, MOD5 | The main-based six-file CPU binary32 source is available through opt-in `make test-ac4`; it adds no default trainer or runtime path. The reviewed source and tests cover 1–16 layers, four fixed MQA/GQA/MHA shape rows, 5,440 central differences, failure cases and eight-step byte-identical updates across policies. At 16 layers on the measured GQA row, EVERY_K at k=16 reduced AC4 activation-arena peak from 31,872 to 3,264 bytes (89.76%) and total AC4 workspace from 57,472 to 28,864 bytes (49.78%), with 136 replay forwards and 4.320× call time on the composed AC4/MOD5-B gate. Workspace still grows linearly with depth because the failure-atomic parameter-gradient buffer remains staged. PR #248 admitted the opt-in gate after exact-tree required CI. The independently reviewed opt-in ABI 1.1 gradient replay candidate reuses the 3,264-byte activation arena and stages one layer of gradients. It reduced total workspace from 28,864 to 4,864 bytes with 272 replay forwards, up from 136. The pinned native gate passed 5,440 central differences, late backward rollback, and eight byte-identical SGD updates across all five policies. TR3 integration, broader shapes, GPU, and mixed precision remain pending. The opt-in [native AdamW replay witness](AC4_CHECKPOINTING.md#native-replay-and-adamw-witness) checks exact four-step retained and replay trajectories over 27 native GQA parameter tensors. It verifies cap rejection before optimizer enrollment and same-input retry. Native normal, repeat, and ASan/UBSan/LSan traces match. Independent source, test, and pinned Ubuntu 22.04/Clang 21.1.8 runtime review passed with zero blockers on `c1361f7a`, and PR #319 (`2c2c48c7`, CI `47727921506`) admitted `test-ac4` and `test-ac4-o2-replay` into the required `wave4-foundations` CI suite. PR #322 (`217380a1`/tree `fd03ccd5`, CI `47915502849`) admitted the independently reviewed `AC4 + MP4 + O2` live gradient-replay, F16/BF16 dynamic loss scaling, and fresh-process `et_mp4_scaler_record_v1` continuation witness (`scripts/test-ac4-mp4-o2.sh`, `11,712→5,056 B` workspace, `56.83%` saved, `--wrap=0` rejections) into required `wave4-foundations` (`13` gates) and the four-pillar `DIST5 + AC4 + MP4 + O2` witness ([DIST5_AC4_MP4_O2.md](DIST5_AC4_MP4_O2.md)) into required `wave5-native` (`24` gates). TR3/AOT integration, broader shapes, and GPU support remain open. | active |
| AMD4 | [AMD HIP/rocBLAS device observability](AMD4_HIP_OBSERVABILITY.md) and backend | K1, TR3, B0 | Standalone opt-in host probe and unavailable K1 GEMM/attention capabilities are included in `codex/eval5-dist5-amd4-standalone-20261125`. The sealed Linux x86-64 / Clang 22.1.8 no-HIP receipt observed accessible KFD with unavailable HIP and rocBLAS libraries; normal and sanitizer gates passed with zero device rows and fail-closed K1 dispatch. The consolidated Clang 21.1.8 container gate passed with KFD absent and no HIP/rocBLAS libraries. PR #244 admitted the unavailable-device observability gate through the six-gate hosted diagnostic and required CI. The opt-in loader fixtures exercise the production dynamic loader, LP64 HIP R0600 properties, handle lifecycle, restore precedence and fail-closed K1 dispatch. The five scenarios passed pinned Clang 21 and host Clang 22, including ASan/UBSan/LSan. PR #319 (`2c2c48c7`, CI `47727921506`) admitted `test-amd4` (with loader fixtures and LSan) into the required `wave4-foundations` CI suite. Hardware HIP/rocBLAS discovery, direct AMD execution, parity, benchmarks and backend integration remain open. | active |
| PA4 | [Bounded CPU-f32 forward attention candidate](PA4_ATTENTION.md) and [PA4-Wider opt-in candidate](PA4_WIDER_ATTENTION.md) | A2, B0 | The separately linked PA4 candidate preserves exact forward and backward output bits on all ten admitted shapes. The [paired native comparison](ATTENTION_COMPARISON_RESULTS.md) on clean `d1c5e4d7` measured 9.675% lower total forward K1 dispatch time and 50.004% lower prevalidated invocation time for that fixed shape mix. Four forward dispatch ratio ranges cross parity, backward invocation was 3.179% slower, and process RSS ranges overlapped. Joint forward/backward and training throughput remain unmeasured. [PR #224](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/224) combines the opt-in candidate, [comparison format](ATTENTION_COMPARISON.md), tests, and measured results. The opt-in comparator merged through [PR #240](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/240) with exact hosted CI. The separately linked PA4-Wider candidate adds CPU-f32 forward/backward providers and a scaling benchmark. Its focused main-based branch passed independent source/test review, Clang 21.1.8 regular and ASan/UBSan/LSan conformance (36,016 paired comparisons and 1,404 central differences in each build), archive/symbol and C++17 ABI checks, and malformed-prefix/borrowed-buffer regressions. The standalone candidate was not benchmarked under the occupied shared measurement lock; the documented timings predate its final validation change. The combined provider branch ran the scripted benchmark under the shared build lock without a default performance-admission claim. PR #244 merged the separately linked PA4-Wider provider as `b49d177c`/tree `834349d2` after the six-gate diagnostic and 26-job required suite passed. The opt-in [paired A2 joint execution](PA4_WIDER_ATTENTION.md#paired-a2-joint-execution) derives dO from each provider's actual output and verifies the full forward/backward chain on all ten common shapes. The pinned native run measured total-time ratios of 0.352313 for Wider reference and 0.294181 for Wider online against A2 on that mix. Both Wider paths took longer on the smallest shape. The independently reviewed [native M3T dispatch diagnostic](PA4_WIDER_ATTENTION.md#native-m3t-dispatch-diagnostic) checks A2 and PA4-Wider reference selection with 3,456 exact values over two initialized forward/reverse fixtures. It verifies malformed-mask rejection and retry at each attention call boundary. PR #319 (`2c2c48c7`, CI `47727921506`) admitted `test-pa4`, `test-pa4-wider`, `test-pa4-wider-joint`, and `test-pa4-wider-m3t` into the required `wave4-foundations` CI suite. PR #322 (`217380a1`, CI `47915502849`) admitted both independently reviewed multi-step O2 AdamW parity witnesses into required `wave4-foundations` (`13` gates): `scripts/test-pa4-wider-m3t-o2.sh` (`a2` vs `pa4-wider-ref` bitwise `23,376/23,376` words, `online ~= a2` within `2.98e-08` weight diff, forward/backward boundary faults) and wider-shape `[1,4,2,16,16,8]` [PA4_WIDER_MOD5_O2.md](PA4_WIDER_MOD5_O2.md) (`scripts/test-pa4-wider-mod5-o2.sh`, `19,072/19,072` central differences for both `reference` and `online`, `21,120/21,120` step-1 bitwise backward parity, `6/6` boundary faults). Wider trainer integration and default PA4 admission remain open. | active |
| DATA4 | Filtering, deduplication, provenance and dataset reports | D1, T2 | [DATA4-A bounded corpus selection](DATA4_CORPUS_SLICE.md) is a build-only candidate: raw length filtering, first-occurrence exact deduplication, per-document provenance/SHA-256, and a deterministic checksummed in-memory report composed with T2 staging and D1 publication. The clean one-command native gate passed from `6b885150` with two-run artifact parity, T2/D1 readback, preexisting-target rejection, and D1 corruption detection. The dedicated required `data4-corpus` CI suite runs the source gate before the native gate; topology, full/acceptance inventories, and exact-evidence requirements include both commands. Exact PR #220 head `562cb353` passed hosted full run `43743963935` including `data4-corpus`. The [DATA4-B installed report slice](DATA4_INSTALLED_REPORT.md) adds opt-in `corpus prepare`/`report-validate` commands and C1 no-replace sidecar publication; independent source/workflow review accepted; exact `2e656717` supported diagnostic run `43935284566` passed 32 source checks, the CLI3 package/manifest gate and 9/9 installed commands, with both evidence seals verified. The transient binary was hashed but not uploaded. Ordinary full CI run `43941165585` failed M3's unchanged predecessor-builder source pin after the installed CLI3 command suite passed; the successor-only builder split restored the M3 predecessor pin and was integrated through PR #233. Exact-head run `43952346894` and merged-main run `43965845021` passed the required model-composition, DATA4 corpus and CLI3 command gates, accepting the bounded installed report slice. DATA4-C was validated locally before admission and binds v2 report bytes to the complete D1 manifest SHA-256. Its current-main installed gate at `3d0c4e31`/tree `ed76cd95` passed 42 source checks, exact package manifests and 13 installed command tests, including same-summary report swaps, malformed digest fields, legacy v1 rejection and post-commit manifest-read failure; the retained receipt verifies. The earlier native two-run parity/readback/corruption gate passed on identical DATA4-C source and tests. Independent source-and-test review found no blocker. PR #245 merged DATA4-C v2 as `5744dc44`/tree `76e6128d` after [26-job hosted CI 45718652932](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45718652932) passed; [merged-main run 45729653136](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45729653136) reused exact-tree evidence. Independent downloaded-binary validation passed manifest-byte binding and same-summary report-swap rejection. Legacy v1 reports require regeneration; the full DATA4 pipeline remains open. The installed BPE regression trains two canonical raw T2 tokenizers with vocabulary 257 and distinct fingerprints using CLI3. The [PR #262 binary](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45934721553) produced three tokens per corpus from the same selected documents, validated both reports, and rejected a report swap and independently rejected a stale manifest digest or tokenizer fingerprint in a rechecksummed report. | active |

## Wave 5 — ecosystem expansion

The admitted opt-in tooling union includes the reviewed native [T2 trainer](T2_BPE_TRAINER.md),
[DATA4 quality pipeline](DATA4_CORPUS_PIPELINE.md), [beam search](BEAM_SEARCH_DECODING.md),
[constrained decoding](CONSTRAINED_DECODING_FSA.md), [paged KV](PAGED_KV_CACHE.md),
and [speculative decoding](SPECULATIVE_DECODING.md) leaves on the current CLI
foundation. `make test-t2-trainer`, `test-data4-pipeline`, `test-beam-search`,
`test-constrained-decode`, `test-paged-kv`, and `test-spec-decode` remain focused
optional gates. PR #246 merged these six opt-in leaves as `51e66660`/tree `8146d3d7` after
[six-gate hosted diagnostic 45710282776](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45710282776)
and [26-job required CI 45718653493](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45718653493)
passed. The installed CLI and default training/generation paths retain their
contracts; live runtime composition remains open.

The opt-in [trained Q8_0 fixture](MOD5_E2E_C1_IO5.md#trained-q8_0-gguf-scoring)
exercises mixed GGUF on the fixed MOD5-C decoder. It uses the IO5 decoder
mapping, explicit F32 fallback, and fresh CPU F32 scoring after C1 import.

| ID | Workstream | Depends on | Acceptance evidence | Status |
|---|---|---|---|---|
| IO5 | [Safetensors](IO5_SAFETENSORS.md) and [GGUF](IO5_GGUF.md) safe interchange | C1, M3 | Bounded data-only C1 1.0 CPU-f32 safetensors predecessor merged through PR #217. Reviewed GGUF v3 LE/F32/rank1–4 slice preserves semantic metadata/checksum and adds explicit plain import, checked offsets/alignment/padding and corruption negatives. [PR #222](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/222) requires the native reader/writer witness built from a SHA-256-pinned GGML source archive. The [supported IO5 job](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/43761163814/job/132956162216) passed all 22 IO5 tests with the native witness. That run fell short of aggregate acceptance at the separate D2 resource watchdog. Current-main reconciliation preserves the 22 compiled suites and adds IO5 to the required evidence inventory. The bounded converter and mandatory native gate merged through [PR #240](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/240) after all 26 required jobs passed. The [mapped and sharded candidate](IO5_MODEL_MAPPING.md) passed 34 local IO5 tests and five isolation checks with the pinned Python references and native GGML witness on Ubuntu 22.04 and Clang 21. The successor pins the required IO5 CI discovery chain and mapping-suite inventory in topology mutation checks; the 34 IO5 and five isolation checks also pass locally with the pinned references and reused native witness under Clang 22. PR #243 merged the exact lossless mapped/sharded IO5 contract on main `417918d0`. The admitted bounded quantized IO5 slice carries F16/BF16 safetensors and F16/Q8_0 GGUF for bare C1 and the merged M3/decoder mappings, with framed payload checksums, fail-closed unmerged MOD5 requests, native C11 numeric/sanitizer tests, and a source-pinned independent GGML Q8_0 decoder witness. The premerge stacked integration passed 42 pinned-reference IO5 discovery tests (including eight quantized groups), five Python-isolation checks, 18 topology/O2/Q0 checks, Clang 21 C11/C++17 native and sanitizer checks, and the SHA-256-pinned GGML witness at 192 exact F32 bits. Independent source-and-test review approved the amended candidate. PR #247 merged it as `c96697ef`/tree `cd85d8f2` after [26-job hosted CI 45723832757](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45723832757) passed; the required IO5 job ran 42 cases and the pinned GGML decoder witness at 192 exact F32 bits. The focused [live C1 and lossless MOD5 mapping](IO5_LIVE_C1_INTEROP.md) gate passed two byte-identical native AOT builds, five round-trip routes, and corruption rejection on pinned Ubuntu. Tagged quantized GGUF is limited to M3 and decoder profiles. The opt-in [live M3 quantized gate](IO5_QUANTIZED_INTERCHANGE.md#opt-in-m3-model-evaluation) loads mapped F16/BF16 safetensors through the IO5-to-C1 path, checks mapped wire bytes and restored F32 weights against an independent reference, measures F32 weight and logit deltas, and rejects corrupted wire, invalid C1 checksums, a missing tie and a wrong tensor shape before publication. A separately reviewed MOD5-C candidate now passes a local live training and lossless IO5 round-trip gate on the accepted main contracts; admission remains pending. PR #322 (`217380a1`, CI `47915502849`) admitted `test-io5-quant.sh`, [IO5_QUANT_MOD5_O2_CONTINUE.md](IO5_QUANT_MOD5_O2_CONTINUE.md) (`scripts/test-io5-quant-mod5-o2-continue.sh`, 6-process F32/F16/BF16/Q8_0 reload and continued O2 training, 17 tamper/nonfinite rejections), and [EVAL5_IO5_QUANT_MOD5.md](EVAL5_IO5_QUANT_MOD5.md) into the required `wave5-native` (`24`-gate) CI suite. | active |
| T2-N | [Opt-in native BPE trainer and AOT bridge](T2_BPE_TRAINER.md) | T2, D1 | The exact six-gate hosted diagnostic and 26 required jobs passed for PR #246. A follow-up private import candidate admits raw, special-free `ETBPE100` models with up to 256 merges into the accepted same-aggregate T2 constructor and bounded DATA4/D1 path. The focused `make test-t2-native-corpus` gate passed with pinned Eshkol and Clang 21, checking canonical T2 bytes, partitioned T2 encode, exact native token IDs, deterministic D1 files and failed publication. PR #322 (`217380a1`, CI `47915502849`) admitted [DATA4_QUALITY_T2_NATIVE.md](DATA4_QUALITY_T2_NATIVE.md) (`scripts/test-data4-quality-t2-native.sh`, pure-native DATA4-Q → `ETBPE100` → D1 7-shard pipeline plus tamper/edge rejections) into the required `wave5-native` (`24`-gate) CI suite. Integration remains open. | active |
| DATA4-Q | [Native quality and near-duplicate filtering](DATA4_CORPUS_PIPELINE.md) | DATA4 | Reviewed leaf adds strict UTF-8, quality/repetition filters and optional MinHash/LSH with exact Jaccard confirmation. A pinned local development-only witness passes actual kept ordinals and original bytes through accepted T2 staging and D1 publication, checks selected IDs and exact 20-token readback, and confirms duplicate source IDs publish no corpus; its eight receipt hashes verify and independent delta review found no blocker. The quality report remains distinct from installed DATA4; PR #251 admitted the bounded development witness. The opt-in same-aggregate adapter is a candidate for a maintained path using bounded one-shot staging, an in-memory quality receipt and the existing D1 writer. Its pinned AOT gate and independent executable replay passed reordered selection, raw byte preservation, empty and all-rejected corpora, and no publication on invalid or tampered staging. PR #322 (`217380a1`, CI `47915502849`) admitted [DATA4_QUALITY_T2_NATIVE.md](DATA4_QUALITY_T2_NATIVE.md) (`scripts/test-data4-quality-t2-native.sh`, pure-native DATA4-Q → `ETBPE100` → D1 7-shard pipeline plus tamper/edge rejections) into the required `wave5-native` (`24`-gate) CI suite. | active |
| BEAM5 | [Standalone deterministic beam search](BEAM_SEARCH_DECODING.md) | A0 | Reviewed mock-logit CPU binary64 leaf is included unchanged; PR #246 admitted the standalone gate; live model/tokenizer dispatch remains open. | active |
| CD5 | [Bounded constrained decoding](CONSTRAINED_DECODING_FSA.md) | T2/G3 contracts for dispatch | Reviewed byte DFA, token-mask and flat JSON schema leaf is included unchanged; PR #246 admitted the standalone gate; live dispatch remains open. | active |
| BCD5 | Development-only beam + DFA composition witnesses | BEAM5, CD5 | PR #251 admitted `scripts/test-beam-cd-composition.sh`, which checks supplied logits, accepting-only EOS, nonfinite rejection and an empty vocabulary path. The opt-in [live CPU witness](CONSTRAINED_BEAM_STEP.md#live-cpu-witness) feeds `[2,3,4]` AC4/MOD5 forwards and a native 260-ID T2 vocabulary into the coordinator. It checks byte parity with manual composition after each step, an independent score oracle, split and multi-byte paths to EOS, and atomic rejection for a nonfinite row or EOS suppression. Incomplete budget exhaustion publishes no generation. Public model/tokenizer dispatch remains open. | complete |
| BCD5 native step | [Opt-in native constrained beam step](CONSTRAINED_BEAM_STEP.md) | BEAM5, CD5 | PR #265 admitted the native leaf. It advances a caller-owned beam with dense CPU F32 candidate rows, replays generated histories through CD5, and uses the existing BEAM5 scoring and lifecycle. The pinned `make test-constrained-beam` gate covers optimized and sanitized native execution. PR #322 (`217380a1`, CI `47915502849`) admitted `test-beam-cd-composition.sh`, `test-constrained-beam.sh`, `test-beam-cd-live-cpu.sh`, and the CoW paged-KV GQA constrained beam witness (`scripts/test-paged-kv-constrained-beam.sh`, 3 CoW splits, 5 atomic faults) into the required `wave5-native` (`24`-gate) CI suite. Public model/tokenizer dispatch remains open. | active |
| PKV5 | [Paged KV cache](PAGED_KV_CACHE.md) | A2 | PR #246 admitted the standalone ownership, copy-on-write, and AOT gate. The opt-in context-bound native candidate binds prefix keys to caller-supplied model, tokenizer, and KV configuration fingerprints in a single-producer pool. The opt-in [fixed CPU model witness](PAGED_KV_CACHE.md#fixed-model-attention-witness) passed 2,048 logit comparisons against dense replay. The [live context-bound prefix reuse candidate](PAGED_KV_CACHE.md#live-context-bound-prefix-reuse) checks one physical prefix hit with zero copies, exact fresh paged parity, dense bounds, six context rejections, and full cleanup on the pinned native gate. The opt-in [live MOD5 GQA witness](PAGED_KV_CACHE.md#live-mod5-grouped-query-attention-witness) routes the admitted 4-query/2-KV model block through paged causal attention over two interleaved sequences. Host native normal, repeat and ASan/UBSan/LSan checks pass with dense attention and block parity, exact cached projections, causal and batch isolation, and untouched output and cache on a rejected decode. Independent source, test, and pinned Ubuntu 22.04/Clang 21.1.8 runtime review passed with zero blockers on `2c2c48c7`, and PR #322 (`217380a1`, CI `47915502849`) admitted both gates plus the new CoW paged-KV constrained beam witness (`scripts/test-paged-kv-constrained-beam.sh`) and direct paged-attention speculative witness ([SPEC_MOD5_GQA_PAGED.md](SPEC_MOD5_GQA_PAGED.md)) into the new 24-gate required `wave5-native` CI suite (28th shared suite / 31st required job). Persistent generation cache ownership remains open. | active |
| SPEC5 | [Lossless speculative decoding](SPECULATIVE_DECODING.md) | Generation contracts | Reviewed standalone RNG/output-span leaf is included unchanged; PR #246 admitted the standalone gate. The bounded private witness exercises live target/draft forwards. Public generation remains open. | active |
| SPEC5/PKV5 witness | [Development-only verifier/paged-cache composition](SPEC_PAGED_COMPOSITION_WITNESS.md) | SPEC5, PKV5 | Mock logits and K/V drive accepted and rejected greedy/seeded suffixes through actual paged truncate, correction/bonus append, uninterrupted-control parity and physical refcount accounting. The optional pinned Ubuntu 22.04/Clang 21 `make test-spec-paged-witness` gate passed optimized and ASan/UBSan/LSan cases; independent source/test review found no blocker. PR #251 admitted the bounded development witness. Live model forward and public generation remain open. | complete |
| SPEC5 live model witness | [Greedy private G3-C4 model and paged KV composition](SPEC_LIVE_MODEL_WITNESS.md) | SPEC5, PKV5, G3-C4 token forward | PR #264 admitted the private witness. The bridge exercises the #265 coordinator with live draft/target K/V and target verification rows. The optional pinned Ubuntu 22.04.5/Clang 21.1.8 gate covers correction, bonus, continuation, and callback failure/retry with bitwise A2 and full-prefix parity. Independent review passed with zero blockers on `2c2c48c7`, and PR #322 (`217380a1`, CI `47915502849`) admitted `scripts/test-spec-live-model.sh`, `scripts/test-spec-paged-witness.sh`, `scripts/test-spec-paged-round.sh`, and the new direct paged-attention MOD5 GQA speculative decoding witness ([SPEC_MOD5_GQA_PAGED.md](SPEC_MOD5_GQA_PAGED.md), `scripts/test-spec-mod5-gqa-paged.sh`, `max_logit_err=1.43e-6`, callback rollback/retry, `0`-block teardown) into required `wave5-native` CI (`24` gates). Public generation and stochastic/multi-layer paged speculation remain open. | active |
| SPEC5/PKV5 round | [Opt-in greedy round API](SPEC_PAGED_ROUND.md) | SPEC5, PKV5 | PR #265 admitted the opt-in native coordinator. The optional `make test-spec-paged-round` gate covers acceptance, rejection, EOS, failure rollback, and retry. The bounded live witness supplies private CPU-f32 producers and a recompute callback. | complete |
| MOD5 | [Bounded CPU-f32 native variant provider](MOD5_VARIANTS.md): RMSNorm, SwiGLU, GQA/MQA, ALiBi and sliding-window attention | M3, K1 | Separately linked K1 candidate replayed on main `8d185344`; explicit resolver keeps model selection opt-in and M3's fixed profile unchanged. `make test-mod5`, `make test-mp4`, and `make test-pa4-wider` plus the exact-PR-head, Ubuntu 22.04/Clang 21.1.8 six-slice diagnostic workflow provide opt-in repo gates outside required full CI. The workflow also runs `make test-eval5`, `make test-dist5`, and `make test-amd4` with leak checks and separate sealed logs. The combined branch passed those three focused gates on Ubuntu 22.04/Clang 21.1.8 under the shared build lock, including the PA4-Wider scripted benchmark. Earlier local Clang 22.1.8 focused evidence covers 2,324 finite-difference gradients, 3,478 Python-oracle values, MQA/GQA 24-step smokes, C++17, ASan/UBSan/LSan, Python isolation and topology. PR #244 merged the opt-in provider on `b49d177c`/tree `834349d2` after the exact six-gate diagnostic and 26-job required suite passed. Default M3 dispatch remains unchanged. PR #248 admitted the opt-in AC4/MOD5-B stack after its pinned native and two-build AOT gates and exact-tree required CI. The [MOD5-C live C1/IO5 gate](MOD5_E2E_C1_IO5.md) merged in PR #253 with pinned Ubuntu/Clang 21.1.8 AOT evidence for tied and untied 12-update training, ten lossless round trips, and corruption checks. The opt-in [width-eight O2 witness](MOD5_O2_CONTINUATION.md) verifies detached MQA/GQA optimizer continuation. The [short-MQA C2 witness](MOD5_C2_CONTINUATION.md) exercises the admitted width-four AC4, K2, detached P1/O2 and D2 cursor contracts, comparing exact checkpoint bytes through four updates after reload. Its fresh-process gate compares a six-update run with a separate two-update producer and four-update receiver, checking C2 and loss bytes, D2 cursor progress, O2 schedule factors, and two no-output rejection paths. Tagged MOD5 F16/BF16 safetensors passed bounded live evaluation in the [IO5 interoperability gate](IO5_QUANTIZED_INTERCHANGE.md). PR #322 (`217380a1`, CI `47915502849`) admitted `test-mod5.sh`, `test-mod5-o2-continuation.sh`, and `test-mod5-width16-storage-copy.sh` alongside the new composed MOD5 GQA witnesses into the required `wave5-native` (`24`-gate) CI suite. General trainer integration and larger C2 geometries remain open. | active |
| DIST5 | [Local CPU collectives and weighted SGD](DIST5_DATA_PARALLEL.md) | TR3, K1 | PR #244 admitted the ABI 1.0 Unix-socket collectives with W=1/2/4 numeric and failure tests. The separate `make test-dist5-mod5` gate checks equal-rank GQA gradient and SGD parity. The opt-in ABI 1.1 candidate adds checked effective-token counts, binary64 numerator accumulation with one binary32 rounding, and coordinated plain SGD publication. Its `make test-dist5-weighted-sgd` gate checks four masked-token updates, nine finite differences, two three-rank binary32 range regressions, rank replica equality, and rejection with subsequent recovery in optimized and fully sanitized builds on pinned Ubuntu 22.04 and Clang 21.1.8. PR #322 (`217380a1`, CI `47915502849`) admitted `test-dist5.sh`, `test-dist5-mod5.sh`, `test-dist5-weighted-sgd.sh`, `test-dist5-weighted-o2.sh` (`W=3` weighted AdamW plus 4 pre-enrollment rejections), and the four-pillar [DIST5_AC4_MP4_O2.md](DIST5_AC4_MP4_O2.md) (`scripts/test-dist5-ac4-mp4-o2.sh`) into the required `wave5-native` (`24`-gate) CI suite. Live TR3/AOT integration remains open. | active |
| EVAL5 | External evaluation adapters and contamination checks | E3, T2 | The [standalone benchmark and audit foundation](EVAL5_BENCHMARKS_CONTAMINATION.md) provides LM/MC scoring, exact document and n-gram checks, and checksummed manifests. Earlier replayed on main `8d185344` with accepted T2; `EVAL5_ASAN_DETECT_LEAKS=1 bash scripts/test-eval5.sh` passes deterministic normal/sanitized archives, C driver with ASan/UBSan/LSan, and four Python oracle cases. The bounded admission helper checks canonical T1/T2 fingerprints, exact D1 full-fingerprint and vocabulary equality, then decodes the domain-separated digest for the manifest; tests include accepted T1/T2 public-runtime fingerprints and identity negatives. The runner must source authenticated owners and bind the scored outputs to the manifest. PR #244 admitted this standalone benchmark/audit gate through the exact six-gate hosted diagnostic and required CI. The fixed V256 [live audit and in-memory manifest witness](EVAL5_BENCHMARKS_CONTAMINATION.md#in-memory-v256-manifest-round-trip-candidate) passed pinned Ubuntu/Clang 21 AOT with live LM/MC scores and four identity or shape rejections. PR #267 admitted the opt-in `et_eval5_run_benchmark` native API, which checks both corpus tokenizer identities and requires a clean audit before scoring. The [V256 one-shot parity witness](EVAL5_BENCHMARKS_CONTAMINATION.md#v256-one-shot-runner-parity) adds owner-bound composition and exact canonical comparison to the opt-in fixture. A fresh pinned AOT run is the live acceptance gate. Installed E3 integration and general benchmark publication remain open. The opt-in [native live G3-C4 MC witness](EVAL5_BENCHMARKS_CONTAMINATION.md#native-live-g3-c4-multiple-choice-witness) scores genuine T1 windows with raw and normalized predictions that differ, live tie ordering, causal rows, and a no-publication control. Native normal, repeat, and ASan/UBSan/LSan traces agree. PR #322 (`217380a1`, CI `47915502849`) admitted `test-eval5.sh`, `test-eval5-g3c4-live-mc.sh`, and [EVAL5_IO5_QUANT_MOD5.md](EVAL5_IO5_QUANT_MOD5.md) (`scripts/test-eval5-io5-quant-mod5.sh`, 25,696-param MOD5 F16/BF16/Q8_0 audited LM+MC, 7 fail-closed rejections) into the required `wave5-native` (`24`-gate) CI suite. | active |
| DOC5 | [Corpus-to-model tutorial](DOC5_CORPUS_TO_MODEL_TUTORIAL.md) and [API reference](DOC5_API_REFERENCE.md) | CLI3, DATA4 | The current-main composition documents corpus preparation, one CPU-f32 training update, checkpoint inspection, evaluation and one-byte generation with DATA4-C v2 reports bound to exact D1 manifest bytes. The clean pinned Ubuntu 22.04/LLVM 21.1.8 walkthrough at `3fbf81a0`/tree `8861a2f7` passed 42 API source rows, 42 DATA4 source checks, the CLI3 cross-command chain, 13 installed DATA4 tests, and the integrated recipe with v2 manifest digest verification and same-summary report-swap rejection; the local SHA256SUMS receipt verifies. The earlier DOC5 successor passed 11 targeted negative probes and independent source/test review; independent composition review found no blocking defect. The exact CLI tooling union `cb321034d`/tree `da3d20e8` passed the supported Ubuntu 22.04/LLVM 21.1.8 `make test-doc5` gate on 2026-11-25: 42 API rows, 42 DATA4 checks, the CLI3 cross-command chain, 13 installed DATA4 tests, and the integrated recipe. The sealed local receipt is `eshkol-doc5-cli-union-cb321034-20261125/SHA256SUMS` (SHA-256 `c5f14c9e...`). PR #245 merged this tutorial/API composition as `5744dc44`/tree `76e6128d` after 26 required jobs passed. `test-doc5` remains an optional local gate; its exact-source result and the downloaded-binary DATA4 v2 walkthrough support the bounded documentation, while broader tutorials remain open. The entry-point refresh on main `443dad4b` adds the installed D1 validation command and flags, links the sealed CLI3 replay, and rejects malformed API symbol cells. The source gate verified 43 rows and four checker mutations. The literal recipe and 18 installed D1/DATA4 tests passed on Ubuntu 22.04 with the sealed [PR #255 CLI3 artifact](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45773952998) from accepted tree `a00f10337`. The literal recipe and 18 installed D1/DATA4 tests also passed on the verified [PR #259 CLI3 artifact](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45883398570) from exact tree `443b4fdc`. A fresh AOT walkthrough of the refresh remains unrun. The [installed BPE corpus tutorial](DOC5_BPE_CORPUS_TUTORIAL.md) verifies canonical raw T2 training, inspection, D1 publication and validation using the exact PR #262 [CLI3 artifact](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/45934721553). Replay produced byte-identical tokenizer and corpus artifacts and rejected a truncated shard. | active |

The IO5 [live GGUF F16 candidate](IO5_QUANTIZED_INTERCHANGE.md#gguf-f16-evaluation)
adds tagged mapped GGUF v3 ingress to the opt-in fixed M3 gate. It checks the
wire layout and F16 bits independently, loads the restored tied C1 model for
CPU F32 evaluation, and rejects damaged GGUF padding and payload before
publication. Live Q8_0 requires a model with compatible tensor shapes.

## Orchestrator rules

- Maintain one integration owner and a contract-change log.
- Create implementation tasks only when their declared dependencies are merged.
- Require each task to use subagents for at least independent testing/review when the
  work is non-trivial. Default to one independent reviewer for the bounded source
  and test change; add another only for a named unresolved risk.
- Prefer several bounded tasks over one cross-cutting task.
- Prefer completion-triggered handoffs and bounded waits over process polling.
  Do not repeatedly inspect an unchanged build or request duplicate status.
- Keep task handoffs to accepted contract, relevant files, exact evidence,
  unresolved findings, next gate, and commit/tree; link detailed logs.
- Review and integrate in dependency order; rerun affected downstream gates.
- Treat Eshkol-core defects as explicit upstream issues or isolated native-extension
  work, never as silent library fallbacks.
