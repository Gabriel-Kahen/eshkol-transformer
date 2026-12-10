# CPU-v1 release evidence

Reconciled on 2026-12-10 against main `6e27fae78bdd79c49c6b79a1e4ac480e75568f78`
(tree `cd6fee1524e0d1decce4cfb3956cd96cc27d6906`). The
[first-release criterion](../README.md#first-release-criterion) requires
deterministic byte-level training, exact checkpoint resume, held-out loss
improvement and generation through the Eshkol model and training loop. The
[accepted integration profile](https://github.com/Gabriel-Kahen/eshkol-transformer/blob/6368785d/docs/CPU_V1_PROFILE.md)
requires a single CPU-f32 C4 model and its authenticated trained state through
the whole workflow. The [integration gates](QUALITY_GATES.md#required-integration-gates)
also require forward/gradient parity, fixed-seed reproducibility, AOT/JIT
parity, bounded training memory and save/reload generation equivalence.

| Gate | Verified receipt and scope |
| --- | --- |
| Installed trainer | PR #303 admitted the fixed public trainer suite for true-f32 metrics, evaluation, one-batch overfit, held-out improvement and exact fresh-process resume. PR #322's supported `tr3-public-installed` passed again. [Job](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47915502849/job/146964392127) |
| CLI3 and C2 | PR #304 closed the C2 #121 handler-order gate and recorded fixed-profile `1+1` vs `2` parity. PR #265's independently replayed binary establishes full C2 byte equality over `4`, `1+3` and chained updates, with fixed context two and one-byte generation. PR #322's `cli3-commands` and six C2 groups passed. [Binary receipt](CLI3_FIXED_BINARY_ARTIFACT.md#current-accepted-scope), [run](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47915502849) |
| Terminal generation | PRs #304/#308 merged bounded P2/G2 two-token generation with first/second-token EOS and C1-weight save/reload. PR #311 admitted its public package and separate CLI gate to CI, and #317 added C4 manual prefill/decode. PR #322's `g3g-p2g2-public` passed. The C1 persistence witness uses deterministically perturbed weights, and the C4 CLI uses a separate model route from the context-two trainer. [Package](g3/G3_C4_P2_G2_PUBLIC_PACKAGE.md), [job](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47915502849/job/146964392143) |
| Historical trained reader and resume | The privately compiled context-two trained-pair FILE reader (`7c4f3305`) was independently accepted for data authentication and typed failure categories. Its fresh consumer successor (`f4214f6a`) also compared all 14 parameter planes and a P1/G1 replay against a sealed producer transcript. The separate C4 training-resume witness (`a2626f12`) compared the complete 25,504-byte A250/B250 checkpoints in distinct processes. [Fresh consumer receipt](https://github.com/Gabriel-Kahen/eshkol-transformer/blob/9659c148/docs/g3/G3_R_TRAINED_FRESH_CONSUMER_SOURCE_LEAF.md), [C4 resume receipt](https://github.com/Gabriel-Kahen/eshkol-transformer/blob/9b281a96/docs/WAVE3_COMPLETION.md#current-execution-receipts) |
| Historical trained C4 generation continuation | The independently accepted private B250 run (`840f546f`, tree `c492e9da`) restored the same trained C4 checkpoint in two fresh processes. The producer persisted a 400-byte P3 record and 4,768 model bytes. The consumer matched the uninterrupted terminal IDs, cache length, T1 text and RNG at second-token EOS41. This is the frozen normal-mode diagnostic. Current-source execution, sanitizer, and installed workflow admission remain open. [B250 result](https://github.com/Gabriel-Kahen/eshkol-transformer/commit/30d8468bb755affdbb6c6c234a21dab0d7213267) |

PR #322 and its merge share tree `fd03ccd5995e48cc4b1ce20bb22b6e3c6a6cf07a`.
Main at the audited baseline adds only the PR #323 roadmap change to
that merge. The [PR #322 CLI3 artifact](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47915502849/artifacts/16102749567)
passed an independent offline Ubuntu 22.04 x86-64 replay. The artifact's
source tree, GitHub ZIP digest, archive seals and executable digest
`a4239b106267099fd25ce116f59dea1ae112b760e316d86a6c4ccdf1cf90c668`
matched. The downloaded fixture verified corpus report binding, exact
`1+1` versus `2` C2 bytes, evaluation, and one-byte greedy generation.

The historical reader, resume, and C4 continuation results retain their
original independent reviews. Some generated files are now absent from
local storage. All still-present members of the five checked historical
run manifests matched their sealed hashes.

## Authentic SAVE and reader

The frozen one-use replay on `4d319644`/tree `19506579` passed generated
Eshkol normal/repeat and native-provider sanitizer modes with independent
oracles. Its retained result seal is `fbddbd5b6cde771ef9553590e10805779034f10db8726a64c0abf80c69aeb5d4`.
The separate SAVE attempts on `4d319644`, `5bdf7ee7` and `af74590e`
are consumed. They reached, in order, the external header-closure mismatch,
the overly broad no-SAVE IR check, and the private reader's oversized UTF-8
fixture. The third retained a successful 10-check public producer and a
canonical 3,039-byte roundtrip, then failed before complete reader parity.
The November 27 preparations pin historical source, including the repaired
UTF-8 fixture. [Historical recovery](https://github.com/Gabriel-Kahen/eshkol-transformer/commit/d7bc9cff9fc08f3d77e4691b58092734094e8072)

This port stages the authentic public LOAD/SAVE and no-SAVE control, the
same-image private FILE reader and the [original one-use custody controller](G3R_ONE_USE_LAUNCHER.md).
It reuses the strict external-header collector for the existing C2 manifest.
The new unclaimed package pins `efb06cba4e5c77aaddcc0ca852169058518607ae`,
tree `2b5c246743db8712581ba54b5fd5fde804ee0efd`. Independent review verified
the source closure and preparation seal
`a9aa9d20ef37b27564e89b3731368e45a0594c462c71bb303a27cf823310234d`.
On December 10, the orchestration lock was occupied, and the measured Docker
and scratch space was about 16.9 GiB each against the 32 GiB floor. The next
gate is locked preflight and normal/repeat/native sanitizer execution on
a qualified host. The fixture starts from the canonical C2 seed. A successful
run will establish exact SAVE bytes and same-image reader parity in that scope.

Full admission still requires an installed C4 workflow through training,
C2 checkpoint resume, held-out evaluation, multiple-token/EOS generation
and fresh-process generation continuation on the same trained model. It also
requires the scoped E3 matrix, independent result review, affected CI and
merged-main checks, and a retained installed release binary and walkthrough.
Keep the [combined Wave 3 candidate](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/214)
separate from the accepted component receipts.
