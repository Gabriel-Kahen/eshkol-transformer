# Bounded E3 stage-3 admission successor

Status: source candidate; compiled result pending. E3 §9 remains HOLD.

The baseline is reviewed PR216 `70220bbe0d27a9a8110deeedaf873055f11ca9a6`.
The selected delta is the stage-3 package/launcher from `188169be`, one-shot
report isolation from `761cb395`, and fault-tuple sanitizer routing from
`48bc75a6`. Existing production source, numerical predicates and PR216's
causal second-normalization verifier remain unchanged. The noninstalled fault
report bypasses the separate 1,024-call arena reconciliation only for site 4,
ordinal 7, occurrence 1; all other scenarios retain their existing report.

This gate covers **one partial-pin denial after seven pins are acquired**,
absent and seeded-present gradients, with same-authority retry against a twin.
Normal, repeat, poison, and ASan/UBSan with leak detection must all complete.
It does not cover site-3 external-borrow denial, all fourteen pin prefixes,
other stage cuts, complete-call retention, or the full R1/R2 matrix.

## Candidate selection

| Candidate | Decision |
|---|---|
| `b8defea9` section-9 source union | Defer the broad mutant/N5 union; distinct later leaf evidence exists. |
| `ea3b38aa` evidence matrix | Consult its accepted-result references; do not replace the current matrix wholesale. |
| `dc565e1d` measured mode imports | Preserve its accepted bounded predecessor result; no unchanged rerun. |
| `48bc75a6` stage-3 fault sanitizer | Select with its two prerequisite source deltas above. |
| `fc049b9f` stage-7 sanitizer | Defer this separate stage-7 gate. |
| `9bdf7572` boundary sanitizer imports | Diagnostic import admission does not repair the retained arena allocation. |
| `6a2e3376` N3 mixed correctness | Defer the distinct authentic-correctness experiment. |

The independently accepted T2 numerical F source is `44c0418d`, tree
`70706c0a25cf2055815de363eec6539823a8fca8`: five layouts, normal A/B,
poison, sanitizer, three mutant kills, exit 0 in 3,750.864 seconds. Its review
is `/home/gabe/.codex/evidence/eshkol-transformer/finish-20261022/e3/numerical-a-review/REVIEW.md`,
raw seal `f6b04ae125ae58710893ef5c32d3420de7063fabd2f844a140046e1c01d6e2c1`.
This remains exact-source predecessor evidence, not a current-source carry
claim. Its earlier rejected attempt remains nonaccepting. The bounded
`dc565e1d` mode/gradient-image result likewise does not establish full R2 or
an E3 backward operation; E3 is forward-only. Complete-call retention remains
nonaccepting at `failure-arena-bytes`; this stage-3 gate cannot discharge it.

## Execution contract

After source review, freeze a clean commit/tree and invoke:

```sh
python3 scripts/launch-e3-r1-stage3-compiled.py COMMIT TREE /home/gabe/.cache/et-e3-admission-20261115-evidence/stage3
```

The launcher serializes on `/tmp/eshkol-transformer-heavy-build.lock`.
Only the lock resides under `/tmp`; `TMPDIR=/out/tmp` and every generated
artifact reside in the `/home` evidence directory. A lock-time check requires
at least 32 GiB free on that actual scratch filesystem. The source/common Git,
fe9 dependencies and pinned Q0 environment mount read-only. The network-disabled
read-only f31 image is pinned by full digest. Three CPUs, 6 GiB memory and
7 GiB memory-plus-swap are explicit tighter experimental caps, not minimum
sufficiency claims. Record actual Docker HostConfig, guest cgroup v2 limits,
peak memory/events, command GNU-time RSS, host memory/swap, scratch space,
compiler/runtime stderr and terminal custody. An OOM or timeout is a preserved
resource failure, never a numerical pass or reason to loosen assertions.
No new RAM/swap minimum has been invented from the historical 12 GiB cap.

The existing compiler timeout remains 900 seconds per package compiler call,
5,400-second package/AOT command bounds, and 14,400-second global bound.
Failure output is retained. A successful guest marker still requires host
custody eligibility and independent result review before admission.

## Preserved launch failures

The first `b4adb72e` attempt failed OCI setup before a guest process started:
the fresh worktree lacked the ignored `.deps` nested mountpoint. Attempt 2
reached and verified the guest 6 GiB memory/1 GiB swap cgroup, then stopped
before compilation: the historical launcher's global project `GIT_DIR` made
the dependency `git -C` query resolve the project revision instead of fe9.
Both attempts removed their owned containers and preserved unchanged tracked
source/digests. Their `SHA256SUMS-POSTEXIT` evidence is under
`/home/gabe/.cache/et-e3-admission-20261115-evidence/stage3{,-attempt2}`.
The focused successor creates the empty ignored mountpoint under the lock and
lets each repository's own `.git` resolve through read-only mounted metadata.
No numerical, import, failure or resource assertion is relaxed by either fix.

At the final local checkpoint under the orchestrator hold (2026-11-15),
MemAvailable was 10,201,616,384 bytes and SwapFree 836,075,520 bytes; `/home`
had 99,443,806,208 free bytes and `/tmp` 1,955,311,616 free bytes. The explicit
orchestrator instruction is to start no further memory-heavy phase until
headroom recovers.
Attempt 3 therefore remains **NOT RUN / HOLD**, with an exact byte-valued
checkpoint in `et-e3-admission-20261115-evidence/headroom-hold.json`.
This is an execution hold under the orchestrator's instruction, not a newly
invented RAM/swap admission minimum or a compiler/numerical verdict. No
package, AOT, rollback runtime, poison runtime or sanitizer runtime has run
in these two attempts. After headroom recovery, freeze the reviewed launcher
fix and run a fresh evidence directory; retain independent result review.

A separate read-only authentication probe on the corrected mount/environment
recipe passed `verify_toolchain` and printed distinct project `b4adb72e` and
dependency `fe9dfd5` identities. Its actual guest cap was 512 MiB/no swap;
no compiler ran. The `fixed-launcher-auth` logs are prerequisite verification
only and do not change the full-gate HOLD.

## Qualified-host attempt 3 diagnosis and fault-manifest repair

After host headroom recovered, attempt 3 executed `03a315019254b0f5e4e5d98e339429b0a1dbe92a`
(tree `de658fb92c697785f86d9b4269f8b22df0f8f78e`) under `/home/gabe/.cache/et-e3-admission-20261204-evidence/stage3`
(host `MemAvailable` 18,516,238,336 bytes, `SwapFree` 25,923,747,840 bytes,
scratch free 57,037,029,376 bytes; guest cgroup cap 6,442,450,944 bytes memory /
1,073,741,824 bytes swap, `oom=0`, `oom_kill=0`, elapsed 1,240.225s, clean
container custody). `corpus` (exit 0), `package-normal` (7:16.23, max RSS
6,344,096 KiB, exit 0), and `arena-normal` (0:00.40, exit 0) all passed.
`package-sanitized` (13:10.73, max RSS 5,495,564 KiB) compiled every object
including ASan-instrumented `private.o` (`prepare_eshkol_asan_ir.py` /
`check_asan_ir.py` verified 2,780 `sanitize_address` definitions) and failed
only at `scripts/e3-retention-sanitizer-import-policy.sh:25`
(`error: E3 retention sanitized noninstrumentation imports differ`), retaining
`/home/gabe/.cache/et-e3-admission-20261204-evidence/stage3/tmp/eshkol-transformer-e1b.UmzJC2`.

Object-level inspection of `UmzJC2` confirmed that the fault sanitized manifests
were stale copies of the pre-ASan-IR `retention` 175/51 inventories (from
`0edc137c`), whereas full ASan instrumentation of `private.asan.ll` -> `private.o`
(alongside ASan-compiled `package-bridge.o`, `package-native-*.o`, and
`providers/*/*.o`) produces exactly 231 undefined symbols:

- **172 non-instrumentation symbols** (0 unintended imports): the 3 raw libc
  memory intrinsics `memcpy`, `memmove`, and `memset` are absent because
  `llvm.memcpy`/`llvm.memmove`/`llvm.memset` in `private.asan.ll` and all C
  objects lower to `__asan_memcpy`/`__asan_memmove`/`__asan_memset`. Relative to
  the normal 178-symbol `expected-undefined.txt`, exactly 2 symbols are added
  (`bcmp`, `puts`) and 8 are absent (`eshkol_ad_seed_flag`,
  `eshkol_runtime_fatal`, `eshkol_taylor_lift_ad_node`, `memcmp`, `memcpy`,
  `memmove`, `memset`, `printf`).
- **59 instrumentation symbols**: the 8 additional symbols
  (`__asan_alloca_poison`, `__asan_allocas_unpoison`, `__asan_load1`,
  `__asan_load8`, `__asan_store1`, `__asan_store2`, `__asan_store4`,
  `__asan_store8`) originate exclusively from ASan-instrumented `private.o`.

The repair updates `fault_package_sanitized_noninstrumentation_undefined_symbols.txt`
(172), `fault_package_sanitized_instrumentation_undefined_symbols.txt` (59), and
only the `fault)` branch of `scripts/e3-retention-sanitizer-import-policy.sh`
(172/59/2/8, with `LC_ALL=C comm` matching `LC_ALL=C sort -u`), leaving
`retention` and `retention-first-eval-mutant` untouched at 175/51/2/5. No
numerical, import, failure, or resource assertion is relaxed.

## Qualified-host attempt 4 diagnosis and runtime-harness repair

Attempt 4 executed reviewed commit `c0378c08552a1b948d225a76044d9774fc9598bb`
(tree `3f6385498a706356a1f1fe6e8008456d8f1f39da`) under
`/home/gabe/.cache/et-e3-admission-20261205-evidence/stage3` (`oom=0`,
`oom_kill=0`, elapsed 1,238s, clean container custody). Every build and
packaging step (`corpus`, `package-normal`, `arena-normal`,
`package-sanitized`, `arena-sanitized`, `compile-normal`, `compile-sanitized`)
exited `0`. Runtime execution (`runtime-normal-absent`) then uncovered two
test-harness defects in the previously unexecuted `b4adb72e`/`44b6a93f` source:

1. **Unboxed C-ABI scenario handle in `tests/e3_private/r1_stage3_runtime.esk`**:
   `et_e3_fault_run_v1` unboxes argument 0 with `et_e1b_box_value_v1` (expecting
   a 1-element vector box, matching `teardown` on line 44), whereas lines
   21–31 passed the 6-element `scenario` vector directly, trapping with
   `SIGILL` (exit 132). Wrapping `(define scenario-box (vector scenario))`
   matches the exact E1B boxing ABI.
2. **Single-frame P1 test seam collision in `e3-test-fault-make-twin`
   (`tests/e3_private/fault_driver.esk`)**: `p1-e3-test-seam`
   (`scripts/generate-e3-p1-mode-test-variant.py`, pinned digest
   `4dfed837...`) intentionally binds to exactly one P1 mode token per process.
   Because `e3-test-fault-make-twin` runs before `e3-test-retention-prepare`,
   calling `e3-test-retention-set-mixed!` on the twin's frame consumed the
   singleton seam, causing `e3-test-retention-prepare`'s primary frame to fail
   with `E3-RETENTION-FAIL: fixed-mixed17` (exit 134). `e3-test-fault-make-twin`
   now evaluates the twin directly via `e3-evaluate-into!` (which enters eval
   mode across all 17 nodes regardless of initial modes) and verifies
   `twin-cursor`, `twin-metrics`, and `twin-model-image`, leaving
   `p1-e3-test-seam` exclusively for the primary fault frame's mixed-17
   preservation witness.

No production source, P1 variant digest, symbol inventory, numerical predicate,
or failure/resource assertion is relaxed.

## Qualified-host attempt 5 diagnosis and zero-heap-borrow probe repair

Attempt 5 executed reviewed commit `1a0a98fb8a9a118270b8ee309eb6b47126851615`
(tree `dddeb548de61f4ec37a67cdc8c45b9555c51a5f3`) under
`/home/gabe/.cache/et-e3-admission-20261205-evidence/stage3-r2` (`oom=0`,
`oom_kill=0`, elapsed 1,243.7s, clean container custody). Every build step
passed (`corpus`, `package-normal`, `arena-normal`, `package-sanitized`,
`arena-sanitized`, `compile-normal`, `compile-sanitized`), and runtime
execution passed `prepare` (twin + primary frame + mixed-17 + sentinels), the
Stage-3 partial-pin denial at `site=4, role=7`, `first-error`, `one-shot`,
`cursor`, `output`, `modes`, `model`, and `rng` (with zero ASan/UBSan
diagnostics in `runtime-sanitized` for both `absent` and `present`), then
stopped at `E3-FAULT-FAIL: owners` (`e3-test-fault-probes-restored?` in
`tests/e3_private/fault_driver.esk:87`).

Direct measurement of all 29 probes (`et_e3_test_retention_probe_v1(0..28)`)
before and after the Stage-3 fault confirmed that every single probe was
bit-identical (`0=97 1=28 2=0 3=0 4=0 5=0 6=0 7=77 8=0 9=0 10=1 11=0 12=0
13=6816 14=0 15=0 16=0 17=1 18=1 19=1936 20=0 21=0 22=1 23=0 24=0 25=2 26=0
27=1 28=96`), because `e3_frame.c` uses zero-allocation stack-scoped guards
(`et_f32_tensor_scoped_begin_internal`) and frame-embedded pins
(`et_g3t_model_pins_begin_internal`), never calling
`et_f32_tensor_borrow_begin_v1`. Changing `(> begins 0)` to `(>= begins 0)` in
`e3-test-fault-probes-restored?` admits zero heap borrows while preserving all
29 live/retired/event/byte conservation checks and rejecting negative or
unbalanced deltas. Full compiled stage-3 execution on the repaired commit
remains pending independent review.
