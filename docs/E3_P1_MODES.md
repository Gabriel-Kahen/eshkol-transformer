# E3-P1 mode restoration evidence ledger

Issue [#108](https://github.com/Gabriel-Kahen/eshkol-transformer/issues/108)
implements the accepted [exact private contract](e3/E3_P1_MODES_CONTRACT.md).
This ledger starts at merged contract commit
`ba0e37d06076d0a16c473ff742ab95723cb2cb89`, tree
`221e00c9c258841995195a051b9f44df515679b9`.

[PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304)
integrated the fixed-runtime P1 qualification as
`27eab184b5ea8a9a3115d6946746526017160acc`.
Independent review and all 26 required jobs passed on exact tree
`22647be41cb3951f776ed4ffddfc4324401752a0` with Ubuntu 22.04/LLVM 21.1.8
and `fe9dfd52`. The remaining measurements and full E3 frame work are tracked
below. [Exact hosted evidence](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47392694479/job/145299167959)

The former root-publication and constructor prerequisites were resolved by
frozen runtime candidate `81298b4a9608fb92eb6f351a2eabd8392da7d9ef` and are
now pinned to merged runtime `fe9dfd5241a1f4c4f58dee8442f44e4ff95e55b9` in
`toolchain/eshkol.lock`. The focused supported-container evidence below
exercises the complete P1 bind helper across all six constructor and six
checked-promotion allocation boundaries on current 73-slot canonical P1
(including the 11-slot intrusive active-list record added in `ca21861e`).
Earlier blocked-runtime findings document why the repaired runtime is required.

## Scope and stable boundary

Canonical P1 gains lexical slots 64–68, for a total of 69. The first 64
closures, 18 installed operations, 46 named internal operations, existing native
identity ABI, and public source remain unchanged. The five E3-only wrappers in
`native/e3_p1_modes_extension.esk` dispatch bind/prepare/enter/restore/unbind
with arities 2/1/1/1/1. They are source-private Eshkol calls and supply no
native export, generic authority, alternate P1 module, or shared guard.

The real topology has 17 distinct module nodes, including distinct tied head and
token-embedding nodes. P1 authenticates its own model/provider/topology. A fixture's
private frame key proves only P1 helper semantics. Genuine E3 frame/model admission,
the shared guard and fixed14 pins, cursor restoration, six-output publication,
and the outward E3 error table remain downstream obligations.

The canonical source is generated from the trusted section of
`templates/p1/module_roots.esk.tmpl`; both copies must agree. The unchanged
`tools/p1/module_surface.tsv` describes named provides, not the 69-element lexical
vector. Its 18 public plus 46 internal names must not be expanded to add these
source-private helpers. `scripts/check-e3-p1-contract.py` pins the inherited
closures and top-level forms to the merged base, checks the exact five wrappers,
and checks source/template agreement. It is a development structural check;
compiled lifetime and nonallocation evidence is separately required.

## Inherited package inventory

Counts below are the checked-in merged-base manifests. Every listed artifact
inherits the same canonical P1 source and consequently requires candidate evidence.
Global/export counts count the six E1 accessors separately from package exports.

| Inheritor | Manifest prefix | Globals / package exports | Eshkol sources | Native sources |
|---|---|---:|---:|---:|
| P1 | `native/p1_package` | 24 / 18 | 4 | No separate closure manifest |
| C1 | `native/c1_checkpoint` | Internal checkpoint source gate | 8 | Native I/O tested separately |
| T1 | `native/t1_wave1` | 47 / 41 | 10 | No separate closure manifest |
| T2 | `native/t2_wave2` | 47 / 41 | 12 | No separate closure manifest |
| I2 | `native/i2_wave2` | 47 / 41 | 13 | No separate closure manifest |
| O2 | `native/o2_wave2` | 53 / 47 | 15 | 29 |
| D2 | `native/d2_wave2` | 58 / 52 | 18 | Native carrier gate separately |
| K2 | `native/k2_wave2` | 59 / 53 | 15 | 29 |
| C2 | `native/c2_wave2` | 81 / 75 | 32 | 53 |
| M3T | `native/m3t_package` | 85 / 79 | 15 | 36 |
| M3 | `native/m3_package` | 93 / 87 | 18 | 40 |

Additional explicit P1-containing closures are
`t2_wave2_d1_test_source_closure.txt`,
`c2_checkpoint_load_source_closure.txt`,
`c2_checkpoint_save_source_closure.txt`,
`c2_d2_cursor_pair_source_closure.txt`,
`c2_model_encode_source_closure.txt`,
`c2_o2_encode_source_closure.txt`, and
`c2_training_state_source_closure.txt`, all under `native/`.
These require the same source and isolation review; they are not independent
registry owners to link together.

The lexical append adds no dependency path to these closures and must not make
them load the E3 wrapper file. Existing defined-symbol, public-export,
public-string, rename, archive-member, facade, and native-source manifests should
remain unchanged. A compiler-generated private-symbol or undefined-runtime delta
must be measured and reviewed individually before any relevant exact allowlist
is edited. The shared builder localizes every nonpublic definition; private symbol
renumbering alone is not justification to add exports or public strings.

The existing package policies authenticate exact repository input tuples and
paths; their source-closure lists do not hash the P1 source contents. Final
source/wrapper digests and approved builder registration must therefore be
recorded explicitly. The baseline canonical P1 source SHA-256 is
`4e8ecb142b2103f16f3883237db5596172779a29b96c39d376fdfbe64cb030d6`.
No blanket allowlist regeneration is authorized.

## Build and retention obligations

The shared E1B builder compiles strict, no-stdlib shared-library IR, then compiles
that IR with the verified native compiler. Its current command does not explicitly
set an Eshkol optimization level. Several direct predecessor tests intentionally
use `--optimize 0`; optimized lifetime probes explicitly use `-O 2`. Changing
either mode changes the evidence and requires separate approval and measurement.
Preserving source-level exports does not establish byte-identical artifacts,
generated private symbols, fixed arena costs, or compile-time resources.

The new root holder, lexical closures, and captured environments may add fixed
retention even in predecessors that never invoke E3 helpers. Measure initialized
baseline and candidate root arena bytes, native live/retired controls and bytes,
binary/object sizes, compile time, and peak RSS using identical profiles. Record
the exact compiler/source digests and actual flags for each measurement.

An active binding owns a token, record, list cell and three fixed vectors of 17
entries. Unbind clears record slots 2–7 and leaves an inert identity tombstone.
Successful and failed setup retention is cumulative and must be measured apart
from repeated evaluation. The repeated-call claim is limited to reuse of one
already-bound token/arrays. It does not establish bounded total frame creation.

Existing D2/K2/C2/M3T optimized 1,024/8,192 checks require exact root-arena
equality. Existing M3 retention evidence explicitly reports cumulative costs and
must retain its semantics and native accounting. None of those results may be
inferred from the new helper-only resource witness.

## Candidate evidence

| Proof | Required recorded evidence | Current disposition |
|---|---|---|
| Source preservation | First64, unchanged public/named surface, template agreement, wrapper slots/arities, source digests | Exact first64/first71, 73-slot total, unchanged public surface, generated roots and source digests pass |
| Topology/modes | Real17-node tree; exact mixed train/eval restoration; all identity/topology/mode corruptions rejected before writes | O0 749-check and O2 1,075-check fixtures pass on `fe9dfd52`; all17 preserved across focused setup failures |
| Lifecycle/statuses | Exact 0–4 statuses, every phase transition, copied/foreign/dead tokens and comparator reentry | O0 statuses/lifecycle and genuine protected-comparator reentry for all five wrappers pass on `fe9dfd52` |
| Root lifetime | Bind in short region; read back canonical token; poisoned exit and successful reuse | Supported O2 poisoned short-region bind/readback/reuse passes on `fe9dfd52` |
| Setup atomicity | Every allocation and barrier failpoint; untouched setup output/modes; dead published records clear frame/model roots | Six constructor (`0,288,576,864,896,1088`) plus six checked-promotion (`0,48,240,272,560,848`) boundaries pass in single clean exit-0 `scripts/test-e3-p1-final-runtime.sh` run on `fe9dfd52` (exact 1,135-fail/1,136-pass boundary verified) |
| Nonallocating tails | Allocation-disabled prepare/enter/prepared-restore/entered-restore/unbind; exact counters | Supported O2 real bounded-arena profile passes on `fe9dfd52` |
| Reuse | Separate 1,024/8,192 token-reuse arena/native/cumulative allocation counters and peak RSS | Supported O2 profile on `fe9dfd52` passes exact zero deltas and equal 7,602,176-byte cumulative arena totals |
| Inherited packages | Each row above: exact public/local/undefined/source/native/archive inventories, public-caller/hostile-link negatives, determinism | The required suites passed on the integrated tree. The per-inheritor inventory and dedicated provenance comparison remain open. [Supported run](https://github.com/Gabriel-Kahen/eshkol-transformer/actions/runs/47392694479) |
| Fixed setup cost | Per-inheritor baseline/candidate root bytes and artifact/build resources; success/dead/failed bind separately | Dedicated per-inheritor comparison remains open. |
| Supported acceptance | Exact candidate commit/tree, independent review, supported Ubuntu22/LLVM21 run and complete original suite union | Focused runtime and 26 required jobs passed on the integrated tree. [PR #304](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/304) |

The current E3 frame, complete-call retention, and fault-matrix gates are
tracked in the [E3 qualification ledger](e3/E3_STAGE3_ADMISSION_20261115.md).

## Recorded blocked-work checkpoint

The independently reviewed diagnostic is commit
`c388b42d6f9444a07450fbd0760a3b8f572cd5dc`, tree
`9452b5615cc4e0f9e3aa744c1b239e550090a8d8`, based on the contract commit above.
It contains only the diagnostic script and three small fixtures. It is deliberately
absent from default green gates. No PR or full CI was launched for this blocked
checkpoint.

The unaccepted helper/source-static checkpoint is commit
`f8015ef8eb84443c22e649e473b6840551ada563`, tree
`432f6fff1838a25270cea640451da1d96a045960`. Canonical module SHA-256 is
`805388596d234c9d652074983d4a23f11b5dc740a50bc99abf6c0c55ee8920ed`;
the wrapper SHA-256 is
`9e6580896b98a46156763ad70b5466c98bd98476d063f68dd0d31c672cdfa646`.
This checkpoint is unsuitable for integration until the publication prerequisite
and all pending runtime/package gates are satisfied.

Exact compatibility invocation:

```sh
ESHKOL_SOURCE_DIR=/home/gabe/.codex/worktrees/7fca/eshkol-transformer/.deps/eshkol-src \
ESHKOL_BUILD_DIR=/home/gabe/.codex/worktrees/7fca/eshkol-transformer/.deps/eshkol-build \
ESHKOL_ALLOW_UNSUPPORTED_HOST=1 LLVM_CONFIG_EXECUTABLE=llvm-config \
/usr/bin/bash scripts/test-e3-p1-runtime-barrier.sh
```

Result: **exit1, required promotion guarantee violated**. The normal C++ and
Eshkol AOT cases report zero regional edges and survive poisoned region exit.
For each execution route, injected stages0..5 leave respectively6/5/4/3/2/1
regional graph edges. Every failure case retires its holder before region exit;
no reclaimed pointer is dereferenced. The test changes the target arena's bounded
capacity/used controls temporarily and resets them only for diagnostic teardown;
this is not a production rollback mechanism or a natural-memory-exhaustion claim.

The script records exact compile/link/run commands, provenance and artifact hashes
under `build/e3-p1-runtime-barrier-diagnostic/`. Compiler SHA-256 is
`3e0b923e2e272a89474dff6739b6a2023d71ae483863a64b685ec8ea71ca1cc0`;
runtime archive SHA-256 is
`580946c291d88e2008de02202b8e07942e7b85c0ac9c6b7f861397c1d115e240`.
No shared dependency was modified or rebuilt.

Source-static checks pass with `python3 scripts/check-e3-p1-contract.py`,
`/usr/bin/bash scripts/generate-p1-roots.sh --check`, and `git diff --check`.
The initial full-source smoke compilation exposed one draft parenthesis defect,
which was corrected. Its replacement emitted IR over canonical M3/P1 and the
five wrappers. Independent inspection of that draft IR found compiler-generated
nursery allocations/interrupt polls around mutating named-let loops. The current
source replaces the fixed17/6 store tails with explicit stores, captures root-owned
mode/provider symbols, and checks exact integer phases. That checkpoint had not
been recompiled or proved nonallocating; the older IR is defect evidence only. The
obsolete AOT build was stopped after the publication hold and source corrections;
at that checkpoint no smoke execution, candidate runtime success, resource slope,
or supported acceptance was established. The later ordinary result is recorded below.

Three independent Astra/high lanes handled implementation, lifetime diagnostics,
and package evidence. The lifetime lane's executed findings were independently
confirmed by root; that agent later encountered a platform safety/model error
before completing final design review. The implementation lane independently
reviewed the source corrections and the [upstream design proposal](e3/E3_P1_CHECKED_PROMOTION_PROPOSAL.md).
It found no additional design blocker beyond that proposal's explicit upstream,
coexistence and evidence conditions. This is conditional design review, not a
patch-ready verdict or approval of the blocked implementation for integration.


## Checked-promotion prerequisite refinement

The [upstream proposal](e3/E3_P1_CHECKED_PROMOTION_PROPOSAL.md) now inventories
all native callers sharing the forwarding map. Its proposed P0–P3 transition uses
one checked transactional engine, safe scalar/result compatibility adapters,
prepublication batch staging for vector copies/recycle/unwind, and explicit
retirement of the old postwrite range ABI. Independent design review requires
current-depth handle retirement only after successful staging and a zero-allocation
emergency unwind path before any batch scratch/map allocation. These are proposed
implementation obligations, not proved runtime behavior. The sole upstream owner,
ABI transition, exact patch and new toolchain pin remain root decisions.

A separate constructor gap was found in a small strict/no-stdlib emitted-object
probe at the same pin: `(vector key #f)` and `(make-vector 17 #f)` each call
`eshkol_allocate_vector` and immediately store through its result, without a null
check. The pinned allocator can return null. The local IR call/store pairs are
2786–2787 and 2804–2805 in `.tmp/e3-p1/resume/constructor.o.ll`.
This is static source/IR evidence only; constructor exhaustion was not executed.
Promotion repair alone therefore cannot satisfy every bind-allocation failpoint.
The exact vector, cons and cleanup-handler constructor closure needs its own
root-approved prerequisite audit and tests.

The read-only upstream check found issue713 still open and the same failure-as-old-
pointer behavior in current `runtime_regions.cpp` blob
`15d5e06e46f5de290169dbd6a54ec52d8aa4810d` (last modifying commit
`0c0436d5c76861023d07ad36b4cb8f4dfa21da02`). This is a source comparison;
no newer upstream compiler/runtime was built or tested.


## Ordinary-path continuation result

The expanded `tests/e3_p1/modes_smoke.esk` compiled and ran successfully over the
current canonical source SHA above. It uses the genuine M3 constructor and existing
opaque P1/I2 APIs. A separate exact17-node parameterless I2 tree supplies observable
mixed modes; it proves P1 topology/mode behavior, not genuine E3 or M3 admission.
All **749 checks passed**, including genuine M3's 15 logical parameter paths and
head/token tie, statuses0–4, malformed setup/copied/foreign/dead tokens, lifecycle
rejection/retry, all17 mixed-mode restoration, independent bindings, a simulated
caught failure and eight ordinary reuses, constructible unsupported topologies,
and rebinding. No raw authority or production API changed in this continuation.
The test-only unavailable `length` call was replaced with a local bounded counter
before the successful compile.

The same verified read-only pin/compiler/runtime was used, with explicit `-O 0`,
`--strict-types`, `--no-stdlib`, `--dump-ir`, JIT caching disabled, and canonical
P1/C1/T1/source/library/native include roots. The existing local native support
archive links genuine I2/P1/M3 prerequisites; it is not an accepted package artifact.
Exact successful compilation command from the repository root:

```sh
root="$PWD"
cd build/e3-p1
ESHKOL_CXX_COMPILER=/usr/bin/clang++ ESHKOL_JIT_CACHE=0 \
ESHKOL_LIB_DIR="$root/lib" XDG_CACHE_HOME="$root/.tmp/e3-p1/cache" \
timeout --foreground --signal=TERM --kill-after=5s 600s \
/home/gabe/.codex/worktrees/7fca/eshkol-transformer/.deps/eshkol-build/eshkol-run \
  --strict-types --no-stdlib -O 0 --dump-ir \
  --emit-depfile "$root/build/e3-p1/ordinary.d" \
  -I "$root/internal/p1/lib" -I "$root/internal/c1/lib" \
  -I "$root/internal/t1/lib" -I "$root/src" -I "$root/lib" -I "$root/native" \
  -L "$root/build/e3-p1/native" --lib e3_p1_test_runtime \
  "$root/tests/e3_p1/modes_smoke.esk" -o "$root/build/e3-p1/modes-ordinary"
timeout --foreground --signal=TERM --kill-after=5s 30s ./modes-ordinary
```

Both commands exited0; execution printed `E3-P1-MODES-ORDINARY-PASS checks=749`.
Compilation wall time was84.443 seconds and child peak RSS3,480,468KiB,
measured through Python monotonic time and `getrusage(RUSAGE_CHILDREN)` around the
bounded compiler subprocess. Binary size is54,180,752 bytes; emitted IR size is
615,734,304 bytes. These are one local build's measurements, not a baseline
comparison or accepted performance budget. The requested dependency file was not
emitted at that path; no compiled source-closure proof is inferred.

| Local artifact | SHA-256 |
|---|---|
| Ordinary fixture | `729b98f1a04e7e26adf8fac305dcccceebcd4c5853dfa55c956e048d324d7e63` |
| Executed binary | `6126fc1129788057e6b2d055a2acb14af3b4b03d964eea3b3d15b187bdc773b5` |
| Emitted current O0 IR | `00fb555d93a5bd24afc33590cb69db84e0b8f628282cfd208a994087560848f2` |
| Existing local native support archive | `1aba5bd3d053a56f812dc83a8e5226673ff51e11d72ce6e116542376053dea2a` |

Local command/log/timing records remain under `.tmp/e3-p1/resume/`; generated
artifacts are deliberately absent from Git. This run does not disable allocation,
exercise setup exhaustion, bind across a poisoned short region, prove optimized
code behavior, or establish supported Ubuntu22/LLVM21 acceptance. The diagnostic
publication failure still blocks integration. All inherited-package, fixed-cost,
1,024/8,192 reuse and full independent runtime review obligations remain pending.


Independent inspection of the current O0 IR linked source helper definitions to
`modes_smoke_lambda_331` (retire),335 (prepare),336 (enter),337 (restore),338
(unbind). Their direct calls contain no named-let, nursery recycle, region-entry
or interrupt-poll operations. Retire/prepare/enter/restore have respectively
8/18/18/35 fixed barrier sites and no indirect calls after their first barrier;
unbind delegates retirement. No symbol-interning call appears in those closures.
This confirms removal of the earlier mutating-loop lowering defect in this O0
artifact only. Generic type/error branches still contain allocation and raising;
allocation-disabled valid-path instrumentation and optimized proof were pending
at that checkpoint and are recorded separately below.

## Final-runtime focused acceptance

The focused acceptance profile uses frozen runtime source commit
`81298b4a9608fb92eb6f351a2eabd8392da7d9ef`, tree
`7669312845a9d8d372006af52271045e69505813`, packaged runner SHA-256
`4a0e6303f7b85ed06fb753b52b62155235a3a77bca6c32aeb17241a28ed80be1`,
and runtime archive SHA-256
`c32bb593ac1f365f3cbeaefd581704c4be029a4aa8877db29463d0e12356c168`.
It ran in immutable Ubuntu22/LLVM21.1.8 image
`sha256:f31d1db76958339e6ebd2a2f667052cdb85aeb5229914ffb10ac4fcdc6db22e6`
with networking disabled. The manifest
`tests/e3_p1/final_runtime_candidate.tsv` pins those inputs and every test/source
digest; `scripts/test-e3-p1-final-runtime.sh` records commands, provenance,
hashes, timing and compact results under `build/e3-p1-final-runtime.*`.

The unchanged O0 profile passed all749 existing checks. A distinct `-O 2`
profile passed1,075 checks at both1,024 and8,192 reuse horizons. It constructs a
genuine M3 model and an independently observable exact17-node mixed-mode tree,
binds from a poisoned short region, reads back and reuses the canonical token,
and invokes bind/prepare/enter/prepared-restore/entered-restore/unbind from a
genuine P1 protected-storage comparator callback. Every reentrant call returned
status2 before writes and every all17 mode check remained exact.

The optimized valid tails ran while the real process root arena was temporarily
bounded with zero remaining capacity. Prepare, enter, prepared restore, entered
restore, and unbind succeeded. The reuse loops executed exactly3,072 and24,576
operations. Both horizons reported zero deltas for root used bytes, cumulative
arena capacity, arena blocks, P1 native live entries and P1 native tombstones.
The process-level cumulative arena total was exactly7,405,568 bytes at both
horizons. Observed peak RSS was39,324KiB at1,024 and39,128KiB at8,192; RSS is
reported, not used as an equality gate.

Compilation was intentionally separate from the delivered builder flags and
was resource-intensive. The unchanged O0 profile used3,247,036KiB peak RSS in
74.80 seconds; the O2 main profile used4,265,536KiB in832.83 seconds; and the O2
failure profile used3,951,764KiB in682.59 seconds. Each compiler was wrapped in
an explicit900- or1,200-second timeout. These are observed build resources, not
portable limits.

The setup-failure artifact runs one failpoint in a fresh process. Exact
constructor budgets `0,288,576,864,896,1056` fail before each of the three17-slot
vectors, token, record and cons allocations with runtime allocation condition1.
Exact root budgets `0,48,208,240,528,816` fail at each corresponding
transactional graph-copy boundary with promotion condition2. All12 runs preserve
setup output and all17 mixed modes, change neither arena capacity nor block count,
and successfully bind/prepare/enter/restore/unbind the same model afterward.
The reported used-byte delta equals the admitted prefix budget in every case;
this is explicit cumulative failed-setup cost, not a flat failed-bind claim.

The test-only C++ shim changes only the selected arena's existing `bounded` and
current-block `used` controls. It neither replaces nor wraps an allocator. It
records the exact counters before restoring those controls for test teardown;
that restoration is not a production rollback mechanism. The generic comparator
arm is confined to `tests/p1/providers/p1_test/tensor_provider.esk`; no production
P1 or runtime API changed.

This closes the focused optimized lifetime, setup atomicity, comparator reentry
and reuse rows. It does not establish arbitrary host OOM behavior, total frame
creation bounds, inherited package fixed costs, archive/manifest isolation for
every inheritor, the complete repository suite union, or full E3 frame/error/
guard composition. Those remain integration-owner gates.

## Repinned `fe9dfd52` focused runtime verification

The manifest `tests/e3_p1/final_runtime_candidate.tsv` and runner
`scripts/test-e3-p1-final-runtime.sh` now bind the current `toolchain/eshkol.lock`
pin (lock SHA-256 `8c168f5d560781245f6d4c73f695e72cbafa413b606d50bc7c36d2119acd9efe`):
runtime commit `fe9dfd5241a1f4c4f58dee8442f44e4ff95e55b9`, tree
`66c21f7ec19b1b4a42199fa30ed8e0e9727021bf`, runner SHA-256
`55a552fbf25a2c26daf2f951ad4ff0a9259228ba41f88bed70083849444683b2`, runtime
archive SHA-256 `32cd446a3aeaa2e78bbe49b0c04cda961b8e1eeb7bb0ea53ec5e55c11f0c183e`,
and the current 73-slot P1 source/template/O0-smoke hashes
(`internal/p1/lib/transformer/module.esk` `8629d7ee...`,
`templates/p1/module_roots.esk.tmpl` `47049776...`,
`tests/e3_p1/modes_smoke.esk` `217a508c...`). Hardcoded `/tmp` paths were
removed in favor of `E3_P1_RUNTIME_CANDIDATE_DIR`/`ESHKOL_BUILD_DIR` and
`E3_P1_RUNTIME_SOURCE_DIR`/`ESHKOL_SOURCE_DIR` with fail-closed validation
against `eshkol-transformer-provenance.tsv`, `CMakeCache.txt`, and a live `nm`
production symbol audit.

Measured in a single clean end-to-end exit-0 run of
`scripts/test-e3-p1-final-runtime.sh` on clean commit
`7ae3c6fd886e6c5938ea3559c86ffd199bf155f5` (tree
`1cd91e217dadf7e5390fff64faba6532e24b0fd3`) inside immutable Ubuntu 22.04 / LLVM
21.1.8 image `eshkol-checked-promotion-llvm21:20260922`
(`sha256:f31d1db76958339e6ebd2a2f667052cdb85aeb5229914ffb10ac4fcdc6db22e6`,
`--network none --memory=7g`, read-only toolchain mount `/tc:ro`):

- **Summary receipt**: `E3-P1 final-runtime PASS: O0=749 O2=1075 horizons=1024/8192 root_arena=7602176 constructor_failpoints=6 promotion_failpoints=6` (`summary.tsv` SHA-256 `0a71b8c632e6650e7b399d5b4c1546637c10efc1b38cba770da52853c44db8a3`, `source-hashes.sha256` `f17c7b2313dde7b1ccb0470103e1dd7827a3844a0dd1e26c8307ef2fce86dc01`, `runtime-hashes.sha256` `39c98a09d483531f71ad749eaec9b35db1e13e8adb703e5f2bac6fa84d2c2c72`; recorded in `tests/e3_p1/final_runtime_expected.txt`).
- **Structural checks**: `python3 scripts/check-e3-p1-contract.py` (`E3-P1 STRUCTURE PASS: base=dd4f1d4b090fb7d4ace907733a0232575be99997 first71=accepted-exact total=73 public=unchanged`) and `scripts/generate-p1-roots.sh --check` PASS.
- **O0 ordinary smoke**: `E3-P1-MODES-ORDINARY-PASS checks=749` (compile 79.02s, peak RSS 3,685,400 KiB; binary SHA-256 `1e6161e161d49dd321266a9967944515eda6b73ca00c8d53207498ac8c9959cc`).
- **O2 main runtime (1,024 and 8,192 reuse horizons)**: `E3-P1-FINAL-RUNTIME-PASS checks=1075` with zero deltas (`arena_used_delta=0`, `arena_total_delta=0`, `arena_block_delta=0`, `native_live_delta=0`, `native_tombstone_delta=0`) and identical cumulative root arena total **`7602176` bytes** at both 1,024 (41,196 KiB, 0.14s) and 8,192 (42,380 KiB, 0.41s); compile 824.47s, peak RSS 4,140,840 KiB; binary SHA-256 `1859337c6a73e40c56c8b391e6130a69d1f8bd672a78a63194bd6edcf7a8b13a`. The +196,608-byte (+3 × 64 KiB block) shift from historical `7405568` reflects the 73-slot canonical P1 growth and active-record indexing on `main`.
- **O2 setup-failure profile (compile 645.83s, peak RSS 3,982,832 KiB; binary SHA-256 `15f3628e9c961d638d6c50f09060b89d0d49312868852687c48f38b6a6660a64`)**: Because `ca21861e` expanded the E3 mode record vector from 9 slots (160 bytes) to 11 slots (192 bytes, +32 bytes for intrusive active-list `next`/`prev` links), total bind graph allocation is now 1,136 bytes (previously 1,104). All six exact constructor failpoints (`0,288,576,864,896,1088`, condition 1) and all six exact checked-promotion failpoints (`0,48,240,272,560,848`, condition 2) passed with `checks=63`, `used_delta == budget`, `total_delta=0`, and `block_delta=0`; prior boundary probes also confirmed `1135` fails on the 6th allocation and `1136` succeeds without triggering the guard.
