# Private Eshkol P2/G2 terminal close and same-call coordinator contract

Status: independently reviewed private contract. The native terminal commit
and snapshot merged through
[PR #184](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/184), and
the native logical I1 clone, copy, and release merged through
[PR #189](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/189).
The pending-anchor and carrier prerequisites, constructor-bound reservation,
and compiled Eshkol same-call proof are separate gates. The accepted private
contract preserves the existing P2/G1 and generic abort-required protected
scope. Public G2, installed dispatch, and continuation require separate
acceptance.

## Existing authority and distinct private entry

`native/m3_model_extension.esk`'s `m3-call` installs its guard before publishing busy state, returns the body's actual answer, then clears the busy cell. `native/g3c4_p2g2_protected_scope_extension.esk` authenticates original record/anchor, model/generator/tokenizer/policy/call/child edges and carrier allocation identities, but admits only before-prefix and prefix-committed phases and requires abort before returning #t. The prefix wrapper also returns #t. Neither existing wrapper can be used unchanged for terminal success: native terminal success has already drained its call.

Add a separate source-private terminal extension and entry, leaving those existing macros and their tests unchanged. Its admission still requires the authentic feature-gated exact private (P,G,N)=(2,2,1), CPU-f32/V256 model, same-aggregate raw T1 registry, and idle generator. It owns one `m3-call` region for both tokens. Its new scope returns only the original independently live terminal shell, never a call, pending owner, or arbitrary body value. This is a private fixed-profile diagnostic coordinator; public profile/EOS-policy/dispatch admission requires later source review and tests.

## Original allocation anchors before prefill

Idle input preflight captures original generator/model/tokenizer/core/policy and original owned P2 input shell/entry/native handle. Allocate the protected call ledger, pending output shell and capacity-two native owner, distinct first/second raw[1] and staging[8] carriers, pending raw[2]/staging[16], distinct logical-one text[1] and logical-two text[2], and a separate terminal-anchor record plus its independently rooted anchor/list nodes before first native prefill/sampling. Do not allocate a snapshot buffer in this region; snapshot is a later detached read. `g3c4-output-reserve` already enrolls the original pending output entry keyed by its original shell. Terminal close must transition that same entry and shell, never enroll a second same-shell entry that could shadow it in `g3c4-registry-find`. Native pending reservation follows authenticated call acquire; its failure still aborts an entry call before any prefill. Capture original linked-list successors before the eventual no-failure close.

The first/second raw[1] and staging[8], pending raw[2]/staging[16], and logical text[1]/text[2] imply exact header-plus-payload extents 9/16,10/24,9/10; retain those actual allocation-time identities and lengths. A rewritten mutable slot, paired replacement, or equal-length substitute cannot redefine an original allocation. The header-aware native API does not prove backing allocation extent: the Eshkol caller must authenticate the original bytevector and actual allocated extent before every ptr conversion. All carriers and shell/control storage are distinct, with full native alias checks retained.

The terminal anchor is separate from call/prefix anchor stacks and must survive their removal and `m3-call` return. A pending terminal anchor is rooted but cannot authorize reads or publication. It records the original output shell/entry/native handle, both original text carriers and their lengths, logical branch/count/cache expectations after authentication, and its own original record identity. No final RNG is available from the accepted Eshkol carriers before commit; leave it unknown here and obtain authentic final words only from a later native snapshot, not an invented precommit expectation. It does not retain an active-call/model/generator/tokenizer ownership edge after terminal success.

### Idle owned-input prerequisite

The source-private idle admission uses the existing fixed-budget native
prefill preflight before creating a call or reserving output. The original
P2 input is an owned `[1,2]` i64 copy created through the admitted
same-aggregate T1 constructor. The generator's tokenizer is authenticated
through the baseline raw V256 registry. Preflight captures the exact current
registered generator, eval model and their native handles, tokenizer shell,
entry and core, policy identity and values, and the owned input shell, entry
and native handle. The returned lexical verifier takes the intended generator
and input again after any unpublished preparation. It rechecks the same
identities and runs native idle preflight before returning a fresh projection
of the captured handles. The later coordinator must call it while idle.

The native preflight authenticates its live idle generator, its internal
sealed model owner, the live registered input and the fixed P2/budget-two
tuple. The borrowed T1 source is copied at input construction, so the
resulting owner has no source T1 shell or tokenizer field. The native
preflight also receives no Scheme model or policy handle. The Scheme
reference checks establish drift from the captured registry state. They
supply no independent pre-construction provenance or call-bound release
authority.

The opt-in `G3C4_P2G2_TERMINAL_IDLE_INPUT_WITNESS=1` mode of
`scripts/test-g3c4-p2g2-t1-prefix-coordinator.sh` reuses the admitted native
aggregate and queues normal, repeat and sanitizer qualification. Its fixture
tests exact positive identities, same-content copies, genuine foreign
registrations, stage drift, released owners, and idle native model, RNG,
binding and cache state. Source checks pass. Aggregate execution remains
pending.

## Abort-only first-enrollment witness

The add-only `g3c4-with-p2g2-first-enrollment-probe` is a development source
macro for the exact private budget-two ownership gate and literal P2 reserve.
It reuses the admitted constructor, protected record authentication and native
reserve and abort. The development body observes the pending owner in one
`m3-call` and the probe returns only `#t` after abort. It accepts no prebuilt
bundle. The original auxiliary pair is present at the only registry insertion.
All list nodes are allocated before native acquire. The pending root and the
protected roots retain exact nodes and successors, and the complete registry
scan detects a second shell entry even if normal lookup still finds the first.

Before reserve failure propagates, authenticated abort drains the acquired call
and restores the pre-attempt Eshkol registry and root heads. Before native
acquire succeeds, the bundle is the only newly rooted allocation. The test gate
asserts earlier-owner preservation, native owner and I1 census, exact I1
active-borrow details, cache and RNG bytes, all eight allocation extents and
payloads, and same-call fixture-owned retry with a genuine foreign control.
The admitted allocation shim measures and challenges pre-acquire Eshkol
allocations. It disarms at the native call boundary so reservation and abort
cleanup have their own tests. The link guards observe external prefill and
token-frame entry points. Source call checks and the native cache, RNG and
token-frame snapshots cover the state of the shared aggregate.

`bash scripts/test-g3c4-p2g2-first-enrollment.sh /path/to/evidence` uses the
pinned normal, repeat and ASan/UBSan/LSan strict AOT recipe on Ubuntu 22.04
x86-64 with Eshkol `fe9dfd5` and Clang 21.1.8 under the shared build lock.
The source gate checks exact accepted native and installed source projection.
The admitted abort-only pending-anchor and carrier scripts remain predecessor
gates. Compiled first-enrollment evidence is pending.

The fixture holder is development-only and proves I1 retry for this
reservation. Integrating the idle owned-input prerequisite into reservation,
production call-bound I1/A2 release authority, terminal close, detached
readers, and dispatch remain later gates.

### Native call-bound I1 prerequisite

The optional native owner aggregate binds the active P2/G2 call to its
first exact pending output and that output's original IDs tensor at
reservation. A source-private begin stores the actual I1 borrow in a typed
context slot. Begin and release each admit the active context, independently
find its sole unpublished pending output, and match the original output and
tensor. An allocation failure leaves the begin available. A successful
begin consumes that opportunity for the call. Release admits and consumes
only the recorded slot, and existing abort can drain the original call after
that release. A second reservation during the same call cannot reuse the
first reservation's lease authority.

The slot is in an explicitly sized 32-byte optional suffix. Existing
context offsets and default build profiles retain their admitted layout.
Call drain clears the suffix, and the per-call output identity prevents a
stale release from affecting a later call on the same generator. The helper
adds no external symbol or Eshkol entry. The native fixture checks genuine
I1 `[2]` bytes, foreign and equal owner controls, pre-begin allocation
failure, repeated and stale operations, and unchanged cache, binding and RNG
state on held-lease abort followed by release and retry.

With both features enabled, prefix, second-frame and terminal preflight
verify the retained pending owner and original IDs independently of the
mutable pending slot. Prefix and terminal repeat the check after the final
native view is closed. The native regression holds the original lease,
substitutes a distinct zero-filled I1 `[2]`, and verifies that rejection
preserves staged and committed cache data, RNG, output, and the active call
before release and abort. It covers first-EOS and second-token terminal
branches.

`CC=clang bash tests/g3c4/test-p2-g2-call-i1-lease.sh EVIDENCE_DIRECTORY`
runs the native gate with normal, repeat and ASan/UBSan/LSan modes and
compares feature-on/off external symbols. This prerequisite covers native I1
ownership and the actual protected-abort native hook. Eshkol composition
and production A2 release authority are separate gates.

### Native call-bound A2 committed-read prerequisite

The optional native aggregate records the cache at native construction.
Only successful native P1/P2/P3 prefill or manual frame publication can
replace that identity. Idle and active admission authenticate the installed
cache before any provider operation. Call drain keeps that identity until
successful close. Reservation binds the first sole pending output to the
same call. Begin requires the original output and
cache, a live budget-two call, and an idle token frame. It retains the
actual typed A2 read borrow from the provider. Release authenticates the
same context, pending owner and cache, and ends only the retained borrow.
A failed begin leaves the slot reusable. A successful begin is one-use for
that call. Drain clears the lease state before another call can start.

The committed-read guard precedes prefill replacement, sampling, prefix
and terminal publication, finish, pending output release, and abort. A
genuine held borrow returns the provider's lease rejection before those
paths change the active call or cache. A substituted owner or cache slot
returns an identity error. Pending output release locates the first
reservation's owner independently of the mutable tuple and parent edge.
Unleased same-call replacement outputs can still be released and cannot
begin a lease. The native gate covers pre-acquire cache substitution,
committed lengths zero through three, real foreign and same-content
controls, retagged release attempts, allocation cuts, preservation without
publication, and exact release followed by abort retry. A combined run
holds the original output I1 borrow and includes P2/G1 publication.

Run the focused host gate with
`G3C4_CALL_A2_READ_WITNESS=1 CC=clang bash tests/g3c4/test-p2-g2-call-i1-lease.sh EVIDENCE_DIRECTORY`.
READY transaction views belong to a separate phase and type. This scope
rejects READY and adds no Eshkol binding or external symbol. Call-bound
staged-view release and Eshkol composition remain separate gates.

### Native call-bound A2 staged-view prerequisite

The optional `ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE` aggregate (requiring
`ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE`) adds an explicitly sized 40-byte
`p2g2_a2_staged` suffix (`output`, `cache`, `transaction`, `view`, `used`)
with `_Static_assert` layout verification across all 16 combinations of
`PREFIX_COMMIT`, `MANUAL_FRAME_BEGIN`, `CALL_I1_LEASE`, and `CALL_A2_READ`,
zero macro-off preprocessing drift, and zero new external symbols.

The aggregate records the installed cache at native construction, updates it
only on legitimate native prefill or manual frame publication, and clears it
on context/generator close. Reservation binds the first sole P2/G2 pending
output to the call; replacement outputs cannot inherit this authority.
Budget-two `token_frame_begin_last` binds the exact staged A2 transaction
pointer, and `token_frame_reset` clears it while failing closed if a staged
view remains live. Context admission rejects substituted cache or budget-two
transaction identities before any provider operation.

Source-private `et_g3c4_p2g2_a2_staged_begin` and `et_g3c4_p2g2_a2_staged_end`
admit only an active budget-two call in `ET_G3C4_TOKEN_FRAME_READY` (position
2 first frame or position 3 second frame) with matching original pending
output, cache, and staged transaction. Begin retains the actual typed
`et_a2_kv_cache_transaction_view` from `et_a2_kv_cache_transaction_view_begin_v1`
for layer 0. A failed begin (non-READY phase, wrong identity, outside active
view, or A2 allocation cut) leaves `view == NULL` and `used == 0`, keeping
the slot retryable. A successful begin is one-use for that call; call drain
clears `output`, `transaction`, and `used` and aborts if `view != NULL`.

The staged-view transition guard precedes prefill, sampling, staging, token
forward, frame abort, first/second carrier bridges, prefix and terminal
commit (including post-view recheck before the no-failure tail), prepare-end,
finish, pending output release (with registry lookup independent of mutable
tuple/parent fields), and call abort. While held, a genuine staged view
returns A2's `ET_KERNEL_ERROR_INVALID_ARGUMENT` /
`ET_KERNEL_CODE_PROVIDER_REJECTED` before mutation; tampered cache,
transaction, output, or parent edges return `ET_G3C4_INVALID_STATE` /
`ET_G3C4_CODE_IDENTITY`.

Run the focused gate with
`G3C4_CALL_A2_STAGED_WITNESS=1 CC=clang bash tests/g3c4/test-p2-g2-call-i1-lease.sh EVIDENCE_DIRECTORY`.
Verified on host Clang 22.1.8 (normal, repeat, and ASan/UBSan/LSan with
`detect_leaks=1:halt_on_error=1`): standalone staged-A2 `checks=1735`,
combined I1 + committed-A2 + staged-A2 + P2/G1 publication `checks=1829`,
16-way `_Static_assert` layout matrix, off/on symbol parity, isolated `#error`,
macro-off preprocessing (`check-g3c4-p2g2-terminal.py`,
`check-g3c4-p2g2-terminal-ids-clone.py`), A2-read (`checks=657`/`690`) and
I1 (`checks=209`/`310`) regressions, all 46 structural checkers, and 20
compiled semantic mutants. Verified in pinned container
`eshkol-checked-promotion-llvm21:20260922` (`f31d1db76958`, Ubuntu 22.04 x86-64,
`/usr/bin/clang-21` 21.1.8, `--network none --memory=6g`):
`G3C4_CALL_A2_STAGED_WITNESS=1 CC=/usr/bin/clang-21 CXX=/usr/bin/clang++-21 bash tests/g3c4/test-p2-g2-call-i1-lease.sh`
PASS (`checks=1735` standalone, `checks=1829` combined I1 + committed-A2 +
staged-A2 + P2/G1 publication, normal/repeat/ASan+UBSan+LSan, 16-way
`_Static_assert` layout matrix, off/on symbol parity, isolated `#error`).

## Constructor retirement prerequisite

The source-private retirement scope preflights an exact current constructor
head and the original eight bytevectors. It captures the head's original
immutable successor, the six work carriers, the two lexical control cells and
the fixed selected and unused text. Logical count one selects original text[1]
and count two selects original text[2]. The direct retirement leaf consumes its
preallocated phase byte once, verifies the constructor is still the head, and
zeros the six work carriers and unused text before tombstoning the bundle and
restoring its exact successor. Selected identity and bytes survive.
The existing checker and abort retirement retain their original behavior.

The scope installs its guard before the caller can cross the synthetic
boundary. A normal return without activation expires the ticket. A recoverable
exception before activation expires it and re-raises the same object.
Repeated, expired or stale activation and ordinary exceptions after
activation fail-stop through `_Exit(134)`. The eventual coordinator must keep
the ticket internal and use its own fixed zero-return branch.

The three tagged writes compile through the checked region barrier. The
liveness flag and tombstone symbol are fixed before activation. The successor
already lives as long as the exact destination root cell because it is the
cdr of that cell's current head. In Eshkol `fe9dfd5`,
`region_evacuate_batch` uses its no-promotion tagged copy path for these
values. The emitted IR retains polymorphic tensor/error blocks for invalid
operands generated by checked primitives. For authentic preflighted operands,
the tail uses fixed indexed loads, literal byte stores and the three
non-promoting tagged writes. Runtime emergency errors bypass Scheme guards.

`bash scripts/test-g3c4-p2g2-terminal-carrier-retirement.sh /path/to/evidence`
queues the pinned strict-AOT normal, repeat and ASan/UBSan/LSan poisoned gate.
It checks the emitted static leaf, wraps the reachable allocation interfaces and
counts its three tagged writes. The fixture covers both original selected
texts, empty and nonempty successors, authentic predecessor states, rejection
and unchanged bytes before activation, and the four fail-stop cases. A small
pinned harness with aggregate dependencies stubbed passes 339 poisoned checks
and the four fail-stop exits. Full aggregate qualification and real native
terminal commit remain pending.

## Actual same-region sampling, decode, and rollback

Reserve the sole pending output before first sampling. Use the EOS-capable authentic first carrier on the original P2 input. Authenticate the complete LE i64 ID, then perform genuine same-registry T1 decode into the original first raw carrier; reauthenticate every original identity/edge and payload after each recoverable step. Do not provide logits, sampled IDs, RNG words, or cache candidates from Eshkol.

If the actual first ID equals authenticated policy EOS, take the native first-EOS terminal route and make no prefix commit or second draw. Otherwise perform the accepted non-EOS prefix commit, record the committed-prefix phase, use the original pending owner and retained native logits for the authentic second carrier, and decode that actual ID into the distinct original second raw carrier. Second EOS is emitted and consumes no extra draw. Original input checks for the second path must recognize the accepted post-prefix phase; the old before-prefix-only helper must not be silently called as if it admitted that state.

Before terminal commit, finish all fallible validation, T1 work, full original-anchor/registry/owner/model/policy/core/carrier/lease reauthentication, logical branch/cache expectations available before commit (no final-RNG readback), and bounded copying into unreachable preallocated logical-one/two text. The selected logical text must exactly match authentic T1 bytes; unused text remains unpublished. The native commit performs its own final A2 candidate/full-KV/transaction witness validation and derives logical count. Pass (first raw header,9,NULL,0) for first EOS or two distinct (header,9) carriers for G2.

Any nonzero native pre-tail result is recoverable while the original call remains live. Authenticated abort preserves entry cache if prefill failed, P2/cache2/mask1100 and original RNG after prefill but before prefix commit, or P3/cache3/mask1110 and advanced first RNG after prefix commit. No partial output publishes. After successful authenticated abort, scrub original carriers and pending text, tombstone the original pending output entry and separate pending terminal-anchor record, and restore/remove their captured pending anchor/list nodes without affecting earlier owners. A call-entry failure before native acquire likewise removes its own pending anchor and unpublished allocations. Cleanup must not leave a rooted pending terminal anchor advertising a dead output. Held genuine I1/A2 leases reject abort without mutation: while that call remains live, preserve its pending anchor/record for release and retry in-region; remove them only after abort succeeds. Escaping cleanup with forged owner/ledger/anchor is fail-stop. Do not claim rollback by resetting cache length or reconstructing a foreign cache.

## Zero return is the irreversible boundary

Native terminal zero return means output published, candidate K/V and RNG committed, and native call drained. Before that call, authenticate and capture all exact objects, vector sizes, list successors and fixed tail operands. Install a preallocated lexical terminal-success barrier and exception guard before native invocation. The zero branch first sets that barrier through a preflighted nonallocating write; from then on an impossible exception exits134 and must never call native abort/finish, wrap it as a recoverable error, or return a partial shell.

The tail uses only bounded writes to those captured objects: choose the proven logical count 1 or2 and text[1] or[2], transition the already-enrolled original pending output entry/shell to the distinct terminal-output kind/live state and mark its separate preallocated anchor live, remove child/model/generator active-call edges, tombstone the original call, scrub unused carriers/text, and restore original call/prefix stack successors. No allocation, user/test callback, decode, registry search, native readback, recoverable validator or P2/G1 publication helper follows native zero return. The single top-level coordinator returns the original terminal shell; it must not expose an extensible body that can execute arbitrary code after commit. `m3-call`'s existing final busy-cell clear and answer return are part of the audited tail. Native output already has no parent; the independently rooted terminal anchor remains authoritative after call anchors disappear.

The new Eshkol terminal kind is distinct from legacy P2/G1 output/result kinds, so old output validators/public adapters cannot reinterpret its shell. Release authenticates the exact registered terminal entry and original surviving anchor; same-owner dead release is idempotent. Native output-release rejects a held genuine I1 lease recoverably before mutation; successful release then scrubs only original terminal text/carriers and tombstones that output. Clone owners are independent and remain valid.

## Detached access and full proof gate

Only after the terminal region closes may a separate private `m3-call` allocate/validate an original snapshot destination, call the accepted 72-byte native snapshot, and authenticate ID0/ID1, logical count, cache length3/4 and four RNG words. Match IDs/count/cache with original retained text/branch facts; final RNG is first learned from this authenticated native snapshot and proved against independent Philox references in the gate. Do not claim comparison with an unavailable precommit RNG fact. If a private cached snapshot is retained, publish it only after all original-buffer/source/anchor reauthentication and result checks succeed; snapshot failure must not partially fill it. Snapshot errors leave the original destination/source usable. A later private adapter uses the accepted logical I1 clone/copy/release ABI and separate original allocation anchors to publish a genuine detached [1] or[2] owner; a bytevector alone is not a substitute. Do not cast the opaque clone to a public I1 handle. Additional public tensor/scalar accessors or public G2 facade require their own approved prerequisite contracts; scalar P2/G1 constructors still reject length2/cache4.

Compile the actual same-aggregate Eshkol coordinator normal/repeat/ASan+UBSan+LSan with independent G3-S/Philox and full-prefix P3/T4 references. Cover both prompts, greedy/categorical, first EOS, second EOS/non-EOS, singleton/carry/final/exhausted draws, full selected-ID/T1 equality, exact G1 unused-slot exclusion, snapshots, detached I1 shape/parity, source release before clone read, repeated releases, and original model parameter/gradient/binding invariance. Compile feature-off and unchanged P2/G1/nonterminal predecessors. Exercise every allocation/decode/native preflight cut, original/equal-length/paired substitutions, owner/core/ledger drift, genuine held leases and repair/retry, P2/P3 full rollback, and fail-stop at post-native-success fault cuts. Source and emitted-code checks must show no allocation or recoverable callback crosses the successful native boundary. Seal exact source/compiler/runner/runtime/image and private/public symbol closures. Accepted native-only terminal/clone gates cannot stand in for this Eshkol proof.

## Private Eshkol terminal close coordinator implementation

`native/g3c4_p2g2_terminal_close_extension.esk` adds the source-private P2/G2
same-call terminal close coordinator on top of the admitted idle owned-input,
carrier-constructor, carrier-retirement, protected-scope, and native I1/A2
lease prerequisites with zero modifications to `src/eshkol_transformer/g3c4_model_owner.c`
or any public/installed facade:

- **Single top-level coordinator** (`g3c4-p2g2-terminal-close-internal generator input`)
  owns one `m3-call` region for both tokens, exposes no extensible post-commit
  body, and returns only the original live terminal shell.
- **Pre-boundary allocation & idle admission**: calls the idle owned-input
  preflight verifier while idle, allocates all eight carriers via
  `g3c4-p2g2-terminal-carriers-create`, preallocates the protected call/output
  records, independent `terminal-anchor` (`g3c4-p2g2-terminal-anchors`) and
  lexical shadow proof (`terminal-anchor-proofs`), list nodes, `committed-barrier`,
  and 25-slot `tail-capture` before `g3c4-native-call-acquire`.
- **EOS-capable first frame, conditional prefix + second frame, and rollback**:
  routes first-token EOS directly to `et_g3c4_private_p2g2_terminal_commit_v1`
  with `(first-raw, 9, NULL, 0)` (logical count 1, cache length 3) and non-EOS
  through `et_g3c4_private_p2g2_prefix_commit_v1`, `'prefix-committed` phase
  reauthentication, `et_g3c4_private_p2g2_second_frame_carrier_v1`, and
  `(first-raw, 9, second-raw, 9)` (logical count 2, cache length 4; second EOS
  emitted with no extra draw). Recoverable failures before native zero return
  expire any unactivated retirement ticket and roll back via
  `g3c4-p2g2-protected-abort!`, preserving P2/P3 cache and RNG state, scrubbing
  and retiring carriers, and restoring exact pre-attempt roots without affecting
  earlier owners.
- **Irreversible zero-return boundary**: sets `committed-barrier` (`0 -> 1`) as
  the first write on native zero return and invokes
  `g3c4-p2g2-terminal-close-commit-tail!`, which transitions `committed-barrier`
  (`1 -> 2`), invokes the direct carrier retirement leaf, transitions
  the already-enrolled output entry in place to distinct kind
  `'p2g2-terminal-output` / `'live`, transitions the surviving terminal anchor
  in place to `'live` with its active-call edge cleared, tombstones the call,
  and restores protected call/anchor stack successors with zero allocations,
  callbacks, decodes, searches, or native calls. Impossible post-barrier faults
  fail-stop via `_Exit(134)`.
- **Surviving release and separate-region snapshot**:
  `g3c4-p2g2-terminal-output-release-internal!` authenticates the live entry,
  surviving anchor, and lexical proof, rejects held genuine I1 borrows
  recoverably before mutation, scrubs only the selected terminal text on native
  release success, and is idempotent on dead `'p2g2-terminal-output` entries.
  `g3c4-p2g2-terminal-output-snapshot-internal` runs in its own separate
  `m3-call`, calls `et_g3c4_private_p2g2_terminal_snapshot_v1` into an original
  64-byte buffer (72-byte extent), matches IDs/count/cache against the
  surviving anchor, learns final Philox RNG words solely from the native
  snapshot, and scrubs temporary bytes on both success and failure.

### Verification commands and status

- Host-runnable native + static gate:
  `G3C4_TERMINAL_CLOSE_HOST_ONLY=1 CC=clang bash scripts/test-g3c4-p2g2-terminal-close.sh EVIDENCE_DIRECTORY`
- Native C11 combined lease + terminal close gate:
  `G3C4_TERMINAL_CLOSE_WITNESS=1 CC=clang bash tests/g3c4/test-p2-g2-call-i1-lease.sh EVIDENCE_DIRECTORY`
- Full pinned strict-AOT gate (Ubuntu 22.04 x86-64, Eshkol `fe9dfd5`, Clang 21.1.8):
  `bash scripts/test-g3c4-p2g2-terminal-close.sh EVIDENCE_DIRECTORY`

Verified on host Clang 22.1.8:
- `scripts/check-g3c4-p2g2-terminal-close.py --cc clang`: S-expression,
  lexical-scope, extern ABI (`externs=5`), arity, commit-tail whitelist,
  10-mutant contract checks, private confinement, and macro-off preprocessing
  (`check-g3c4-p2g2-terminal.py`, `check-g3c4-p2g2-terminal-ids-clone.py`) PASS.
- `G3C4_TERMINAL_CLOSE_WITNESS=1` (`tests/g3c4/test_p2_g2_terminal_close_native.c`):
  normal, repeat, and ASan/UBSan/LSan (`detect_leaks=1:halt_on_error=1`)
  `checks=3199`, off/on symbol parity (0 extra symbols with all three lease
  macros combined), and isolated `#error` PASS.
- Native bridge `tests/g3c4/p2_g2_terminal_close_native.c` C11 `-Wall -Wextra -Werror -Wpedantic`
  compilation PASS.
- Predecessor native lease gates (`I1` `209`/`310`, `A2_READ` `657`/`690`,
  `A2_STAGED` `1735`/`1829` + 16-way layout matrix), `make test-python-isolation`,
  49 structural checkers, `test_p2_g2_first_enrollment`,
  `test_p2_g2_terminal_idle_input`, `test_handler_order`, `bash -n`, and 20
  compiled semantic mutants PASS.
- **Verified in pinned strict-AOT container** (`eshkol-checked-promotion-llvm21:20260922`,
  `f31d1db76958`, Ubuntu 22.04 x86-64, LLVM/Clang 21.1.8, Eshkol `fe9dfd52`
  `eshkol-run` sha256 `55a552fbf25a...`, `--network none --memory=6g`):
  `bash scripts/test-g3c4-p2g2-terminal-close.sh` (full AOT mode, no
  `HOST_ONLY`) PASS — `static: externs=5 mutants=10`, Q0 isolation (5/5),
  native gate `checks=3199`, AOT feature-off `checks=6`, AOT terminal close
  `checks=111` (normal, repeat, and ASan/UBSan/LSan with `ESHKOL_ARENA_POISON=1`,
  plus all 6 intentional fail-stop exits `134` for `tail-unarmed`,
  `tail-stale-head`, and `escaped-tamper` across normal and sanitize). Test-only
  bridge `tests/g3c4/p2_g2_terminal_close_native.c` was updated to resolve
  borrowed outputs via `et_g3c4_transport_registry` when inspecting state or
  ending a held I1 borrow (zero drift in `src/eshkol_transformer/g3c4_model_owner.c`).

## Private detached Eshkol logical I1 clone and reader adapter

`native/g3c4_p2g2_terminal_i1_clone_extension.esk` adds the source-private
detached logical I1 clone and reader adapter over surviving
`'p2g2-terminal-output` shells, loaded after
`native/g3c4_p2g2_terminal_close_extension.esk`, with zero modifications to
`src/eshkol_transformer/g3c4_model_owner.c`,
`src/eshkol_transformer/g3c4_context_internal.h`, or any public/installed
facade:

- **Distinct detached owner and lexical proof**: enrolls a distinct private
  `'p2g2-terminal-ids` registry entry (`shell`, native kind-9 clone pointer,
  exact logical count `1` or `2`, no parent/generator/model/tokenizer edges),
  an observable anchor in `g3c4-p2g2-terminal-ids-anchors`, and an unforgeable
  lexical shadow proof in `clone-proofs`. Rejects equal-length/paired
  substitutions, wrong-kind shells (`'p2g2-terminal-output`, `'input`, `'ids`),
  foreign shells, and forged `'dead` flips.
- **Sibling snapshot + original readback allocation anchor**:
  `g3c4-p2g2-terminal-output-ids-clone-internal` authenticates the live
  `'p2g2-terminal-output` via `g3c4-p2g2-terminal-output-snapshot-internal` in
  a sibling scope before entering its own `m3-call`, preallocates the pending
  clone record/anchor/proof/ledger and an original 8-byte (16-byte extent) or
  16-byte (24-byte extent) readback bytevector bound to an immutable lexical
  verifier (`allocate-readback-carrier`), calls
  `et_g3c4_private_p2g2_terminal_ids_clone_v1`, reauthenticates the original
  bytevector identity and allocated extent before and after
  `et_g3c4_private_p2g2_terminal_ids_clone_copy_v1`, checks logical ID parity
  against both the 72-byte native snapshot and surviving T1 raw text (strictly
  excluding the unused second slot for first-EOS count 1), scrubs temporary
  bytes on both success and failure, and publishes `(list shell)`. Any
  prepublication failure releases the exact created native clone (fail-stopping
  with `_Exit(134)` on impossible release failure), tombstones pending records,
  and restores exact pre-attempt registry/anchor/proof heads.
- **Independent detached read and idempotent release**:
  `g3c4-p2g2-terminal-ids-clone-read-internal` authenticates the live
  `'p2g2-terminal-ids` owner, copies exact logical IDs through a fresh
  lexically anchored 16/24-byte readback bytevector, scrubs temporary bytes,
  and returns `#(count (count) #(id0 ...))` (`[1]` for count 1, `[2]` for
  count 2) even after `g3c4-p2g2-terminal-output-release-internal!` has
  released the source terminal output.
  `g3c4-p2g2-terminal-ids-clone-release-internal!` rejects held genuine native
  I1 borrows recoverably before any Eshkol mutation, tombstones the entry,
  anchor, and lexical proof on native release success, and is idempotent on
  genuinely dead `'p2g2-terminal-ids` entries. Detached clones do not hold a
  borrow on the source terminal output and never block source release; the
  opaque kind-9 handle is never cast to a public I1 tensor handle.

### Detached I1 clone verification commands and status

- Host-runnable native + static gate:
  `HOST_ONLY=1 CC=clang bash scripts/test-g3c4-p2g2-terminal-i1-clone.sh EVIDENCE_DIRECTORY`
  (also accepts `G3C4_TERMINAL_I1_CLONE_HOST_ONLY=1`).
- Full pinned strict-AOT gate (Ubuntu 22.04 x86-64, Eshkol `fe9dfd5`, Clang 21.1.8):
  `bash scripts/test-g3c4-p2g2-terminal-i1-clone.sh EVIDENCE_DIRECTORY`

Verified on host Clang 22.1.8:
- `scripts/check-g3c4-p2g2-terminal-i1-clone.py --cc clang`: source closure
  (208 files), S-expression AST, extern ABI (`externs=4`), call arities,
  sibling `m3-call` ordering, 12-mutant contract checks, private confinement,
  and macro-off preprocessing (`check-g3c4-p2g2-terminal.py`,
  `check-g3c4-p2g2-terminal-ids-clone.py`) PASS.
- Native C11 combined lease + detached I1 clone adapter gate
  (`tests/g3c4/test_p2_g2_terminal_i1_clone_native.c`): normal `-O2`, repeat,
  and ASan/UBSan/LSan (`detect_leaks=1:halt_on_error=1`) `checks=2884` PASS.
- Native C11 logical I1 clone predecessor gate
  (`tests/g3c4/test_p2_g2_terminal_ids_clone.c`): normal `-O2`, repeat, and
  ASan/UBSan/LSan `checks=398` PASS.
- Exact 3-symbol diff for `ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE` over
  terminal-only (`0` extra symbols with all three call-lease macros combined),
  isolated `#error`, and C11 `-Wall -Wextra -Werror -Wpedantic` compilation of
  `tests/g3c4/p2_g2_terminal_i1_clone_native.c` PASS.
- Regressions: `G3C4_TERMINAL_CLOSE_HOST_ONLY=1 CC=clang bash scripts/test-g3c4-p2g2-terminal-close.sh`
  (`checks=3199`), 50 standalone `scripts/check-g3c4-*.py` structural and
  macro-off checkers,
  `tests/g3c4/test_mutations.py --cc clang --k1 native/kernel_abi.c`
  (20 compiled semantic mutants),
  `make test-python-isolation`, `test_p2_g2_terminal_idle_input`,
  `test_p2_g2_first_enrollment`, `test_handler_order`, and `bash -n` PASS.
- **Verified in pinned strict-AOT container** (`eshkol-checked-promotion-llvm21:20260922`,
  `f31d1db76958`, Ubuntu 22.04 x86-64, LLVM/Clang 21.1.8, Eshkol `fe9dfd52`
  `eshkol-run` sha256 `55a552fbf25a...`, `--network none --memory=6g`):
  `bash scripts/test-g3c4-p2g2-terminal-i1-clone.sh` (full AOT mode, no
  `HOST_ONLY`) PASS — `static: externs=4 mutants=12`, Q0 isolation (5/5),
  native `checks=2884` & `398` (exact 3-symbol diff, 0 extra lease symbols),
  AOT feature-off `checks=5`, AOT detached I1 clone `checks=115` (normal,
  repeat, and ASan/UBSan/LSan with `ESHKOL_ARENA_POISON=1`).

## Opt-in P2/G2 multi-token (1..2 + EOS) generation result facade

`native/g3c4_p2g2_facade_extension.esk` adds the opt-in, feature-guarded P2/G2
multi-token (`1..2` token + EOS) generation result facade on top of
`native/g3c4_p2g2_terminal_i1_clone_extension.esk`, with zero modifications to
`src/eshkol_transformer/g3c4_model_owner.c`,
`src/eshkol_transformer/g3c4_context_internal.h`, or any installed G1/CLI3
generation facade (`cli3_generate_*`, `g3g_*`,
`g3c4_public_generation_dispatch_extension.esk`,
`g3c4_public_output_adapter_extension.esk`):

- **Opt-in profile and zero G1/CLI3 drift**: gated by
  `(and (vector-ref g3c4-p2g2-ownership-gate 0) (g3c4-call-tuple? 2 2))`,
  admits only `:profile 'diagnostic-c4-p2g2` with exact `:max-new-tokens 2`,
  `:eos` in `#f | 0..255`, greedy/categorical policy, and `:seed` or live
  registered `:rng`. Rejects feature-off generation/accessor calls with
  `invalid-argument` while preserving explicit release of already-published
  owners. Every raised error crosses `g3c4-p2g2-facade-boundary` with exact E1
  category, facade operation symbol, bounded details, and `cause #f`.
- **Single-call sibling composition with strict terminal output release**:
  `g3c4-p2g2-facade-generate!` preflights idle generator/input kinds, exact
  budget-2 policy, eval model, raw V256 tokenizer, and native idle preflight
  before mutating cache or RNG, then composes in strictly non-nested sibling
  `m3-call` scopes:
  1. `g3c4-p2g2-terminal-close-internal`,
  2. `g3c4-p2g2-terminal-output-snapshot-internal` (authenticating branch vs
     policy EOS -> `'eos` or `'max-new-tokens`),
  3. `g3c4-p2g2-terminal-output-ids-clone-internal` +
     `g3c4-p2g2-terminal-ids-clone-read-internal`,
  4. canonical T1 raw-byte decode (`t1-private-tokenizer-decode-staging`),
     checked byte-for-byte against surviving terminal bytes,
  5. strict `g3c4-p2g2-terminal-output-release-internal!` **before** publishing
     the detached `'p2g2-facade-result` owner (paired with lexical shadow proof
     `facade-proofs` and observable `g3c4-p2g2-facade-results`).
  Any pre-publication failure scrubs temporary buffers, releases any owned
  detached clone and private terminal output (fail-stopping with `_Exit(134)` on
  impossible cleanup failure), and leaves zero live `'p2g2-terminal-output`
  shells.
- **Detached G2/EOS result surface and lifecycle**:
  - `g3c4-p2g2-facade-generator-create` / `g3c4-p2g2-facade-generator-close!`
  - `g3c4-p2g2-facade-input-create` / `g3c4-p2g2-facade-tensor-release!`
  - `g3c4-p2g2-facade-generate!` (1-token first-EOS: count `1`, `'eos`, cache
    `3`; 2-token second-EOS: count `2`, `'eos`, cache `4`; 2-token non-EOS:
    count `2`, `'max-new-tokens`, cache `4`)
  - `g3c4-p2g2-facade-result-token-count` (`1` or `2`),
    `g3c4-p2g2-facade-result-stop-reason` (`'eos` or `'max-new-tokens`),
    `g3c4-p2g2-facade-result-ids-handle` (`(list clone-shell)`),
    `g3c4-p2g2-facade-result-ids` (`#(count (1 count) #(id0 ...))` live readback
    from the detached I1 clone with batched `[1, count]` shape),
    `g3c4-p2g2-facade-result-text` (`(list fresh-bytevector)` matching canonical
    T1 decode),
    `g3c4-p2g2-facade-result-cache-length` (`3` or `4`),
    `g3c4-p2g2-facade-result-rng` (fresh detached 5-slot Philox snapshot), and
    `g3c4-p2g2-facade-result-release!` (releases detached I1 clone first so held
    genuine I1 borrows reject recoverably before Eshkol mutation, scrubs text,
    tombstones entry/record/proof, and is idempotent on genuinely dead results
    while rejecting forged `'dead` flips).

### P2/G2 facade verification commands and status

- Host-runnable native + static gate:
  `HOST_ONLY=1 CC=clang bash scripts/test-g3c4-p2g2-facade.sh EVIDENCE_DIRECTORY`
  (also accepts `G3C4_P2G2_FACADE_HOST_ONLY=1`).
- Full pinned strict-AOT gate (Ubuntu 22.04 x86-64, Eshkol `fe9dfd52`, Clang 21.1.8):
  `bash scripts/test-g3c4-p2g2-facade.sh EVIDENCE_DIRECTORY`

Verified on host Clang 22.1.8:
- `scripts/check-g3c4-p2g2-facade.py --cc clang`: source closure (216 files),
  S-expression AST, extern ABI (`externs=1`, `_Exit` only), call arities,
  zero nested `m3-call`, strict preflight/close/snapshot/clone/read/decode/
  terminal-release/publish ordering, 14-mutant contract checks, opt-in
  confinement, and macro-off preprocessing (`check-g3c4-p2g2-terminal.py`,
  `check-g3c4-p2g2-terminal-ids-clone.py`) PASS.
- Native C11 combined lease + facade composition gate
  (`tests/g3c4/test_p2_g2_facade_native.c`): normal `-O2`, repeat, and
  ASan/UBSan/LSan (`detect_leaks=1:halt_on_error=1`) `checks=2037`, zero extra
  native symbols in `g3c4_model_owner.c`, and C11 `-Wall -Wextra -Werror -Wpedantic`
  compilation of `tests/g3c4/p2_g2_facade_native.c` PASS.
- Deep `.esk` static audit across `native/g3c4_p2g2_facade_extension.esk`,
  `tests/g3c4/p2_g2_facade_test.esk`, and
  `tests/g3c4/p2_g2_facade_feature_off_test.esk`: 34 loaded files, 934 defined
  symbols, 11 checked externs, 0 unknown heads, 0 invalid E1 categories PASS.
- Regressions: `HOST_ONLY=1 CC=clang bash scripts/test-g3c4-p2g2-terminal-i1-clone.sh`
  (`checks=2884`/`398`), `G3C4_TERMINAL_CLOSE_HOST_ONLY=1 CC=clang bash scripts/test-g3c4-p2g2-terminal-close.sh`
  (`checks=3199`), 51 standalone `scripts/check-g3c4-*.py` structural/macro-off
  checkers, `tests/g3c4/test_mutations.py --cc clang --k1 native/kernel_abi.c`
  (20 compiled semantic mutants), `make test-python-isolation`,
  `test_p2_g2_terminal_idle_input`, `test_p2_g2_first_enrollment`,
  `test_handler_order`, and `bash -n` PASS.
- **Verified in pinned strict-AOT container** (`eshkol-checked-promotion-llvm21:20260922`,
  `f31d1db76958`, Ubuntu 22.04 x86-64, LLVM/Clang 21.1.8, Eshkol `fe9dfd52`
  `eshkol-run` sha256 `55a552fbf25a...`, `--network none --memory=6g`):
  `bash scripts/test-g3c4-p2g2-facade.sh` (full AOT mode, no `HOST_ONLY`) PASS
  — `static: externs=1 mutants=14`, Q0 isolation (5/5), native `checks=2037`
  (zero extra native symbols in `g3c4_model_owner.c`), AOT feature-off
  `checks=7`, AOT facade `checks=109` (normal, repeat, and ASan/UBSan/LSan with
  `ESHKOL_ARENA_POISON=1`). Installed `transformer.generation` / CLI3 dispatch
  admission remains a separate later package gate.

## Opt-in P2/G2 C1 save/reload and trained-weight multi-token/EOS witness

`tests/g3c4/p2_g2_save_reload_test.esk` and
`scripts/test-g3c4-p2g2-save-reload.sh` provide an opt-in end-to-end
checkpoint persistence and trained-weight multi-token (`1..2` + EOS)
generation parity witness for `diagnostic-c4` (`P2/G2`) with zero
modifications to `src/eshkol_transformer/g3c4_model_owner.c`,
`native/g3g_*`, `native/cli3_*`, or any installed P1/G1/CLI3 manifest:

- **Accepted contracts only**: composes `SHARED-R2` I2 1.1 `storage.copy`
  (`[4,4]`, `[4,8]`, `[8,4]`, `[256,4]`, `[4]`), P1 `module-state-dict` /
  `module-load-state-dict!` / `state-dict-release!`, C1 atomic checksummed
  persistence (`c1-checkpoint-save-state-internal!`,
  `c1-checkpoint-load-state-internal`, `c1-checkpoint-load-module-internal!`,
  `c1-checkpoint-inspect-internal`, `i2-checkpoint-codec-internal`), and
  `native/g3c4_p2g2_facade_extension.esk`.
- **Topology, initial & trained-weight persistence**: verifies all 15
  canonical logical paths, 14 unique tensors, 4,768 unique bytes, and the
  `head/weight`–`token_embedding/weight` tie; verifies both initial seeded
  weights (`seed 11`) and deterministically perturbed finite f32 trained
  weights applied to `head/weight` (tied `token_embedding/weight`) and
  `position_embedding/weight` via `module-load-state-dict!`; confirms the
  12 untouched tensors stay bit-identical while trained generation diverges
  from initial `seed 11` and from `seed 29` / `seed 43`; verifies saved C1
  files are non-empty, SHA-256 checksummed, mode `0600` (non-executable), and
  leave zero `.et-c1-*.tmp` temp files.
- **In-process and fresh-process 6-branch parity**: proves bit-exact parity
  between pre-save trained `seed 11` and reloaded `seed 43` (in-process) and
  reloaded `seed 29` (completely separate OS process `save-process` ->
  `reload-process`) across all six P2/G2 branches — 1-token first-EOS
  (`count=1`, `'eos`, `cache=3`), 2-token second-EOS (`count=2`, `'eos`,
  `cache=4`), and 2-token non-EOS (`count=2`, `'max-new-tokens`, `cache=4`)
  in both `greedy` (`0` draws) and `categorical` (`+1` / `+2` draws) modes,
  matching exact IDs (`73,149`), canonical T1 decoded bytes, and all 4 Philox
  RNG words, with handle identities preserved and zero leaked terminal
  outputs, detached I1 clones, or I2 owned clones.
- **Failure-atomicity negative suite**: verifies typed E1 rejection before
  any destination mutation (preserving destination bytes, handle identities,
  I2 owned-clone baseline, and subsequent greedy/categorical P2/G2
  generation) for:
  - payload bit-flip (`'corrupt-data`),
  - header magic bit-flip (`'corrupt-data`),
  - tie-metadata byte bit-flip (`'corrupt-data`),
  - validly re-signed M3/C2 wrong-shape `position_embedding/weight` `[2,4]`
    checkpoint (`'shape-mismatch`),
  - validly re-signed missing-parameter 14-entry checkpoint (`'shape-mismatch`),
  - validly re-signed stripped-tie `alias-count=0` checkpoint (`'shape-mismatch`),
  - validly re-signed conflicting tied-payload checkpoint (`'corrupt-data`),
  - missing file path (`'io`), empty and non-string paths (`'invalid-argument`),
  - save to missing parent directory and `overwrite?=#f` on existing file
    (`'io`, `published?=#f`, existing file untouched, zero partial files).

### P2/G2 save/reload verification commands and status

- Host-runnable static + isolation gate:
  `HOST_ONLY=1 CC=clang bash scripts/test-g3c4-p2g2-save-reload.sh EVIDENCE_DIRECTORY`
  (also accepts `G3C4_P2G2_SAVE_RELOAD_HOST_ONLY=1`).
- Full pinned strict-AOT gate (Ubuntu 22.04 x86-64, Eshkol `fe9dfd52`, Clang 21.1.8):
  `bash scripts/test-g3c4-p2g2-save-reload.sh EVIDENCE_DIRECTORY`

Verified:
- **Pinned strict-AOT container** (`eshkol-checked-promotion-llvm21:20260922`,
  `f31d1db76958`, Ubuntu 22.04 x86-64, LLVM/Clang 21.1.8, Eshkol `fe9dfd52`
  `eshkol-run` sha256 `55a552fbf25a...`, `--network none --memory=6g`):
  `bash scripts/test-g3c4-p2g2-save-reload.sh` (full AOT mode, no
  `HOST_ONLY`) PASS — `static: externs=6 mutants=8`, Q0 isolation (5/5),
  C11 `-Wall -Wextra -Werror -Wpedantic` bridge check, AOT `in-process`
  `checks=207`, and AOT fresh-process (`save-process` vs `reload-process`)
  6-case byte-identical parity (`cases=6`, `0600` non-executable checkpoints,
  zero leftover temp files) across normal `-O2`, repeat `-O2`, and
  ASan/UBSan/LSan (`detect_leaks=1:halt_on_error=1`) with
  `ESHKOL_ARENA_POISON=1`.
- **Host regressions**: `make test-python-isolation` (5/5),
  `make test-ci-topology` (23 shared suites, 38 commands),
  `bash -n scripts/test-g3c4-p2g2-save-reload.sh`,
  `scripts/check-g3c4-p2g2-save-reload.py --cc clang` (`externs=6 mutants=8`),
  `scripts/check-g3c4-p2g2-facade.py --cc clang` (`externs=1 mutants=14`),
  `scripts/check-g3c4-p2g2-terminal-i1-clone.py --cc clang` (`externs=4 mutants=12`),
  `scripts/check-g3c4-p2g2-terminal-close.py --cc clang` (`externs=5 mutants=10`),
  `scripts/check-g3c4-p2g2-terminal-carrier-retirement.py`,
  `tests.g3c4.test_p2_g2_terminal_idle_input` (3/3), and
  `HOST_ONLY=1 CC=clang bash scripts/test-g3c4-p2g2-facade.sh` (`checks=2037`)
  PASS.
