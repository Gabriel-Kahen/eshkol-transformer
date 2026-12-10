# Source-private CPU4 training lease

This forwards the [reviewed CPU4 typed lease contract](CPU4_TYPED_LEASE_CONTRACT.md)
and the bounded native implementation from `063bc4c9` onto the current C4
generation owner. It is an opt-in, source-private prerequisite for the
shared-model CPU-v1 workflow.

The installed trainer's step composer uses context two. The installed
`transformer.generation_p2g2` package uses a separate C4 owner, and its
checkpoint path loads C1 module weights. The installed trainer's C2 state
cannot enter that route as a C4 model. The C1 fixture's perturbed weights
exercise persistence and generation fidelity without trainer updates.

`ET_CPU4_TRAINING_PRIVATE` adds a registered control-only training lease to the
canonical C4 owner. It borrows the existing fourteen parameters/identities;
it creates no second parameter set or P1 model and never uses `owner->active`
as a training-pointer cast. Canonical C4 Scheme slot7 remains unchanged.

A whole training lease excludes every live native generation context,
including idle contexts. The common native publication tail counts one
context once; failure/repeated close cannot decrement it, and overflow rejects
before publication. Training admission requires sealed exact membership,
all fourteen bound identities, canonical shapes, idle storage and zero contexts. New raw,
seeded and RNG-based contexts reject until training releases the lease.

The nine private v1 methods in `g3c4_model_owner_internal.h` implement the
reviewed IDLE/READ/WRITE/RELEASE_PREPARED/DEAD lifecycle. Read-phase native child
hooks register exact child identity/kind/current ordinal, excluding duplicate,
stale and foreign resource registrations. All children must be released before
phase leave or lease release. Release preflights canonical value and gradient
storage, supports cancellation/retry, and commits by assignments without
destroying C4 parameters. Inert control/child records remain rooted to reject
address reuse. The C4 terminal and copy-out carrier checks reject overlap
with both live and retired lease/child allocations before using the span.
Measure this retained control storage separately at integration.

The native-only `et_g3c4_training_span_disjoint_internal(lease, span, bytes)`
authenticates the current lease and its canonical roster before checking a
nonempty, representable half-open byte span. Malformed spans and overlap with
any registered owner, lease or child control return C4 `INVALID_ARGUMENT/ALIAS`.
The query observes live and retained controls without reading the caller's
span or changing lease state. The transport caller must separately query
I2's existing `et_f32_tensor_private_owned_span_overlap_v1` and reject every
nonzero result. The caller supplies readable or writable storage as required
by its operation. This C4 query does not establish that property.

The native transport is responsible for authenticating its own child registry
before these native-only hooks. This leaf does not yet implement CPU4
workspace/input/graph transport, P1 trainer enrollment, config/seed sideledger,
O2 updates, checkpoint restoration, evaluation or generation from trained
weights. Those callers must enforce the READ gradient-only/WRITE value-update
contract and release their real children/pins before leaving a phase.

Run `scripts/test-cpu4-training-lease.sh FRESH_EVIDENCE_DIR` in the supported
locked environment. It checks feature-off object identity against main
`6e27fae7` in owner, raw context, generator and installed P2/G2 flag profiles.
It compiles the P2/G2 owner with the lease enabled and runs normal/repeat and
leak-enabled ASan/UBSan lifecycle witnesses in the minimal generator profile
and the terminal I1 clone fixture with the lease enabled. Native tests
cover idle/active generator exclusion, context/ordinal overflow, allocation
failures, foreign/mixed rosters, phase/child mismatches, borrowed value/gradient
release rejection with retry, cancellation, idempotent commit and exact
preservation of all fourteen parameter/gradient bytes and identities. The
forward-port adds controls for a missing bound identity and for releasing one
of two live contexts. Span cases cover malformed ranges, owner and control
overlap, live and retired child records, lease diagnostic precedence, and
unchanged state and retry. The separate I2-enabled variant proves the two
queries assess different owned regions. The next source gate composes this lease with the
canonical X1/P1 binding and reviewed T4 training transport and proves same-owner
updates. Installed trainer, C2 restore, and generation admission follow that
path.
