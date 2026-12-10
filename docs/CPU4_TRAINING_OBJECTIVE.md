# CPU4 D2 masked objective bridge

Enable `ET_CPU4_OBJECTIVE_PRIVATE` with the private CPU4 training transport
and its I2 provenance gate. The bridge uses the reviewed C4 lease, D2 callback
and K1 operator contracts. Both entry points are source-private, externally
serialized, and synchronous.

## Checked D2 copy

`et_cpu4_private_batch_copy_v1(lease, view, bytevector, kind)` takes the raw
view only inside an authenticated `d2-token-tensor-with-view-internal`
callback. The caller selects the matching input (0), target (1), or loss
mask (2) view and supplies a detached, writable bytevector. The C bridge
checks exact dense CPU `[1,4]` metadata, destination extent and aliases, and
all four values before writing. It copies inputs and targets as 32 bytes
of little-endian signed i64 with values 0–255, or the mask as four 0/1 bytes.
An all-zero mask can be copied. The caller owns the D2 borrow and may copy
before entering C4 READ. The bridge retains no view and acquires no child.

## Masked objective

`et_cpu4_private_objective_prepare_v1(logits, seed, targets, mask, observation)`
requires distinct live logits children of the same C4 READ frame. It takes
detached target and mask bytevectors in the copy formats above and writes a
12-byte observation containing little-endian binary32
`[numerator, normalization_weight, mean]`. It rejects every out-of-range
target, including positions with mask zero, and rejects an all-zero mask.

The bridge proves the complete carrier extents disjoint from each other
and from the C4, transport, and I2 owned spans before reading the headers.
It pins the source logits while K1 dispatches L2 indexed cross-entropy,
L3S Boolean masked reduction and numerator seed, then L2 backward.
Provider output stays in typed scratch until the pin has drained. The I2
bit-copy publishes the complete `[1,4,256]` cotangent in the seed child
before fixed observation stores. A failure preserves both destinations
and the canonical model. Workspace VJP and gradient contribution retain
their existing lifecycle.

The paired L3S provider supplies the reviewed `[1,4]` row. Run
`scripts/test-cpu4-training-objective.sh FRESH_EVIDENCE present host`
to check 1,024 seed values and 1,192 contributed parameter derivatives
against a binary64 finite-difference oracle. The bridge also returns K1
`unsupported` with a T2-only provider. Use `absent host L3S_SOURCE`
with that historical source to exercise atomic refusal.

## Eshkol masked microbatch

`cpu4-masked-microbatch-internal!(binding, batch, ordinal)` takes the existing
canonical CPU4 TRAIN binding and live caller-owned raw-byte V256 N1/T4 D2
batch. It returns a fresh 12-byte observation in the format above. Load
`native/cpu4_masked_microbatch_root.esk` with the generated CPU4 P1 and D2
overlays. The CPU4-only D2 overlay installs the existing scoped callback's
handler before native borrow acquisition. The ordinary D2 source and E3
source variant retain their existing identities.

The caller authenticates the batch and copies inputs, targets, and mask
inside synchronous D2 callbacks. It ends all three borrows before opening
one C4 READ frame, runs the shared Eshkol forward schedule, prepares the native
L2/L3S objective, and runs VJP. The exact L3S normalization bits and supplied
I2 ordinal go to one atomic gradient plan for the 14 canonical parameters.
The original P1 binding is rechecked before publication. Recoverable errors
drain acquired children and preserve the first condition. On success the
detached observation is returned after teardown. The batch and dataset
remain with the caller, including cursor movement and release.

`scripts/test-cpu4-t4-caller.sh FRESH_EVIDENCE host masked` uses Guile to run
the Scheme caller and guarded D2 callback over the actual native D2 lease,
C4, L2/L3S, and I2 paths. Guile supplies the Scheme identity and E1 adapters
and a handler-installation denial double. The host oracle checks a padded row
with two active targets, all three observation words, and all 1,192 canonical
derivatives. The `normal` and `sanitize` modes stage the genuine Eshkol D2
dataset and P1 binding for the scheduled pinned qualification. The
[O2 WRITE handoff](CPU4_O2_UPDATE.md) consumes the gradients at the next
boundary. Checkpoint and installed training have their own gates.
