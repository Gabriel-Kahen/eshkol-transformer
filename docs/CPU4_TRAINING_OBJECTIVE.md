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

The `[1,4]` L3S row comes from the separate provider workstream. The current
branch returns K1 `unsupported` for a well-formed objective when linked
with the T2-only provider. The host fixture exercises that refusal with
`scripts/test-cpu4-training-objective.sh FRESH_EVIDENCE absent host`.
Select `present host [L3S_SOURCE]` to test the positive path with the
reviewed T4 provider. The positive fixture compares 1,024 seed values and
1,192 contributed parameter derivatives with a binary64 finite-difference
oracle. Pinned qualification and the Eshkol D2 microbatch caller are
subsequent integration gates.
