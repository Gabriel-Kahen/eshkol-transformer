# Canonical CPU4 X1/P1 binding

This source-private successor to the [typed C4 training lease](CPU4_TRAINING_LEASE.md)
ports the reviewed fixed-roster binding from `02336953` and the guarded
publication repair from `c960dddc` onto PR #331's exact `8f12b99a` source.

`cpu4-model-binding-create-internal(model, resolved)` binds the existing
C4 root and native owner to a validated, deterministic X1 CPU-f32
configuration with context four. It checks the original seed, all eight
native initializer words, 17 finalized TRAIN-mode modules, 14 unique
P1/I2 parameter identities and all 15 paths including the exact head/token
tie. The position table must be `[4,4]`. Model-entry slot 7 stays false.
No copied parameter set or M3T owner is created.

The ordinary P1 module stays byte-identical. A hash-pinned CPU4-only
overlay preserves its exports and slots 0–72 and appends only the closed
C4 capture/recheck pair at slot 73. The ordinary C2 wrappers at slots 69–70
still require position shape `[2,4]`. The CPU4 overlay must be selected
explicitly by the private fixture. Integrating an additional P1 overlay
requires one reconciled slot layout.

The guard is installed before the pending binding is published. Failed
preflight or native lease creation retires only the current owner's pending
record and rethrows the original condition. The successful native allocation
has only lease/state stores and token return afterward. Live access checks
the retained canonical X1 identity, P1 roster and unchanged native lease
selectors. Release keeps the original model and durable configuration
binding, supports a checked retry, and is idempotent for the released token.

Run `bash scripts/test-cpu4-binding-source.sh` for the overlay pin and
compatibility checks, fixed shape controls, source-level identity checks and
handler/lease fault doubles. The pinned AOT target
`scripts/test-cpu4-model-binding.sh FRESH_EVIDENCE_DIR [normal|sanitize]`
uses the same model constructor and native lease, checks all 14 live
handle/carrier pairs, checks TRAIN-mode restoration and release, and requires
the generated P1 path in its depfile. Run it under the shared build locks.
The source gate uses Guile doubles. Genuine fe9 AOT, native sanitizer results,
and actual handler-allocation failure remain qualification gates.

The next composition is the reviewed T4 training transport. D2 cursor work,
optimizer updates, checkpoint restore, and installed training are downstream.
