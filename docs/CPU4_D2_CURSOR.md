# CPU4 D2 cursor capture and replay

Load `native/cpu4_d2_cursor_extension.esk` in the same private D2 identity
aggregate after the existing C2 cursor-pair and TR3-C D2 idle helpers.
`native/cpu4_d2_cursor_root.esk` is the standalone private composition. The
native D2 unit uses the existing `ET_TR3_C_D2_RESTORE` idle probe.

The leaf admits the exact open, idle D2 dataset with the canonical raw-byte
fingerprint, V256, N1/T4, and enough capacity for the 68-byte batch. It checks
both the Scheme generation/borrow state and the actual native dataset. The
caller retains dataset, batch, and epoch-anchor custody. The API uses the
existing checksummed ESHKDCU1 format and C2 cursor-pair projection.

| Operation | Result |
| --- | --- |
| `cpu4-d2-cursor-capture-internal(dataset)` | Detached canonical cursor bytes for the live dataset position. |
| `cpu4-d2-cursor-restore-internal!(dataset, cursor)` | Checked D2 seek on an open receiver with matching corpus and options. |
| `cpu4-d2-cursor-pair-capture-internal(dataset, epoch)` | Existing detached C2 cursor-pair projection using the live current cursor and caller-retained epoch bytes. |
| `cpu4-d2-cursor-pair-restore-internal!(dataset, current, epoch)` | Validate the pair, then use the existing D2 seek on the detached current bytes. |

The pair validator checks shared identity, checksums, and a resumable epoch
interval. The existing D2 seek checks the complete decoded identity against
the receiving dataset before updating its current ordinal and clearing the
stale EOF marker. A malformed or foreign cursor, reversed pair, or active
batch or borrow leaves the receiver unchanged. An idle EOS current position
can be captured and replayed. Pair validation requires an epoch anchor before
EOS. The checkpoint control owner will still need to retain its own exact
original epoch anchor.

`scripts/test-cpu4-d2-cursor.sh FRESH_EVIDENCE host` runs the actual C1 SHA,
D2 encode/decode/seek, C2 validation, and native D2 idle and borrow paths. Guile
adapts the dataset/batch shells and row producer. The fixture restores ordinal
one after EOS and into a newly opened matching receiver. It rechecks
exact input, target, and mask buffers and tests foreign and malformed cursors
before retry. An independent Python wire oracle
checks all four bytevectors against the manifest digest, ordinals, and
SHA-256. The `aot` mode stages the genuine Eshkol D1/T2/D2 dataset fixture for
the scheduled pinned slot.

This supplies the D2 component for later same-owner C2 composition. Full
snapshot/restore still depends on the authenticated CPU4 trainer control
producer, including the cumulative token/update/epoch equation and coupled
configuration and RNG, plus the reviewed I2/O2/D2 joint transaction.
