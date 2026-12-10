# CPU4 one-update WRITE handoff

Load `native/cpu4_o2_update_root.esk` in the private aggregate after generating
its P1 and D2 overlays. This leaf uses the existing O2 2.0 and TR3-O
update-and-clear APIs on the canonical CPU4 model. The enclosing aggregate
serializes these calls. The O2 native and FFI units require the existing TR3-O
feature flags.

- `cpu4-o2-update-prepare-internal!(binding, optimizer, observation, completed)`
  authenticates the live TRAIN binding, exact existing O2 shell, canonical
  order of all 14 P1 handles, and absence of an overlapping optimizer. It
  takes the 12-byte masked microbatch observation and expected completed-update
  count. Only the observation's exact weight bits select the update
  normalization. O2 independently checks that all 14 gradient slots carry
  that weight and contribution count one. Admission is bounded to one T4
  Boolean-masked microbatch with weight 1–4.
- `cpu4-o2-update-commit-internal!(ticket)` rechecks binding and optimizer
  identity, commits the exact prepared O2 plan, and returns the new completed
  count. O2 publishes parameter values, both moment planes, gradient clearing
  and the update count in its existing nonallocating commit tail. C4 then
  leaves WRITE. The canonical model and storage identities persist.
- `cpu4-o2-update-abort-internal!(ticket)` drains the exact prepared plan and
  leaves WRITE. It preserves parameters, moment and gradient bytes,
  normalization metadata and schedule. The same contributed gradients can
  retry without another D2 read.

Preparation installs cleanup before acquiring WRITE. The exact pending ticket
roots one O2 plan through commit or abort. C4 excludes READ and generation,
and O2 and I2 hold their own busy state and storage pins. A prepare rejection
releases temporary storage and leaves WRITE. A prewrite commit or abort
rejection keeps the exact ticket available for retry. Impossible defects
after the first write or in the drained C4 leave are fail-stop.

Run `scripts/test-cpu4-t4-caller.sh FRESH_EVIDENCE host update` for the Guile
host fixture over real D2, C4, K1, I2 and O2. The host adapts Scheme identities,
E1 and handler installation. It injects a real late O2 preparation fault after
both I2 plans have been staged. The fixture checks full rollback, exact abort
and retry, atomic gradient clearing, and one warmup AdamW update. The
independent oracle checks the actual #350 masked derivatives before comparing
all parameters and both moment planes to an independent binary32 recurrence.
The `normal` and `sanitize` modes stage the genuine Eshkol AOT aggregate.

The WRITE handoff follows an already committed READ contribution. It takes no
custody of the D2 batch or cursor. The separate
[D2 cursor leaf](CPU4_D2_CURSOR.md) captures and replays an idle dataset
position. Trainer-step transaction and C1/C2 checkpoint snapshots require
their own control and persistence contracts.
