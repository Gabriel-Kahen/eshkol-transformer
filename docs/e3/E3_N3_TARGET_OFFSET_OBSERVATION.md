# N3 target-offset observation contract v1

This is a test-only contract for the two genuine packed D2 rows emitted from
`03c500` and `03c507`. Both rows have inputs `[3,197]` and mask `[true,true]`;
their targets are `[197,0]` and `[197,7]`. The canonical private E3 entry still
receives `(packing?, skipped-batches)` only. The existing noninstalled numerical
observer (`ET_E3_NUMERICAL_TESTING`) emits the frame records while that entry
traverses D2. The target runtime supplies the case label, six caller outputs,
saved/restored cursor and pass marker after the call.

For each invocation stdout must contain, in exact order, one `E3ROW`, 21
`E3ROLE` records in the fixed M3 schedule, `E3CE`, `E3BATCH`, `E3STATE`,
`E3FINAL`, one `E3-TARGET-OFFSET` line, and
`E3-TARGET-OFFSET-RUNTIME-PASS`. The frame field syntax and binary32 word
encoding are the accepted numerical observer's syntax. The target line is
tab-separated: case name, four decimal binary32 output words, two decimal
counters, saved cursor hex and restored cursor hex. No extra records are
permitted. `parse_target_offset_observation.py` emits an `observed-f32` JSON
record, a complete role TSV, and `e3-target-offset-result-v1` JSON. The result
binds all six outputs to the frame final, the saved cursor to the generated D2
start cursor, and its provenance hashes to the exact corpus manifest and raw
stdout. The corpus manifest itself is `e3-target-offset-corpora-v1`, containing
the exact D1 bytes, D2 row and both D2 cursor snapshots.

For each case, parse with `python3 -B -m
tests.e3_private.parse_target_offset_observation` using `--stdout`, `--corpus`,
`--case`, `--observed`, `--roles` and `--result`. Then run
`python3 -B -m tests.e3_private.verify_target_offset` with `--reference`,
`--corpus`, `--report`, and `--stdout-CASE`, `--observed-CASE`, `--roles-CASE`,
`--result-CASE` for both `CASE=target-zero` and `CASE=target-seven`.
The verifier requires the pinned Q0 Python/PyTorch oracle environment. It
rebuilds the two-case reference from the validated corpus with the independent
seed-1729 initializer and requires exact reference equality. It checks the
genuine D2 row, all 21 roles and shapes against independent M3
values, observed logits and per-position CE, exact reductions and state,
six final outputs, restored cursor, corpus/reference/stream provenance and the
paired equal-logit/different-second-target CE witness. It writes a versioned
comparison report only on success.

The exact `7bb38a56c1dd54f5188795d6ca369ede485fd289` source/tree
`370b63652629354e8c2ca097664a0bfdb87733f1` passed the bounded F compiled
gate for this contract. Its independent result review is
`/home/gabe/.codex/evidence/eshkol-transformer/e3-n3-f-independent-gate-result-review-20261014.md`
(SHA-256 `825ed5cc7fe3b44e16915e3716ef76b3ccf4454eb01aad749388689057b8f1db`).
The gate exercised two authentic D2 corpora, pinned Q0 comparison, real private
AOT normal/repeat/poison/sanitized observations and wrong-target rejection.
Failed A–E raw and decisions remain preserved. This is one target-offset leaf
on that exact source. [PR #209](https://github.com/Gabriel-Kahen/eshkol-transformer/pull/209)
merged the independently reviewed source union. A second bounded compiled
result passed on `b482c9b491614dce0e8d495cf1428b53036aa4d9` / tree
`039d1b2c52c7fe78e8ade21bae4dec949dae37b2`. Its independent result review in
`finish-20261022/e3/n3-target-offset-b482c9b-v3-independent-result-review-20261025/REVIEW.md`
verified the 324-file seal
`51a5df8b9f486dcf92eeaacb24e0dec368c6abf947f1e4a3c4b72ba34ab8cc12`.

The current-stack replay uses retained raw outputs from those compiled gates.
The consumed `checkpoint_internal.esk` and frame/native source closure
differ from the accepted trees. Fresh current-source qualification requires
a reviewed source and dependency freeze and the four numerical package
variants (A/B, wrong-target and sanitized), plus canonical observer-absence
and exact import/closure checks.
Run both corpora in normal, repeat, poisoned and ASan/UBSan/LSan modes and
compare all four reports. The compiled wrong-target mutation must emit both
complete frames, then fail at the independent CE comparison without producing
a report. The current stack uses the [orchestration and heavy-build lock order
and 32 GiB scratch launch precondition](E3_STAGE3_ADMISSION_20261115.md#execution-contract).
