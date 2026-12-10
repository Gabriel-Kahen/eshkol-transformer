"""Require genuine zero-state admission, then parse every E3 frame record."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import re

from tests.e3_private.parse_numerical_observation import parse
from tests.e3_reference.transcript import canonical, decode


MARKER = b"E3-UNIFORM-ZERO-STATE-PASS\n"


CURSOR = re.compile(rb"E3CURSOR\t([0-9a-f]+)\t([0-9a-f]+)\n\Z")
PASS = b"E3-NUMERICAL-RUNTIME-PASS\n"


def parse_uniform(raw: bytes, batch_count: int, expected_cursor: str):
    if not raw.startswith(MARKER) or raw.count(MARKER) != 1:
        raise ValueError("uniform model-state admission marker differs")
    if not raw.endswith(PASS):
        raise ValueError("uniform private runtime did not complete")
    body = raw[len(MARKER):-len(PASS)]
    match = CURSOR.search(body)
    if match is None or match.group(1) != match.group(2) or \
            match.group(1).decode("ascii") != expected_cursor:
        raise ValueError("uniform D2 saved cursor differs from exact reference")
    observed, roles = parse(body[:match.start()] + PASS, batch_count)
    if any(word not in {"00000000", "80000000"}
           for batch in observed["batches"] for word in batch["logits_f32"]):
        raise ValueError("uniform Z contains a nonzero binary32 word")
    return observed, roles


def compare_last_tie(normal: dict[str, object], mutant: dict[str, object]) -> None:
    """Require the last-index tie rule to change only correctness."""
    batches = normal["batches"]
    if ([batch["correct_f32"] for batch in batches]
            != ["40000000", "40000000", "3f800000"]
            or [batch["state_f32"][2] for batch in batches]
            != ["40000000", "40800000", "40a00000"]
            or normal["final"]["metrics_f32"][3] != "3f800000"
            or normal["final"]["counters"] != [5, 3]):
        raise ValueError("ordinary zero model did not count all five targets as correct")
    expected = deepcopy(normal)
    for batch in expected["batches"]:
        batch["correct_f32"] = "00000000"
        batch["state_f32"][2] = "00000000"
    expected["final"]["metrics_f32"][3] = "00000000"
    if mutant != expected:
        raise ValueError("last-tie mutation changed fields outside the expected correctness delta")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdout", required=True, type=Path)
    parser.add_argument("--batch-count", required=True, type=int, choices=(3,))
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--observed", required=True, type=Path)
    parser.add_argument("--roles", required=True, type=Path)
    args = parser.parse_args()
    reference = decode(args.reference.read_bytes())
    cases = reference.get("cases") if isinstance(reference, dict) else None
    if not isinstance(cases, list) or len(cases) != 1 or \
            cases[0].get("name") != "uniform-zero":
        raise ValueError("uniform reference case differs")
    expected_cursor = cases[0]["corpus"]["start_cursor"]
    payload, roles = parse_uniform(args.stdout.read_bytes(), args.batch_count,
                                   expected_cursor)
    args.observed.write_bytes(canonical(payload))
    args.roles.write_bytes(roles)


if __name__ == "__main__":
    main()
