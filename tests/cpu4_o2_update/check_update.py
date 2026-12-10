#!/usr/bin/env python3
"""Check the actual masked derivatives and the first O2 AdamW update independently."""
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpu4_masked_caller"))
from check_masked import check_masked, reference, transcript

F32 = reference.binary32
LR, BETA1, BETA2, EPS, DECAY = (
    reference.from_bits(bits)
    for bits in (0x3C23D70A, 0x3F666666, 0x3F7FBE77, 0x322BCC77, 0x3DCCCCCD)
)


def expected_step(value, weighted_gradient, weight):
    """Independent binary32 recurrence for zero moments and linear warmup n=1/W=2."""
    rate = F32(LR * 0.5)
    gradient = F32(weighted_gradient / weight)
    correction1 = F32(1.0 - BETA1)
    correction2 = F32(1.0 - BETA2)
    first = F32(0.0 + F32(correction1 * gradient))
    second = F32(0.0 + F32(correction2 * F32(gradient * gradient)))
    corrected_first = F32(first / correction1)
    corrected_second = F32(second / correction2)
    denominator = F32(F32(math.sqrt(corrected_second)) + EPS)
    decayed = F32(value * F32(1.0 - F32(rate * DECAY)))
    updated = F32(decayed - F32(F32(rate * corrected_first) / denominator))
    return updated, first, second


def main(path):
    widths = [math.prod(shape) for _, shape in reference.PARAMETERS]
    planes = {"OBS": [3], "OBS-DETACHED": [3], "UPDATED": widths, "FIRST": widths, "SECOND": widths}
    report = transcript(path, planes, "CPU4 O2 UPDATE PASS")
    check_masked(report)
    weight = reference.from_bits(report["OBS"][0][1])
    changed = 0
    for row, width in enumerate(widths):
        for column in range(width):
            value = report["VALUE"][row][column]
            numerator = report["GRAD"][row][column]
            expected = expected_step(reference.from_bits(value), reference.from_bits(numerator), weight)
            for kind, wanted in zip(("UPDATED", "FIRST", "SECOND"), expected, strict=True):
                observed = report[kind][row][column]
                wanted = reference.bits(wanted)
                if observed != wanted:
                    raise ValueError(f"{kind} {row}:{column} got {observed:08x}, expected {wanted:08x}")
            changed += report["UPDATED"][row][column] != value
    if not changed:
        raise ValueError("update left every parameter word unchanged")
    print(f"CPU4 O2 ORACLE PASS parameter-words=1192 moment-words=2384 changed={changed} bit-exact=1")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
