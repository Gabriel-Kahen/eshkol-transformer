#!/usr/bin/env python3
"""Independent binary64 masked CE on the actual parameters of the caller fixture."""
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpu4_t4_caller"))
from check import compare, reference, transcript

IDS = (3, 3, 0, 0)
TARGETS = (3, 41, 0, 0)
MASK = (1, 1, 0, 0)


def numerator(parameters):
    logits = reference.forward(parameters, ids=IDS)
    total = 0.0
    for index, (mask, target) in enumerate(zip(MASK, TARGETS, strict=True)):
        row = logits[index * 256:(index + 1) * 256]
        maximum = max(row)
        loss = maximum + math.log(math.fsum(math.exp(x - maximum) for x in row)) - row[target]
        total += mask * loss
    return total


def derivative(parameters, row, column):
    values = parameters[row]
    value = values[column]
    step = reference.STEP * max(1.0, abs(value))
    try:
        values[column] = value + step
        plus = numerator(parameters)
        values[column] = value - step
        minus = numerator(parameters)
        return (plus - minus) / (2.0 * step)
    finally:
        values[column] = value


def check_masked(report):
    if report["OBS"] != report["OBS-DETACHED"]:
        raise ValueError("masked observation changed after D2 and C4 release")
    parameters = [[reference.from_bits(word) for word in row] for row in report["VALUE"]]
    weight = sum(MASK)
    if report["OBS"][0][1] != reference.bits(weight):
        raise ValueError("normalization weight differs")
    loss = numerator(parameters)
    observation_error = compare("observation", report["OBS"][0], [loss, weight, loss / weight],
                                reference.FORWARD_ATOL, reference.FORWARD_RTOL)
    gradient_error = max(
        compare(f"gradient {path}", actual,
                (derivative(parameters, row, column) for column in range(len(actual))),
                reference.GRADIENT_ATOL, reference.GRADIENT_RTOL)
        for row, ((path, _), actual) in enumerate(zip(reference.PARAMETERS, report["GRAD"], strict=True))
    )
    print(f"CPU4 MASKED ORACLE PASS weight={weight} observation-words=3 gradients=1192 "
          f"max-observation-error={observation_error:.9g} max-gradient-error={gradient_error:.9g}")


def main(path):
    report = transcript(path, {"OBS": [3], "OBS-DETACHED": [3]}, "CPU4 MASKED CALLER PASS")
    check_masked(report)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
