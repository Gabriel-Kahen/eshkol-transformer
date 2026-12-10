#!/usr/bin/env python3
"""Check caller transcript using the independent binary64 CPU4 oracle."""
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpu4_transport"))
import reference


def transcript(path, extra_planes=None, suite_marker="CPU4 T4 CALLER PASS"):
    widths = [math.prod(shape) for _, shape in reference.PARAMETERS]
    if extra_planes is None:
        extra_planes = {"SEED": [1024], "LOGIT": [1024], "LOGIT-DETACHED": [1024]}
    planes = {"VALUE": widths, "GRAD": widths, **extra_planes}
    expected = {kind: [[None] * width for width in rows] for kind, rows in planes.items()}
    marker = re.compile(re.escape(suite_marker) + r" (HOST|ESHKOL) checks=[1-9][0-9]*")

    seen_pass = False
    for line in Path(path).read_text().splitlines():
        if marker.fullmatch(line):
            if seen_pass:
                raise ValueError("duplicate result marker")
            seen_pass = True
            continue
        if seen_pass or not line.startswith("NUM "):
            raise ValueError(f"unexpected transcript line {line!r}")
        _, kind, row, column, word = line.split()
        row, column, word = int(row), int(column), int(word)
        if kind not in expected or not 0 <= row < len(expected[kind]):
            raise ValueError(f"unexpected row {kind} {row}")
        array = expected[kind][row]
        if not 0 <= column < len(array) or array[column] is not None or not 0 <= word < 2**32:
            raise ValueError(f"duplicate or invalid word {kind} {row} {column}")
        array[column] = word

    if not seen_pass or any(None in row for rows in expected.values() for row in rows):
        raise ValueError("incomplete numerical transcript")
    return expected


def compare(label, observed, expected, atol, rtol):
    largest = 0.0
    for index, (actual, target) in enumerate(zip(observed, expected, strict=True)):
        actual = reference.from_bits(actual)
        error = abs(actual - target)
        if not (math.isfinite(actual) and math.isfinite(target) and error <= atol + rtol * abs(target)):
            raise ValueError(f"{label} {index}: observed {actual:.9g}, expected {target:.9g}")
        largest = max(error, largest)
    return largest


def main(path):
    result = transcript(path)
    if result["LOGIT-DETACHED"] != result["LOGIT"]:
        raise ValueError("detached logits changed after lease release")
    seed = reference.upstream()
    if result["SEED"][0] != [reference.bits(value) for value in seed]:
        raise ValueError("input cotangent differs from the fixed fixture")
    parameters = [[reference.from_bits(word) for word in row] for row in result["VALUE"]]
    logits_error = compare("logit", result["LOGIT"][0], reference.forward(parameters),
                           reference.FORWARD_ATOL, reference.FORWARD_RTOL)
    gradients = reference.vjp(parameters, seed)
    gradient_error = max(
        compare(f"gradient {path}", actual, target, reference.GRADIENT_ATOL, reference.GRADIENT_RTOL)
        for (path, _), actual, target in zip(reference.PARAMETERS, result["GRAD"], gradients, strict=True)
    )
    print(f"CPU4 T4 ORACLE PASS logits=1024 gradients=1192 max-logits-error={logits_error:.9g} "
          f"max-gradient-error={gradient_error:.9g}")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
