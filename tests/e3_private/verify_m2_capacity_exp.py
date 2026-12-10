"""Check the isolated capacity denominator and early exponential mutations."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from tests.e3_metrics.reference_probe import (
    accumulate, add, divide, exp_bits, finalize, multiply, rounded,
)
from tests.e3_private.verify_sum_order_mutant import check_normal
from tests.e3_reference.transcript import bits_f32, validate_observed_case


def capacity_expected(expected: dict) -> None:
    previous, batch = expected["batches"][1:]
    numerator, weight = (int(word, 16) for word in batch["reduction_f32"][:2])
    capacity = len(batch["mask"])
    physical_weight = rounded(capacity)
    if weight == physical_weight:
        raise ValueError("real final-row weight equals physical capacity")
    batch["reduction_f32"] = [
        f"{word:08x}" for word in (numerator, physical_weight, divide(numerator, physical_weight))]
    state = accumulate(tuple(int(word, 16) for word in previous["state_f32"])
                       + tuple(previous["counters"]),
                       (numerator, physical_weight, int(batch["correct_f32"], 16), capacity))
    batch["state_f32"] = [f"{word:08x}" for word in state[:3]]
    batch["counters"] = list(state[3:])
    expected["final"] = {"metrics_f32": [f"{word:08x}" for word in finalize(state)],
                         "counters": list(state[3:])}


def weighted_exponentials(batches: list[dict]) -> tuple[int, int]:
    numerator = weight = weighted_exp = 0
    for batch in batches:
        batch_n, batch_w = (int(word, 16) for word in batch["reduction_f32"][:2])
        numerator = add(numerator, batch_n)
        weight = add(weight, batch_w)
        weighted_exp = add(weighted_exp, multiply(exp_bits(divide(batch_n, batch_w)), batch_w))
    return exp_bits(divide(numerator, weight)), divide(weighted_exp, weight)


def check_mutant(variant: str, normal: dict, mutant: dict) -> None:
    rows = tuple({key: row[key] for key in ("inputs", "targets", "mask")}
                 for row in normal["batches"])
    if [row["mask"] for row in rows] != [[True, True], [True, True], [True, False]]:
        raise ValueError("M2 requires the genuine three-row packed-single witness")
    expected = deepcopy(normal)
    if variant == "capacity-denominator":
        capacity_expected(expected)
    elif variant == "exp-before-global":
        ordinary, early = weighted_exponentials(normal["batches"])
        if abs(ordinary - early) <= 6:
            raise ValueError("real batch losses do not distinguish the exp order")
        actual = bits_f32(mutant["final"]["metrics_f32"][2], "M2 early exp")[0]
        if abs(actual - early) > 4:
            raise ValueError("mutant output differs from weighted per-batch exponential")
        expected["final"]["metrics_f32"][2] = f"{actual:08x}"
    else:
        raise ValueError(f"unknown M2 mutation: {variant}")
    if mutant != expected:
        raise ValueError(f"{variant} frame differs outside its independent mutation equations")
    validate_observed_case(mutant, rows)
    raise ValueError(f"{variant} survived the genuine packed-single assertion")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mutation", required=True,
                        choices=("capacity-denominator", "exp-before-global"))
    for name in ("observed", "roles", "baseline-observed", "baseline-roles", "transcript"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if args.transcript.exists() or args.transcript.is_symlink():
        raise FileExistsError("M2 transcript output must be fresh")
    if args.roles.read_bytes() != args.baseline_roles.read_bytes():
        raise ValueError("M2 mutant changed model roles")
    normal = json.loads(args.baseline_observed.read_bytes())
    check_normal(normal, args.baseline_roles)
    check_mutant(args.mutation, normal, json.loads(args.observed.read_bytes()))


if __name__ == "__main__":
    main()
