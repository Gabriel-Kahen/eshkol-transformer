"""Verify the isolated missing-accumulation and second-normalization effects."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from tests.e3_metrics.reference_probe import divide, exp_bits, finalize
from tests.e3_reference.transcript import bits_f32, validate_observed_case


def missing_batch(expected: dict) -> tuple[int, int, int, int]:
    previous, third = expected["batches"][1:]
    if third["state_f32"] == previous["state_f32"]:
        raise ValueError("third batch does not distinguish a missing update")
    third["state_f32"] = previous["state_f32"]
    third["counters"] = previous["counters"]
    expected["final"]["counters"] = previous["counters"]
    state = tuple(int(word, 16) for word in previous["state_f32"]) + tuple(previous["counters"])
    return finalize(state)


def second_normalization(expected: dict) -> tuple[int, int, int, int]:
    numerator, weight, correct = (int(word, 16) for word in expected["batches"][2]["state_f32"])
    ordinary = divide(numerator, weight)
    loss = divide(ordinary, weight)
    if loss == ordinary:
        raise ValueError("global weight does not distinguish a second normalization")
    return loss, weight, exp_bits(loss), divide(correct, weight)


MUTATIONS = {"missing-batch": missing_batch, "second-normalization": second_normalization}


def check_mutation(variant: str, normal: dict, mutant: dict) -> None:
    if [row["mask"] for row in normal["batches"]] != [
        [True, True], [True, True], [True, False],
    ]:
        raise ValueError("M2 requires the genuine three-row packed-single witness")
    expected = deepcopy(normal)
    loss, weight, perplexity, accuracy = MUTATIONS[variant](expected)
    actual_perplexity = bits_f32(mutant["final"]["metrics_f32"][2], "M2 perplexity")[0]
    if abs(actual_perplexity - perplexity) > 2:
        raise ValueError(f"{variant} perplexity differs from the independent oracle")
    expected["final"]["metrics_f32"] = [
        f"{word:08x}" for word in (loss, weight, actual_perplexity, accuracy)]
    if mutant != expected:
        raise ValueError(f"{variant} frame differs outside its independent mutation equations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mutation", required=True, choices=tuple(MUTATIONS))
    for name in ("observed", "roles", "baseline-observed", "baseline-roles", "transcript"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if args.transcript.exists() or args.transcript.is_symlink():
        raise FileExistsError("M2 transcript output must be fresh")
    if args.roles.read_bytes() != args.baseline_roles.read_bytes():
        raise ValueError("M2 mutant changed model roles")
    normal = json.loads(args.baseline_observed.read_bytes())
    mutant = json.loads(args.observed.read_bytes())
    if args.mutation == "missing-batch":
        from tests.e3_private.verify_sum_order_mutant import check_normal

        check_normal(normal, args.baseline_roles)
        check_mutation(args.mutation, normal, mutant)
        rows = tuple({key: row[key] for key in ("inputs", "targets", "mask")}
                     for row in normal["batches"])
        validate_observed_case(mutant, rows)
        raise ValueError("missing-batch survived the genuine packed-single assertion")
    # The numerical transcript gate verifies the F baseline and invokes the
    # independent mathematical comparator again after this effect check.
    check_mutation(args.mutation, normal, mutant)


if __name__ == "__main__":
    main()
