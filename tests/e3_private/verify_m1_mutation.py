"""Verify the isolated effect of one compiled packed-single M1 mutant."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from tests.e3_metrics.reference_probe import accumulate, divide, finalize, reduce_bool, rounded
from tests.e3_reference.transcript import _ce, _close, bits_f32


def check_mutation(variant: str, baseline: dict, mutant: dict) -> None:
    if variant not in ("wrong-target", "mean-of-means"):
        raise ValueError("unknown M1 mutant")
    if [row["mask"] for row in baseline["batches"]] != [
        [True, True], [True, True], [True, False],
    ]:
        raise ValueError("M1 requires the three genuine packed-single masks")

    expected = deepcopy(baseline)
    state = (0, 0, 0, 0, 0)
    for row, changed in zip(expected["batches"], mutant["batches"], strict=True):
        numerator, weight = (int(word, 16) for word in row["reduction_f32"][:2])
        if variant == "wrong-target":
            logits = tuple(bits_f32(word, "M1 baseline logit")[1]
                           for word in row["logits_f32"])
            first_ce, second_ce = (bits_f32(word, "M1 wrong-target CE")
                                   for word in changed["ce_f32"])
            ce = (first_ce, second_ce)
            for position, token in enumerate(row["inputs"]):
                if token == row["targets"][position]:
                    if changed["ce_f32"][position] != row["ce_f32"][position]:
                        raise ValueError("CE changed where input and target IDs agree")
                    continue
                start = position * 256
                _close(ce[position][1], _ce(logits[start:start + 256], token),
                       f"wrong-target batch {row['ordinal']} input CE {position}")
            numerator, weight = reduce_bool([word for word, _ in ce], row["mask"])
            row["ce_f32"] = changed["ce_f32"]
            row["reduction_f32"] = [f"{word:08x}" for word in
                                    (numerator, weight, divide(numerator, weight))]
        else:
            numerator, weight = divide(numerator, weight), rounded(1)
        state = accumulate(state, (numerator, weight, int(row["correct_f32"], 16),
                                   sum(row["mask"])))
        row["state_f32"] = [f"{word:08x}" for word in state[:3]]

    loss, weight, perplexity, accuracy = finalize(state)
    actual_perplexity = bits_f32(mutant["final"]["metrics_f32"][2], "M1 perplexity")[0]
    if abs(actual_perplexity - perplexity) > 2:
        raise ValueError("M1 mutant perplexity exceeds two binary32 ULP")
    expected["final"]["metrics_f32"] = [
        f"{word:08x}" for word in (loss, weight, actual_perplexity, accuracy)]
    if mutant != expected:
        raise ValueError(f"{variant} frame differs outside its independent mutation equations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("wrong-target", "mean-of-means"))
    parser.add_argument("baseline", type=Path)
    parser.add_argument("mutant", type=Path)
    args = parser.parse_args()
    check_mutation(args.variant, json.loads(args.baseline.read_bytes()),
                   json.loads(args.mutant.read_bytes()))


if __name__ == "__main__":
    main()
