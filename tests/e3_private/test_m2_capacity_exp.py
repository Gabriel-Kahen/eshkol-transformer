"""Focused controls for the two genuine M2 archived mutation contracts."""

from copy import deepcopy
import unittest

from tests.e3_metrics.reference_probe import accumulate, divide, finalize, reduce_bool
from tests.e3_private.verify_m2_capacity_exp import check_mutant
from tests.e3_private.verify_sum_order_mutant import frozen
from tests.e3_reference.reference import _synthetic_case
from tests.e3_reference.transcript import TranscriptError
from tests.m3 import reference as m3


class CapacityAndExpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture, rows, _, _ = frozen()
        parameters, _ = m3.parameters(1729)
        cls.normal, _, _ = _synthetic_case(rows, parameters)
        cls.normal["kind"] = "observed-f32"
        state = (0, 0, 0, 0, 0)
        for batch, ce in zip(cls.normal["batches"], fixture["compiled"]["ce_f32"], strict=True):
            batch["ce_f32"] = ce
            n, w = reduce_bool(tuple(int(word, 16) for word in ce), batch["mask"])
            batch["reduction_f32"] = [f"{word:08x}" for word in (n, w, divide(n, w))]
            state = accumulate(state, (n, w, int(batch["correct_f32"], 16), sum(batch["mask"])))
            batch["state_f32"] = [f"{word:08x}" for word in state[:3]]
            batch["counters"] = list(state[3:])
        cls.normal["final"] = {
            "metrics_f32": [f"{word:08x}" for word in finalize(state)],
            "counters": list(state[3:]),
        }

    def test_capacity_changes_weight_and_downstream_fields_only(self):
        mutant = deepcopy(self.normal)
        batch = mutant["batches"][2]
        batch["reduction_f32"] = ["40b294f5", "40000000", "403294f5"]
        batch["state_f32"] = ["41de3b31", "40c00000", "00000000"]
        batch["counters"] = [6, 3]
        mutant["final"] = {
            "metrics_f32": ["40942776", "40c00000", "42ccfd99", "00000000"],
            "counters": [6, 3],
        }
        with self.assertRaisesRegex(
            TranscriptError, r"^batches\[2\]\.reduction_f32: exact rational reduction mismatch$"
        ):
            check_mutant("capacity-denominator", self.normal, mutant)
        batch["correct_f32"] = "3f800000"
        with self.assertRaisesRegex(ValueError, "outside its independent mutation equations"):
            check_mutant("capacity-denominator", self.normal, mutant)

    def test_early_exp_changes_only_final_perplexity(self):
        mutant = deepcopy(self.normal)
        self.assertEqual(mutant["final"]["metrics_f32"][2], "43815d49")
        mutant["final"]["metrics_f32"][2] = "438160e2"
        with self.assertRaisesRegex(
            TranscriptError, r"^final\.metrics_f32: exponential exceeds two binary32 ULP$"
        ):
            check_mutant("exp-before-global", self.normal, mutant)
        mutant["final"]["counters"][0] = 6
        with self.assertRaisesRegex(ValueError, "outside its independent mutation equations"):
            check_mutant("exp-before-global", self.normal, mutant)
