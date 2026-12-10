"""Numerical effect checks for the two bounded M2 mutations."""

from copy import deepcopy
import unittest

from tests.e3_private.verify_m2_batch_normalization import check_mutation


class BatchAndNormalizationMutationTests(unittest.TestCase):
    def test_missing_batch_preserves_third_reduction_and_carries_prior_state(self):
        normal = {
            "batches": [
                {"mask": [True, True]},
                {"mask": [True, True], "state_f32": ["41b195f4", "40800000", "00000000"],
                 "counters": [4, 2]},
                {"mask": [True, False], "state_f32": ["41de3b31", "40a00000", "00000000"],
                 "counters": [5, 3], "reduction_f32": ["40b294f5", "3f800000", "40b294f5"]},
            ],
            "final": {"metrics_f32": ["40b1c8f4", "40a00000", "43815d49", "00000000"],
                      "counters": [5, 3]},
        }
        mutant = deepcopy(normal)
        mutant["batches"][2].update(state_f32=["41b195f4", "40800000", "00000000"],
                                    counters=[4, 2])
        mutant["final"] = {"metrics_f32": ["40b195f4", "40800000", "43808fc1", "00000000"],
                           "counters": [4, 2]}
        check_mutation("missing-batch", normal, mutant)
        mutant["batches"][2]["reduction_f32"][0] = "40b294f6"
        with self.assertRaisesRegex(ValueError, "outside its independent mutation equations"):
            check_mutation("missing-batch", normal, mutant)

    def test_second_normalization_changes_only_final_loss_and_perplexity(self):
        normal = {
            "batches": [
                {"mask": [True, True]},
                {"mask": [True, True]},
                {"mask": [True, False], "state_f32": ["41ddbb0d", "40a00000", "00000000"]},
            ],
            "final": {"metrics_f32": ["40b16271", "40a00000", "437f82e7", "00000000"],
                      "counters": [5, 3]},
        }
        mutant = deepcopy(normal)
        mutant["final"]["metrics_f32"] = ["3f8de85a", "40a00000", "4041f006", "00000000"]
        check_mutation("second-normalization", normal, mutant)
        mutant["final"]["metrics_f32"][3] = "3f800000"
        with self.assertRaisesRegex(ValueError, "outside its independent mutation equations"):
            check_mutation("second-normalization", normal, mutant)
