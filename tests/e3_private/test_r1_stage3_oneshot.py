"""One-shot report isolation from the separate 1,024-call retention gate."""
from itertools import product
from pathlib import Path
import unittest

from tests.e3_private import test_fault_tuple

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / 'tests/e3_private/fault_driver.esk'
RUNTIME = ROOT / 'tests/e3_private/r1_stage3_runtime.esk'
STAGE12_RUNTIME = ROOT / 'tests/e3_private/r1_stage12_runtime.esk'


def one_shot_report(source: str) -> str:
    start = source.index('(define (e3-test-fault-one-shot-report ')
    return source[start:source.index('(define (e3-test-fault-dispatch ', start)]


def isolated(source: str) -> bool:
    report = one_shot_report(source)
    dispatch = source[source.index('(define (e3-test-fault-dispatch '):]
    return ("(e3-test-fault-one-shot? site ordinal occurrence)" in dispatch and
            "(e3-test-fault-one-shot-report present? site occurrence)" in dispatch and
            '(e3-test-retention-report 1024 present?)' in dispatch and
            'e3-test-retention-reconcile!' not in report and
            'e3-test-retention-report' not in report and
            report.index('(d2-token-dataset-close!') <
            report.index('(vector-set! record 18 #t)'))


class FaultOneShotSourceTest(unittest.TestCase):
    def test_routes_only_reached_one_shot_fault_cases(self):
        parser = test_fault_tuple.FaultTupleTest
        expression = parser.function_expression(DRIVER.read_text(), 'e3-test-fault-one-shot?')
        actual = {
            (site, ordinal, occurrence)
            for site, ordinal, occurrence in product(range(9), range(21), range(4))
            if parser.eval_probe(expression, {
                'site': site, 'ordinal': ordinal, 'occurrence': occurrence})
        }
        self.assertEqual(actual, {
            (2, 0, 1), (4, 7, 1), (5, 0, 1), (5, 0, 2), (6, 0, 1), (6, 0, 2),
            (7, 0, 1), (7, 0, 2), (8, 0, 1), (8, 0, 2)})

    def test_stage3_site4_ordinal7_uses_bounded_report(self):
        driver = DRIVER.read_text()
        self.assertTrue(isolated(driver))
        runtime = RUNTIME.read_text()
        self.assertIn("(define scenario (vector 'fault 'prepare present? 4 7 1))", runtime)
        self.assertIn("'e3-r1-stage3-one-shot-v1", runtime)
        self.assertNotIn("'e3-retention-result-v1", runtime)
        self.assertIn("(e3-retention-run teardown input output)", runtime)

    def test_retention_reconciliation_mutant_is_rejected(self):
        original = DRIVER.read_text()
        report = one_shot_report(original)
        mutant = original.replace(report, report.replace(
            '(d2-token-dataset-close!',
            '(e3-test-retention-reconcile! before after)\n      (d2-token-dataset-close!', 1), 1)
        self.assertFalse(isolated(mutant))

    def test_stage3_fallback_to_retention_report_is_rejected(self):
        original = DRIVER.read_text()
        dispatch_at = original.index('(define (e3-test-fault-dispatch ')
        mutant = original[:dispatch_at] + original[dispatch_at:].replace(
            '(e3-test-fault-one-shot-report present? site occurrence)',
            '(e3-test-retention-report 1024 present?)', 1)
        self.assertFalse(isolated(mutant))

    def test_two_occurrence_matrices_check_occurrence_and_teardown(self):
        driver = DRIVER.read_text()
        self.assertTrue(isolated(driver))
        for stage, site in ((8, 5), (9, 6), (10, 7), (11, 8)):
            with self.subTest(stage=stage):
                runtime = (DRIVER.parent / f'r1_stage{stage}_runtime.esk').read_text()
                tag = f'e3-r1-stage{stage}-one-shot-v1'
                self.assertIn(f"(vector '{tag} {site} 0 occurrence present? before after)",
                              one_shot_report(driver))
                self.assertIn("(check 'occurrence (or (string=? visit \"1\") (string=? visit \"2\")))",
                              runtime)
                self.assertIn(f"(define scenario (vector 'fault 'prepare present? {site} 0 occurrence))",
                              runtime)
                self.assertIn("(define scenario-box (vector scenario))", runtime)
                self.assertEqual(runtime.count("(e3-fault-run scenario-box input output)"), 3)
                self.assertIn(f"(eq? (vector-ref report 0) '{tag})", runtime)
                self.assertIn(f"(= (vector-ref report 1) {site})", runtime)
                self.assertIn("(= (vector-ref report 2) 0)", runtime)
                self.assertIn("(= (vector-ref report 3) occurrence)", runtime)
                self.assertIn("(eq? (vector-ref report 4) present?)", runtime)
                self.assertIn("(= (vector-length (vector-ref report 5)) 29)", runtime)
                self.assertIn("(= (vector-length (vector-ref report 6)) 29)", runtime)
                self.assertLess(runtime.index("(e3-retention-run teardown input output)"),
                                runtime.index(f"(display \"E3-R1-STAGE{stage}-PASS"))

    def test_stage12_checks_exact_site_and_teardown(self):
        driver = DRIVER.read_text()
        runtime = STAGE12_RUNTIME.read_text()
        self.assertTrue(isolated(driver))
        self.assertIn("(vector 'e3-r1-stage12-one-shot-v1 2 0 1 present? before after)",
                      one_shot_report(driver))
        self.assertIn("(define scenario (vector 'fault 'prepare present? 2 0 1))", runtime)
        self.assertIn("(define scenario-box (vector scenario))", runtime)
        self.assertEqual(runtime.count("(e3-fault-run scenario-box input output)"), 3)
        self.assertIn("(eq? (vector-ref report 0) 'e3-r1-stage12-one-shot-v1)", runtime)
        for index, value in enumerate((2, 0, 1), start=1):
            self.assertIn(f"(= (vector-ref report {index}) {value})", runtime)
        self.assertIn("(eq? (vector-ref report 4) present?)", runtime)
        for index in (5, 6):
            self.assertIn(f"(= (vector-length (vector-ref report {index})) 29)", runtime)
        self.assertLess(runtime.index("(e3-retention-run teardown input output)"),
                        runtime.index("(display \"E3-R1-STAGE12-PASS"))


if __name__ == '__main__':
    unittest.main(verbosity=2)
