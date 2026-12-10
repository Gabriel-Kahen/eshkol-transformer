"""Verify the opt-in P1 overlay rejects either side of source drift."""

from pathlib import Path
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[2]
OVERLAY = runpy.run_path(str(ROOT / "scripts/generate-cpu4-p1-binding-overlay.py"))
MODULE = ROOT / OVERLAY["MODULE"]
PATCH = OVERLAY["PATCH"]
COMPOSE = OVERLAY["compose"]


class OverlayTests(unittest.TestCase):
    def test_pinned_materialization_is_deterministic(self):
        source, delta = MODULE.read_bytes(), PATCH.read_bytes()
        first = COMPOSE(source, delta)
        self.assertEqual(first, COMPOSE(source, delta))
        self.assertEqual(source, MODULE.read_bytes())
        self.assertIn(b"(vector cpu4-fixed-capture! cpu4-fixed-recheck!)", first)

    def test_altered_canonical_source_rejects(self):
        with self.assertRaisesRegex(ValueError, "canonical source digest"):
            COMPOSE(MODULE.read_bytes() + b"\n", PATCH.read_bytes())

    def test_applicable_but_altered_overlay_rejects(self):
        delta = PATCH.read_bytes()
        trusted_pair = b"+  (vector cpu4-fixed-capture! cpu4-fixed-recheck!)"
        self.assertEqual(delta.count(trusted_pair), 1)
        corrupted = delta.replace(trusted_pair, b"+  (vector #f #f)")
        with self.assertRaisesRegex(ValueError, "overlay digest"):
            COMPOSE(MODULE.read_bytes(), corrupted)
