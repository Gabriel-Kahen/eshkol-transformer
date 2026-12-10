"""Noninstalled uniform-tie tuple and private fault-hook boundaries."""

from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests.e3_private.parse_uniform_observation import MARKER, compare_last_tie, parse_uniform
from tests.e3_private.test_numerical_tuple import frame_bytes, frame_lines


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "tests/e3_private/numerical_package"
UNIFORM = ROOT / "tests/e3_private/uniform_package"


def lines(prefix: Path, suffix: str) -> list[str]:
    return Path(f"{prefix}_{suffix}.txt").read_text().splitlines()


class UniformTupleTest(unittest.TestCase):
    def test_completed_state_marker_and_closed_frame_records(self) -> None:
        records = frame_lines(3)
        for index, row in enumerate(records):
            if "\tZ\t" in row:
                records[index] = row.replace("3f800000", "00000000")
        frame = frame_bytes(records)
        complete = MARKER + frame[:-len(b"E3-NUMERICAL-RUNTIME-PASS\n")] + (
            b"E3CURSOR\t00\t00\nE3-NUMERICAL-RUNTIME-PASS\n"
        )
        observed, roles = parse_uniform(complete, 3, "00")
        self.assertEqual(len(observed["batches"]), 3)
        self.assertEqual(len(roles.splitlines()), 63)
        for malformed in (frame, MARKER + complete, complete + b"extra\n",
                          complete[:-1], complete.replace(b"\t00\t00", b"\t00\t01")):
            with self.subTest(malformed=malformed[-20:]):
                with self.assertRaises(ValueError):
                    parse_uniform(malformed, 3, "00")
        nonzero = complete.replace(b"\tZ\t1,2,256\t00000000",
                                   b"\tZ\t1,2,256\t00000001", 1)
        with self.assertRaisesRegex(ValueError, "uniform Z contains a nonzero"):
            parse_uniform(nonzero, 3, "00")

    def test_last_tie_requires_only_the_correctness_delta(self) -> None:
        normal = {
            "batches": [
                {"ce_f32": ["40b17218"] * 2, "correct_f32": correct,
                 "state_f32": ["40800000", "40000000", total]}
                for correct, total in zip(
                    ["40000000", "40000000", "3f800000"],
                    ["40000000", "40800000", "40a00000"], strict=True)
            ],
            "final": {"metrics_f32": ["40b17218", "40a00000", "43800000", "3f800000"],
                      "counters": [5, 3]},
        }
        mutant = deepcopy(normal)
        for batch in mutant["batches"]:
            batch["correct_f32"] = batch["state_f32"][2] = "00000000"
        mutant["final"]["metrics_f32"][3] = "00000000"
        compare_last_tie(normal, mutant)
        with self.assertRaisesRegex(ValueError, "outside the expected correctness delta"):
            compare_last_tie(normal, normal)
        mutant["batches"][0]["ce_f32"][0] = "3f800000"
        with self.assertRaisesRegex(ValueError, "outside the expected correctness delta"):
            compare_last_tie(normal, mutant)

    def test_uniform_paths_stay_inside_the_closed_package(self) -> None:
        runtime = (ROOT / "tests/e3_private/uniform_runtime.esk").read_text()
        driver = (ROOT / "tests/e3_private/uniform_driver.esk").read_text()
        entry = driver.split("(define (e3-test-run scenario corpus-path)", 1)[1]
        load_paths = "(files-ready (e3-uniform-set-files! (vector-ref checked 2)))"
        self.assertIn("(vector (vector #t 0", runtime)
        for index in range(3, 8):
            self.assertIn(f"(uniform-argument arguments {index})", runtime)
        self.assertNotIn("e3-uniform-set-files!", runtime)
        self.assertNotIn("e3-uniform-set-files!", lines(UNIFORM, "public_exports"))
        self.assertIn("(= (vector-length scenario) 3)", driver)
        self.assertLess(entry.index(load_paths), entry.index("(fixture (e3-test-fixture))"))

    def test_exact_closed_manifest_topology(self) -> None:
        for suffix in (
            "native_objects", "defined_symbols", "public_exports",
            "public_strings", "private_renames",
            "sanitized_added_undefined_symbols", "sanitized_absent_undefined_symbols",
        ):
            self.assertEqual(lines(UNIFORM, suffix), lines(BASE, suffix), suffix)
        self.assertEqual(lines(UNIFORM, "undefined_symbols"), sorted(
            lines(BASE, "undefined_symbols") + [
                "eshkol_display_value", "eshkol_runtime_current_output_fp",
                "eshkol_tail_transfer_slot", "fputc",
            ]))
        source = lines(BASE, "source_closure")
        source[0] = "tests/e3_private/uniform_driver_root.esk"
        source.remove("native/e3_private_driver_root.esk")
        source[-1] = "tests/e3_private/uniform_driver.esk"
        self.assertEqual(lines(UNIFORM, "source_closure"), source)
        native = lines(BASE, "native_source_closure")
        native[native.index("tests/e3_private/numerical_bridge.c")] = (
            "tests/e3_private/uniform_bridge.c"
        )
        self.assertEqual(lines(UNIFORM, "native_source_closure"), native)
        self.assertEqual(lines(UNIFORM, "archive_members"),
                         ["e3_uniform_package.o"])
        self.assertIn("native/i2_wave2_root.esk", source)
        self.assertIn("native/i2_wave2_package_bridge.c", native)

    def test_exact_tuple_and_mixed_rejection(self) -> None:
        policy = ROOT / "scripts/e3-private-package-policy.sh"
        script = '''
PROJECT_ROOT=$1
raw_private_root=$2
raw_package_bridge=$3
raw_package_renames=$4
raw_public_exports=$5
raw_include_dirs=("${PROJECT_ROOT}/internal/p1/lib" "${PROJECT_ROOT}/internal/c1/lib" "${PROJECT_ROOT}/internal/t1/lib" "${PROJECT_ROOT}/src" "${PROJECT_ROOT}/internal/d2/lib" "${PROJECT_ROOT}/internal/e3/lib")
die() { printf '%s\\n' "$*" >&2; exit 77; }
source "$6"
printf '%s\\n' "$e3_tuple_kind"
'''
        root = ROOT / "tests/e3_private/uniform_driver_root.esk"
        bridge = ROOT / "tests/e3_private/uniform_bridge.c"
        renames = Path(f"{UNIFORM}_private_renames.txt")
        exports = Path(f"{UNIFORM}_public_exports.txt")

        def choose(*, bridge_path: Path = bridge, export_path: Path = exports):
            return subprocess.run(
                ["bash", "-c", script, "bash", str(ROOT), str(root),
                 str(bridge_path), str(renames), str(export_path), str(policy)],
                capture_output=True, text=True, check=False,
            )

        accepted = choose()
        self.assertEqual((accepted.returncode, accepted.stdout), (0, "uniform\n"),
                         accepted.stderr)
        for mismatch in (choose(bridge_path=ROOT / "native/e3_private_bridge.c"),
                         choose(export_path=Path(f"{BASE}_public_exports.txt"))):
            self.assertEqual(mismatch.returncode, 77)
            self.assertIn("mixed", mismatch.stderr)

    def test_stage_and_test_hook_scope(self) -> None:
        helper = ROOT / "scripts/e3-generated-source-stage.sh"
        with tempfile.TemporaryDirectory(prefix="e3-uniform-gate-") as temporary:
            gate = Path(temporary)
            stage = gate / ".e3-uniform.ABC123"
            stage.mkdir()

            def select(path: Path):
                return subprocess.run(
                    ["bash", "-c", 'source "$1"; e3_uniform_generated_stage "$2"',
                     "bash", str(helper), str(path)], capture_output=True,
                    text=True, check=False,
                )

            good = select(stage / "e3_uniform_package.o")
            self.assertEqual((good.returncode, good.stdout),
                             (0, str(gate / ".e3-uniform-generated") + "\n"),
                             good.stderr)
            self.assertNotEqual(select(stage / "e3_numerical_package.o").returncode, 0)
            (gate / ".e3-uniform-generated").symlink_to(stage, target_is_directory=True)
            self.assertNotEqual(select(stage / "e3_uniform_package.o").returncode, 0)
        builder = (ROOT / "scripts/build-e1b-consumer.sh").read_text()
        metrics = (ROOT / "native/e3_evaluation_metrics_provider.c").read_text()
        bridge = (ROOT / "tests/e3_private/uniform_bridge.c").read_text()
        self.assertIn('"${e3_tuple_kind}" == uniform', builder)
        self.assertIn("-DET_F32_TENSOR_TESTING", builder)
        self.assertIn("-DET_E3_UNIFORM_LAST_TIE_TEST", builder)
        self.assertIn("#ifdef ET_E3_UNIFORM_LAST_TIE_TEST", metrics)
        for hook in ("et_i2_test_live_builder_counts_v1",
                     "et_i2_test_retired_builder_counts_v1",
                     "et_i2_test_decode_builder_control_bytes_v1"):
            self.assertIn(hook, bridge)
        for hook in ("et_i2_test_fail_alloc_after_v1",
                     "et_i2_test_reset_allocator_v1"):
            self.assertIn(hook, (ROOT / "tests/e3_private/uniform_driver.esk").read_text())


if __name__ == "__main__":
    unittest.main()
