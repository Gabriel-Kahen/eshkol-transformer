from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from tests.ci.topology import check

ROOT = Path(__file__).resolve().parents[2]
CI = ".github/workflows/ci.yml"
ACCEPTANCE = ".github/workflows/acceptance.yml"
ENGINE = ".github/workflows/full-coverage.yml"


class TopologyTests(unittest.TestCase):
    def test_current_complete_graph(self):
        self.assertEqual(check(ROOT), 29)

    def test_wave5_aot_inventory_and_failure_propagation(self):
        engine = (ROOT / ENGINE).read_text()
        make = (ROOT / "Makefile").read_text()
        ci_script = (ROOT / "scripts/test-wave5-aot-ci.sh").read_text()
        entry = ("          - suite: wave5-aot\n"
                 "            test_target: test-ci-wave5-aot-after-build\n"
                 "            timeout: 90\n")
        command = "/usr/bin/bash scripts/test-wave5-aot-ci.sh"
        mutations = [
            (ENGINE, engine, entry, ""),
            (ENGINE, engine, entry, entry + entry),
            (ENGINE, engine, entry, entry.replace("timeout: 90", "timeout: 3")),
            (ENGINE, engine, entry, entry + "            if: false\n"),
            ("Makefile", make, command, ":"),
            ("Makefile", make, command, command + " || true"),
            ("Makefile", make, "test-wave5-aot:\n", "test-wave5-aot: build\n"),
            ("Makefile", make, "/usr/bin/bash scripts/test-t2-trainer.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-data4-pipeline.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-beam-search.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-constrained-decode.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-paged-kv.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-spec-decode.sh", ":"),
            ("tests/ci/evidence.py", (ROOT / "tests/ci/evidence.py").read_text(),
             '    "wave5-aot",\n', ""),
            ("scripts/test-wave5-aot-ci.sh", ci_script, "set -euo pipefail", "set -e"),
            ("scripts/test-wave5-aot-ci.sh", ci_script,
             "scripts/test-t2-trainer.sh\n", ""),
            ("scripts/test-wave5-aot-ci.sh", ci_script,
             "scripts/test-data4-pipeline.sh\n", ""),
            ("scripts/test-wave5-aot-ci.sh", ci_script,
             "scripts/test-beam-search.sh\n", ""),
            ("scripts/test-wave5-aot-ci.sh", ci_script,
             "scripts/test-constrained-decode.sh\n", ""),
            ("scripts/test-wave5-aot-ci.sh", ci_script,
             "scripts/test-paged-kv.sh\n", ""),
            ("scripts/test-wave5-aot-ci.sh", ci_script,
             "scripts/test-spec-decode.sh\n", ""),
            ("scripts/test-wave5-aot-ci.sh", ci_script,
             "WAVE5-AOT-CI-PASS: gates=%d",
             "WAVE5-AOT-CI-SKIPPED: gates=%d"),
            ("scripts/test-wave5-aot-ci.sh", ci_script,
             '/usr/bin/bash "${root}/${gate}"',
             '/usr/bin/bash "${root}/${gate}" || true'),
        ]
        for path, text, before, after in mutations:
            with self.subTest(path=path, mutation=before):
                self.assertIn(before, text)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {path: text.replace(before, after)})

        failed = "test-wave5-aot-ci.sh"
        for target in ("test-after-build", "test-acceptance-predecessors-after-build",
                       "test-ci-wave5-aot-after-build", "test-wave5-aot"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Makefile").write_text(make)
                (root / "scripts").mkdir()
                for name in set(re.findall(r"scripts/([a-zA-Z0-9_.-]+\.sh)", make)):
                    (root / "scripts" / name).write_text(
                        "#!/usr/bin/bash\necho " + name + " >> called\n" +
                        ("exit 73\n" if name == failed else "exit 0\n"))
                result = subprocess.run(["make", target], cwd=root, capture_output=True,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Error 73", result.stderr)
                calls = (root / "called").read_text().splitlines()
                self.assertEqual(calls[-1], failed)
                self.assertEqual(calls.count(failed), 1)

    def test_wave5_native_inventory_and_failure_propagation(self):
        engine = (ROOT / ENGINE).read_text()
        make = (ROOT / "Makefile").read_text()
        ci_script = (ROOT / "scripts/test-wave5-native-ci.sh").read_text()
        entry = ("          - suite: wave5-native\n"
                 "            test_target: test-ci-wave5-after-build\n"
                 "            timeout: 75\n")
        command = "/usr/bin/bash scripts/test-wave5-native-ci.sh"
        mutations = [
            (ENGINE, engine, entry, ""),
            (ENGINE, engine, entry, entry + entry),
            (ENGINE, engine, entry, entry.replace("timeout: 75", "timeout: 3")),
            (ENGINE, engine, entry, entry + "            if: false\n"),
            (ENGINE, engine, "MOD5_ASAN_DETECT_LEAKS: '1'", "MOD5_ASAN_DETECT_LEAKS: '0'"),
            (ENGINE, engine, "DIST5_ASAN_DETECT_LEAKS: '1'", "DIST5_ASAN_DETECT_LEAKS: '0'"),
            (ENGINE, engine, "EVAL5_ASAN_DETECT_LEAKS: '1'", "EVAL5_ASAN_DETECT_LEAKS: '0'"),
            ("Makefile", make, command, ":"),
            ("Makefile", make, command, command + " || true"),
            ("Makefile", make, "test-wave5-native:\n", "test-wave5-native: build\n"),
            ("Makefile", make, "/usr/bin/bash scripts/test-mod5-width16-storage-copy.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-dist5-weighted-o2.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-dist5-ac4-mp4-o2.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-eval5-g3c4-live-mc.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-eval5-io5-quant-mod5.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-io5-quant.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-io5-quant-mod5-o2-continue.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-data4-quality-t2-native.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-spec-mod5-gqa-paged.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-paged-kv-mod5-gqa.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-paged-kv-constrained-beam.sh", ":"),
            ("tests/ci/evidence.py", (ROOT / "tests/ci/evidence.py").read_text(),
             '    "wave5-native",\n', ""),
            ("scripts/test-wave5-native-ci.sh", ci_script, "set -euo pipefail", "set -e"),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             "scripts/test-dist5-weighted-o2.sh\n", ""),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             "scripts/test-dist5-ac4-mp4-o2.sh\n", ""),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             "scripts/test-eval5.sh\n", ""),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             "scripts/test-eval5-io5-quant-mod5.sh\n", ""),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             "scripts/test-io5-quant-mod5-o2-continue.sh\n", ""),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             "scripts/test-data4-quality-t2-native.sh\n", ""),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             "scripts/test-spec-mod5-gqa-paged.sh\n", ""),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             "scripts/test-paged-kv-mod5-gqa.sh\n", ""),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             "scripts/test-paged-kv-constrained-beam.sh\n", ""),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             "WAVE5-NATIVE-CI-PASS: gates=%d",
             "WAVE5-NATIVE-CI-SKIPPED: gates=%d"),
            ("scripts/test-wave5-native-ci.sh", ci_script,
             '/usr/bin/bash "${root}/${gate}"',
             '/usr/bin/bash "${root}/${gate}" || true'),
        ]
        for path, text, before, after in mutations:
            with self.subTest(path=path, mutation=before):
                self.assertIn(before, text)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {path: text.replace(before, after)})

        failed = "test-wave5-native-ci.sh"
        for target in ("test-after-build", "test-acceptance-predecessors-after-build",
                       "test-ci-wave5-after-build", "test-wave5-native"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Makefile").write_text(make)
                (root / "scripts").mkdir()
                for name in set(re.findall(r"scripts/([a-zA-Z0-9_.-]+\.sh)", make)):
                    (root / "scripts" / name).write_text(
                        "#!/usr/bin/bash\necho " + name + " >> called\n" +
                        ("exit 73\n" if name == failed else "exit 0\n"))
                result = subprocess.run(["make", target], cwd=root, capture_output=True,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Error 73", result.stderr)
                calls = (root / "called").read_text().splitlines()
                self.assertEqual(calls[-1], failed)
                self.assertEqual(calls.count(failed), 1)

    def test_wave4_foundations_inventory_and_failure_propagation(self):
        engine = (ROOT / ENGINE).read_text()
        make = (ROOT / "Makefile").read_text()
        ci_script = (ROOT / "scripts/test-wave4-foundations-ci.sh").read_text()
        entry = ("          - suite: wave4-foundations\n"
                 "            test_target: test-ci-wave4-after-build\n"
                 "            timeout: 75\n")
        command = "/usr/bin/bash scripts/test-wave4-foundations-ci.sh"
        mutations = [
            (ENGINE, engine, entry, ""),
            (ENGINE, engine, entry, entry + entry),
            (ENGINE, engine, entry, entry.replace("timeout: 75", "timeout: 3")),
            (ENGINE, engine, entry, entry + "            if: false\n"),
            (ENGINE, engine, "MP4_ASAN_DETECT_LEAKS: '1'", "MP4_ASAN_DETECT_LEAKS: '0'"),
            (ENGINE, engine, "AC4_ASAN_DETECT_LEAKS: '1'", "AC4_ASAN_DETECT_LEAKS: '0'"),
            (ENGINE, engine, "AMD4_ASAN_DETECT_LEAKS: '1'", "AMD4_ASAN_DETECT_LEAKS: '0'"),
            (ENGINE, engine, "AMD4_TEST_LOADER_FIXTURES: '1'", "AMD4_TEST_LOADER_FIXTURES: '0'"),
            (ENGINE, engine,
             "fetch-depth: ${{ matrix.suite == 'wave4-foundations' && '0' || '1' }}",
             "fetch-depth: 1"),
            ("Makefile", make, command, ":"),
            ("Makefile", make, command, command + " || true"),
            ("Makefile", make, "test-wave4-foundations:\n", "test-wave4-foundations: build\n"),
            ("Makefile", make, "/usr/bin/bash scripts/test-mp4-mod5-o2.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-ac4-o2-replay.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-ac4-mp4-o2.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-pa4.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-pa4-wider-m3t-o2.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/test-pa4-wider-mod5-o2.sh", ":"),
            ("tests/ci/evidence.py", (ROOT / "tests/ci/evidence.py").read_text(),
             '    "wave4-foundations",\n', ""),
            ("scripts/test-wave4-foundations-ci.sh", ci_script, "set -euo pipefail", "set -e"),
            ("scripts/test-wave4-foundations-ci.sh", ci_script,
             "scripts/test-ac4-mp4-o2.sh\n", ""),
            ("scripts/test-wave4-foundations-ci.sh", ci_script,
             "scripts/test-pa4.sh\n", ""),
            ("scripts/test-wave4-foundations-ci.sh", ci_script,
             "scripts/test-pa4-wider-m3t-o2.sh\n", ""),
            ("scripts/test-wave4-foundations-ci.sh", ci_script,
             "scripts/test-pa4-wider-mod5-o2.sh\n", ""),
            ("scripts/test-wave4-foundations-ci.sh", ci_script,
             "scripts/test-amd4.sh\n", ""),
            ("scripts/test-wave4-foundations-ci.sh", ci_script,
             "WAVE4-FOUNDATIONS-CI-PASS: gates=%d",
             "WAVE4-FOUNDATIONS-CI-SKIPPED: gates=%d"),
            ("scripts/test-wave4-foundations-ci.sh", ci_script,
             '/usr/bin/bash "${root}/${gate}"',
             '/usr/bin/bash "${root}/${gate}" || true'),
        ]
        for path, text, before, after in mutations:
            with self.subTest(path=path, mutation=before):
                self.assertIn(before, text)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {path: text.replace(before, after)})

        failed = "test-wave4-foundations-ci.sh"
        for target in ("test-after-build", "test-acceptance-predecessors-after-build",
                       "test-ci-wave4-after-build", "test-wave4-foundations"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Makefile").write_text(make)
                (root / "scripts").mkdir()
                for name in set(re.findall(r"scripts/([a-zA-Z0-9_.-]+\.sh)", make)):
                    (root / "scripts" / name).write_text(
                        "#!/usr/bin/bash\necho " + name + " >> called\n" +
                        ("exit 73\n" if name == failed else "exit 0\n"))
                result = subprocess.run(["make", target], cwd=root, capture_output=True,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Error 73", result.stderr)
                calls = (root / "called").read_text().splitlines()
                self.assertEqual(calls[-1], failed)
                self.assertEqual(calls.count(failed), 1)

    def test_g3g_manual_public_inventory_and_failure_propagation(self):
        engine = (ROOT / ENGINE).read_text()
        make = (ROOT / "Makefile").read_text()
        ci_script = (ROOT / "scripts/test-g3g-manual-ci.sh").read_text()
        public_script = (ROOT / "scripts/test-g3g-manual-public.sh").read_text()
        entry = ("          - suite: g3g-manual-public\n"
                 "            test_target: test-ci-g3g-manual-after-build\n"
                 "            timeout: 120\n")
        command = "/usr/bin/bash scripts/test-g3g-manual-ci.sh --host"
        mutations = [
            (ENGINE, engine, entry, ""),
            (ENGINE, engine, entry, entry + entry),
            (ENGINE, engine, entry, entry.replace("timeout: 120", "timeout: 3")),
            (ENGINE, engine, entry, entry + "            if: false\n"),
            ("Makefile", make, command, ":"),
            ("Makefile", make, command, command + " || true"),
            ("Makefile", make, command, "/usr/bin/bash scripts/test-g3g-manual-ci.sh"),
            ("tests/ci/evidence.py", (ROOT / "tests/ci/evidence.py").read_text(),
             '    "g3g-manual-public",\n', ""),
            ("scripts/test-g3g-manual-ci.sh", ci_script, "verify_toolchain", ":"),
            ("scripts/test-g3g-manual-ci.sh", ci_script,
             "G3-G manual CI --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST",
             "G3-G manual host override allowed"),
            ("scripts/test-g3g-manual-ci.sh", ci_script,
             "${RUNNER_TEMP:-${TMPDIR:-/tmp}}", "/tmp"),
            ("scripts/test-g3g-manual-ci.sh", ci_script,
             'mktemp -d "${workspace_root}/.deps/eshkol-g3g-manual-ci-cache.XXXXXX"',
             'mktemp -d "/tmp/eshkol-g3g-manual-ci-cache.XXXXXX"'),
            ("scripts/test-g3g-manual-ci.sh", ci_script,
             'G3G_MANUAL_AOT_CACHE_DIR="${host_cache_dir}"',
             'G3G_MANUAL_AOT_CACHE_DIR="/tmp/cache"'),
            ("scripts/test-g3g-manual-ci.sh", ci_script,
             "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
             "ignored-warning"),
            ("scripts/test-g3g-manual-ci.sh", ci_script,
             "G3G-MANUAL-PUBLIC-PASS",
             "G3G-MANUAL-PUBLIC-SKIPPED"),
            ("scripts/test-g3g-manual-public.sh", public_script,
             'XDG_CACHE_HOME="${g3g_cache_dir}"',
             'XDG_CACHE_HOME="${g3g_evidence}/cache"'),
            ("scripts/test-g3g-manual-public.sh", public_script,
             "ESHKOL_ARENA_POISON=1",
             "ESHKOL_ARENA_POISON=0"),
            ("scripts/test-g3g-manual-public.sh", public_script,
             "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
             "ignored-warning"),
        ]
        for path, text, before, after in mutations:
            with self.subTest(path=path, mutation=before):
                self.assertIn(before, text)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {path: text.replace(before, after)})

        failed = "test-g3g-manual-ci.sh"
        for target in ("test-after-build", "test-acceptance-predecessors-after-build",
                       "test-ci-g3g-manual-after-build"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Makefile").write_text(make)
                (root / "scripts").mkdir()
                for name in set(re.findall(r"scripts/([a-zA-Z0-9_.-]+\.sh)", make)):
                    (root / "scripts" / name).write_text(
                        "#!/usr/bin/bash\necho " + name + " \"$*\" >> called\n" +
                        ("exit 73\n" if name == failed else "exit 0\n"))
                result = subprocess.run(["make", target], cwd=root, capture_output=True,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Error 73", result.stderr)
                calls = (root / "called").read_text().splitlines()
                self.assertEqual(calls[-1], f"{failed} --host")
                self.assertEqual(
                    sum(1 for line in calls if line.startswith(failed)), 1
                )

    def test_g3g_p2g2_public_inventory_and_failure_propagation(self):
        engine = (ROOT / ENGINE).read_text()
        make = (ROOT / "Makefile").read_text()
        ci_script = (ROOT / "scripts/test-g3g-p2g2-ci.sh").read_text()
        public_script = (ROOT / "scripts/test-g3g-p2g2-public.sh").read_text()
        cli_script = (ROOT / "scripts/test-cli3-p2g2-generate.sh").read_text()
        entry = ("          - suite: g3g-p2g2-public\n"
                 "            test_target: test-ci-g3g-p2g2-after-build\n"
                 "            timeout: 90\n")
        command = "/usr/bin/bash scripts/test-g3g-p2g2-ci.sh --host"
        mutations = [
            (ENGINE, engine, entry, ""),
            (ENGINE, engine, entry, entry + entry),
            (ENGINE, engine, entry, entry.replace("timeout: 90", "timeout: 3")),
            (ENGINE, engine, entry, entry + "            if: false\n"),
            ("Makefile", make, command, ":"),
            ("Makefile", make, command, command + " || true"),
            ("Makefile", make, command, "/usr/bin/bash scripts/test-g3g-p2g2-ci.sh"),
            ("tests/ci/evidence.py", (ROOT / "tests/ci/evidence.py").read_text(),
             '    "g3g-p2g2-public",\n', ""),
            ("scripts/test-g3g-p2g2-ci.sh", ci_script, "verify_toolchain", ":"),
            ("scripts/test-g3g-p2g2-ci.sh", ci_script,
             "G3-G P2/G2 CI --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST",
             "G3-G host override allowed"),
            ("scripts/test-g3g-p2g2-ci.sh", ci_script,
             "${RUNNER_TEMP:-${TMPDIR:-/tmp}}", "/tmp"),
            ("scripts/test-g3g-p2g2-ci.sh", ci_script,
             'mktemp -d "${workspace_root}/.deps/eshkol-g3g-p2g2-ci-cache.XXXXXX"',
             'mktemp -d "/tmp/eshkol-g3g-p2g2-ci-cache.XXXXXX"'),
            ("scripts/test-g3g-p2g2-ci.sh", ci_script,
             'G3G_P2G2_AOT_CACHE_DIR="${host_cache_dir}"',
             'G3G_P2G2_AOT_CACHE_DIR="/tmp/cache"'),
            ("scripts/test-g3g-p2g2-ci.sh", ci_script,
             "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
             "ignored-warning"),
            ("scripts/test-g3g-p2g2-ci.sh", ci_script,
             "G3G-P2G2-PUBLIC-PASS: checks=243",
             "G3G-P2G2-PUBLIC-SKIPPED"),
            ("scripts/test-g3g-p2g2-ci.sh", ci_script,
             "CLI3-P2G2-GENERATE-PASS: positive=22 negative=48",
             "CLI3-P2G2-GENERATE-SKIPPED"),
            ("scripts/test-g3g-p2g2-public.sh", public_script,
             'XDG_CACHE_HOME="${g3g_cache_dir}"',
             'XDG_CACHE_HOME="${g3g_evidence}/cache"'),
            ("scripts/test-g3g-p2g2-public.sh", public_script,
             "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1",
             "ASAN_OPTIONS=detect_leaks=0:halt_on_error=1"),
            ("scripts/test-cli3-p2g2-generate.sh", cli_script,
             'XDG_CACHE_HOME="${cli_cache_dir}"',
             'XDG_CACHE_HOME="${cli_evidence}/cache"'),
            ("scripts/test-cli3-p2g2-generate.sh", cli_script,
             'env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"',
             'env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"'),
        ]
        for path, text, before, after in mutations:
            with self.subTest(path=path, mutation=before):
                self.assertIn(before, text)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {path: text.replace(before, after)})

        failed = "test-g3g-p2g2-ci.sh"
        for target in ("test-after-build", "test-acceptance-predecessors-after-build",
                       "test-ci-g3g-p2g2-after-build"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Makefile").write_text(make)
                (root / "scripts").mkdir()
                for name in set(re.findall(r"scripts/([a-zA-Z0-9_.-]+\.sh)", make)):
                    (root / "scripts" / name).write_text(
                        "#!/usr/bin/bash\necho " + name + " \"$*\" >> called\n" +
                        ("exit 73\n" if name == failed else "exit 0\n"))
                result = subprocess.run(["make", target], cwd=root, capture_output=True,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Error 73", result.stderr)
                calls = (root / "called").read_text().splitlines()
                self.assertEqual(calls[-1], f"{failed} --host")
                self.assertEqual(
                    sum(1 for line in calls if line.startswith(failed)), 1
                )

    def test_tr3_public_installed_inventory_and_failure_propagation(self):
        engine = (ROOT / ENGINE).read_text()
        make = (ROOT / "Makefile").read_text()
        script = (ROOT / "scripts/test-tr3-public-installed-linked.sh").read_text()
        entry = ("          - suite: tr3-public-installed\n"
                 "            test_target: test-ci-tr3-public-after-build\n"
                 "            timeout: 120\n")
        command = "/usr/bin/bash scripts/test-tr3-public-installed-linked.sh --host"
        mutations = [
            (ENGINE, engine, entry, ""),
            (ENGINE, engine, entry, entry + entry),
            (ENGINE, engine, entry, entry.replace("timeout: 120", "timeout: 3")),
            (ENGINE, engine, entry, entry + "            if: false\n"),
            (ENGINE, engine, " || matrix.suite == 'tr3-public-installed'", ""),
            ("Makefile", make, command, ":"),
            ("Makefile", make, command, command + " || true"),
            ("Makefile", make, command, "/usr/bin/bash scripts/test-tr3-public-installed-linked.sh"),
            ("tests/ci/evidence.py", (ROOT / "tests/ci/evidence.py").read_text(),
             '    "tr3-public-installed",\n', ""),
            ("scripts/test-tr3-public-installed-linked.sh", script, "verify_toolchain", ":"),
            ("scripts/test-tr3-public-installed-linked.sh", script,
             "TR3 public installed --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST",
             "TR3 host override allowed"),
            ("scripts/test-tr3-public-installed-linked.sh", script,
             "${RUNNER_TEMP:-${TMPDIR:-/tmp}}", "/tmp"),
            ("scripts/test-tr3-public-installed-linked.sh", script,
             'mktemp -d "${workspace_root}/.deps/eshkol-tr3-public-cache.XXXXXX"',
             'mktemp -d "/tmp/eshkol-tr3-public-cache.XXXXXX"'),
            ("scripts/test-tr3-public-installed-linked.sh", script,
             'TR3_WORK_CACHE="${host_cache_dir}"',
             'TR3_WORK_CACHE="${evidence}/cache"'),
            ("scripts/test-tr3-public-installed-linked.sh", script,
             "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
             "ignored-warning"),
            ("scripts/test-tr3-public-installed-linked.sh", script,
             "ESHKOL_ARENA_POISON=1", "ESHKOL_ARENA_POISON=0"),
            ("scripts/test-tr3-public-installed-linked.sh", script,
             "tests.tr3_public_installed.check_unequal_reference",
             "tests.tr3_public_installed.disabled_reference"),
            ("scripts/test-tr3-public-installed-linked.sh", script,
             "tests.tr3_public_installed.check_one_batch_overfit",
             "tests.tr3_public_installed.disabled_overfit"),
            ("scripts/test-tr3-public-installed-linked.sh", script,
             "tests.tr3_public_installed.check_heldout",
             "tests.tr3_public_installed.disabled_heldout"),
            ("scripts/test-tr3-public-installed-linked.sh", script,
             "TR3-PUBLIC-FRESH-RESUME-PASS", "TR3-PUBLIC-FRESH-RESUME-SKIPPED"),
        ]
        for path, text, before, after in mutations:
            with self.subTest(path=path, mutation=before):
                self.assertIn(before, text)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {path: text.replace(before, after)})

        failed = "test-tr3-public-installed-linked.sh"
        for target in ("test-after-build", "test-acceptance-predecessors-after-build",
                       "test-ci-tr3-public-after-build"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Makefile").write_text(make)
                (root / "scripts").mkdir()
                for name in set(re.findall(r"scripts/([a-zA-Z0-9_.-]+\.sh)", make)):
                    (root / "scripts" / name).write_text(
                        "#!/usr/bin/bash\necho " + name + " \"$*\" >> called\n" +
                        ("exit 73\n" if name == failed else "exit 0\n"))
                result = subprocess.run(["make", target], cwd=root, capture_output=True,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Error 73", result.stderr)
                calls = (root / "called").read_text().splitlines()
                self.assertEqual(calls[-1], f"{failed} --host")
                self.assertEqual(
                    sum(1 for line in calls if line.startswith(failed)), 1
                )

    def test_data4_inventory_and_failure_propagation(self):
        engine = (ROOT / ENGINE).read_text()
        make = (ROOT / "Makefile").read_text()
        entry = ("          - suite: data4-corpus\n"
                 "            test_target: test-ci-data4-after-build\n"
                 "            timeout: 75\n")
        source = "/usr/bin/bash scripts/test-data4-source.sh"
        command = "/usr/bin/bash scripts/test-data4-native.sh"
        mutations = [
            (ENGINE, engine, entry, ""),
            (ENGINE, engine, entry, entry + entry),
            (ENGINE, engine, entry, entry.replace("timeout: 75", "timeout: 3")),
            (ENGINE, engine, entry, entry + "            if: false\n"),
            ("Makefile", make, source, ":"),
            ("Makefile", make, source, source + " || true"),
            ("Makefile", make, source + "\n\t" + command,
             command + "\n\t" + source),
            ("Makefile", make, command, ":"),
            ("Makefile", make, command, command + " || true"),
            ("tests/ci/evidence.py", (ROOT / "tests/ci/evidence.py").read_text(),
             '    "data4-corpus",\n', ""),
        ]
        for path, text, before, after in mutations:
            with self.subTest(path=path, mutation=after):
                self.assertIn(before, text)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {path: text.replace(before, after)})

        for failed in ("test-data4-source.sh", "test-data4-native.sh"):
            for target in ("test-after-build", "test-acceptance-predecessors-after-build",
                           "test-ci-data4-after-build"):
                with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    (root / "Makefile").write_text(make)
                    (root / "scripts").mkdir()
                    for name in set(re.findall(r"scripts/([a-zA-Z0-9_.-]+\.sh)", make)):
                        (root / "scripts" / name).write_text(
                            "#!/usr/bin/bash\necho " + name + " >> called\n" +
                            ("exit 73\n" if name == failed else "exit 0\n"))
                    result = subprocess.run(["make", target], cwd=root, capture_output=True,
                                            text=True, check=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Error 73", result.stderr)
                    calls = (root / "called").read_text().splitlines()
                    self.assertEqual(calls.count(failed), 1)
                    self.assertEqual(calls[-1], failed)

    def test_workflow_mutations_rejected(self):
        mutations = [
            (ENGINE, 'make "${{ matrix.test_target }}"', 'make "${{ matrix.test_target }}" || true'),
            (ENGINE, "make clean && make build", "make build"),
            (ENGINE, "timeout: 105", "timeout: 75"),
            (ENGINE, "timeout: 240", "timeout: 75"),
            (ENGINE, "suite: parameter-state\n            test_target: test-ci-parameters-after-build\n            timeout: 120",
             "suite: parameter-state\n            test_target: test-ci-parameters-after-build\n            timeout: 75"),
            (ENGINE, "A0_COMPILER_TIMEOUT_SECONDS: '60'", "A0_COMPILER_TIMEOUT_SECONDS: '600'"),
            (ENGINE, "P1_COMPILER_TIMEOUT_SECONDS: ${{ matrix.suite == 'parameter-state' && '1200' || '900' }}",
             "P1_COMPILER_TIMEOUT_SECONDS: '1200'"),
            (ENGINE, "P1_TWO_COMPILERS: ${{ matrix.suite == 'parameter-state' && 'auto' || '0' }}",
             "P1_TWO_COMPILERS: 'auto'"),
            (ENGINE, "P1_LSAN: '1'", "P1_LSAN: '0'"),
            (ENGINE, "L3S_ASAN_DETECT_LEAKS: '1'", "L3S_ASAN_DETECT_LEAKS: '0'"),
            (ENGINE, "G3S_ASAN_DETECT_LEAKS: '1'", "G3S_ASAN_DETECT_LEAKS: '0'"),
            (ENGINE, "K2_ASAN_DETECT_LEAKS: '1'", "K2_ASAN_DETECT_LEAKS: '0'"),
            (ENGINE, "if: matrix.suite == 'native-numerics'", "if: false"),
            (ENGINE, 'test "$SUITES_RESULT" = success', ': "$SUITES_RESULT"'),
            (ENGINE, "fail-fast: false", "fail-fast: true"),
            (ENGINE, "runs-on: ubuntu-22.04", "runs-on: ubuntu-latest"),
            (ENGINE, "python-version: '3.14.6'", "python-version: '3.14'"),
            (ENGINE, "ESHKOL_JOBS: '2'", "ESHKOL_JOBS: '20'"),
            (ENGINE, "actions/cache@0057852bfaa89a56745cba8c7296529d2fc39830", "actions/cache@main"),
            (ENGINE, "actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1", "actions/setup-python@main"),
            (ENGINE, "test-ci-c2-load-after-build", "test-ci-c2-save-after-build"),
            (ENGINE, "scripts/ci-build-prerequisites.sh", "scripts/build.sh"),
            (CI, 'test "$TOPOLOGY_RESULT" = success', ': "$TOPOLOGY_RESULT"'),
            (CI, "needs: [topology, blocking]", "needs: topology"),
            (CI, "  workflow_dispatch:\n", ""),
            (CI, "full:success|docs:skipped|reused:skipped", "full:success|full:failure|docs:skipped|reused:skipped"),
            (CI, "evidence.py select-push", "evidence.py select-push || true"),
            (CI, "--push --base", "--base"),
            (CI, "${{ github.event.before }}", "${{ github.sha }}"),
            (CI, "  actions: read\n", ""),
            (CI, "  pull-requests: read\n", ""),
            (CI, "push:false:false:true", "push:false:false:false"),
            (CI, "${{ steps.evidence.outputs.docs_verified }}", "true"),
            (ENGINE, "test-ci-optimizer-after-build", "test-ci-core-after-build"),
            (ACCEPTANCE, 'test "$SELECTION_RESULT" = success', ': "$SELECTION_RESULT"'),
            (ACCEPTANCE, "true:skipped|false:success", "true:skipped|false:success|false:failure"),
            (ACCEPTANCE, "needs.select.outputs.reused == 'false'", "false"),
            (ACCEPTANCE, "evidence.py select", "evidence.py select || true"),
            (ACCEPTANCE, "  actions: read\n", ""),
            (ACCEPTANCE, "uses: ./.github/workflows/full-coverage.yml", "uses: ./.github/workflows/other.yml"),
        ]
        for path, before, after in mutations:
            with self.subTest(path=path, mutation=before):
                text = (ROOT / path).read_text()
                self.assertIn(before, text)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {path: text.replace(before, after, 1)})

    def test_io5_reference_and_aggregation_cannot_be_skipped_or_weakened(self):
        mutations = [
            (ENGINE, "  io5-gguf:\n", "  ignored-io5:\n"),
            (ENGINE, "name: Supported suite / io5-gguf", "name: Optional IO5"),
            (ENGINE, "    timeout-minutes: 10\n", "    timeout-minutes: 10\n    if: false\n"),
            (ENGINE, "name: Select pinned IO5 Python", "name: Select pinned IO5 Python\n        if: false"),
            (ENGINE, "name: Select pinned IO5 Python", "run: make build\n      - name: Select pinned IO5 Python"),
            (ENGINE, '-r tests/io5/requirements-gguf-reference.lock', '-r tests/io5/requirements-reference.lock'),
            (ENGINE, 'IO5_GGUF_REFERENCE_PYTHON="$RUNNER_TEMP/io5-reference/bin/python" \\',
             'IO5_GGUF_REFERENCE_PYTHON="" \\'),
            (ENGINE, 'IO5_GGUF_NATIVE_REQUIRED=1 \\', 'IO5_GGUF_NATIVE_REQUIRED=0 \\'),
            (ENGINE, 'IO5_GGUF_NATIVE_PREFIX="$RUNNER_TEMP/io5-ggml/prefix" \\',
             'IO5_GGUF_NATIVE_PREFIX="" \\'),
            (ENGINE, 'IO5_GGML_SOURCE_ARCHIVE="$RUNNER_TEMP/io5-ggml/ggml.tar.gz" \\',
             'IO5_GGML_SOURCE_ARCHIVE="" \\'),
            (ENGINE, 'IO5_GGUF_NATIVE_CC=clang-21 \\',
             'IO5_GGUF_NATIVE_CC=cc \\'),
            (ENGINE, 'IO5_GGUF_NATIVE_CXX=clang++-21 make test-io5-gguf',
             'IO5_GGUF_NATIVE_CXX=c++ make test-io5-gguf'),
            (ENGINE, 'scripts/prepare-io5-ggml-native.sh "$RUNNER_TEMP/io5-ggml" clang-21 clang++-21 21.1.8',
             'scripts/prepare-io5-ggml-native.sh "$RUNNER_TEMP/io5-ggml" cc c++ 21.1.8'),
            (ENGINE, 'make test-io5-gguf', 'make test-io5-gguf || true'),
            (ENGINE, "needs: [suites, io5-gguf]", "needs: suites"),
            (ENGINE, '${{ needs.io5-gguf.result }}', '${{ needs.suites.result }}'),
            (ENGINE, 'test "$IO5_RESULT" = success', ': "$IO5_RESULT"'),
            ("Makefile", "test-io5-gguf:\n", "test-io5-gguf: build\n"),
            ("Makefile", "/usr/bin/bash scripts/test-io5-gguf.sh", ":"),
            ("scripts/test-io5-gguf.sh", "bash scripts/test-io5.sh", ":"),
            ("scripts/test-io5-gguf.sh", "bash scripts/build-io5-quant.sh", ":"),
            ("scripts/test-io5-gguf.sh", "export IO5_QUANT_REQUIRED=1", "export IO5_QUANT_REQUIRED=0"),
            ("scripts/test-io5-gguf.sh", "bash scripts/test-io5-q8-ggml-decoder.sh", ":"),
            ("scripts/test-io5.sh", "-p 'test_*.py'", "-p 'test_gguf*.py'"),
            ("tests/io5/test_model_mapping.py", "class ModelMappingTests(unittest.TestCase):",
             "class DisabledMappingTests(unittest.TestCase):"),
            ("tests/io5/test_quantized_interchange.py", "class QuantizedInterchangeTests(unittest.TestCase):",
             "class DisabledQuantizedInterchangeTests(unittest.TestCase):"),
            ("tests/io5/requirements-gguf-reference.lock", "gguf==0.19.0", "gguf>=0.19.0"),
            ("tests/io5/requirements-gguf-reference.lock", "numpy==2.5.4", "numpy"),
            ("tests/io5/requirements-reference.lock", "safetensors==0.6.2", "safetensors"),
            ("scripts/prepare-io5-ggml-native.sh", "417a024b4fb6bc3116d41af7c067166a039bdf12",
             "0000000000000000000000000000000000000000"),
            ("scripts/prepare-io5-ggml-native.sh", "--target ggml-base --parallel 2", "--target all --parallel 8"),
            ("tests/io5/test_gguf_native.py", 'self.fail("required native GGML prefix not configured")',
             'self.skipTest("native prefix absent")'),
            ("tests/ci/evidence.py", '    "io5-gguf",\n', ""),
        ]
        for path, before, after in mutations:
            with self.subTest(path=path, mutation=before):
                text = (ROOT / path).read_text()
                self.assertIn(before, text)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {path: text.replace(before, after, 1)})

    def test_manual_attention_mode_cannot_bypass_full_ci_or_weaken_evidence(self):
        mutations = (
            ("        default: false\n", "        default: true\n"),
            ("    if: ${{ github.event_name != 'workflow_dispatch' || (!inputs.wave5_tooling_diagnostic && inputs.attention_supported_diagnostic == inputs.data4_installed_diagnostic) || (inputs.wave5_tooling_diagnostic && (inputs.attention_supported_diagnostic || inputs.data4_installed_diagnostic)) }}\n", ""),
            ("    if: ${{ always() && (github.event_name != 'workflow_dispatch' || (!inputs.wave5_tooling_diagnostic && inputs.attention_supported_diagnostic == inputs.data4_installed_diagnostic)) }}\n", "    if: ${{ always() }}\n"),
            ("    if: ${{ github.event_name == 'workflow_dispatch' && inputs.attention_supported_diagnostic && !inputs.data4_installed_diagnostic && !inputs.wave5_tooling_diagnostic }}\n", "    if: ${{ always() }}\n"),
            ("refs/heads/codex/b0-attention-supported-v2-20261116", "refs/heads/main"),
            ('test "$GITHUB_SHA" = "$EXPECTED_HEAD"', ":"),
            ("make benchmark-attention-supported 2>&1", "make benchmark-attention 2>&1"),
            ("make toolchain 2>&1", "make configure 2>&1"),
            ("test \"$(llvm-config-21 --version)\" = '21.1.8'", ":"),
            ("actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02", "actions/upload-artifact@main"),
            ('LC_ALL=C sort -z | xargs -0 -r sha256sum) > "$root/SHA256SUMS"', ":"),
            ("BENCHMARK_REPORT: ${{ runner.temp }}/attention-supported-diagnostic/attention-v2-supported-report.json", "BENCHMARK_REPORT: /tmp/report.json"),
        )
        ci = (ROOT / CI).read_text()
        for before, after in mutations:
            with self.subTest(before=before):
                self.assertIn(before, ci)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {CI: ci.replace(before, after, 1)})

    def test_shared_call_subgate_cannot_be_removed_or_weakened(self):
        mutations = [
            ("scripts/test-m3.sh", '/usr/bin/bash "${PROJECT_ROOT}/scripts/test-m3cg.sh"', ""),
            ("scripts/test-m3.sh", '/usr/bin/bash "${PROJECT_ROOT}/scripts/test-m3cg.sh"',
             '/usr/bin/bash "${PROJECT_ROOT}/scripts/test-m3cg.sh" || true'),
            ("scripts/test-m3cg.sh", "python3 -m unittest -v tests.m3cg.test_contract", ":"),
            ("tests/m3cg/measure_gate.py", '"test-m3cg-package.sh"', '"test-m3cg-native.sh"'),
            ("tests/m3cg/measure_gate.py", "return result.returncode", "return 0"),
            ("scripts/test-m3cg-native.sh", "detect_leaks=1", "detect_leaks=0"),
        ]
        for path, before, after in mutations:
            with self.subTest(path=path, before=before):
                text = (ROOT / path).read_text()
                self.assertIn(before, text)
                with self.assertRaises(AssertionError):
                    check(ROOT, {path: text.replace(before, after)})

    def test_g3n_and_g3c4_inventory_and_leak_checks_are_mandatory(self):
        engine = (ROOT / ENGINE).read_text()
        make = (ROOT / "Makefile").read_text()
        entry = ("          - suite: g3n-forward\n"
                 "            test_target: test-ci-g3n-after-build\n"
                 "            timeout: 75\n")
        mutations = [
            (ENGINE, engine, entry, ""),
            (ENGINE, engine, entry, entry + entry),
            (ENGINE, engine, "G3N_ASAN_DETECT_LEAKS: '1'", "G3N_ASAN_DETECT_LEAKS: '0'"),
            ("Makefile", make, "/usr/bin/bash scripts/test-g3n.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/build-g3n.sh", ":"),
            (ENGINE, engine, "G3C4_ASAN_DETECT_LEAKS: '1'", "G3C4_ASAN_DETECT_LEAKS: '0'"),
            ("Makefile", make, "/usr/bin/bash scripts/test-g3c4.sh", ":"),
            ("Makefile", make, "/usr/bin/bash scripts/build-g3c4.sh", ":"),
            ("Makefile", make,
             "/usr/bin/bash scripts/test-g3n.sh\n\t/usr/bin/bash scripts/test-g3c4.sh",
             "/usr/bin/bash scripts/test-g3c4.sh\n\t/usr/bin/bash scripts/test-g3n.sh"),
        ]
        for path, text, before, after in mutations:
            with self.subTest(path=path, mutation=before, replacement=after):
                self.assertIn(before, text)
                with self.assertRaises((AssertionError, KeyError)):
                    check(ROOT, {path: text.replace(before, after)})

    def test_tr3b_inventory_cannot_be_removed_or_weakened(self):
        make = (ROOT / "Makefile").read_text()
        model_commands = ("/usr/bin/bash scripts/test-m3.sh\n"
                          "\t/usr/bin/bash scripts/test-tr3b.sh")
        mutations = [
            ("/usr/bin/bash scripts/test-tr3b.sh", ":"),
            ("/usr/bin/bash scripts/test-tr3b.sh",
             "/usr/bin/bash scripts/test-tr3b.sh || true"),
            (model_commands,
             "/usr/bin/bash scripts/test-tr3b.sh\n\t/usr/bin/bash scripts/test-m3.sh"),
        ]
        for before, after in mutations:
            with self.subTest(before=before, after=after):
                self.assertIn(before, make)
                with self.assertRaises(AssertionError):
                    check(ROOT, {"Makefile": make.replace(before, after, 1)})

    def test_e3_native_inventory_and_failure_propagation(self):
        make = (ROOT / "Makefile").read_text()
        script = (ROOT / "scripts/test-e3-native-frame.sh").read_text()
        command = "/usr/bin/bash scripts/test-e3-native-frame.sh"
        model_commands = ("/usr/bin/bash scripts/test-m3.sh\n"
                          "\t/usr/bin/bash scripts/test-e3-native-frame.sh\n"
                          "\t/usr/bin/bash scripts/test-e3-native-parity.sh\n"
                          "\t/usr/bin/bash scripts/test-tr3b.sh")
        for before, after in (
            (command, ":"),
            (command, command + " || true"),
            (model_commands,
             "/usr/bin/bash scripts/test-m3.sh\n"
             "\t/usr/bin/bash scripts/test-tr3b.sh\n"
             "\t/usr/bin/bash scripts/test-e3-native-parity.sh\n"
             "\t/usr/bin/bash scripts/test-e3-native-frame.sh"),
        ):
            with self.subTest(mutation=before), self.assertRaises(AssertionError):
                check(ROOT, {"Makefile": make.replace(before, after, 1)})

        for before, after in (
            ('"${PROJECT_ROOT}/tests/e3_native/header_cpp.cpp" -c',
             '"${PROJECT_ROOT}/tests/e3_native/header_cpp.cpp"'),
            ("for e3_mode in normal sanitize; do", "for e3_mode in normal; do"),
            ("detect_leaks=1", "detect_leaks=0"),
            ('"${PROJECT_ROOT}/tests/e3_native/test_frame.c"',
             '"${PROJECT_ROOT}/tests/e3_native/header_cpp.cpp"'),
        ):
            with self.subTest(script_mutation=before), self.assertRaises(AssertionError):
                check(ROOT, {"scripts/test-e3-native-frame.sh":
                             script.replace(before, after, 1)})

        for target in ("test-after-build", "test-acceptance-predecessors-after-build",
                       "test-ci-m3-after-build"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Makefile").write_text(make)
                (root / "scripts").mkdir()
                for script in set(re.findall(r"scripts/([a-zA-Z0-9_.-]+\.sh)", make)):
                    (root / "scripts" / script).write_text(
                        "#!/usr/bin/bash\necho " + script + " >> called\n" +
                        ("exit 73\n" if script == "test-e3-native-frame.sh" else "exit 0\n"))
                result = subprocess.run(["make", target], cwd=root, capture_output=True,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Error 73", result.stderr)
                calls = (root / "called").read_text().splitlines()
                self.assertEqual(calls.count("test-e3-native-frame.sh"), 1)
                self.assertEqual(calls[-1], "test-e3-native-frame.sh")

    def test_e3_parity_inventory_and_failure_propagation(self):
        make = (ROOT / "Makefile").read_text()
        script = (ROOT / "scripts/test-e3-native-parity.sh").read_text()
        command = "/usr/bin/bash scripts/test-e3-native-parity.sh"
        for before, after in (
            (command, ":"),
            (command, command + " || true"),
        ):
            with self.subTest(mutation=before), self.assertRaises(AssertionError):
                check(ROOT, {"Makefile": make.replace(before, after, 1)})

        for before, after in (
            ("require_q0() {", "true() {"),
            ("[[ \"${versions}\" == $'3.14.6\\n2.13.0+cpu' ]]",
             "[[ \"${versions}\" == $'3.14\\n2.13.0' ]]"),
            ("for build_mode in normal sanitize; do", "for build_mode in normal; do"),
            ("detect_leaks=1", "detect_leaks=0"),
            ('"${PROJECT_ROOT}/tests/e3_native_parity/test_frame_parity.c"',
             '"${PROJECT_ROOT}/tests/e3_native/test_frame.c"'),
        ):
            with self.subTest(script_mutation=before), self.assertRaises(AssertionError):
                check(ROOT, {"scripts/test-e3-native-parity.sh":
                             script.replace(before, after, 1)})

        for target in ("test-after-build", "test-acceptance-predecessors-after-build",
                       "test-ci-m3-after-build"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Makefile").write_text(make)
                (root / "scripts").mkdir()
                for name in set(re.findall(r"scripts/([a-zA-Z0-9_.-]+\.sh)", make)):
                    (root / "scripts" / name).write_text(
                        "#!/usr/bin/bash\necho " + name + " >> called\n" +
                        ("exit 73\n" if name == "test-e3-native-parity.sh" else "exit 0\n"))
                result = subprocess.run(["make", target], cwd=root, capture_output=True,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Error 73", result.stderr)
                calls = (root / "called").read_text().splitlines()
                self.assertEqual(calls.count("test-e3-native-parity.sh"), 1)
                self.assertEqual(calls[-1], "test-e3-native-parity.sh")

    def test_coverage_mutations_rejected_even_if_both_tiers_drop_same_gate(self):
        text = (ROOT / "Makefile").read_text()
        for command in (
            "/usr/bin/bash scripts/test-o2.sh",
            "/usr/bin/bash scripts/test-tr3-o.sh",
            "/usr/bin/bash scripts/test-l3s.sh",
            "/usr/bin/bash scripts/test-e3-metrics.sh",
            "/usr/bin/bash scripts/build-e3-metrics.sh",
            "/usr/bin/bash scripts/test-e3-d2.sh",
            "/usr/bin/bash scripts/test-c2.sh --group c2-operational",
            "/usr/bin/bash scripts/test-t2-boundary.sh",
            "/usr/bin/bash scripts/build-c2.sh",
            "$(MAKE) smoke-after-build benchmark-after-build",
        ):
            with self.subTest(command=command):
                self.assertIn(command, text)
                with self.assertRaises(AssertionError):
                    check(ROOT, {"Makefile": text.replace(command, ":")})

    def test_e3_d2_failure_stops_every_registered_tier(self):
        make = (ROOT / "Makefile").read_text()
        for target in ("test-after-build", "test-acceptance-predecessors-after-build",
                       "test-ci-dataset-after-build"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Makefile").write_text(make)
                (root / "scripts").mkdir()
                for script in set(re.findall(r"scripts/([a-zA-Z0-9_.-]+\.sh)", make)):
                    (root / "scripts" / script).write_text(
                        "#!/usr/bin/bash\necho " + script + " >> called\n" +
                        ("exit 73\n" if script == "test-e3-d2.sh" else "exit 0\n"))
                result = subprocess.run(["make", target], cwd=root, capture_output=True,
                                        text=True, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Error 73", result.stderr)
                calls = (root / "called").read_text().splitlines()
                self.assertEqual(calls[-2:], ["test-d2.sh", "test-e3-d2.sh"])
                self.assertEqual(calls.count("test-e3-d2.sh"), 1)


if __name__ == "__main__":
    unittest.main()
