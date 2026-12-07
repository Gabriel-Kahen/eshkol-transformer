"""Admission, runner contract, fail-closed, and changed-path tests for wave5-native."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from tests.ci import changed_paths as ci_changed_paths
from tests.ci import evidence
from tests.ci import topology


ROOT = Path(__file__).resolve().parents[2]
CI_SCRIPT = ROOT / "scripts" / "test-wave5-native-ci.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "full-coverage.yml"
MAKEFILE = ROOT / "Makefile"
PREREQ_SCRIPT = ROOT / "scripts" / "ci-build-prerequisites.sh"

WAVE5_GATES = (
    ("test-mod5", "scripts/test-mod5.sh"),
    ("test-mod5-o2-continuation", "scripts/test-mod5-o2-continuation.sh"),
    ("test-mod5-width16-storage-copy", "scripts/test-mod5-width16-storage-copy.sh"),
    ("test-dist5", "scripts/test-dist5.sh"),
    ("test-dist5-mod5", "scripts/test-dist5-mod5.sh"),
    ("test-dist5-weighted-sgd", "scripts/test-dist5-weighted-sgd.sh"),
    ("test-dist5-weighted-o2", "scripts/test-dist5-weighted-o2.sh"),
    ("test-dist5-ac4-mp4-o2", "scripts/test-dist5-ac4-mp4-o2.sh"),
    ("test-eval5", "scripts/test-eval5.sh"),
    ("test-eval5-g3c4-live-mc", "scripts/test-eval5-g3c4-live-mc.sh"),
    ("test-eval5-io5-quant-mod5", "scripts/test-eval5-io5-quant-mod5.sh"),
    ("test-io5-quant", "scripts/test-io5-quant.sh"),
    ("test-io5-quant-mod5-o2-continue", "scripts/test-io5-quant-mod5-o2-continue.sh"),
    ("test-data4-quality-t2-native", "scripts/test-data4-quality-t2-native.sh"),
    ("test-beam-cd-composition", "scripts/test-beam-cd-composition.sh"),
    ("test-constrained-beam", "scripts/test-constrained-beam.sh"),
    ("test-beam-cd-live-cpu", "scripts/test-beam-cd-live-cpu.sh"),
    ("test-spec-paged-witness", "scripts/test-spec-paged-witness.sh"),
    ("test-spec-paged-round", "scripts/test-spec-paged-round.sh"),
    ("test-spec-live-model", "scripts/test-spec-live-model.sh"),
    ("test-spec-mod5-gqa-paged", "scripts/test-spec-mod5-gqa-paged.sh"),
    ("test-paged-kv-model-attention", "scripts/test-paged-kv-model-attention.sh"),
    ("test-paged-kv-mod5-gqa", "scripts/test-paged-kv-mod5-gqa.sh"),
    ("test-paged-kv-constrained-beam", "scripts/test-paged-kv-constrained-beam.sh"),
)


class Wave5NativeGateTests(unittest.TestCase):
    def test_wave5_native_is_admitted_across_workflow_topology_evidence_and_makefile(self) -> None:
        self.assertTrue(CI_SCRIPT.is_file())
        self.assertTrue(os.access(CI_SCRIPT, os.X_OK))

        workflow_text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn(
            "          - suite: wave5-native\n"
            "            test_target: test-ci-wave5-after-build\n"
            "            timeout: 75\n",
            workflow_text,
        )
        for env_line in (
            "      MOD5_ASAN_DETECT_LEAKS: '1'\n",
            "      DIST5_ASAN_DETECT_LEAKS: '1'\n",
            "      EVAL5_ASAN_DETECT_LEAKS: '1'\n",
        ):
            self.assertIn(env_line, workflow_text)
        self.assertIn(
            "fetch-depth: ${{ matrix.suite == 'wave4-foundations' && '0' || '1' }}",
            workflow_text,
        )

        self.assertIn(
            ("wave5-native", "test-ci-wave5-after-build", 75),
            topology.SUITES,
        )
        self.assertIn(
            "/usr/bin/bash scripts/test-wave5-native-ci.sh",
            topology.FULL,
        )
        self.assertIn("wave5-native", evidence.SUITES)

        prereq = subprocess.run(
            ["/usr/bin/bash", str(PREREQ_SCRIPT), "--plan", "wave5-native"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(prereq.returncode, 0, prereq.stderr)
        planned = [
            line for line in prereq.stdout.splitlines()
            if line.startswith("producer\t")
        ]
        self.assertEqual(planned, [])

        make_text = MAKEFILE.read_text(encoding="utf-8")
        make_targets = topology.recipes(make_text)
        self.assertEqual(
            make_targets["test-ci-wave5-after-build"],
            ["/usr/bin/bash scripts/test-wave5-native-ci.sh"],
        )
        self.assertEqual(
            make_targets["test-wave5-native"],
            ["/usr/bin/bash scripts/test-wave5-native-ci.sh"],
        )
        self.assertIn(
            "/usr/bin/bash scripts/test-wave5-native-ci.sh",
            make_targets["test-after-build"],
        )
        self.assertIn(
            "/usr/bin/bash scripts/test-wave5-native-ci.sh",
            make_targets["test-acceptance-predecessors-after-build"],
        )
        for target_name, script_path in WAVE5_GATES:
            with self.subTest(target=target_name):
                self.assertEqual(
                    make_targets[target_name],
                    [f"/usr/bin/bash {script_path}"],
                )

    def test_runner_invokes_all_twenty_four_gates_in_order_and_emits_pass_banner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts_dir = root / "scripts"
            scripts_dir.mkdir()
            runner = scripts_dir / "test-wave5-native-ci.sh"
            runner.write_text(CI_SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
            runner.chmod(0o755)
            log_file = root / "invoked.log"
            for _, script_path in WAVE5_GATES:
                stub = root / script_path
                stub.write_text(
                    "#!/usr/bin/env bash\n"
                    f'printf "%s CC=%s CXX=%s MOD5=%s DIST5=%s EVAL5=%s\\n" '
                    f'"{script_path}" "${{CC:-}}" "${{CXX:-}}" '
                    '"${MOD5_ASAN_DETECT_LEAKS:-}" "${DIST5_ASAN_DETECT_LEAKS:-}" '
                    '"${EVAL5_ASAN_DETECT_LEAKS:-}" '
                    f'>> "{log_file}"\n',
                    encoding="utf-8",
                )
                stub.chmod(0o755)

            shim_bin = root / "bin"
            shim_bin.mkdir()
            for tool in ("clang-21", "clang++-21"):
                fake = shim_bin / tool
                fake.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                fake.chmod(0o755)
            for forbidden, marker in (("rg", "RG-MUST-NOT-RUN"), ("docker", "DOCKER-MUST-NOT-RUN")):
                fake = shim_bin / forbidden
                fake.write_text(f"#!/usr/bin/env bash\necho {marker} >&2\nexit 99\n", encoding="utf-8")
                fake.chmod(0o755)

            env = {
                "PATH": f"{shim_bin}:{os.environ.get('PATH', '')}",
                "HOME": str(root),
            }
            result = subprocess.run(
                ["/usr/bin/bash", str(runner)],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("WAVE5-NATIVE-CI-PASS: gates=24", result.stdout)
            self.assertNotIn("RG-MUST-NOT-RUN", result.stderr)
            self.assertNotIn("DOCKER-MUST-NOT-RUN", result.stderr)

            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                [line.split()[0] for line in lines],
                [script_path for _, script_path in WAVE5_GATES],
            )
            for line in lines:
                self.assertIn("CC=clang-21 CXX=clang++-21", line)
                self.assertIn("MOD5=1 DIST5=1 EVAL5=1", line)

    def test_runner_fails_closed_on_single_gate_failure_or_bad_arguments(self) -> None:
        bad_arg = subprocess.run(
            ["/usr/bin/bash", str(CI_SCRIPT), "--unexpected"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bad_arg.returncode, 2)
        self.assertIn("usage:", bad_arg.stderr)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts_dir = root / "scripts"
            scripts_dir.mkdir()
            runner = scripts_dir / "test-wave5-native-ci.sh"
            runner.write_text(CI_SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
            runner.chmod(0o755)
            log_file = root / "invoked.log"
            for _, script_path in WAVE5_GATES:
                stub = root / script_path
                body = f'#!/usr/bin/env bash\necho "{script_path}" >> "{log_file}"\n'
                if script_path == "scripts/test-eval5.sh":
                    body += "exit 42\n"
                stub.write_text(body, encoding="utf-8")
                stub.chmod(0o755)

            shim_bin = root / "bin"
            shim_bin.mkdir()
            for tool in ("clang-21", "clang++-21"):
                fake = shim_bin / tool
                fake.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                fake.chmod(0o755)

            result = subprocess.run(
                ["/usr/bin/bash", str(runner)],
                cwd=root,
                env={"PATH": f"{shim_bin}:{os.environ.get('PATH', '')}", "HOME": str(root)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 42)
            self.assertNotIn("WAVE5-NATIVE-CI-PASS", result.stdout)
            called = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(called[-1], "scripts/test-eval5.sh")
            self.assertNotIn("scripts/test-eval5-g3c4-live-mc.sh", called)

    def test_wave5_scripts_do_not_require_rg_or_docker(self) -> None:
        forbidden_pattern = re.compile(r"(?:^|[;&|(\s])(?:rg|docker)\s", re.MULTILINE)
        scripts = [CI_SCRIPT, *(ROOT / path for _, path in WAVE5_GATES)]
        for script in scripts:
            with self.subTest(script=script.name):
                source = script.read_text(encoding="utf-8")
                self.assertIsNone(forbidden_pattern.search(source))

    def test_changed_path_routing_triggers_full_ci_for_wave5_surfaces(self) -> None:
        wave5_paths = (
            "native/mod5_primitives_provider.c",
            "native/dist5_collectives.c",
            "native/eval5_benchmark.c",
            "native/io5_quant_codec.c",
            "native/beam_search.c",
            "native/constrained_decode.c",
            "native/constrained_beam.c",
            "native/spec_decode.c",
            "native/paged_kv.c",
            "native/spec_paged_round.c",
            "include/eshkol_transformer/mod5_primitives_abi.h",
            "include/eshkol_transformer/dist5_collectives_abi.h",
            "include/eshkol_transformer/eval5_benchmark_abi.h",
            "include/eshkol_transformer/io5_quant_abi.h",
            "include/eshkol_transformer/beam_search_abi.h",
            "include/eshkol_transformer/constrained_decode_abi.h",
            "include/eshkol_transformer/constrained_beam_abi.h",
            "include/eshkol_transformer/spec_decode_abi.h",
            "include/eshkol_transformer/paged_kv_abi.h",
            "include/eshkol_transformer/spec_paged_round_abi.h",
            "tests/mod5/test_mod5_provider.c",
            "tests/mod5/test_mod5_o2_continuation.c",
            "tests/i2/test_mod5_width16_storage_copy.c",
            "tests/dist5/test_dist5_collectives.c",
            "tests/dist5/test_dist5_mod5_gradients.c",
            "tests/dist5/test_dist5_weighted_sgd.c",
            "tests/dist5/test_dist5_weighted_o2.c",
            "tests/dist5/test_dist5_ac4_mp4_o2.c",
            "tests/eval5/test_eval5_benchmark.c",
            "tests/eval5/test_g3c4_live_mc.c",
            "tests/eval5/test_eval5_io5_quant_mod5.c",
            "tests/io5/test_io5_quant_native.c",
            "tests/io5/test_io5_quant_mod5_o2_continue.c",
            "tests/data4/test_data4_quality_t2_native.c",
            "tests/beam_cd/test_beam_cd_composition.c",
            "tests/constrained_beam/test_constrained_beam_native.c",
            "tests/beam_cd/test_beam_cd_live_cpu.c",
            "tests/beam_cd/test_paged_kv_constrained_beam.c",
            "tests/spec_paged/test_spec_paged_witness.c",
            "tests/spec_paged/test_spec_paged_round.c",
            "tests/spec_live/test_spec_live_model.c",
            "tests/spec_live/test_spec_mod5_gqa_paged.c",
            "tests/paged_kv/test_model_attention.c",
            "tests/paged_kv/test_mod5_gqa.c",
            "scripts/test-wave5-native-ci.sh",
            *(script_path for _, script_path in WAVE5_GATES),
        )
        for rel in wave5_paths:
            with self.subTest(path=rel):
                self.assertTrue((ROOT / rel).is_file(), f"missing tracked path: {rel}")

        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)

            def git(*args: str) -> str:
                return subprocess.run(
                    ["git", *args],
                    cwd=repo,
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()

            git("init", "--quiet")
            git("config", "user.name", "CI Test")
            git("config", "user.email", "ci-test@example.invalid")
            git("config", "gc.auto", "0")
            (repo / "README.md").write_text("seed\n", encoding="utf-8")
            git("add", "README.md")
            git("commit", "--quiet", "-m", "seed")
            base = git("rev-parse", "HEAD")

            for rel in wave5_paths:
                with self.subTest(changed_path=rel):
                    target = repo / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text("modified\n", encoding="utf-8")
                    git("add", "--", rel)
                    git("commit", "--quiet", "-m", rel)
                    head = git("rev-parse", "HEAD")
                    self.assertTrue(
                        ci_changed_paths.requires_full_suite(base, head, repository=repo)
                    )
                    base = head


if __name__ == "__main__":
    unittest.main()
