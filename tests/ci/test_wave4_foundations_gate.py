"""Admission, runner contract, fail-closed, and changed-path tests for wave4-foundations."""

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
CI_SCRIPT = ROOT / "scripts" / "test-wave4-foundations-ci.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "full-coverage.yml"
MAKEFILE = ROOT / "Makefile"
PREREQ_SCRIPT = ROOT / "scripts" / "ci-build-prerequisites.sh"

WAVE4_GATES = (
    ("test-mp4", "scripts/test-mp4.sh"),
    ("test-mp4-mod5", "scripts/test-mp4-mod5.sh"),
    ("test-mp4-mod5-o2", "scripts/test-mp4-mod5-o2.sh"),
    ("test-ac4", "scripts/test-ac4.sh"),
    ("test-ac4-o2-replay", "scripts/test-ac4-o2-replay.sh"),
    ("test-ac4-mp4-o2", "scripts/test-ac4-mp4-o2.sh"),
    ("test-pa4", "scripts/test-pa4.sh"),
    ("test-pa4-wider", "scripts/test-pa4-wider.sh"),
    ("test-pa4-wider-joint", "scripts/test-pa4-wider-joint.sh"),
    ("test-pa4-wider-m3t", "scripts/test-pa4-wider-m3t.sh"),
    ("test-pa4-wider-m3t-o2", "scripts/test-pa4-wider-m3t-o2.sh"),
    ("test-pa4-wider-mod5-o2", "scripts/test-pa4-wider-mod5-o2.sh"),
    ("test-amd4", "scripts/test-amd4.sh"),
)


class Wave4FoundationsGateTests(unittest.TestCase):
    def test_wave4_foundations_is_admitted_across_workflow_topology_evidence_and_makefile(self) -> None:
        self.assertTrue(CI_SCRIPT.is_file())
        self.assertTrue(os.access(CI_SCRIPT, os.X_OK))

        workflow_text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn(
            "          - suite: wave4-foundations\n"
            "            test_target: test-ci-wave4-after-build\n"
            "            timeout: 75\n",
            workflow_text,
        )
        self.assertIn(
            "fetch-depth: ${{ matrix.suite == 'wave4-foundations' && '0' || '1' }}",
            workflow_text,
        )

        self.assertIn(
            ("wave4-foundations", "test-ci-wave4-after-build", 75),
            topology.SUITES,
        )
        self.assertIn(
            "/usr/bin/bash scripts/test-wave4-foundations-ci.sh",
            topology.FULL,
        )
        self.assertIn("wave4-foundations", evidence.SUITES)

        prereq = subprocess.run(
            ["/usr/bin/bash", str(PREREQ_SCRIPT), "--plan", "wave4-foundations"],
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
            make_targets["test-ci-wave4-after-build"],
            ["/usr/bin/bash scripts/test-wave4-foundations-ci.sh"],
        )
        self.assertEqual(
            make_targets["test-wave4-foundations"],
            ["/usr/bin/bash scripts/test-wave4-foundations-ci.sh"],
        )
        self.assertIn(
            "/usr/bin/bash scripts/test-wave4-foundations-ci.sh",
            make_targets["test-after-build"],
        )
        self.assertIn(
            "/usr/bin/bash scripts/test-wave4-foundations-ci.sh",
            make_targets["test-acceptance-predecessors-after-build"],
        )
        for target_name, script_path in WAVE4_GATES:
            with self.subTest(target=target_name):
                self.assertEqual(
                    make_targets[target_name],
                    [f"/usr/bin/bash {script_path}"],
                )

    def test_runner_invokes_all_thirteen_gates_in_order_and_emits_pass_banner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts_dir = root / "scripts"
            scripts_dir.mkdir()
            runner = scripts_dir / "test-wave4-foundations-ci.sh"
            runner.write_text(CI_SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
            runner.chmod(0o755)
            log_file = root / "invoked.log"
            for _, script_path in WAVE4_GATES:
                stub = root / script_path
                stub.write_text(
                    "#!/usr/bin/env bash\n"
                    f'printf "%s CC=%s CXX=%s MP4=%s AC4=%s AMD4=%s LOADER=%s\\n" '
                    f'"{script_path}" "${{CC:-}}" "${{CXX:-}}" '
                    '"${MP4_ASAN_DETECT_LEAKS:-}" "${AC4_ASAN_DETECT_LEAKS:-}" '
                    '"${AMD4_ASAN_DETECT_LEAKS:-}" "${AMD4_TEST_LOADER_FIXTURES:-}" '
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
            self.assertIn("WAVE4-FOUNDATIONS-CI-PASS: gates=13", result.stdout)
            self.assertNotIn("RG-MUST-NOT-RUN", result.stderr)
            self.assertNotIn("DOCKER-MUST-NOT-RUN", result.stderr)

            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                [line.split()[0] for line in lines],
                [script_path for _, script_path in WAVE4_GATES],
            )
            for line in lines:
                self.assertIn("CC=clang-21 CXX=clang++-21", line)
                self.assertIn("MP4=1 AC4=1 AMD4=1 LOADER=1", line)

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
            runner = scripts_dir / "test-wave4-foundations-ci.sh"
            runner.write_text(CI_SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
            runner.chmod(0o755)
            log_file = root / "invoked.log"
            for _, script_path in WAVE4_GATES:
                stub = root / script_path
                body = f'#!/usr/bin/env bash\necho "{script_path}" >> "{log_file}"\n'
                if script_path == "scripts/test-pa4.sh":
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
            self.assertNotIn("WAVE4-FOUNDATIONS-CI-PASS", result.stdout)
            called = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(called[-1], "scripts/test-pa4.sh")
            self.assertNotIn("scripts/test-pa4-wider.sh", called)

    def test_wave4_scripts_do_not_require_rg_or_docker(self) -> None:
        forbidden_pattern = re.compile(r"(?:^|[;&|(\s])(?:rg|docker)\s", re.MULTILINE)
        scripts = [CI_SCRIPT, *(ROOT / path for _, path in WAVE4_GATES)]
        for script in scripts:
            with self.subTest(script=script.name):
                source = script.read_text(encoding="utf-8")
                self.assertIsNone(forbidden_pattern.search(source))

    def test_changed_path_routing_triggers_full_ci_for_wave4_surfaces(self) -> None:
        wave4_paths = (
            "native/mp4_mixed_precision_provider.c",
            "native/ac4_checkpointing.c",
            "native/pa4_wider_attention_provider.c",
            "native/amd4_hip_observability.c",
            "native/mod5_primitives_provider.c",
            "include/eshkol_transformer/mp4_mixed_precision_abi.h",
            "include/eshkol_transformer/mp4_loss_scaler_record.h",
            "include/eshkol_transformer/ac4_checkpointing_abi.h",
            "include/eshkol_transformer/pa4_attention_candidate.h",
            "include/eshkol_transformer/pa4_wider_attention_abi.h",
            "include/eshkol_transformer/amd4_hip_abi.h",
            "include/eshkol_transformer/mod5_primitives_abi.h",
            "tests/mp4/test_mp4_provider.c",
            "tests/mp4/test_ac4_mp4_o2.c",
            "tests/ac4/test_ac4_checkpointing.c",
            "tests/pa4/test_candidate_parity.c",
            "tests/pa4/test_pa4_wider_m3t_o2.c",
            "tests/pa4/test_pa4_wider_mod5_o2.c",
            "tests/pa4_wider/test_pa4_wider_provider.c",
            "tests/amd4/test_amd4_observability.c",
            "scripts/test-wave4-foundations-ci.sh",
            *(script_path for _, script_path in WAVE4_GATES),
        )
        for rel in wave4_paths:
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

            for rel in wave4_paths:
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
