"""Admission, runner contract, fail-closed, and changed-path tests for wave5-aot."""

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
CI_SCRIPT = ROOT / "scripts" / "test-wave5-aot-ci.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "full-coverage.yml"
MAKEFILE = ROOT / "Makefile"
PREREQ_SCRIPT = ROOT / "scripts" / "ci-build-prerequisites.sh"

WAVE5_AOT_GATES = (
    ("test-t2-trainer", "scripts/test-t2-trainer.sh"),
    ("test-data4-pipeline", "scripts/test-data4-pipeline.sh"),
    ("test-beam-search", "scripts/test-beam-search.sh"),
    ("test-constrained-decode", "scripts/test-constrained-decode.sh"),
    ("test-paged-kv", "scripts/test-paged-kv.sh"),
    ("test-spec-decode", "scripts/test-spec-decode.sh"),
)

WAVE5_AOT_BUILD_SCRIPTS = (
    "scripts/build-t2-trainer.sh",
    "scripts/build-data4-pipeline.sh",
    "scripts/build-beam-search.sh",
    "scripts/build-constrained-decode.sh",
    "scripts/build-paged-kv.sh",
    "scripts/build-spec-decode.sh",
)


class Wave5AotGateTests(unittest.TestCase):
    def test_wave5_aot_is_admitted_across_workflow_topology_evidence_and_makefile(self) -> None:
        self.assertTrue(CI_SCRIPT.is_file())
        self.assertTrue(os.access(CI_SCRIPT, os.X_OK))

        workflow_text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn(
            "          - suite: wave5-aot\n"
            "            test_target: test-ci-wave5-aot-after-build\n"
            "            timeout: 90\n",
            workflow_text,
        )
        self.assertIn(
            "fetch-depth: ${{ matrix.suite == 'wave4-foundations' && '0' || '1' }}",
            workflow_text,
        )

        self.assertIn(
            ("wave5-aot", "test-ci-wave5-aot-after-build", 90),
            topology.SUITES,
        )
        self.assertIn(
            "/usr/bin/bash scripts/test-wave5-aot-ci.sh",
            topology.FULL,
        )
        self.assertIn("wave5-aot", evidence.SUITES)

        prereq = subprocess.run(
            ["/usr/bin/bash", str(PREREQ_SCRIPT), "--plan", "wave5-aot"],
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
            make_targets["test-ci-wave5-aot-after-build"],
            ["/usr/bin/bash scripts/test-wave5-aot-ci.sh"],
        )
        self.assertEqual(
            make_targets["test-wave5-aot"],
            ["/usr/bin/bash scripts/test-wave5-aot-ci.sh"],
        )
        self.assertIn(
            "/usr/bin/bash scripts/test-wave5-aot-ci.sh",
            make_targets["test-after-build"],
        )
        self.assertIn(
            "/usr/bin/bash scripts/test-wave5-aot-ci.sh",
            make_targets["test-acceptance-predecessors-after-build"],
        )
        for target_name, script_path in WAVE5_AOT_GATES:
            with self.subTest(target=target_name):
                self.assertEqual(
                    make_targets[target_name],
                    [f"/usr/bin/bash {script_path}"],
                )

    def test_runner_invokes_all_six_gates_in_order_and_emits_pass_banner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts_dir = root / "scripts"
            scripts_dir.mkdir()
            runner = scripts_dir / "test-wave5-aot-ci.sh"
            runner.write_text(CI_SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
            runner.chmod(0o755)
            log_file = root / "invoked.log"
            for _, script_path in WAVE5_AOT_GATES:
                stub = root / script_path
                stub.write_text(
                    "#!/usr/bin/env bash\n"
                    f'printf "%s CC=%s CXX=%s PYTHONDONTWRITEBYTECODE=%s\\n" '
                    f'"{script_path}" "${{CC:-}}" "${{CXX:-}}" '
                    '"${PYTHONDONTWRITEBYTECODE:-}" '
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
            self.assertIn("WAVE5-AOT-CI-PASS: gates=6", result.stdout)
            self.assertNotIn("RG-MUST-NOT-RUN", result.stderr)
            self.assertNotIn("DOCKER-MUST-NOT-RUN", result.stderr)

            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                [line.split()[0] for line in lines],
                [script_path for _, script_path in WAVE5_AOT_GATES],
            )
            for line in lines:
                self.assertIn("CC=clang-21 CXX=clang++-21", line)
                self.assertIn("PYTHONDONTWRITEBYTECODE=1", line)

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
            runner = scripts_dir / "test-wave5-aot-ci.sh"
            runner.write_text(CI_SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
            runner.chmod(0o755)
            log_file = root / "invoked.log"
            for _, script_path in WAVE5_AOT_GATES:
                stub = root / script_path
                body = f'#!/usr/bin/env bash\necho "{script_path}" >> "{log_file}"\n'
                if script_path == "scripts/test-constrained-decode.sh":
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
            self.assertNotIn("WAVE5-AOT-CI-PASS", result.stdout)
            called = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(called[-1], "scripts/test-constrained-decode.sh")
            self.assertNotIn("scripts/test-paged-kv.sh", called)

    def test_wave5_aot_scripts_do_not_require_rg_or_docker(self) -> None:
        forbidden_pattern = re.compile(r"(?:^|[;&|(\s])(?:rg|docker)\s", re.MULTILINE)
        scripts = [
            CI_SCRIPT,
            *(ROOT / path for _, path in WAVE5_AOT_GATES),
            *(ROOT / path for path in WAVE5_AOT_BUILD_SCRIPTS),
        ]
        for script in scripts:
            with self.subTest(script=script.name):
                source = script.read_text(encoding="utf-8")
                self.assertIsNone(forbidden_pattern.search(source))

    def test_changed_path_routing_triggers_full_ci_for_wave5_aot_surfaces(self) -> None:
        wave5_aot_paths = (
            "native/t2_bpe_trainer.c",
            "native/t2_bpe_trainer_eshkol_bridge.c",
            "native/t2_bpe_trainer_eshkol_bridge.h",
            "native/data4_pipeline.c",
            "native/data4_pipeline_eshkol_bridge.c",
            "native/data4_pipeline_eshkol_bridge.h",
            "native/beam_search.c",
            "native/beam_search_eshkol_bridge.c",
            "native/beam_search_eshkol_bridge.h",
            "native/constrained_decode.c",
            "native/constrained_decode_eshkol_bridge.c",
            "native/constrained_decode_eshkol_bridge.h",
            "native/paged_kv.c",
            "native/paged_kv_eshkol_bridge.c",
            "native/paged_kv_eshkol_bridge.h",
            "native/spec_decode.c",
            "native/spec_decode_eshkol_bridge.c",
            "native/spec_decode_eshkol_bridge.h",
            "include/eshkol_transformer/t2_bpe_trainer_abi.h",
            "include/eshkol_transformer/data4_pipeline_abi.h",
            "include/eshkol_transformer/beam_search_abi.h",
            "include/eshkol_transformer/constrained_decode_abi.h",
            "include/eshkol_transformer/paged_kv_abi.h",
            "include/eshkol_transformer/spec_decode_abi.h",
            "tests/t2_trainer/test_t2_trainer_aot.esk",
            "tests/t2_trainer/test_t2_trainer_native.c",
            "tests/t2_trainer/test_t2_trainer_oracle.py",
            "tests/t2_trainer/header_trainer_cpp.cpp",
            "tests/data4/test_data4_pipeline_aot.esk",
            "tests/data4/test_data4_pipeline_native.c",
            "tests/data4/test_data4_pipeline_oracle.py",
            "tests/data4/header_pipeline_cpp.cpp",
            "tests/beam_search/test_beam_search_aot.esk",
            "tests/beam_search/test_beam_search_native.c",
            "tests/beam_search/test_beam_search_oracle.py",
            "tests/beam_search/header_beam_cpp.cpp",
            "tests/constrained_decode/test_constrained_decode_aot.esk",
            "tests/constrained_decode/test_constrained_decode_native.c",
            "tests/constrained_decode/test_constrained_decode_oracle.py",
            "tests/constrained_decode/header_cd_cpp.cpp",
            "tests/paged_kv/test_paged_kv_aot.esk",
            "tests/paged_kv/test_paged_kv_native.c",
            "tests/paged_kv/test_paged_kv_alloc_failure.c",
            "tests/paged_kv/test_paged_kv_oracle.py",
            "tests/paged_kv/header_paged_kv_cpp.cpp",
            "tests/spec_decode/test_spec_decode_aot.esk",
            "tests/spec_decode/test_spec_decode_native.c",
            "tests/spec_decode/test_spec_decode_oracle.py",
            "tests/spec_decode/header_spec_cpp.cpp",
            *WAVE5_AOT_BUILD_SCRIPTS,
            "scripts/test-wave5-aot-ci.sh",
            *(script_path for _, script_path in WAVE5_AOT_GATES),
        )
        for rel in wave5_aot_paths:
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

            for rel in wave5_aot_paths:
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
