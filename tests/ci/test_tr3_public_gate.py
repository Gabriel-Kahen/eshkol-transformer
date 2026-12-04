"""Fail-closed CLI and host-preflight unit tests for the TR3 public linked gate."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "test-tr3-public-installed-linked.sh"


def run_gate(*args: str, env_overrides: dict[str, str | None] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for key in (
        "TR3_TRAIN_ORACLE_PYTHON",
        "M3_ORACLE_PYTHON",
        "TR3_PUBLIC_INSTALLED_RUNTIME_PIN",
        "TR3_PUBLIC_INSTALLED_EVIDENCE_DIR",
        "ESHKOL_ALLOW_UNSUPPORTED_HOST",
    ):
        env.pop(key, None)
    if env_overrides:
        for key, value in env_overrides.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
    return subprocess.run(
        ["/usr/bin/bash", str(SCRIPT), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TR3PublicGateTests(unittest.TestCase):
    def test_rejects_unknown_flags_and_extra_arguments(self) -> None:
        for argv in (("--bogus",), ("--host", "--docker"), ("extra",)):
            with self.subTest(argv=argv):
                result = run_gate(*argv)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("usage:", result.stderr)

    def test_rejects_legacy_81298_and_unknown_runtime_pins(self) -> None:
        for pin, expected in (
            ("81298", "public metrics-ref requires the fe9 true-f32 runtime"),
            ("invalid-pin", "unsupported TR3 public installed runtime pin"),
        ):
            with self.subTest(pin=pin):
                result = run_gate(
                    "--host",
                    env_overrides={"TR3_PUBLIC_INSTALLED_RUNTIME_PIN": pin},
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)

    def test_rejects_missing_or_relative_oracle_path(self) -> None:
        for oracle in (None, "", "python3", "/nonexistent/oracle-python"):
            with self.subTest(oracle=oracle):
                result = run_gate(
                    "--host",
                    env_overrides={"M3_ORACLE_PYTHON": oracle},
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("pinned PyTorch oracle path required", result.stderr)

    def test_rejects_evidence_dir_inside_checkout_before_toolchain_or_docker(self) -> None:
        inside = str(ROOT / "build" / "forbidden-tr3-evidence")
        for mode in ("--host", "--docker"):
            with self.subTest(mode=mode):
                result = run_gate(
                    mode,
                    env_overrides={
                        "M3_ORACLE_PYTHON": sys.executable,
                        "TR3_PUBLIC_INSTALLED_EVIDENCE_DIR": inside,
                    },
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("evidence must be outside checkout", result.stderr)
                self.assertFalse(Path(inside).exists())

    def test_rejects_evidence_dir_with_whitespace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            spaced = str(Path(directory) / "tr3 with spaces")
            result = run_gate(
                "--host",
                env_overrides={
                    "M3_ORACLE_PYTHON": sys.executable,
                    "TR3_PUBLIC_INSTALLED_EVIDENCE_DIR": spaced,
                },
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("evidence path must not contain whitespace", result.stderr)
            self.assertFalse(Path(spaced).exists())

    def test_host_mode_does_not_require_docker_and_fails_closed_on_toolchain(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            shim_bin = Path(directory) / "bin"
            shim_bin.mkdir()
            docker_shim = shim_bin / "docker"
            docker_shim.write_text(
                "#!/usr/bin/bash\necho DOCKER-MUST-NOT-RUN >&2\nexit 99\n",
                encoding="utf-8",
            )
            docker_shim.chmod(0o755)
            evidence_dir = Path(directory) / "evidence"
            result = run_gate(
                "--host",
                env_overrides={
                    "PATH": f"{shim_bin}:{os.environ.get('PATH', '')}",
                    "M3_ORACLE_PYTHON": sys.executable,
                    "TR3_PUBLIC_INSTALLED_EVIDENCE_DIR": str(evidence_dir),
                    "ESHKOL_SOURCE_DIR": str(Path(directory) / "missing-src"),
                    "ESHKOL_BUILD_DIR": str(Path(directory) / "missing-build"),
                },
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("DOCKER-MUST-NOT-RUN", result.stderr)
            self.assertNotIn("required command not found: docker", result.stderr)

    def test_host_mode_rejects_allow_unsupported_host_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            evidence_dir = Path(directory) / "evidence"
            for value in ("1", "true", "yes"):
                with self.subTest(value=value):
                    result = run_gate(
                        "--host",
                        env_overrides={
                            "M3_ORACLE_PYTHON": sys.executable,
                            "TR3_PUBLIC_INSTALLED_EVIDENCE_DIR": str(evidence_dir),
                            "ESHKOL_ALLOW_UNSUPPORTED_HOST": value,
                        },
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "TR3 public installed --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST",
                        result.stderr,
                    )

    def test_host_mode_separates_aot_cache_under_deps_and_checks_all_compile_logs(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn(
            'host_cache_dir="$(mktemp -d "${workspace_root}/.deps/eshkol-tr3-public-cache.XXXXXX")"',
            source,
        )
        self.assertIn('TR3_WORK_CACHE="${host_cache_dir}"', source)
        self.assertIn("-e TR3_WORK_CACHE=/out/cache", source)
        self.assertIn('export ESHKOL_JIT_CACHE=0 XDG_CACHE_HOME="${cache_dir}" TMPDIR="${out}/tmp"', source)
        self.assertIn('rm -rf -- "${host_cache_dir}"', source)
        self.assertIn(
            "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
            source,
        )
        for log_name in (
            "source-compile.stderr",
            "caller-check.stderr",
            "caller-compile.stderr",
            "linked-metrics-compile.stderr",
            "step-compile.stderr",
            "fresh-resume-compile.stderr",
            "evaluate-compile.stderr",
            "overfit-compile.stderr",
            "heldout-compile.stderr",
        ):
            self.assertIn(log_name, source)

    def test_gate_does_not_require_rg(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn(" rg ", source)
        self.assertNotIn("\nrg ", source)
        self.assertNotIn("if rg ", source)


if __name__ == "__main__":
    unittest.main()
