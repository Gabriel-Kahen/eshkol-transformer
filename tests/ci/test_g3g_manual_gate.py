"""Fail-closed CLI, host-preflight, and cache-isolation tests for the G3-G manual CI gate."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CI_SCRIPT = ROOT / "scripts" / "test-g3g-manual-ci.sh"
PUBLIC_SCRIPT = ROOT / "scripts" / "test-g3g-manual-public.sh"
BUILD_SCRIPT = ROOT / "scripts" / "build-g3g-manual.sh"
POLICY_SCRIPT = ROOT / "scripts" / "g3g-manual-package-policy.sh"


def run_script(
    script: Path,
    *args: str,
    cwd: Path | None = None,
    env_overrides: dict[str, str | None] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for key in (
        "G3G_MANUAL_CI_EVIDENCE_DIR",
        "G3G_MANUAL_AOT_CACHE_DIR",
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
        ["/usr/bin/bash", str(script), *args],
        cwd=ROOT if cwd is None else cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class G3GManualGateTests(unittest.TestCase):
    def test_rejects_unknown_flags_and_extra_arguments(self) -> None:
        for argv in (
            ("--bogus",),
            ("--host", "--container"),
            ("--host", "/tmp/a", "/tmp/b"),
            ("--container", "/tmp/a", "/tmp/b"),
        ):
            with self.subTest(argv=argv):
                result = run_script(CI_SCRIPT, *argv)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("usage:", result.stderr)

        empty = run_script(CI_SCRIPT, "--host", "")
        self.assertNotEqual(empty.returncode, 0)
        self.assertIn("evidence path must not be empty", empty.stderr)

    def test_rejects_evidence_dir_inside_checkout_before_toolchain_or_docker(self) -> None:
        inside = str(ROOT / "build" / "forbidden-g3g-manual-evidence")
        for mode in ("--host", "--container"):
            for style in ("env", "arg"):
                with self.subTest(mode=mode, style=style):
                    if style == "env":
                        result = run_script(
                            CI_SCRIPT,
                            mode,
                            env_overrides={"G3G_MANUAL_CI_EVIDENCE_DIR": inside},
                        )
                    else:
                        result = run_script(CI_SCRIPT, mode, inside)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("evidence must be outside checkout", result.stderr)
                    self.assertFalse(Path(inside).exists())

    def test_rejects_evidence_dir_with_whitespace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            spaced = str(Path(directory) / "g3g manual with spaces")
            for style in ("env", "arg"):
                with self.subTest(style=style):
                    if style == "env":
                        result = run_script(
                            CI_SCRIPT,
                            "--host",
                            env_overrides={"G3G_MANUAL_CI_EVIDENCE_DIR": spaced},
                        )
                    else:
                        result = run_script(CI_SCRIPT, "--host", spaced)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("evidence path must not contain whitespace", result.stderr)
                    self.assertFalse(Path(spaced).exists())

    def test_resolves_relative_evidence_path_from_caller_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            caller_dir = Path(directory)
            # Relative path outside checkout passes evidence-path validation
            # and fails closed on missing toolchain rather than rejecting as inside checkout.
            outside = run_script(
                CI_SCRIPT,
                "--host",
                "rel-evidence",
                cwd=caller_dir,
                env_overrides={
                    "ESHKOL_SOURCE_DIR": str(caller_dir / "missing-src"),
                    "ESHKOL_BUILD_DIR": str(caller_dir / "missing-build"),
                },
            )
            self.assertNotEqual(outside.returncode, 0)
            self.assertNotIn("evidence must be outside checkout", outside.stderr)
            self.assertFalse((ROOT / "rel-evidence").exists())

            # Relative path inside checkout (from repo root) is rejected immediately.
            inside_rel = run_script(
                CI_SCRIPT,
                "--host",
                "build/rel-inside-evidence",
                cwd=ROOT,
            )
            self.assertNotEqual(inside_rel.returncode, 0)
            self.assertIn("evidence must be outside checkout", inside_rel.stderr)
            self.assertFalse((ROOT / "build" / "rel-inside-evidence").exists())

    def test_host_mode_does_not_require_docker_or_rg_and_fails_closed_on_toolchain(self) -> None:
        deps_dir = ROOT / ".deps"
        before_caches = (
            set(deps_dir.glob("eshkol-g3g-manual-*")) if deps_dir.is_dir() else set()
        )
        with tempfile.TemporaryDirectory() as directory:
            shim_bin = Path(directory) / "bin"
            shim_bin.mkdir()
            for forbidden, marker in (
                ("docker", "DOCKER-MUST-NOT-RUN"),
                ("rg", "RG-MUST-NOT-RUN"),
            ):
                shim = shim_bin / forbidden
                shim.write_text(
                    f"#!/usr/bin/bash\necho {marker} >&2\nexit 99\n",
                    encoding="utf-8",
                )
                shim.chmod(0o755)
            evidence_dir = Path(directory) / "evidence"
            result = run_script(
                CI_SCRIPT,
                "--host",
                str(evidence_dir),
                env_overrides={
                    "PATH": f"{shim_bin}:{os.environ.get('PATH', '')}",
                    "ESHKOL_SOURCE_DIR": str(Path(directory) / "missing-src"),
                    "ESHKOL_BUILD_DIR": str(Path(directory) / "missing-build"),
                },
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("DOCKER-MUST-NOT-RUN", result.stderr)
            self.assertNotIn("RG-MUST-NOT-RUN", result.stderr)
            self.assertNotIn("required command not found: docker", result.stderr)
            self.assertNotIn("required command not found: rg", result.stderr)
        after_caches = (
            set(deps_dir.glob("eshkol-g3g-manual-*")) if deps_dir.is_dir() else set()
        )
        self.assertEqual(before_caches, after_caches)

    def test_host_mode_rejects_allow_unsupported_host_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            evidence_dir = Path(directory) / "evidence"
            for value in ("1", "true", "yes"):
                with self.subTest(value=value):
                    result = run_script(
                        CI_SCRIPT,
                        "--host",
                        str(evidence_dir),
                        env_overrides={"ESHKOL_ALLOW_UNSUPPORTED_HOST": value},
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "G3-G manual CI --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST",
                        result.stderr,
                    )

    def test_gates_do_not_require_rg(self) -> None:
        rg_pattern = re.compile(r"(?:^|[;&|(\s])rg\s", re.MULTILINE)
        for script in (CI_SCRIPT, PUBLIC_SCRIPT, BUILD_SCRIPT, POLICY_SCRIPT):
            with self.subTest(script=script.name):
                source = script.read_text(encoding="utf-8")
                self.assertNotIn(" rg ", source)
                self.assertNotIn("\nrg ", source)
                self.assertNotIn("if rg ", source)
                self.assertIsNone(rg_pattern.search(source))

    def test_host_mode_separates_aot_cache_under_deps_and_cleans_up(self) -> None:
        ci_source = CI_SCRIPT.read_text(encoding="utf-8")
        self.assertIn(
            'host_cache_dir="$(mktemp -d "${workspace_root}/.deps/eshkol-g3g-manual-ci-cache.XXXXXX")"',
            ci_source,
        )
        self.assertIn('rm -rf -- "${host_cache_dir}"', ci_source)
        self.assertIn("trap cleanup_and_report EXIT", ci_source)
        self.assertIn('TMPDIR="${host_cache_dir}/tmp"', ci_source)
        self.assertIn('XDG_CACHE_HOME="${host_cache_dir}"', ci_source)
        self.assertIn('G3G_MANUAL_AOT_CACHE_DIR="${host_cache_dir}"', ci_source)
        self.assertIn(
            "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
            ci_source,
        )
        for log_name in (
            "g3g/build.stderr",
            "g3g/compile_api.compile-only.stderr",
            "g3g/public_runtime.compile-only.stderr",
            "g3g/public.compile.stderr",
        ):
            self.assertIn(log_name, ci_source)

        public_source = PUBLIC_SCRIPT.read_text(encoding="utf-8")
        self.assertIn(
            'g3g_cache_parent="${G3G_MANUAL_AOT_CACHE_DIR:-${PROJECT_ROOT}/.deps}"',
            public_source,
        )
        self.assertIn('XDG_CACHE_HOME="${g3g_cache_dir}"', public_source)
        self.assertIn("-u ESHKOL_AOT_MODULE_CACHE_DIR", public_source)
        self.assertIn('TMPDIR="${g3g_cache_dir}/tmp"', public_source)
        self.assertIn("trap 'rm -rf -- \"${g3g_cache_dir}\"' EXIT", public_source)
        self.assertNotIn('XDG_CACHE_HOME="${g3g_evidence}/cache"', public_source)


if __name__ == "__main__":
    unittest.main()
