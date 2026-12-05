"""Fail-closed CLI, host-preflight, and cache-isolation tests for the G3-G P2/G2 CI gate."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CI_SCRIPT = ROOT / "scripts" / "test-g3g-p2g2-ci.sh"
PUBLIC_SCRIPT = ROOT / "scripts" / "test-g3g-p2g2-public.sh"
CLI_SCRIPT = ROOT / "scripts" / "test-cli3-p2g2-generate.sh"
BUILD_SCRIPT = ROOT / "scripts" / "build-g3g-p2g2.sh"
CONSUMER_SCRIPT = ROOT / "scripts" / "build-e1b-consumer-g3g-p2g2.sh"


def run_script(
    script: Path,
    *args: str,
    env_overrides: dict[str, str | None] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for key in (
        "G3G_P2G2_CI_EVIDENCE_DIR",
        "G3G_P2G2_AOT_CACHE_DIR",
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
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class G3GP2G2GateTests(unittest.TestCase):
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
        inside = str(ROOT / "build" / "forbidden-g3g-p2g2-evidence")
        for mode in ("--host", "--container"):
            for style in ("env", "arg"):
                with self.subTest(mode=mode, style=style):
                    if style == "env":
                        result = run_script(
                            CI_SCRIPT,
                            mode,
                            env_overrides={"G3G_P2G2_CI_EVIDENCE_DIR": inside},
                        )
                    else:
                        result = run_script(CI_SCRIPT, mode, inside)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("evidence must be outside checkout", result.stderr)
                    self.assertFalse(Path(inside).exists())

    def test_rejects_evidence_dir_with_whitespace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            spaced = str(Path(directory) / "g3g p2g2 with spaces")
            for style in ("env", "arg"):
                with self.subTest(style=style):
                    if style == "env":
                        result = run_script(
                            CI_SCRIPT,
                            "--host",
                            env_overrides={"G3G_P2G2_CI_EVIDENCE_DIR": spaced},
                        )
                    else:
                        result = run_script(CI_SCRIPT, "--host", spaced)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("evidence path must not contain whitespace", result.stderr)
                    self.assertFalse(Path(spaced).exists())

    def test_host_mode_does_not_require_docker_and_fails_closed_on_toolchain(self) -> None:
        deps_dir = ROOT / ".deps"
        before_caches = (
            set(deps_dir.glob("eshkol-g3g-p2g2-*")) if deps_dir.is_dir() else set()
        )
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
            self.assertNotIn("required command not found: docker", result.stderr)
        after_caches = (
            set(deps_dir.glob("eshkol-g3g-p2g2-*")) if deps_dir.is_dir() else set()
        )
        self.assertEqual(before_caches, after_caches)

    def test_host_mode_rejects_allow_unsupported_host_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            evidence_dir = Path(directory) / "evidence"
            cases = (
                (CI_SCRIPT, "G3-G P2/G2 CI --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST"),
                (PUBLIC_SCRIPT, "G3-G P2/G2 public --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST"),
                (CLI_SCRIPT, "CLI3 P2/G2 generate --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST"),
            )
            for script, expected in cases:
                for value in ("1", "true", "yes"):
                    with self.subTest(script=script.name, value=value):
                        result = run_script(
                            script,
                            "--host",
                            str(evidence_dir),
                            env_overrides={"ESHKOL_ALLOW_UNSUPPORTED_HOST": value},
                        )
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(expected, result.stderr)

    def test_gates_do_not_require_rg(self) -> None:
        rg_pattern = re.compile(r"(?:^|[;&|(\s])rg\s", re.MULTILINE)
        for script in (CI_SCRIPT, PUBLIC_SCRIPT, CLI_SCRIPT, BUILD_SCRIPT, CONSUMER_SCRIPT):
            with self.subTest(script=script.name):
                source = script.read_text(encoding="utf-8")
                self.assertNotIn(" rg ", source)
                self.assertNotIn("\nrg ", source)
                self.assertNotIn("if rg ", source)
                self.assertIsNone(rg_pattern.search(source))

    def test_host_mode_separates_aot_cache_under_deps_and_cleans_up(self) -> None:
        ci_source = CI_SCRIPT.read_text(encoding="utf-8")
        self.assertIn(
            'host_cache_dir="$(mktemp -d "${workspace_root}/.deps/eshkol-g3g-p2g2-ci-cache.XXXXXX")"',
            ci_source,
        )
        self.assertIn('rm -rf -- "${host_cache_dir}"', ci_source)
        self.assertIn("trap cleanup_and_report EXIT", ci_source)
        self.assertIn('G3G_P2G2_AOT_CACHE_DIR="${host_cache_dir}"', ci_source)
        self.assertIn(
            "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
            ci_source,
        )
        for log_name in (
            "g3g/compile_api.compile-only.stderr",
            "g3g/public_runtime.compile-only.stderr",
            "g3g/public.compile.stderr",
            "g3g/sanitize.compile.stderr",
            "cli/compile-only.stderr",
            "cli/normal.compile.stderr",
            "cli/sanitize.compile.stderr",
        ):
            self.assertIn(log_name, ci_source)

        public_source = PUBLIC_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('g3g_cache_parent="${G3G_P2G2_AOT_CACHE_DIR:-${PROJECT_ROOT}/.deps}"', public_source)
        self.assertIn('XDG_CACHE_HOME="${g3g_cache_dir}"', public_source)
        self.assertIn("-u ESHKOL_AOT_MODULE_CACHE_DIR", public_source)
        self.assertIn("trap 'rm -rf -- \"${g3g_cache_dir}\"' EXIT", public_source)
        self.assertNotIn('XDG_CACHE_HOME="${g3g_evidence}/cache"', public_source)

        cli_source = CLI_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('cli_cache_parent="${G3G_P2G2_AOT_CACHE_DIR:-${PROJECT_ROOT}/.deps}"', cli_source)
        self.assertIn('XDG_CACHE_HOME="${cli_cache_dir}"', cli_source)
        self.assertIn("-u ESHKOL_AOT_MODULE_CACHE_DIR", cli_source)
        self.assertIn("trap 'rm -rf -- \"${cli_cache_dir}\"' EXIT", cli_source)
        self.assertNotIn('XDG_CACHE_HOME="${cli_evidence}/cache"', cli_source)

        consumer_source = CONSUMER_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('e1b_cache_parent="${E1B_AOT_CACHE_DIR:-${PROJECT_ROOT}/.deps}"', consumer_source)
        self.assertIn('XDG_CACHE_HOME="${e1b_cache_dir}"', consumer_source)
        self.assertIn("-u ESHKOL_AOT_MODULE_CACHE_DIR", consumer_source)
        self.assertIn('rm -rf -- "${e1b_cache_dir}"', consumer_source)
        self.assertNotIn('XDG_CACHE_HOME="${e1b_tmp}/cache"', consumer_source)


if __name__ == "__main__":
    unittest.main()
