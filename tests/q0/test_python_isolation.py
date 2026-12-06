from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Q0 = ROOT / "tests" / "q0"
G3C4_DEVELOPMENT_SCRIPTS = frozenset({
    ROOT / "scripts" / name
    for name in (
        "check-g3c4-active-call.py",
        "check-g3c4-call-entry.py",
        "check-g3c4-context-cache.py",
        "check-g3c4-generator.py",
        "check-g3c4-full-prefix-forward.py",
        "check-g3c4-i2-prepared-route.py",
        "check-g3c4-last-logit-frame.py",
        "check-g3c4-model-authority.py",
        "check-g3c4-output-reservation.py",
        "check-g3c4-output-prepare.py",
        "check-g3c4-output-decode-ids.py",
        "check-g3c4-output-text.py",
        "check-g3c4-output-envelope.py",
        "check-g3c4-logits-reservation.py",
        "check-g3c4-manual-frame-begin.py",
        "check-g3c4-manual-role0.py",
        "check-g3c4-manual-pre-a2.py",
        "check-g3c4-manual-a2.py",
        "check-g3c4-manual-at.py",
        "check-g3c4-manual-ao.py",
        "check-g3c4-manual-r.py",
        "check-g3c4-manual-tail.py",
        "check-g3c4-manual-frame-commit.py",
        "check-g3c4-manual-role-step.py",
        "check-g3c4-manual-transport.py",
        "check-g3c4-provider-routes.py",
        "check-g3c4-prefill1.py",
        "check-g3c4-prefill2.py",
        "check-g3c4-prefill3.py",
        "check-g3c4-p2g1-pending.py",
        "check-g3c4-p2g1-shell.py",
        "check-g3c4-p2g2-first-frame.py",
        "check-g3c4-p2g2-prefix-commit.py",
        "check-g3c4-p2g2-carrier-bridge.py",
        "check-g3c4-p2g2-eos-first-frame.py",
        "check-g3c4-p2g2-second-frame.py",
        "check-g3c4-p2g2-terminal.py",
        "check-g3c4-p2g2-terminal-ids-clone.py",
        "check-g3c4-p2g2-terminal-pending-anchor.py",
        "check-g3c4-p2g2-terminal-carriers.py",
        "check-g3c4-p2g2-terminal-carrier-retirement.py",
        "check-g3c4-p2g2-terminal-close.py",
        "check-g3c4-p2g2-terminal-i1-clone.py",
        "check-g3c4-p2g2-facade.py",
        "check-g3c4-p2g2-save-reload.py",
        "check-g3c4-terminal-carrier-failures.py",
        "check-g3c4-p2g2-ownership.py",
        "check-g3c4-p2g2-protected-scope.py",
        "check-g3c4-p2g2-t1-prefix-coordinator.py",
        "check-g3c4-prompt-prefill.py",
        "check-g3c4-prompt-t1-borrow.py",
        "check-g3c4-sampler-transport.py",
        "check-g3c4-t1-eval-admission.py",
        "check-g3c4-token-frame.py",
        "check-g3c4-token-forward.py",
        "check-p1-prepared-split.py",
    )
})
DEVELOPMENT_SCRIPTS = frozenset({
    ROOT / "scripts" / "generate-e3-d2-source.py",
    ROOT / "scripts" / "generate-e3-p1-mode-test-variant.py",
    ROOT / "scripts" / "generate-e3-mode-graph-source.py",
    ROOT / "scripts" / "generate-e3-overflow-clamp-overlay.py",
    ROOT / "scripts" / "generate-e3-zero-p1-topology-overlay.py",
    ROOT / "scripts" / "check-e3-p1-contract.py",
    ROOT / "scripts" / "check-tr3-p1-fixed.py",
    ROOT / "scripts" / "check-p1-native-index.py",
    ROOT / "scripts" / "e3-atomic-publish.py",
    ROOT / "scripts" / "launch-e3-r1-stage3-compiled.py",
    ROOT / "scripts" / "run-cli3-downloaded-artifact.py",
    ROOT / "scripts" / "check-g3t-model-admission.py",
    ROOT / "scripts" / "check-g3t-native-context.py",
    ROOT / "scripts" / "check-g3t-generator-constructor.py",
    ROOT / "scripts" / "check-g3t-prefill-sample.py",
    ROOT / "scripts" / "check-g3t-output-text.py",
    ROOT / "scripts" / "check-g3t-final-publication.py",
    ROOT / "scripts" / "check-g3t-zero-budget.py",
    ROOT / "scripts" / "check-g3t-p2-zero-budget.py",
    ROOT / "scripts" / "check-g3t-t1-input.py",
    ROOT / "scripts" / "check-g3t-rng-owner.py",
    ROOT / "scripts" / "check-g3t-generator-rng-input.py",
    ROOT / "scripts" / "check-g3r-rng-import.py",
    ROOT / "scripts" / "check-g3r-committed-history-owner.py",
    ROOT / "scripts" / "check-g3r-committed-save-snapshot.py",
    ROOT / "scripts" / "check-g3r-committed-save-aggregate.py",
    ROOT / "scripts" / "check-g3t-owned-token-input.py",
    ROOT / "scripts" / "check-g3t-ids-owner.py",
    ROOT / "scripts" / "check-g3t-length-owners.py",
    ROOT / "scripts" / "check-g3t-text-result.py",
    ROOT / "scripts" / "check-g3t-full-request-preflight.py",
    ROOT / "scripts" / "check-g3t-manual-logits.py",
    ROOT / "scripts" / "check-g3t-manual-p1-prefill.py",
    ROOT / "scripts" / "check-g3m-prefill-p1.py",
    ROOT / "scripts" / "check-g3t-manual-p2-prefill.py",
    ROOT / "scripts" / "check-g3m-prefill-p2.py",
    ROOT / "scripts" / "check-g3t-manual-decode.py",
    ROOT / "scripts" / "check-g3t-manual-decode-wrapper.py",
    ROOT / "scripts" / "check-g3m-manual-decode.py",
    ROOT / "scripts" / "check-g3t-manual-logits-materialize.py",
    ROOT / "scripts" / "check-g3m-seeded-p1-g1.py",
    ROOT / "scripts" / "check-g3g-package.py",
    ROOT / "scripts" / "check-g3g-g0-package.py",
    ROOT / "scripts" / "check-g3g-manual-package.py",
    ROOT / "scripts" / "check-g3g-p2g2-package.py",
    ROOT / "scripts" / "check-g3r-record-codec.py",
    ROOT / "scripts" / "check-g3r-p1-roster.py",
}) | G3C4_DEVELOPMENT_SCRIPTS
INTEROPERABILITY_TOOLS = frozenset({ROOT / "tools" / "io5" / name for name in (
    "safetensors_interop.py", "gguf_interop.py", "model_mapping.py",
    "quantized_interchange.py",
)})


def development_python(path: Path) -> bool:
    # Exact development-only build/check helpers, never training dependencies.
    return (path.is_relative_to(ROOT / "tests") or path in DEVELOPMENT_SCRIPTS
            or path in INTEROPERABILITY_TOOLS)


class PythonIsolationTests(unittest.TestCase):
    def test_python_and_torch_are_test_only(self) -> None:
        tracked = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.py"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
        python_files = [
            ROOT / item.decode("utf-8")
            for item in tracked.split(b"\0")
            if item
        ]
        for path in python_files:
            with self.subTest(path=path.relative_to(ROOT)):
                self.assertTrue(
                    development_python(path),
                    f"Python entered an unapproved path {path.relative_to(ROOT)}",
                )
        manifest = (ROOT / "eshkol.toml").read_text(encoding="utf-8")
        self.assertNotIn(".py", manifest)
        self.assertNotIn("torch", manifest.lower())
        self.assertTrue((Q0 / "generate_scalar_add.py").is_file())
        self.assertTrue((Q0 / "requirements-oracle.lock").is_file())

    def test_only_exact_development_scripts_are_admitted_outside_tests(self) -> None:
        for path in DEVELOPMENT_SCRIPTS:
            with self.subTest(path=path):
                self.assertTrue(development_python(path))
        for relative in (
            "scripts/generate-other-source.py", "scripts/runtime.py",
            "scripts/generate-e3-d2-source.py.extra.py",
            "scripts/check-e3-p1-contract.py.extra.py",
            "scripts/e3-atomic-publish.py.extra.py",
            "scripts/launch-e3-r1-stage3-compiled.py.extra.py",
            "scripts/nested/launch-e3-r1-stage3-compiled.py",
            "src/launch-e3-r1-stage3-compiled.py",
            "native/launch-e3-r1-stage3-compiled.py",
            "scripts/run-cli3-downloaded-artifact.py.extra.py",
            "native/run-cli3-downloaded-artifact.py",
            "scripts/generate-e3-overflow-clamp-overlay.py.extra.py",
            "scripts/generate-e3-overflow-clamp-overlay-v2.py",
            "scripts/nested/generate-e3-overflow-clamp-overlay.py",
            "src/generate-e3-overflow-clamp-overlay.py",
            "lib/generate-e3-overflow-clamp-overlay.py",
            "native/generate-e3-overflow-clamp-overlay.py",
            "scripts/generate-e3-zero-p1-topology-overlay.py.extra.py",
            "scripts/nested/generate-e3-zero-p1-topology-overlay.py",
            "src/generate-e3-zero-p1-topology-overlay.py",
            "native/generate-e3-zero-p1-topology-overlay.py",
            "scripts/nested/generate-e3-d2-source.py",
            "src/generate-e3-d2-source.py", "lib/runtime.py",
            "internal/e3/runtime.py", "native/runtime.py",
        ):
            with self.subTest(path=relative):
                self.assertFalse(development_python(ROOT / relative))

    def test_g3c4_checker_near_misses_are_rejected(self) -> None:
        for admitted in G3C4_DEVELOPMENT_SCRIPTS:
            for path in (
                admitted.with_name(admitted.name + ".extra.py"),
                ROOT / "scripts" / "nested" / admitted.name,
                ROOT / "src" / admitted.name,
                ROOT / "native" / admitted.name,
            ):
                with self.subTest(path=path.relative_to(ROOT)):
                    self.assertFalse(development_python(path))

    def test_only_exact_interoperability_tools_are_admitted(self) -> None:
        for path in INTEROPERABILITY_TOOLS:
            self.assertTrue(development_python(path))
        for relative in ("tools/io5/runtime.py", "tools/io5/safetensors_interop.py.extra.py",
                         "tools/io5/nested/safetensors_interop.py", "tools/safetensors_interop.py",
                         "lib/safetensors_interop.py", "native/safetensors_interop.py",
                         "tools/io5/gguf_interop.py.extra.py", "tools/io5/nested/gguf_interop.py",
                         "tools/gguf_interop.py", "lib/gguf_interop.py", "native/gguf_interop.py",
                         "tools/io5/model_mapping.py.extra.py", "tools/io5/nested/model_mapping.py",
                         "tools/model_mapping.py", "lib/model_mapping.py", "native/model_mapping.py",
                         "tools/io5/quantized_interchange.py.extra.py",
                         "tools/io5/nested/quantized_interchange.py",
                         "tools/quantized_interchange.py", "lib/quantized_interchange.py",
                         "native/quantized_interchange.py"):
            with self.subTest(path=relative):
                self.assertFalse(development_python(ROOT / relative))

    def test_fixture_reader_has_no_executable_deserialization(self) -> None:
        source = (Q0 / "oracle_format.py").read_text(encoding="utf-8").lower()
        for forbidden in ("pickle", "torch.load", "eval(", "exec(", "importlib"):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
