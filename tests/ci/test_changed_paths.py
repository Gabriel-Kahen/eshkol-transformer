from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.ci import changed_paths as ci_changed_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SELECTOR = PROJECT_ROOT / "tests" / "ci" / "changed_paths.py"


class ChangedPathSelectorTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repository = Path(temporary.name)
        self._git("init", "--quiet")
        self._git("config", "user.name", "CI Test")
        self._git("config", "user.email", "ci-test@example.invalid")

        self._write("README.md", "initial\n")
        self._write("CONTRIBUTING.md", "initial\n")
        self._write("docs/guide.md", "initial\n")
        self._write("src/program.esk", "initial\n")
        self.base = self._commit("initial")

    def _git(self, *arguments: str) -> str:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=self.repository,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return completed.stdout.strip()

    def _write(self, relative_path: str, contents: str) -> None:
        path = self.repository / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")

    def _commit(self, message: str) -> str:
        self._git("add", "--all")
        self._git("commit", "--quiet", "--message", message)
        return self._git("rev-parse", "HEAD")

    def _requires_full_suite(self, head: str) -> bool:
        return ci_changed_paths.requires_full_suite(
            self.base, head, repository=self.repository
        )

    def _run_selector(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SELECTOR), *arguments],
            cwd=self.repository,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def test_root_and_nested_markdown_prose_can_skip_full_suite(self) -> None:
        self._write("README.md", "updated\n")
        self._write("CONTRIBUTING.md", "updated\n")
        self._write("docs/reference/nested.md", "new\n")
        head = self._commit("prose only")
        self.assertFalse(self._requires_full_suite(head))

    def test_code_change_requires_full_suite(self) -> None:
        self._write("src/program.esk", "updated\n")
        head = self._commit("code")
        self.assertTrue(self._requires_full_suite(head))

    def test_io5_tools_tests_locks_and_gate_require_full_coverage(self) -> None:
        for relative in ("tools/io5/gguf_interop.py", "tools/io5/safetensors_interop.py",
                         "tools/io5/model_mapping.py", "tests/io5/test_model_mapping.py",
                         "tests/io5/test_gguf_interop.py", "tests/io5/requirements-gguf-reference.lock",
                         "tests/io5/requirements-reference.lock", "scripts/test-io5.sh",
                         "scripts/test-io5-gguf.sh",
                         "scripts/prepare-io5-ggml-native.sh", "tests/io5/test_gguf_native.py",
                         ".github/workflows/full-coverage.yml"):
            with self.subTest(path=relative):
                base = self._git("rev-parse", "HEAD")
                self._write(relative, "changed\n")
                head = self._commit("IO5 executable change")
                self.assertTrue(ci_changed_paths.requires_full_suite(base, head, self.repository))
                env = dict(CI_REF="refs/heads/main", CI_PUSH_FORCED="false",
                           CI_PUSH_CREATED="false", CI_PUSH_DELETED="false")
                self.assertTrue(ci_changed_paths.push_requires_full_suite(base, head, env, self.repository))

    def test_data4_code_gates_and_oracles_require_full_suite(self) -> None:
        paths = (
            "internal/data4/lib/data4_corpus.esk",
            "internal/data4/lib/data4_report_reader.esk",
            "scripts/test-data4-source.sh",
            "scripts/test-data4-native.sh",
            "tests/data4/data4_runtime.esk",
            "tests/data4/data4_same_aggregate_runtime.esk",
            "tests/data4/check_native_report.py",
            "tests/cli3/test_installed_data4.py",
            "scripts/test-cli3-production-generate.sh",
        )
        base = self.base
        for path in paths:
            with self.subTest(path=path):
                self._write(path, "changed\n")
                head = self._commit(path)
                self.assertTrue(ci_changed_paths.requires_full_suite(
                    base, head, repository=self.repository))
                base = head
        self._write("docs/DATA4_CORPUS_SLICE.md", "report update\n")
        docs = self._commit("DATA4 prose")
        self.assertFalse(ci_changed_paths.requires_full_suite(
            base, docs, repository=self.repository))
        self._write("tests/data4/check_native_report.py", "oracle update\n")
        mixed = self._commit("DATA4 mixed prose and oracle")
        self.assertTrue(ci_changed_paths.requires_full_suite(
            base, mixed, repository=self.repository))

    def test_tr3_public_installed_code_manifests_and_gate_require_full_suite(self) -> None:
        self._git("config", "gc.auto", "0")
        paths = (
            "scripts/test-tr3-public-installed-linked.sh",
            "lib/transformer/trainer.esk",
            "native/tr3_public_installed_root.esk",
            "native/tr3_public_installed_bridge.c",
            "native/tr3_public_installed_exports.txt",
            "native/tr3_public_installed_fe9_source_closure.txt",
            "native/tr3_public_installed_fe9_undefined_symbols.txt",
            "tests/tr3_public_installed/runtime.esk",
            "tests/tr3_public_installed/step_runtime.esk",
            "tests/tr3_public_installed/fresh_resume.esk",
            "tests/tr3_public_installed/evaluate_runtime.esk",
            "tests/tr3_public_installed/one_batch_overfit.esk",
            "tests/tr3_public_installed/heldout_runtime.esk",
            "tests/tr3_public_installed/check_one_batch_overfit.py",
            "tests/tr3_public_installed/check_heldout.py",
            "tests/tr3_metrics/linked_runtime.esk",
        )
        env = dict(CI_REF="refs/heads/main", CI_PUSH_FORCED="false",
                   CI_PUSH_CREATED="false", CI_PUSH_DELETED="false")
        base = self._git("rev-parse", "HEAD")
        for path in paths:
            with self.subTest(path=path):
                self._write(path, "changed\n")
                head = self._commit(path)
                self.assertTrue(ci_changed_paths.requires_full_suite(
                    base, head, repository=self.repository))
                self.assertTrue(ci_changed_paths.push_requires_full_suite(
                    base, head, env, repository=self.repository))
                base = head
        self._write("docs/TR3_PUBLIC_INSTALLED_FACET.md", "prose update\n")
        docs = self._commit("TR3 prose")
        self.assertFalse(ci_changed_paths.requires_full_suite(
            base, docs, repository=self.repository))
        self._write("tests/tr3_public_installed/check_heldout.py", "checker update\n")
        mixed = self._commit("TR3 mixed prose and checker")
        self.assertTrue(ci_changed_paths.requires_full_suite(
            base, mixed, repository=self.repository))

    def test_g3g_p2g2_public_code_manifests_and_gate_require_full_suite(self) -> None:
        self._git("config", "gc.auto", "0")
        paths = (
            "scripts/test-g3g-p2g2-ci.sh",
            "scripts/test-g3g-p2g2-public.sh",
            "scripts/test-cli3-p2g2-generate.sh",
            "scripts/build-g3g-p2g2.sh",
            "scripts/build-e1b-consumer-g3g-p2g2.sh",
            "scripts/g3g-p2g2-package-policy.sh",
            "scripts/check-g3g-p2g2-package.py",
            "lib/transformer/generation_p2g2.esk",
            "src/eshkol_transformer/cli_p2g2.esk",
            "native/g3g_p2g2_package_root.esk",
            "native/g3g_p2g2_package_bridge.c",
            "native/g3g_p2g2_public_extension.esk",
            "native/g3g_p2g2_package_public_exports.txt",
            "native/g3g_p2g2_package_source_closure.txt",
            "tests/g3g_p2g2/public_runtime.esk",
            "tests/g3g_p2g2/check_public_closure.py",
        )
        env = dict(CI_REF="refs/heads/main", CI_PUSH_FORCED="false",
                   CI_PUSH_CREATED="false", CI_PUSH_DELETED="false")
        base = self._git("rev-parse", "HEAD")
        for path in paths:
            with self.subTest(path=path):
                self._write(path, "changed\n")
                head = self._commit(path)
                self.assertTrue(ci_changed_paths.requires_full_suite(
                    base, head, repository=self.repository))
                self.assertTrue(ci_changed_paths.push_requires_full_suite(
                    base, head, env, repository=self.repository))
                base = head
        self._write("docs/g3/G3_C4_P2_G2_PUBLIC_PACKAGE.md", "prose update\n")
        docs = self._commit("G3-G P2/G2 prose")
        self.assertFalse(ci_changed_paths.requires_full_suite(
            base, docs, repository=self.repository))
        self._write("tests/g3g_p2g2/check_public_closure.py", "checker update\n")
        mixed = self._commit("G3-G P2/G2 mixed prose and checker")
        self.assertTrue(ci_changed_paths.requires_full_suite(
            base, mixed, repository=self.repository))

    def test_g3g_manual_public_code_manifests_and_gate_require_full_suite(self) -> None:
        self._git("config", "gc.auto", "0")
        paths = (
            "scripts/test-g3g-manual-ci.sh",
            "scripts/test-g3g-manual-public.sh",
            "scripts/build-g3g-manual.sh",
            "scripts/g3g-manual-package-policy.sh",
            "scripts/check-g3g-manual-package.py",
            "native/g3g_manual_package_root.esk",
            "native/g3g_manual_package_bridge.c",
            "native/g3g_manual_public_extension.esk",
            "native/g3g_manual_package_public_exports.txt",
            "native/g3g_manual_package_source_closure.txt",
            "native/g3g_manual_facades/transformer/generation.esk",
            "native/g3g_manual_facades/transformer/diagnostic_transport.esk",
            "tests/g3g_manual/compile_api.esk",
            "tests/g3g_manual/public_runtime.esk",
            "tests/g3g_manual/check_public_closure.py",
        )
        env = dict(CI_REF="refs/heads/main", CI_PUSH_FORCED="false",
                   CI_PUSH_CREATED="false", CI_PUSH_DELETED="false")
        base = self._git("rev-parse", "HEAD")
        for path in paths:
            with self.subTest(path=path):
                self._write(path, "changed\n")
                head = self._commit(path)
                self.assertTrue(ci_changed_paths.requires_full_suite(
                    base, head, repository=self.repository))
                self.assertTrue(ci_changed_paths.push_requires_full_suite(
                    base, head, env, repository=self.repository))
                base = head
        self._write("docs/g3/G3_G_C2_PUBLIC_MANUAL_PROPOSAL.md", "prose update\n")
        docs = self._commit("G3-G manual prose")
        self.assertFalse(ci_changed_paths.requires_full_suite(
            base, docs, repository=self.repository))
        self._write("tests/g3g_manual/check_public_closure.py", "checker update\n")
        mixed = self._commit("G3-G manual mixed prose and checker")
        self.assertTrue(ci_changed_paths.requires_full_suite(
            base, mixed, repository=self.repository))

    def test_wave4_foundations_code_headers_tests_and_gates_require_full_suite(self) -> None:
        self._git("config", "gc.auto", "0")
        paths = (
            "native/mp4_mixed_precision_provider.c",
            "native/ac4_checkpointing.c",
            "native/pa4_wider_attention_provider.c",
            "native/amd4_hip_observability.c",
            "native/mod5_primitives_provider.c",
            "native/a2_attention_provider.c",
            "include/eshkol_transformer/mp4_mixed_precision_abi.h",
            "include/eshkol_transformer/mp4_loss_scaler_record.h",
            "include/eshkol_transformer/ac4_checkpointing_abi.h",
            "include/eshkol_transformer/pa4_attention_candidate.h",
            "include/eshkol_transformer/pa4_wider_attention_abi.h",
            "include/eshkol_transformer/amd4_hip_abi.h",
            "include/eshkol_transformer/mod5_primitives_abi.h",
            "tests/mp4/test_mp4_provider.c",
            "tests/mp4/test_mp4_mod5_o2.c",
            "tests/mp4/test_ac4_mp4_o2.c",
            "tests/ac4/test_ac4_checkpointing.c",
            "tests/ac4/test_ac4_o2_replay.c",
            "tests/pa4/test_candidate_parity.c",
            "tests/pa4/test_pa4_wider_m3t_o2.c",
            "tests/pa4/test_pa4_wider_mod5_o2.c",
            "tests/pa4_wider/test_pa4_wider_provider.c",
            "tests/amd4/test_amd4_observability.c",
            "tests/amd4/test_amd4_loader.c",
            "scripts/test-wave4-foundations-ci.sh",
            "scripts/test-mp4.sh",
            "scripts/test-mp4-mod5.sh",
            "scripts/test-mp4-mod5-o2.sh",
            "scripts/test-ac4.sh",
            "scripts/test-ac4-o2-replay.sh",
            "scripts/test-ac4-mp4-o2.sh",
            "scripts/test-pa4.sh",
            "scripts/test-pa4-wider.sh",
            "scripts/test-pa4-wider-joint.sh",
            "scripts/test-pa4-wider-m3t.sh",
            "scripts/test-pa4-wider-m3t-o2.sh",
            "scripts/test-pa4-wider-mod5-o2.sh",
            "scripts/test-amd4.sh",
        )
        env = dict(CI_REF="refs/heads/main", CI_PUSH_FORCED="false",
                   CI_PUSH_CREATED="false", CI_PUSH_DELETED="false")
        base = self._git("rev-parse", "HEAD")
        for path in paths:
            with self.subTest(path=path):
                self._write(path, "changed\n")
                head = self._commit(path)
                self.assertTrue(ci_changed_paths.requires_full_suite(
                    base, head, repository=self.repository))
                self.assertTrue(ci_changed_paths.push_requires_full_suite(
                    base, head, env, repository=self.repository))
                base = head
        self._write("docs/wave4_notes.md", "prose update\n")
        docs = self._commit("Wave 4 prose")
        self.assertFalse(ci_changed_paths.requires_full_suite(
            base, docs, repository=self.repository))
        self._write("tests/mp4/test_mp4_provider.c", "test update\n")
        mixed = self._commit("Wave 4 mixed prose and test")
        self.assertTrue(ci_changed_paths.requires_full_suite(
            base, mixed, repository=self.repository))

    def test_wave5_native_code_headers_tests_and_gates_require_full_suite(self) -> None:
        self._git("config", "gc.auto", "0")
        paths = (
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
            "scripts/test-mod5.sh",
            "scripts/test-mod5-o2-continuation.sh",
            "scripts/test-mod5-width16-storage-copy.sh",
            "scripts/test-dist5.sh",
            "scripts/test-dist5-mod5.sh",
            "scripts/test-dist5-weighted-sgd.sh",
            "scripts/test-dist5-weighted-o2.sh",
            "scripts/test-dist5-ac4-mp4-o2.sh",
            "scripts/test-eval5.sh",
            "scripts/test-eval5-g3c4-live-mc.sh",
            "scripts/test-eval5-io5-quant-mod5.sh",
            "scripts/test-io5-quant.sh",
            "scripts/test-io5-quant-mod5-o2-continue.sh",
            "scripts/test-data4-quality-t2-native.sh",
            "scripts/test-beam-cd-composition.sh",
            "scripts/test-constrained-beam.sh",
            "scripts/test-beam-cd-live-cpu.sh",
            "scripts/test-spec-paged-witness.sh",
            "scripts/test-spec-paged-round.sh",
            "scripts/test-spec-live-model.sh",
            "scripts/test-spec-mod5-gqa-paged.sh",
            "scripts/test-paged-kv-model-attention.sh",
            "scripts/test-paged-kv-mod5-gqa.sh",
            "scripts/test-paged-kv-constrained-beam.sh",
        )
        env = dict(CI_REF="refs/heads/main", CI_PUSH_FORCED="false",
                   CI_PUSH_CREATED="false", CI_PUSH_DELETED="false")
        base = self._git("rev-parse", "HEAD")
        for path in paths:
            with self.subTest(path=path):
                self._write(path, "changed\n")
                head = self._commit(path)
                self.assertTrue(ci_changed_paths.requires_full_suite(
                    base, head, repository=self.repository))
                self.assertTrue(ci_changed_paths.push_requires_full_suite(
                    base, head, env, repository=self.repository))
                base = head
        self._write("docs/wave5_notes.md", "prose update\n")
        docs = self._commit("Wave 5 prose")
        self.assertFalse(ci_changed_paths.requires_full_suite(
            base, docs, repository=self.repository))
        self._write("tests/paged_kv/test_mod5_gqa.c", "test update\n")
        mixed = self._commit("Wave 5 mixed prose and test")
        self.assertTrue(ci_changed_paths.requires_full_suite(
            base, mixed, repository=self.repository))

    def test_wave5_aot_code_headers_tests_and_gates_require_full_suite(self) -> None:
        self._git("config", "gc.auto", "0")
        paths = (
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
            "scripts/build-t2-trainer.sh",
            "scripts/build-data4-pipeline.sh",
            "scripts/build-beam-search.sh",
            "scripts/build-constrained-decode.sh",
            "scripts/build-paged-kv.sh",
            "scripts/build-spec-decode.sh",
            "scripts/test-wave5-aot-ci.sh",
            "scripts/test-t2-trainer.sh",
            "scripts/test-data4-pipeline.sh",
            "scripts/test-beam-search.sh",
            "scripts/test-constrained-decode.sh",
            "scripts/test-paged-kv.sh",
            "scripts/test-spec-decode.sh",
        )
        env = dict(CI_REF="refs/heads/main", CI_PUSH_FORCED="false",
                   CI_PUSH_CREATED="false", CI_PUSH_DELETED="false")
        base = self._git("rev-parse", "HEAD")
        for path in paths:
            with self.subTest(path=path):
                self._write(path, "changed\n")
                head = self._commit(path)
                self.assertTrue(ci_changed_paths.requires_full_suite(
                    base, head, repository=self.repository))
                self.assertTrue(ci_changed_paths.push_requires_full_suite(
                    base, head, env, repository=self.repository))
                base = head
        self._write("docs/wave5_aot_notes.md", "prose update\n")
        docs = self._commit("Wave 5 AOT prose")
        self.assertFalse(ci_changed_paths.requires_full_suite(
            base, docs, repository=self.repository))
        self._write("tests/spec_decode/test_spec_decode_aot.esk", "aot update\n")
        mixed = self._commit("Wave 5 AOT mixed prose and test")
        self.assertTrue(ci_changed_paths.requires_full_suite(
            base, mixed, repository=self.repository))

    def test_mixed_prose_and_code_requires_full_suite(self) -> None:
        self._write("docs/guide.md", "updated\n")
        self._write("src/program.esk", "updated\n")
        head = self._commit("mixed")
        self.assertTrue(self._requires_full_suite(head))

    def test_unknown_markdown_path_requires_full_suite(self) -> None:
        self._write("notes/design.md", "new\n")
        head = self._commit("unknown markdown")
        self.assertTrue(self._requires_full_suite(head))

    def test_docs_agents_file_requires_full_suite(self) -> None:
        self._write("docs/AGENTS.md", "instructions\n")
        head = self._commit("operational instructions")
        self.assertTrue(self._requires_full_suite(head))

    def test_root_agents_file_requires_full_suite(self) -> None:
        self._write("AGENTS.md", "instructions\n")
        head = self._commit("root operational instructions")
        self.assertTrue(self._requires_full_suite(head))

    def test_docs_deletion_can_skip_full_suite(self) -> None:
        (self.repository / "docs/guide.md").unlink()
        head = self._commit("delete prose")
        self.assertFalse(self._requires_full_suite(head))

    def test_rename_from_code_to_docs_is_seen_as_code_and_requires_full_suite(
        self,
    ) -> None:
        self._git("mv", "src/program.esk", "docs/program.md")
        head = self._commit("rename code as prose")
        self.assertTrue(self._requires_full_suite(head))

    def test_rename_between_prose_paths_can_skip_full_suite(self) -> None:
        self._git("mv", "docs/guide.md", "docs/renamed.md")
        head = self._commit("rename prose")
        self.assertFalse(self._requires_full_suite(head))

    def test_nul_delimited_diff_accepts_newline_in_docs_filename(self) -> None:
        self._write("docs/line\nbreak.md", "new\n")
        head = self._commit("newline path")
        self.assertFalse(self._requires_full_suite(head))

    def test_empty_diff_requires_full_suite(self) -> None:
        self.assertTrue(self._requires_full_suite(self.base))

    def test_main_push_prose_selection_is_fail_closed(self) -> None:
        self._write("docs/guide.md", "updated\n")
        head = self._commit("push prose")
        env = dict(CI_REF="refs/heads/main", CI_PUSH_FORCED="false",
                   CI_PUSH_CREATED="false", CI_PUSH_DELETED="false")
        select = lambda base, tip, values: ci_changed_paths.push_requires_full_suite(
            base, tip, values, self.repository
        )
        self.assertFalse(select(self.base, head, env))
        for key in env:
            for invalid in ("", "true", "False", "refs/heads/feature"):
                with self.subTest(key=key, value=invalid):
                    self.assertTrue(select(self.base, head, {**env, key: invalid}))
        for base, tip in (("0" * 40, head), ("", head), ("HEAD~1", head),
                          (self.base, self.base), (head, self.base)):
            self.assertTrue(select(base, tip, env))
        self._git("checkout", "--quiet", "--detach", self.base)
        self._write("docs/branch.md", "divergent\n")
        divergent = self._commit("unrelated tip")
        self.assertTrue(select(head, divergent, env))

    def test_main_push_code_and_missing_history_require_full(self) -> None:
        self._write("src/program.esk", "updated\n")
        head = self._commit("push code")
        env = dict(CI_REF="refs/heads/main", CI_PUSH_FORCED="false",
                   CI_PUSH_CREATED="false", CI_PUSH_DELETED="false")
        self.assertTrue(ci_changed_paths.push_requires_full_suite(
            self.base, head, env, self.repository))
        self.assertTrue(ci_changed_paths.push_requires_full_suite(
            "a" * 40, head, env, self.repository))

    def test_shallow_checkout_without_base_commit_requires_full_suite(self) -> None:
        self._write("docs/guide.md", "updated\n")
        head = self._commit("shallow head")
        clone_temporary = tempfile.TemporaryDirectory()
        self.addCleanup(clone_temporary.cleanup)
        shallow = Path(clone_temporary.name) / "shallow"
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--depth=1",
                self.repository.as_uri(),
                str(shallow),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        self.assertTrue(
            ci_changed_paths.requires_full_suite(self.base, head, repository=shallow)
        )

    def test_invalid_or_missing_revisions_require_full_suite(self) -> None:
        cases = (
            ("", self.base),
            (self.base, ""),
            ("missing-base", self.base),
            (self.base, "missing-head"),
            ("--help", self.base),
            ("bad\0base", self.base),
        )
        for base, head in cases:
            with self.subTest(base=base, head=head):
                self.assertTrue(
                    ci_changed_paths.requires_full_suite(
                        base, head, repository=self.repository
                    )
                )

    def test_cli_prints_only_the_boolean_decision(self) -> None:
        self._write("docs/guide.md", "updated\n")
        head = self._commit("cli prose")

        prose = self._run_selector("--base", self.base, "--head", head)
        self.assertEqual(
            (prose.returncode, prose.stdout, prose.stderr), (0, "false\n", "")
        )

        invalid = self._run_selector("--base", "missing", "--head", head)
        self.assertEqual(
            (invalid.returncode, invalid.stdout, invalid.stderr), (0, "true\n", "")
        )

        missing = self._run_selector()
        self.assertEqual(
            (missing.returncode, missing.stdout, missing.stderr), (0, "true\n", "")
        )


if __name__ == "__main__":
    unittest.main()
