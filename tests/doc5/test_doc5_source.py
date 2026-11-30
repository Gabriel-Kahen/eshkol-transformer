from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.doc5.doc5_source_check import (
    ALL_DOC5_DOCS,
    DOC5_API_REFERENCE,
    DOC5_BPE_TUTORIAL,
    DOC5_CORPUS_TUTORIAL,
    Doc5CheckError,
    check_all,
    parse_api_reference,
)

ROOT = Path(__file__).resolve().parents[2]


def _overlay_repo(tmp_dir: Path, overrides: dict[str, str]) -> Path:
    """Create a lightweight overlay view of ROOT with specific relative files replaced."""
    repo = tmp_dir / "repo"
    repo.mkdir()
    for entry in ROOT.iterdir():
        if entry.name in (".git", "build", "__pycache__"):
            continue
        (repo / entry.name).symlink_to(entry)

    for rel, content in overrides.items():
        rel_path = Path(rel)
        parts = rel_path.parts
        cur = repo
        # Replace symlinked directory chain along rel_path with real directories.
        for idx, part in enumerate(parts[:-1]):
            nxt = cur / part
            src = ROOT.joinpath(*parts[: idx + 1])
            if nxt.is_symlink():
                nxt.unlink()
                nxt.mkdir()
                for child in src.iterdir():
                    (nxt / child.name).symlink_to(child)
            elif not nxt.exists():
                nxt.mkdir()
            cur = nxt
        dest = cur / parts[-1]
        if dest.is_symlink() or dest.exists():
            dest.unlink()
        dest.write_text(content, encoding="utf-8")
    return repo


def _minimal_git_checkout(tmp_dir: Path, overrides: dict[str, str] | None = None) -> Path:
    """Build a small self-contained git repo for running scripts/test-doc5-walkthrough.sh."""
    repo = tmp_dir / "mini-git"
    repo.mkdir()
    overrides = overrides or {}

    needed: set[str] = {
        "Makefile",
        "scripts/common.sh",
        "scripts/build-cli3.sh",
        "scripts/test-doc5-walkthrough.sh",
        "scripts/test-cli3-cross-command-chain.sh",
        "toolchain/README.md",
        *ALL_DOC5_DOCS,
    }
    # Include all files referenced by API rows and all docs/*.md linked from DOC5 docs.
    for row in parse_api_reference(ROOT):
        needed.add(row.source)
        for gate in row.gates:
            if gate.startswith("bash "):
                needed.add(gate[len("bash ") :])
    for md in (ROOT / "docs").glob("*.md"):
        needed.add(f"docs/{md.name}")

    for rel in sorted(needed):
        src = ROOT / rel
        if not src.is_file():
            continue
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    for rel, content in overrides.items():
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "doc5-test",
        "GIT_AUTHOR_EMAIL": "doc5-test@example.invalid",
        "GIT_COMMITTER_NAME": "doc5-test",
        "GIT_COMMITTER_EMAIL": "doc5-test@example.invalid",
    }
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        env.pop(var, None)
    subprocess.run(["git", "init", "-q"], cwd=repo, env=env, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, env=env, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "doc5 mutation fixture"],
        cwd=repo,
        env=env,
        check=True,
    )
    return repo


class Doc5SourceContractTests(unittest.TestCase):
    def test_live_doc5_source_contract_passes(self) -> None:
        summary = check_all(ROOT)
        self.assertEqual(summary["total_rows"], 50)
        self.assertEqual(summary["baseline_rows"], 43)
        self.assertEqual(summary["wave4_5_rows"], 7)
        self.assertGreaterEqual(summary["c_header_rows"], 18)

    def test_wave4_5_api_rows_cover_all_five_verified_workstreams(self) -> None:
        rows = parse_api_reference(ROOT)
        by_source = {row.source: row for row in rows}

        dist5 = by_source["include/eshkol_transformer/dist5_collectives_abi.h"]
        self.assertIn("et_dist5_weighted_sync_f32", dist5.symbols)
        self.assertIn("make test-dist5-weighted-o2", dist5.gates)

        spec = by_source["include/eshkol_transformer/spec_paged_round_abi.h"]
        self.assertIn("et_spec_paged_round_stochastic_v1", spec.symbols)
        self.assertIn("make test-spec-paged-round", spec.gates)

        bcd_core = by_source["include/eshkol_transformer/constrained_beam_abi.h"]
        self.assertIn("et_constrained_beam_step_v1", bcd_core.symbols)
        self.assertIn("make test-constrained-beam", bcd_core.gates)

        bcd_aot = by_source["native/constrained_beam_eshkol_bridge.h"]
        self.assertIn("et_cb_aot_step", bcd_aot.symbols)
        self.assertIn("et_cb_aot_index_create_literal_choices", bcd_aot.symbols)
        self.assertIn("make test-constrained-beam", bcd_aot.gates)

        pa4 = by_source["include/eshkol_transformer/pa4_wider_attention_abi.h"]
        self.assertIn("et_pa4_wider_online_provider_v1", pa4.symbols)
        self.assertIn("make test-pa4-wider-m3t", pa4.gates)

        io5_hdr = by_source["include/eshkol_transformer/io5_quant_abi.h"]
        self.assertIn("et_io5_dequantize_q8_0", io5_hdr.symbols)
        self.assertIn("make test-io5-external-q8-mod5", io5_hdr.gates)

        io5_cli = by_source["tools/io5/quantized_interchange.py"]
        self.assertIn("gguf-to-c1", io5_cli.symbols)
        self.assertIn("--external", io5_cli.symbols)
        self.assertIn("make test-io5-external-q8-mod5", io5_cli.gates)

    def test_mutation_misspelled_c_header_symbols_fail_closed(self) -> None:
        api_text = (ROOT / DOC5_API_REFERENCE).read_text(encoding="utf-8")
        mutations = (
            ("et_dist5_weighted_sync_f32", "et_dist5_weighted_sync_f33"),
            ("et_spec_paged_round_stochastic_v1", "et_spec_paged_round_stochastic_v2"),
            ("et_cb_aot_step", "et_cb_aot_step_typo"),
            ("et_pa4_wider_online_provider_v1", "et_pa4_wider_online_provider_v2"),
            ("et_io5_dequantize_q8_0", "et_io5_dequantize_q8_1"),
        )
        for old, new in mutations:
            with self.subTest(symbol=new):
                self.assertIn(old, api_text)
                with tempfile.TemporaryDirectory() as tmp:
                    repo = _overlay_repo(
                        Path(tmp),
                        {DOC5_API_REFERENCE: api_text.replace(old, new, 1)},
                    )
                    with self.assertRaisesRegex(Doc5CheckError, new):
                        check_all(repo)

    def test_mutation_comment_only_c_header_symbol_fails_closed(self) -> None:
        api_text = (ROOT / DOC5_API_REFERENCE).read_text(encoding="utf-8")
        hdr_rel = "native/constrained_beam_eshkol_bridge.h"
        hdr_text = (ROOT / hdr_rel).read_text(encoding="utf-8")
        mutated_hdr = hdr_text + "\n/* et_cb_aot_comment_only_ghost */\n// et_cb_aot_line_comment_ghost\n"
        for ghost in ("et_cb_aot_comment_only_ghost", "et_cb_aot_line_comment_ghost", "logits_rows"):
            with self.subTest(symbol=ghost):
                mutated_api = api_text.replace(
                    "`et_cb_aot_f64_bits`",
                    f"`et_cb_aot_f64_bits`, `{ghost}`",
                    1,
                )
                with tempfile.TemporaryDirectory() as tmp:
                    repo = _overlay_repo(
                        Path(tmp),
                        {
                            hdr_rel: mutated_hdr,
                            DOC5_API_REFERENCE: mutated_api,
                        },
                    )
                    with self.assertRaisesRegex(Doc5CheckError, ghost):
                        check_all(repo)

    def test_mutation_misspelled_python_cli_or_symbol_fails_closed(self) -> None:
        api_text = (ROOT / DOC5_API_REFERENCE).read_text(encoding="utf-8")
        for old, new in (
            ("gguf-to-c1", "gguf-to-c99"),
            ("decode_quantized_gguf", "decode_quantized_gguf_typo"),
        ):
            with self.subTest(symbol=new):
                with tempfile.TemporaryDirectory() as tmp:
                    repo = _overlay_repo(
                        Path(tmp),
                        {DOC5_API_REFERENCE: api_text.replace(old, new, 1)},
                    )
                    with self.assertRaisesRegex(Doc5CheckError, new):
                        check_all(repo)

    def test_mutation_missing_script_gate_fails_closed(self) -> None:
        api_text = (ROOT / DOC5_API_REFERENCE).read_text(encoding="utf-8")
        mutated = api_text.replace(
            "`bash scripts/test-constrained-beam.sh`",
            "`bash scripts/test-constrained-beam-missing.sh`",
            1,
        )
        self.assertNotEqual(api_text, mutated)
        with tempfile.TemporaryDirectory() as tmp:
            repo = _overlay_repo(Path(tmp), {DOC5_API_REFERENCE: mutated})
            with self.assertRaisesRegex(Doc5CheckError, "missing script"):
                check_all(repo)

    def test_mutation_stale_makefile_target_fails_closed(self) -> None:
        api_text = (ROOT / DOC5_API_REFERENCE).read_text(encoding="utf-8")
        mutated_api = api_text.replace(
            "`make test-dist5-weighted-o2`",
            "`make test-dist5-weighted-o99`",
            1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = _overlay_repo(Path(tmp), {DOC5_API_REFERENCE: mutated_api})
            with self.assertRaisesRegex(Doc5CheckError, "test-dist5-weighted-o99"):
                check_all(repo)

        tut_text = (ROOT / DOC5_CORPUS_TUTORIAL).read_text(encoding="utf-8")
        mutated_tut = tut_text.replace(
            "`make test-pa4-wider-m3t`",
            "`make test-pa4-wider-m99t`",
            1,
        )
        self.assertNotEqual(tut_text, mutated_tut)
        with tempfile.TemporaryDirectory() as tmp:
            repo = _overlay_repo(Path(tmp), {DOC5_CORPUS_TUTORIAL: mutated_tut})
            with self.assertRaisesRegex(Doc5CheckError, "test-pa4-wider-m99t"):
                check_all(repo)

    def test_mutation_missing_source_file_fails_closed(self) -> None:
        api_text = (ROOT / DOC5_API_REFERENCE).read_text(encoding="utf-8")
        mutated = api_text.replace(
            "`native/constrained_beam_eshkol_bridge.h`",
            "`native/nonexistent_bridge.h`",
            1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = _overlay_repo(Path(tmp), {DOC5_API_REFERENCE: mutated})
            with self.assertRaisesRegex(Doc5CheckError, "missing source"):
                check_all(repo)

    def test_mutation_malformed_symbol_or_gate_cell_fails_closed(self) -> None:
        api_text = (ROOT / DOC5_API_REFERENCE).read_text(encoding="utf-8")
        bad_sym = api_text.replace(
            "`et_constrained_beam_step_v1`",
            "`et_constrained_beam_step_v1` trailing_prose",
            1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = _overlay_repo(Path(tmp), {DOC5_API_REFERENCE: bad_sym})
            with self.assertRaisesRegex(Doc5CheckError, "malformed symbol cell"):
                check_all(repo)

        bad_gate = api_text.replace(
            "`bash scripts/test-io5-external-q8-mod5.sh`",
            "`python3 scripts/test-io5-external-q8-mod5.sh`",
            1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = _overlay_repo(Path(tmp), {DOC5_API_REFERENCE: bad_gate})
            with self.assertRaisesRegex(Doc5CheckError, "unrecognized gate"):
                check_all(repo)

    def test_mutation_broken_markdown_link_fails_closed(self) -> None:
        for doc_rel in ALL_DOC5_DOCS:
            with self.subTest(doc=doc_rel):
                text = (ROOT / doc_rel).read_text(encoding="utf-8")
                mutated = text + "\nSee [broken](NONEXISTENT_DOC5_TARGET.md).\n"
                with tempfile.TemporaryDirectory() as tmp:
                    repo = _overlay_repo(Path(tmp), {doc_rel: mutated})
                    with self.assertRaisesRegex(Doc5CheckError, "NONEXISTENT_DOC5_TARGET.md"):
                        check_all(repo)

    def test_mutation_wave4_5_missing_opt_in_boundary_fails_closed(self) -> None:
        api_text = (ROOT / DOC5_API_REFERENCE).read_text(encoding="utf-8")
        mutated = api_text.replace(
            "Opt-in zero-allocation failure-atomic native constrained beam step",
            "Default zero-allocation failure-atomic native constrained beam step",
            1,
        )
        self.assertNotEqual(api_text, mutated)
        with tempfile.TemporaryDirectory() as tmp:
            repo = _overlay_repo(Path(tmp), {DOC5_API_REFERENCE: mutated})
            with self.assertRaisesRegex(Doc5CheckError, "opt-in boundary"):
                check_all(repo)

    def test_mutation_bash_walkthrough_checker_fails_closed(self) -> None:
        """Verify scripts/test-doc5-walkthrough.sh --check-source itself fails closed."""
        api_text = (ROOT / DOC5_API_REFERENCE).read_text(encoding="utf-8")
        bpe_text = (ROOT / DOC5_BPE_TUTORIAL).read_text(encoding="utf-8")
        hdr_rel = "include/eshkol_transformer/dist5_collectives_abi.h"
        hdr_text = (ROOT / hdr_rel).read_text(encoding="utf-8")

        def run_bash_check(overrides: dict[str, str]) -> subprocess.CompletedProcess[str]:
            with tempfile.TemporaryDirectory() as tmp:
                repo = _minimal_git_checkout(Path(tmp), overrides)
                env = {**os.environ, "DOC5_SKIP_PY_TESTS": "1"}
                return subprocess.run(
                    ["/usr/bin/bash", "scripts/test-doc5-walkthrough.sh", "--check-source"],
                    cwd=repo,
                    env=env,
                    capture_output=True,
                    text=True,
                )

        clean = run_bash_check({})
        self.assertEqual(clean.returncode, 0, msg=clean.stdout + clean.stderr)
        self.assertIn("verified 50 source rows", clean.stdout)

        cases = (
            (
                "misspelled_symbol",
                {
                    DOC5_API_REFERENCE: api_text.replace(
                        "et_dist5_weighted_sync_f32", "et_dist5_weighted_sync_f33", 1
                    )
                },
                "et_dist5_weighted_sync_f33",
            ),
            (
                "comment_only_c_header_symbol",
                {
                    hdr_rel: hdr_text + "\n/* et_dist5_ghost_in_comment */\n",
                    DOC5_API_REFERENCE: api_text.replace(
                        "`et_dist5_weighted_sync_f32`",
                        "`et_dist5_weighted_sync_f32`, `et_dist5_ghost_in_comment`",
                        1,
                    ),
                },
                "et_dist5_ghost_in_comment",
            ),
            (
                "missing_script_gate",
                {
                    DOC5_API_REFERENCE: api_text.replace(
                        "`bash scripts/test-constrained-beam.sh`",
                        "`bash scripts/test-missing-wave5.sh`",
                        1,
                    )
                },
                "missing script",
            ),
            (
                "stale_makefile_target",
                {
                    DOC5_API_REFERENCE: api_text.replace(
                        "`make test-spec-paged-round`",
                        "`make test-spec-paged-round-stale`",
                        1,
                    )
                },
                "test-spec-paged-round-stale",
            ),
            (
                "broken_bpe_tutorial_link",
                {
                    DOC5_BPE_TUTORIAL: bpe_text + "\nSee [missing](MISSING_BPE_LINK.md).\n",
                },
                "MISSING_BPE_LINK.md",
            ),
        )
        for label, overrides, expected_err in cases:
            with self.subTest(case=label):
                proc = run_bash_check(overrides)
                self.assertNotEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
                self.assertIn(expected_err, proc.stderr)


if __name__ == "__main__":
    unittest.main()
