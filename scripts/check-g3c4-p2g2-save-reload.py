#!/usr/bin/env python3
"""Static AST, arity, extern ABI, no-nested-m3-call, contract coverage,
confinement, and macro-off preprocessing checker for the opt-in G3-C4 P2/G2
C1 save/reload and trained-weight multi-token/EOS generation witness.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.c2.test_handler_order import lists, need, parse

FIXTURE = "tests/g3c4/p2_g2_save_reload_test.esk"
CHECKER = "scripts/check-g3c4-p2g2-save-reload.py"
RUNNER = "scripts/test-g3c4-p2g2-save-reload.sh"
CLOSURE = "native/g3c4_p2g2_save_reload_source_closure.txt"
CONTRACT = "docs/g3/G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md"

EXPECTED_EXTERNS = {
    "sr-idle": ["extern", "i64", "sr-idle", "ptr", ":real",
                "et_g3c4_terminal_close_test_idle_v1"],
    "sr-cache-len": ["extern", "i64", "sr-cache-len", "ptr", ":real",
                     "et_g3c4_terminal_close_test_cache_len_v1"],
    "sr-live-clones": ["extern", "i64", "sr-live-clones", ":real",
                       "et_g3c4_terminal_i1_clone_test_live_count_v1"],
    "sr-live-outputs": ["extern", "i64", "sr-live-outputs", ":real",
                        "et_g3c4_facade_test_live_terminal_output_count_v1"],
    "sr-gen-rng-word": ["extern", "i64", "sr-gen-rng-word", "ptr", "i64",
                        ":real", "et_g3c4_facade_test_generator_rng_word_v1"],
    "sr-raw-atomic-write": ["extern", "i64", "sr-raw-atomic-write",
                            "ptr", "ptr", "i64", "i64", ":real",
                            "et_checkpoint_io_atomic_write_v1"],
}

EXPECTED_CALL_ARITIES = {
    "c1-persistence-policy-internal": {5},
    "c1-checkpoint-encode-state-internal": {3},
    "c1-checkpoint-decode-state-internal": {4},
    "c1-checkpoint-save-state-internal!": {5},
    "c1-checkpoint-load-state-internal": {4},
    "c1-checkpoint-load-module-internal!": {5},
    "c1-checkpoint-inspect-internal": {2},
    "c1-checkpoint-metadata-ref-internal": {2},
    "module-state-dict": {1},
    "module-load-state-dict!": {2},
    "state-dict-release!": {1},
    "g3c4-model-create-seeded-internal": {1},
    "g3c4-p2g2-facade-generator-create": {3},
    "g3c4-p2g2-facade-generator-close!": {1},
    "g3c4-p2g2-facade-input-create": {1},
    "g3c4-p2g2-facade-tensor-release!": {1},
    "g3c4-p2g2-facade-generate!": {2},
    "g3c4-p2g2-facade-result-token-count": {1},
    "g3c4-p2g2-facade-result-stop-reason": {1},
    "g3c4-p2g2-facade-result-ids": {1},
    "g3c4-p2g2-facade-result-text": {1},
    "g3c4-p2g2-facade-result-cache-length": {1},
    "g3c4-p2g2-facade-result-rng": {1},
    "g3c4-p2g2-facade-result-release!": {1},
}


def check_closure():
    base = (ROOT / "native/g3c4_p2g2_facade_source_closure.txt").read_text().splitlines()
    additions = [FIXTURE, CHECKER, RUNNER, CLOSURE]
    closure = (ROOT / CLOSURE).read_text().splitlines()
    need(closure == base + additions, "P2/G2 save-reload closure mismatch")
    need(len(closure) == len(set(closure)), "duplicate entries in closure")
    for rel in closure:
        need((ROOT / rel).is_file(), f"missing closure file: {rel}")


def check_fixture_contract(text: str) -> bool:
    required = (
        '(load "g3c4_p2g2_facade_extension.esk")',
        "(require c1_sha256)",
        "(module-state-dict",
        "(module-load-state-dict!",
        "(state-dict-release!",
        "(c1-checkpoint-save-state-internal!",
        "(c1-checkpoint-load-state-internal",
        "(c1-checkpoint-load-module-internal!",
        "(c1-checkpoint-inspect-internal",
        "(g3c4-p2g2-facade-generator-create",
        "(g3c4-p2g2-facade-generate!",
        "(sr-make-m3-pos2x4-c1-bytes",
        "(= (* unique-elems 4) 4768)",
        "'diagnostic-c4-p2g2",
        "\"in-process\"",
        "\"save-process\"",
        "\"reload-process\"",
        "corrupt payload byte",
        "corrupt header byte",
        "wrong-shape M3/C2 [2,4] checkpoint",
        "missing parameter checkpoint",
        "tampered stripped tie metadata",
        "tampered conflicting tied payloads",
        "missing checkpoint file path",
    )
    forbidden = (
        "for-each",
        "g3c4-public-generator-generate",
        "cli3-generate",
        "(export ",
        "(provide ",
    )
    return (
        all(item in text for item in required)
        and text.count("(module-load-state-dict!") == 2
        and text.count("(c1-checkpoint-save-state-internal!") == 4
        and text.count("(c1-checkpoint-load-module-internal!") == 12
        and text.count("(c1-checkpoint-inspect-internal") == 2
        and text.count("(sr-make-m3-pos2x4-c1-bytes") == 2
        and not any(item in text for item in forbidden)
    )


def check_ast_and_arities():
    text = (ROOT / FIXTURE).read_text(encoding="utf-8")
    tree = parse(text)

    externs = [node for node in tree if node[:1] == ["extern"]]
    need(len(externs) == len(EXPECTED_EXTERNS),
         f"unexpected extern count: {len(externs)}")
    for decl in externs:
        name = decl[2]
        need(name in EXPECTED_EXTERNS, f"unexpected extern: {name}")
        need(decl == EXPECTED_EXTERNS[name],
             f"extern ABI mismatch for {name}: {decl}")

    for node in lists(tree):
        if not node or not isinstance(node[0], str):
            continue
        head = node[0]
        need(head != "for-each", f"{FIXTURE}: for-each is unavailable under --no-stdlib")
        need(head != "m3-call", f"{FIXTURE}: witness must not open raw m3-call")
        if head in EXPECTED_CALL_ARITIES:
            arity = len(node) - 1
            need(
                arity in EXPECTED_CALL_ARITIES[head],
                f"{FIXTURE}: wrong arity {arity} for {head}, expected {EXPECTED_CALL_ARITIES[head]}",
            )

    need(check_fixture_contract(text), "P2/G2 save-reload fixture contract failed")

    mutations = (
        ("(module-load-state-dict!", "(list"),
        ("(c1-checkpoint-save-state-internal!", "(list"),
        ("(c1-checkpoint-load-module-internal!", "(list"),
        ("(c1-checkpoint-inspect-internal", "(list"),
        ("(g3c4-p2g2-facade-generate!", "(list"),
        ("(sr-make-m3-pos2x4-c1-bytes", "(list"),
        ("(= (* unique-elems 4) 4768)", "#t"),
        ("\"reload-process\"", "\"noop\""),
    )
    for original, replacement in mutations:
        need(original in text, f"missing mutation anchor: {original}")
        need(
            not check_fixture_contract(text.replace(original, replacement, 1)),
            f"mutation survived: {original!r}",
        )
    return len(mutations)


def check_confinement():
    pattern = r"g3c4[-_]p2g2[-_]save[-_]reload|p2_g2_save_reload"
    files = set(
        subprocess.check_output(
            ["git", "grep", "--untracked", "-IlzE", pattern, "--", "."],
            cwd=ROOT,
            text=True,
        ).rstrip("\0").split("\0")
    ) - {""}
    allowed = {
        FIXTURE,
        CHECKER,
        RUNNER,
        CLOSURE,
        CONTRACT,
        "docs/ROADMAP.md",
        "scripts/check-g3c4-p2g2-facade.py",
        "scripts/check-g3c4-p2g2-terminal-i1-clone.py",
        "scripts/check-g3c4-p2g2-terminal-close.py",
        "scripts/check-g3c4-p2g2-terminal-carrier-retirement.py",
        "tests/g3c4/test_p2_g2_terminal_idle_input.py",
        "tests/q0/test_python_isolation.py",
    }
    extra = files - allowed
    need(not extra,
         f"P2/G2 save-reload references escaped opt-in projection: {sorted(extra)}")


def check_macro_off(cc: str):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/check-g3c4-p2g2-terminal.py"), "--cc", cc],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/check-g3c4-p2g2-terminal-ids-clone.py"), "--cc", cc],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cc", default=None)
    args = parser.parse_args()
    check_closure()
    mutants = check_ast_and_arities()
    check_confinement()
    if args.cc:
        check_macro_off(args.cc)
    print(f"G3-C4 P2/G2 save-reload static PASS: externs={len(EXPECTED_EXTERNS)} mutants={mutants}")


if __name__ == "__main__":
    main()
