#!/usr/bin/env python3
"""Static AST, arity, extern ABI, tail-whitelist, mutation, confinement, and
macro-off preprocessing checker for the private P2/G2 terminal close coordinator.
"""
import argparse
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.c2.test_handler_order import definition, form, lists, need, parse

EXTENSION = "native/g3c4_p2g2_terminal_close_extension.esk"
FIXTURE = "tests/g3c4/p2_g2_terminal_close_test.esk"
FEATURE_OFF = "tests/g3c4/p2_g2_terminal_close_feature_off_test.esk"
NATIVE_BRIDGE = "tests/g3c4/p2_g2_terminal_close_native.c"
NATIVE_GATE = "tests/g3c4/test_p2_g2_terminal_close_native.c"
RUNNER = "scripts/test-g3c4-p2g2-terminal-close.sh"
LEASE_RUNNER = "tests/g3c4/test-p2-g2-call-i1-lease.sh"
CLOSURE = "native/g3c4_p2g2_terminal_close_source_closure.txt"
CONTRACT = "docs/g3/G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md"

TAIL = "g3c4-p2g2-terminal-close-commit-tail!"
FAIL_STOP = "g3c4-p2g2-terminal-close-fail-stop"
RETIRE_TAIL = "g3c4-p2g2-terminal-carrier-retirement-tail!"

EXPECTED_EXTERNS = {
    FAIL_STOP: ["extern", "void", FAIL_STOP, "i64", ":real", "_Exit"],
    "g3c4-p2g2-native-eos-first-frame": [
        "extern", "i64", "g3c4-p2g2-native-eos-first-frame",
        "ptr", "ptr", "ptr", "i64", ":real",
        "et_g3c4_private_p2g2_eos_first_frame_carrier_v1",
    ],
    "g3c4-p2g2-native-second-frame": [
        "extern", "i64", "g3c4-p2g2-native-second-frame",
        "ptr", "ptr", "ptr", "i64", ":real",
        "et_g3c4_private_p2g2_second_frame_carrier_v1",
    ],
    "g3c4-p2g2-native-terminal-commit": [
        "extern", "i64", "g3c4-p2g2-native-terminal-commit",
        "ptr", "ptr", "ptr", "i64", "ptr", "i64", ":real",
        "et_g3c4_private_p2g2_terminal_commit_v1",
    ],
    "g3c4-p2g2-native-terminal-snapshot": [
        "extern", "i64", "g3c4-p2g2-native-terminal-snapshot",
        "ptr", "ptr", "i64", ":real",
        "et_g3c4_private_p2g2_terminal_snapshot_v1",
    ],
}

EXPECTED_CALL_ARITIES = {
    FAIL_STOP: {1},
    "g3c4-p2g2-native-eos-first-frame": {4},
    "g3c4-p2g2-native-second-frame": {4},
    "g3c4-p2g2-native-terminal-commit": {6},
    "g3c4-p2g2-native-terminal-snapshot": {3},
    "g3c4-p2g2-terminal-close-commit-tail!": {1},
    "g3c4-p2g2-terminal-close-internal": {2},
    "g3c4-p2g2-terminal-close-probed-internal": {3},
    "g3c4-p2g2-terminal-output-entry-live": {2},
    "g3c4-p2g2-terminal-output-release-internal!": {1},
    "g3c4-p2g2-terminal-output-snapshot-internal": {1},
    "g3c4-p2g2-terminal-carriers-capture-retirement": {3},
    "g3c4-p2g2-terminal-carrier-retirement-tail!": {1},
    "g3c4-p2g2-terminal-idle-input-preflight": {3},
}


def check_closure():
    base = (ROOT / "native/g3c4_p2g2_t1_prefix_coordinator_source_closure.txt").read_text().splitlines()
    additions = [
        "native/g3c4_p2g2_terminal_idle_input_extension.esk",
        "native/g3c4_p2g2_terminal_carriers_extension.esk",
        "native/g3c4_p2g2_terminal_carrier_retirement_extension.esk",
        EXTENSION,
        NATIVE_BRIDGE,
        NATIVE_GATE,
        FIXTURE,
        FEATURE_OFF,
        LEASE_RUNNER,
        "scripts/check-g3c4-p2g2-terminal-close.py",
        RUNNER,
        CONTRACT,
        CLOSURE,
    ]
    closure = (ROOT / CLOSURE).read_text().splitlines()
    need(closure == base + additions, "terminal close closure mismatch")
    need(len(closure) == len(set(closure)), "duplicate entries in closure")
    for rel in closure:
        need((ROOT / rel).is_file(), f"missing closure file: {rel}")


def check_source_contract(candidate: str) -> bool:
    required = (
        "(extern void g3c4-p2g2-terminal-close-fail-stop i64 :real _Exit)",
        "et_g3c4_private_p2g2_eos_first_frame_carrier_v1",
        "et_g3c4_private_p2g2_second_frame_carrier_v1",
        "et_g3c4_private_p2g2_terminal_commit_v1",
        "et_g3c4_private_p2g2_terminal_snapshot_v1",
        "(define g3c4-p2g2-terminal-anchors (vector '()))",
        "(let ((terminal-anchor-proofs (vector '())))",
        "(g3c4-p2g2-terminal-idle-input-preflight",
        "(g3c4-p2g2-terminal-carriers-create)",
        "(g3c4-p2g2-terminal-carriers-capture-retirement",
        "(g3c4-p2g2-terminal-carrier-retirement-tail! retirement)",
        "(g3c4-p2g2-protected-abort! call)",
        "(g3c4-p2g2-terminal-carriers-retire! bundle)",
        "(t1-private-g3-decode-raw-into!",
        "'p2g2-terminal-output",
        "(bytevector-u8-set! committed-barrier 0 1)",
        "(g3c4-p2g2-terminal-close-commit-tail!",
        "(g3c4-p2g2-terminal-close-probed-internal generator input #f)",
        "(g3c4-native-output-release output-native)",
        "(g3c4-p2g2-native-terminal-snapshot output-native dest 72)",
        "(= (g3c4-p2g2-terminal-shell-count shell) 1)",
    )
    forbidden = (
        "g3c4-native-call-finish",
        "g3c4-native-generation-frame-commit",
        "g3c4-p2g1-output-publish!",
        "first-enrollment-probe",
        "(export ",
        "(provide ",
    )
    return (
        all(item in candidate for item in required)
        and candidate.count("'p2g2-terminal-output") == 3
        and candidate.count("(= (g3c4-p2g2-terminal-shell-count shell) 1)") == 2
        and not any(item in candidate for item in forbidden)
    )


def check_ast_and_arities():
    roots = {
        path: parse((ROOT / path).read_text(encoding="utf-8"))
        for path in (EXTENSION, FIXTURE, FEATURE_OFF)
    }

    # Verify exact extern declarations in EXTENSION.
    externs = [node for node in roots[EXTENSION] if node[:1] == ["extern"]]
    need(len(externs) == len(EXPECTED_EXTERNS), f"unexpected extern count: {len(externs)}")
    for decl in externs:
        name = decl[2]
        need(name in EXPECTED_EXTERNS, f"unexpected extern: {name}")
        need(decl == EXPECTED_EXTERNS[name], f"extern ABI mismatch for {name}: {decl}")

    # Verify arity of every call to checked functions across all three .esk files.
    for path, tree in roots.items():
        for node in lists(tree):
            if not node or not isinstance(node[0], str):
                continue
            head = node[0]
            if head in EXPECTED_CALL_ARITIES:
                # Skip (define (fn ...)) definition headers.
                if path == EXTENSION and len(node) >= 2 and isinstance(node[1], list) and node[1][:1] == ["capture"]:
                    continue
                arity = len(node) - 1
                need(
                    arity in EXPECTED_CALL_ARITIES[head],
                    f"{path}: wrong arity {arity} for {head}, expected {EXPECTED_CALL_ARITIES[head]}",
                )

    # Audit the irreversible no-failure commit tail strictly.
    tail = definition(roots, TAIL, EXTENSION)
    need(tail[1] == [TAIL, ["capture", ":", "vector"]], "fixed commit tail ABI")
    tail_forms = list(lists(tail[2:]))
    allowed = {
        "let", "let*", "if", "and", "not", "eq?", "vector-ref", "vector-set!",
        "bytevector-u8-ref", "bytevector-u8-set!", FAIL_STOP, RETIRE_TAIL,
    }
    operators = {
        node[0] for node in tail_forms
        if node and isinstance(node[0], str)
        and node != ["barrier", ["vector-ref", "capture", "0"]]
        and not (
            len(node) == 2 and isinstance(node[1], list)
            and node[1][:2] == ["vector-ref", "capture"]
        )
    }
    need(operators <= allowed, f"unexpected commit tail operations: {sorted(operators - allowed)}")
    activation = tail[2]
    need(
        activation[2] == form(f"""
            (if (eq? (bytevector-u8-ref barrier 0) 1)
                (bytevector-u8-set! barrier 0 2)
                ({FAIL_STOP} 134))
        """),
        "one-use barrier transition must precede all commit-tail writes",
    )
    need(
        form(f"({RETIRE_TAIL} retirement)") in tail_forms,
        "commit tail must invoke the audited carrier retirement tail",
    )
    for forbidden_in_tail in ("probe", "run-probe", "make-vector", "make-bytevector",
                              "cons", "vector", "g3c4-registry-find",
                              "g3c4-native-call-abort", "g3c4-native-call-finish",
                              "t1-private-g3-decode-raw-into!"):
        need(
            all(node[:1] != [forbidden_in_tail] for node in tail_forms),
            f"forbidden operation in commit tail: {forbidden_in_tail}",
        )

    # Verify ordering inside the coordinator source.
    ext_text = (ROOT / EXTENSION).read_text(encoding="utf-8")
    need(check_source_contract(ext_text), "terminal close source contract failed")
    commit_pos = ext_text.index("(g3c4-p2g2-native-terminal-commit")
    barrier_pos = ext_text.index("(bytevector-u8-set! committed-barrier 0 1)")
    tail_call_pos = ext_text.index("(g3c4-p2g2-terminal-close-commit-tail!", commit_pos)
    need(commit_pos < barrier_pos < tail_call_pos, "wrong commit/barrier/tail ordering")
    after_commit = ext_text[commit_pos:ext_text.index("(set! g3c4-p2g2-terminal-close-internal")]
    need("(run-probe " not in after_commit, "no probe may follow native terminal commit")
    need("(t1-private-g3-decode-raw-into!" not in after_commit, "no decode may follow native terminal commit")
    need("(g3c4-registry-find" not in after_commit, "no registry search may follow native terminal commit")

    # Feature-off test must NOT load ownership gate.
    off_text = (ROOT / FEATURE_OFF).read_text(encoding="utf-8")
    need("g3c4_p2g2_ownership_extension.esk" not in off_text, "feature-off test loaded ownership gate")
    need("terminal close rejects feature-off entry" in off_text, "missing feature-off rejection check")

    # Mutation checks on EXTENSION.
    mutations = (
        ("(bytevector-u8-set! committed-barrier 0 1)", "#t"),
        ("(g3c4-p2g2-terminal-carrier-retirement-tail! retirement)", "#t"),
        ("(g3c4-p2g2-protected-abort! call)", "#t"),
        ("(g3c4-p2g2-terminal-carriers-retire! bundle)", "#t"),
        ("'p2g2-terminal-output", "'output"),
        ("(= (g3c4-p2g2-terminal-shell-count shell) 1)", "#t"),
        ("(g3c4-p2g2-terminal-idle-input-preflight", "(list"),
        ("(g3c4-p2g2-terminal-carriers-capture-retirement", "(list"),
        ("(g3c4-p2g2-terminal-close-probed-internal generator input #f)", "#f"),
        ("(g3c4-native-output-release output-native)", "0"),
    )
    for original, replacement in mutations:
        need(original in ext_text, f"missing mutation anchor: {original}")
        need(
            not check_source_contract(ext_text.replace(original, replacement, 1)),
            f"mutation survived: {original!r}",
        )
    return len(mutations)


def check_confinement():
    pattern = r"g3c4[-_]p2g2[-_]terminal[-_]close"
    files = set(
        subprocess.check_output(
            ["git", "grep", "--untracked", "-IlzE", pattern, "--", "."],
            cwd=ROOT,
            text=True,
        ).rstrip("\0").split("\0")
    ) - {""}
    allowed = {
        EXTENSION,
        FIXTURE,
        FEATURE_OFF,
        NATIVE_BRIDGE,
        NATIVE_GATE,
        RUNNER,
        LEASE_RUNNER,
        CLOSURE,
        CONTRACT,
        "scripts/check-g3c4-p2g2-terminal-close.py",
        "scripts/check-g3c4-p2g2-terminal-carrier-retirement.py",
        "scripts/check-g3c4-p2g2-terminal-i1-clone.py",
        "scripts/test-g3c4-p2g2-terminal-i1-clone.sh",
        "native/g3c4_p2g2_terminal_i1_clone_extension.esk",
        "native/g3c4_p2g2_terminal_i1_clone_source_closure.txt",
        "tests/g3c4/p2_g2_terminal_i1_clone_native.c",
        "tests/g3c4/p2_g2_terminal_i1_clone_test.esk",
        "tests/g3c4/p2_g2_terminal_i1_clone_feature_off_test.esk",
        "native/g3c4_p2g2_facade_extension.esk",
        "native/g3c4_p2g2_facade_source_closure.txt",
        "tests/g3c4/p2_g2_facade_test.esk",
        "tests/g3c4/p2_g2_facade_feature_off_test.esk",
        "scripts/check-g3c4-p2g2-facade.py",
        "tests/g3c4/p2_g2_save_reload_test.esk",
        "scripts/check-g3c4-p2g2-save-reload.py",
        "native/g3c4_p2g2_save_reload_source_closure.txt",
        "tests/g3c4/test_p2_g2_terminal_idle_input.py",
        "tests/q0/test_python_isolation.py",
        "native/g3g_p2g2_package_root.esk",
        "native/g3g_p2g2_package_source_closure.txt",
        "docs/g3/G3_C4_P2_G2_PUBLIC_PACKAGE.md",
    }
    extra = files - allowed
    need(not extra, f"terminal close references escaped private projection: {sorted(extra)}")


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
    print(f"G3-C4 P2/G2 terminal close static PASS: externs={len(EXPECTED_EXTERNS)} mutants={mutants}")


if __name__ == "__main__":
    main()
