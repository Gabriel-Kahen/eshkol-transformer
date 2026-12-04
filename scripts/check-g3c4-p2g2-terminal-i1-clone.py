#!/usr/bin/env python3
"""Static AST, arity, extern ABI, sibling-m3-call, mutation, confinement, and
macro-off preprocessing checker for the private P2/G2 detached logical I1 clone
and reader adapter.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.c2.test_handler_order import lists, need, parse

EXTENSION = "native/g3c4_p2g2_terminal_i1_clone_extension.esk"
FIXTURE = "tests/g3c4/p2_g2_terminal_i1_clone_test.esk"
FEATURE_OFF = "tests/g3c4/p2_g2_terminal_i1_clone_feature_off_test.esk"
NATIVE_BRIDGE = "tests/g3c4/p2_g2_terminal_i1_clone_native.c"
NATIVE_GATE = "tests/g3c4/test_p2_g2_terminal_i1_clone_native.c"
RUNNER = "scripts/test-g3c4-p2g2-terminal-i1-clone.sh"
CLOSURE = "native/g3c4_p2g2_terminal_i1_clone_source_closure.txt"
CONTRACT = "docs/g3/G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md"

FAIL_STOP = "g3c4-p2g2-terminal-i1-clone-fail-stop"

EXPECTED_EXTERNS = {
    FAIL_STOP: ["extern", "void", FAIL_STOP, "i64", ":real", "_Exit"],
    "g3c4-p2g2-native-terminal-ids-clone": [
        "extern", "ptr", "g3c4-p2g2-native-terminal-ids-clone",
        "ptr", ":real", "et_g3c4_private_p2g2_terminal_ids_clone_v1",
    ],
    "g3c4-p2g2-native-terminal-ids-clone-copy": [
        "extern", "i64", "g3c4-p2g2-native-terminal-ids-clone-copy",
        "ptr", "i64", "ptr", "i64", ":real",
        "et_g3c4_private_p2g2_terminal_ids_clone_copy_v1",
    ],
    "g3c4-p2g2-native-terminal-ids-clone-release": [
        "extern", "i64", "g3c4-p2g2-native-terminal-ids-clone-release",
        "ptr", ":real",
        "et_g3c4_private_p2g2_terminal_ids_clone_release_v1",
    ],
}

EXPECTED_CALL_ARITIES = {
    FAIL_STOP: {1},
    "g3c4-p2g2-native-terminal-ids-clone": {1},
    "g3c4-p2g2-native-terminal-ids-clone-copy": {4},
    "g3c4-p2g2-native-terminal-ids-clone-release": {1},
    "g3c4-p2g2-terminal-ids-anchor-for": {1},
    "g3c4-p2g2-terminal-ids-tombstone-anchor!": {1},
    "g3c4-p2g2-terminal-ids-snapshot-valid?": {1},
    "g3c4-p2g2-terminal-ids-clone-entry-live": {2},
    "g3c4-p2g2-terminal-output-ids-clone-probed-internal": {2},
    "g3c4-p2g2-terminal-output-ids-clone-internal": {1},
    "g3c4-p2g2-terminal-ids-clone-read-probed-internal": {2},
    "g3c4-p2g2-terminal-ids-clone-read-internal": {1},
    "g3c4-p2g2-terminal-ids-clone-release-internal!": {1},
    "g3c4-p2g2-terminal-output-entry-live": {2},
    "g3c4-p2g2-terminal-output-snapshot-internal": {1},
    "g3c4-p2g2-terminal-output-release-internal!": {1},
    "g3c4-p2g2-terminal-close-internal": {2},
}


def check_closure():
    base = (ROOT / "native/g3c4_p2g2_terminal_close_source_closure.txt").read_text().splitlines()
    additions = [
        "docs/g3/G3_C4_P2_G2_LOGICAL_I1_CLONE_CONTRACT.md",
        "scripts/check-g3c4-p2g2-terminal-ids-clone.py",
        "tests/g3c4/test_p2_g2_terminal_ids_clone.c",
        EXTENSION,
        NATIVE_BRIDGE,
        NATIVE_GATE,
        FIXTURE,
        FEATURE_OFF,
        "scripts/check-g3c4-p2g2-terminal-i1-clone.py",
        RUNNER,
        CLOSURE,
    ]
    closure = (ROOT / CLOSURE).read_text().splitlines()
    need(closure == base + additions, "detached I1 clone closure mismatch")
    need(len(closure) == len(set(closure)), "duplicate entries in closure")
    for rel in closure:
        need((ROOT / rel).is_file(), f"missing closure file: {rel}")


def check_source_contract(candidate: str) -> bool:
    required = (
        "(extern void g3c4-p2g2-terminal-i1-clone-fail-stop i64 :real _Exit)",
        "et_g3c4_private_p2g2_terminal_ids_clone_v1",
        "et_g3c4_private_p2g2_terminal_ids_clone_copy_v1",
        "et_g3c4_private_p2g2_terminal_ids_clone_release_v1",
        "(define g3c4-p2g2-terminal-ids-anchors (vector '()))",
        "(let ((clone-proofs (vector '())))",
        "(define (allocate-readback-carrier logical-count operation)",
        "(eq? (vector-ref current 0) bytes)",
        "(= (bytevector-length bytes) payload-bytes)",
        "(g3c4-p2g2-zero-bytes! bytes payload-bytes)",
        "'p2g2-terminal-ids",
        "(g3c4-p2g2-terminal-output-snapshot-internal output-shell)",
        "(g3c4-p2g2-terminal-output-entry-live",
        "(g3c4-p2g2-native-terminal-ids-clone source-native)",
        "(g3c4-p2g2-native-terminal-ids-clone-copy",
        "(g3c4-p2g2-native-terminal-ids-clone-release",
        "(g3c4-p2g2-terminal-i1-clone-fail-stop",
        "(g3c4-p2g2-terminal-output-ids-clone-probed-internal output-shell #f)",
        "(g3c4-p2g2-terminal-ids-clone-read-probed-internal clone-shell #f)",
        "(g3c4-dead-entry? entry 'p2g2-terminal-ids)",
        "(= (g3c4-p2g2-terminal-shell-count shell) 1)",
        "(= (g3c4-p2g2-terminal-shell-count clone-shell) 1)",
        "(not (proof-for clone-shell))",
    )
    forbidden = (
        "g3c4-native-result-tensor-create",
        "g3c4-native-result-tensor-release",
        "g3c4-p2g1-output-publish!",
        "g3c4-public-result-publish",
        "g3c4-public-generation-output-ids",
        "g3c4-native-call-finish",
        "(export ",
        "(provide ",
    )
    return (
        all(item in candidate for item in required)
        and candidate.count("'p2g2-terminal-ids") == 4
        and candidate.count("(g3c4-p2g2-zero-bytes! bytes payload-bytes)") == 1
        and candidate.count("(g3c4-p2g2-native-terminal-ids-clone-copy") == 2
        and candidate.count("(g3c4-p2g2-native-terminal-ids-clone-release") == 2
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
    need(len(externs) == len(EXPECTED_EXTERNS),
         f"unexpected extern count: {len(externs)}")
    for decl in externs:
        name = decl[2]
        need(name in EXPECTED_EXTERNS, f"unexpected extern: {name}")
        need(decl == EXPECTED_EXTERNS[name],
             f"extern ABI mismatch for {name}: {decl}")

    # Verify arity of every call across all three .esk files.
    for path, tree in roots.items():
        for node in lists(tree):
            if not node or not isinstance(node[0], str):
                continue
            head = node[0]
            if head in EXPECTED_CALL_ARITIES:
                arity = len(node) - 1
                need(
                    arity in EXPECTED_CALL_ARITIES[head],
                    f"{path}: wrong arity {arity} for {head}, expected {EXPECTED_CALL_ARITIES[head]}",
                )

    ext_text = (ROOT / EXTENSION).read_text(encoding="utf-8")
    need(check_source_contract(ext_text),
         "detached I1 clone source contract failed")

    # Sibling m3-call ordering: snapshot must occur BEFORE entering m3-call in
    # g3c4-p2g2-terminal-output-ids-clone-probed-internal so m3-call is never nested.
    clone_fn_start = ext_text.index("(set! g3c4-p2g2-terminal-output-ids-clone-probed-internal")
    clone_fn_end = ext_text.index("(set! g3c4-p2g2-terminal-output-ids-clone-internal")
    clone_fn = ext_text[clone_fn_start:clone_fn_end]
    snap_pos = clone_fn.index("(g3c4-p2g2-terminal-output-snapshot-internal output-shell)")
    m3_pos = clone_fn.index("(m3-call operation")
    need(snap_pos < m3_pos,
         "snapshot must run in sibling scope before entering m3-call")
    # Preallocation of readback carrier & entry must precede native clone call.
    alloc_pos = clone_fn.index("(allocate-readback-carrier snap-count operation)")
    native_clone_pos = clone_fn.index("(g3c4-p2g2-native-terminal-ids-clone source-native)")
    copy_pos = clone_fn.index("(g3c4-p2g2-native-terminal-ids-clone-copy")
    publish_pos = clone_fn.index("(vector-set! published 0 #t)")
    need(m3_pos < alloc_pos < native_clone_pos < copy_pos < publish_pos,
         "wrong preallocation/clone/copy/publish ordering")

    # Feature-off test must NOT load ownership gate.
    off_text = (ROOT / FEATURE_OFF).read_text(encoding="utf-8")
    need("g3c4_p2g2_ownership_extension.esk" not in off_text,
         "feature-off test loaded ownership gate")
    need("terminal I1 clone rejects feature-off entry" in off_text,
         "missing feature-off rejection check")

    # Mutation checks on EXTENSION.
    mutations = (
        ("(eq? (vector-ref current 0) bytes)", "#t"),
        ("(= (bytevector-length bytes) payload-bytes)", "#t"),
        ("(g3c4-p2g2-zero-bytes! bytes payload-bytes)", "#t"),
        ("'p2g2-terminal-ids", "'ids"),
        ("(g3c4-p2g2-terminal-output-snapshot-internal output-shell)", "(vector 0 0 1 3 #f)"),
        ("(g3c4-p2g2-native-terminal-ids-clone source-native)", "'()"),
        ("(g3c4-p2g2-native-terminal-ids-clone-copy", "(list"),
        ("(g3c4-p2g2-native-terminal-ids-clone-release", "(list"),
        ("(g3c4-p2g2-terminal-i1-clone-fail-stop", "(list"),
        ("(not (proof-for clone-shell))", "#t"),
        ("(= (g3c4-p2g2-terminal-shell-count shell) 1)", "#t"),
        ("(g3c4-p2g2-terminal-output-ids-clone-probed-internal output-shell #f)", "#f"),
    )
    for original, replacement in mutations:
        need(original in ext_text, f"missing mutation anchor: {original}")
        need(
            not check_source_contract(ext_text.replace(original, replacement, 1)),
            f"mutation survived: {original!r}",
        )
    return len(mutations)


def check_confinement():
    pattern = (
        r"g3c4[-_]p2g2[-_]terminal[-_]i1[-_]clone"
        r"|g3c4-p2g2-terminal-output-ids-clone"
        r"|g3c4-p2g2-terminal-ids-clone-(entry|read|release)"
        r"|g3c4-p2g2-terminal-ids-anchors"
    )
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
        CLOSURE,
        CONTRACT,
        "scripts/check-g3c4-p2g2-terminal-i1-clone.py",
        "scripts/check-g3c4-p2g2-terminal-close.py",
        "scripts/check-g3c4-p2g2-terminal-carrier-retirement.py",
        "native/g3c4_p2g2_facade_extension.esk",
        "native/g3c4_p2g2_facade_source_closure.txt",
        "tests/g3c4/p2_g2_facade_native.c",
        "tests/g3c4/p2_g2_facade_test.esk",
        "tests/g3c4/p2_g2_facade_feature_off_test.esk",
        "scripts/check-g3c4-p2g2-facade.py",
        "scripts/test-g3c4-p2g2-facade.sh",
        "tests/g3c4/p2_g2_save_reload_test.esk",
        "scripts/check-g3c4-p2g2-save-reload.py",
        "scripts/test-g3c4-p2g2-save-reload.sh",
        "native/g3c4_p2g2_save_reload_source_closure.txt",
        "tests/g3c4/test_p2_g2_terminal_idle_input.py",
        "tests/q0/test_python_isolation.py",
        "native/g3g_p2g2_package_root.esk",
        "native/g3g_p2g2_package_source_closure.txt",
        "docs/g3/G3_C4_P2_G2_PUBLIC_PACKAGE.md",
    }
    extra = files - allowed
    need(not extra,
         f"detached I1 clone references escaped private projection: {sorted(extra)}")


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
    print(f"G3-C4 P2/G2 detached I1 clone static PASS: externs={len(EXPECTED_EXTERNS)} mutants={mutants}")


if __name__ == "__main__":
    main()
