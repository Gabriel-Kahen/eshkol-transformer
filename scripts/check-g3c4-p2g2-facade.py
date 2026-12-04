#!/usr/bin/env python3
"""Static AST, arity, extern ABI, sibling-m3-call, release-before-publish,
mutation, confinement, and macro-off preprocessing checker for the opt-in
P2/G2 multi-token (1..2 + EOS) generation result facade.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.c2.test_handler_order import lists, need, parse

EXTENSION = "native/g3c4_p2g2_facade_extension.esk"
FIXTURE = "tests/g3c4/p2_g2_facade_test.esk"
FEATURE_OFF = "tests/g3c4/p2_g2_facade_feature_off_test.esk"
NATIVE_BRIDGE = "tests/g3c4/p2_g2_facade_native.c"
NATIVE_GATE = "tests/g3c4/test_p2_g2_facade_native.c"
RUNNER = "scripts/test-g3c4-p2g2-facade.sh"
CLOSURE = "native/g3c4_p2g2_facade_source_closure.txt"
CONTRACT = "docs/g3/G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md"

FAIL_STOP = "g3c4-p2g2-facade-fail-stop"

EXPECTED_EXTERNS = {
    FAIL_STOP: ["extern", "void", FAIL_STOP, "i64", ":real", "_Exit"],
}

EXPECTED_CALL_ARITIES = {
    FAIL_STOP: {1},
    "g3c4-p2g2-facade-enabled?": {0},
    "g3c4-p2g2-facade-rethrow": {2},
    "g3c4-p2g2-facade-result-record-for": {1},
    "g3c4-p2g2-facade-tombstone-record!": {1},
    "g3c4-p2g2-facade-rng-copy": {1},
    "g3c4-p2g2-facade-rng-equal?": {2},
    "g3c4-p2g2-facade-profile-config": {2},
    "g3c4-p2g2-facade-stop-reason-valid?": {1},
    "g3c4-p2g2-facade-bytes-equal?": {3},
    "g3c4-p2g2-facade-t1-decode-ids": {5},
    "g3c4-p2g2-facade-result-entry-live": {2},
    "g3c4-p2g2-facade-generator-create": {3},
    "g3c4-p2g2-facade-generator-close!": {1},
    "g3c4-p2g2-facade-input-create": {1},
    "g3c4-p2g2-facade-tensor-release!": {1},
    "g3c4-p2g2-facade-generate-probed!": {3},
    "g3c4-p2g2-facade-generate!": {2},
    "g3c4-p2g2-facade-result-token-count": {1},
    "g3c4-p2g2-facade-result-stop-reason": {1},
    "g3c4-p2g2-facade-result-ids-handle": {1},
    "g3c4-p2g2-facade-result-ids": {1},
    "g3c4-p2g2-facade-result-text": {1},
    "g3c4-p2g2-facade-result-cache-length": {1},
    "g3c4-p2g2-facade-result-rng": {1},
    "g3c4-p2g2-facade-result-release!": {1},
    "g3c4-p2g2-terminal-close-internal": {2},
    "g3c4-p2g2-terminal-output-snapshot-internal": {1},
    "g3c4-p2g2-terminal-output-ids-clone-internal": {1},
    "g3c4-p2g2-terminal-ids-clone-read-internal": {1},
    "g3c4-p2g2-terminal-ids-clone-release-internal!": {1},
    "g3c4-p2g2-terminal-output-release-internal!": {1},
    "t1-private-tokenizer-decode-staging": {2},
    "t1-core-write-i64-le!": {3},
}


def check_closure():
    base = (ROOT / "native/g3c4_p2g2_terminal_i1_clone_source_closure.txt").read_text().splitlines()
    additions = [
        EXTENSION,
        NATIVE_BRIDGE,
        NATIVE_GATE,
        FIXTURE,
        FEATURE_OFF,
        "scripts/check-g3c4-p2g2-facade.py",
        RUNNER,
        CLOSURE,
    ]
    closure = (ROOT / CLOSURE).read_text().splitlines()
    need(closure == base + additions, "P2/G2 facade closure mismatch")
    need(len(closure) == len(set(closure)), "duplicate entries in closure")
    for rel in closure:
        need((ROOT / rel).is_file(), f"missing closure file: {rel}")


def check_source_contract(candidate: str) -> bool:
    required = (
        "(extern void g3c4-p2g2-facade-fail-stop i64 :real _Exit)",
        "(define g3c4-p2g2-facade-results (vector '()))",
        "(vector-ref g3c4-p2g2-ownership-gate 0)",
        "(g3c4-call-tuple? 2 2)",
        "'diagnostic-c4-p2g2",
        "(= (vector-ref policy 5) 2)",
        "(let ((facade-proofs (vector '())))",
        "'p2g2-facade-result",
        "(g3c4-p2g2-terminal-idle-input-preflight",
        "(g3c4-p2g2-terminal-close-internal generator input)",
        "(g3c4-p2g2-terminal-output-snapshot-internal",
        "(g3c4-p2g2-terminal-output-ids-clone-internal",
        "(g3c4-p2g2-terminal-ids-clone-read-internal",
        "(t1-private-tokenizer-decode-staging tokenizer staging)",
        "(g3c4-p2g2-terminal-output-release-internal!",
        "(g3c4-p2g2-terminal-ids-clone-release-internal!",
        "'max-new-tokens",
        "(list 1 count)",
        "(bytevector-copy decoded 0 count)",
        "(g3c4-p2g2-facade-rng-copy",
        "(g3c4-dead-entry? entry 'p2g2-facade-result)",
        "(not (proof-for result))",
        "(= (g3c4-p2g2-terminal-shell-count shell) 1)",
        "(= (g3c4-p2g2-terminal-shell-count result) 1)",
        "(g3c4-p2g2-facade-generate-probed! generator input #f)",
    )
    forbidden = (
        "g3c4-native-result-tensor-create",
        "g3c4-native-result-tensor-release",
        "g3c4-p2g1-output-publish!",
        "g3c4-public-result-publish",
        "g3c4-public-generation-output-ids",
        "g3c4-public-generator-generate",
        "cli3-generate",
        "for-each",
        "(export ",
        "(provide ",
    )
    return (
        all(item in candidate for item in required)
        and candidate.count("'p2g2-facade-result") == 5
        and candidate.count("(g3c4-p2g2-terminal-output-release-internal!") == 2
        and candidate.count("(g3c4-p2g2-terminal-ids-clone-release-internal!") == 3
        and candidate.count("(g3c4-p2g2-terminal-ids-clone-read-internal") == 2
        and candidate.count("(t1-private-tokenizer-decode-staging tokenizer staging)") == 1
        and not any(item in candidate for item in forbidden)
    )


def check_no_nested_m3_call(tree, path):
    """Ensure no m3-call form directly contains another m3-call or calls a
    sibling operation that opens its own m3-call."""
    sibling_ops = {
        "m3-call",
        "g3c4-p2g2-terminal-close-internal",
        "g3c4-p2g2-terminal-output-snapshot-internal",
        "g3c4-p2g2-terminal-output-ids-clone-internal",
        "g3c4-p2g2-terminal-ids-clone-read-internal",
        "g3c4-p2g2-terminal-ids-clone-release-internal!",
        "g3c4-p2g2-terminal-output-release-internal!",
        "g3c4-generator-create-with-source",
        "g3c4-generator-close-internal!",
        "g3c4-p2g2-owned-input-create",
        "generation-tensor-release-internal!",
    }
    for node in lists(tree):
        if node and node[0] == "m3-call":
            for inner in lists(node[2:]):
                if inner and isinstance(inner[0], str) and inner[0] in sibling_ops:
                    need(False, f"{path}: nested m3-call or sibling op {inner[0]} inside m3-call")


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

    # Verify call arities and absence of forbidden stdlib/nested m3-call forms.
    for path, tree in roots.items():
        check_no_nested_m3_call(tree, path)
        for node in lists(tree):
            if not node or not isinstance(node[0], str):
                continue
            head = node[0]
            need(head != "for-each", f"{path}: for-each is unavailable under --no-stdlib")
            if head in EXPECTED_CALL_ARITIES:
                arity = len(node) - 1
                need(
                    arity in EXPECTED_CALL_ARITIES[head],
                    f"{path}: wrong arity {arity} for {head}, expected {EXPECTED_CALL_ARITIES[head]}",
                )

    ext_text = (ROOT / EXTENSION).read_text(encoding="utf-8")
    need(check_source_contract(ext_text),
         "P2/G2 facade source contract failed")

    # Verify strict pipeline ordering inside g3c4-p2g2-facade-generate-probed!:
    # preflight -> terminal close -> snapshot -> clone -> clone read -> T1 decode
    # -> strict terminal output release -> detached facade result publication.
    gen_start = ext_text.index("(set! g3c4-p2g2-facade-generate-probed!")
    gen_end = ext_text.index("(set! g3c4-p2g2-facade-generate!")
    gen_fn = ext_text[gen_start:gen_end]
    p_preflight = gen_fn.index("(g3c4-p2g2-terminal-idle-input-preflight")
    p_close = gen_fn.index("(g3c4-p2g2-terminal-close-internal generator input)")
    p_snap = gen_fn.index("(g3c4-p2g2-terminal-output-snapshot-internal")
    p_clone = gen_fn.index("(g3c4-p2g2-terminal-output-ids-clone-internal")
    p_read = gen_fn.index("(g3c4-p2g2-terminal-ids-clone-read-internal")
    p_decode = gen_fn.index("(g3c4-p2g2-facade-t1-decode-ids")
    p_rel = gen_fn.index("(g3c4-p2g2-terminal-output-release-internal!", p_decode)
    p_pub = gen_fn.index("(vector-set! published 0 #t)")
    need(
        p_preflight < p_close < p_snap < p_clone < p_read < p_decode < p_rel < p_pub,
        "wrong preflight/close/snapshot/clone/read/decode/release/publish ordering",
    )

    # Feature-off test must NOT load ownership gate.
    off_text = (ROOT / FEATURE_OFF).read_text(encoding="utf-8")
    need("g3c4_p2g2_ownership_extension.esk" not in off_text,
         "feature-off test loaded ownership gate")
    need("facade rejects feature-off generate!" in off_text,
         "missing feature-off rejection check")

    # Mutation checks on EXTENSION.
    mutations = (
        ("(vector-ref g3c4-p2g2-ownership-gate 0)", "#t"),
        ("(g3c4-call-tuple? 2 2)", "#t"),
        ("'diagnostic-c4-p2g2", "'diagnostic-c4-p2g1"),
        ("(= (vector-ref policy 5) 2)", "#t"),
        ("'p2g2-facade-result", "'output"),
        ("(g3c4-p2g2-terminal-idle-input-preflight", "(list"),
        ("(g3c4-p2g2-terminal-close-internal generator input)", "#f"),
        ("(g3c4-p2g2-terminal-output-snapshot-internal", "(list"),
        ("(g3c4-p2g2-terminal-output-ids-clone-internal", "(list"),
        ("(g3c4-p2g2-terminal-ids-clone-read-internal", "(list"),
        ("(t1-private-tokenizer-decode-staging tokenizer staging)", "(make-bytevector 1 0)"),
        ("(g3c4-p2g2-terminal-output-release-internal!", "(list"),
        ("(g3c4-p2g2-terminal-ids-clone-release-internal!", "(list"),
        ("(not (proof-for result))", "#t"),
    )
    for original, replacement in mutations:
        need(original in ext_text, f"missing mutation anchor: {original}")
        need(
            not check_source_contract(ext_text.replace(original, replacement, 1)),
            f"mutation survived: {original!r}",
        )
    return len(mutations)


def check_confinement():
    pattern = r"g3c4[-_]p2g2[-_]facade|p2g2-facade-result|diagnostic-c4-p2g2"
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
        "docs/ROADMAP.md",
        "scripts/check-g3c4-p2g2-facade.py",
        "scripts/check-g3c4-p2g2-save-reload.py",
        "scripts/test-g3c4-p2g2-save-reload.sh",
        "tests/g3c4/p2_g2_save_reload_test.esk",
        "native/g3c4_p2g2_save_reload_source_closure.txt",
        "scripts/check-g3c4-p2g2-terminal-i1-clone.py",
        "scripts/check-g3c4-p2g2-terminal-close.py",
        "scripts/check-g3c4-p2g2-terminal-carrier-retirement.py",
        "tests/g3c4/test_p2_g2_terminal_idle_input.py",
        "tests/q0/test_python_isolation.py",
        "docs/g3/G3_C4_P2_G2_PUBLIC_PACKAGE.md",
        "native/g3g_p2g2_package_root.esk",
        "native/g3g_p2g2_package_source_closure.txt",
        "native/g3g_p2g2_public_extension.esk",
        "scripts/check-g3g-p2g2-package.py",
        "src/eshkol_transformer/cli_p2g2.esk",
        "tests/g3g_p2g2/public_runtime.esk",
    }
    extra = files - allowed
    need(not extra,
         f"P2/G2 facade references escaped opt-in projection: {sorted(extra)}")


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
    print(f"G3-C4 P2/G2 facade static PASS: externs={len(EXPECTED_EXTERNS)} mutants={mutants}")


if __name__ == "__main__":
    main()
