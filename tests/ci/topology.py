"""Fail-closed structural coverage checks for the shared full CI engine."""
import ast
from collections import Counter
from pathlib import Path
import re

GROUPS = ("format", "state", "save", "load", "public", "operational")
SUITES = [
    ("canonical-build", "test-ci-clean-build-after-build", 120),
    ("native-numerics", "test-ci-core-after-build", 105),
    ("native-optimizer", "test-ci-optimizer-after-build", 105),
    ("diagnostic-transport", "test-ci-m3t-after-build", 105),
    ("model-composition", "test-ci-m3-after-build", 105),
    ("cli3-commands", "test-ci-cli3-after-build", 240),
    ("g3n-forward", "test-ci-g3n-after-build", 75),
    ("g3s-sampling", "test-ci-g3s-after-build", 75),
    ("contracts-data", "test-ci-contracts-after-build", 75),
    ("checkpoint-io", "test-ci-checkpoint-after-build", 75),
    ("parameter-state", "test-ci-parameters-after-build", 120),
    ("byte-tokenizer", "test-ci-tokenizer-byte-after-build", 75),
    ("bpe-tokenizer", "test-ci-tokenizer-bpe-after-build", 75),
    ("bpe-boundary", "test-ci-tokenizer-bpe-boundary-after-build", 75),
    ("shard-loader", "test-ci-dataset-after-build", 75),
    ("data4-corpus", "test-ci-data4-after-build", 75),
    ("tr3-public-installed", "test-ci-tr3-public-after-build", 120),
    ("g3g-p2g2-public", "test-ci-g3g-p2g2-after-build", 90),
    ("g3g-manual-public", "test-ci-g3g-manual-after-build", 120),
    ("wave4-foundations", "test-ci-wave4-after-build", 75),
    ("wave5-native", "test-ci-wave5-after-build", 75),
    ("wave5-aot", "test-ci-wave5-aot-after-build", 90),
] + [(f"c2-{g}", f"test-ci-c2-{g}-after-build", 240) for g in GROUPS]
FULL = ["/usr/bin/bash scripts/" + name for name in (
    "test.sh", "check_a0_api_contract.sh", "test-k1.sh", "test-a2.sh",
    "test-l2.sh", "test-l3s.sh", "test-e3-metrics.sh", "test-e3-native-frame.sh",
    "test-e3-native-parity.sh", "test-e1.sh", "test-e1b.sh", "test-i1.sh", "test-i2.sh",
    "test-k2.sh", "test-n2.sh", "test-n3k.sh", "test-g3s.sh", "test-o2.sh", "test-tr3-o.sh",
    "test-x1.sh",
    "test-p1.sh", "test-d1.sh", "test-d2.sh", "test-e3-d2.sh", "test-c1.sh", "test-c2.sh",
    "test-t1.sh", "test-t2.sh --runtime-only", "test-t2-boundary.sh", "test-q0.sh", "test-m3t.sh", "test-m3.sh", "test-tr3b.sh", "test-g3n.sh", "test-g3c4.sh", "test-cli3-ci.sh", "test-data4-source.sh", "test-data4-native.sh", "test-tr3-public-installed-linked.sh --host", "test-g3g-p2g2-ci.sh --host", "test-g3g-manual-ci.sh --host", "test-wave4-foundations-ci.sh", "test-wave5-native-ci.sh", "test-wave5-aot-ci.sh",
)]
CHECKOUT = "actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683"


def jobs(text):
    text = text.split("\njobs:\n", 1)[1]
    return {m[1]: m[2] for m in re.finditer(
        r"^  ([a-z0-9-]+):\n(.*?)(?=^  [a-z0-9-]+:\n|\Z)", text, re.M | re.S)}


def field(text, indent, name):
    values = re.findall(rf"^{' ' * indent}{re.escape(name)}: (.+)$", text, re.M)
    assert len(values) == 1, (name, values)
    return values[0]


def steps(body):
    result = {}
    for m in re.finditer(r"^      - name: ([^\n]+)\n(.*?)(?=^      - |\Z)", body, re.M | re.S):
        assert m[1] not in result
        result[m[1]] = m[2]
    return result


def run(body):
    scalar = re.findall(r"^        run: ([^|].*)$", body, re.M)
    block = re.search(r"^        run: \|\n((?:^          .*\n?)+)", body, re.M)
    assert len(scalar) + (block is not None) == 1
    return scalar if scalar else [line[10:] for line in block[1].splitlines()]


def recipes(text):
    result = {}
    current = None
    for line in text.splitlines():
        match = re.fullmatch(r"([a-z0-9-]+):(.*)", line)
        if match:
            current = match[1]
            result[current] = []
        elif current and line.startswith("\t"):
            result[current].append(line.strip())
        elif line.strip():
            current = None
    return result


def check(root, overrides=None):
    overrides = overrides or {}
    assert len(FULL) == len(set(FULL))
    def read(path):
        return overrides[path] if path in overrides else (root / path).read_text()
    ci = read(".github/workflows/ci.yml")
    acceptance = read(".github/workflows/acceptance.yml")
    engine = read(".github/workflows/full-coverage.yml")
    make = read("Makefile")
    cj, aj, ej = jobs(ci), jobs(acceptance), jobs(engine)
    assert set(cj) == {"topology", "blocking", "f0-linux", "attention-supported-diagnostic", "data4-diagnostic", "wave5-tooling-diagnostic"}
    assert set(aj) == {"select", "full", "accepted"}
    assert set(ej) == {"suites", "io5-gguf", "evidence"}
    for workflow in (ci, acceptance, engine):
        assert "continue-on-error" not in workflow
        assert "pull_request_target" not in workflow
    assert "  workflow_call:" in engine
    assert "  workflow_dispatch:\n    inputs:\n" in ci
    assert re.search(r"^      attention_supported_diagnostic:\n        description: 'Run only supported A2 attention benchmark \(non-admission\)'\n        type: boolean\n        required: false\n        default: false$", ci, re.M)
    assert re.search(r"^      expected_attention_head:\n        description: 'Exact 40-character commit SHA required for attention mode'\n        type: string\n        required: false$", ci, re.M)
    assert "  actions: read\n" in acceptance.split("\njobs:\n", 1)[0]
    assert "  actions: read\n" in ci.split("\njobs:\n", 1)[0]
    assert "  pull-requests: read\n" in ci.split("\njobs:\n", 1)[0]
    for body in (cj["blocking"], aj["full"]):
        assert field(body, 4, "uses") == "./.github/workflows/full-coverage.yml"
    assert field(cj["blocking"], 4, "needs") == "topology"
    assert field(cj["blocking"], 4, "if") == "needs.topology.outputs.run_full == 'true'"
    assert field(cj["topology"], 4, "if") == "${{ github.event_name != 'workflow_dispatch' || (!inputs.wave5_tooling_diagnostic && inputs.attention_supported_diagnostic == inputs.data4_installed_diagnostic) || (inputs.wave5_tooling_diagnostic && (inputs.attention_supported_diagnostic || inputs.data4_installed_diagnostic)) }}"
    assert field(aj["full"], 4, "needs") == "select"
    assert field(aj["full"], 4, "if") == "needs.select.outputs.reused == 'false'"
    assert field(cj["f0-linux"], 4, "needs") == "[topology, blocking]"
    assert field(aj["accepted"], 4, "needs") == "[select, full]"
    assert field(cj["data4-diagnostic"], 4, "if") == (
        "${{ github.event_name == 'workflow_dispatch' && inputs.data4_installed_diagnostic && !inputs.attention_supported_diagnostic && !inputs.wave5_tooling_diagnostic }}")
    assert field(cj["data4-diagnostic"], 4, "uses") == (
        "./.github/workflows/data4-installed-diagnostic.yml")
    assert field(cj["f0-linux"], 4, "if") == (
        "${{ always() && (github.event_name != 'workflow_dispatch' || (!inputs.wave5_tooling_diagnostic && inputs.attention_supported_diagnostic == inputs.data4_installed_diagnostic)) }}")
    assert field(aj["accepted"], 4, "if") == "${{ always() }}"
    assert run(steps(cj["f0-linux"])["Require successful checks for the selected scope"]) == [
        'test "$TOPOLOGY_RESULT" = success', 'case "$SCOPE:$BLOCKING_RESULT" in',
        "  full:success|docs:skipped|reused:skipped) ;;", "  *) exit 1 ;;", "esac"]
    cs = steps(cj["topology"])
    assert run(cs["Reject simultaneous diagnostics"]) == [
        'test "$ATTENTION_DIAGNOSTIC:$DATA4_DIAGNOSTIC" != true:true',
        'test "$WAVE5_DIAGNOSTIC" != true || test "$ATTENTION_DIAGNOSTIC:$DATA4_DIAGNOSTIC" = false:false']
    assert field(cs["Reject simultaneous diagnostics"], 10, "ATTENTION_DIAGNOSTIC") == (
        "${{ inputs.attention_supported_diagnostic }}")
    assert field(cs["Reject simultaneous diagnostics"], 10, "DATA4_DIAGNOSTIC") == (
        "${{ inputs.data4_installed_diagnostic }}")
    assert field(cs["Reject simultaneous diagnostics"], 10, "WAVE5_DIAGNOSTIC") == (
        "${{ inputs.wave5_tooling_diagnostic }}")
    assert field(cj["wave5-tooling-diagnostic"], 4, "if") == (
        "${{ github.event_name == 'workflow_dispatch' && inputs.wave5_tooling_diagnostic && !inputs.attention_supported_diagnostic && !inputs.data4_installed_diagnostic }}")
    assert field(cj["wave5-tooling-diagnostic"], 4, "uses") == (
        "./.github/workflows/wave5-tooling-diagnostic.yml")
    assert field(cj["topology"], 6, "run_full") == "${{ steps.scope.outputs.run_full }}"
    assert field(cj["topology"], 6, "scope") == "${{ steps.scope.outputs.scope }}"
    assert field(cs["Find merged PR full-coverage evidence"], 8, "if") == "github.event_name == 'push'"
    assert run(cs["Find merged PR full-coverage evidence"]) == ["python3 tests/ci/evidence.py select-push"]
    assert field(cs["Find merged PR full-coverage evidence"], 10, "CI_PROSE_ONLY") == "${{ steps.changes.outputs.run_full == 'false' }}"
    assert field(cs["Find merged PR full-coverage evidence"], 10, "CI_PUSH_BEFORE") == "${{ github.event.before }}"
    assert run(cs["Select execution scope"]) == [
        'case "$CI_EVENT:$REQUIRED:$REUSED:$DOCS_VERIFIED" in',
        "  pull_request:false::|push:false:false:true) scope=docs; run_full=false ;;",
        "  push:true:true:false) scope=reused; run_full=false ;;",
        "  push:true:false:false|push:false:false:false|pull_request:true::|merge_group:true::|workflow_dispatch:true::) scope=full; run_full=true ;;",
        "  *) exit 1 ;;", "esac",
        'echo "scope=$scope" >> "$GITHUB_OUTPUT"',
        'echo "run_full=$run_full" >> "$GITHUB_OUTPUT"']
    assert field(cs["Select execution scope"], 10, "REQUIRED") == "${{ steps.changes.outputs.run_full }}"
    assert field(cs["Select execution scope"], 10, "REUSED") == "${{ steps.evidence.outputs.reused }}"
    assert field(cs["Select execution scope"], 10, "DOCS_VERIFIED") == "${{ steps.evidence.outputs.docs_verified }}"
    assert field(cs["Select execution scope"], 10, "CI_EVENT") == "${{ github.event_name }}"
    assert run(cs["Select required suites"]) == [
        "run_full=true", 'if [[ "$CI_EVENT" == pull_request ]]; then',
        '  run_full=$(python3 tests/ci/changed_paths.py --base "$CI_BASE_SHA" --head "$CI_HEAD_SHA")',
        'elif [[ "$CI_EVENT" == push ]]; then',
        '  run_full=$(python3 tests/ci/changed_paths.py --push --base "$CI_PUSH_BEFORE" --head "$CI_HEAD_SHA")',
        "fi", 'echo "run_full=$run_full" >> "$GITHUB_OUTPUT"',
        'if [[ "$run_full" == false ]]; then',
        "  echo 'Prose-only candidate: main pushes additionally require completed base evidence; this is not full-coverage evidence.' >> \"$GITHUB_STEP_SUMMARY\"",
        "else", "  echo 'Full compiler and acceptance suites are required.' >> \"$GITHUB_STEP_SUMMARY\"", "fi"]
    for key, value in {
        "CI_EVENT": "${{ github.event_name }}", "CI_BASE_SHA": "${{ github.event.pull_request.base.sha }}",
        "CI_HEAD_SHA": "${{ github.sha }}", "CI_PUSH_BEFORE": "${{ github.event.before }}",
        "CI_PUSH_FORCED": "${{ github.event.forced }}", "CI_PUSH_CREATED": "${{ github.event.created }}",
        "CI_PUSH_DELETED": "${{ github.event.deleted }}", "CI_REF": "${{ github.ref }}",
    }.items():
        assert field(cs["Select required suites"], 10, key) == value
    assert field(steps(cj["f0-linux"])["Require successful checks for the selected scope"], 10, "SCOPE") == "${{ needs.topology.outputs.scope }}"
    assert run(steps(aj["accepted"])["Require verified evidence or fresh complete coverage"]) == [
        'test "$SELECTION_RESULT" = success', 'case "$REUSED:$FULL_RESULT" in',
        "  true:skipped|false:success) ;;", "  *) exit 1 ;;", "esac"]
    assert run(steps(aj["select"])["Find completed exact-tree full CI"]) == [
        "python3 tests/ci/evidence.py select"]
    assert field(steps(aj["select"])["Find completed exact-tree full CI"], 10, "CI_EVENT") == "${{ github.event_name }}"
    assert run(steps(aj["select"])["Validate topology and selection"]) == [
        "make test-ci-topology",
        "python3 -m unittest discover -v -s tests/ci -p 'test_*.py'",
        "python3 -m unittest -v tests.q0.test_python_isolation",
        "python3 -m unittest -v tests.q0.test_g3r_f32_destroy_ready_static"]
    assert run(steps(cj["topology"])["Test change selection"]) == [
        "python3 -m unittest discover -v -s tests/ci -p 'test_*.py'",
        "python3 -m unittest -v tests.q0.test_python_isolation",
        "python3 -m unittest -v tests.q0.test_g3r_f32_destroy_ready_static"]
    assert "      - run: make test-ci-topology\n" in cj["topology"]
    suite = ej["suites"]
    assert field(suite, 4, "runs-on") == "ubuntu-22.04"
    assert field(suite, 4, "timeout-minutes") == "${{ matrix.timeout }}"
    assert field(suite, 6, "fail-fast") == "false"
    matrix = re.findall(r"- suite: ([a-z0-9-]+)\n\s+test_target: ([a-z0-9-]+)\n\s+timeout: ([0-9]+)", suite)
    assert [(s, t, int(v)) for s, t, v in matrix] == SUITES
    for name, value in {
        "CC": "clang-21", "CXX": "clang++-21", "ESHKOL_CXX_COMPILER": "clang++-21",
        "ESHKOL_JOBS": "'2'",
        "LLVM_CONFIG_EXECUTABLE": "llvm-config-21", "A0_COMPILER_TIMEOUT_SECONDS": "'60'",
        "P1_COMPILER_TIMEOUT_SECONDS": "${{ matrix.suite == 'parameter-state' && '1200' || '900' }}",
        "P1_TWO_COMPILERS": "${{ matrix.suite == 'parameter-state' && 'auto' || '0' }}",
        **{k: "'1'" for k in ("P1_LSAN", "C1_LSAN", "I2_ASAN_DETECT_LEAKS",
           "K2_ASAN_DETECT_LEAKS", "D2_ASAN_DETECT_LEAKS", "N2_ASAN_DETECT_LEAKS",
           "O2_ASAN_DETECT_LEAKS", "L3S_ASAN_DETECT_LEAKS", "N3K_ASAN_DETECT_LEAKS",
           "G3S_ASAN_DETECT_LEAKS", "M3T_ASAN_DETECT_LEAKS", "M3_ASAN_DETECT_LEAKS",
           "G3N_ASAN_DETECT_LEAKS", "G3C4_ASAN_DETECT_LEAKS",
           "MP4_ASAN_DETECT_LEAKS", "AC4_ASAN_DETECT_LEAKS",
           "AMD4_ASAN_DETECT_LEAKS", "AMD4_TEST_LOADER_FIXTURES",
           "MOD5_ASAN_DETECT_LEAKS", "DIST5_ASAN_DETECT_LEAKS",
           "EVAL5_ASAN_DETECT_LEAKS")}
    }.items():
        assert field(suite, 6, name) == value
    assert (
        f"      - uses: {CHECKOUT}\n"
        "        with:\n"
        "          fetch-depth: ${{ matrix.suite == 'wave4-foundations' && '0' || '1' }}\n"
    ) in suite
    ss = steps(suite)
    assert set(ss) == {"Install host dependencies", "Restore pinned Eshkol toolchain",
        "Select pinned oracle Python", "Install pinned development oracle",
        "Verify pinned Eshkol toolchain", "Build suite prerequisites", "Run full suite",
        "Upload tested CLI3 binary"}
    assert suite.count("if:") == 3
    for name in ("Select pinned oracle Python", "Install pinned development oracle"):
        assert field(ss[name], 8, "if") == (
            "matrix.suite == 'native-numerics' || matrix.suite == 'native-optimizer' "
            "|| matrix.suite == 'model-composition' || matrix.suite == 'tr3-public-installed'")
    assert run(ss["Build suite prerequisites"]) == [
        "started=$SECONDS", 'if [[ "${{ matrix.suite }}" == canonical-build ]]; then',
        "  make clean && make build", "else",
        '  /usr/bin/bash scripts/ci-build-prerequisites.sh "${{ matrix.suite }}"', "fi",
        'echo "prerequisite_seconds=$((SECONDS - started))" >> "$GITHUB_STEP_SUMMARY"']
    assert run(ss["Run full suite"]) == [
        "started=$SECONDS", 'make "${{ matrix.test_target }}"',
        'echo "suite_seconds=$((SECONDS - started))" >> "$GITHUB_STEP_SUMMARY"']
    assert field(ss["Run full suite"], 10, "CLI3_BINARY_ARTIFACT_ROOT") == (
        "${{ runner.temp }}/cli3-binary-artifact")
    upload = ss["Upload tested CLI3 binary"]
    assert field(upload, 8, "if") == "${{ success() && matrix.suite == 'cli3-commands' }}"
    assert field(upload, 8, "uses") == (
        "actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02")
    assert field(upload, 10, "name") == (
        "cli3-fixed-binary-${{ github.run_id }}-${{ github.run_attempt }}")
    assert field(upload, 10, "path") == "${{ runner.temp }}/cli3-binary-artifact.tar*"
    assert field(upload, 10, "if-no-files-found") == "error"
    assert field(upload, 10, "retention-days") == "30"
    for name in ("Install host dependencies", "Install pinned development oracle",
                 "Verify pinned Eshkol toolchain", "Build suite prerequisites", "Run full suite"):
        assert field(ss[name], 8, "shell") == "/usr/bin/bash -euo pipefail {0}"
    assert run(ss["Verify pinned Eshkol toolchain"]) == ["make toolchain"]
    assert 'test "$(llvm-config-21 --version)" = \'21.1.8\'' in run(ss["Install host dependencies"])
    assert "          python-version: '3.14.6'" in ss["Select pinned oracle Python"]
    assert field(ss["Select pinned oracle Python"], 8, "uses") == "actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1"
    assert field(ss["Restore pinned Eshkol toolchain"], 8, "uses") == "actions/cache@0057852bfaa89a56745cba8c7296529d2fc39830"
    assert 'ATEN_CPU_CAPABILITY=default' in ss["Install pinned development oracle"]
    assert 'MKL_CBWR=COMPATIBLE' in ss["Install pinned development oracle"]
    assert suite.count("MKL_CBWR") == 2
    assert 'os.environ.get("ATEN_CPU_CAPABILITY") == "default"' in ss["Install pinned development oracle"]
    assert 'os.environ.get("MKL_CBWR") == "COMPATIBLE"' in ss["Install pinned development oracle"]
    assert 'torch.backends.cpu.get_cpu_capability() == "DEFAULT"' in ss["Install pinned development oracle"]
    for variable, value in (("M3", "n2_oracle_python"), ("N2", "n2_oracle_python"), ("O2", "oracle_python"), ("A2", "oracle_python")):
        assert f'echo "{variable}_ORACLE_PYTHON=${value}"' in ss["Install pinned development oracle"]
    assert 'echo "Q0_PYTHON=$oracle_python"' in ss["Install pinned development oracle"]
    reference = ej["io5-gguf"]
    assert field(reference, 4, "name") == "Supported suite / io5-gguf"
    assert field(reference, 4, "runs-on") == "ubuntu-22.04"
    assert field(reference, 4, "timeout-minutes") == "10"
    assert "if:" not in reference
    assert reference.count("      - ") == 6  # Checkout plus five named steps.
    rs = steps(reference)
    assert set(rs) == {"Install pinned native compiler", "Build pinned native GGUF witness library",
                       "Select pinned IO5 Python", "Install pinned IO5 reference",
                       "Run mandatory IO5 reference gate"}
    assert '6084F3CF814B57C1CF12EFD515CF4D18AF4F7421' in rs["Install pinned native compiler"]
    assert 'llvm-toolchain-jammy-21 main' in rs["Install pinned native compiler"]
    assert 'sudo apt-get install -y clang-21 cmake curl ninja-build' in rs["Install pinned native compiler"]
    assert run(rs["Build pinned native GGUF witness library"]) == [
        '/usr/bin/bash scripts/prepare-io5-ggml-native.sh "$RUNNER_TEMP/io5-ggml" clang-21 clang++-21 21.1.8']
    assert field(rs["Select pinned IO5 Python"], 8, "uses") == "actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1"
    assert field(rs["Select pinned IO5 Python"], 10, "python-version") == "'3.14.6'"
    assert run(rs["Install pinned IO5 reference"]) == [
        'python3 -m venv "$RUNNER_TEMP/io5-reference"',
        '"$RUNNER_TEMP/io5-reference/bin/python" -m pip install \\',
        '  --disable-pip-version-check \\',
        '  -r tests/io5/requirements-gguf-reference.lock']
    assert run(rs["Run mandatory IO5 reference gate"]) == [
        'IO5_GGUF_REFERENCE_PYTHON="$RUNNER_TEMP/io5-reference/bin/python" \\',
        'IO5_GGUF_NATIVE_REQUIRED=1 \\',
        'IO5_GGUF_NATIVE_PREFIX="$RUNNER_TEMP/io5-ggml/prefix" \\',
        'IO5_GGML_SOURCE_ARCHIVE="$RUNNER_TEMP/io5-ggml/ggml.tar.gz" \\',
        'IO5_GGUF_NATIVE_CC=clang-21 \\',
        'IO5_GGUF_NATIVE_CXX=clang++-21 make test-io5-gguf']
    native_prepare = read("scripts/prepare-io5-ggml-native.sh")
    for required in ("417a024b4fb6bc3116d41af7c067166a039bdf12",
                     "eb2fb2d60331e78de996f4fd3f9cee955cfcab2546b7ad64100444730f39ede7",
                     'sha256sum -c -',
                     'cmake --build "$work_dir/build" --target ggml-base --parallel 2',
                     '-DGGML_CPU=OFF', '-DGGML_BUILD_TESTS=OFF'):
        assert required in native_prepare
    native_test = read("tests/io5/test_gguf_native.py")
    assert 'os.environ.get("IO5_GGUF_NATIVE_REQUIRED") == "1"' in native_test
    assert 'self.fail("required native GGML prefix not configured")' in native_test
    for path, expected in {
        "tests/io5/requirements-gguf-reference.lock": ["-r requirements-reference.lock", "gguf==0.19.0", "numpy==2.5.4"],
        "tests/io5/requirements-reference.lock": ["safetensors==0.6.2"],
    }.items():
        assert [line for line in read(path).splitlines() if line and not line.startswith("#")] == expected
    for step in (rs["Install pinned native compiler"], rs["Build pinned native GGUF witness library"],
                 rs["Install pinned IO5 reference"], rs["Run mandatory IO5 reference gate"]):
        assert field(step, 8, "shell") == "/usr/bin/bash -euo pipefail {0}"
    assert field(ej["evidence"], 4, "needs") == "[suites, io5-gguf]"
    assert field(ej["evidence"], 4, "if") == "${{ always() }}"
    assert field(steps(ej["evidence"])["Require complete coverage and record tested tree"], 10, "SUITES_RESULT") == "${{ needs.suites.result }}"
    assert field(steps(ej["evidence"])["Require complete coverage and record tested tree"], 10, "IO5_RESULT") == "${{ needs.io5-gguf.result }}"
    assert run(steps(ej["evidence"])["Require complete coverage and record tested tree"]) == [
        'test "$SUITES_RESULT" = success', 'test "$IO5_RESULT" = success',
        "python3 tests/ci/evidence.py emit"]
    for body in (suite, reference, ej["evidence"], cj["topology"], aj["select"]):
        assert f"      - uses: {CHECKOUT}" in body
    for body in (cj["f0-linux"], aj["accepted"], ej["evidence"]):
        assert field(body, 4, "timeout-minutes") == "2"
    assert field(cj["topology"], 4, "timeout-minutes") == "3"
    assert field(aj["select"], 4, "timeout-minutes") == "3"
    # The source-only CG gate remains mandatory within the existing M3 suite.
    m3 = read("scripts/test-m3.sh")
    m3_calls = re.findall(r'^/usr/bin/bash "\$\{PROJECT_ROOT\}/scripts/([^"\n]+)"$', m3, re.M)
    assert m3_calls == ["test-m3-native.sh", "test-m3-reference.sh",
                       "test-m3-numerical.sh", "test-m3-package.sh", "test-m3cg.sh"]
    assert [line for line in m3.splitlines() if line and not line.startswith("#")][3:] == [
        '/usr/bin/bash "${PROJECT_ROOT}/scripts/' + name + '"' for name in m3_calls]
    cg = read("scripts/test-m3cg.sh")
    assert [line for line in cg.splitlines() if line and not line.startswith("#")][3:] == [
        "python3 -m unittest -v tests.m3cg.test_contract",
        'python3 "${PROJECT_ROOT}/tests/m3cg/measure_gate.py" "$(project_build_dir)/m3cg"']
    measured = read("tests/m3cg/measure_gate.py")
    assignments = [node for node in ast.parse(measured).body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "GATES" for t in node.targets)]
    assert len(assignments) == 1
    assert ast.literal_eval(assignments[0].value) == ("test-m3cg-native.sh", "test-m3cg-package.sh")
    assert 'if result.returncode:\n            return result.returncode' in measured
    assert 'raise SystemExit(main())' in measured
    assert 'ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1' in read("scripts/test-m3cg-native.sh")
    e3_native = read("scripts/test-e3-native-frame.sh")
    assert "verify_supported_host" in e3_native
    assert '"${PROJECT_ROOT}/tests/e3_native/header_cpp.cpp" -c' in e3_native
    assert 'for e3_mode in normal sanitize; do' in e3_native
    assert '-fsanitize=address,undefined' in e3_native
    assert 'ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1' in e3_native
    assert '"${PROJECT_ROOT}/tests/e3_native/test_frame.c"' in e3_native
    e3_parity = read("scripts/test-e3-native-parity.sh")
    assert "verify_supported_host" in e3_parity
    assert e3_parity.count("require_q0") == 3
    assert "require_q0() {" in e3_parity
    assert "[[ \"${versions}\" == $'3.14.6\\n2.13.0+cpu' ]]" in e3_parity
    assert "ATEN_CPU_CAPABILITY=default" in e3_parity
    assert "MKL_CBWR=COMPATIBLE" in e3_parity
    assert "for build_mode in normal sanitize; do" in e3_parity
    assert "detect_leaks=1" in e3_parity
    assert '"${PROJECT_ROOT}/tests/e3_native_parity/test_frame_parity.c"' in e3_parity
    assert "e3_frame.c" not in read("scripts/build.sh")
    targets = recipes(make)
    assert re.search(r"^test-io5-gguf:\s*$", make, re.M)
    assert targets["test-io5-gguf"] == ["/usr/bin/bash scripts/test-io5-gguf.sh"]
    io5_gate = read("scripts/test-io5-gguf.sh")
    for required in (
        'export CC="${IO5_GGUF_NATIVE_CC:-clang}"',
        'export CXX="${IO5_GGUF_NATIVE_CXX:-clang++}"',
        'bash scripts/build-io5-quant.sh',
        'export IO5_QUANT_REQUIRED=1',
        'export ESHKOL_IO5_QUANT_LIB="${io5_root}/build/io5_quant/libeshkol_transformer_io5_quant.so"',
        'bash scripts/test-io5.sh',
        'if [[ "${IO5_GGUF_NATIVE_REQUIRED:-0}" == 1 || -n "${IO5_GGUF_NATIVE_PREFIX:-}${IO5_GGML_SOURCE_ARCHIVE:-}" ]]; then',
        'bash scripts/test-io5-q8-ggml-decoder.sh',
    ):
        assert required in io5_gate
    assert '"${IO5_REFERENCE_PYTHON:-python3}" -m unittest discover -s tests/io5 -p \'test_*.py\' -v' in read("scripts/test-io5.sh")
    assert "class ModelMappingTests(unittest.TestCase):" in read("tests/io5/test_model_mapping.py")
    assert "class QuantizedInterchangeTests(unittest.TestCase):" in read("tests/io5/test_quantized_interchange.py")
    assert targets["test-ci-dataset-resources-after-build"] == [
        "/usr/bin/bash scripts/test-d2.sh --phase resources"]
    assert targets["test-ci-m3-after-build"] == [
        "/usr/bin/bash scripts/test-m3.sh", "/usr/bin/bash scripts/test-e3-native-frame.sh",
        "/usr/bin/bash scripts/test-e3-native-parity.sh",
        "/usr/bin/bash scripts/test-tr3b.sh"]
    assert targets["test-e3-native-frame"] == [
        "/usr/bin/bash scripts/test-e3-native-frame.sh"]
    assert targets["test-e3-native-parity"] == [
        "/usr/bin/bash scripts/test-e3-native-parity.sh"]
    assert targets["test-tr3b"] == ["/usr/bin/bash scripts/test-tr3b.sh"]
    assert targets["test-ci-g3n-after-build"] == [
        "/usr/bin/bash scripts/test-g3n.sh", "/usr/bin/bash scripts/test-g3c4.sh"]
    assert targets["test-ci-g3s-after-build"] == [
        "/usr/bin/bash scripts/test-g3s.sh"]
    assert targets["test-ci-cli3-after-build"] == [
        "/usr/bin/bash scripts/test-cli3-ci.sh"]
    assert targets["test-ci-data4-after-build"] == [
        "/usr/bin/bash scripts/test-data4-source.sh",
        "/usr/bin/bash scripts/test-data4-native.sh"]
    assert targets["test-ci-tr3-public-after-build"] == [
        "/usr/bin/bash scripts/test-tr3-public-installed-linked.sh --host"]
    assert targets["test-tr3-public-installed"] == [
        "/usr/bin/bash scripts/test-tr3-public-installed-linked.sh --host"]
    assert targets["test-ci-g3g-p2g2-after-build"] == [
        "/usr/bin/bash scripts/test-g3g-p2g2-ci.sh --host"]
    assert targets["test-g3g-p2g2-public"] == [
        "/usr/bin/bash scripts/test-g3g-p2g2-ci.sh --host"]
    g3g_ci = read("scripts/test-g3g-p2g2-ci.sh")
    for required in (
        "set -euo pipefail",
        "verify_toolchain",
        "G3-G P2/G2 CI --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST",
        "${RUNNER_TEMP:-${TMPDIR:-/tmp}}",
        'mktemp -d "${workspace_root}/.deps/eshkol-g3g-p2g2-ci-cache.XXXXXX"',
        'G3G_P2G2_AOT_CACHE_DIR="${host_cache_dir}"',
        'rm -rf -- "${host_cache_dir}"',
        "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
        "scripts/test-g3g-p2g2-public.sh",
        "scripts/test-cli3-p2g2-generate.sh",
        '${evidence}/g3g/installed',
        "G3G-P2G2-PUBLIC-PASS: checks=243",
        "CLI3-P2G2-GENERATE-PASS: positive=22 negative=48",
    ):
        assert required in g3g_ci, required
    g3g_public = read("scripts/test-g3g-p2g2-public.sh")
    for required in (
        "G3-G P2/G2 public --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST",
        'XDG_CACHE_HOME="${g3g_cache_dir}"',
        "ESHKOL_ARENA_POISON=1",
        "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1",
        "tests/g3g_p2g2/check_public_closure.py",
    ):
        assert required in g3g_public, required
    cli3_p2g2 = read("scripts/test-cli3-p2g2-generate.sh")
    for required in (
        "CLI3 P2/G2 generate --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST",
        'XDG_CACHE_HOME="${cli_cache_dir}"',
        'env["ESHKOL_ARENA_POISON"] = "1"',
        'env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"',
        "tests/g3g_p2g2/check_public_closure.py",
    ):
        assert required in cli3_p2g2, required
    assert targets["test-ci-g3g-manual-after-build"] == [
        "/usr/bin/bash scripts/test-g3g-manual-ci.sh --host"]
    assert targets["test-g3g-manual-public"] == [
        "/usr/bin/bash scripts/test-g3g-manual-ci.sh --host"]
    g3g_manual_ci = read("scripts/test-g3g-manual-ci.sh")
    for required in (
        "set -euo pipefail",
        "verify_toolchain",
        "G3-G manual CI --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST",
        "${RUNNER_TEMP:-${TMPDIR:-/tmp}}",
        'mktemp -d "${workspace_root}/.deps/eshkol-g3g-manual-ci-cache.XXXXXX"',
        'TMPDIR="${host_cache_dir}/tmp"',
        'XDG_CACHE_HOME="${host_cache_dir}"',
        'G3G_MANUAL_AOT_CACHE_DIR="${host_cache_dir}"',
        'rm -rf -- "${host_cache_dir}"',
        "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
        "scripts/test-g3g-manual-public.sh",
        "G3G-MANUAL-PUBLIC-PASS",
    ):
        assert required in g3g_manual_ci, required
    g3g_manual_public = read("scripts/test-g3g-manual-public.sh")
    for required in (
        'XDG_CACHE_HOME="${g3g_cache_dir}"',
        "-u ESHKOL_AOT_MODULE_CACHE_DIR",
        "ESHKOL_ARENA_POISON=1",
        "tests/g3g_manual/check_public_closure.py",
        "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
    ):
        assert required in g3g_manual_public, required
    assert targets["test-ci-wave4-after-build"] == [
        "/usr/bin/bash scripts/test-wave4-foundations-ci.sh"]
    assert targets["test-wave4-foundations"] == [
        "/usr/bin/bash scripts/test-wave4-foundations-ci.sh"]
    assert re.search(r"^test-wave4-foundations:\s*$", make, re.M)
    wave4_individual_targets = (
        ("test-mp4", "scripts/test-mp4.sh"),
        ("test-mp4-mod5", "scripts/test-mp4-mod5.sh"),
        ("test-mp4-mod5-o2", "scripts/test-mp4-mod5-o2.sh"),
        ("test-ac4", "scripts/test-ac4.sh"),
        ("test-ac4-o2-replay", "scripts/test-ac4-o2-replay.sh"),
        ("test-ac4-mp4-o2", "scripts/test-ac4-mp4-o2.sh"),
        ("test-pa4", "scripts/test-pa4.sh"),
        ("test-pa4-wider", "scripts/test-pa4-wider.sh"),
        ("test-pa4-wider-joint", "scripts/test-pa4-wider-joint.sh"),
        ("test-pa4-wider-m3t", "scripts/test-pa4-wider-m3t.sh"),
        ("test-pa4-wider-m3t-o2", "scripts/test-pa4-wider-m3t-o2.sh"),
        ("test-pa4-wider-mod5-o2", "scripts/test-pa4-wider-mod5-o2.sh"),
        ("test-amd4", "scripts/test-amd4.sh"),
    )
    for target_name, script_path in wave4_individual_targets:
        assert targets[target_name] == [f"/usr/bin/bash {script_path}"], target_name
    wave4_ci = read("scripts/test-wave4-foundations-ci.sh")
    assert "|| true" not in wave4_ci
    for required in (
        "set -euo pipefail",
        "CC=clang-21",
        "CXX=clang++-21",
        'MP4_ASAN_DETECT_LEAKS="${MP4_ASAN_DETECT_LEAKS:-1}"',
        'AC4_ASAN_DETECT_LEAKS="${AC4_ASAN_DETECT_LEAKS:-1}"',
        'AMD4_ASAN_DETECT_LEAKS="${AMD4_ASAN_DETECT_LEAKS:-1}"',
        'AMD4_TEST_LOADER_FIXTURES="${AMD4_TEST_LOADER_FIXTURES:-1}"',
        *(script_path for _, script_path in wave4_individual_targets),
        "WAVE4-FOUNDATIONS-CI-PASS: gates=%d",
    ):
        assert required in wave4_ci, required
    assert targets["test-ci-wave5-after-build"] == [
        "/usr/bin/bash scripts/test-wave5-native-ci.sh"]
    assert targets["test-wave5-native"] == [
        "/usr/bin/bash scripts/test-wave5-native-ci.sh"]
    assert re.search(r"^test-wave5-native:\s*$", make, re.M)
    wave5_individual_targets = (
        ("test-mod5", "scripts/test-mod5.sh"),
        ("test-mod5-o2-continuation", "scripts/test-mod5-o2-continuation.sh"),
        ("test-mod5-width16-storage-copy", "scripts/test-mod5-width16-storage-copy.sh"),
        ("test-dist5", "scripts/test-dist5.sh"),
        ("test-dist5-mod5", "scripts/test-dist5-mod5.sh"),
        ("test-dist5-weighted-sgd", "scripts/test-dist5-weighted-sgd.sh"),
        ("test-dist5-weighted-o2", "scripts/test-dist5-weighted-o2.sh"),
        ("test-dist5-ac4-mp4-o2", "scripts/test-dist5-ac4-mp4-o2.sh"),
        ("test-eval5", "scripts/test-eval5.sh"),
        ("test-eval5-g3c4-live-mc", "scripts/test-eval5-g3c4-live-mc.sh"),
        ("test-eval5-io5-quant-mod5", "scripts/test-eval5-io5-quant-mod5.sh"),
        ("test-io5-quant", "scripts/test-io5-quant.sh"),
        ("test-io5-quant-mod5-o2-continue", "scripts/test-io5-quant-mod5-o2-continue.sh"),
        ("test-data4-quality-t2-native", "scripts/test-data4-quality-t2-native.sh"),
        ("test-beam-cd-composition", "scripts/test-beam-cd-composition.sh"),
        ("test-constrained-beam", "scripts/test-constrained-beam.sh"),
        ("test-beam-cd-live-cpu", "scripts/test-beam-cd-live-cpu.sh"),
        ("test-spec-paged-witness", "scripts/test-spec-paged-witness.sh"),
        ("test-spec-paged-round", "scripts/test-spec-paged-round.sh"),
        ("test-spec-live-model", "scripts/test-spec-live-model.sh"),
        ("test-spec-mod5-gqa-paged", "scripts/test-spec-mod5-gqa-paged.sh"),
        ("test-paged-kv-model-attention", "scripts/test-paged-kv-model-attention.sh"),
        ("test-paged-kv-mod5-gqa", "scripts/test-paged-kv-mod5-gqa.sh"),
        ("test-paged-kv-constrained-beam", "scripts/test-paged-kv-constrained-beam.sh"),
    )
    for target_name, script_path in wave5_individual_targets:
        assert targets[target_name] == [f"/usr/bin/bash {script_path}"], target_name
    wave5_ci = read("scripts/test-wave5-native-ci.sh")
    assert "|| true" not in wave5_ci
    for required in (
        "set -euo pipefail",
        "CC=clang-21",
        "CXX=clang++-21",
        'MOD5_ASAN_DETECT_LEAKS="${MOD5_ASAN_DETECT_LEAKS:-1}"',
        'DIST5_ASAN_DETECT_LEAKS="${DIST5_ASAN_DETECT_LEAKS:-1}"',
        'EVAL5_ASAN_DETECT_LEAKS="${EVAL5_ASAN_DETECT_LEAKS:-1}"',
        *(script_path for _, script_path in wave5_individual_targets),
        "WAVE5-NATIVE-CI-PASS: gates=%d",
    ):
        assert required in wave5_ci, required
    assert targets["test-ci-wave5-aot-after-build"] == [
        "/usr/bin/bash scripts/test-wave5-aot-ci.sh"]
    assert targets["test-wave5-aot"] == [
        "/usr/bin/bash scripts/test-wave5-aot-ci.sh"]
    assert re.search(r"^test-wave5-aot:\s*$", make, re.M)
    wave5_aot_individual_targets = (
        ("test-t2-trainer", "scripts/test-t2-trainer.sh"),
        ("test-data4-pipeline", "scripts/test-data4-pipeline.sh"),
        ("test-beam-search", "scripts/test-beam-search.sh"),
        ("test-constrained-decode", "scripts/test-constrained-decode.sh"),
        ("test-paged-kv", "scripts/test-paged-kv.sh"),
        ("test-spec-decode", "scripts/test-spec-decode.sh"),
    )
    for target_name, script_path in wave5_aot_individual_targets:
        assert targets[target_name] == [f"/usr/bin/bash {script_path}"], target_name
    wave5_aot_ci = read("scripts/test-wave5-aot-ci.sh")
    assert "|| true" not in wave5_aot_ci
    for required in (
        "set -euo pipefail",
        "CC=clang-21",
        "CXX=clang++-21",
        *(script_path for _, script_path in wave5_aot_individual_targets),
        "WAVE5-AOT-CI-PASS: gates=%d",
    ):
        assert required in wave5_aot_ci, required
    tr3_public = read("scripts/test-tr3-public-installed-linked.sh")
    for required in (
        "set -euo pipefail",
        "verify_toolchain",
        "TR3 public installed --host mode refuses ESHKOL_ALLOW_UNSUPPORTED_HOST",
        "${RUNNER_TEMP:-${TMPDIR:-/tmp}}",
        'mktemp -d "${workspace_root}/.deps/eshkol-tr3-public-cache.XXXXXX"',
        'TR3_WORK_CACHE="${host_cache_dir}"',
        "Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root",
        "ESHKOL_JIT_CACHE=0",
        "ESHKOL_ARENA_POISON=1",
        "tests.tr3_public_installed.test_overfit_source_contract",
        "tests.tr3_public_installed.test_overfit_checker",
        "tests.tr3_public_installed.test_heldout_checker",
        "tests.tr3_public_installed.check_unequal_reference",
        "tests.tr3_public_installed.check_unequal_witness",
        "tests.tr3_public_installed.check_one_batch_overfit",
        "tests.tr3_public_installed.check_heldout",
        'cmp "${source_manifest}" "${evidence}/source-closure.txt"',
        'cmp native/tr3_public_installed_exports.txt "${out}/global-defined.txt"',
        'cmp "${undefined_manifest}" \\\n  "${evidence}/undefined-symbols.txt"',
        "TR3-PUBLIC-OPERANDS-PASS",
        "TR3-PUBLIC-METRICS-LINKED-PASS",
        "TR3-PUBLIC-STEP-AOT-PASS",
        "TR3-PUBLIC-FRESH-RESUME-PASS",
        "TR3-PUBLIC-EVALUATE-AOT-PASS",
        "TR3-HELDOUT-AOT-PASS",
        "TR3-PUBLIC-METRICS-BRIDGE-PASS",
    ):
        assert required in tr3_public, required
    evidence_tree = ast.parse(read("tests/ci/evidence.py"))
    evidence_suites = [node for node in evidence_tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "SUITES" for t in node.targets)]
    assert len(evidence_suites) == 1
    # Pre-GGUF evidence cannot satisfy the complete coverage inventory.
    expected_suites = tuple(s for s, _, _ in SUITES) + ("io5-gguf",)
    assert ast.literal_eval(evidence_suites[0].value) == expected_suites
    cli3_ci = read("scripts/test-cli3-ci.sh")
    assert "set -euo pipefail" in cli3_ci
    assert "|| true" not in cli3_ci
    assert 'mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/eshkol-cli3-ci.XXXXXX"' in cli3_ci
    cli3_tail = [line.strip().rstrip("\\").strip() for line in
                 cli3_ci.split("printf 'CLI3 CI evidence: %s\\n' \"${evidence}\"\n", 1)[1].splitlines()]
    assert cli3_tail == [
        '/usr/bin/bash "${PROJECT_ROOT}/scripts/test-cli3-production-generate.sh"',
        '"${evidence}/production-generate"',
        '/usr/bin/bash "${PROJECT_ROOT}/scripts/test-cli3-cross-command-chain.sh"',
        '"${evidence}/cross-command-chain" "${evidence}/production-generate"',
        'if [[ -n "${CLI3_BINARY_ARTIFACT_ROOT:-}" ]]; then',
        '/usr/bin/bash "${PROJECT_ROOT}/scripts/package-cli3-binary.sh"',
        '"${evidence}/production-generate" "${CLI3_BINARY_ARTIFACT_ROOT}"',
        'fi',
    ]
    production = read("scripts/test-cli3-production-generate.sh")
    assert "tests.cli3.test_installed_corpus_validate" in production
    assert "CLI3_INSTALLED_BINARY=\"${scratch}/eshkol-transformer\"" in production
    assert 'sha256sum "${scratch}/eshkol-transformer" >"${evidence}/binary-before.sha256"' in production
    assert 'phase_begin tested-binary-unchanged\nsha256sum -c "${evidence}/binary-before.sha256" >/dev/null' in production
    assert "printf 'CLI3-PRODUCTION-GENERATE-PASS\\n' >\"${evidence}/gate.pass\"" in production
    cross_command = read("scripts/test-cli3-cross-command-chain.sh")
    assert "printf 'CLI3-CROSS-COMMAND-CHAIN-PASS\\n' >\"${evidence}/gate.pass\"" in cross_command
    assert targets["test-after-build"] == FULL
    assert targets["test-ci-clean-build-after-build"] == ["$(MAKE) smoke-after-build benchmark-after-build"]
    assert targets["test-acceptance-predecessors-after-build"] == [c for c in FULL if c != "/usr/bin/bash scripts/test-c2.sh"]
    assert targets["test-acceptance-c2-after-build"] == ["/usr/bin/bash scripts/test-c2.sh"]
    leaves = []
    for suite_id, target, _ in SUITES:
        assert re.search(rf"^{target}:\s*$", make, re.M), target
        if suite_id == "canonical-build":
            continue
        if suite_id.startswith("c2-"):
            assert targets[target] == [f"/usr/bin/bash scripts/test-c2.sh --group {suite_id}"]
        else:
            leaves += targets[target]
    assert Counter(leaves) == Counter(c for c in FULL if c != "/usr/bin/bash scripts/test-c2.sh")
    assert len(leaves) == len(FULL) - 1
    canonical = ["/usr/bin/bash scripts/" + s for s in (
        "generate-p1-roots.sh --check", "build.sh", "build-a2.sh",
        "build-p1-identity.sh", "build-p1-package.sh", "build-c1.sh",
        "build-t1.sh", "build-t2.sh", "build-d2.sh", "build-c2.sh", "build-m3t.sh", "build-m3.sh", "build-g3n.sh", "build-g3c4.sh")]
    assert targets["build"] == canonical
    metrics_build = "/usr/bin/bash scripts/build-e3-metrics.sh"
    assert targets["build-ci-core"].count(metrics_build) == 1
    assert targets["test-e3-metrics"] == ["/usr/bin/bash scripts/" + name for name in (
        "build-k1.sh", "build-l2.sh", "build-i1.sh", "build-i2.sh", "build-l3s.sh",
        "build-e3-metrics.sh", "test-e3-metrics.sh")]
    assert read("scripts/build.sh").count('/usr/bin/bash "${PROJECT_ROOT}/scripts/build-e3-metrics.sh"') == 1
    diagnostic = cj["attention-supported-diagnostic"]
    assert field(diagnostic, 4, "name") == "A2 attention benchmark only (non-admission)"
    assert field(diagnostic, 4, "if") == "${{ github.event_name == 'workflow_dispatch' && inputs.attention_supported_diagnostic && !inputs.data4_installed_diagnostic && !inputs.wave5_tooling_diagnostic }}"
    assert field(diagnostic, 4, "runs-on") == "ubuntu-22.04"
    assert field(diagnostic, 4, "timeout-minutes") == "75"
    assert diagnostic.count(CHECKOUT) == 1
    assert "uses: actions/cache@0057852bfaa89a56745cba8c7296529d2fc39830" in diagnostic
    assert "uses: actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02" in diagnostic
    assert "full-coverage.yml" not in diagnostic
    assert "make benchmark-after-build" not in diagnostic
    diagnostic_steps = steps(diagnostic)
    assert run(diagnostic_steps["Install pinned host dependencies"]) == run(
        steps(ej["suites"])["Install host dependencies"])
    assert run(diagnostic_steps["Verify pinned Eshkol toolchain"]) == [
        'make toolchain 2>&1 | tee "$RUNNER_TEMP/attention-supported-diagnostic/toolchain.log"']
    assert run(diagnostic_steps["Measure supported A2 attention"]) == [
        'make benchmark-attention-supported 2>&1 | tee "$RUNNER_TEMP/attention-supported-diagnostic/benchmark.log"']
    assert field(diagnostic_steps["Measure supported A2 attention"], 10, "BENCHMARK_REPORT") == (
        "${{ runner.temp }}/attention-supported-diagnostic/attention-v2-supported-report.json")
    identity = run(diagnostic_steps["Verify exact attention diagnostic ref"])
    for guard in (
        'test "$GITHUB_REF" = refs/heads/codex/b0-attention-supported-v2-20261116',
        '[[ "$EXPECTED_HEAD" =~ ^[0-9a-f]{40}$ ]]',
        'test "$(git rev-parse HEAD)" = "$GITHUB_SHA"',
        'test "$GITHUB_SHA" = "$EXPECTED_HEAD"',
        'test -z "$(git status --porcelain --untracked-files=all)"',
    ):
        assert guard in identity
    assert field(diagnostic_steps["Verify exact attention diagnostic ref"], 10, "EXPECTED_HEAD") == "${{ inputs.expected_attention_head }}"
    assert field(diagnostic_steps["Seal attention diagnostic evidence"], 8, "if") == "always()"
    assert 'sha256sum) > "$root/SHA256SUMS"' in run(
        diagnostic_steps["Seal attention diagnostic evidence"])[-1]
    assert field(diagnostic_steps["Upload attention diagnostic evidence"], 8, "if") == "always()"
    assert field(diagnostic_steps["Upload attention diagnostic evidence"], 10,
                 "if-no-files-found") == "error"
    assert targets["benchmark-attention-supported"] == [
        "/usr/bin/bash scripts/benchmark-attention.sh --supported"]
    return len(SUITES) + 1


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    print(f"CI TOPOLOGY PASS: {check(root)} shared suites; full {len(FULL)}-command coverage, six C2 groups, clean build, strict evidence gates")
