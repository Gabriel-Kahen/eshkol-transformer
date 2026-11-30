from __future__ import annotations

import ast
from dataclasses import dataclass
import os
from pathlib import Path
import re


class Doc5CheckError(ValueError):
    """Raised when a DOC5 documentation or source contract check fails."""


DOC5_API_REFERENCE = "docs/DOC5_API_REFERENCE.md"
DOC5_CORPUS_TUTORIAL = "docs/DOC5_CORPUS_TO_MODEL_TUTORIAL.md"
DOC5_BPE_TUTORIAL = "docs/DOC5_BPE_CORPUS_TUTORIAL.md"
ALL_DOC5_DOCS = (
    DOC5_API_REFERENCE,
    DOC5_CORPUS_TUTORIAL,
    DOC5_BPE_TUTORIAL,
)

WAVE4_5_SECTION_PREFIX = "Opt-in Wave 4"
WAVE4_5_CONTRACT_DOCS = (
    "IO5_QUANTIZED_INTERCHANGE.md",
    "DIST5_DATA_PARALLEL.md",
    "SPEC_PAGED_ROUND.md",
    "CONSTRAINED_BEAM_STEP.md",
    "PA4_WIDER_ATTENTION.md",
)

# All 43 pre-existing baseline rows must remain intact.
BASELINE_43_ROWS: tuple[tuple[str, str], ...] = (
    ("A0", "lib/transformer/api_contract.esk"),
    ("E1", "lib/transformer/error_public.esk"),
    ("E1", "lib/transformer/error_internal.esk"),
    ("E1B", "lib/transformer/error_consumer.esk"),
    ("E1B", "native/e1b_error_consumer_private.esk"),
    ("P1 / P1L", "lib/transformer/module.esk"),
    ("P1 / P1L", "internal/p1/lib/transformer/module.esk"),
    ("T1", "lib/transformer/tokenizer.esk"),
    ("D1", "lib/transformer/data.esk"),
    ("K1", "include/eshkol_transformer/kernel_abi.h"),
    ("I1", "include/eshkol_transformer/i64_tensor.h"),
    ("C1", "internal/c1/lib/transformer/checkpoint_internal.esk"),
    ("X1", "lib/transformer/config.esk"),
    ("I2", "include/eshkol_transformer/f32_tensor.h"),
    ("K2", "lib/transformer/capabilities.esk"),
    ("N2", "include/eshkol_transformer/n2_primitives_abi.h"),
    ("N3K", "include/eshkol_transformer/n3k_primitives_abi.h"),
    ("A2", "include/eshkol_transformer/a2_attention_abi.h"),
    ("A2", "include/eshkol_transformer/a2_kv_cache.h"),
    ("L2", "include/eshkol_transformer/indexed_cross_entropy.h"),
    ("L3S", "include/eshkol_transformer/l3s_masked_objective_abi.h"),
    ("O2", "lib/transformer/optim.esk"),
    ("D2", "lib/transformer/data.esk"),
    ("T2", "internal/t2/lib/t2_bpe_core.esk"),
    ("C2", "lib/transformer/persistence.esk"),
    ("M3", "lib/transformer/model.esk"),
    ("M3T", "lib/transformer/diagnostic_transport.esk"),
    ("TR3", "lib/transformer/trainer.esk"),
    ("E3", "lib/transformer/evaluation.esk"),
    ("G3-N", "include/eshkol_transformer/g3n_primitives_abi.h"),
    ("G3-S", "include/eshkol_transformer/g3s_sampling_abi.h"),
    ("G3-C4", "include/eshkol_transformer/g3c4_primitives_abi.h"),
    ("CLI3", "src/eshkol_transformer/cli.esk"),
    ("CLI3", "native/cli3_extension.esk"),
    ("CLI3", "lib/transformer/cli3_corpus_validate.esk"),
    ("CLI3", "native/cli3_generate_extension.esk"),
    ("DATA4", "internal/data4/lib/data4_corpus.esk"),
    ("DATA4", "internal/data4/lib/data4_report_reader.esk"),
    ("DATA4 / CLI3", "native/cli3_data4_extension.esk"),
    ("F0 / R0", "toolchain/eshkol.lock"),
    ("CLI3", "scripts/run-cli3-downloaded-artifact.py"),
    ("Q0", "tests/q0/test_python_isolation.py"),
    ("B0", "scripts/test-b0.sh"),
)

REQUIRED_WAVE4_5_ROWS: tuple[tuple[str, str], ...] = (
    ("PA4-Wider", "include/eshkol_transformer/pa4_wider_attention_abi.h"),
    ("DIST5", "include/eshkol_transformer/dist5_collectives_abi.h"),
    ("SPEC5 / PKV5", "include/eshkol_transformer/spec_paged_round_abi.h"),
    ("BCD5", "include/eshkol_transformer/constrained_beam_abi.h"),
    ("BCD5", "native/constrained_beam_eshkol_bridge.h"),
    ("IO5", "include/eshkol_transformer/io5_quant_abi.h"),
    ("IO5", "tools/io5/quantized_interchange.py"),
)


@dataclass(frozen=True)
class ApiRow:
    line_no: int
    section: str
    component: str
    source: str
    symbols: tuple[str, ...]
    gates: tuple[str, ...]
    scope: str


_SPAN_RE = re.compile(r"`([^`]+)`")
_SOURCE_SPAN_RE = re.compile(r"^[ \t]*`([^`]+)`[ \t]*$")
_MAKE_RULE_RE = re.compile(r"^([^\t#][^:]*):(.*)$")
_MAKE_ASSIGN_RE = re.compile(r"^[^:]*:+=")
_MAKE_CMD_RE = re.compile(
    r"(?:^|[\s;(&|])make[ \t]+[\"']?([A-Za-z0-9_.][A-Za-z0-9_.-]*)"
)
_REPO_PATH_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_./$-])((?:\.\.?/)?"
    r"(?:docs|include|lib|native|scripts|tests|tools|toolchain|src|internal|benchmarks)"
    r"/[A-Za-z0-9_./+-]+)"
)
_MD_LINK_RE = re.compile(r"\]\(([^)\s]+)\)")
_SCRIPT_IN_RECIPE_RE = re.compile(r"\b(scripts/[A-Za-z0-9_./+-]+\.(?:sh|py))\b")
_IDENT_CHAR_RE = re.compile(r"[A-Za-z0-9_?!-]")


def parse_makefile_targets(makefile_path: Path) -> dict[str, list[str]]:
    if not makefile_path.is_file():
        raise Doc5CheckError(f"missing Makefile: {makefile_path}")
    targets: dict[str, list[str]] = {}
    current_targets: list[str] = []
    for raw_line in makefile_path.read_text(encoding="utf-8").splitlines():
        if raw_line.startswith("\t"):
            for name in current_targets:
                targets.setdefault(name, []).append(raw_line.lstrip("\t"))
            continue
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if _MAKE_ASSIGN_RE.match(raw_line):
            current_targets = []
            continue
        match = _MAKE_RULE_RE.match(raw_line)
        if match:
            names = [n for n in match.group(1).split() if n and n != ".PHONY"]
            current_targets = names
            for name in names:
                targets.setdefault(name, [])
        else:
            current_targets = []
    return targets


def strip_c_comments_and_strings(text: str) -> str:
    """Strip /* ... */, // ..., "...", and '...' from C/C++ header source."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "*":
            out.append(" ")
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_preprocessor_lines(code: str) -> str:
    out_lines: list[str] = []
    skip_continuation = False
    for line in code.splitlines():
        if skip_continuation:
            skip_continuation = line.rstrip().endswith("\\")
            continue
        if line.lstrip().startswith("#"):
            skip_continuation = line.rstrip().endswith("\\")
            continue
        out_lines.append(line)
    return "\n".join(out_lines)


def _remove_extern_c_wrappers(code: str) -> str:
    """Unwrap top-level `extern { ... }` blocks left after stripping \"C\"."""
    result: list[str] = []
    i = 0
    n = len(code)
    brace_depth = 0
    extern_brace_depths: list[int] = []
    while i < n:
        if brace_depth == 0 or (extern_brace_depths and brace_depth == extern_brace_depths[-1]):
            m = re.match(r"\bextern\s*\{", code[i:])
            if m:
                brace_depth += 1
                extern_brace_depths.append(brace_depth)
                i += m.end()
                continue
        ch = code[i]
        if ch == "{":
            brace_depth += 1
            result.append(ch)
        elif ch == "}":
            if extern_brace_depths and brace_depth == extern_brace_depths[-1]:
                extern_brace_depths.pop()
                brace_depth -= 1
                i += 1
                continue
            brace_depth = max(0, brace_depth - 1)
            result.append(ch)
        else:
            result.append(ch)
        i += 1
    return "".join(result)


def _split_top_level_declarations(code: str) -> list[str]:
    decls: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    paren_depth = 0
    for ch in code:
        if ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            buf.append(ch)
        elif ch == "(":
            paren_depth += 1
            buf.append(ch)
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
            buf.append(ch)
        elif ch == ";" and brace_depth == 0 and paren_depth == 0:
            stmt = "".join(buf).strip()
            if stmt:
                decls.append(stmt)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        decls.append(tail)
    return decls


def _extract_brace_body(stmt: str) -> tuple[str, str, str] | None:
    start = stmt.find("{")
    if start < 0:
        return None
    depth = 0
    for idx in range(start, len(stmt)):
        if stmt[idx] == "{":
            depth += 1
        elif stmt[idx] == "}":
            depth -= 1
            if depth == 0:
                return stmt[:start], stmt[start + 1 : idx], stmt[idx + 1 :]
    return None


def _extract_enum_constants(body: str) -> set[str]:
    names: set[str] = set()
    for part in body.split(","):
        item = part.strip()
        if not item:
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\b", item)
        if m:
            names.add(m.group(1))
    return names


def extract_c_header_declarations(header_text: str) -> set[str]:
    """Extract top-level declared symbols (macros, types, enums, functions) from a C header."""
    stripped = strip_c_comments_and_strings(header_text)
    declared: set[str] = set()

    for m in re.finditer(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\b", stripped, re.M):
        declared.add(m.group(1))

    code = _remove_extern_c_wrappers(_strip_preprocessor_lines(stripped))
    for stmt in _split_top_level_declarations(code):
        compact = " ".join(stmt.split())
        if not compact:
            continue
        if re.match(r"^(?:_Static_assert|static_assert|ET_[A-Z0-9_]*STATIC_ASSERT)\s*\(", compact):
            continue

        # Typedef declarations (struct/union/enum, function pointer, or simple alias).
        if re.match(r"^typedef\b", compact):
            fn_ptr = re.search(r"\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\(", compact)
            if fn_ptr:
                declared.add(fn_ptr.group(1))
            braced = _extract_brace_body(compact)
            if braced is not None:
                before, body, after = braced
                tag_m = re.search(r"\b(?:struct|union|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\b", before)
                if tag_m:
                    declared.add(tag_m.group(1))
                if re.search(r"\benum\b", before):
                    declared.update(_extract_enum_constants(body))
                alias_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*$", after)
                if alias_m:
                    declared.add(alias_m.group(1))
            else:
                tag_m = re.search(r"\b(?:struct|union|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\b", compact)
                if tag_m:
                    declared.add(tag_m.group(1))
                if not fn_ptr:
                    alias_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*$", compact)
                    if alias_m:
                        declared.add(alias_m.group(1))
            continue

        # Standalone enum / struct / union declarations.
        if re.match(r"^(?:enum|struct|union)\b", compact):
            braced = _extract_brace_body(compact)
            if braced is not None:
                before, body, _ = braced
                tag_m = re.search(r"\b(?:struct|union|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\b", before)
                if tag_m:
                    declared.add(tag_m.group(1))
                if re.match(r"^enum\b", before):
                    declared.update(_extract_enum_constants(body))
            else:
                tag_m = re.search(r"\b(?:struct|union|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\b", compact)
                if tag_m:
                    declared.add(tag_m.group(1))
            continue

        # Function prototype or inline function declaration.
        # Find the first '(' at brace depth 0 and take the identifier immediately before it.
        brace_split = _extract_brace_body(compact)
        sig = brace_split[0].strip() if brace_split is not None else compact
        paren_idx = sig.find("(")
        if paren_idx > 0:
            prefix = sig[:paren_idx].rstrip()
            name_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", prefix)
            if name_m:
                declared.add(name_m.group(1))
            continue

        # Extern variable declaration.
        if re.match(r"^extern\b", compact):
            var_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*$", compact)
            if var_m:
                declared.add(var_m.group(1))

    return declared


def strip_eshkol_comments(text: str) -> str:
    """Strip `;` line comments outside double-quoted strings in Eshkol source."""
    out: list[str] = []
    in_string = False
    escaped = False
    for line in text.splitlines(keepends=True):
        i = 0
        while i < len(line):
            ch = line[i]
            if in_string:
                out.append(ch)
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                i += 1
                continue
            if ch == '"':
                in_string = True
                out.append(ch)
                i += 1
                continue
            if ch == ";":
                if line.endswith("\n"):
                    out.append("\n")
                break
            out.append(ch)
            i += 1
    return "".join(out)


def _has_bounded_token(text: str, symbol: str) -> bool:
    for line in text.splitlines():
        start = 0
        while True:
            pos = line.find(symbol, start)
            if pos < 0:
                break
            before = line[pos - 1] if pos > 0 else ""
            after_idx = pos + len(symbol)
            after = line[after_idx] if after_idx < len(line) else ""
            if (not before or not _IDENT_CHAR_RE.match(before)) and (
                not after or not _IDENT_CHAR_RE.match(after)
            ):
                return True
            start = pos + 1
    return False


def _verify_python_symbol(source_path: Path, symbol: str) -> None:
    text = source_path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(source_path))
    if symbol.isidentifier():
        defined: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        defined.add(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined.add(node.target.id)
        if symbol not in defined:
            raise Doc5CheckError(
                f"DOC5 missing Python declaration '{symbol}' in {source_path}"
            )
        return

    string_literals = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    if symbol not in string_literals:
        raise Doc5CheckError(
            f"DOC5 missing Python CLI token/flag '{symbol}' in {source_path}"
        )


def verify_symbol_in_source(root: Path, source_rel: str, symbol: str) -> None:
    source_path = root / source_rel
    if not source_path.is_file():
        raise Doc5CheckError(f"DOC5 missing source: {source_rel}")
    suffix = source_path.suffix
    if suffix == ".h":
        declared = extract_c_header_declarations(source_path.read_text(encoding="utf-8"))
        if symbol not in declared:
            raise Doc5CheckError(
                f"DOC5 missing C header declaration '{symbol}' in {source_rel}"
            )
        return
    if suffix == ".py":
        _verify_python_symbol(source_path, symbol)
        return
    text = source_path.read_text(encoding="utf-8")
    if suffix == ".esk":
        text = strip_eshkol_comments(text)
    if not _has_bounded_token(text, symbol):
        raise Doc5CheckError(f"DOC5 missing reference '{symbol}' in {source_rel}")


def parse_api_reference(root: Path) -> list[ApiRow]:
    api_path = root / DOC5_API_REFERENCE
    if not api_path.is_file():
        raise Doc5CheckError(f"missing {DOC5_API_REFERENCE}")

    rows: list[ApiRow] = []
    section = ""
    for line_no, raw_line in enumerate(api_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw_line.strip()
        if stripped.startswith("## "):
            section = stripped[3:].strip()
            continue
        if not stripped.startswith("|"):
            continue
        if not stripped.endswith("|"):
            raise Doc5CheckError(
                f"DOC5 API reference:{line_no}: malformed table row: {raw_line}"
            )
        cells = stripped.split("|")[1:-1]
        if len(cells) != 5:
            raise Doc5CheckError(
                f"DOC5 API reference:{line_no}: expected 5 columns, got {len(cells)}: {raw_line}"
            )
        component_cell, source_cell, sym_cell, gate_cell, scope_cell = cells
        if (component_cell.strip(), source_cell.strip()) in (
            ("Component", "Source"),
            ("---", "---"),
        ):
            continue

        src_match = _SOURCE_SPAN_RE.match(source_cell)
        if not src_match:
            raise Doc5CheckError(
                f"DOC5 API reference:{line_no}: malformed source cell: {raw_line}"
            )
        source_rel = src_match.group(1)

        symbols: list[str] = []
        if sym_cell.strip() != "—":
            matches = list(_SPAN_RE.finditer(sym_cell))
            if not matches:
                raise Doc5CheckError(
                    f"DOC5 API reference:{line_no}: malformed symbol cell: {raw_line}"
                )
            remainder = _SPAN_RE.sub("", sym_cell)
            if remainder.replace(",", "").strip():
                raise Doc5CheckError(
                    f"DOC5 API reference:{line_no}: malformed symbol cell: {raw_line}"
                )
            symbols = [m.group(1) for m in matches]

        gate_matches = list(_SPAN_RE.finditer(gate_cell))
        gate_remainder = _SPAN_RE.sub("", gate_cell)
        if not gate_matches or gate_remainder.replace(",", "").strip():
            raise Doc5CheckError(
                f"DOC5 API reference:{line_no}: malformed gate cell: {raw_line}"
            )
        gates = [m.group(1) for m in gate_matches]

        rows.append(
            ApiRow(
                line_no=line_no,
                section=section,
                component=component_cell.strip(),
                source=source_rel,
                symbols=tuple(symbols),
                gates=tuple(gates),
                scope=scope_cell.strip(),
            )
        )

    if not rows:
        raise Doc5CheckError("DOC5 API table is empty")
    return rows


def check_api_reference(root: Path, makefile_targets: dict[str, list[str]]) -> list[ApiRow]:
    rows = parse_api_reference(root)

    for row in rows:
        source_path = root / row.source
        if not source_path.is_file():
            raise Doc5CheckError(f"DOC5 missing source: {row.source}")
        for sym in row.symbols:
            verify_symbol_in_source(root, row.source, sym)
        for gate in row.gates:
            if gate.startswith("make "):
                target = gate[len("make ") :]
                if target not in makefile_targets:
                    raise Doc5CheckError(
                        f"DOC5 API reference:{row.line_no}: missing Makefile target: {target}"
                    )
                for recipe_line in makefile_targets[target]:
                    for script_m in _SCRIPT_IN_RECIPE_RE.finditer(recipe_line):
                        script_rel = script_m.group(1)
                        if not (root / script_rel).is_file():
                            raise Doc5CheckError(
                                f"DOC5 API reference:{row.line_no}: Makefile target '{target}' "
                                f"references missing script: {script_rel}"
                            )
            elif gate.startswith("bash scripts/"):
                script_rel = gate[len("bash ") :]
                if not (root / script_rel).is_file():
                    raise Doc5CheckError(f"DOC5 missing script: {script_rel}")
            else:
                raise Doc5CheckError(f"DOC5 unrecognized gate: {gate}")

    observed_pairs = {(r.component, r.source) for r in rows}
    missing_baseline = [pair for pair in BASELINE_43_ROWS if pair not in observed_pairs]
    if missing_baseline:
        raise Doc5CheckError(f"DOC5 missing baseline API rows: {missing_baseline}")

    wave4_5_rows = [r for r in rows if r.section.startswith(WAVE4_5_SECTION_PREFIX)]
    wave4_5_pairs = {(r.component, r.source) for r in wave4_5_rows}
    missing_wave4_5 = [pair for pair in REQUIRED_WAVE4_5_ROWS if pair not in wave4_5_pairs]
    if missing_wave4_5:
        raise Doc5CheckError(
            f"DOC5 missing required Wave 4-5 opt-in rows under '{WAVE4_5_SECTION_PREFIX}*': "
            f"{missing_wave4_5}"
        )

    for row in wave4_5_rows:
        if "opt-in" not in row.scope.lower():
            raise Doc5CheckError(
                f"DOC5 API reference:{row.line_no}: Wave 4-5 row must mark opt-in boundary in Scope"
            )

    return rows


def check_doc_references(
    root: Path, doc_rel: str, makefile_targets: dict[str, list[str]]
) -> set[str]:
    doc_path = root / doc_rel
    if not doc_path.is_file():
        raise Doc5CheckError(f"missing doc: {doc_rel}")

    doc_dir = doc_path.parent
    linked_md_names: set[str] = set()
    fence = ""
    for line_no, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), 1):
        fence_m = re.match(r"^[ \t]*(```+|~~~+)", line)
        if fence_m:
            marker = fence_m.group(1)[0]
            fence = "" if fence == marker else (marker if not fence else fence)
            continue

        if fence:
            code_segments = [line]
        else:
            spans = re.split(r"`+", line)
            code_segments = [spans[i] for i in range(1, len(spans) - 1, 2)]

        for seg in code_segments:
            for make_m in _MAKE_CMD_RE.finditer(seg):
                target = make_m.group(1)
                if target not in makefile_targets:
                    raise Doc5CheckError(
                        f"{doc_rel}:{line_no}: missing Makefile target: {target}"
                    )

        for path_m in _REPO_PATH_RE.finditer(line):
            raw_path = path_m.group(1)
            rel_path = re.sub(r"^\.\.?/", "", raw_path).rstrip(".")
            if not (root / rel_path).exists():
                raise Doc5CheckError(f"{doc_rel}:{line_no}: missing path: {rel_path}")

        if not fence:
            for link_m in _MD_LINK_RE.finditer(line):
                target = link_m.group(1)
                if target.startswith(("http://", "https://", "#")):
                    continue
                target_no_anchor = target.split("#", 1)[0]
                if not target_no_anchor:
                    continue
                normalized = Path(os.path.normpath(str(doc_dir / target_no_anchor)))
                root_norm = Path(os.path.normpath(str(root)))
                try:
                    normalized.relative_to(root_norm)
                except ValueError as exc:
                    raise Doc5CheckError(
                        f"{doc_rel}:{line_no}: link escapes repository root: {target}"
                    ) from exc
                if not normalized.exists():
                    raise Doc5CheckError(
                        f"{doc_rel}:{line_no}: broken markdown link: {target}"
                    )
                if target_no_anchor.endswith(".md"):
                    linked_md_names.add(Path(target_no_anchor).name)

    return linked_md_names


def check_all(root: Path) -> dict[str, object]:
    makefile_targets = parse_makefile_targets(root / "Makefile")
    rows = check_api_reference(root, makefile_targets)
    links_by_doc: dict[str, set[str]] = {}
    for doc_rel in ALL_DOC5_DOCS:
        links_by_doc[doc_rel] = check_doc_references(root, doc_rel, makefile_targets)
        missing_links = [
            name for name in WAVE4_5_CONTRACT_DOCS if name not in links_by_doc[doc_rel]
        ]
        if missing_links:
            raise Doc5CheckError(
                f"{doc_rel}: missing cross-reference(s) to verified Wave 4-5 docs: "
                f"{missing_links}"
            )

    c_header_rows = [r for r in rows if r.source.endswith(".h")]
    wave4_5_rows = [r for r in rows if r.section.startswith(WAVE4_5_SECTION_PREFIX)]
    return {
        "total_rows": len(rows),
        "baseline_rows": len(BASELINE_43_ROWS),
        "wave4_5_rows": len(wave4_5_rows),
        "c_header_rows": len(c_header_rows),
        "docs_checked": ALL_DOC5_DOCS,
    }
