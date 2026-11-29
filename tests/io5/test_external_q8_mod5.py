"""Qualify external untagged Q8_0 GGUF v3 import and live MOD5-C F32 scoring."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
for rel in ("tools/io5", "tests/io5", "tests/c1", "tests/eval5"):
    path_str = str(ROOT / rel)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import gguf_interop as gg  # noqa: E402
import mod5_reference_oracle as oracle  # noqa: E402
import quantized_interchange as qi  # noqa: E402
import safetensors_interop as safe  # noqa: E402
from gguf_wire_fixture import unpack_quant_gguf  # noqa: E402
from test_checkpoint_format import build_container, parse_golden  # noqa: E402
from test_quantized_interchange import build_raw_gguf, deterministic_f32_bytes  # noqa: E402

TOOL = ROOT / "tools/io5/quantized_interchange.py"
PROFILE = "eshkol-mod5-v1"
PROVIDER = "i2-dense-cpu-f32-v1"
BRIDGE_ENV = "IO5_EXTERNAL_Q8_MOD5_BRIDGE"
SHARD = "shard-0000000000000000.ets"
CORPUS = (1, 4, 1, 5, 9, 2, 6, 5, 3)

MOD5_C_ROWS = (
    ("blocks.0.attention.key.weight", "blk.0.attn_k.weight", (8, 16)),
    ("blocks.0.attention.output.weight", "blk.0.attn_output.weight", (16, 16)),
    ("blocks.0.attention.query.weight", "blk.0.attn_q.weight", (16, 16)),
    ("blocks.0.attention.value.weight", "blk.0.attn_v.weight", (8, 16)),
    ("blocks.0.ffn.down.weight", "blk.0.ffn_down.weight", (16, 32)),
    ("blocks.0.ffn.gate.weight", "blk.0.ffn_gate.weight", (32, 16)),
    ("blocks.0.ffn.up.weight", "blk.0.ffn_up.weight", (32, 16)),
    ("blocks.0.norm1.weight", "blk.0.attn_norm.weight", (16,)),
    ("blocks.0.norm2.weight", "blk.0.ffn_norm.weight", (16,)),
    ("head.weight", "output.weight", (16, 16)),
    ("norm_final.weight", "output_norm.weight", (16,)),
    ("token_embedding.weight", "token_embd.weight", (16, 16)),
)
HEAD_INDEX = 9
EMBED_INDEX = 11
FFN_DOWN_INDEX = 4
EVAL_RE = re.compile(
    r"EVAL loss=(\S+) loss_f64=(0x[0-9a-f]+(?:\.[0-9a-f]+)?p[+-]\d+) "
    r"logits_f32_sha256=([0-9a-f]{64})"
)


def independent_encode_q8_0(raw_f32: bytes) -> bytes:
    """Independent pure-Python GGML Q8_0 encoder (34 bytes per 32 elements)."""
    if len(raw_f32) == 0 or len(raw_f32) % (32 * 4) != 0:
        raise ValueError("Q8_0 requires positive multiple-of-32 F32 element count")
    blocks = bytearray()
    for block in struct.iter_unpack("<32f", raw_f32):
        amax = max(abs(x) for x in block)
        if amax == 0.0:
            blocks += struct.pack("<H32b", 0, *([0] * 32))
        else:
            d_bytes = struct.pack("<e", amax / 127.0)
            d_val = struct.unpack("<e", d_bytes)[0]
            quants = [max(-127, min(127, round(x / d_val))) for x in block]
            blocks += d_bytes + struct.pack("<32b", *quants)
    return bytes(blocks)


def independent_widen_q8_0(raw_q8: bytes) -> bytes:
    """Independent pure-Python GGML Q8_0 widening oracle (d * int8 -> F32)."""
    if len(raw_q8) == 0 or len(raw_q8) % 34 != 0:
        raise ValueError("invalid Q8_0 byte length")
    out = bytearray()
    for scale, *quants in struct.iter_unpack("<e32b", raw_q8):
        if not math.isfinite(scale):
            raise ValueError("non-finite Q8_0 scale")
        out += struct.pack("<32f", *(scale * q for q in quants))
    return bytes(out)


def independent_narrow_f16(raw_f32: bytes) -> tuple[bytes, bytes]:
    count = len(raw_f32) // 4
    wire = struct.pack(f"<{count}e", *struct.unpack(f"<{count}f", raw_f32))
    widened = struct.pack(f"<{count}f", *struct.unpack(f"<{count}e", wire))
    return wire, widened


def synthetic_mod5_c_weights(*, tied: bool, seed: int = 41) -> list[bytes]:
    """Deterministic non-dyadic finite F32 tensors for the MOD5-C roster."""
    tensors = []
    for idx, (_, _, shape) in enumerate(MOD5_C_ROWS):
        count = safe.elements(shape)
        scale = 0.75 if len(shape) == 1 else 0.5
        tensors.append(deterministic_f32_bytes(count, seed + idx, scale=scale))
    if tied:
        tensors[EMBED_INDEX] = tensors[HEAD_INDEX]
    return tensors


def build_c1_from_mod5_weights(tensors: list[bytes], *, tied: bool) -> bytes:
    records = tuple(
        (tuple(path.encode("utf-8").split(b".")), 1, 3, shape, data)
        for (path, _, shape), data in zip(MOD5_C_ROWS, tensors, strict=True)
    )
    aliases = ((HEAD_INDEX, EMBED_INDEX),) if tied else ()
    raw = build_container(records, aliases, PROVIDER.encode("utf-8"))
    parse_golden(raw, expected_provider=PROVIDER.encode("utf-8"))
    return raw


def build_external_q8_mod5_fixture(
    source_tensors: list[bytes],
    *,
    tied: bool,
    fallback: str = "F32",
    rows_spec=MOD5_C_ROWS,
    extra_metadata: list[tuple[str, int, str | int]] | None = None,
    q8_override_index: int | None = None,
    q8_override_bytes: bytes | None = None,
) -> tuple[bytes, bytes, float, list[tuple[str, tuple[int, ...], int, int, bytes]]]:
    """Build untagged external GGUF v3 Q8_0 fixture and independent widened C1 oracle."""
    descriptors: list[tuple[str, tuple[int, ...], int, int, bytes]] = []
    records = []
    offset = 0
    max_weight_delta = 0.0
    for idx, ((path, gguf_name, shape), src_f32) in enumerate(
        zip(rows_spec, source_tensors, strict=True)
    ):
        if len(shape) == 2 and shape[-1] % 32 == 0:
            ggml_type = qi.GGUF_TYPE_Q8_0
            wire = (
                q8_override_bytes
                if (q8_override_index == idx and q8_override_bytes is not None)
                else independent_encode_q8_0(src_f32)
            )
            widened = independent_widen_q8_0(wire)
        elif fallback == "F16":
            ggml_type = qi.GGUF_TYPE_F16
            wire, widened = independent_narrow_f16(src_f32)
        elif fallback == "F32":
            ggml_type = qi.GGUF_TYPE_F32
            wire = src_f32
            widened = src_f32
        else:
            raise ValueError(f"unsupported fallback: {fallback}")

        descriptors.append((gguf_name, shape[::-1], ggml_type, offset, wire))
        offset += len(wire) + (-len(wire) % 32)
        records.append((tuple(path.encode("utf-8").split(b".")), 1, 3, shape, widened))
        delta = max(
            abs(a - b)
            for (a,), (b,) in zip(
                struct.iter_unpack("<f", src_f32),
                struct.iter_unpack("<f", widened),
                strict=True,
            )
        )
        max_weight_delta = max(max_weight_delta, delta)

    metadata: list[tuple[str, int, str | int]] = [
        ("general.architecture", gg.STRING, "llama"),
        ("general.alignment", gg.UINT32, 32),
        ("general.file_type", gg.UINT32, qi.GGUF_FTYPE_MOSTLY_Q8_0),
        ("general.quantization_version", gg.UINT32, qi.GGUF_QUANTIZATION_VERSION),
    ]
    if extra_metadata:
        metadata.extend(extra_metadata)
    wire_bytes = build_raw_gguf(metadata, descriptors)
    aliases = ((HEAD_INDEX, EMBED_INDEX),) if tied else ()
    expected_c1 = build_container(tuple(records), aliases, PROVIDER.encode("utf-8"))
    parse_golden(expected_c1, expected_provider=PROVIDER.encode("utf-8"))
    return wire_bytes, expected_c1, max_weight_delta, descriptors


def rebuild_gguf_from_descriptors(
    metadata: list[tuple[str, int, str | int]],
    entries: list[tuple[str, tuple[int, ...], int, bytes]],
    *,
    prefix_pad: bytes | None = None,
    tensor_pads: list[bytes] | None = None,
    trailing: bytes = b"",
) -> bytes:
    descriptors = []
    offset = 0
    for name, dims, ggml_type, payload in entries:
        descriptors.append((name, dims, ggml_type, offset, payload))
        offset += len(payload) + (-len(payload) % 32)
    return build_raw_gguf(
        metadata,
        descriptors,
        prefix_pad=prefix_pad,
        tensor_pads=tensor_pads,
        trailing=trailing,
    )


def _require_native_codec() -> Path:
    lib_env = os.environ.get("ESHKOL_IO5_QUANT_LIB")
    lib_path = Path(lib_env) if lib_env else qi.default_native_lib_path()
    if not lib_path.is_file():
        if os.environ.get("IO5_QUANT_REQUIRED") == "1" or lib_env or __name__ == "__main__":
            raise RuntimeError(
                f"native IO5 quant codec missing: {lib_path}; build with scripts/build-io5-quant.sh"
            )
        raise unittest.SkipTest("requires scripts/build-io5-quant.sh (native IO5 quant codec not built)")
    return lib_path


class _CliMixin:
    directory: Path

    def run_cmd(self, *args, status: int = 0, cwd: Path | None = None) -> subprocess.CompletedProcess:
        result = subprocess.run(
            list(map(str, args)),
            cwd=self.directory if cwd is None else cwd,
            text=True,
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(
            result.returncode,
            status,
            f"command={args}\nstdout={result.stdout}\nstderr={result.stderr}",
        )
        if status == 0:
            self.assertEqual(result.stderr, "")
        return result

    def quant_cli(self, *args, status: int = 0) -> subprocess.CompletedProcess:
        return self.run_cmd(sys.executable, TOOL, *args, status=status)

    def assert_import_rejected(
        self,
        wire: Path,
        destination: Path,
        diagnostic: str,
        *flags: str,
        sentinel: bytes = b"pre-existing-destination-sentinel",
    ) -> None:
        if destination.exists():
            destination.unlink()
        res = self.quant_cli("gguf-to-c1", wire, destination, *flags, status=2)
        self.assertIn(diagnostic, res.stderr)
        self.assertFalse(destination.exists())
        self.assertEqual(list(destination.parent.glob(".io5-*")), [])

        destination.write_bytes(sentinel)
        res_ow = self.quant_cli("gguf-to-c1", wire, destination, *flags, "--overwrite", status=2)
        self.assertIn(diagnostic, res_ow.stderr)
        self.assertEqual(destination.read_bytes(), sentinel)
        self.assertEqual(list(destination.parent.glob(".io5-*")), [])
        destination.unlink()


class ExternalQ8Mod5ContractTests(_CliMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_native_codec()

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def test_deterministic_external_q8_mod5_oracle_parity(self) -> None:
        cases = (
            ("untied-f32", False, "F32", 0.004),
            ("tied-f32", True, "F32", 0.004),
            ("tied-f16", True, "F16", 0.004),
        )
        for label, tied, fallback, weight_bound in cases:
            with self.subTest(case=label):
                source_tensors = synthetic_mod5_c_weights(tied=tied)
                wire_bytes, expected_c1, weight_delta, _ = build_external_q8_mod5_fixture(
                    source_tensors, tied=tied, fallback=fallback
                )
                meta, rows, prefix_end, data_start = unpack_quant_gguf(wire_bytes)
                self.assertEqual(meta["general.architecture"], (gg.STRING, "llama"))
                self.assertEqual(meta["general.file_type"], (gg.UINT32, 7))
                self.assertEqual(meta["general.quantization_version"], (gg.UINT32, 2))
                self.assertFalse(any(k.startswith("eshkol.io5.") for k in meta))
                self.assertEqual(data_start % 32, 0)
                self.assertEqual(wire_bytes[prefix_end:data_start], bytes(data_start - prefix_end))
                self.assertEqual(rows[FFN_DOWN_INDEX][0], "blk.0.ffn_down.weight")
                self.assertEqual(rows[FFN_DOWN_INDEX][1], (32, 16))
                self.assertEqual(rows[FFN_DOWN_INDEX][2], qi.GGUF_TYPE_Q8_0)
                self.assertEqual(len(rows[FFN_DOWN_INDEX][4]), 544)

                wire = self.directory / f"{label}.gguf"
                restored_a = self.directory / f"{label}-a.etcp"
                restored_b = self.directory / f"{label}-b.etcp"
                wire.write_bytes(wire_bytes)

                flags = [
                    "--external",
                    "--profile", PROFILE,
                    "--scheme", "gguf",
                    "--provider", PROVIDER,
                ]
                if tied:
                    flags.append("--tie-head-to-embedding")

                self.quant_cli("gguf-to-c1", wire, restored_a, *flags)
                self.quant_cli("gguf-to-c1", wire, restored_b, *flags)
                actual_bytes = restored_a.read_bytes()
                self.assertEqual(actual_bytes, restored_b.read_bytes())
                self.assertEqual(actual_bytes, expected_c1)

                state = safe.decode_c1(actual_bytes)
                self.assertEqual(state.provider, PROVIDER)
                self.assertEqual(state.aliases, ((HEAD_INDEX, EMBED_INDEX),) if tied else ())
                self.assertGreater(weight_delta, 0.0)
                self.assertLessEqual(weight_delta, weight_bound)

        # Also verify explicit int8=-128 and zero-scale Q8_0 blocks match widening oracle bit-for-bit.
        source_tensors = synthetic_mod5_c_weights(tied=False, seed=99)
        custom_q8 = bytearray(independent_encode_q8_0(source_tensors[FFN_DOWN_INDEX]))
        # Block 0: d=0.25 (0x3400) with q=-128..+127 edge values.
        edge_quants = [-128, -127, -1, 0, 1, 127] + [(-128 + i * 7) for i in range(26)]
        custom_q8[0:34] = struct.pack("<H32b", 0x3400, *edge_quants)
        # Block 1: zero scale (0x0000) with zero quants.
        custom_q8[34:68] = struct.pack("<H32b", 0x0000, *([0] * 32))
        wire_bytes, expected_c1, _, _ = build_external_q8_mod5_fixture(
            source_tensors,
            tied=False,
            fallback="F32",
            q8_override_index=FFN_DOWN_INDEX,
            q8_override_bytes=bytes(custom_q8),
        )
        wire = self.directory / "edge-q8.gguf"
        restored = self.directory / "edge-q8.etcp"
        wire.write_bytes(wire_bytes)
        self.quant_cli(
            "gguf-to-c1", wire, restored,
            "--external", "--profile", PROFILE, "--scheme", "gguf", "--provider", PROVIDER,
        )
        self.assertEqual(restored.read_bytes(), expected_c1)

    def test_pre_publication_rejections_flags_dims_corruption_and_tie(self) -> None:
        source_tensors = synthetic_mod5_c_weights(tied=True)
        wire_bytes, _, _, descriptors = build_external_q8_mod5_fixture(
            source_tensors, tied=True, fallback="F32"
        )
        wire = self.directory / "valid-tied.gguf"
        wire.write_bytes(wire_bytes)
        dest = self.directory / "rejected.etcp"

        base_meta: list[tuple[str, int, str | int]] = [
            ("general.architecture", gg.STRING, "llama"),
            ("general.alignment", gg.UINT32, 32),
            ("general.file_type", gg.UINT32, qi.GGUF_FTYPE_MOSTLY_Q8_0),
            ("general.quantization_version", gg.UINT32, qi.GGUF_QUANTIZATION_VERSION),
        ]
        valid_flags = (
            "--external", "--profile", PROFILE, "--scheme", "gguf",
            "--provider", PROVIDER, "--tie-head-to-embedding",
        )

        # 1. Missing required external flags and invalid flag combinations.
        self.assert_import_rejected(
            wire, dest, "unsupported quantized profile",
            "--external", "--scheme", "gguf", "--provider", PROVIDER,
        )
        self.assert_import_rejected(
            wire, dest, "explicit supported profile and scheme required",
            "--external", "--profile", PROFILE, "--provider", PROVIDER,
        )
        self.assert_import_rejected(
            wire, dest, "explicit external provider",
            "--external", "--profile", PROFILE, "--scheme", "gguf",
        )
        self.assert_import_rejected(
            wire, dest, "explicit external provider",
            "--external", "--profile", PROFILE, "--scheme", "gguf", "--provider", "",
        )
        self.assert_import_rejected(
            wire, dest, "cannot combine --external with --plain-provider",
            *valid_flags, "--plain-provider", PROVIDER,
        )

        # 2. Tagged IO5 metadata cannot be imported with --external.
        tagged_wire = self.directory / "tagged-io5.gguf"
        tagged_wire.write_bytes(build_raw_gguf(
            base_meta + [(qi.QUANT_VERSION_KEY, gg.STRING, "1.0")],
            descriptors,
        ))
        self.assert_import_rejected(
            tagged_wire, dest, "external/plain import cannot override IO5 metadata",
            *valid_flags,
        )

        # 3. Non-32-divisible innermost dimensions (ne[0]) declared as Q8_0.
        for label, bad_idx, bad_blocks in (
            ("attn_q_16x16", 2, 8),      # prod=256 % 32 == 0, ne[0]=16 != 0 (mod 32)
            ("ffn_gate_32x16", 5, 16),   # prod=512 % 32 == 0, ne[0]=16 != 0 (mod 32)
            ("norm1_1d_16", 7, 1),       # 1D ne[0]=16 != 0 (mod 32)
        ):
            with self.subTest(bad_dim=label):
                bad_entries = []
                for idx, (name, dims, gtype, _, data) in enumerate(descriptors):
                    if idx == bad_idx:
                        gtype = qi.GGUF_TYPE_Q8_0
                        data = struct.pack("<H32b", 0x3C00, *([1] * 32)) * bad_blocks
                    bad_entries.append((name, dims, gtype, data))
                bad_wire = self.directory / f"bad-dim-{label}.gguf"
                bad_wire.write_bytes(rebuild_gguf_from_descriptors(base_meta, bad_entries))
                self.assert_import_rejected(bad_wire, dest, "divisible by 32", *valid_flags)

        # 4. Corrupt Q8_0 block scales (NaN / Inf) and truncated Q8_0 payloads.
        for bad_scale in (0x7C00, 0xFC00, 0x7E00, 0x7C01):
            with self.subTest(bad_scale=hex(bad_scale)):
                bad_entries = []
                for idx, (name, dims, gtype, _, data) in enumerate(descriptors):
                    if idx == FFN_DOWN_INDEX:
                        data = struct.pack("<H", bad_scale) + data[2:]
                    bad_entries.append((name, dims, gtype, data))
                bad_wire = self.directory / f"bad-scale-{bad_scale:04x}.gguf"
                bad_wire.write_bytes(rebuild_gguf_from_descriptors(base_meta, bad_entries))
                self.assert_import_rejected(bad_wire, dest, "non-finite", *valid_flags)

        for cut in (1, 17, 33):
            with self.subTest(truncated=cut):
                trunc_wire = self.directory / f"truncated-{cut}.gguf"
                trunc_wire.write_bytes(wire_bytes[:-cut])
                self.assert_import_rejected(trunc_wire, dest, "GGUF", *valid_flags)

        # 5. Nonzero prefix padding, nonzero Q8_0 tensor padding, trailing bytes, bad alignment.
        _, _, prefix_end, data_start = unpack_quant_gguf(wire_bytes)
        if data_start == prefix_end:
            pad_meta = base_meta + [("general.name", gg.STRING, "pad")]
            padded_wire = build_raw_gguf(pad_meta, descriptors)
            _, _, prefix_end, data_start = unpack_quant_gguf(padded_wire)
            self.assertGreater(data_start, prefix_end)
        else:
            padded_wire = wire_bytes
        bad_prefix_wire = self.directory / "bad-prefix-pad.gguf"
        bad_prefix_wire.write_bytes(
            padded_wire[:prefix_end] + b"\x01" + padded_wire[prefix_end + 1:]
        )
        self.assert_import_rejected(
            bad_prefix_wire, dest, "GGUF nonzero prefix padding", *valid_flags
        )

        # Valid MOD5-profile [17, 32] Q8_0 tensor has 17*34 = 578 payload bytes -> 30 pad bytes.
        padded_rows = list(MOD5_C_ROWS)
        padded_rows[FFN_DOWN_INDEX] = ("blocks.0.ffn.down.weight", "blk.0.ffn_down.weight", (17, 32))
        padded_tensors = list(source_tensors)
        padded_tensors[FFN_DOWN_INDEX] = deterministic_f32_bytes(17 * 32, 777, scale=0.5)
        _, _, _, pad_descs = build_external_q8_mod5_fixture(
            padded_tensors, tied=True, fallback="F32", rows_spec=tuple(padded_rows)
        )
        tensor_pads = [bytes((-len(d[4])) % 32) for d in pad_descs]
        self.assertEqual(len(tensor_pads[FFN_DOWN_INDEX]), 30)
        tensor_pads[FFN_DOWN_INDEX] = b"\x01" + tensor_pads[FFN_DOWN_INDEX][1:]
        bad_tpad_wire = self.directory / "bad-tensor-pad.gguf"
        bad_tpad_wire.write_bytes(build_raw_gguf(base_meta, pad_descs, tensor_pads=tensor_pads))
        self.assert_import_rejected(
            bad_tpad_wire, dest, "GGUF nonzero tensor padding", *valid_flags
        )

        trailing_wire = self.directory / "trailing.gguf"
        trailing_wire.write_bytes(wire_bytes + b"\x00")
        self.assert_import_rejected(trailing_wire, dest, "GGUF exact EOF", *valid_flags)

        bad_align_meta = [
            ("general.architecture", gg.STRING, "llama"),
            ("general.alignment", gg.UINT32, 16),
        ]
        bad_align_wire = self.directory / "bad-align.gguf"
        bad_align_wire.write_bytes(build_raw_gguf(bad_align_meta, descriptors))
        self.assert_import_rejected(
            bad_align_wire, dest, "unsupported GGUF alignment", *valid_flags
        )

        # 6. Non-finite F32 fallback weight and unsupported GGML type (Q4_0 = 2).
        nan_entries = [
            (name, dims, gtype, struct.pack("<I", 0x7FC00000) + data[4:] if idx == 0 else data)
            for idx, (name, dims, gtype, _, data) in enumerate(descriptors)
        ]
        nan_wire = self.directory / "nan-f32.gguf"
        nan_wire.write_bytes(rebuild_gguf_from_descriptors(base_meta, nan_entries))
        self.assert_import_rejected(nan_wire, dest, "non-finite", *valid_flags)

        q4_entries = [
            (name, dims, 2 if idx == FFN_DOWN_INDEX else gtype, data)
            for idx, (name, dims, gtype, _, data) in enumerate(descriptors)
        ]
        q4_wire = self.directory / "unsupported-q4.gguf"
        q4_wire.write_bytes(rebuild_gguf_from_descriptors(base_meta, q4_entries))
        self.assert_import_rejected(
            q4_wire, dest, "unsupported GGUF tensor type", *valid_flags
        )

        # 7. Unequal tied tensors rejected before publication.
        unequal_tensors = list(source_tensors)
        head_bits, = struct.unpack_from("<I", unequal_tensors[HEAD_INDEX], 0)
        unequal_tensors[HEAD_INDEX] = (
            struct.pack("<I", head_bits ^ 0x80000000) + unequal_tensors[HEAD_INDEX][4:]
        )
        unequal_wire_bytes, _, _, _ = build_external_q8_mod5_fixture(
            unequal_tensors, tied=False, fallback="F32"
        )
        unequal_wire = self.directory / "unequal-tie.gguf"
        unequal_wire.write_bytes(unequal_wire_bytes)
        self.assert_import_rejected(
            unequal_wire, dest, "head/embedding tie requires equal", *valid_flags
        )

        # 8. Invalid MOD5 rosters (unexpected bias, missing gate, unexpected position_embd).
        bias_entries = [(n, d, t, p) for n, d, t, _, p in descriptors] + [
            ("blk.0.attn_q.bias", (16,), qi.GGUF_TYPE_F32, bytes(64))
        ]
        bias_wire = self.directory / "unexpected-bias.gguf"
        bias_wire.write_bytes(rebuild_gguf_from_descriptors(base_meta, bias_entries))
        self.assert_import_rejected(
            bias_wire, dest, "unmapped external block name", *valid_flags
        )

        no_gate_entries = [
            (n, d, t, p) for n, d, t, _, p in descriptors if n != "blk.0.ffn_gate.weight"
        ]
        no_gate_wire = self.directory / "missing-gate.gguf"
        no_gate_wire.write_bytes(rebuild_gguf_from_descriptors(base_meta, no_gate_entries))
        self.assert_import_rejected(
            no_gate_wire, dest, "missing MOD5 block tensor", *valid_flags
        )

        pos_entries = [(n, d, t, p) for n, d, t, _, p in descriptors] + [
            ("position_embd.weight", (16, 8), qi.GGUF_TYPE_F32, bytes(8 * 16 * 4))
        ]
        pos_wire = self.directory / "unexpected-pos.gguf"
        pos_wire.write_bytes(rebuild_gguf_from_descriptors(base_meta, pos_entries))
        self.assert_import_rejected(
            pos_wire, dest, "unmapped external tensor name", *valid_flags
        )


class LiveExternalQ8Mod5ScoringTests(_CliMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _require_native_codec()
        bridge = os.environ.get(BRIDGE_ENV)
        if not bridge:
            if os.environ.get("IO5_EXTERNAL_Q8_MOD5_REQUIRED") == "1" or __name__ == "__main__":
                raise RuntimeError(f"Set {BRIDGE_ENV} through scripts/test-io5-external-q8-mod5.sh")
            raise unittest.SkipTest("requires scripts/test-io5-external-q8-mod5.sh")
        cls.binary = Path(bridge).resolve()
        if not (cls.binary.is_file() and os.access(cls.binary, os.X_OK)):
            raise RuntimeError(f"Compiled MOD5-C bridge is not executable: {cls.binary}")

        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.workspace = Path(temp.name)
        cls.corpus = cls.workspace / "corpus"
        cls.corpus.mkdir()
        cls._run_class_cmd(cls.binary, "--mode", "write-corpus", cls.corpus)
        shard_raw = (cls.corpus / SHARD).read_bytes()
        offset = struct.unpack_from("<I", shard_raw, 12)[0]
        if struct.unpack_from("<9Q", shard_raw, offset) != CORPUS:
            raise AssertionError("unexpected D1 corpus tokens")

        cls.trained = {}
        for variant in ("untied", "tied"):
            out = cls.workspace / f"trained-{variant}.etcp"
            opts = ("--tied",) if variant == "tied" else ()
            train_out = cls._run_class_cmd(cls.binary, "--mode", "train-save", out, *opts).stdout
            eval_line = train_out.splitlines()[-1] + "\n"
            live_eval = cls._run_class_cmd(cls.binary, "--mode", "load-eval", out).stdout
            if live_eval != eval_line:
                raise AssertionError(f"MOD5-C {variant} baseline load-eval mismatch")
            cls.trained[variant] = (out, eval_line)

    @classmethod
    def _run_class_cmd(cls, *args) -> subprocess.CompletedProcess:
        result = subprocess.run(
            list(map(str, args)),
            cwd=cls.workspace,
            text=True,
            capture_output=True,
            timeout=60,
        )
        if result.returncode != 0 or result.stderr:
            raise AssertionError(
                f"command={args} rc={result.returncode}\n{result.stdout}{result.stderr}"
            )
        return result

    def setUp(self) -> None:
        self.directory = self.workspace

    def parse_eval(self, stdout: str) -> tuple[float, str, str]:
        match = EVAL_RE.fullmatch(stdout.strip())
        self.assertIsNotNone(match, f"unexpected EVAL line: {stdout!r}")
        loss_str, loss_hex, digest = match.groups()
        loss_val = float.fromhex(loss_hex)
        self.assertTrue(math.isfinite(loss_val) and loss_val >= 0.0)
        self.assertEqual(loss_val, float(loss_str))
        return loss_val, loss_hex, digest

    def oracle_logits_and_loss(self, c1_bytes: bytes) -> tuple[list[float], float]:
        weights = oracle.weights_from_c1(c1_bytes)
        rows = oracle.logits(weights, CORPUS[:8])
        flat = [v for row in rows for v in row]
        self.assertEqual(len(flat), 8 * 16)
        self.assertTrue(all(math.isfinite(v) for v in flat))
        mean_loss = oracle.nll(rows, CORPUS[1:]) / 8.0
        return flat, mean_loss

    def score_and_verify(
        self,
        *,
        label: str,
        baseline_c1: bytes,
        baseline_eval: str,
        tied: bool,
        fallback: str,
        weight_bound: float,
        logit_bound: float,
        loss_bound: float,
    ) -> None:
        state = safe.decode_c1(baseline_c1)
        self.assertEqual(state.provider, PROVIDER)
        self.assertEqual(state.aliases, ((HEAD_INDEX, EMBED_INDEX),) if tied else ())
        source_tensors = [t.data for t in state.tensors]

        wire_bytes, expected_c1, weight_delta, _ = build_external_q8_mod5_fixture(
            source_tensors, tied=tied, fallback=fallback
        )
        case_dir = self.workspace / f"live-{label}"
        case_dir.mkdir(exist_ok=True)
        wire = case_dir / "external-q8.gguf"
        restored = case_dir / "restored.etcp"
        wire.write_bytes(wire_bytes)

        flags = [
            "--external",
            "--profile", PROFILE,
            "--scheme", "gguf",
            "--provider", PROVIDER,
        ]
        if tied:
            flags.append("--tie-head-to-embedding")
        self.quant_cli("gguf-to-c1", wire, restored, *flags)
        restored_bytes = restored.read_bytes()
        self.assertEqual(restored_bytes, expected_c1)
        self.assertNotEqual(restored_bytes, baseline_c1)

        # Two fresh AOT processes must reproduce identical EVAL outputs bit-for-bit.
        proc1 = self.run_cmd(self.binary, "--mode", "load-eval", restored).stdout
        proc2 = self.run_cmd(self.binary, "--mode", "load-eval", restored).stdout
        self.assertEqual(proc1, proc2)

        base_loss, _, base_digest = self.parse_eval(baseline_eval)
        rest_loss, rest_hex, rest_digest = self.parse_eval(proc1)
        self.assertNotEqual(rest_digest, base_digest)
        loss_delta = abs(rest_loss - base_loss)

        base_logits, base_oracle_loss = self.oracle_logits_and_loss(baseline_c1)
        rest_logits, rest_oracle_loss = self.oracle_logits_and_loss(restored_bytes)
        self.assertLessEqual(abs(base_oracle_loss - base_loss), 1.0e-6)
        self.assertLessEqual(abs(rest_oracle_loss - rest_loss), 1.0e-6)
        logit_delta = max(abs(a - b) for a, b in zip(base_logits, rest_logits, strict=True))

        self.assertGreater(weight_delta, 0.0)
        self.assertLessEqual(weight_delta, weight_bound)
        self.assertGreater(logit_delta, 0.0)
        self.assertLessEqual(logit_delta, logit_bound)
        self.assertGreater(loss_delta, 0.0)
        self.assertLessEqual(loss_delta, loss_bound)

        print(
            f"MOD5-C external Q8_0 ({label}): wire_bytes={len(wire_bytes)} "
            f"max_|Δweight|={weight_delta:.9g} max_|Δlogit|={logit_delta:.9g} "
            f"|Δloss|={loss_delta:.9g} loss={rest_loss:.17g} loss_f64={rest_hex} "
            f"logits_f32_sha256={rest_digest} "
            f"c1_sha256={hashlib.sha256(restored_bytes).hexdigest()}",
            flush=True,
        )

    def test_live_external_q8_trained_mod5_two_fresh_processes(self) -> None:
        for label, variant, tied, fallback, w_bound, lgt_bound, loss_bound in (
            ("trained-untied-f32", "untied", False, "F32", 1.0e-3, 1.0e-2, 1.0e-2),
            ("trained-tied-f32", "tied", True, "F32", 1.0e-3, 1.0e-2, 1.0e-2),
            ("trained-tied-f16", "tied", True, "F16", 1.0e-3, 1.0e-2, 1.0e-2),
        ):
            with self.subTest(case=label):
                c1_path, baseline_eval = self.trained[variant]
                self.score_and_verify(
                    label=label,
                    baseline_c1=c1_path.read_bytes(),
                    baseline_eval=baseline_eval,
                    tied=tied,
                    fallback=fallback,
                    weight_bound=w_bound,
                    logit_bound=lgt_bound,
                    loss_bound=loss_bound,
                )

    def test_live_external_q8_synthetic_mod5_two_fresh_processes(self) -> None:
        for label, tied in (("synthetic-untied-f32", False), ("synthetic-tied-f32", True)):
            with self.subTest(case=label):
                weights = synthetic_mod5_c_weights(tied=tied, seed=73)
                baseline_c1 = build_c1_from_mod5_weights(weights, tied=tied)
                baseline_path = self.workspace / f"{label}-baseline.etcp"
                baseline_path.write_bytes(baseline_c1)
                baseline_eval = self.run_cmd(
                    self.binary, "--mode", "load-eval", baseline_path
                ).stdout
                self.score_and_verify(
                    label=label,
                    baseline_c1=baseline_c1,
                    baseline_eval=baseline_eval,
                    tied=tied,
                    fallback="F32",
                    weight_bound=4.0e-3,
                    logit_bound=2.0e-2,
                    loss_bound=2.0e-2,
                )

    def test_live_trained_external_q8_pre_publication_rejections(self) -> None:
        c1_path, _ = self.trained["tied"]
        state = safe.decode_c1(c1_path.read_bytes())
        source_tensors = [t.data for t in state.tensors]
        wire_bytes, _, _, descriptors = build_external_q8_mod5_fixture(
            source_tensors, tied=True, fallback="F32"
        )
        neg_dir = self.workspace / "live-negatives"
        neg_dir.mkdir(exist_ok=True)
        wire = neg_dir / "trained-tied.gguf"
        wire.write_bytes(wire_bytes)
        dest = neg_dir / "rejected.etcp"
        valid_flags = (
            "--external", "--profile", PROFILE, "--scheme", "gguf",
            "--provider", PROVIDER, "--tie-head-to-embedding",
        )
        base_meta: list[tuple[str, int, str | int]] = [
            ("general.architecture", gg.STRING, "llama"),
            ("general.alignment", gg.UINT32, 32),
            ("general.file_type", gg.UINT32, qi.GGUF_FTYPE_MOSTLY_Q8_0),
            ("general.quantization_version", gg.UINT32, qi.GGUF_QUANTIZATION_VERSION),
        ]

        self.assert_import_rejected(
            wire, dest, "unsupported quantized profile",
            "--external", "--scheme", "gguf", "--provider", PROVIDER, "--tie-head-to-embedding",
        )
        self.assert_import_rejected(
            wire, dest, "explicit supported profile and scheme required",
            "--external", "--profile", PROFILE, "--provider", PROVIDER, "--tie-head-to-embedding",
        )
        self.assert_import_rejected(
            wire, dest, "explicit external provider",
            "--external", "--profile", PROFILE, "--scheme", "gguf", "--tie-head-to-embedding",
        )

        # Corrupt Q8_0 f16 scale on trained fixture.
        bad_scale_entries = [
            (n, d, t, struct.pack("<H", 0x7C00) + p[2:] if idx == FFN_DOWN_INDEX else p)
            for idx, (n, d, t, _, p) in enumerate(descriptors)
        ]
        bad_scale_wire = neg_dir / "trained-bad-scale.gguf"
        bad_scale_wire.write_bytes(rebuild_gguf_from_descriptors(base_meta, bad_scale_entries))
        self.assert_import_rejected(bad_scale_wire, dest, "non-finite", *valid_flags)

        # Unequal head/embedding tie on trained fixture.
        unequal_tensors = list(source_tensors)
        head_bits, = struct.unpack_from("<I", unequal_tensors[HEAD_INDEX], 0)
        unequal_tensors[HEAD_INDEX] = (
            struct.pack("<I", head_bits ^ 0x80000000) + unequal_tensors[HEAD_INDEX][4:]
        )
        unequal_wire_bytes, _, _, _ = build_external_q8_mod5_fixture(
            unequal_tensors, tied=False, fallback="F32"
        )
        unequal_wire = neg_dir / "trained-unequal-tie.gguf"
        unequal_wire.write_bytes(unequal_wire_bytes)
        self.assert_import_rejected(
            unequal_wire, dest, "head/embedding tie requires equal", *valid_flags
        )


if __name__ == "__main__":
    unittest.main()
