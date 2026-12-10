"""Derive negative fixtures from a MOD5 V256 split checkpoint."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import struct

from tests.c1.test_checkpoint_format import (
    parse_golden, repair_tensor, repair_whole, u16, u32, u64,
)
from tests.c2.test_checkpoint_format import (
    C2_DOMAIN, C2_MAGIC, MOMENT_DOMAIN, PROVIDER, resign_outer,
)
from tests.d2.reference import decode_reference_cursor, encode_reference_cursor
from tests.x1 import manifest_format as x1


def optimizer_records(raw, optimizer, model):
    """Return O2 record offsets in wire order keyed by their C1 paths."""
    at = optimizer + u64(raw, optimizer + 104)
    records = {}
    for index in range(u32(raw, optimizer + 52)):
        tensor = model.records[u32(raw, at + 8)]
        records[tensor.path] = (index, at)
        at += u64(raw, at)
    return records


def resign_moments(data, index, at, payload):
    record = bytearray(data[at:at + u64(data, at)])
    record[56:120] = bytes(64)
    length = u64(record, 32)
    for kind, offset, digest_offset in ((1, 40, 56), (2, 48, 88)):
        start = payload + u64(record, offset)
        data[at + digest_offset:at + digest_offset + 32] = hashlib.sha256(
            MOMENT_DOMAIN + struct.pack("<II", index, kind) + record + data[start:start + length]
        ).digest()


def duplicate_group_member(data, optimizer, replaced, duplicate):
    config = optimizer + u64(data, optimizer + 96)
    group = config + u32(data, config)
    for _ in range(u32(data, optimizer + 48)):
        count = u32(data, group + 8)
        members_at = group + 40
        members = list(struct.unpack_from(f"<{count}I", data, members_at))
        if replaced in members:
            members[members.index(replaced)] = duplicate
            if members != sorted(set(members)):
                raise ValueError("group coverage fixture must preserve group member order")
            struct.pack_into(f"<{count}I", data, members_at, *members)
            return
        group += u64(data, group)
    raise ValueError("expected the norm2 weight in an O2 group")


def mutations(raw):
    if (len(raw) < 288 or raw[:16] != C2_MAGIC or u64(raw, 40) != len(raw)
            or raw[-32:] != hashlib.sha256(C2_DOMAIN + raw[:-32]).digest()):
        raise ValueError("expected an intact C2 checkpoint")
    tokenizer = u64(raw, 48)
    config = tokenizer + u32(raw, 136)
    config_n, provider_n, library_n, compiler_n = struct.unpack_from("<4I", raw, 140)
    x1_n, current_n, epoch_n = struct.unpack_from("<Q2I", raw, 120)
    manifest = config + config_n + provider_n + library_n + compiler_n
    current = manifest + x1_n
    epoch = current + current_n
    optimizer = epoch + epoch_n
    model_start = u64(raw, 64)
    moments = model_start + u64(raw, 96)
    if optimizer + u64(raw, 104) != model_start or moments + u64(raw, 112) != len(raw) - 32:
        raise ValueError("unexpected C2 section lengths")
    model = parse_golden(raw[model_start:moments], expected_provider=PROVIDER)
    tensors = {record.path: record for record in model.records}
    entries = optimizer_records(raw, optimizer, model)
    fixtures = {}

    # The same-length rename keeps canonical ordering in both C1 and O2.
    norm_final = (b"norm_final", b"weight")
    tensor = tensors[norm_final]
    _, name_start, name_end = tensor.segment_spans[0]
    renamed_model = bytearray(model.raw)
    renamed_model[name_start:name_end] = b"norm_finel"
    repair_tensor(renamed_model, tensor)
    repair_whole(renamed_model)
    renamed = bytearray(raw)
    renamed[model_start:moments] = renamed_model
    index, record = entries[norm_final]
    name_at = record + 120 + 8 * u16(raw, record + 18) + 4
    if raw[name_at:name_at + len(norm_final[0])] != norm_final[0]:
        raise ValueError("O2 expected the canonical norm_final weight")
    renamed[name_at:name_at + len(norm_final[0])] = b"norm_finel"
    resign_moments(renamed, index, record, moments)
    fixtures["renamed-roster.c2"] = renamed

    if model.aliases:
        alias, = model.aliases
        tensor = model.records[alias.members[1]]
        unequal_model = bytearray(model.raw)
        unequal_model[tensor.payload_start] ^= 1
        repair_tensor(unequal_model, tensor)
        repair_whole(unequal_model)
        unequal = bytearray(raw)
        unequal[model_start:moments] = unequal_model
        fixtures["unequal-alias.c2"] = unequal

    # Transpose the two extents without changing the element count or payload.
    index, record = entries[(b"blocks", b"0", b"attention", b"key", b"weight")]
    extents = record + 120
    rows, columns = struct.unpack_from("<2Q", raw, extents)
    wrong_shape = bytearray(raw)
    struct.pack_into("<2Q", wrong_shape, extents, columns, rows)
    resign_moments(wrong_shape, index, record, moments)
    fixtures["wrong-moment-shape.c2"] = wrong_shape

    # Leave group ordering valid while assigning head twice and dropping norm2.
    wrong_group = bytearray(raw)
    norm2, _ = entries[(b"blocks", b"0", b"norm2", b"weight")]
    head, _ = entries[(b"head", b"weight")]
    duplicate_group_member(wrong_group, optimizer, norm2, head)
    fixtures["wrong-group-coverage.c2"] = wrong_group

    resolved = x1.load_manifest_bytes(raw[manifest:current])
    resolved["resolved"]["model.kv-head-count"] = resolved["resolved"]["model.query-head-count"]
    geometry = x1.canonical_bytes(resolved)
    x1.load_manifest_bytes(geometry)
    config_fingerprint = x1.fingerprint(geometry).encode()
    if len(geometry) != x1_n or len(config_fingerprint) != config_n:
        raise ValueError("X1 mutation must preserve section lengths")
    wrong_x1 = bytearray(raw)
    wrong_x1[manifest:current] = geometry
    wrong_x1[config:config + config_n] = config_fingerprint
    fixtures["wrong-x1-geometry.c2"] = wrong_x1

    fingerprint = raw[tokenizer:config].decode()
    alternate = fingerprint[:-1] + ("1" if fingerprint.endswith("0") else "0")
    wrong_t1 = bytearray(raw)
    wrong_t1[tokenizer:config] = alternate.encode()
    for start, end in ((current, epoch), (epoch, optimizer)):
        fields = decode_reference_cursor(raw[start:end])
        if fields.tokenizer_fingerprint != fingerprint:
            raise ValueError("D2 cursor and C2 tokenizer identities differ")
        wrong_t1[start:end] = encode_reference_cursor(
            fields.manifest_digest, alternate, fields.vocab_size, fields.config,
            fields.total_rows, fields.next_ordinal,
        )
    fixtures["wrong-t1.c2"] = wrong_t1

    for data in fixtures.values():
        resign_outer(data)
    corrupt = bytearray(raw)
    corrupt[-1] ^= 1
    fixtures["corrupt.c2"] = corrupt
    return fixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_c2", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    fixtures = mutations(args.source_c2.read_bytes())
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, data in fixtures.items():
        (args.outdir / name).write_bytes(data)


if __name__ == "__main__":
    main()
