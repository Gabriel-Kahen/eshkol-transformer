#!/usr/bin/env python3
"""Check the captured ESHKDCU1 bytes independently of the Scheme cursor code."""
import hashlib
from pathlib import Path
import re
import struct
import sys

DOMAIN = b"eshkol-token-dataset-cursor-checksum-v1\n"
FINGERPRINT = b"sha256:eshkol-byte-tokenizer-v1:aabb31f49216963582383a00fd2e85d7c20b658d5bef0e7945344ed6bfe50704"
ORDINALS = {"EPOCH": 0, "MIDDLE": 1, "EOS": 3, "REPLAY": 1}


def check_transcript(path, manifest):
    digest = Path(manifest).read_bytes()[-32:]
    cursors = {}
    for line in Path(path).read_text().splitlines():
        match = re.fullmatch(r"CURSOR (EPOCH|MIDDLE|EOS|REPLAY) ([0-9a-f]+)", line)
        if match is None:
            continue
        label, encoded = match.groups()
        if label in cursors:
            raise ValueError(f"duplicate {label} cursor")
        cursor = bytes.fromhex(encoded)
        if len(cursor) != 304 or cursor[:8] != b"ESHKDCU1":
            raise ValueError(f"{label}: invalid length or magic")
        if struct.unpack_from("<HH7I", cursor, 8) != (1, 0, 272, 0, 1, 0, 0, 0, 96):
            raise ValueError(f"{label}: header differs")
        logical = (256, 1, 4, 1048576, 1048576, 65536, 68, 0, 1, 3, ORDINALS[label])
        if struct.unpack_from("<11Q", cursor, 40) != logical:
            raise ValueError(f"{label}: logical state differs")
        if cursor[128:160] != digest or cursor[176:272] != FINGERPRINT:
            raise ValueError(f"{label}: corpus or tokenizer identity differs")
        if struct.unpack_from("<QQ", cursor, 160) != (304, 0):
            raise ValueError(f"{label}: extent or reserved flags differ")
        if cursor[-32:] != hashlib.sha256(DOMAIN + cursor[:272]).digest():
            raise ValueError(f"{label}: checksum differs")
        cursors[label] = cursor
    if set(cursors) != set(ORDINALS) or cursors["MIDDLE"] != cursors["REPLAY"]:
        raise ValueError("expected the complete nonzero byte-exact replay")
    print("CPU4 D2 WIRE ORACLE PASS cursors=4 bytes=304 positions=0,1,3,1")


if __name__ == "__main__":
    try:
        check_transcript(*sys.argv[1:])
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
