#!/usr/bin/env python3
"""Generate the private CPU4 D2 root with guarded borrow admission."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "internal/d2/lib/d2_dataset.esk"
CANONICAL_SHA256 = "53c5f1eb1c6a306503036251960607d1800a2d944a2322af6b5240fc5b20d5a9"
BEGIN = b"(define (d2-token-tensor-with-view-internal tensor consumer)\n"
END = b"(define (d2-release-current! state operation)\n"


def compose(source, replacement):
    if hashlib.sha256(source).hexdigest() != CANONICAL_SHA256:
        raise ValueError("CPU4 D2 predecessor digest differs")
    start = source.index(BEGIN)
    end = source.index(END, start)
    if not replacement.startswith(BEGIN) or replacement.count(BEGIN) != 1:
        raise ValueError("CPU4 D2 replacement does not define the scoped borrow")
    return source[:start] + replacement.rstrip(b"\n") + b"\n\n" + source[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path, help="new CPU4 include root")
    args = parser.parse_args()
    source = (ROOT / SOURCE).read_bytes()
    overlay = (ROOT / "native/cpu4_d2_borrow_guard.esk").read_bytes()
    result = compose(source, overlay)
    args.output_root.mkdir()
    with (args.output_root / "cpu4_d2_dataset.esk").open("xb") as output:
        output.write(result)


if __name__ == "__main__":
    main()
