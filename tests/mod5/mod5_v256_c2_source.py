"""Compose the pinned live decoder and AdamW witness helpers with the C2 root."""

from pathlib import Path
import sys

from tests.eval5.build_mod5_v256_witness import one
from tests.mod5.mod5_v256_decoder_adamw import generate
from tests.mod5.mod5_v256_gradient import section


def build(directory):
    generate(directory)
    generated = directory / "witness.esk"
    source = one(generated.read_text(),
                 '(load "d2_wave2_root.esk")\n(load "o2_wave2_extension.esk")',
                 '(load "c2_wave2_root.esk")')
    # Supply the persistence entry point while retaining the existing decoder,
    # P1 registration, D2 row ingress and native gradient transfer.
    section(source, "(define (adamw-witness ", "(define args ")
    prefix = source[:source.index("(define (adamw-witness ")]
    tail = Path(__file__).with_name("mod5_v256_c2_witness.esk").read_text()
    generated.write_text(prefix + tail)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 -m tests.mod5.mod5_v256_c2_source EVIDENCE_DIR")
    build(Path(sys.argv[1]))
