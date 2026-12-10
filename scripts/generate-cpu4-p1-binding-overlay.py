#!/usr/bin/env python3
"""Generate the noninstalled CPU4-only P1 module from its pinned predecessor."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MODULE = Path("internal/p1/lib/transformer/module.esk")
PATCH = ROOT / "native/cpu4_p1_fixed_set_overlay.patch"
CANONICAL_SHA256 = "8629d7ee347fb81d0a24cbb5d296828208af9bf75965244d70f7a05ecb132e40"
OVERLAY_SHA256 = "eda71f5390402587cf3535109d508eb91180d59902a8fca71121532beaeb83a3"


def compose(canonical: bytes, delta: bytes) -> bytes:
    if hashlib.sha256(canonical).hexdigest() != CANONICAL_SHA256:
        raise ValueError("CPU4 P1 canonical source digest differs")
    with tempfile.TemporaryDirectory(prefix="cpu4-p1-patch-") as work:
        module = Path(work) / MODULE
        module.parent.mkdir(parents=True)
        module.write_bytes(canonical)
        subprocess.run(
            ["git", "apply", "--no-index", "--unidiff-zero",
             "--whitespace=error", f"--include={MODULE}", "-"],
            cwd=work, input=delta, check=True,
        )
        result = module.read_bytes()
    if hashlib.sha256(result).hexdigest() != OVERLAY_SHA256:
        raise ValueError("CPU4 P1 overlay digest differs")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path, help="new CPU4 include root")
    args = parser.parse_args()
    result = compose((ROOT / MODULE).read_bytes(), PATCH.read_bytes())
    args.output_root.mkdir()
    module = args.output_root / "transformer" / "module.esk"
    module.parent.mkdir()
    with module.open("xb") as out:
        out.write(result)


if __name__ == "__main__":
    main()
