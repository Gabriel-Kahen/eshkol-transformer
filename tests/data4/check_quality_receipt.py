"""Check canonical DATA4-Q receipt bytes independently of the AOT codec."""

from hashlib import sha256
from os import environ, mkfifo
from pathlib import Path
from shutil import copytree
from struct import unpack_from
from subprocess import run
import sys


def digest(data):
    return sha256(data).hexdigest().encode("ascii")


def seal(prefix):
    return prefix + b"checksum\t" + digest(prefix) + b"\n"


def files(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def check_files(evidence):
    name = "data4-quality-receipt.tsv"
    original = evidence / "bound-a"
    receipt = (evidence / "bound-a.stdout").read_bytes()
    artifacts = files(original)
    overlay = {"LD_PRELOAD": str(evidence / "build/write_fault.so")}

    def command(mode, corpus, expected, fault=None):
        env = dict(environ, **overlay, **fault) if fault else None
        result = run([evidence / "build/quality-corpus", mode, corpus, expected],
                     capture_output=True, check=False, env=env, timeout=20)
        assert (result.returncode, result.stdout, result.stderr) == (0, b"", b""), (corpus, result)

    def publish(label, expected, fault=None, prepare=None):
        directory = evidence / f"file-publish-{label}"
        directory.mkdir()
        if prepare:
            prepare(directory / name)
        command("file-publish", directory, expected, fault)
        return directory

    good = publish("ok", "ok")
    assert files(good) == {**artifacts, name: receipt}
    command("file-validate", good, "ok", {"CLI3_TEST_MANIFEST_READ_FAIL": "after-first"})
    command("file-validate", good, "tokenizer")

    preexisting = publish("existing", "preexisting", prepare=lambda path: path.write_bytes(b"keep"))
    assert files(preexisting) == {name: b"keep"}
    missing_target = evidence / "no-such-target"
    dangling = publish("dangling", "preexisting", prepare=lambda path: path.symlink_to(missing_target))
    assert (dangling / name).readlink() == missing_target and not missing_target.exists()
    assert set(path.name for path in dangling.iterdir()) == {name}
    for label, fault, visible in (
        ("read", {"CLI3_TEST_MANIFEST_READ_FAIL": "1"}, False),
        ("pre-rename", {"CLI3_TEST_FSYNC_MODE": "regular-once"}, False),
        ("post-rename", {"CLI3_TEST_FSYNC_MODE": "directory-once"}, True),
    ):
        output = publish(label, "visible" if visible else "absent", fault)
        assert files(output) == ({**artifacts, name: receipt} if visible else artifacts)

    for label, leaf, replacement, expected in (
        ("swap", name, (evidence / "bound-b.stdout").read_bytes(), "corrupt"),
        ("truncated", name, receipt[:-1], "corrupt"),
        ("oversized", name, b"X" * 131072, "corrupt"),
        ("missing", name, None, "io"),
        ("receipt-symlink", name, good / name, "io"),
        ("receipt-fifo", name, mkfifo, "io"),
        ("manifest-symlink", "manifest.etm", good / "manifest.etm", "io"),
        ("shard-corrupt", "shard-0000000000000000.ets", b"invalid", "corrupt"),
        ("shard-missing", "shard-0000000000000000.ets", None, "io"),
        ("shard-oversized", "shard-0000000000000000.ets", b"X" * 1048577, "corrupt"),
    ):
        corrupt = evidence / f"file-validate-{label}"
        copytree(good, corrupt)
        target = corrupt / leaf
        target.unlink()
        if isinstance(replacement, bytes):
            target.write_bytes(replacement)
        elif isinstance(replacement, Path):
            target.symlink_to(replacement)
        elif replacement is mkfifo:
            mkfifo(target)
        command("file-validate", corrupt, expected)
    print("DATA4-Q receipt files: canonical publication, one manifest read, 11 validation rejections, 5 publication controls")


def check(evidence):
    def receipt(name):
        return (evidence / f"{name}.stdout").read_bytes()

    manifests = {}
    prefixes = {}
    for name, body, token, disposition in (
        ("bound-a", b"aaaa", 256, b"kept"),
        ("bound-b", b"bbbb", 257, b"kept"),
        ("bound-empty", None, None, None),
        ("bound-all-rejected", b"??", None, b"rejected_length"),
    ):
        artifacts = files(evidence / name)
        manifest = artifacts.pop("manifest.etm")
        manifests[name] = manifest
        assert manifest[:8] == b"ESHKTCM1"
        fingerprint_size = unpack_from("<I", manifest, 72)[0]
        fingerprint = manifest[96:96 + fingerprint_size]
        assert fingerprint.startswith(b"sha256:eshkol-bpe-tokenizer-v1:")
        shard_count, token_count = unpack_from("<QQ", manifest, 32)
        vocab, limit = unpack_from("<QQ", manifest, 56)
        assert (vocab, limit) == (258, 2)
        if token is None:
            assert (shard_count, token_count, artifacts) == (0, 0, {})
        else:
            assert (shard_count, token_count) == (1, 2)
            shard = artifacts.pop("shard-0000000000000000.ets")
            header = unpack_from("<I", shard, 12)[0]
            assert unpack_from("<qq", shard, header) == (token, token)
            assert artifacts == {}

        _, remainder = receipt(name).split(b"quality-report-begin\n", 1)
        report, _ = remainder.split(b"quality-report-end\n", 1)
        report_prefix, _ = report.rsplit(b"checksum\t", 1)
        assert report == seal(report_prefix)
        rows = [line.split(b"\t") for line in report.splitlines() if line.startswith(b"document\t")]
        if body is None:
            assert rows == []
        else:
            assert len(rows) == 1
            assert rows[0][1:4] == [b"0", b"source", str(len(body)).encode()]
            assert rows[0][5:7] == [digest(body), disposition]

        prefix = (
            b"format\teshkol-data4-quality-receipt\nversion\t1\t0\n"
            b"tokenizer-fingerprint\t%s\nvocabulary-size\t%d\nshard-token-limit\t%d\n"
            b"shard-count\t%d\ntotal-tokens\t%d\nmanifest-sha256\t%s\n"
            b"quality-report-bytes\t%d\nquality-report-sha256\t%s\nquality-report-begin\n"
            % (fingerprint, vocab, limit, shard_count, token_count, digest(manifest),
               len(report), digest(report))
            + report + b"quality-report-end\nchecksum-algorithm\tsha256\n"
        )
        prefixes[name] = prefix
        assert receipt(name) == seal(prefix)

    assert manifests["bound-a"] != manifests["bound-b"]
    assert manifests["bound-empty"] == manifests["bound-all-rejected"]
    assert receipt("bound-empty") != receipt("bound-all-rejected")
    assert receipt("bound-a") == receipt("bound-a-repeat")
    assert files(evidence / "bound-a") == files(evidence / "bound-a-repeat")
    assert files(evidence / "bound-a") == files(evidence / "bound-read-fail")
    assert receipt("bound-read-fail") == b""

    cases = evidence / "bound-negative"
    cases.mkdir()
    prefix = prefixes["bound-a"]
    # Rebuild the native checksum, reported body digest and outer checksum
    # around a quality count that disagrees with the original kept row.
    outer_header, remainder = prefix.split(b"quality-report-begin\n", 1)
    native_report, tail = remainder.split(b"quality-report-end\n", 1)
    native_prefix, _ = native_report.rsplit(b"checksum\t", 1)
    malformed_native = seal(native_prefix.replace(b"kept-documents\t1\n", b"kept-documents\t0\n"))
    semantic_tamper = seal(
        outer_header.replace(digest(native_report), digest(malformed_native))
        + b"quality-report-begin\n" + malformed_native + b"quality-report-end\n" + tail
    )
    for label, value, expected in (
        ("good", receipt("bound-a"), "ok"),
        ("same-summary-swap", receipt("bound-b"), "corrupt"),
        ("version", seal(prefix.replace(b"version\t1\t0\n", b"version\t2\t0\n", 1)), "version"),
        ("noncanonical-decimal", seal(prefix.replace(b"total-tokens\t2\n", b"total-tokens\t02\n")), "corrupt"),
        ("noncanonical-line-end", seal(prefix.replace(b"shard-count\t1\n", b"shard-count\t1\r\n")), "corrupt"),
        ("semantic-tamper", semantic_tamper, "corrupt"),
        ("checksum", receipt("bound-a")[:-2] + b"Z\n", "corrupt"),
        ("truncated", receipt("bound-a")[:-1], "corrupt"),
        ("unsupported-fp-mode", receipt("bound-a"), "fp"),
        ("native-oom", receipt("bound-a"), "nomem"),
    ):
        path = cases / f"{label}.tsv"
        path.write_bytes(value)
        result = run(
            [evidence / "build/quality-corpus", "receipt-check", evidence / "bound-a", path, expected],
            capture_output=True, check=False,
        )
        assert (result.returncode, result.stdout, result.stderr) == (0, b"", b""), (label, result)
    print("DATA4-Q bound receipt: 4 canonical byte oracles, 2-process parity, 9 rejections, post-commit read failure")
    check_files(evidence)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
