#!/usr/bin/env python3
"""Closed public G3-G P2/G2 multi-token (1..2 + EOS) package source contract."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
manifest = ROOT / "native"
facade = (ROOT / "lib/transformer/generation_p2g2.esk").read_text()
root = (manifest / "g3g_p2g2_package_root.esk").read_text()
wrapper = (manifest / "g3g_p2g2_public_extension.esk").read_text()
bridge = (manifest / "g3g_p2g2_package_bridge.c").read_text()
exports = (manifest / "g3g_p2g2_package_public_exports.txt").read_text().splitlines()
strings = (manifest / "g3g_p2g2_package_public_strings.txt").read_text().splitlines()
defined = (manifest / "g3g_p2g2_package_defined_symbols.txt").read_text().splitlines()
renames = (manifest / "g3g_p2g2_package_private_renames.txt").read_text().splitlines()
source = (manifest / "g3g_p2g2_package_source_closure.txt").read_text().splitlines()
native_source = (manifest / "g3g_p2g2_package_native_source_closure.txt").read_text().splitlines()
facades = (manifest / "g3g_p2g2_package_facades.txt").read_text().splitlines()
archive_members = (manifest / "g3g_p2g2_package_archive_members.txt").read_text().splitlines()
native_objects = (manifest / "g3g_p2g2_package_native_objects.txt").read_text().splitlines()

assert len(exports) == 107 and exports == sorted(set(exports))
assert len(strings) == 113 and strings == sorted(set(strings))
assert defined == strings
assert archive_members == ["g3g_p2g2_package.o"]
assert len(native_objects) == 6

stems = (
    "model_create_seeded",
    "model_save_checkpoint",
    "model_load_checkpoint",
    "generator_create",
    "generator_generate",
    "generator_prefill",
    "generator_decode_step",
    "generator_cache_length",
    "generation_input_create",
    "generation_token_input_create",
    "generation_logits_f32_bits",
    "generation_result_token_count",
    "generation_result_stop_reason",
    "generation_result_ids",
    "generation_result_text",
    "generation_result_cache_length",
    "generation_result_rng",
    "generation_tensor_release",
    "generation_result_release",
    "generator_close",
)
added_public = {f"et_e1b_public_g3_p2g2_{stem}_v1" for stem in stems}
assert set(exports) == set((manifest / "m3_package_public_exports.txt").read_text().splitlines()) | added_public
added_private = {f"et_e1b_private_g3_p2g2_{stem}_cabi_v1" for stem in stems}
assert {line.split()[1] for line in renames if line.startswith("g3g-p2g2-public-")} == added_private
assert len([line for line in renames if "et_e1b_private_g3_p2g2_" in line]) == 20
assert set(strings) == set((manifest / "m3_package_public_strings.txt").read_text().splitlines()) | added_public

assert len(facades) == 8 and facades == sorted(set(facades))
assert facades == sorted(
    (manifest / "m3_package_facades.txt").read_text().splitlines()
    + ["transformer/generation_p2g2.esk"]
)
assert "transformer/generation.esk" not in facades

assert source[0] == "native/g3g_p2g2_package_root.esk"
assert source[-2:] == [
    "native/g3c4_p2g2_facade_extension.esk",
    "native/g3g_p2g2_public_extension.esk",
]
assert len(source) == len(set(source))
assert "native/g3g_p2g2_package_bridge.c" in native_source
assert "src/eshkol_transformer/g3c4_model_owner.c" in native_source
assert "src/eshkol_transformer/g3t_transport.c" not in native_source
assert len(native_source) == len(set(native_source))

expected_provides = [
    "p2g2-model-create-seeded",
    "p2g2-model-save-checkpoint!",
    "p2g2-model-load-checkpoint!",
    "p2g2-generator-create",
    "p2g2-generator-generate!",
    "p2g2-generator-prefill!",
    "p2g2-generator-decode-step!",
    "p2g2-generator-cache-length",
    "p2g2-generation-input-create",
    "p2g2-generation-token-input-create",
    "p2g2-generation-logits-f32-bits",
    "p2g2-generation-result-token-count",
    "p2g2-generation-result-stop-reason",
    "p2g2-generation-result-ids",
    "p2g2-generation-result-text",
    "p2g2-generation-result-cache-length",
    "p2g2-generation-result-rng",
    "p2g2-generation-tensor-release!",
    "p2g2-generation-result-release!",
    "p2g2-generator-close!",
]
provide = facade.split("(provide ", 1)[1].split(")", 1)[0].split()
assert provide == expected_provides
assert "(require transformer.error_consumer)" in facade
for name in expected_provides:
    assert facade.count(f"(define ({name} ") == 1

assert bridge.count("et_e1b_ensure_private_initialized_v1();") == 20
for stem in stems:
    assert f"et_e1b_public_g3_p2g2_{stem}_v1(" in bridge
    assert f"et_e1b_private_g3_p2g2_{stem}_cabi_v1(" in bridge

assert wrapper.count("(g3g-p2g2-public-boundary '") == 20
assert "(vector-set! g3c4-p2g2-ownership-gate 0 #t)" in wrapper
assert "(g3c4-p2g2-facade-generator-create" in wrapper
assert "(g3c4-p2g2-facade-generate! generator input)" in wrapper
assert "(g3g-p2g2-native-token-input-create token)" in wrapper
assert "(g3g-p2g2-native-manual-prefill" in wrapper
assert "(g3g-p2g2-native-manual-decode-step" in wrapper
assert "(g3g-p2g2-native-logits-word native index)" in wrapper
assert "(g3g-p2g2-native-generator-cache-length" in wrapper
assert "(g3c4-rng-release-internal! transient-rng)" in wrapper
assert "(g3c4-model-entry-live model 'p2g2-model-save-checkpoint! #f)" in wrapper
assert "(g3c4-model-entry-live model 'p2g2-model-load-checkpoint! #f)" in wrapper
assert "(c1-checkpoint-save-state-internal!" in wrapper
assert "(c1-checkpoint-load-module-internal!" in wrapper
assert "(c1-persistence-policy-internal 1048576 65536 65536 64 'cpu)" in wrapper

# Zero drift in existing P1/G1 G3-G package and facade.
g3g_facade = (ROOT / "lib/transformer/generation.esk").read_text()
assert "p2g2-" not in g3g_facade
g3g_root = (manifest / "g3g_package_root.esk").read_text()
assert "g3c4_p2g2" not in g3g_root and "g3g_p2g2" not in g3g_root

# Zero *_TESTING macros in P2/G2 production native flags.
native_flags = (ROOT / "scripts/g3g-p2g2-native-flags.sh").read_text()
assert "_TESTING" not in native_flags

print("G3-G P2/G2 public package source contract: PASS")
