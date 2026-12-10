#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
python3 -B scripts/generate-cpu4-p1-binding-overlay.py "$work/p1"
env -u CPU4_BINDING_SOURCE -u CPU4_BINDING_GUARD_CASE GUILE_AUTO_COMPILE=0 \
  guile --no-auto-compile -s tests/cpu4_binding/guard_host_test.scm "$work/p1/transformer/module.esk"
python3 -B -m unittest -q tests.cpu4_binding.test_overlay
