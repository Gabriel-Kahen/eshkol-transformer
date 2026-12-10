#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# == 2 ]] || die "usage: $0 OUTPUT normal|sanitize"
verify_toolchain
require_command python3
require_command timeout
out="$1"
mode="$2"
cc="$(tsv_value "$(eshkol_build_dir)/eshkol-transformer-provenance.tsv" cc_path)"
flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
  -fexcess-precision=standard -fno-fast-math -frounding-math
  -fstack-protector-all -I "${PROJECT_ROOT}/include" -I "$out")
case "$mode" in
  normal) flags+=(-O2) ;;
  sanitize) flags+=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer) ;;
  *) die "unknown L3S T4 mode: $mode" ;;
esac

mkdir -p -- "$out"
for provider in k1 l2 l3s; do
  bash "${PROJECT_ROOT}/scripts/build-$provider.sh" "$out/$provider" "$mode"
done
python3 -I "${PROJECT_ROOT}/tests/l3s/reference_t4.py" "$out/reference_t4.h"
python3 -I "${PROJECT_ROOT}/tests/l3s/reference_t4.py" "$out/reference-repeat.h"
cmp "$out/reference_t4.h" "$out/reference-repeat.h"
"$cc" "${flags[@]}" "${PROJECT_ROOT}/tests/l3s/test_t4.c" \
  "$out/l3s/libeshkol_transformer_l3s.a" "$out/l2/libeshkol_transformer_l2.a" \
  "$out/k1/libeshkol_transformer_k1.a" -lm -ldl -o "$out/test-l3s-t4"
for run in 1 2; do
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
    timeout --foreground --signal=TERM --kill-after=5s 60s "$out/test-l3s-t4" \
    >"$out/run-$run.stdout" 2>"$out/run-$run.stderr"
  test ! -s "$out/run-$run.stderr"
done
cmp "$out/run-1.stdout" "$out/run-2.stdout"
cat "$out/run-1.stdout"
