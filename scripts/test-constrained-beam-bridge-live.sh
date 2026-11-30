#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
scratch="$(mktemp -d)"
trap 'rm -rf -- "${scratch}"' EXIT

cc="${CC:-clang}"
common=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
        -fexcess-precision=standard -fno-fast-math -I include -I native)
wrap=(-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free)
src=(
  tests/constrained_beam/test_constrained_beam_bridge_live.c
  native/constrained_beam_eshkol_bridge.c
  native/constrained_beam.c
  native/beam_search_eshkol_bridge.c
  native/beam_search.c
  native/constrained_decode.c
  native/t2_bpe_trainer.c
  native/ac4_checkpointing.c
  native/mod5_primitives_provider.c
  native/kernel_abi.c
)

"${cc}" "${common[@]}" -O2 -DET_CB_WRAP_ALLOC "${src[@]}" "${wrap[@]}" -lm \
  -o "${scratch}/bridge-live"
"${scratch}/bridge-live" >"${scratch}/normal"
"${scratch}/bridge-live" >"${scratch}/repeat"

"${cc}" "${common[@]}" -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer -fno-sanitize-recover=all "${src[@]}" -lm \
  -o "${scratch}/bridge-live-san"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "${scratch}/bridge-live-san" >"${scratch}/sanitized"

cmp -- "${scratch}/normal" "${scratch}/repeat"
cmp -- "${scratch}/normal" "${scratch}/sanitized"
cat "${scratch}/normal"
printf 'CONSTRAINED_BEAM bridge live CPU (-O2 --wrap zero-alloc, repeat, ASan/UBSan/LSan): PASS\n'
