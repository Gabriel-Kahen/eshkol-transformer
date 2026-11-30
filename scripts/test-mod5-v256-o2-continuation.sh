#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
cc="${CC:-clang}"
bash scripts/build-mod5.sh

scratch="$(mktemp -d "${root}/build/mod5/.v256-o2-continuation.XXXXXX")"
trap 'rm -rf -- "${scratch}"' EXIT

flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wsign-conversion
       -ffp-contract=off -fno-fast-math -fexcess-precision=standard -frounding-math
       -I include -I native -I tests/mod5 -DET_O2_TESTING)
source=(tests/mod5/test_mod5_v256_o2_continuation.c
        tests/mod5/mod5_v256_c2_transfer.c
        native/kernel_abi.c native/f32_tensor.c native/o2_optimizer.c)

"${cc}" "${flags[@]}" -O2 "${source[@]}" \
  build/mod5/libeshkol_transformer_mod5.a -lm -o "${scratch}/test"
if ! "${scratch}/test" >"${scratch}/normal.stdout" 2>"${scratch}/normal.stderr"; then
  cat "${scratch}/normal.stderr" >&2
  exit 1
fi
if [[ -s "${scratch}/normal.stderr" ]]; then
  cat "${scratch}/normal.stderr" >&2
  exit 1
fi
cat "${scratch}/normal.stdout"

sanitizers=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
"${cc}" "${flags[@]}" "${sanitizers[@]}" "${source[@]}" \
  native/mod5_primitives_provider.c -lm -o "${scratch}/test-sanitized"
if ! ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
  UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "${scratch}/test-sanitized" >"${scratch}/sanitize.stdout" 2>"${scratch}/sanitize.stderr"; then
  cat "${scratch}/sanitize.stderr" >&2
  exit 1
fi
if [[ -s "${scratch}/sanitize.stderr" ]]; then
  cat "${scratch}/sanitize.stderr" >&2
  exit 1
fi

cmp "${scratch}/normal.stdout" "${scratch}/sanitize.stdout"
grep -Fx 'MOD5 V256 O2 continuation witness PASS' "${scratch}/normal.stdout" >/dev/null
printf 'MOD5 V256 O2 continuation ASan/UBSan/LSan: PASS\n'
