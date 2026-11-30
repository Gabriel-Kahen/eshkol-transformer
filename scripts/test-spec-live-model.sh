#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
scratch="$(mktemp -d)"
trap 'rm -rf -- "${scratch}"' EXIT
cc="${CC:-clang}"
flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
       -fexcess-precision=standard -fno-fast-math -fstack-protector-all
       -I include -I native -I src -I src/eshkol_transformer)
common_sources=(native/kernel_abi.c
                native/n3k_primitives_provider.c native/g3c4_primitives_provider.c
                native/g3s_sampling_provider.c native/g3n_primitives_provider.c
                native/n2_primitives_provider.c native/a2_kv_cache.c
                native/spec_paged_round.c native/spec_decode.c native/paged_kv.c)
tests=(
  "greedy:tests/spec_live/test_spec_live_model.c"
  "stochastic:tests/spec_live/test_spec_live_model_stochastic.c"
)

for entry in "${tests[@]}"; do
  name="${entry%%:*}"
  src="${entry#*:}"
  "${cc}" "${flags[@]}" -O2 "${src}" "${common_sources[@]}" -lm -o "${scratch}/${name}"
  "${scratch}/${name}" > "${scratch}/${name}.normal.out"
  "${scratch}/${name}" > "${scratch}/${name}.repeat.out"
  cmp "${scratch}/${name}.normal.out" "${scratch}/${name}.repeat.out"
  "${cc}" "${flags[@]}" -O1 -g -fsanitize=address,undefined \
    -fno-omit-frame-pointer "${src}" "${common_sources[@]}" -lm -o "${scratch}/${name}.san"
  for run in san san-repeat; do
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
      "${scratch}/${name}.san" > "${scratch}/${name}.${run}.out"
    cmp "${scratch}/${name}.normal.out" "${scratch}/${name}.${run}.out"
  done
  cat "${scratch}/${name}.normal.out"
done
printf 'SPEC5 live model (greedy + stochastic) normal/repeat/ASan/UBSan/LSan parity: PASS\n'
