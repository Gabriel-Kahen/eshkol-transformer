#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
scratch="$(mktemp -d)"
trap 'rm -rf -- "${scratch}"' EXIT
cc="${CC:-clang}"
cxx="${CXX:-clang++}"
common=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
        -fexcess-precision=standard -fno-fast-math -I include)
tests=(
  "greedy:tests/spec_paged/test_spec_paged_round.c"
  "stochastic:tests/spec_paged/test_spec_paged_round_stochastic.c"
)
libs=("${scratch}/libeshkol_transformer_spec_paged_round.a"
      "${scratch}/libeshkol_transformer_spec_decode.a"
      "${scratch}/libeshkol_transformer_paged_kv.a")

bash scripts/build-spec-paged-round.sh "${scratch}"
bash scripts/build-spec-decode.sh "${scratch}"
bash scripts/build-paged-kv.sh "${scratch}"

for entry in "${tests[@]}"; do
  name="${entry%%:*}"
  src="${entry#*:}"
  "${cc}" "${common[@]}" -O2 "${src}" "${libs[@]}" -lm -o "${scratch}/${name}"
  "${scratch}/${name}" > "${scratch}/${name}.normal.out"
  "${cc}" "${common[@]}" -O1 -g -fsanitize=address,undefined \
    -fno-omit-frame-pointer "${src}" native/spec_paged_round.c \
    native/spec_decode.c native/paged_kv.c -lm -o "${scratch}/${name}.san"
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
  UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "${scratch}/${name}.san" > "${scratch}/${name}.san.out"
  cmp "${scratch}/${name}.normal.out" "${scratch}/${name}.san.out"
  cat "${scratch}/${name}.normal.out"
done

"${cxx}" -std=c++17 -Wall -Wextra -Werror -Wpedantic -I include \
  -x c++ -c - -o "${scratch}/header.o" <<'CPP'
#include "eshkol_transformer/spec_paged_round_abi.h"
#include <type_traits>

static_assert(std::is_standard_layout_v<et_spec_paged_round_request_v1>);
static_assert(std::is_standard_layout_v<et_spec_paged_round_stochastic_request_v1>);
static_assert(std::is_standard_layout_v<et_spec_paged_round_result_v1>);

int main() {
  et_spec_paged_round_result_v1 result{};
  auto greedy_status = et_spec_paged_round_greedy_v1(nullptr, &result);
  auto stochastic_status = et_spec_paged_round_stochastic_v1(nullptr, &result);
  return (greedy_status.kind == ET_SPEC_PAGED_ROUND_ERR_ARGUMENT &&
          stochastic_status.kind == ET_SPEC_PAGED_ROUND_ERR_ARGUMENT)
             ? 0
             : 1;
}
CPP
"${cxx}" "${scratch}/header.o" "${libs[@]}" -lm -o "${scratch}/header"
"${scratch}/header"
printf 'SPEC_PAGED_ROUND C++17 linkage and optimized/ASan/UBSan/LSan parity: PASS\n'
