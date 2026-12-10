#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
out=${1:?usage: test-cpu4-training-objective.sh FRESH_EVIDENCE [absent|present] [host|pinned] [L3S_SOURCE]}
profile=${2:-present}
toolchain=${3:-host}
provider=$(realpath -- "${4:-$PROJECT_ROOT/native/l3s_masked_objective_provider.c}")
case "$profile" in
  absent) expect_t4=0 ;;
  present) expect_t4=1 ;;
  *) die 'expected L3S profile absent or present' ;;
esac
case "$toolchain" in
  host) cc=${CC:-clang} ;;
  pinned)
    verify_toolchain
    cc= cxx=
    resolve_provenance_compilers cc cxx "$(lock_value supported_cc)" "$(lock_value supported_cxx)"
    ;;
  *) die 'expected host or pinned' ;;
esac

mkdir -m 700 "$out"
out=$(realpath -- "$out")
"$cc" --version >"$out/compiler.txt"
printf '%s\n' "$provider" >"$out/l3s-source.txt"
git -C "$PROJECT_ROOT" hash-object "$provider" >"$out/l3s-blob.txt"
flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
  -fexcess-precision=standard -fno-fast-math -fstack-protector-all
  -I "$PROJECT_ROOT/include" -I "$PROJECT_ROOT/native" -I "$PROJECT_ROOT/src" -I "$out")

fixture="$PROJECT_ROOT/tests/cpu4_objective"
python3 -E -B "$fixture/reference.py" "$out/reference.h" >"$out/reference.stdout"
python3 -E -B "$fixture/reference.py" "$out/reference-repeat.h" >"$out/reference-repeat.stdout"
cmp "$out/reference.h" "$out/reference-repeat.h"
mkdir "$out/base"
parent=296c7fcb3aee67fb0322378ba27ed5440a1ede43
git -C "$PROJECT_ROOT" show "$parent:src/eshkol_transformer/cpu4_training_transport.c" \
  >"$out/base/cpu4_training_transport.c"
training_flags=(-DET_CPU4_TRAINING_PRIVATE -DET_G3R_CANDIDATE_RETIRE_PRIVATE)
transport="$PROJECT_ROOT/src/eshkol_transformer/cpu4_training_transport.c"
for source in "$out/base/cpu4_training_transport.c" "$transport"; do
  result="$out/training-only.o"
  if [[ "$source" != "$transport" ]]; then result="$out/base-training-only.o"; fi
  "$cc" "${flags[@]}" "${training_flags[@]}" -I "$PROJECT_ROOT/src/eshkol_transformer" \
    -O2 -c "$source" -o "$result"
done
cmp "$out/base-training-only.o" "$out/training-only.o"
"$cc" "${flags[@]}" "${training_flags[@]}" -DET_CPU4_OBJECTIVE_PRIVATE -fvisibility=hidden -O2 \
  -c "$transport" -o "$out/objective-transport.o"
readelf --wide --syms "$out/objective-transport.o" >"$out/objective-symbols.txt"

for mode in normal sanitize; do
  extra=(-O2)
  if [[ "$mode" == sanitize ]]; then
    extra=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
  fi
  "$cc" "${flags[@]}" "${extra[@]}" "-DET_CPU4_OBJECTIVE_EXPECT_T4=$expect_t4" \
    "$fixture/test_objective.c" "$PROJECT_ROOT/tests/m3t/kernel_fail_allocator.c" \
    "$PROJECT_ROOT/native/"{n3k_primitives_provider,n2_primitives_provider,a2_attention_provider}.c \
    "$PROJECT_ROOT/native/"{d2_native,i64_tensor,indexed_cross_entropy}.c "$provider" \
    -lm -ldl -o "$out/objective-$mode"
  for repeat in 1 2; do
    env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
      timeout --foreground --signal=TERM --kill-after=5s 120s "$out/objective-$mode" \
      >"$out/$mode-$repeat.stdout" 2>"$out/$mode-$repeat.stderr"
    test ! -s "$out/$mode-$repeat.stderr"
  done
  cmp "$out/$mode-1.stdout" "$out/$mode-2.stdout"
done
cmp "$out/normal-1.stdout" "$out/sanitize-1.stdout"
cat "$out/normal-1.stdout"
