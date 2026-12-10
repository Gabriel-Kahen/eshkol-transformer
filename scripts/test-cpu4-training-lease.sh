#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
verify_toolchain
out=${1:?usage: test-cpu4-training-lease.sh EVIDENCE_DIR}
mkdir "$out"
cc= cxx=
resolve_provenance_compilers cc cxx "$(lock_value supported_cc)" "$(lock_value supported_cxx)"
flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off
  -fexcess-precision=standard -fno-fast-math -fstack-protector-all
  -I "$PROJECT_ROOT/include" -I "$PROJECT_ROOT/native" -I "$PROJECT_ROOT/src")
mkdir "$out/base"
baseline=6e27fae78bdd79c49c6b79a1e4ac480e75568f78
git -C "$PROJECT_ROOT" show "$baseline:src/eshkol_transformer/g3c4_model_owner.c" >"$out/base/g3c4_model_owner.c"
package_policy=g3g-p2g2-public-aggregate
package_native_source="$PROJECT_ROOT/src/eshkol_transformer/g3c4_model_owner.c"
source "$PROJECT_ROOT/scripts/g3g-p2g2-native-flags.sh"
for profile in owner context generator p2g2; do
  macros=()
  case "$profile" in
    context) macros=(-DET_G3C4_CONTEXT_PRIVATE) ;;
    generator) macros=(-DET_G3C4_CONTEXT_PRIVATE -DET_G3C4_NATIVE_PINS_PRIVATE
                      -DET_G3C4_ACTIVE_CALL_PRIVATE -DET_G3C4_GENERATOR_PRIVATE) ;;
    p2g2) macros=("${package_source_flags[@]}") ;;
  esac
  for tree in base current; do
    source="$out/base/g3c4_model_owner.c"
    if [[ "$tree" == current ]]; then source="$PROJECT_ROOT/src/eshkol_transformer/g3c4_model_owner.c"; fi
    "$cc" "${flags[@]}" -I "$PROJECT_ROOT/src/eshkol_transformer" -O2 "${macros[@]}" \
      -c "$source" -o "$out/$tree-$profile.o"
  done
  cmp "$out/base-$profile.o" "$out/current-$profile.o"
done
"$cc" "${flags[@]}" -O2 "${package_source_flags[@]}" -DET_CPU4_TRAINING_PRIVATE \
  -c "$PROJECT_ROOT/src/eshkol_transformer/g3c4_model_owner.c" -o "$out/lease-p2g2.o"
printf 'CPU4 lease feature-off objects match %s: owner, context, generator, P2/G2\n' "$baseline"

clone_flags=(-DET_I64_TENSOR_TESTING -DET_I64_TENSOR_STORAGE_QUERY_PRIVATE
  -DET_F32_TENSOR_STORAGE_QUERY_PRIVATE -DET_CPU4_TRAINING_PRIVATE
  -DET_A2_KV_CACHE_TESTING -DET_A2_KV_CACHE_STORAGE_QUERY_PRIVATE
  -DET_A2_KV_CACHE_TERMINAL_WITNESS_PRIVATE)
clone_sources=(src/eshkol_transformer/m3_i64_integration.c
  tests/m3t/kernel_fail_allocator.c native/t1_i64_shell.c
  native/n3k_primitives_provider.c native/g3c4_primitives_provider.c
  native/g3s_sampling_provider.c native/g3n_primitives_provider.c
  native/n2_primitives_provider.c native/a2_kv_cache.c)
clone_wraps=(-Wl,--wrap=et_kernel_runtime_dispatch
  -Wl,--wrap=et_i64_tensor_borrow_view_v1
  -Wl,--wrap=et_a2_kv_cache_transaction_view_end_v1
  -Wl,--wrap=et_a2_kv_cache_transaction_abort_v1
  -Wl,--wrap=et_i64_tensor_copy_from_v1
  -Wl,--wrap=et_a2_kv_cache_transaction_commit_v1)
lease_sources=("$PROJECT_ROOT/tests/cpu4_lease/test_training_lease.c"
  "$PROJECT_ROOT/tests/m3t/kernel_fail_allocator.c"
  "$PROJECT_ROOT/native/n3k_primitives_provider.c"
  "$PROJECT_ROOT/native/a2_kv_cache.c")
for mode in normal sanitize; do
  extra=(-O2)
  if [[ "$mode" == sanitize ]]; then extra=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer); fi
  "$cc" "${flags[@]}" "${extra[@]}" "${lease_sources[@]}" -lm -o "$out/lease-$mode"
  "$cc" "${flags[@]}" "${extra[@]}" -DET_G3R_CANDIDATE_RETIRE_PRIVATE \
    "${lease_sources[@]}" -lm -o "$out/lease-i2-$mode"
  "$cc" "${flags[@]}" "${extra[@]}" "${clone_flags[@]}" \
    "$PROJECT_ROOT/tests/g3c4/test_p2_g2_terminal_ids_clone.c" \
    "${clone_sources[@]/#/$PROJECT_ROOT/}" "${clone_wraps[@]}" -lm -o "$out/alias-$mode"
  for repeat in 1 2; do
    env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
      timeout --foreground --signal=TERM --kill-after=5s 120s "$out/lease-$mode" \
      >"$out/$mode-$repeat.stdout" 2>"$out/$mode-$repeat.stderr"
    test ! -s "$out/$mode-$repeat.stderr"
    env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
      timeout --foreground --signal=TERM --kill-after=5s 120s "$out/lease-i2-$mode" \
      >"$out/i2-$mode-$repeat.stdout" 2>"$out/i2-$mode-$repeat.stderr"
    test ! -s "$out/i2-$mode-$repeat.stderr"
    env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
      timeout --foreground --signal=TERM --kill-after=5s 120s "$out/alias-$mode" \
      >"$out/alias-$mode-$repeat.stdout" 2>"$out/alias-$mode-$repeat.stderr"
    test ! -s "$out/alias-$mode-$repeat.stderr"
  done
  cmp "$out/$mode-1.stdout" "$out/$mode-2.stdout"
  cmp "$out/i2-$mode-1.stdout" "$out/i2-$mode-2.stdout"
  cmp "$out/alias-$mode-1.stdout" "$out/alias-$mode-2.stdout"
done
cmp "$out/normal-1.stdout" "$out/sanitize-1.stdout"
cmp "$out/i2-normal-1.stdout" "$out/i2-sanitize-1.stdout"
cmp "$out/alias-normal-1.stdout" "$out/alias-sanitize-1.stdout"
cat "$out/normal-1.stdout" "$out/i2-normal-1.stdout" "$out/alias-normal-1.stdout"
