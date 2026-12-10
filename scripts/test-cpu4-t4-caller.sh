#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
out=${1:?usage: test-cpu4-t4-caller.sh FRESH_EVIDENCE_DIR [host|normal|sanitize] [seeded|masked|update]}
mode=${2:-host}
suite=${3:-seeded}
cd "$PROJECT_ROOT"
mkdir -m 700 "$out"
out=$(realpath -- "$out")
shared="$PROJECT_ROOT/tests/cpu4_t4_caller"
flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -fPIC -fno-common
  -ffp-contract=off -fexcess-precision=standard -fno-fast-math -fstack-protector-all
  -I "$PROJECT_ROOT/include" -I "$PROJECT_ROOT/native" -I "$PROJECT_ROOT/src"
  -DET_G3C4_NATIVE_OWNER_PRIVATE -DET_CPU4_TRAINING_PRIVATE -DET_G3R_CANDIDATE_RETIRE_PRIVATE)

fixture="$shared"
oracle="$shared/check.py"
pass_prefix="CPU4 T4 CALLER PASS"
includes=() host_args=() run_args=() extra_sources=()
case "$suite" in
  seeded) ;;
  masked|update)
    fixture="$PROJECT_ROOT/tests/cpu4_masked_caller"
    oracle="$fixture/check_masked.py"
    pass_prefix="CPU4 MASKED CALLER PASS"
    python3 -B scripts/generate-cpu4-d2-borrow-overlay.py "$out/d2"
    flags+=(-DET_CPU4_OBJECTIVE_PRIVATE -DET_D2_NATIVE_TESTING)
    includes=(-I "$out/d2" -I "$PROJECT_ROOT/internal/d2/lib" -I "$PROJECT_ROOT/internal/t2/lib")
    host_args=("$out/d2/cpu4_d2_dataset.esk")
    extra_sources=(native/d2_native.c native/indexed_cross_entropy.c native/l3s_masked_objective_provider.c)
    includes+=(-I "$fixture")
    if [[ "$suite" == update ]]; then
      fixture="$PROJECT_ROOT/tests/cpu4_o2_update"
      oracle="$fixture/check_update.py"
      pass_prefix="CPU4 O2 UPDATE PASS"
      host_args+=(update)
      extra_sources+=(native/o2_optimizer.c native/o2_wave2_package_bridge.c
        tests/cpu4_o2_update/fixture.c)
      flags+=(-DET_TR3_O2_STEP_CLEAR_NATIVE -DET_O2_TESTING)
    fi
    if [[ "$mode" != host ]]; then
      mkdir "$out/corpus"
      python3 -E -B - "$out/corpus" <<'PY_CORPUS'
from pathlib import Path
import sys
from tests.d2.test_resources import write_d1_resource

write_d1_resource(Path(sys.argv[1]), ((3, 3, 41),), vocab=256,
    fingerprint="sha256:eshkol-byte-tokenizer-v1:aabb31f49216963582383a00fd2e85d7c20b658d5bef0e7945344ed6bfe50704")
PY_CORPUS
      run_args=("$out/corpus")
    fi
    ;;
  *) die 'expected seeded, masked or update' ;;
esac

case "$mode" in
  host)
    cc=${CC:-clang}
    "$cc" --version >"$out/compiler.txt"
    if [[ "$suite" != seeded ]]; then extra_sources+=(native/i64_tensor.c); fi
    if [[ "$suite" == update ]]; then
      flags+=(-DET_O2_NATIVE_HELPERS_ONLY -DET_TR3_O2_STEP_CLEAR_BRIDGE)
    fi
    "$cc" "${flags[@]}" -O2 -shared -Wl,-z,defs -DET_CPU4_T4_HOST_TEST \
      src/eshkol_transformer/{m3t_f32_integration,g3c4_model_owner,cpu4_training_transport}.c \
      native/{kernel_abi,n3k_primitives_provider,n2_primitives_provider,a2_attention_provider}.c \
      "${extra_sources[@]}" "$shared/fixture.c" -lm -ldl -o "$out/transport.so" \
      >"$out/compile.stdout" 2>"$out/compile.stderr"
    target=(env GUILE_AUTO_COMPILE=0 guile --no-auto-compile -s "$shared/host.scm"
      "$PROJECT_ROOT" "$out/transport.so" "${host_args[@]}")
    marker=HOST
    ;;
  normal|sanitize)
    # Run AOT only under the caller-held supported build lock.
    verify_toolchain
    cc= cxx=
    resolve_provenance_compilers cc cxx "$(lock_value supported_cc)" "$(lock_value supported_cxx)"
    "$cc" --version >"$out/compiler.txt"
    mkdir "$out/objects" "$out/cache"
    python3 -B scripts/generate-cpu4-p1-binding-overlay.py "$out/p1"
    flags+=(-fvisibility=hidden -I "$(eshkol_source_dir)/inc")
    optimization=(-O2) link_flags=()
    if [[ "$mode" == sanitize ]]; then
      optimization=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
      link_flags=(-fsanitize=address,undefined -fno-omit-frame-pointer)
    fi
    mapfile -t sources <native/cpu4_binding_native_sources.txt
    sources+=(src/eshkol_transformer/cpu4_training_transport.c tests/cpu4_t4_caller/fixture.c
      "${extra_sources[@]}")
    for input in "${sources[@]}"; do
      extra=()
      case "$input" in
        native/i2_wave2_package_bridge.c) extra=(-DET_I2_NATIVE_HELPERS_ONLY -DET_G3C4_I2_CONSTRUCTION_PRIVATE) ;;
        native/p1_identity.c) extra=(-DET_P1_TRUSTED_BUILD=1) ;;
        native/o2_wave2_package_bridge.c) extra=(-DET_O2_NATIVE_HELPERS_ONLY -DET_TR3_O2_STEP_CLEAR_BRIDGE) ;;
      esac
      object="$out/objects/${input//\//_}"
      "$cc" "${flags[@]}" "${optimization[@]}" "${extra[@]}" -MMD -MF "$object.d" \
        -c "$input" -o "$object.o" >"$object.stdout" 2>"$object.stderr"
    done
    ar rcsD "$out/libcpu4_t4_caller.a" "$out"/objects/*.o
    printf '#!/usr/bin/env bash\nexec %q' "$cxx" >"$out/cxx-link"
    if (( ${#link_flags[@]} )); then printf ' %q' "${link_flags[@]}" >>"$out/cxx-link"; fi
    printf ' "$@"\n' >>"$out/cxx-link"
    chmod 0500 "$out/cxx-link"
    eshkol=(env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR ESHKOL_JIT_CACHE=0
      XDG_CACHE_HOME="$out/cache" ESHKOL_CXX_COMPILER="$out/cxx-link" ESHKOL_LIB_DIR="$PROJECT_ROOT/lib"
      timeout --foreground --signal=TERM --kill-after=5s 1200s "$(eshkol_build_dir)/eshkol-run")
    "${eshkol[@]}" --emit-object --emit-depfile "$out/caller.d" --strict-types --optimize 0 --no-stdlib \
      -I "$out/p1" -I "$PROJECT_ROOT/internal/c1/lib" "${includes[@]}" \
      -I "$PROJECT_ROOT/internal/t1/lib" -I "$PROJECT_ROOT/src" -I "$PROJECT_ROOT/lib" \
      -I "$PROJECT_ROOT/native" \
      -I "$fixture" -I "$shared" \
      "$fixture/runtime.esk" -o "$out/caller.o" >"$out/compile.stdout" 2>"$out/compile.stderr"
    grep -F "$out/p1/transformer/module.esk" "$out/caller.d" >/dev/null
    if grep -F "$PROJECT_ROOT/internal/p1/lib/transformer/module.esk" "$out/caller.d"; then
      die 'unexpected ordinary P1 module in the CPU4 caller fixture'
    fi
    if [[ "$suite" != seeded ]]; then
      grep -F "$out/d2/cpu4_d2_dataset.esk" "$out/caller.d" >/dev/null
      grep -F "$PROJECT_ROOT/internal/t2/lib/transformer/tokenizer_internal.esk" "$out/caller.d" >/dev/null
      if grep -F "$PROJECT_ROOT/internal/t1/lib/transformer/tokenizer_internal.esk" "$out/caller.d"; then
        die 'unexpected T1 tokenizer implementation in the CPU4 masked fixture'
      fi
      if grep -F "$PROJECT_ROOT/internal/d2/lib/d2_dataset.esk" "$out/caller.d"; then
        die 'unexpected unguarded D2 source in the CPU4 masked fixture'
      fi
    fi
    "${eshkol[@]}" --no-stdlib "$out/caller.o" -L "$out" --lib cpu4_t4_caller \
      -o "$out/caller" >"$out/link.stdout" 2>"$out/link.stderr"
    target=(env ESHKOL_ARENA_POISON=1 ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
      UBSAN_OPTIONS=halt_on_error=1 "$out/caller" "${run_args[@]}")
    marker=ESHKOL
    ;;
  *) die 'expected host, normal or sanitize' ;;
esac
for repeat in 1 2; do
  timeout --foreground --signal=TERM --kill-after=5s 120s "${target[@]}" \
    >"$out/run-$repeat.stdout" 2>"$out/run-$repeat.stderr"
  test ! -s "$out/run-$repeat.stderr"
done
cmp "$out/run-1.stdout" "$out/run-2.stdout"
grep -E "^$pass_prefix $marker checks=[1-9][0-9]*$" "$out/run-1.stdout"
python3 -E -B "$oracle" "$out/run-1.stdout" | tee "$out/oracle.stdout"
