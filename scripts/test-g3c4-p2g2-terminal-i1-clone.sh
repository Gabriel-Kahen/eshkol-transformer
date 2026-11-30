#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

for command in ar cmp comm env git grep nm python3 sha256sum sort timeout xargs; do
  require_command "$command"
done
evidence="${1:-$(project_build_dir)/g3c4-p2g2-terminal-i1-clone-test}"
mkdir -p "$evidence"
evidence="$(cd -- "$evidence" && pwd)"
cd "$PROJECT_ROOT"

host_cc="${CC:-clang}"
if ! command -v "$host_cc" >/dev/null 2>&1; then
  host_cc="$(lock_value supported_cc)"
fi

python3 -B scripts/check-g3c4-p2g2-terminal-i1-clone.py --cc "$host_cc" \
  >"$evidence/static.stdout"
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
  tests.q0.test_python_isolation >"$evidence/q0.stdout" 2>"$evidence/q0.stderr"

host_tmp="$(mktemp -d "$evidence/native-host.XXXXXX")"
trap 'status=$?; if (( status == 0 )); then rm -rf -- "$host_tmp" "${tmp:-}"; else
  printf "P2/G2 detached I1 clone failure retained: %s %s\n" "$host_tmp" "${tmp:-}" >&2; fi' EXIT

native_flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -fvisibility=hidden
  -fstack-protector-all -ffp-contract=off -fexcess-precision=standard -fno-fast-math
  -I include -I native -I src -I src/eshkol_transformer
  -DET_I64_TENSOR_TESTING -DET_I64_TENSOR_STORAGE_QUERY_PRIVATE
  -DET_F32_TENSOR_STORAGE_QUERY_PRIVATE
  -DET_A2_KV_CACHE_TESTING -DET_A2_KV_CACHE_STORAGE_QUERY_PRIVATE
  -DET_A2_KV_CACHE_TERMINAL_WITNESS_PRIVATE)
owner_base=(-DET_G3C4_NATIVE_OWNER_PRIVATE -DET_G3C4_CONTEXT_PRIVATE
  -DET_G3C4_NATIVE_PINS_PRIVATE -DET_G3C4_ACTIVE_CALL_PRIVATE -DET_G3C4_GENERATOR_PRIVATE
  -DET_G3C4_PROMPT_T1_BORROW_PRIVATE -DET_G3C4_PROVIDER_ROUTES_PRIVATE
  -DET_G3C4_FULL_PREFIX_FORWARD_PRIVATE -DET_G3C4_SAMPLER_TRANSPORT_PRIVATE
  -DET_G3C4_TOKEN_FRAME_PRIVATE -DET_G3C4_TOKEN_FORWARD_PRIVATE
  -DET_G3C4_PREFILL3_PRIVATE -DET_G3C4_PREFILL1_PRIVATE -DET_G3C4_PREFILL2_PRIVATE
  -DET_G3C4_PROMPT_PREFILL_PRIVATE -DET_G3C4_OUTPUT_RESERVATION_PRIVATE
  -DET_G3C4_LAST_LOGIT_FRAME_PRIVATE -DET_G3C4_OUTPUT_PREPARE_PRIVATE
  -DET_G3C4_OUTPUT_DECODE_IDS_PRIVATE -DET_G3C4_OUTPUT_TEXT_PRIVATE
  -DET_G3C4_P2_G1_PENDING_PRIVATE -DET_G3C4_P2_G2_FIRST_FRAME_PRIVATE
  -DET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE -DET_G3C4_P2_G2_CARRIER_BRIDGE_PRIVATE
  -DET_G3C4_P2_G2_EOS_FIRST_FRAME_PRIVATE -DET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
  -DET_G3C4_P2_G2_TERMINAL_PRIVATE)
owner_src=src/eshkol_transformer/g3c4_model_owner.c

# Verify exact 3-symbol diff for ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE and
# 0 extra symbols when combining all three call-bound lease macros.
for mode in off clone-on leases-on; do
  macros=("${owner_base[@]}")
  if [[ "$mode" == clone-on || "$mode" == leases-on ]]; then
    macros+=(-DET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE)
  fi
  if [[ "$mode" == leases-on ]]; then
    macros+=(-DET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
      -DET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
      -DET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE)
  fi
  "$host_cc" "${native_flags[@]}" -O2 "${macros[@]}" -c "$owner_src" \
    -o "$host_tmp/owner-$mode.o"
  nm -g --defined-only --format=posix "$host_tmp/owner-$mode.o" |
    awk 'NF >= 2 {print $1}' | LC_ALL=C sort -u >"$evidence/owner-$mode.symbols"
done
comm -3 "$evidence/owner-off.symbols" "$evidence/owner-clone-on.symbols" \
  >"$evidence/clone-symbols.diff"
printf '\tet_g3c4_private_p2g2_terminal_ids_clone_copy_v1\n\tet_g3c4_private_p2g2_terminal_ids_clone_release_v1\n\tet_g3c4_private_p2g2_terminal_ids_clone_v1\n' \
  >"$evidence/clone-symbols.expected"
cmp "$evidence/clone-symbols.expected" "$evidence/clone-symbols.diff"
cmp "$evidence/owner-clone-on.symbols" "$evidence/owner-leases-on.symbols"
if "$host_cc" "${native_flags[@]}" -DET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE \
    -fsyntax-only "$owner_src" >"$evidence/isolated.stdout" 2>"$evidence/isolated.stderr"; then
  printf 'isolated clone feature unexpectedly compiled\n' >&2
  exit 1
fi
grep -F 'logical IDs clone requires terminal output' "$evidence/isolated.stderr" >/dev/null

# Verify Eshkol AOT native bridge compiles strictly as C11 on host.
"$host_cc" "${native_flags[@]}" -O2 -fPIC "${owner_base[@]}" \
  -DET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE \
  -DET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE \
  -DET_G3C4_P2_G2_CALL_A2_READ_PRIVATE \
  -DET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE \
  -DET_G3C4_T1_I1_EXACT_PAIR_PRIVATE \
  -c "$PROJECT_ROOT/tests/g3c4/p2_g2_terminal_i1_clone_native.c" \
  -o "$host_tmp/p2_g2_terminal_i1_clone_native.o" \
  >"$evidence/bridge.compile.stdout" 2>"$evidence/bridge.compile.stderr"
test ! -s "$evidence/bridge.compile.stderr"

native_sources=(src/eshkol_transformer/m3_i64_integration.c
  tests/m3t/kernel_fail_allocator.c native/t1_i64_shell.c
  native/n3k_primitives_provider.c native/g3c4_primitives_provider.c
  native/g3s_sampling_provider.c native/g3n_primitives_provider.c
  native/n2_primitives_provider.c native/a2_kv_cache.c)
native_wraps=(-Wl,--wrap=et_kernel_runtime_dispatch
  -Wl,--wrap=et_i64_tensor_borrow_view_v1
  -Wl,--wrap=et_a2_kv_cache_transaction_view_end_v1
  -Wl,--wrap=et_a2_kv_cache_transaction_abort_v1
  -Wl,--wrap=et_i64_tensor_copy_from_v1
  -Wl,--wrap=et_a2_kv_cache_transaction_commit_v1)

run_native_fixture() {
  local label=$1 source=$2 expected=$3 mode out
  local -a opt
  for mode in normal sanitize; do
    opt=(-O2)
    if [[ "$mode" == sanitize ]]; then
      opt=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
    fi
    out="$label-$mode"
    "$host_cc" "${native_flags[@]}" "${opt[@]}" "$source" "${native_sources[@]}" \
      "${native_wraps[@]}" -lm -o "$host_tmp/$out" \
      >"$evidence/$out.compile.stdout" 2>"$evidence/$out.compile.stderr"
    test ! -s "$evidence/$out.compile.stderr"
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
      "$host_tmp/$out" >"$evidence/$out.stdout" 2>"$evidence/$out.stderr"
    test ! -s "$evidence/$out.stderr"
    grep -E "$expected" "$evidence/$out.stdout" >/dev/null
  done
  "$host_tmp/$label-normal" >"$evidence/$label-repeat.stdout" \
    2>"$evidence/$label-repeat.stderr"
  test ! -s "$evidence/$label-repeat.stderr"
  cmp "$evidence/$label-normal.stdout" "$evidence/$label-repeat.stdout"
  cmp "$evidence/$label-normal.stdout" "$evidence/$label-sanitize.stdout"
}

run_native_fixture i1-clone-adapter \
  tests/g3c4/test_p2_g2_terminal_i1_clone_native.c \
  '^G3-C4 P2/G2 native detached I1 clone adapter PASS: checks=[1-9][0-9]*$'
run_native_fixture ids-clone-predecessor \
  tests/g3c4/test_p2_g2_terminal_ids_clone.c \
  '^G3-C4 P2/G2 logical I1 clone PASS: checks=[1-9][0-9]*$'

if [[ "${HOST_ONLY:-0}" == 1 || "${G3C4_TERMINAL_I1_CLONE_HOST_ONLY:-0}" == 1 ]]; then
  cat "$evidence/static.stdout" \
      "$evidence/i1-clone-adapter-normal.stdout" \
      "$evidence/ids-clone-predecessor-normal.stdout"
  printf 'G3-C4 P2/G2 detached I1 clone host-only evidence: %s\n' "$evidence"
  exit 0
fi

verify_toolchain
cc= cxx=
resolve_provenance_compilers cc cxx \
  "${CC:-$(lock_value supported_cc)}" "${CXX:-$(lock_value supported_cxx)}"
eshkol_runner="$(eshkol_build_dir)/eshkol-run"

closure="$PROJECT_ROOT/native/g3c4_p2g2_terminal_i1_clone_source_closure.txt"
sha256sum "$closure" >"$evidence/closure.sha256"
(cd "$PROJECT_ROOT" && xargs -d '\n' sha256sum -- <"$closure") \
  >"$evidence/source.sha256"
sha256sum "$eshkol_runner" "$cc" "$cxx" >"$evidence/toolchain.sha256"
git log -1 --format='%H %T' >"$evidence/revision.txt"

tmp="$(mktemp -d "$evidence/build.XXXXXX")"

compile_mode() {
  local mode=$1 directory="$tmp/$1" source
  local -a optimization=(-O2) runtime=(env)
  local sanitizer_link=
  if [[ "$mode" == sanitize ]]; then
    optimization=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
    runtime=(env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
                 UBSAN_OPTIONS=halt_on_error=1)
    sanitizer_link='-fsanitize=address,undefined -fno-omit-frame-pointer'
  fi
  mkdir -p "$directory/objects" "$directory/cache"
  local -a common=(-std=c11 -Wall -Wextra -Werror -Wpedantic -fPIC
    -fvisibility=hidden -fno-common -fstack-protector-all -ffp-contract=off
    -fexcess-precision=standard -fno-fast-math
    -I "$PROJECT_ROOT/include" -I "$PROJECT_ROOT/native"
    -I "$PROJECT_ROOT/src" -I "$PROJECT_ROOT/src/eshkol_transformer"
    -I "$(eshkol_source_dir)/inc")
  "$cc" "${common[@]}" "${optimization[@]}" -DET_A2_KV_CACHE_TESTING \
    -DET_A2_KV_CACHE_STORAGE_QUERY_PRIVATE \
    -DET_A2_KV_CACHE_TERMINAL_WITNESS_PRIVATE \
    -DET_I64_TENSOR_TESTING -DET_I64_TENSOR_STORAGE_QUERY_PRIVATE \
    -DET_F32_TENSOR_STORAGE_QUERY_PRIVATE \
    -DET_G3C4_P2_G1_PENDING_PRIVATE -DET_G3C4_P2_G2_FIRST_FRAME_PRIVATE \
    -DET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE \
    -DET_G3C4_P2_G2_CARRIER_BRIDGE_PRIVATE \
    -DET_G3C4_P2_G2_EOS_FIRST_FRAME_PRIVATE \
    -DET_G3C4_P2_G2_SECOND_FRAME_PRIVATE \
    -DET_G3C4_P2_G2_TERMINAL_PRIVATE \
    -DET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE \
    -DET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE \
    -DET_G3C4_P2_G2_CALL_A2_READ_PRIVATE \
    -DET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE \
    -DET_G3C4_T1_I1_EXACT_PAIR_PRIVATE \
    -c "$PROJECT_ROOT/tests/g3c4/p2_g2_terminal_i1_clone_native.c" \
    -o "$directory/objects/output_envelope_native.o"
  "$cc" "${common[@]}" "${optimization[@]}" \
    -c "$PROJECT_ROOT/tests/m3t/kernel_fail_allocator.c" \
    -o "$directory/objects/kernel_fail_allocator.o"
  "$cc" "${common[@]}" "${optimization[@]}" \
    -DET_I2_NATIVE_HELPERS_ONLY -DET_G3C4_I2_CONSTRUCTION_PRIVATE \
    -DET_G3C4_NATIVE_OWNER_PRIVATE \
    -c "$PROJECT_ROOT/native/i2_wave2_package_bridge.c" \
    -o "$directory/objects/i2_native_helpers.o"
  "$cxx" -std=c++17 -Wall -Wextra -Werror -Wpedantic -fPIC \
    -fvisibility=hidden -fno-common -fstack-protector-all \
    "${optimization[@]}" -DET_G3C4_TERMINAL_RETIREMENT_TESTING \
    -I "$(eshkol_source_dir)/inc" -I "$(eshkol_source_dir)/lib/core" \
    -c "$PROJECT_ROOT/tests/g3c4/call_entry_allocation_shim.cpp" \
    -o "$directory/objects/call_entry_allocation_shim.o"
  "$cc" "${common[@]}" "${optimization[@]}" -DET_P1_TRUSTED_BUILD=1 \
    -c "$PROJECT_ROOT/native/p1_identity.c" \
    -o "$directory/objects/p1_identity.o"
  for source in data_io checkpoint_io n3k_primitives_provider \
      g3n_primitives_provider n2_primitives_provider \
      g3c4_primitives_provider g3s_sampling_provider \
      a2_attention_provider a2_kv_cache; do
    "$cc" "${common[@]}" "${optimization[@]}" \
      -DET_A2_KV_CACHE_TESTING -DET_A2_KV_CACHE_STORAGE_QUERY_PRIVATE \
      -DET_A2_KV_CACHE_TERMINAL_WITNESS_PRIVATE \
      -c "$PROJECT_ROOT/native/$source.c" \
      -o "$directory/objects/$source.o"
  done
  "$cc" "${common[@]}" "${optimization[@]}" \
    -DET_G3C4_T1_I1_EXACT_PAIR_PRIVATE -DET_T1_I64_SHELL_TESTING \
    -c "$PROJECT_ROOT/native/t1_i64_shell.c" \
    -o "$directory/objects/t1_i64_shell.o"
  "$cc" "${common[@]}" "${optimization[@]}" -DET_I64_TENSOR_TESTING \
    -DET_G3C4_T1_I1_EXACT_PAIR_PRIVATE \
    -DET_I64_TENSOR_STORAGE_QUERY_PRIVATE -DET_M3_TESTING \
    -c "$PROJECT_ROOT/src/eshkol_transformer/m3_i64_integration.c" \
    -o "$directory/objects/m3_i64_integration.o"
  "$cc" "${common[@]}" "${optimization[@]}" \
    -c "$PROJECT_ROOT/src/eshkol_transformer/m3_model.c" \
    -o "$directory/objects/m3_model.o"
  ar rcsD "$directory/libg3c4_p2g2_terminal_i1_clone.a" "$directory"/objects/*.o
  cat >"$directory/cxx-wrap" <<WRAPPER
#!/usr/bin/env bash
exec $(printf '%q' "$cxx") $sanitizer_link "\$@" \\
  -Wl,--wrap=arena_allocate_vector_with_header \\
  -Wl,--wrap=arena_allocate_with_header \\
  -Wl,--wrap=arena_allocate_cons_with_header \\
  -Wl,--wrap=arena_allocate \\
  -Wl,--wrap=arena_allocate_aligned \\
  -Wl,--wrap=arena_allocate_tensor_with_header \\
  -Wl,--wrap=eshkol_region_write_barrier_checked_v1 \\
  -Wl,--wrap=malloc -Wl,--wrap=eshkol_push_exception_handler \\
  -Wl,--wrap=et_kernel_runtime_dispatch \\
  -Wl,--wrap=et_i64_tensor_borrow_view_v1 \\
  -Wl,--wrap=et_g3c4_private_p2g2_first_frame_carrier_v1 \\
  -Wl,--wrap=et_g3c4_private_p2g2_prefix_commit_v1 \\
  -Wl,--wrap=et_a2_kv_cache_transaction_commit_v1
WRAPPER
  chmod 0500 "$directory/cxx-wrap"
  local fixture prefix expected log
  for fixture in feature-off terminal-i1-clone; do
    prefix=
    source="$PROJECT_ROOT/tests/g3c4/p2_g2_terminal_i1_clone_test.esk"
    expected='^G3-C4 P2/G2 detached I1 clone PASS: checks=[1-9][0-9]*$'
    if [[ "$fixture" == feature-off ]]; then
      prefix=feature-off-
      source="$PROJECT_ROOT/tests/g3c4/p2_g2_terminal_i1_clone_feature_off_test.esk"
      expected='^G3-C4 P2/G2 detached I1 clone off PASS: checks=[1-9][0-9]*$'
    fi
    mkdir -p "$directory/cache/$fixture"
    env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR ESHKOL_JIT_CACHE=0 \
      XDG_CACHE_HOME="$directory/cache/$fixture" \
      ESHKOL_CXX_COMPILER="$directory/cxx-wrap" \
      ESHKOL_LIB_DIR="$PROJECT_ROOT/lib" \
      timeout --foreground --signal=TERM --kill-after=5s 600s \
      "$eshkol_runner" --strict-types --optimize 0 --no-stdlib \
      -I "$PROJECT_ROOT/internal/p1/lib" -I "$PROJECT_ROOT/internal/c1/lib" \
      -I "$PROJECT_ROOT/internal/t1/lib" -I "$PROJECT_ROOT/src" \
      -I "$PROJECT_ROOT/lib" -I "$PROJECT_ROOT/native" \
      -L "$directory" --lib g3c4_p2g2_terminal_i1_clone \
      "$source" -o "$directory/p2g2-$fixture" \
      >"$directory/${prefix}compile.stdout" \
      2>"$directory/${prefix}compile.stderr"
    test ! -s "$directory/${prefix}compile.stderr"
    "${runtime[@]}" ESHKOL_ARENA_POISON=1 \
      timeout --foreground --signal=TERM --kill-after=5s 120s \
      "$directory/p2g2-$fixture" >"$directory/${prefix}run.stdout" \
      2>"$directory/${prefix}run.stderr"
    test ! -s "$directory/${prefix}run.stderr"
    grep -E "$expected" "$directory/${prefix}run.stdout" >/dev/null
    for log in compile.stdout compile.stderr run.stdout run.stderr; do
      cp "$directory/${prefix}$log" "$evidence/$mode-${prefix}$log"
    done
  done
}

compile_mode normal
ESHKOL_ARENA_POISON=1 "$tmp/normal/p2g2-feature-off" \
  >"$evidence/repeat-feature-off-run.stdout" \
  2>"$evidence/repeat-feature-off-run.stderr"
test ! -s "$evidence/repeat-feature-off-run.stderr"
ESHKOL_ARENA_POISON=1 "$tmp/normal/p2g2-terminal-i1-clone" \
  >"$evidence/repeat-run.stdout" 2>"$evidence/repeat-run.stderr"
test ! -s "$evidence/repeat-run.stderr"
compile_mode sanitize
cmp "$evidence/normal-feature-off-run.stdout" \
    "$evidence/repeat-feature-off-run.stdout"
cmp "$evidence/normal-feature-off-run.stdout" \
    "$evidence/sanitize-feature-off-run.stdout"
cmp "$evidence/normal-run.stdout" "$evidence/repeat-run.stdout"
cmp "$evidence/normal-run.stdout" "$evidence/sanitize-run.stdout"
git -C "$PROJECT_ROOT" diff --check
(cd "$PROJECT_ROOT" && sha256sum -c --quiet "$evidence/source.sha256")
cat "$evidence/static.stdout" \
    "$evidence/i1-clone-adapter-normal.stdout" \
    "$evidence/ids-clone-predecessor-normal.stdout" \
    "$evidence/normal-feature-off-run.stdout" \
    "$evidence/normal-run.stdout"
printf 'G3-C4 P2/G2 detached I1 clone evidence: %s\n' "$evidence"
