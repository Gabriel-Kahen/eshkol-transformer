#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

for command in ar cmp env find git grep nm python3 sha256sum sort stat timeout xargs; do
  require_command "$command"
done
evidence="${1:-$(project_build_dir)/g3c4-p2g2-save-reload-test}"
mkdir -p "$evidence"
evidence="$(cd -- "$evidence" && pwd)"
cd "$PROJECT_ROOT"

host_cc="${CC:-clang}"
if ! command -v "$host_cc" >/dev/null 2>&1; then
  host_cc="$(lock_value supported_cc)"
fi

python3 -B scripts/check-g3c4-p2g2-save-reload.py --cc "$host_cc" \
  >"$evidence/static.stdout"
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
  tests.q0.test_python_isolation >"$evidence/q0.stdout" 2>"$evidence/q0.stderr"

host_tmp="$(mktemp -d "$evidence/native-host.XXXXXX")"
trap 'status=$?; if (( status == 0 )); then rm -rf -- "$host_tmp" "${tmp:-}"; else
  printf "P2/G2 save-reload failure retained: %s %s\n" "$host_tmp" "${tmp:-}" >&2; fi' EXIT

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
  -DET_G3C4_P2_G2_TERMINAL_PRIVATE -DET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE)

# Verify unmodified accepted facade bridge compiles cleanly as strict C11 on host.
"$host_cc" "${native_flags[@]}" -O2 -fPIC "${owner_base[@]}" \
  -DET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE \
  -DET_G3C4_P2_G2_CALL_A2_READ_PRIVATE \
  -DET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE \
  -DET_G3C4_T1_I1_EXACT_PAIR_PRIVATE \
  -c "$PROJECT_ROOT/tests/g3c4/p2_g2_facade_native.c" \
  -o "$host_tmp/p2_g2_facade_native.o" \
  >"$evidence/bridge.compile.stdout" 2>"$evidence/bridge.compile.stderr"
test ! -s "$evidence/bridge.compile.stderr"

if [[ "${HOST_ONLY:-0}" == 1 || "${G3C4_P2G2_SAVE_RELOAD_HOST_ONLY:-0}" == 1 ]]; then
  cat "$evidence/static.stdout"
  printf 'G3-C4 P2/G2 save-reload host-only evidence: %s\n' "$evidence"
  exit 0
fi

verify_toolchain
cc= cxx=
resolve_provenance_compilers cc cxx \
  "${CC:-$(lock_value supported_cc)}" "${CXX:-$(lock_value supported_cxx)}"
eshkol_runner="$(eshkol_build_dir)/eshkol-run"

closure="$PROJECT_ROOT/native/g3c4_p2g2_save_reload_source_closure.txt"
sha256sum "$closure" >"$evidence/closure.sha256"
(cd "$PROJECT_ROOT" && xargs -d '\n' sha256sum -- <"$closure") \
  >"$evidence/source.sha256"
sha256sum "$eshkol_runner" "$cc" "$cxx" >"$evidence/toolchain.sha256"
git log -1 --format='%H %T' >"$evidence/revision.txt"

tmp="$(mktemp -d "$evidence/build.XXXXXX")"

verify_checkpoint_permissions() {
  local ckpt_path=$1 workdir=$2
  test -f "$ckpt_path"
  test -s "$ckpt_path"
  test ! -x "$ckpt_path"
  local perms
  perms="$(stat -c '%a' "$ckpt_path")"
  if [[ "$perms" != 600 ]]; then
    printf 'unexpected checkpoint file mode %s for %s (expected 600)\n' \
      "$perms" "$ckpt_path" >&2
    exit 1
  fi
  local leftovers
  leftovers="$(find "$workdir" -maxdepth 1 -name '.et-c1-*.tmp' | wc -l)"
  if (( leftovers != 0 )); then
    printf 'unexpected leftover temp checkpoint files (%d) in %s\n' \
      "$leftovers" "$workdir" >&2
    exit 1
  fi
}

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
  mkdir -p "$directory/objects" "$directory/cache" "$directory/work-inproc" \
    "$directory/work-fresh"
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
    -c "$PROJECT_ROOT/tests/g3c4/p2_g2_facade_native.c" \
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
  ar rcsD "$directory/libg3c4_p2g2_save_reload.a" "$directory"/objects/*.o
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

  env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR ESHKOL_JIT_CACHE=0 \
    XDG_CACHE_HOME="$directory/cache" \
    ESHKOL_CXX_COMPILER="$directory/cxx-wrap" \
    ESHKOL_LIB_DIR="$PROJECT_ROOT/lib" \
    timeout --foreground --signal=TERM --kill-after=5s 600s \
    "$eshkol_runner" --strict-types --optimize 0 --no-stdlib \
    -I "$PROJECT_ROOT/internal/p1/lib" -I "$PROJECT_ROOT/internal/c1/lib" \
    -I "$PROJECT_ROOT/internal/t1/lib" -I "$PROJECT_ROOT/src" \
    -I "$PROJECT_ROOT/lib" -I "$PROJECT_ROOT/native" \
    -L "$directory" --lib g3c4_p2g2_save_reload \
    "$PROJECT_ROOT/tests/g3c4/p2_g2_save_reload_test.esk" \
    -o "$directory/p2g2-save-reload" \
    >"$directory/compile.stdout" \
    2>"$directory/compile.stderr"
  test ! -s "$directory/compile.stderr"

  # 1. In-process witness (initial + trained save/reload + all negative tests).
  "${runtime[@]}" ESHKOL_ARENA_POISON=1 \
    timeout --foreground --signal=TERM --kill-after=5s 120s \
    "$directory/p2g2-save-reload" in-process "$directory/work-inproc" \
    >"$directory/inproc-run.stdout" 2>"$directory/inproc-run.stderr"
  test ! -s "$directory/inproc-run.stderr"
  grep -E '^G3-C4 P2/G2 save-reload in-process PASS: checks=[1-9][0-9]*$' \
    "$directory/inproc-run.stdout" >/dev/null
  verify_checkpoint_permissions \
    "$directory/work-inproc/seed_a_initial.etcp" "$directory/work-inproc"
  verify_checkpoint_permissions \
    "$directory/work-inproc/trained_c4.etcp" "$directory/work-inproc"

  # 2. Fresh-process witness: process 1 saves trained checkpoint & emits
  #    6-case P2/G2 transcript; process 2 starts fresh with seed B, reloads
  #    from disk, runs the exact same 6 cases, and must match byte-for-byte.
  "${runtime[@]}" ESHKOL_ARENA_POISON=1 \
    timeout --foreground --signal=TERM --kill-after=5s 120s \
    "$directory/p2g2-save-reload" save-process "$directory/work-fresh" \
    >"$directory/fresh-save.stdout" 2>"$directory/fresh-save.stderr"
  test ! -s "$directory/fresh-save.stderr"
  verify_checkpoint_permissions \
    "$directory/work-fresh/fresh_trained.etcp" "$directory/work-fresh"
  "${runtime[@]}" ESHKOL_ARENA_POISON=1 \
    timeout --foreground --signal=TERM --kill-after=5s 120s \
    "$directory/p2g2-save-reload" reload-process "$directory/work-fresh" \
    >"$directory/fresh-reload.stdout" 2>"$directory/fresh-reload.stderr"
  test ! -s "$directory/fresh-reload.stderr"
  test "$(wc -l <"$directory/fresh-save.stdout")" -eq 6
  cmp "$directory/fresh-save.stdout" "$directory/fresh-reload.stdout"

  for log in compile.stdout compile.stderr inproc-run.stdout inproc-run.stderr \
      fresh-save.stdout fresh-save.stderr fresh-reload.stdout fresh-reload.stderr; do
    cp "$directory/$log" "$evidence/$mode-$log"
  done
}

compile_mode normal
mkdir -p "$tmp/normal/work-repeat" "$tmp/normal/work-repeat-fresh"
ESHKOL_ARENA_POISON=1 \
  "$tmp/normal/p2g2-save-reload" in-process "$tmp/normal/work-repeat" \
  >"$evidence/repeat-inproc-run.stdout" 2>"$evidence/repeat-inproc-run.stderr"
test ! -s "$evidence/repeat-inproc-run.stderr"
ESHKOL_ARENA_POISON=1 \
  "$tmp/normal/p2g2-save-reload" save-process "$tmp/normal/work-repeat-fresh" \
  >"$evidence/repeat-fresh-save.stdout" 2>"$evidence/repeat-fresh-save.stderr"
test ! -s "$evidence/repeat-fresh-save.stderr"
ESHKOL_ARENA_POISON=1 \
  "$tmp/normal/p2g2-save-reload" reload-process "$tmp/normal/work-repeat-fresh" \
  >"$evidence/repeat-fresh-reload.stdout" 2>"$evidence/repeat-fresh-reload.stderr"
test ! -s "$evidence/repeat-fresh-reload.stderr"
cmp "$evidence/repeat-fresh-save.stdout" "$evidence/repeat-fresh-reload.stdout"

compile_mode sanitize

cmp "$evidence/normal-inproc-run.stdout" "$evidence/repeat-inproc-run.stdout"
cmp "$evidence/normal-inproc-run.stdout" "$evidence/sanitize-inproc-run.stdout"
cmp "$evidence/normal-fresh-save.stdout" "$evidence/repeat-fresh-save.stdout"
cmp "$evidence/normal-fresh-save.stdout" "$evidence/sanitize-fresh-save.stdout"
cmp "$evidence/normal-fresh-save.stdout" "$evidence/sanitize-fresh-reload.stdout"

git -C "$PROJECT_ROOT" diff --check
(cd "$PROJECT_ROOT" && sha256sum -c --quiet "$evidence/source.sha256")
cat "$evidence/static.stdout" \
    "$evidence/normal-inproc-run.stdout" \
    "$evidence/normal-fresh-save.stdout"
printf 'G3-C4 P2/G2 save-reload fresh-process parity PASS: cases=6\n'
printf 'G3-C4 P2/G2 save-reload evidence: %s\n' "$evidence"
