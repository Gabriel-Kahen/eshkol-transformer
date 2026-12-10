#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
out=${1:?usage: test-cpu4-d2-cursor.sh FRESH_EVIDENCE_DIR [host|aot]}
mode=${2:-host}
case "$mode" in
  host) cc=${CC:-clang} ;;
  aot)
    # Run only in the caller's scheduled pinned build slot.
    verify_toolchain
    cc= cxx=
    resolve_provenance_compilers cc cxx "$(lock_value supported_cc)" "$(lock_value supported_cxx)"
    ;;
  *) die 'expected host or aot' ;;
esac
mkdir -m 700 "$out"
out=$(realpath -- "$out")
cd "$PROJECT_ROOT"
fixture="$PROJECT_ROOT/tests/cpu4_d2_cursor"
mkdir "$out/primary" "$out/foreign"
python3 -E -B - "$out" <<'PY_CORPUS'
from pathlib import Path
import sys
from tests.d2.test_resources import write_d1_resource

root = Path(sys.argv[1])
identity = "sha256:eshkol-byte-tokenizer-v1:aabb31f49216963582383a00fd2e85d7c20b658d5bef0e7945344ed6bfe50704"
write_d1_resource(root / "primary", ((3, 197, 3, 41, 7, 2, 9, 5, 1, 4),), fingerprint=identity, vocab=256)
write_d1_resource(root / "foreign", ((3, 198, 3, 41, 7, 2, 9, 5, 1, 4),), fingerprint=identity, vocab=256)
PY_CORPUS
"$cc" --version >"$out/compiler.txt"
flags=(-std=c11 -Wall -Wextra -Werror -Wpedantic -O2 -fPIC -fno-common
  -fstack-protector-all -I "$PROJECT_ROOT/include" -I "$PROJECT_ROOT/native"
  -DET_TR3_C_D2_RESTORE)
sources=(native/d2_native.c native/i64_tensor.c native/kernel_abi.c tests/d2/view_probe.c)
if [[ "$mode" == host ]]; then
  "$cc" "${flags[@]}" -shared -Wl,-z,defs "${sources[@]}" -ldl -o "$out/d2.so" \
    >"$out/compile.stdout" 2>"$out/compile.stderr"
  target=(env GUILE_AUTO_COMPILE=0 guile --no-auto-compile -s "$fixture/host.scm"
    "$PROJECT_ROOT" "$out/d2.so")
  marker=HOST
else
  mkdir "$out/objects" "$out/cache"
  flags+=(-fvisibility=hidden -I "$(eshkol_source_dir)/inc")
  sources+=(native/{f32_tensor,data_io,checkpoint_io,t1_i64_shell,i2_wave2_package_bridge,p1_identity}.c)
  for input in "${sources[@]}"; do
    extra=()
    case "$input" in
      native/i2_wave2_package_bridge.c) extra=(-DET_I2_NATIVE_HELPERS_ONLY) ;;
      native/p1_identity.c) extra=(-DET_P1_TRUSTED_BUILD=1) ;;
    esac
    object="$out/objects/${input//\//_}.o"
    "$cc" "${flags[@]}" "${extra[@]}" -c "$input" -o "$object" \
      >"$object.stdout" 2>"$object.stderr"
  done
  ar rcsD "$out/libcpu4_d2_cursor.a" "$out/objects/"*.o
  eshkol=(env -u ESHKOL_PATH -u ESHKOL_JIT_CACHE_DIR ESHKOL_JIT_CACHE=0
    XDG_CACHE_HOME="$out/cache" ESHKOL_CXX_COMPILER="$cxx" ESHKOL_LIB_DIR="$PROJECT_ROOT/lib"
    timeout --foreground --signal=TERM --kill-after=5s 1200s "$(eshkol_build_dir)/eshkol-run")
  "${eshkol[@]}" --emit-object --emit-depfile "$out/cursor.d" --strict-types --optimize 0 --no-stdlib \
    -I "$PROJECT_ROOT/internal/p1/lib" -I "$PROJECT_ROOT/internal/c1/lib" \
    -I "$PROJECT_ROOT/internal/t2/lib" -I "$PROJECT_ROOT/internal/t1/lib" -I "$PROJECT_ROOT/internal/d2/lib" \
    -I "$PROJECT_ROOT/src" -I "$PROJECT_ROOT/lib" -I "$PROJECT_ROOT/native" -I "$fixture" \
    "$fixture/runtime.esk" -o "$out/cursor.o" >"$out/compile.stdout" 2>"$out/compile.stderr"
  grep -F "$PROJECT_ROOT/internal/t2/lib/transformer/tokenizer_internal.esk" "$out/cursor.d" >/dev/null
  grep -F "$PROJECT_ROOT/internal/d2/lib/d2_dataset.esk" "$out/cursor.d" >/dev/null
  "${eshkol[@]}" --no-stdlib "$out/cursor.o" -L "$out" --lib cpu4_d2_cursor \
    -o "$out/cursor" >"$out/link.stdout" 2>"$out/link.stderr"
  target=(env ESHKOL_ARENA_POISON=1 "$out/cursor")
  marker=ESHKOL
fi
for repeat in 1 2; do
  timeout --foreground --signal=TERM --kill-after=5s 120s "${target[@]}" "$out/primary" "$out/foreign" \
    >"$out/run-$repeat.stdout" 2>"$out/run-$repeat.stderr"
  test ! -s "$out/run-$repeat.stderr"
done
cmp "$out/run-1.stdout" "$out/run-2.stdout"
grep -E "^CPU4 D2 CURSOR PASS $marker checks=[1-9][0-9]*$" "$out/run-1.stdout"
python3 -E -B "$fixture/check_wire.py" "$out/run-1.stdout" "$out/primary/manifest.etm" \
  | tee "$out/oracle.stdout"
