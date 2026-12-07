# Installed Public G3-G P2/G2 Multi-Token (1..2 + EOS) Generation Package

Status: implemented and qualified in the pinned `fe9dfd52` Ubuntu 22.04 x86-64 /
LLVM 21.1.8 strict-AOT container. This delivers the separate, localized,
separately-linked installed public `G3-G` `P2/G2` package gate referenced at the
end of [G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md](G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md),
including public `C=4` manual `prefill!` / `decode-step!` support (feature-gated
strictly under `ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE` for the `g3g_p2g2` tuple
only), while keeping the existing `P1/G1` `G3-G`, `G3-G G0`, `G3-G manual`,
`CLI3` installed packages, and feature-off `g3c4_model_owner.c` builds at zero
drift.

## Package Boundary & Public Surface

- **Archive**: `libeshkol_transformer_g3g_p2g2.a` containing the single
  localized relocatable object `g3g_p2g2_package.o`.
- **Public facade**: `lib/transformer/generation_p2g2.esk` (requiring only
  `transformer.error_consumer`, exporting 20 boxed fixed-arity wrappers over
  `et_e1b_public_g3_p2g2_*_v1`):
  - `p2g2-model-create-seeded` (`seed` -> authentic `diagnostic-c4` P1 module
    compatible with `transformer.module` `module-eval!`, `module-train!`,
    `module-state-dict`, `module-load-state-dict!`, `state-dict-release!`)
  - `p2g2-model-save-checkpoint!` (`model`, `path`, `overwrite?` -> `#t`;
    authenticates live idle `diagnostic-c4` model via `g3c4-model-entry-live`,
    extracts state dict, writes atomic SHA-256-checksummed non-executable
    `0600` C1 checkpoint via `c1-checkpoint-save-state-internal!` +
    `i2-checkpoint-codec-internal` + bounded CPU `c1-persistence-policy-internal`
    `(1048576 65536 65536 64 'cpu)`, always releases state dict in cleanup,
    raises public E1 errors with `cause #f`)
  - `p2g2-model-load-checkpoint!` (`model`, `path` -> `#t`; authenticates live
    idle `diagnostic-c4` model, validates and loads C1 checkpoint atomically
    via `c1-checkpoint-load-module-internal!` + `i2-checkpoint-codec-internal` +
    bounded CPU `c1-persistence-policy-internal`, rejecting corrupt checksums,
    wrong shapes such as `[2,4]`, missing paths, or broken ties before mutating
    `model`, raises public E1 errors with `cause #f`)
  - `p2g2-generator-create` (`model`, `tokenizer`, `config` -> generator;
    activates the package-local P2/G2 ownership gate only inside this installed
    package; accepts `:seed` or a detached 5-slot Philox RNG snapshot from
    `p2g2-generation-result-rng` as `:rng`, releasing its transient native RNG
    owner cleanly before returning)
  - `p2g2-generation-input-create` (`encoded` sealed T1 `[1,2]` tensor -> owned
    P2 input)
  - `p2g2-generation-token-input-create` (`token` exact integer `0..255` -> owned
    `i64[1,1]` token input usable by `p2g2-generator-prefill!` and
    `p2g2-generator-decode-step!`, releasable via
    `p2g2-generation-tensor-release!`)
  - `p2g2-generator-generate!` (`generator`, `input` -> detached
    `p2g2-facade-result` owner; strictly releases internal terminal outputs
    before publication)
  - `p2g2-generator-prefill!` (`generator`, `input` (`P=1` or `P=2`) -> detached
    owned `f32[1,256]` logits handle; resets and commits the `C=4` KV cache to
    length `P` and binds the active parameter snapshot atomically)
  - `p2g2-generator-decode-step!` (`generator`, `token-input` (`P=1`) ->
    detached owned `f32[1,256]` logits handle; validates idle cache, parameter
    binding freshness against weight reloads, and committed cache length
    `L in 1..3`, executes the exact 21-role `C=4` single-token forward matching
    `et_g3c4_private_token_forward_v1`, and commits `L -> L + 1` atomically)
  - `p2g2-generation-logits-f32-bits` (`logits` -> fresh detached 256-element
    vector of exact IEEE-754 binary32 uint32 bit words)
  - `p2g2-generator-cache-length` (`generator` -> committed A2 KV cache length
    `0..4`)
  - `p2g2-generation-result-token-count` (`result` -> `1` or `2`)
  - `p2g2-generation-result-stop-reason` (`result` -> `'eos` or `'max-new-tokens`)
  - `p2g2-generation-result-ids` (`result` -> batched `#(count (1 count) #(id0 ...))`)
  - `p2g2-generation-result-text` (`result` -> `(list bytevector)` of 1 or 2 raw bytes)
  - `p2g2-generation-result-cache-length` (`result` -> `3` or `4`)
  - `p2g2-generation-result-rng` (`result` -> fresh detached 5-slot Philox RNG snapshot)
  - `p2g2-generation-tensor-release!` (`input` or `logits` -> `#t`, idempotent)
  - `p2g2-generation-result-release!` (`result` -> `#t`, idempotent)
  - `p2g2-generator-close!` (`generator` -> `#t`, idempotent)
- **Staged public facades (`facades/`)**: 8 canonical public modules
  (`transformer/config.esk`, `transformer/diagnostic_transport.esk`,
  `transformer/error_consumer.esk`, `transformer/error_public.esk`,
  `transformer/generation_p2g2.esk`, `transformer/model.esk`,
  `transformer/module.esk`, `transformer/tokenizer.esk`).
  Ordinary public callers import only `transformer.*` facades and link only
  `-L <artifact> --lib eshkol_transformer_g3g_p2g2`.
- **Symbol localization & isolation**:
  - `nm -g --defined-only g3g_p2g2_package.o` exports exactly the 113 declared
    public symbols (6 `et_e1b_error_*_v1` + 87 M3 base `et_e1b_public_*_v1` + 20
    `et_e1b_public_g3_p2g2_*_v1`) and zero `et_e1b_private_*`,
    `et_g3c4_private_*`, `et_g3t_private_*`, or `et_g3t_test_*` symbols.
  - Zero `*_TESTING` macros are compiled into `g3g_p2g2_package.o`.
  - Four P2/G2 extension closures (`g3c4_p2g2_terminal_carriers_extension.esk`,
    `g3c4_p2g2_terminal_close_extension.esk`,
    `g3c4_p2g2_terminal_i1_clone_extension.esk`,
    `g3c4_p2g2_facade_extension.esk`) bind their top-level lexical closure
    initializer via `(define ...-init (let ... #t))` so Eshkol `--shared-lib`
    `__eshkol_lib_init__` executes them identically to executable AOT mode while
    preserving lexical shadow-proof encapsulation.

## Build & Qualification Commands

- Build installed package (inside pinned toolchain environment):
  ```bash
  bash scripts/build-g3g-p2g2.sh [ARTIFACT_DIR]
  ```
- Static contract check:
  ```bash
  python3 scripts/check-g3g-p2g2-package.py
  ```
- Full pinned container qualification (`--network none --memory=6g`,
  `eshkol-checked-promotion-llvm21:20260922`, `/home/gabe/.cache/eshkol-fe9dfd52-ubuntu22`):
  ```bash
  bash scripts/test-g3g-p2g2-public.sh --container EVIDENCE_DIR
  ```
- Host mode (when pinned toolchain is active in `ESHKOL_BUILD_DIR` / `.deps/eshkol-build`):
  ```bash
  bash scripts/test-g3g-p2g2-public.sh --host EVIDENCE_DIR [BUILT_ARTIFACT]
  ```

## Pinned Strict-AOT Qualification Receipt

Verified in pinned container `eshkol-checked-promotion-llvm21:20260922`
(`f31d1db76958`, Ubuntu 22.04 x86-64, LLVM/Clang 21.1.8, Eshkol `fe9dfd52`,
`eshkol-run` sha256 `55a552fbf25a2c26daf2f951ad4ff0a9259228ba41f88bed70083849444683b2`,
`/usr/bin/clang-21` sha256 `82481792aef943c1750ae5fd71e5a5737212741337debd0fe5d28bd82dd018e9`,
`--network none --memory=6g`):

- **Archive build & manifests**: `libeshkol_transformer_g3g_p2g2.a` (sha256
  `a9ac7c75e6339fa237bfe54e2b8fd8442e7cb24a4afaeb09d7a943c04179b30a`) matched all
  9 exact manifests (`defined_symbols` 113, `public_exports` 107,
  `public_strings` 113, `undefined_symbols` 171, `source_closure` 35,
  `native_source_closure` 55, `native_objects` 6, `archive_members` 1,
  `facades` 8), rejected mixed package tuples, and exported zero private/test
  symbols.
- **Public caller closure & API surface**:
  - `tests/g3g_p2g2/compile_api.esk`: depfile closure PASS (5 files, staged
    public facades only), `nm -u compile_api.o` matched all 20
    `et_e1b_public_g3_p2g2_*_v1` symbols with zero private/test symbol leaks.
  - `tests/g3g_p2g2/public_runtime.esk`: depfile closure PASS (6 files, staged
    public facades only).
- **Public AOT runtime (`tests/g3g_p2g2/public_runtime.esk`)**:
  - Normal (`ESHKOL_ARENA_POISON=1`): `G3G-P2G2-PUBLIC-PASS: checks=243`, empty stderr.
  - Repeat (`ESHKOL_ARENA_POISON=1`): byte-identical stdout, empty stderr.
  - ASan/UBSan/LSan (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`,
    `UBSAN_OPTIONS=halt_on_error=1`, `ESHKOL_ARENA_POISON=1`): byte-identical
    stdout (`checks=243`), empty stderr, zero leaks.
  - Covers all 3 multi-token + EOS branches (`1`-token first-EOS `cache=3`,
    `2`-token second-EOS `cache=4`, `2`-token non-EOS `'max-new-tokens`
    `cache=4`) in both `greedy` and `categorical` modes, detached RNG
    continuation (`:rng` snapshot replay parity), detached copy immutability,
    detached survival across `p2g2-generator-close!`, idempotent releases,
    atomic C1 checkpoint save/overwrite/reload parity (`0600` non-executable,
    zero `.et-c1-*.tmp` leftovers), manual `C=4` `prefill!` / `decode-step!`
    greedy parity (`[31, 209]` via exact binary32 uint32 comparison), `P=2`
    (`0 -> 2 -> 3 -> 4`) and `P=1` (`0 -> 1 -> 2 -> 3 -> 4`) trajectories plus
    capacity-4 rejection, re-prefill reset (`4 -> 1`), detached logits survival
    across generator close and model checkpoint reload, stale-binding rejection
    after weight reload, checkpoint save/reload bit-exact 256-word prefill and
    decode-step logits parity, and negative E1 boundary checks (`cause #f`)
    for forged shells, wrong prompt lengths (`0`/`1`/`3`), wrong
    `:max-new-tokens` (`1`/`3`), invalid `:eos` (`256`/`-1`), malformed `:rng`,
    train-mode model rejection, closed generator, released input, released
    result/logits accessors, decode-before-prefill, `P=2` decode-step
    `shape-mismatch`, out-of-range/non-int token inputs, forged/invalid-path/
    non-boolean checkpoint arguments, existing-file overwrite rejection, missing
    file, and corrupt checkpoint failure atomicity.
- **Deterministic rebuild**: two independent fresh container builds produced
  **byte-identical** `libeshkol_transformer_g3g_p2g2.a` archives (both sha256
  `a9ac7c75e6339fa237bfe54e2b8fd8442e7cb24a4afaeb09d7a943c04179b30a`) and
  identical symbol/export/closure manifests.
- **Repository regression gates**: `make test-python-isolation` (5/5),
  `make test-ci-topology` (PASS), `bash -n` on all modified scripts,
  `check-g3g-package.py`, `check-g3g-g0-package.py`, `check-g3g-manual-package.py`,
  `check-g3g-p2g2-package.py`, `check-g3c4-p2g2-terminal-carrier-retirement.py`,
  `check-g3c4-p2g2-terminal-close.py`, `check-g3c4-p2g2-terminal-i1-clone.py`,
  `check-g3c4-p2g2-facade.py`, the opt-in C1 save/reload static checker,
  `tests.c2.test_handler_order` (11/11), and
  `tests.g3c4.test_p2_g2_terminal_idle_input` (3/3) all PASS with zero drift in
  `g3c4_model_owner.c`, `lib/transformer/generation.esk`, `native/g3g_package_*`,
  `src/eshkol_transformer/cli.esk`, `native/cli3_*`, `scripts/build-g3g.sh`,
  and `scripts/test-g3g-public.sh`.

## Scope & Limitations

- Fixed profile `'diagnostic-c4-p2g2` only (`P=2`, `G=2`, `N=1`, CPU `f32`,
  raw byte V256 tokenizer).
- Existing installed `transformer.generation` (`P1/G1`, `G0`, `manual`) and
  `CLI3` packages remain separate and unmodified.

## Public CLI3 P2/G2 executable

Status: implemented and qualified in the pinned `fe9dfd52` Ubuntu 22.04 x86-64 /
LLVM 21.1.8 strict-AOT container.

- **Entry source**: `src/eshkol_transformer/cli_p2g2.esk` -> native executable
  `eshkol-transformer-p2g2`.
- **Public facade & archive isolation**:
  - Imports ONLY staged public facades from `facades/`: `transformer.config`
    (required to construct the canonical V256 `x1-resolved?` config for
    `tokenizer-byte`), `transformer.generation_p2g2`, `transformer.tokenizer`,
    `transformer.module`, and `transformer.error_consumer`.
  - Links ONLY against `-L <artifact> --lib eshkol_transformer_g3g_p2g2` with
    zero private/internal includes or symbols (`nm -u cli_p2g2.o` references
    all 15 `et_e1b_public_g3_p2g2_*_v1` symbols and zero `et_e1b_private_*`,
    `et_g3c4_private_*`, `et_g3t_private_*`, `et_g3t_test_*`, or
    `et_cli3_private_*` symbols; `--emit-depfile` passes
    `tests/g3g_p2g2/check_public_closure.py` with 6 source files).
- **CLI contract**:
  - `--help`, `generate-p2g2 --help`, and `checkpoint-save-p2g2 --help`: print
    deterministic usage text to stdout, empty stderr, exit `0`.
  - `checkpoint-save-p2g2 --model-seed N --out PATH [--overwrite]`:
    - Constructs a seeded `diagnostic-c4` model via `p2g2-model-create-seeded`,
      saves its 15-path / 14-tensor / 4,768-byte state atomically to a
      SHA-256-checksummed non-executable `0600` C1 checkpoint at `PATH` via
      `p2g2-model-save-checkpoint!` (rejecting existing files without
      `--overwrite`, zero `.et-c1-*.tmp` leftovers), and emits one canonical
      4-key alphabetical JSON line to stdout (exit `0`):
      ```json
      {"artifact":"checkpoint-p2g2","model_seed":11,"overwrite":false,"path":"/path/to/model.etcp"}
      ```
  - `generate-p2g2 (--model-seed N | --checkpoint PATH) --prompt-hex HHHH --sampling greedy|categorical --seed N --max-new-tokens 2 [--eos none|0..255]`:
    - Strict option parser requires **exact mutual exclusion** between
      `--model-seed N` and `--checkpoint PATH` (rejecting both or neither),
      plus missing required flags, duplicate flags (including duplicate `--eos`,
      `--checkpoint`, `--out`, `--overwrite`), unknown flags, empty paths,
      missing option values, non-4-hex `--prompt-hex`, invalid `--sampling`,
      non-`2` `--max-new-tokens`, invalid `--eos`, and non-canonical/negative/
      out-of-range `--model-seed` or `--seed` with deterministic stderr
      diagnostic, empty stdout, and exit code `64`.
    - Creates the canonical V256 byte tokenizer; when `--model-seed N` is
      passed, seeds `diagnostic-c4` with `N`; when `--checkpoint PATH` is
      passed, creates a fresh base `diagnostic-c4` model with seed `0` and
      loads `PATH` atomically via `p2g2-model-load-checkpoint!`; switches to
      eval mode via `module-eval!`, encodes the 2-byte prompt, runs
      `p2g2-generator-generate!` under profile `'diagnostic-c4-p2g2`
      (`temperature=1.0`, `top-k=256`, `top-p=1.0`), validates result
      invariants, deterministically releases `result`, `input`, and `generator`
      (including on error), and emits one canonical 14-key alphabetical JSON
      line to stdout (exit `0`, with `"checkpoint":null` / `"model_seed":N` for
      seeded runs, or `"checkpoint":"..."` / `"model_seed":null` for checkpoint
      runs):
      ```json
      {"artifact":"generation-p2g2","cache_length":4,"checkpoint":null,"eos":null,"generated_hex":"1fd1","ids":[31,209],"max_new_tokens":2,"model_seed":11,"prompt_hex":"4142","rng_words":[1,7,0,0],"sampling":"greedy","seed":7,"stop_reason":"max-new-tokens","token_count":2}
      ```
    - On structured E1 `transformer-error?` (e.g. existing file without
      `--overwrite`, missing file, corrupt checksum, wrong-shape `[2,4]`
      checkpoint), emits `category`, `operation`, and `message` to stderr
      (never printing `cause` or internal pointers), empty stdout, and exits
      `2` (`70` for unexpected non-transformer conditions).
- **Qualification command**:
  ```bash
  bash scripts/test-cli3-p2g2-generate.sh --container EVIDENCE_DIR [BUILT_ARTIFACT]
  # or --host when the pinned toolchain is active on the host
  ```
- **Pinned Strict-AOT Qualification Receipt** (`eshkol-checked-promotion-llvm21:20260922`,
  `/home/gabe/.cache/eshkol-fe9dfd52-ubuntu22`, `--network none --memory=6g`):
  - `libeshkol_transformer_g3g_p2g2.a` sha256:
    `db5f4478757b909af272a9c85f7e93a9fc67370f577ca4a6720c1304cbd30e0d`
  - `eshkol-transformer-p2g2` sha256:
    `39744c78f5efcd42036271e4444e271fecff2a27e09f6ce31db3b20ab9d4aee5`
  - `eshkol-transformer-p2g2-sanitize` sha256:
    `655a2cf5ab41c5b68df4bd4bde0b148eb1b66935c982a387e035ef0b3b3d5fad`
  - Passed against the byte-identical installed archive:
    `CLI3-P2G2-GENERATE-PASS: positive=22 negative=48`,
    `G3-G P2/G2 public closure PASS: 6 source files`,
    `G3-G P2/G2 public package source contract: PASS`.
  - Positive matrix (22 cases, each verified byte-identical across **normal**,
    **repeat**, and **ASan/UBSan/LSan** with
    `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`,
    `UBSAN_OPTIONS=halt_on_error=1`, `ESHKOL_ARENA_POISON=1`, empty stderr):
    - `--help`, `generate-p2g2 --help`, and `checkpoint-save-p2g2 --help`
    - `checkpoint-save-p2g2 --model-seed 11 --out <path>` and `--overwrite`
      (`0600` non-executable checkpoint, zero `.et-c1-*.tmp` leftovers,
      byte-identical checkpoint files across normal/repeat/sanitizer)
    - All 6 multi-token + EOS branches (`model_seed=11`, `prompt_hex=4142`)
      verified BOTH seeded (`--model-seed 11`) AND reloaded in a fresh process
      via `--checkpoint <saved>` (proving base seed `0` differs from seed `11`,
      and reloaded outputs match seeded outputs bit-for-bit across all 6
      branches plus omitted `--eos` default):
      - `greedy` (`seed=7`): `--eos none` (`ids=[31,209]`, `cache_length=4`, `max-new-tokens`, `rng_words=[1,7,0,0]`), `--eos 31` (`ids=[31]`, `cache_length=3`, `eos`, `rng_words=[1,7,0,0]`), `--eos 209` (`ids=[31,209]`, `cache_length=4`, `eos`, `rng_words=[1,7,0,0]`)
      - `categorical` (`seed=19`): `--eos none` (`ids=[175,79]`, `cache_length=4`, `max-new-tokens`, `rng_words=[1,19,2,0]`), `--eos 175` (`ids=[175]`, `cache_length=3`, `eos`, `rng_words=[1,19,1,0]`), `--eos 79` (`ids=[175,79]`, `cache_length=4`, `eos`, `rng_words=[1,19,2,0]`)
    - Uppercase `--prompt-hex 0A0F` normalization and `0` boundary seeds.
  - Negative matrix (48 cases across **normal** and **ASan/UBSan/LSan**, empty
    stdout, byte-identical stderr):
    - 44 usage cases (exit `64`, including `--model-seed` + `--checkpoint`
      conflict, neither supplied, duplicate flags, empty paths, and
      `checkpoint-save-p2g2` validation).
    - 4 structured E1 checkpoint error cases (exit `2`, clean stderr with zero
      `cause` or pointer leaks, zero `.et-c1-*.tmp` leftovers): existing file
      without `--overwrite` (`io`), missing checkpoint file (`io`), bit-flipped
      corrupt checksum (`corrupt-data`), and validly SHA-256-re-signed
      wrong-shape `[2,4]` checkpoint (`shape-mismatch`).
  - Existing `P1/G1` `CLI3` (`src/eshkol_transformer/cli.esk`, `native/cli3_*`),
    `g3c4_model_owner.c`, `lib/transformer/generation.esk`, `native/g3g_package_*`,
    and predecessor pins remain untouched with zero drift.

## Required CI Admission (`g3g-p2g2-public`)

Status: admitted to the required full-coverage CI engine (`.github/workflows/full-coverage.yml`)
and registered across the shared CI topology (25 shared suites, 28 required jobs, 40 full-coverage
commands).

- **Unified CI gate**: `scripts/test-g3g-p2g2-ci.sh [--host|--container] [EVIDENCE_DIR]`
  - In `--host` mode (required Ubuntu 22.04 / LLVM 21.1.8 runner mode):
    - Refuses `ESHKOL_ALLOW_UNSUPPORTED_HOST!=0` fail-closed.
    - Requires zero `docker`, zero `rg`, and zero Python 3.14.6 / PyTorch oracle.
    - Runs `verify_toolchain` and validates the pinned `fe9dfd52` commit
      (`fe9dfd5241a1f4c4f58dee8442f44e4ff95e55b9`) and tree
      (`66c21f7ec19b1b4a42199fa30ed8e0e9727021bf`).
    - Isolates Eshkol AOT caches strictly under `${PROJECT_ROOT}/.deps/eshkol-g3g-p2g2-ci-cache.XXXXXX`
      (never under `/tmp`), removes the cache directory unconditionally in an `EXIT` trap so `.deps`
      is not polluted before `actions/cache`, and fails closed if any compile log reports
      `Ignoring ESHKOL_AOT_MODULE_CACHE_DIR under a forbidden temp root`.
    - Executes `scripts/test-g3g-p2g2-public.sh --host <ev>/g3g` (double-build determinism,
      9 manifests, depfile closure, 0 private leaks, normal/repeat/ASan+UBSan+LSan ->
      `G3G-P2G2-PUBLIC-PASS: checks=243`), then reuses `<ev>/g3g/installed` to execute
      `scripts/test-cli3-p2g2-generate.sh --host <ev>/cli <ev>/g3g/installed` (closure,
      0 private leaks, normal/repeat/ASan+UBSan+LSan including fresh-process C1 checkpoint
      save/reload -> `CLI3-P2G2-GENERATE-PASS: positive=22 negative=48`).
- **Workflow, Makefile, and prerequisite wiring**:
  - `.github/workflows/full-coverage.yml`: matrix entry `suite: g3g-p2g2-public`,
    `test_target: test-ci-g3g-p2g2-after-build`, `timeout: 90` (no PyTorch oracle step).
  - `Makefile`: `test-ci-g3g-p2g2-after-build` and `test-g3g-p2g2-public` targets, plus
    `/usr/bin/bash scripts/test-g3g-p2g2-ci.sh --host` in `test-after-build` and
    `test-acceptance-predecessors-after-build`.
  - `scripts/ci-build-prerequisites.sh`: `g3g-p2g2-public` listed as a zero-canonical-prerequisite
    suite (builds its own test-local installed package).
  - `tests/ci/`: topology, evidence reuse, changed-path selection, build prerequisites, and
    `tests/ci/test_g3g_p2g2_gate.py` unit checks enforce the 25-suite / 40-command fail-closed gate.
- **Simulated Ubuntu 22.04 CI runner qualification receipt** (`eshkol-checked-promotion-llvm21:20260922`,
  `--network none --memory=6g`, failing `rg` and `docker` shims on `PATH`):
  - `tests/ci/test_g3g_p2g2_gate.py`: 7/7 PASS.
  - `bash scripts/test-g3g-p2g2-ci.sh --host /out`: PASS
    (`G3-G P2/G2 deterministic archive: BYTE-IDENTICAL`,
    `G3G-P2G2-PUBLIC-PASS: checks=243`,
    `CLI3-P2G2-GENERATE-PASS: positive=22 negative=48`,
    `G3G-P2G2-CI-PASS: public=243 cli_positive=22 cli_negative=48 evidence=/out`),
    zero `.deps` cache leftovers.
