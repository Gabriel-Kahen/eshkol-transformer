# Installed Public G3-G P2/G2 Multi-Token (1..2 + EOS) Generation Package

Status: implemented and qualified in the pinned `fe9dfd52` Ubuntu 22.04 x86-64 /
LLVM 21.1.8 strict-AOT container. This delivers the separate, localized,
separately-linked installed public `G3-G` `P2/G2` package gate referenced at the
end of [G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md](G3_C4_P2_G2_ESHKOL_TERMINAL_CLOSE_CONTRACT.md)
while keeping the existing `P1/G1` `G3-G`, `G3-G G0`, `G3-G manual`, and `CLI3`
installed packages and `src/eshkol_transformer/g3c4_model_owner.c` at zero drift.

## Package Boundary & Public Surface

- **Archive**: `libeshkol_transformer_g3g_p2g2.a` containing the single
  localized relocatable object `g3g_p2g2_package.o`.
- **Public facade**: `lib/transformer/generation_p2g2.esk` (requiring only
  `transformer.error_consumer`, exporting 13 boxed fixed-arity wrappers over
  `et_e1b_public_g3_p2g2_*_v1`):
  - `p2g2-model-create-seeded` (`seed` -> authentic `diagnostic-c4` P1 module
    compatible with `transformer.module` `module-eval!`, `module-train!`,
    `module-state-dict`, `module-load-state-dict!`, `state-dict-release!`)
  - `p2g2-generator-create` (`model`, `tokenizer`, `config` -> generator;
    activates the package-local P2/G2 ownership gate only inside this installed
    package; accepts `:seed` or a detached 5-slot Philox RNG snapshot from
    `p2g2-generation-result-rng` as `:rng`, releasing its transient native RNG
    owner cleanly before returning)
  - `p2g2-generation-input-create` (`encoded` sealed T1 `[1,2]` tensor -> owned
    P2 input)
  - `p2g2-generator-generate!` (`generator`, `input` -> detached
    `p2g2-facade-result` owner; strictly releases internal terminal outputs
    before publication)
  - `p2g2-generation-result-token-count` (`result` -> `1` or `2`)
  - `p2g2-generation-result-stop-reason` (`result` -> `'eos` or `'max-new-tokens`)
  - `p2g2-generation-result-ids` (`result` -> batched `#(count (1 count) #(id0 ...))`)
  - `p2g2-generation-result-text` (`result` -> `(list bytevector)` of 1 or 2 raw bytes)
  - `p2g2-generation-result-cache-length` (`result` -> `3` or `4`)
  - `p2g2-generation-result-rng` (`result` -> fresh detached 5-slot Philox RNG snapshot)
  - `p2g2-generation-tensor-release!` (`input` -> `#t`, idempotent)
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
  - `nm -g --defined-only g3g_p2g2_package.o` exports exactly the 106 declared
    public symbols (6 `et_e1b_error_*_v1` + 87 M3 base `et_e1b_public_*_v1` + 13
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
  `c890602226fb6c33fbf8dc28860d471b4ae560e5efe25a71f2303634d5e96d4d`) matched all
  9 exact manifests (`defined_symbols` 106, `public_exports` 100,
  `public_strings` 106, `undefined_symbols` 171, `source_closure` 35,
  `native_source_closure` 55, `native_objects` 6, `archive_members` 1,
  `facades` 8), rejected mixed package tuples, and exported zero private/test
  symbols.
- **Public caller closure & API surface**:
  - `tests/g3g_p2g2/compile_api.esk`: depfile closure PASS (5 files, staged
    public facades only), `nm -u compile_api.o` matched all 13
    `et_e1b_public_g3_p2g2_*_v1` symbols with zero private/test symbol leaks.
  - `tests/g3g_p2g2/public_runtime.esk`: depfile closure PASS (6 files, staged
    public facades only).
- **Public AOT runtime (`tests/g3g_p2g2/public_runtime.esk`)**:
  - Normal (`ESHKOL_ARENA_POISON=1`): `G3G-P2G2-PUBLIC-PASS: checks=121`, empty stderr.
  - Repeat (`ESHKOL_ARENA_POISON=1`): byte-identical stdout, empty stderr.
  - ASan/UBSan/LSan (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`,
    `UBSAN_OPTIONS=halt_on_error=1`, `ESHKOL_ARENA_POISON=1`): byte-identical
    stdout (`checks=121`), empty stderr, zero leaks.
  - Covers all 3 multi-token + EOS branches (`1`-token first-EOS `cache=3`,
    `2`-token second-EOS `cache=4`, `2`-token non-EOS `'max-new-tokens`
    `cache=4`) in both `greedy` and `categorical` modes, detached RNG
    continuation (`:rng` snapshot replay parity), detached copy immutability,
    detached survival across `p2g2-generator-close!`, idempotent releases, and
    negative E1 boundary checks (`cause #f`) for forged shells, wrong prompt
    lengths (`0`/`1`/`3`), wrong `:max-new-tokens` (`1`/`3`), invalid `:eos`
    (`256`/`-1`), malformed `:rng`, train-mode model rejection, closed
    generator, released input, and released result accessors.
- **Deterministic rebuild**: two independent fresh container builds produced
  **byte-identical** `libeshkol_transformer_g3g_p2g2.a` archives (both sha256
  `c890602226fb6c33fbf8dc28860d471b4ae560e5efe25a71f2303634d5e96d4d`) and
  identical symbol/export/closure manifests.
- **Repository regression gates**: `make test-python-isolation` (5/5),
  `make test-ci-topology` (PASS), `bash -n` on all new/modified scripts,
  `check-g3g-package.py`, `check-g3g-g0-package.py`, `check-g3g-manual-package.py`,
  `check-g3g-p2g2-package.py`, `check-g3c4-p2g2-terminal-carrier-retirement.py`,
  `check-g3c4-p2g2-terminal-close.py`, `check-g3c4-p2g2-terminal-i1-clone.py`,
  `check-g3c4-p2g2-facade.py`, `tests.g3c4.test_p2_g2_terminal_idle_input` (3/3),
  and `HOST_ONLY=1 CC=clang bash scripts/test-g3c4-p2g2-facade.sh`
  (`checks=2037`) all PASS with zero drift in `g3c4_model_owner.c`,
  `lib/transformer/generation.esk`, `native/g3g_package_*`, `scripts/build-g3g.sh`,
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
    all 13 `et_e1b_public_g3_p2g2_*_v1` symbols and zero `et_e1b_private_*`,
    `et_g3c4_private_*`, `et_g3t_private_*`, `et_g3t_test_*`, or
    `et_cli3_private_*` symbols; `--emit-depfile` passes
    `tests/g3g_p2g2/check_public_closure.py` with 6 source files).
- **CLI contract**:
  - `--help` and `generate-p2g2 --help`: print deterministic usage line to
    stdout, empty stderr, exit `0`.
  - `generate-p2g2 --model-seed N --prompt-hex HHHH --sampling greedy|categorical --seed N --max-new-tokens 2 [--eos none|0..255]`:
    - Strict option parser rejects missing required flags, duplicate flags
      (including duplicate `--eos`), unknown flags, missing option values,
      non-4-hex `--prompt-hex`, invalid `--sampling`, non-`2`
      `--max-new-tokens`, invalid `--eos`, and non-canonical/negative/out-of-range
      `--model-seed` or `--seed` with deterministic stderr diagnostic, empty
      stdout, and exit code `64`.
    - Creates the canonical V256 byte tokenizer, seeds `diagnostic-c4` via
      `p2g2-model-create-seeded`, switches to eval mode via `module-eval!`,
      encodes the 2-byte prompt, runs `p2g2-generator-generate!` under profile
      `'diagnostic-c4-p2g2` (`temperature=1.0`, `top-k=256`, `top-p=1.0`),
      validates result invariants, deterministically releases `result`, `input`,
      and `generator` (including on error), and emits one canonical
      alphabetical-key JSON line to stdout (exit `0`):
      ```json
      {"artifact":"generation-p2g2","cache_length":4,"eos":null,"generated_hex":"1fd1","ids":[31,209],"max_new_tokens":2,"model_seed":11,"prompt_hex":"4142","rng_words":[1,7,0,0],"sampling":"greedy","seed":7,"stop_reason":"max-new-tokens","token_count":2}
      ```
    - On structured E1 `transformer-error?`, emits `category`, `operation`, and
      `message` to stderr (never printing `cause` or internal pointers), empty
      stdout, and exits `2` (`70` for unexpected non-transformer conditions).
- **Qualification command**:
  ```bash
  bash scripts/test-cli3-p2g2-generate.sh --container EVIDENCE_DIR [BUILT_ARTIFACT]
  # or --host when the pinned toolchain is active on the host
  ```
- **Pinned Strict-AOT Qualification Receipt** (`eshkol-checked-promotion-llvm21:20260922`,
  `/home/gabe/.cache/eshkol-fe9dfd52-ubuntu22`, `--network none --memory=6g`):
  - `libeshkol_transformer_g3g_p2g2.a` sha256:
    `c890602226fb6c33fbf8dc28860d471b4ae560e5efe25a71f2303634d5e96d4d`
  - `eshkol-transformer-p2g2` sha256:
    `e3fd9453f9f609372fd0082c9d51551de7a3c5a980817202a58e1f9705ab12e8`
  - `eshkol-transformer-p2g2-sanitize` sha256:
    `642dc2cbfbc2c9745e46036edc76109d83a5f83d8c5399a111f25aa8b5ad521c`
  - Fresh-build and `[BUILT_ARTIFACT]` reuse modes both passed:
    `CLI3-P2G2-GENERATE-PASS: positive=11 negative=31`,
    `G3-G P2/G2 public closure PASS: 6 source files`,
    `G3-G P2/G2 public package source contract: PASS`.
  - Positive matrix (11 cases, each verified byte-identical across **normal**,
    **repeat**, and **ASan/UBSan/LSan** with
    `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`,
    `UBSAN_OPTIONS=halt_on_error=1`, `ESHKOL_ARENA_POISON=1`, empty stderr):
    - `--help` and `generate-p2g2 --help`
    - All 6 multi-token + EOS branches (`model_seed=11`, `prompt_hex=4142`):
      - `greedy` (`seed=7`): `--eos none` (`ids=[31,209]`, `cache_length=4`, `max-new-tokens`, `rng_words=[1,7,0,0]`), `--eos 31` (`ids=[31]`, `cache_length=3`, `eos`, `rng_words=[1,7,0,0]`), `--eos 209` (`ids=[31,209]`, `cache_length=4`, `eos`, `rng_words=[1,7,0,0]`)
      - `categorical` (`seed=19`): `--eos none` (`ids=[175,79]`, `cache_length=4`, `max-new-tokens`, `rng_words=[1,19,2,0]`), `--eos 175` (`ids=[175]`, `cache_length=3`, `eos`, `rng_words=[1,19,1,0]`), `--eos 79` (`ids=[175,79]`, `cache_length=4`, `eos`, `rng_words=[1,19,2,0]`)
    - Default omitted `--eos` parity with `--eos none` in both modes, plus
      uppercase `--prompt-hex 0A0F` normalization and `0` boundary seeds.
  - Negative matrix (31 cases, each verified exit `64`, empty stdout,
    byte-identical usage stderr across **normal** and **ASan/UBSan/LSan**).
  - Existing `P1/G1` `CLI3` (`src/eshkol_transformer/cli.esk`, `native/cli3_*`),
    `g3c4_model_owner.c`, `lib/transformer/generation.esk`, `native/g3g_package_*`,
    and CI topology remain untouched with zero drift.
