SHELL := /usr/bin/bash
.SHELLFLAGS := -eu -o pipefail -c

.PHONY: toolchain configure build \
	build-ci-core build-ci-contracts build-ci-checkpoint build-ci-parameters \
	build-ci-tokenizer-byte build-ci-tokenizer-bpe \
	build-ci-tokenizer-bpe-boundary build-ci-dataset \
	test test-after-build test-acceptance-predecessors-after-build \
	test-acceptance-c2-after-build test-ci-core-after-build \
	test-ci-optimizer-after-build \
	test-ci-cli3-after-build \
	test-ci-contracts-after-build test-ci-checkpoint-after-build \
	test-ci-parameters-after-build test-ci-tokenizer-byte-after-build \
	test-ci-tokenizer-bpe-after-build \
	test-ci-tokenizer-bpe-boundary-after-build test-ci-dataset-after-build \
	test-ci-dataset-resources-after-build test-ci-data4-after-build \
	test-ci-tr3-public-after-build test-tr3-public-installed \
	test-ci-g3g-p2g2-after-build test-g3g-p2g2-public \
	test-ci-g3g-manual-after-build test-g3g-manual-public \
	test-ci-wave4-after-build test-wave4-foundations \
	test-ci-wave5-after-build test-wave5-native \
	test-ci-wave5-aot-after-build test-wave5-aot \
	test-doc5-source test-doc5 \
	test-ci-topology \
	test-a0 test-a2 test-b0 test-c1 test-c2 test-c2-codec test-c2-core \
	test-c2-checkpoint-inspect test-c2-checkpoint-load test-c2-checkpoint-save \
	test-c2-checkpoint-operational test-c2-public \
	test-c2-d2-cursor-pair test-c2-format \
	test-c2-model-encode test-c2-o2-encode \
	test-c2-persistence-policy test-c2-training-state-owner \
	test-c2-x1-canonical test-d1 test-d2 test-e3-d2 test-e3-native-frame \
	test-e3-native-parity test-e3-private-package test-e3-private-runtime \
	test-e1 test-e1b \
	test-i1 test-i2 test-i2-native test-k1 test-k2 test-l2 test-l3s test-e3-metrics \
	test-mod5 test-mod5-aot test-mod5-c2 test-mod5-o2-continuation \
	test-mod5-width16-storage-copy \
	test-mp4 test-mp4-mod5 test-mp4-mod5-o2 test-ac4 test-ac4-o2-replay test-ac4-mp4-o2 \
	test-pa4 test-pa4-wider test-pa4-wider-joint test-pa4-wider-m3t test-pa4-wider-m3t-o2 test-pa4-wider-mod5-o2 test-n2 test-n3k \
	test-g3s test-o2 test-tr3-o test-p1 test-p1-native test-python-isolation test-q0 \
	test-reference-formats test-t1 test-t2 test-t2-trainer test-t2-native-corpus test-data4-pipeline \
	test-beam-search test-constrained-decode test-paged-kv test-spec-decode \
	test-paged-kv-model-attention test-paged-kv-mod5-gqa test-paged-kv-constrained-beam \
	test-beam-cd-composition test-beam-cd-live-cpu test-constrained-beam test-spec-paged-witness test-spec-live-model test-spec-mod5-gqa-paged \
	test-data4-quality-t2-d1 test-data4-quality-t2-native \
	build-spec-paged-round test-spec-paged-round \
	test-tr3b test-tr3-c-d2-restore \
	test-tr3-c-i2-restore test-tr3-c-o2-restore test-x1 \
	test-tr3-c-i2-restore-current-main test-tr3-c-o2-restore-current-main \
	smoke smoke-after-build benchmark benchmark-after-build benchmark-attention \
	benchmark-attention-supported test-amd4 test-dist5 test-dist5-mod5 \
	test-dist5-weighted-sgd test-dist5-weighted-o2 test-dist5-ac4-mp4-o2 test-eval5 test-eval5-g3c4-live-mc test-eval5-io5-quant-mod5 \
	test-io5-quant test-io5-quant-mod5-o2-continue clean

toolchain:
	/usr/bin/bash scripts/bootstrap-eshkol.sh

configure:
	/usr/bin/bash scripts/configure.sh

build: configure
	/usr/bin/bash scripts/generate-p1-roots.sh --check
	/usr/bin/bash scripts/build.sh
	/usr/bin/bash scripts/build-a2.sh
	/usr/bin/bash scripts/build-p1-identity.sh
	/usr/bin/bash scripts/build-p1-package.sh
	/usr/bin/bash scripts/build-c1.sh
	/usr/bin/bash scripts/build-t1.sh
	/usr/bin/bash scripts/build-t2.sh
	/usr/bin/bash scripts/build-d2.sh
	/usr/bin/bash scripts/build-c2.sh
	/usr/bin/bash scripts/build-m3t.sh
	/usr/bin/bash scripts/build-m3.sh
	/usr/bin/bash scripts/build-g3n.sh
	/usr/bin/bash scripts/build-g3c4.sh

build-ci-core: configure
	/usr/bin/bash scripts/generate-p1-roots.sh --check
	/usr/bin/bash scripts/compile-smoke.sh "$${BUILD_DIR:-$$(pwd)/build}"
	/usr/bin/bash scripts/build-k1.sh
	/usr/bin/bash scripts/build-l2.sh
	/usr/bin/bash scripts/build-l3s.sh
	/usr/bin/bash scripts/build-e3-metrics.sh
	/usr/bin/bash scripts/build-i1.sh
	/usr/bin/bash scripts/build-a2.sh
	/usr/bin/bash scripts/build-i2.sh
	/usr/bin/bash scripts/build-k2.sh
	/usr/bin/bash scripts/build-n2.sh
	/usr/bin/bash scripts/build-n3k.sh
	/usr/bin/bash scripts/build-g3s.sh
	/usr/bin/bash scripts/build-t2.sh
	/usr/bin/bash scripts/build-d2.sh
	/usr/bin/bash scripts/build-o2.sh
	/usr/bin/bash scripts/build-p1-package.sh

build-ci-contracts: configure
	/usr/bin/bash scripts/build-x1.sh
	/usr/bin/bash scripts/build-d1.sh

build-ci-checkpoint: configure
	/usr/bin/bash scripts/build-c1.sh
	/usr/bin/bash scripts/build-c2.sh

build-ci-parameters: configure

build-ci-tokenizer-byte: configure
	/usr/bin/bash scripts/build-d2.sh

build-ci-tokenizer-bpe: configure

build-ci-tokenizer-bpe-boundary: configure
	/usr/bin/bash scripts/build-d2.sh

build-ci-dataset: configure
	/usr/bin/bash scripts/build-k1.sh
	/usr/bin/bash scripts/build-i1.sh
	/usr/bin/bash scripts/build-d2.sh

test: build
	$(MAKE) test-after-build

test-doc5-source:
	/usr/bin/bash scripts/test-doc5-walkthrough.sh --check-source

test-doc5:
	/usr/bin/bash scripts/test-doc5-walkthrough.sh

# Optional downloaded-binary check; no compiler or default CI dependency.
.PHONY: test-cli3-downloaded-artifact
test-cli3-downloaded-artifact:
	@test -n "$(CLI3_DOWNLOAD_DIR)" -a -n "$(CLI3_EXPECTED_SOURCE)" || \
	  { echo 'set CLI3_DOWNLOAD_DIR and CLI3_EXPECTED_SOURCE' >&2; exit 2; }
	python3 scripts/run-cli3-downloaded-artifact.py \
	  "$(CLI3_DOWNLOAD_DIR)" "$(CLI3_EXPECTED_SOURCE)"

test-after-build:
	/usr/bin/bash scripts/test.sh
	/usr/bin/bash scripts/check_a0_api_contract.sh
	/usr/bin/bash scripts/test-k1.sh
	/usr/bin/bash scripts/test-a2.sh
	/usr/bin/bash scripts/test-l2.sh
	/usr/bin/bash scripts/test-l3s.sh
	/usr/bin/bash scripts/test-e3-metrics.sh
	/usr/bin/bash scripts/test-e3-native-frame.sh
	/usr/bin/bash scripts/test-e3-native-parity.sh
	/usr/bin/bash scripts/test-e1.sh
	/usr/bin/bash scripts/test-e1b.sh
	/usr/bin/bash scripts/test-i1.sh
	/usr/bin/bash scripts/test-i2.sh
	/usr/bin/bash scripts/test-k2.sh
	/usr/bin/bash scripts/test-n2.sh
	/usr/bin/bash scripts/test-n3k.sh
	/usr/bin/bash scripts/test-g3s.sh
	/usr/bin/bash scripts/test-o2.sh
	/usr/bin/bash scripts/test-tr3-o.sh
	/usr/bin/bash scripts/test-x1.sh
	/usr/bin/bash scripts/test-p1.sh
	/usr/bin/bash scripts/test-d1.sh
	/usr/bin/bash scripts/test-d2.sh
	/usr/bin/bash scripts/test-e3-d2.sh
	/usr/bin/bash scripts/test-c1.sh
	/usr/bin/bash scripts/test-c2.sh
	/usr/bin/bash scripts/test-t1.sh
	/usr/bin/bash scripts/test-t2.sh --runtime-only
	/usr/bin/bash scripts/test-t2-boundary.sh
	/usr/bin/bash scripts/test-q0.sh
	/usr/bin/bash scripts/test-m3t.sh
	/usr/bin/bash scripts/test-m3.sh
	/usr/bin/bash scripts/test-tr3b.sh
	/usr/bin/bash scripts/test-g3n.sh
	/usr/bin/bash scripts/test-g3c4.sh
	/usr/bin/bash scripts/test-cli3-ci.sh
	/usr/bin/bash scripts/test-data4-source.sh
	/usr/bin/bash scripts/test-data4-native.sh
	/usr/bin/bash scripts/test-tr3-public-installed-linked.sh --host
	/usr/bin/bash scripts/test-g3g-p2g2-ci.sh --host
	/usr/bin/bash scripts/test-g3g-manual-ci.sh --host
	/usr/bin/bash scripts/test-wave4-foundations-ci.sh
	/usr/bin/bash scripts/test-wave5-native-ci.sh
	/usr/bin/bash scripts/test-wave5-aot-ci.sh

test-acceptance-predecessors-after-build:
	/usr/bin/bash scripts/test.sh
	/usr/bin/bash scripts/check_a0_api_contract.sh
	/usr/bin/bash scripts/test-k1.sh
	/usr/bin/bash scripts/test-a2.sh
	/usr/bin/bash scripts/test-l2.sh
	/usr/bin/bash scripts/test-l3s.sh
	/usr/bin/bash scripts/test-e3-metrics.sh
	/usr/bin/bash scripts/test-e3-native-frame.sh
	/usr/bin/bash scripts/test-e3-native-parity.sh
	/usr/bin/bash scripts/test-e1.sh
	/usr/bin/bash scripts/test-e1b.sh
	/usr/bin/bash scripts/test-i1.sh
	/usr/bin/bash scripts/test-i2.sh
	/usr/bin/bash scripts/test-k2.sh
	/usr/bin/bash scripts/test-n2.sh
	/usr/bin/bash scripts/test-n3k.sh
	/usr/bin/bash scripts/test-g3s.sh
	/usr/bin/bash scripts/test-o2.sh
	/usr/bin/bash scripts/test-tr3-o.sh
	/usr/bin/bash scripts/test-x1.sh
	/usr/bin/bash scripts/test-p1.sh
	/usr/bin/bash scripts/test-d1.sh
	/usr/bin/bash scripts/test-d2.sh
	/usr/bin/bash scripts/test-e3-d2.sh
	/usr/bin/bash scripts/test-c1.sh
	/usr/bin/bash scripts/test-t1.sh
	/usr/bin/bash scripts/test-t2.sh --runtime-only
	/usr/bin/bash scripts/test-t2-boundary.sh
	/usr/bin/bash scripts/test-q0.sh
	/usr/bin/bash scripts/test-m3t.sh
	/usr/bin/bash scripts/test-m3.sh
	/usr/bin/bash scripts/test-tr3b.sh
	/usr/bin/bash scripts/test-g3n.sh
	/usr/bin/bash scripts/test-g3c4.sh
	/usr/bin/bash scripts/test-cli3-ci.sh
	/usr/bin/bash scripts/test-data4-source.sh
	/usr/bin/bash scripts/test-data4-native.sh
	/usr/bin/bash scripts/test-tr3-public-installed-linked.sh --host
	/usr/bin/bash scripts/test-g3g-p2g2-ci.sh --host
	/usr/bin/bash scripts/test-g3g-manual-ci.sh --host
	/usr/bin/bash scripts/test-wave4-foundations-ci.sh
	/usr/bin/bash scripts/test-wave5-native-ci.sh
	/usr/bin/bash scripts/test-wave5-aot-ci.sh

test-acceptance-c2-after-build:
	/usr/bin/bash scripts/test-c2.sh

test-ci-core-after-build:
	/usr/bin/bash scripts/test.sh
	/usr/bin/bash scripts/test-k1.sh
	/usr/bin/bash scripts/test-a2.sh
	/usr/bin/bash scripts/test-l2.sh
	/usr/bin/bash scripts/test-l3s.sh
	/usr/bin/bash scripts/test-e3-metrics.sh
	/usr/bin/bash scripts/test-i1.sh
	/usr/bin/bash scripts/test-i2.sh
	/usr/bin/bash scripts/test-k2.sh
	/usr/bin/bash scripts/test-n2.sh
	/usr/bin/bash scripts/test-n3k.sh
	/usr/bin/bash scripts/test-q0.sh

test-ci-optimizer-after-build:
	/usr/bin/bash scripts/test-o2.sh
	/usr/bin/bash scripts/test-tr3-o.sh

test-ci-cli3-after-build:
	/usr/bin/bash scripts/test-cli3-ci.sh

test-ci-contracts-after-build:
	/usr/bin/bash scripts/check_a0_api_contract.sh
	/usr/bin/bash scripts/test-e1.sh
	/usr/bin/bash scripts/test-e1b.sh
	/usr/bin/bash scripts/test-x1.sh
	/usr/bin/bash scripts/test-d1.sh

test-ci-checkpoint-after-build:
	/usr/bin/bash scripts/test-c1.sh

.PHONY: test-ci-clean-build-after-build test-ci-c2-format-after-build \
	test-ci-c2-state-after-build test-ci-c2-save-after-build \
	test-ci-c2-load-after-build test-ci-c2-public-after-build \
	test-ci-c2-operational-after-build

test-ci-clean-build-after-build:
	$(MAKE) smoke-after-build benchmark-after-build

test-ci-c2-format-after-build:
	/usr/bin/bash scripts/test-c2.sh --group c2-format

test-ci-c2-state-after-build:
	/usr/bin/bash scripts/test-c2.sh --group c2-state

test-ci-c2-save-after-build:
	/usr/bin/bash scripts/test-c2.sh --group c2-save

test-ci-c2-load-after-build:
	/usr/bin/bash scripts/test-c2.sh --group c2-load

test-ci-c2-public-after-build:
	/usr/bin/bash scripts/test-c2.sh --group c2-public

test-ci-c2-operational-after-build:
	/usr/bin/bash scripts/test-c2.sh --group c2-operational

test-ci-parameters-after-build:
	/usr/bin/bash scripts/test-p1.sh

test-ci-tokenizer-byte-after-build:
	/usr/bin/bash scripts/test-t1.sh

test-ci-tokenizer-bpe-after-build:
	/usr/bin/bash scripts/test-t2.sh --runtime-only

test-ci-tokenizer-bpe-boundary-after-build:
	/usr/bin/bash scripts/test-t2-boundary.sh

test-ci-dataset-after-build:
	/usr/bin/bash scripts/test-d2.sh
	/usr/bin/bash scripts/test-e3-d2.sh

test-ci-dataset-resources-after-build:
	/usr/bin/bash scripts/test-d2.sh --phase resources

test-ci-data4-after-build:
	/usr/bin/bash scripts/test-data4-source.sh
	/usr/bin/bash scripts/test-data4-native.sh

test-ci-tr3-public-after-build:
	/usr/bin/bash scripts/test-tr3-public-installed-linked.sh --host

test-tr3-public-installed: configure
	/usr/bin/bash scripts/test-tr3-public-installed-linked.sh --host

test-ci-g3g-p2g2-after-build:
	/usr/bin/bash scripts/test-g3g-p2g2-ci.sh --host

test-g3g-p2g2-public: configure
	/usr/bin/bash scripts/test-g3g-p2g2-ci.sh --host

test-ci-g3g-manual-after-build:
	/usr/bin/bash scripts/test-g3g-manual-ci.sh --host

test-g3g-manual-public: configure
	/usr/bin/bash scripts/test-g3g-manual-ci.sh --host

test-ci-wave4-after-build:
	/usr/bin/bash scripts/test-wave4-foundations-ci.sh

test-wave4-foundations:
	/usr/bin/bash scripts/test-wave4-foundations-ci.sh

test-ci-wave5-after-build:
	/usr/bin/bash scripts/test-wave5-native-ci.sh

test-wave5-native:
	/usr/bin/bash scripts/test-wave5-native-ci.sh

test-ci-wave5-aot-after-build:
	/usr/bin/bash scripts/test-wave5-aot-ci.sh

test-wave5-aot:
	/usr/bin/bash scripts/test-wave5-aot-ci.sh

test-ci-topology:
	/usr/bin/bash scripts/check-ci-topology.sh

test-mp4:
	/usr/bin/bash scripts/test-mp4.sh

test-a0: build
	/usr/bin/bash scripts/check_a0_api_contract.sh

test-a2: build
	/usr/bin/bash scripts/test-a2.sh

test-b0:
	/usr/bin/bash scripts/test-b0.sh

test-mod5:
	/usr/bin/bash scripts/test-mod5.sh

test-mod5-aot:
	/usr/bin/bash scripts/test-mod5-aot.sh

test-mod5-o2-continuation:
	/usr/bin/bash scripts/test-mod5-o2-continuation.sh

test-mod5-width16-storage-copy:
	/usr/bin/bash scripts/test-mod5-width16-storage-copy.sh

test-mod5-c2:
	/usr/bin/bash scripts/test-mod5-c2.sh

test-mp4-mod5:
	/usr/bin/bash scripts/test-mp4-mod5.sh

test-mp4-mod5-o2:
	/usr/bin/bash scripts/test-mp4-mod5-o2.sh

test-ac4:
	/usr/bin/bash scripts/test-ac4.sh

test-ac4-o2-replay:
	/usr/bin/bash scripts/test-ac4-o2-replay.sh

test-ac4-mp4-o2:
	/usr/bin/bash scripts/test-ac4-mp4-o2.sh

test-pa4:
	/usr/bin/bash scripts/test-pa4.sh

test-pa4-wider:
	/usr/bin/bash scripts/test-pa4-wider.sh

test-pa4-wider-joint:
	/usr/bin/bash scripts/test-pa4-wider-joint.sh

test-pa4-wider-m3t:
	/usr/bin/bash scripts/test-pa4-wider-m3t.sh

test-pa4-wider-m3t-o2:
	/usr/bin/bash scripts/test-pa4-wider-m3t-o2.sh

test-pa4-wider-mod5-o2:
	/usr/bin/bash scripts/test-pa4-wider-mod5-o2.sh

test-k1: build
	/usr/bin/bash scripts/test-k1.sh

test-l2: build
	/usr/bin/bash scripts/test-l2.sh

test-e1: configure
	/usr/bin/bash scripts/test-e1.sh

test-e1b: configure
	/usr/bin/bash scripts/test-e1b.sh

test-i1: build
	/usr/bin/bash scripts/test-i1.sh

test-i2: build
	/usr/bin/bash scripts/test-i2.sh

test-i2-native: build-ci-core
	/usr/bin/bash scripts/test-i2-native.sh

test-k2: build
	/usr/bin/bash scripts/test-k2.sh

test-n2: build
	/usr/bin/bash scripts/test-n2.sh

test-n3k: build
	/usr/bin/bash scripts/test-n3k.sh

test-g3s: configure
	/usr/bin/bash scripts/build-k1.sh
	/usr/bin/bash scripts/build-i1.sh
	/usr/bin/bash scripts/build-i2.sh
	/usr/bin/bash scripts/build-g3s.sh
	/usr/bin/bash scripts/test-g3s.sh

test-o2: build
	/usr/bin/bash scripts/test-o2.sh

# Private TR3 successor seam; no public trainer aggregate is built here.
test-tr3-o:
	/usr/bin/bash scripts/test-tr3-o.sh

test-x1: configure
	/usr/bin/bash scripts/test-x1.sh

test-p1: configure
	/usr/bin/bash scripts/test-p1.sh

test-p1-native: configure
	/usr/bin/bash scripts/test-p1-native.sh

test-d1: build
	/usr/bin/bash scripts/test-d1.sh

test-d2: build
	/usr/bin/bash scripts/test-d2.sh

test-tr3-c-d2-restore: configure
	/usr/bin/bash scripts/test-tr3-c-d2-restore.sh

test-tr3-c-i2-restore:
	/usr/bin/bash scripts/test-tr3-c-i2-restore.sh

test-tr3-c-o2-restore:
	/usr/bin/bash scripts/test-tr3-c-o2-restore.sh

test-tr3-c-i2-restore-current-main:
	/usr/bin/bash scripts/test-tr3-c-i2-restore.sh --current-main

test-tr3-c-o2-restore-current-main:
	/usr/bin/bash scripts/test-tr3-c-o2-restore.sh --current-main

test-c1: build
	/usr/bin/bash scripts/test-c1.sh

.PHONY: test-io5
test-io5:
	/usr/bin/bash scripts/test-io5.sh

test-amd4:
	/usr/bin/bash scripts/test-amd4.sh

test-dist5:
	/usr/bin/bash scripts/test-dist5.sh

test-dist5-mod5:
	/usr/bin/bash scripts/test-dist5-mod5.sh

test-dist5-weighted-sgd:
	/usr/bin/bash scripts/test-dist5-weighted-sgd.sh

test-dist5-weighted-o2:
	/usr/bin/bash scripts/test-dist5-weighted-o2.sh

test-dist5-ac4-mp4-o2:
	/usr/bin/bash scripts/test-dist5-ac4-mp4-o2.sh

test-eval5:
	/usr/bin/bash scripts/test-eval5.sh

test-eval5-g3c4-live-mc:
	/usr/bin/bash scripts/test-eval5-g3c4-live-mc.sh

test-eval5-io5-quant-mod5:
	/usr/bin/bash scripts/test-eval5-io5-quant-mod5.sh

test-io5-quant:
	/usr/bin/bash scripts/test-io5-quant.sh

test-io5-quant-mod5-o2-continue:
	/usr/bin/bash scripts/test-io5-quant-mod5-o2-continue.sh

.PHONY: test-io5-gguf test-io5-live-quantized
test-io5-gguf:
	/usr/bin/bash scripts/test-io5-gguf.sh

test-io5-live-quantized:
	/usr/bin/bash scripts/test-io5-live-quantized.sh

# Wave 5 leaf gates (pure-native gates run in wave5-native; Eshkol AOT gates run in wave5-aot).
test-beam-search:
	/usr/bin/bash scripts/test-beam-search.sh

test-constrained-decode:
	/usr/bin/bash scripts/test-constrained-decode.sh

test-paged-kv:
	/usr/bin/bash scripts/test-paged-kv.sh

test-paged-kv-model-attention:
	/usr/bin/bash scripts/test-paged-kv-model-attention.sh

test-paged-kv-mod5-gqa:
	/usr/bin/bash scripts/test-paged-kv-mod5-gqa.sh

test-paged-kv-constrained-beam:
	/usr/bin/bash scripts/test-paged-kv-constrained-beam.sh

test-spec-decode:
	/usr/bin/bash scripts/test-spec-decode.sh

test-beam-cd-composition:
	/usr/bin/bash scripts/test-beam-cd-composition.sh

test-beam-cd-live-cpu:
	/usr/bin/bash scripts/test-beam-cd-live-cpu.sh

test-constrained-beam:
	/usr/bin/bash scripts/test-constrained-beam.sh

test-spec-paged-witness:
	/usr/bin/bash scripts/test-spec-paged-witness.sh
test-spec-live-model:
	/usr/bin/bash scripts/test-spec-live-model.sh

test-spec-mod5-gqa-paged:
	/usr/bin/bash scripts/test-spec-mod5-gqa-paged.sh

build-spec-paged-round:
	/usr/bin/bash scripts/build-spec-paged-round.sh

test-spec-paged-round:
	/usr/bin/bash scripts/test-spec-paged-round.sh

test-data4-quality-t2-d1:
	/usr/bin/bash scripts/test-data4-quality-t2-d1.sh

test-data4-quality-t2-native:
	/usr/bin/bash scripts/test-data4-quality-t2-native.sh

.PHONY: test-io5-gguf-native
test-io5-gguf-native:
	test -n "$${IO5_GGUF_NATIVE_PREFIX:-}"
	python3 -m unittest -v tests.io5.test_gguf_native

test-c2: configure
	/usr/bin/bash scripts/test-c2.sh

test-c2-format:
	/usr/bin/bash scripts/test-c2-format.sh

test-c2-codec:
	/usr/bin/bash scripts/test-c2-codec.sh

test-c2-core:
	/usr/bin/bash scripts/test-c2-core.sh

test-c2-checkpoint-inspect:
	/usr/bin/bash scripts/test-c2-checkpoint-inspect.sh

test-c2-checkpoint-load:
	/usr/bin/bash scripts/test-c2-checkpoint-load.sh

test-c2-checkpoint-save:
	/usr/bin/bash scripts/test-c2-checkpoint-save.sh

test-c2-checkpoint-operational:
	/usr/bin/bash scripts/test-c2-checkpoint-operational.sh

test-c2-public:
	/usr/bin/bash scripts/test-c2-public.sh

test-c2-persistence-policy:
	/usr/bin/bash scripts/test-c2-persistence-policy.sh

test-c2-x1-canonical:
	/usr/bin/bash scripts/test-c2-x1-canonical.sh

test-c2-d2-cursor-pair:
	/usr/bin/bash scripts/test-c2-d2-cursor-pair.sh

test-c2-training-state-owner:
	/usr/bin/bash scripts/test-c2-training-state-owner.sh

test-c2-model-encode:
	/usr/bin/bash scripts/test-c2-model-encode.sh

test-c2-o2-encode:
	/usr/bin/bash scripts/test-c2-o2-encode.sh

test-t1: build
	/usr/bin/bash scripts/test-t1.sh

test-t2: build
	/usr/bin/bash scripts/test-t2.sh

test-t2-trainer:
	/usr/bin/bash scripts/test-t2-trainer.sh

test-t2-native-corpus:
	/usr/bin/bash scripts/test-t2-native-corpus.sh

test-data4-pipeline:
	/usr/bin/bash scripts/test-data4-pipeline.sh

test-q0: build
	/usr/bin/bash scripts/test-q0.sh

test-python-isolation:
	python3 -m unittest -v tests.q0.test_python_isolation

test-reference-formats:
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
		tests.t1.test_reference \
		tests.t2.test_reference

smoke: build
	$(MAKE) smoke-after-build

smoke-after-build:
	/usr/bin/bash scripts/smoke.sh

benchmark: build
	$(MAKE) benchmark-after-build

benchmark-after-build:
	/usr/bin/bash scripts/benchmark.sh

benchmark-attention:
	/usr/bin/bash scripts/benchmark-attention.sh

benchmark-attention-supported:
	/usr/bin/bash scripts/benchmark-attention.sh --supported

clean:
	/usr/bin/bash scripts/clean.sh

.PHONY: test-ci-m3t-after-build test-m3t
test-ci-m3t-after-build:
	/usr/bin/bash scripts/test-m3t.sh

test-m3t: configure
	/usr/bin/bash scripts/ci-build-prerequisites.sh diagnostic-transport
	/usr/bin/bash scripts/test-m3t.sh

.PHONY: test-ci-m3-after-build test-m3 test-tr3b test-e3-native-parity
test-ci-m3-after-build:
	/usr/bin/bash scripts/test-m3.sh
	/usr/bin/bash scripts/test-e3-native-frame.sh
	/usr/bin/bash scripts/test-e3-native-parity.sh
	/usr/bin/bash scripts/test-tr3b.sh

test-m3: configure
	/usr/bin/bash scripts/ci-build-prerequisites.sh model-composition
	/usr/bin/bash scripts/test-m3.sh

test-tr3b: configure
	/usr/bin/bash scripts/test-tr3b.sh

# Focused standalone gate; the CI core consumes its once-built prerequisites.
test-l3s: configure
	/usr/bin/bash scripts/build-k1.sh
	/usr/bin/bash scripts/build-l2.sh
	/usr/bin/bash scripts/build-i1.sh
	/usr/bin/bash scripts/build-i2.sh
	/usr/bin/bash scripts/build-l3s.sh
	/usr/bin/bash scripts/test-l3s.sh

.PHONY: test-ci-g3n-after-build test-g3n
test-ci-g3n-after-build:
	/usr/bin/bash scripts/test-g3n.sh
	/usr/bin/bash scripts/test-g3c4.sh

test-g3n: configure
	/usr/bin/bash scripts/ci-build-prerequisites.sh g3n-forward
	/usr/bin/bash scripts/test-g3n.sh

# Source-only shared layer; no production consumer aggregate is built.
.PHONY: test-m3cg
test-m3cg: configure
	/usr/bin/bash scripts/test-m3cg.sh

.PHONY: test-e3-private-package test-e3-private-runtime
test-e3-private-package: configure
	/usr/bin/bash scripts/build-e3-private.sh
	/usr/bin/bash scripts/test-e3-private-package.sh

test-e3-private-runtime: configure
	/usr/bin/bash scripts/build-e3-private.sh
	/usr/bin/bash scripts/test-e3-private-package.sh
	/usr/bin/bash scripts/test-e3-private-runtime.sh

# Bounded metrics gate shares the canonical numerical prerequisites in CI.
test-e3-metrics: configure
	/usr/bin/bash scripts/build-k1.sh
	/usr/bin/bash scripts/build-l2.sh
	/usr/bin/bash scripts/build-i1.sh
	/usr/bin/bash scripts/build-i2.sh
	/usr/bin/bash scripts/build-l3s.sh
	/usr/bin/bash scripts/build-e3-metrics.sh
	/usr/bin/bash scripts/test-e3-metrics.sh

# Private E3-D2 prerequisite builds its exact test tuple locally.
test-e3-d2: configure
	/usr/bin/bash scripts/test-e3-d2.sh

# Private E3 frame compiles its complete native test tuple directly.
test-e3-native-frame: configure
	/usr/bin/bash scripts/test-e3-native-frame.sh

# Native parity uses the pinned development oracle only to prepare and verify
# test fixtures; the production path remains C-only.
test-e3-native-parity: configure
	/usr/bin/bash scripts/test-e3-native-parity.sh

.PHONY: test-g3c4
test-g3c4: configure
	/usr/bin/bash scripts/ci-build-prerequisites.sh g3n-forward
	/usr/bin/bash scripts/test-g3c4.sh

.PHONY: test-ci-g3s-after-build
test-ci-g3s-after-build:
	/usr/bin/bash scripts/test-g3s.sh
