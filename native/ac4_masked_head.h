#ifndef ESHKOL_TRANSFORMER_AC4_MASKED_HEAD_H
#define ESHKOL_TRANSFORMER_AC4_MASKED_HEAD_H

#include "eshkol_transformer/ac4_checkpointing_abi.h"
#include "eshkol_transformer/kernel_abi.h"

enum {
  ET_AC4_HEAD_TOKENS = 2,
  ET_AC4_HEAD_WIDTH = 4,
  ET_AC4_HEAD_VOCAB = 256,
  ET_AC4_HEAD_RESIDUAL_COUNT = ET_AC4_HEAD_TOKENS * ET_AC4_HEAD_WIDTH,
  ET_AC4_HEAD_WEIGHT_COUNT = ET_AC4_HEAD_VOCAB * ET_AC4_HEAD_WIDTH
};

typedef struct et_ac4_masked_head_input_v1 {
  et_ac4_const_span_v1 residual; /* CPU f32 [1,2,4]. */
  et_ac4_const_span_v1 weight;   /* CPU f32 [256,4], vocabulary-major. */
  const int64_t *targets;       /* CPU i64 [1,2], including masked positions. */
  size_t target_count;
  const uint8_t *mask;          /* CPU bool [1,2], canonical 0 or 1. */
  size_t mask_count;
} et_ac4_masked_head_input_v1;

typedef struct et_ac4_masked_head_result_v1 {
  float numerator, weight, mean;
  float d_residual[ET_AC4_HEAD_RESIDUAL_COUNT];
  float d_weight[ET_AC4_HEAD_WEIGHT_COUNT];
} et_ac4_masked_head_result_v1;

/* Source-private N3K + L2 + L3S composition for the AC4 short MQA residual.
 * The trusted caller owns the three discovered CPU runtimes and keeps them
 * live for the call. The adapter borrows them without allocating a runtime.
 * Both gradients differentiate the numerator. Pass d_residual directly to
 * AC4 and divide accumulated gradients once by the sum of returned weights.
 * The caller owns any tied embedding edge. All storage must be aligned,
 * pairwise disjoint and stable throughout the call. Uses the providers'
 * x86-64 CPU f32 controls. Any error preserves every result byte.
 */
et_kernel_error_category et_ac4_private_masked_head_v1(
    const et_kernel_runtime *linear, const et_kernel_runtime *ce,
    const et_kernel_runtime *masked,
    const et_ac4_masked_head_input_v1 *input,
    et_ac4_masked_head_result_v1 *result);

#endif
