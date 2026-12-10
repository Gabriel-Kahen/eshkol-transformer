#include "ac4_masked_head.h"

#include "eshkol_transformer/indexed_cross_entropy.h"

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

typedef struct span {
  const void *data;
  size_t bytes, alignment;
} span;

static int valid_span(span s) {
  const uintptr_t address = (uintptr_t)s.data;
  return s.data != NULL && address % s.alignment == 0 &&
         s.bytes <= UINTPTR_MAX - address;
}

static int overlaps(span a, span b) {
  const uintptr_t left = (uintptr_t)a.data;
  const uintptr_t right = (uintptr_t)b.data;
  return left < right + b.bytes && right < left + a.bytes;
}

static et_kernel_error_category validate(
    const et_ac4_masked_head_input_v1 *input,
    et_ac4_masked_head_result_v1 *result) {
  const span descriptor = {input, sizeof(*input),
                           _Alignof(et_ac4_masked_head_input_v1)};
  if (!valid_span(descriptor))
    return ET_KERNEL_ERROR_INVALID_ARGUMENT;
  if (input->residual.count != ET_AC4_HEAD_RESIDUAL_COUNT ||
      input->weight.count != ET_AC4_HEAD_WEIGHT_COUNT ||
      input->target_count != ET_AC4_HEAD_TOKENS ||
      input->mask_count != ET_AC4_HEAD_TOKENS)
    return ET_KERNEL_ERROR_SHAPE_MISMATCH;
  const span spans[] = {
      descriptor,
      {result, sizeof(*result), _Alignof(et_ac4_masked_head_result_v1)},
      {input->residual.data, sizeof(result->d_residual), _Alignof(float)},
      {input->weight.data, sizeof(result->d_weight), _Alignof(float)},
      {input->targets, ET_AC4_HEAD_TOKENS * sizeof(int64_t), _Alignof(int64_t)},
      {input->mask, ET_AC4_HEAD_TOKENS, _Alignof(uint8_t)}};
  for (size_t i = 1; i < COUNT(spans); ++i) {
    if (!valid_span(spans[i]))
      return ET_KERNEL_ERROR_INVALID_ARGUMENT;
    for (size_t j = 0; j < i; ++j)
      if (overlaps(spans[i], spans[j]))
        return ET_KERNEL_ERROR_INVALID_ARGUMENT;
  }
  return ET_KERNEL_ERROR_NONE;
}

static et_kernel_tensor_view_v1 view(const void *data, size_t bytes,
                                    const char *dtype, size_t rank,
                                    const uint64_t *shape) {
  return (et_kernel_tensor_view_v1){
      .struct_size = sizeof(et_kernel_tensor_view_v1),
      .data = (void *)data, .byte_length = bytes, .dtype = dtype,
      .device = "cpu", .layout = ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR,
      .rank = rank, .shape = shape};
}

static et_kernel_error_category dispatch(
    const et_kernel_runtime *runtime, const char *capability,
    const char *operation, size_t rank, const uint64_t *shape,
    size_t ni, const et_kernel_tensor_view_v1 *inputs,
    size_t no, et_kernel_tensor_view_v1 *outputs) {
  const et_kernel_request_v1 request = {
      sizeof(request), operation, "f32", "cpu", rank, shape, 1, {0}};
  const et_kernel_call_v1 call = {
      sizeof(call), capability, &request,
      ni, sizeof(*inputs), ni * sizeof(*inputs), inputs,
      no, sizeof(*outputs), no * sizeof(*outputs), outputs};
  et_kernel_error error;
  return (et_kernel_error_category)et_kernel_runtime_dispatch(runtime, &call,
                                                              &error);
}

#define DISPATCH(runtime, cap, op, shape, inputs, outputs)                     \
  dispatch(runtime, cap, op, COUNT(shape), shape, COUNT(inputs), inputs,        \
           COUNT(outputs), outputs)

et_kernel_error_category et_ac4_private_masked_head_v1(
    const et_kernel_runtime *linear, const et_kernel_runtime *ce,
    const et_kernel_runtime *masked,
    const et_ac4_masked_head_input_v1 *input,
    et_ac4_masked_head_result_v1 *result) {
  if (linear == NULL || ce == NULL || masked == NULL)
    return ET_KERNEL_ERROR_INVALID_ARGUMENT;
  et_kernel_error_category status = validate(input, result);
  if (status != ET_KERNEL_ERROR_NONE)
    return status;

  const uint64_t projection[] = {1, ET_AC4_HEAD_TOKENS, ET_AC4_HEAD_WIDTH,
                                 ET_AC4_HEAD_VOCAB};
  const uint64_t residual[] = {1, ET_AC4_HEAD_TOKENS, ET_AC4_HEAD_WIDTH};
  const uint64_t weight[] = {ET_AC4_HEAD_VOCAB, ET_AC4_HEAD_WIDTH};
  const uint64_t logits_shape[] = {1, ET_AC4_HEAD_TOKENS, ET_AC4_HEAD_VOCAB};
  const uint64_t tokens[] = {1, ET_AC4_HEAD_TOKENS};
  float logits[ET_AC4_HEAD_TOKENS * ET_AC4_HEAD_VOCAB];
  float d_logits[COUNT(logits)];
  float losses[ET_AC4_HEAD_TOKENS], seed[ET_AC4_HEAD_TOKENS];
  et_ac4_masked_head_result_v1 staged = {0};

  et_kernel_tensor_view_v1 head[] = {
      view(input->residual.data, sizeof(staged.d_residual), "f32", 3, residual),
      view(input->weight.data, sizeof(staged.d_weight), "f32", 2, weight)};
  et_kernel_tensor_view_v1 forward[] = {
      view(logits, sizeof(logits), "f32", 3, logits_shape)};
  status = DISPATCH(linear, "n3k.linear", "n3k.linear.forward-no-bias",
                    projection, head, forward);
  if (status != ET_KERNEL_ERROR_NONE)
    return status;

  et_kernel_tensor_view_v1 labels = view(
      input->targets, ET_AC4_HEAD_TOKENS * sizeof(int64_t), "i64", 2, tokens);
  et_kernel_tensor_view_v1 ce_inputs[] = {forward[0], labels};
  et_kernel_tensor_view_v1 ce_losses[] = {
      view(losses, sizeof(losses), "f32", 2, tokens)};
  status = DISPATCH(ce, ET_L2_INDEXED_CROSS_ENTROPY_CAPABILITY,
                    ET_L2_INDEXED_CROSS_ENTROPY_FORWARD, logits_shape,
                    ce_inputs, ce_losses);
  if (status != ET_KERNEL_ERROR_NONE)
    return status;

  et_kernel_tensor_view_v1 mask[] = {
      view(input->mask, ET_AC4_HEAD_TOKENS, "bool", 2, tokens)};
  et_kernel_tensor_view_v1 reduce[] = {ce_losses[0], mask[0]};
  et_kernel_tensor_view_v1 metrics[] = {
      view(&staged.numerator, sizeof(float), "f32", 0, NULL),
      view(&staged.weight, sizeof(float), "f32", 0, NULL),
      view(&staged.mean, sizeof(float), "f32", 0, NULL)};
  status = DISPATCH(masked, "l3s.masked-objective",
                    "l3s.masked-objective.reduce.bool", tokens, reduce, metrics);
  if (status != ET_KERNEL_ERROR_NONE)
    return status;
  et_kernel_tensor_view_v1 upstream[] = {
      view(seed, sizeof(seed), "f32", 2, tokens)};
  status = DISPATCH(masked, "l3s.masked-objective",
                    "l3s.masked-objective.numerator-seed.bool", tokens, mask,
                    upstream);
  if (status != ET_KERNEL_ERROR_NONE)
    return status;

  et_kernel_tensor_view_v1 ce_backward[] = {forward[0], labels, upstream[0]};
  et_kernel_tensor_view_v1 adjoint[] = {
      view(d_logits, sizeof(d_logits), "f32", 3, logits_shape)};
  status = DISPATCH(ce, ET_L2_INDEXED_CROSS_ENTROPY_CAPABILITY,
                    ET_L2_INDEXED_CROSS_ENTROPY_BACKWARD, logits_shape,
                    ce_backward, adjoint);
  if (status != ET_KERNEL_ERROR_NONE)
    return status;
  et_kernel_tensor_view_v1 head_backward[] = {head[0], head[1], adjoint[0]};
  et_kernel_tensor_view_v1 gradients[] = {
      view(staged.d_residual, sizeof(staged.d_residual), "f32", 3, residual),
      view(staged.d_weight, sizeof(staged.d_weight), "f32", 2, weight)};
  status = DISPATCH(linear, "n3k.linear", "n3k.linear.backward-no-bias",
                    projection, head_backward, gradients);
  if (status == ET_KERNEL_ERROR_NONE)
    *result = staged;
  return status;
}
