/* Included by the private CPU4 training transport. Numerical work stays in K1. */
#include "eshkol_transformer/indexed_cross_entropy.h"
#include "eshkol_transformer/l3s_masked_objective_abi.h"

enum {
  C4O_TOKENS = 4,
  C4O_INDEX_BYTES = C4O_TOKENS * sizeof(int64_t),
  C4O_MASK_BYTES = C4O_TOKENS,
  C4O_OBSERVATION_BYTES = 3 * sizeof(uint32_t)
};

static int c4o_disjoint(void *lease, const void *header, size_t bytes) {
  const size_t extent = sizeof(int64_t) + bytes;
  if (!header || (uintptr_t)header > UINTPTR_MAX - extent)
    return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);
  if (c4t_cerror(et_g3c4_training_span_disjoint_internal(lease, header, extent)))
    return (int)c4t_category;
  for (const c4t_record *r = c4t_registry; r; r = r->next)
    if (c4t_overlap(header, extent, r, r->extent))
      return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);
  if (et_f32_tensor_private_owned_span_overlap_v1(header, extent))
    return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);
  return 0;
}

static unsigned char *c4o_payload(void *header, size_t bytes) {
  int64_t length;
  memcpy(&length, header, sizeof(length));
  if (length != (int64_t)bytes) {
    c4t_bad(ET_M3T_SHAPE_MISMATCH, ET_M3T_CODE_SHAPE);
    return NULL;
  }
  return (unsigned char *)header + sizeof(length);
}

static void c4o_put_le(unsigned char *destination, uint64_t word, size_t bytes) {
  for (size_t i = 0; i < bytes; i++)
    destination[i] = (unsigned char)(word >> (8 * i));
}

static uint64_t c4o_index(const unsigned char *bytes) {
  uint64_t word = 0;
  for (size_t i = 0; i < sizeof(word); i++)
    word |= (uint64_t)bytes[i] << (8 * i);
  return word;
}

/* Negative for malformed masks. A detached D2 copy may contain no active token. */
static int c4o_mask_count(const unsigned char mask[C4O_MASK_BYTES]) {
  int count = 0;
  for (size_t i = 0; i < C4O_TOKENS; i++) {
    if (mask[i] > 1)
      return -1;
    count += mask[i];
  }
  return count;
}

int64_t et_cpu4_private_batch_copy_v1(void *lease, const et_kernel_tensor_view_v1 *view,
                                      void *bytes, int64_t kind) {
  c4t_clear();
  if (kind < 0 || kind > 2)
    return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_SELECTOR);
  const int is_mask = kind == 2;
  const char *dtype = is_mask ? "bool" : "i64";
  const size_t count = is_mask ? C4O_MASK_BYTES : C4O_INDEX_BYTES;
  const size_t extent = sizeof(int64_t) + count;
  const size_t shape_bytes = sizeof(c4t_ids_shape);
  if (c4o_disjoint(lease, bytes, count))
    return c4t_category;
  if (!view || (uintptr_t)view > UINTPTR_MAX - ET_KERNEL_TENSOR_VIEW_V1_0_SIZE ||
      (uintptr_t)view % _Alignof(et_kernel_tensor_view_v1))
    return c4t_bad(ET_M3T_SHAPE_MISMATCH, ET_M3T_CODE_SHAPE);
  if (c4t_overlap(bytes, extent, view, ET_KERNEL_TENSOR_VIEW_V1_0_SIZE))
    return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);
  if (view->struct_size < ET_KERNEL_TENSOR_VIEW_V1_0_SIZE || view->rank != 2 || !view->shape ||
      (uintptr_t)view->shape > UINTPTR_MAX - shape_bytes ||
      (uintptr_t)view->shape % _Alignof(uint64_t) || view->byte_length != count ||
      !view->data || (uintptr_t)view->data > UINTPTR_MAX - count)
    return c4t_bad(ET_M3T_SHAPE_MISMATCH, ET_M3T_CODE_SHAPE);
  if (c4t_overlap(bytes, extent, view->shape, shape_bytes) ||
      c4t_overlap(bytes, extent, view->data, count))
    return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);
  if (memcmp(view->shape, c4t_ids_shape, shape_bytes) != 0)
    return c4t_bad(ET_M3T_SHAPE_MISMATCH, ET_M3T_CODE_SHAPE);
  if (!view->dtype || strcmp(view->dtype, dtype))
    return c4t_fail(1, ET_KERNEL_ERROR_DTYPE_MISMATCH, ET_KERNEL_CODE_INVALID_BUFFER);
  if (!view->device || strcmp(view->device, "cpu"))
    return c4t_fail(1, ET_KERNEL_ERROR_DEVICE_MISMATCH, ET_KERNEL_CODE_INVALID_BUFFER);
  if (c4t_overlap(bytes, extent, view->dtype, strlen(dtype) + 1) ||
      c4t_overlap(bytes, extent, view->device, sizeof("cpu")))
    return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);
  if (view->layout != ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR || view->offset_bytes ||
      (!is_mask && (uintptr_t)view->data % _Alignof(int64_t)))
    return c4t_fail(1, ET_KERNEL_ERROR_NONCONTIGUOUS, ET_KERNEL_CODE_INVALID_BUFFER);
  unsigned char *out = c4o_payload(bytes, count);
  if (!out)
    return c4t_category;

  if (is_mask) {
    if (c4o_mask_count(view->data) < 0)
      return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_SHAPE);
    memcpy(out, view->data, count);
  } else {
    int64_t indices[C4O_TOKENS];
    memcpy(indices, view->data, sizeof(indices));
    for (size_t i = 0; i < C4O_TOKENS; i++)
      if (indices[i] < 0 || indices[i] >= 256)
        return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_SHAPE);
    for (size_t i = 0; i < C4O_TOKENS; i++)
      c4o_put_le(out + i * sizeof(int64_t), (uint64_t)indices[i], sizeof(int64_t));
  }
  return 0;
}

static int c4o_dispatch(const et_kernel_runtime *runtime, const char *capability,
                        const char *operation, size_t rank, const uint64_t *shape,
                        const et_kernel_tensor_view_v1 *inputs, size_t input_count,
                        et_kernel_tensor_view_v1 *outputs, size_t output_count) {
  et_kernel_request_v1 request = {sizeof(request), operation, "f32", "cpu", rank,
                                  shape,           1,         {0}};
  et_kernel_call_v1 call = {sizeof(call),     capability,
                            &request,         input_count,
                            sizeof(*inputs),  input_count * sizeof(*inputs),
                            inputs,           output_count,
                            sizeof(*outputs), output_count * sizeof(*outputs),
                            outputs};
  et_kernel_error error;
  return c4t_kerror(et_kernel_runtime_dispatch(runtime, &call, &error), &error);
}

static int c4o_evaluate(et_kernel_tensor_view_v1 logits, int64_t targets[C4O_TOKENS],
                        unsigned char mask[C4O_MASK_BYTES], float observation[3],
                        float gradient[1024]) {
  et_kernel_runtime *l2 = NULL, *l3s = NULL;
  et_kernel_error error;
  int rc = c4t_kerror(
      et_kernel_runtime_discover(
          c4t_resolver, (void *)et_l2_indexed_cross_entropy_provider_v1(), &l2, &error),
      &error);
  if (rc)
    goto done;
  rc = c4t_kerror(et_kernel_runtime_discover(c4t_resolver, (void *)et_l3s_kernel_provider_v1(),
                                             &l3s, &error),
                  &error);
  if (rc)
    goto done;

  float losses[C4O_TOKENS], upstream[C4O_TOKENS];
  et_kernel_tensor_view_v1 target_view =
      c4t_view(targets, C4O_INDEX_BYTES, "i64", 2, c4t_ids_shape);
  et_kernel_tensor_view_v1 loss_view =
      c4t_view(losses, sizeof(losses), "f32", 2, c4t_ids_shape);
  et_kernel_tensor_view_v1 l2_forward[] = {logits, target_view};
  rc = c4o_dispatch(l2, ET_L2_INDEXED_CROSS_ENTROPY_CAPABILITY,
                    ET_L2_INDEXED_CROSS_ENTROPY_FORWARD, 3, c4t_logits_shape, l2_forward, 2,
                    &loss_view, 1);
  if (rc)
    goto done;

  et_kernel_tensor_view_v1 mask_view =
      c4t_view(mask, C4O_MASK_BYTES, "bool", 2, c4t_ids_shape);
  et_kernel_tensor_view_v1 reduce_inputs[] = {loss_view, mask_view};
  et_kernel_tensor_view_v1 reduce_outputs[] = {
      c4t_view(&observation[0], sizeof(float), "f32", 0, NULL),
      c4t_view(&observation[1], sizeof(float), "f32", 0, NULL),
      c4t_view(&observation[2], sizeof(float), "f32", 0, NULL)};
  rc = c4o_dispatch(l3s, "l3s.masked-objective", "l3s.masked-objective.reduce.bool", 2,
                    c4t_ids_shape, reduce_inputs, 2, reduce_outputs, 3);
  if (rc)
    goto done;

  et_kernel_tensor_view_v1 upstream_view =
      c4t_view(upstream, sizeof(upstream), "f32", 2, c4t_ids_shape);
  rc = c4o_dispatch(l3s, "l3s.masked-objective", "l3s.masked-objective.numerator-seed.bool", 2,
                    c4t_ids_shape, &mask_view, 1, &upstream_view, 1);
  if (rc)
    goto done;

  et_kernel_tensor_view_v1 l2_backward[] = {logits, target_view, upstream_view};
  et_kernel_tensor_view_v1 gradient_view =
      c4t_view(gradient, 1024 * sizeof(*gradient), "f32", 3, c4t_logits_shape);
  rc = c4o_dispatch(l2, ET_L2_INDEXED_CROSS_ENTROPY_CAPABILITY,
                    ET_L2_INDEXED_CROSS_ENTROPY_BACKWARD, 3, c4t_logits_shape, l2_backward, 3,
                    &gradient_view, 1);

done:
  et_kernel_runtime_destroy(l3s);
  et_kernel_runtime_destroy(l2);
  return rc;
}

int64_t et_cpu4_private_objective_prepare_v1(void *logits, void *seed, void *targets,
                                             void *mask, void *observation) {
  c4t_clear();
  c4t_logits *source = (void *)c4t_admit(logits, C4T_LOGITS, 0);
  if (!source)
    return c4t_category;
  c4t_logits *destination = (void *)c4t_admit(seed, C4T_LOGITS, 0);
  if (!destination)
    return c4t_category;
  if (source == destination || source->r.lease != destination->r.lease)
    return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);

  void *lease = source->r.lease;
  const size_t target_extent = sizeof(int64_t) + C4O_INDEX_BYTES;
  const size_t mask_extent = sizeof(int64_t) + C4O_MASK_BYTES;
  const size_t observation_extent = sizeof(int64_t) + C4O_OBSERVATION_BYTES;
  if (c4o_disjoint(lease, targets, C4O_INDEX_BYTES) ||
      c4o_disjoint(lease, mask, C4O_MASK_BYTES) ||
      c4o_disjoint(lease, observation, C4O_OBSERVATION_BYTES))
    return c4t_category;
  if (c4t_overlap(targets, target_extent, mask, mask_extent) ||
      c4t_overlap(targets, target_extent, observation, observation_extent) ||
      c4t_overlap(mask, mask_extent, observation, observation_extent))
    return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);

  const unsigned char *target_payload = c4o_payload(targets, C4O_INDEX_BYTES);
  if (!target_payload)
    return c4t_category;
  const unsigned char *mask_payload = c4o_payload(mask, C4O_MASK_BYTES);
  if (!mask_payload)
    return c4t_category;
  unsigned char *observation_payload = c4o_payload(observation, C4O_OBSERVATION_BYTES);
  if (!observation_payload)
    return c4t_category;

  int64_t target_values[C4O_TOKENS];
  for (size_t i = 0; i < C4O_TOKENS; i++) {
    uint64_t target = c4o_index(target_payload + sizeof(int64_t) * i);
    if (target >= 256)
      return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_SHAPE);
    target_values[i] = (int64_t)target;
  }
  unsigned char mask_values[C4O_MASK_BYTES];
  memcpy(mask_values, mask_payload, sizeof(mask_values));
  if (c4o_mask_count(mask_values) <= 0)
    return c4t_bad(ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_SHAPE);

  float gradient[1024], reduction[3];
  et_f32_scoped_guard_internal guard = {0};
  int rc = c4t_guard(source->tensor, &guard);
  if (rc)
    return rc;
  rc = c4o_evaluate(guard.view, target_values, mask_values, reduction, gradient);
  c4t_end(&guard);
  if (rc)
    return rc;

  uint32_t bits[1024], reduction_bits[3];
  memcpy(bits, gradient, sizeof(bits));
  memcpy(reduction_bits, reduction, sizeof(reduction_bits));
  if (c4t_finite(bits))
    return c4t_category;
  et_f32_tensor_error error;
  rc = c4t_ferror(et_f32_tensor_copy_bits_from_v1(destination->tensor, bits, 1024, &error),
                  &error);
  if (rc)
    return rc;
  for (size_t i = 0; i < 3; i++)
    c4o_put_le(observation_payload + i * sizeof(uint32_t), reduction_bits[i],
               sizeof(uint32_t));
  return 0;
}
