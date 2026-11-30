#define ET_M3T_TESTING 1
#ifndef ET_O2_TESTING
#define ET_O2_TESTING 1
#endif

/* Focused native M3T + O2 AdamW diagnostic for PA4-Wider online attention.
 * Observes private M3T workspace slots and O2 optimizer state directly; never
 * packaged. */
#include "../../src/eshkol_transformer/m3t_transport.c"
#include "eshkol_transformer/pa4_wider_attention_abi.h"
#include "o2_optimizer_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr,                                                          \
              "FAIL %s:%d %s [m3t domain=%lld category=%lld code=%lld]\n",     \
              __FILE__, __LINE__, #cond, (long long)error_domain,              \
              (long long)error_category, (long long)error_code);               \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define OK(expr) CHECK((expr) == 0)

enum pa4_provider_kind {
  PROVIDER_A2 = 0,
  PROVIDER_REFERENCE = 1,
  PROVIDER_ONLINE = 2
};

enum {
  NUM_STEPS = 4,
  NUM_PARAMS = 14,
  LOGITS_ELEMS = 512,
  ATTN_ELEMS = 8,
  TOTAL_PARAM_ELEMS = 1184,
  MAX_PARAM_ELEMS = 1024,
  M3T_DIAG_CASES = 2,
  M3T_DIAG_CASE_ELEMS = LOGITS_ELEMS + 4 * ATTN_ELEMS + TOTAL_PARAM_ELEMS,
  M3T_DIAG_TOTAL_ELEMS = M3T_DIAG_CASES * M3T_DIAG_CASE_ELEMS
};

static int selected_provider = PROVIDER_A2;
static unsigned attention_resolutions = 0;

const et_kernel_provider_v1 *__real_et_a2_kernel_provider_v1(void);
const et_kernel_provider_v1 *__wrap_et_a2_kernel_provider_v1(void) {
  ++attention_resolutions;
  if (selected_provider == PROVIDER_REFERENCE)
    return et_pa4_wider_ref_provider_v1();
  if (selected_provider == PROVIDER_ONLINE)
    return et_pa4_wider_online_provider_v1();
  return __real_et_a2_kernel_provider_v1();
}

typedef struct frame_copy {
  uint32_t bits[SLOT_COUNT][MAX_PARAM_ELEMS];
  unsigned char ready[SLOT_COUNT];
} frame_copy;

typedef struct o2_state_copy {
  uint64_t completed_updates;
  uint32_t schedule_factor_bits;
  uint32_t weights[TOTAL_PARAM_ELEMS];
  uint32_t exp_avg[TOTAL_PARAM_ELEMS];
  uint32_t exp_avg_sq[TOTAL_PARAM_ELEMS];
  et_o2_test_live_counts_v1 live;
} o2_state_copy;

typedef struct step_record {
  uint64_t completed_updates;
  uint32_t schedule_factor_bits;
  uint32_t reserved;
  uint32_t logits[LOGITS_ELEMS];
  uint32_t attention[4 * ATTN_ELEMS];
  uint32_t vjp[TOTAL_PARAM_ELEMS];
  uint32_t weights[TOTAL_PARAM_ELEMS];
  uint32_t exp_avg[TOTAL_PARAM_ELEMS];
  uint32_t exp_avg_sq[TOTAL_PARAM_ELEMS];
} step_record;

_Static_assert(sizeof(step_record) ==
                   16u + (LOGITS_ELEMS + 4u * ATTN_ELEMS +
                          4u * TOTAL_PARAM_ELEMS) *
                             sizeof(uint32_t),
               "step_record layout must contain no padding");

typedef struct diff_metrics {
  size_t words;
  size_t bit_diffs;
  double max_abs;
  double max_rel;
  uint32_t max_ulps;
} diff_metrics;

static unsigned char param_handles[NUM_PARAMS];

static size_t param_elem_count(size_t index) {
  CHECK(index < NUM_PARAMS);
  return parameter_rank(index) == 2
             ? (size_t)(parameter_shape[index][0] * parameter_shape[index][1])
             : (size_t)parameter_shape[index][0];
}

static size_t param_flat_offset(size_t index) {
  size_t offset = 0;
  for (size_t i = 0; i < index; ++i)
    offset += param_elem_count(i);
  return offset;
}

static float bits_to_f32(uint32_t bits) {
  float out = 0.0f;
  memcpy(&out, &bits, sizeof(out));
  return out;
}

static uint32_t f32_to_bits(float val) {
  uint32_t bits = 0;
  memcpy(&bits, &val, sizeof(bits));
  return bits;
}

static uint32_t ordered_bits(float val) {
  const uint32_t bits = f32_to_bits(val);
  const uint32_t mag = bits & UINT32_C(0x7fffffff);
  return (bits >> 31u) ? UINT32_C(0x80000000) - mag
                       : UINT32_C(0x80000000) + mag;
}

static int within_pa4_tolerance(uint32_t a_bits, uint32_t b_bits,
                                diff_metrics *metrics) {
  const float a = bits_to_f32(a_bits);
  const float b = bits_to_f32(b_bits);
  if (!isfinite(a) || !isfinite(b))
    return 0;
  const double abs_err = fabs((double)a - (double)b);
  const double scale = fmax(fabs((double)a), fabs((double)b));
  const double rel_err = scale != 0.0 ? abs_err / scale : 0.0;
  const uint32_t oa = ordered_bits(a);
  const uint32_t ob = ordered_bits(b);
  const uint32_t ulps = oa > ob ? oa - ob : ob - oa;
  metrics->words++;
  if (a_bits != b_bits)
    metrics->bit_diffs++;
  if (abs_err > metrics->max_abs)
    metrics->max_abs = abs_err;
  if (rel_err > metrics->max_rel)
    metrics->max_rel = rel_err;
  if (ulps > metrics->max_ulps)
    metrics->max_ulps = ulps;
  return abs_err <= 3e-7 + 3e-6 * scale;
}

static et_f32_test_live_counts_v1 f32_live_counts(void) {
  et_f32_test_live_counts_v1 counts = {.struct_size = sizeof(counts)};
  et_f32_test_live_counts_snapshot_v1(&counts);
  return counts;
}

static void check_f32_live_same(et_f32_test_live_counts_v1 before) {
  const et_f32_test_live_counts_v1 after = f32_live_counts();
  CHECK(memcmp(&before, &after, sizeof(before)) == 0);
}

static void capture_frame(workspace *w, frame_copy *out) {
  memset(out, 0, sizeof(*out));
  memcpy(out->ready, w->ready, sizeof(w->ready));
  for (size_t i = 0; i < SLOT_COUNT; ++i) {
    size_t count = 0;
    et_f32_tensor_error err;
    OK(et_f32_tensor_element_count_v1(w->slots[i], &count, &err));
    CHECK(count <= MAX_PARAM_ELEMS);
    OK(et_f32_tensor_copy_bits_to_v1(w->slots[i], out->bits[i], count, &err));
  }
}

static void check_frame_unchanged(workspace *w, const frame_copy *before) {
  frame_copy *after = malloc(sizeof(*after));
  CHECK(after != NULL);
  capture_frame(w, after);
  CHECK(memcmp(before, after, sizeof(*after)) == 0);
  free(after);
}

static void copy_all_weights(owner *o, uint32_t out[TOTAL_PARAM_ELEMS]) {
  size_t offset = 0;
  for (size_t p = 0; p < NUM_PARAMS; ++p) {
    const size_t count = param_elem_count(p);
    et_f32_tensor *snapshot = NULL;
    et_f32_tensor_error err;
    OK(et_f32_parameter_value_snapshot_v1(o->p[p], &snapshot, &err));
    OK(et_f32_tensor_copy_bits_to_v1(snapshot, out + offset, count, &err));
    OK(et_f32_tensor_destroy_v1(&snapshot, &err));
    offset += count;
  }
  CHECK(offset == TOTAL_PARAM_ELEMS);
}

static void capture_o2_state(owner *o, et_o2_optimizer *opt,
                             o2_state_copy *out) {
  memset(out, 0, sizeof(*out));
  et_o2_error_v1 err;
  et_o2_optimizer_state *snap = NULL;
  copy_all_weights(o, out->weights);
  OK(et_o2_optimizer_completed_updates_v1(opt, &out->completed_updates, &err));
  OK(et_o2_optimizer_schedule_factor_bits_v1(opt, &out->schedule_factor_bits,
                                             &err));
  OK(et_o2_optimizer_state_snapshot_v1(opt, &snap, &err));
  size_t offset = 0;
  for (size_t p = 0; p < NUM_PARAMS; ++p) {
    const size_t count = param_elem_count(p);
    OK(et_o2_optimizer_state_copy_moment_bits_v1(
        snap, p, ET_O2_MOMENT_EXP_AVG, out->exp_avg + offset, count, &err));
    OK(et_o2_optimizer_state_copy_moment_bits_v1(snap, p,
                                                 ET_O2_MOMENT_EXP_AVG_SQ,
                                                 out->exp_avg_sq + offset,
                                                 count, &err));
    offset += count;
  }
  CHECK(offset == TOTAL_PARAM_ELEMS);
  OK(et_o2_optimizer_state_release_v1(snap, &err));
  out->live.struct_size = sizeof(out->live);
  et_o2_test_live_counts_snapshot_v1(&out->live);
}

static void check_o2_unchanged(owner *o, et_o2_optimizer *opt,
                               const o2_state_copy *before) {
  o2_state_copy *after = malloc(sizeof(*after));
  CHECK(after != NULL);
  capture_o2_state(o, opt, after);
  CHECK(after->completed_updates == before->completed_updates);
  CHECK(after->schedule_factor_bits == before->schedule_factor_bits);
  CHECK(memcmp(after->weights, before->weights, sizeof(after->weights)) == 0);
  CHECK(memcmp(after->exp_avg, before->exp_avg, sizeof(after->exp_avg)) == 0);
  CHECK(memcmp(after->exp_avg_sq, before->exp_avg_sq,
               sizeof(after->exp_avg_sq)) == 0);
  CHECK(after->live.builders == before->live.builders);
  CHECK(after->live.optimizers == before->live.optimizers);
  CHECK(after->live.live_states == before->live.live_states);
  CHECK(after->live.live_state_handles == before->live.live_state_handles);
  CHECK(after->live.state_borrows == before->live.state_borrows);
  CHECK(after->live.owned_state_clones == before->live.owned_state_clones);
  CHECK(after->live.reconstruct_builders == before->live.reconstruct_builders);
  free(after);
}

static void forward_before_attention(workspace *w) {
  OK(et_m3t_private_embedding_v1(w, 0, 0));
  OK(et_m3t_private_embedding_v1(w, 1, 0));
  OK(et_m3t_private_residual_v1(w, 0, 0));
  OK(et_m3t_private_layer_norm_v1(w, 0, 0));
  OK(et_m3t_private_linear_v1(w, 0, 0));
  OK(et_m3t_private_linear_v1(w, 1, 0));
  OK(et_m3t_private_linear_v1(w, 2, 0));
  OK(et_m3t_private_heads_split_v1(w, 0, 0));
  OK(et_m3t_private_heads_split_v1(w, 1, 0));
  OK(et_m3t_private_heads_split_v1(w, 2, 0));
}

static void forward_after_attention(workspace *w) {
  OK(et_m3t_private_heads_merge_v1(w, 0));
  OK(et_m3t_private_linear_v1(w, 3, 0));
  OK(et_m3t_private_residual_v1(w, 1, 0));
  OK(et_m3t_private_layer_norm_v1(w, 1, 0));
  OK(et_m3t_private_linear_v1(w, 4, 0));
  OK(et_m3t_private_gelu_v1(w, 0));
  OK(et_m3t_private_linear_v1(w, 5, 0));
  OK(et_m3t_private_residual_v1(w, 2, 0));
  OK(et_m3t_private_layer_norm_v1(w, 2, 0));
  OK(et_m3t_private_linear_v1(w, 6, 0));
}

static void reverse_before_attention(workspace *w) {
  OK(et_m3t_private_linear_v1(w, 6, 1));
  OK(et_m3t_private_layer_norm_v1(w, 2, 1));
  OK(et_m3t_private_residual_v1(w, 2, 1));
  OK(et_m3t_private_linear_v1(w, 5, 1));
  OK(et_m3t_private_gelu_v1(w, 1));
  OK(et_m3t_private_linear_v1(w, 4, 1));
  OK(et_m3t_private_layer_norm_v1(w, 1, 1));
  OK(et_m3t_private_sum_v1(w, 2));
  OK(et_m3t_private_residual_v1(w, 1, 1));
  OK(et_m3t_private_linear_v1(w, 3, 1));
  OK(et_m3t_private_heads_merge_v1(w, 1));
}

static void reverse_after_attention(workspace *w) {
  OK(et_m3t_private_heads_split_v1(w, 0, 1));
  OK(et_m3t_private_heads_split_v1(w, 1, 1));
  OK(et_m3t_private_heads_split_v1(w, 2, 1));
  OK(et_m3t_private_linear_v1(w, 0, 1));
  OK(et_m3t_private_linear_v1(w, 1, 1));
  OK(et_m3t_private_linear_v1(w, 2, 1));
  OK(et_m3t_private_sum_v1(w, 0));
  OK(et_m3t_private_layer_norm_v1(w, 0, 1));
  OK(et_m3t_private_sum_v1(w, 1));
  OK(et_m3t_private_residual_v1(w, 0, 1));
  OK(et_m3t_private_embedding_v1(w, 0, 1));
  OK(et_m3t_private_embedding_v1(w, 1, 1));
  OK(et_m3t_private_sum_v1(w, 3));
}

static owner *create_m3t_owner(initializer *init) {
  owner *o = et_m3t_private_owner_create_v1(init);
  CHECK(o != NULL);
  for (int i = 0; i < NUM_PARAMS; ++i)
    OK(et_m3t_private_owner_bind_v1(o, i, &param_handles[i]));
  for (int i = 0; i < NUM_PARAMS; ++i)
    OK(et_m3t_private_owner_initialize_v1(o, i));
  OK(et_m3t_private_owner_seal_v1(o));
  OK(et_m3t_private_initializer_seal_v1(o->successor));
  return o;
}

static et_o2_optimizer *create_o2_optimizer(owner *o) {
  et_o2_optimizer_builder *builder = NULL;
  et_o2_optimizer *opt = NULL;
  et_o2_error_v1 err;
  /* Linear warmup (2 steps) + decay over 4 total updates to 0.25 min ratio. */
  OK(et_o2_optimizer_builder_create_v1(
      NUM_PARAMS, ET_O2_CLIP_NONE, 0u, ET_O2_SCHEDULE_LINEAR, 2u, NUM_STEPS,
      UINT32_C(0x3e800000), /* 0.25 */
      &builder, &err));
  for (size_t p = 0; p < NUM_PARAMS; ++p) {
    OK(et_o2_optimizer_builder_set_v1(
        builder, p, o->p[p], o->handles[p],
        UINT32_C(0x3c800000), /* lr = 0.015625 (2^-6) */
        UINT32_C(0x3f600000), /* beta1 = 0.875 */
        UINT32_C(0x3f780000), /* beta2 = 0.96875 */
        UINT32_C(0x3727c5ac), /* epsilon = 1e-5 */
        UINT32_C(0x3c800000), /* weight_decay = 0.015625 (2^-6) */
        &err));
  }
  OK(et_o2_optimizer_builder_finish_v1(&builder, &opt, &err));
  CHECK(builder == NULL && opt != NULL);
  return opt;
}

static void check_selected_provider(void) {
  const uint64_t shape[] = {1, 2, 2, 2, 2, 2};
  const char *operations[] = {"causal-attention.forward",
                              "causal-attention.backward"};
  const char *expected =
      selected_provider == PROVIDER_REFERENCE
          ? "pa4-wider.cpu-f32.reference"
          : (selected_provider == PROVIDER_ONLINE ? "pa4-wider.cpu-f32.online"
                                                  : "a2.cpu-f32.serial");
  CHECK(attention_resolutions == 1u);
  for (size_t i = 0; i < 2u; ++i) {
    et_kernel_request_v1 request = {
        sizeof(request), operations[i], "f32", "cpu", 6u, shape, 1u, {0}};
    const et_kernel_capability_v1 *capability = NULL;
    et_kernel_error err;
    OK(et_kernel_runtime_capability_require(
        runtimes[2], "kernel.causal-attention", &request, &capability, &err));
    CHECK(capability != NULL &&
          strcmp(capability->implementation, expected) == 0);
  }
  fprintf(stderr, "M3T+O2 selected %s for forward and backward\n", expected);
}

static void check_positions_borrowable(workspace *w) {
  et_i64_tensor_borrow *positions = NULL;
  et_i64_tensor_error err;
  OK(et_i64_tensor_borrow_begin_v1(w->positions, &positions, &err));
  OK(et_i64_tensor_borrow_end_v1(&positions, &err));
}

static void reject_malformed_mask(workspace *w, owner *o, et_o2_optimizer *opt,
                                  int reverse_phase, frame_copy *before_frame,
                                  o2_state_copy *before_o2) {
  const et_f32_test_live_counts_v1 before_f32 = f32_live_counts();
  CHECK(w->keep[0] == 1u);
  w->keep[0] = 2u;
  capture_frame(w, before_frame);
  capture_o2_state(o, opt, before_o2);

  CHECK(et_m3t_private_attention_v1(w, reverse_phase) ==
        ET_KERNEL_ERROR_INVALID_ARGUMENT);
  CHECK(error_domain == 1 &&
        error_category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
        error_code == ET_KERNEL_CODE_INVALID_BUFFER);
  CHECK(w->keep[0] == 2u && !w->busy && w->r.state == 1 + reverse_phase &&
        w->model->active == w);

  check_frame_unchanged(w, before_frame);
  check_o2_unchanged(o, opt, before_o2);
  check_f32_live_same(before_f32);
  check_positions_borrowable(w);
  w->keep[0] = 1u;
}

static void reject_invalid_shapes(workspace *w, owner *o, et_o2_optimizer *opt,
                                  int reverse_phase, frame_copy *before_frame,
                                  o2_state_copy *before_o2) {
  const et_f32_test_live_counts_v1 before_f32 = f32_live_counts();
  capture_frame(w, before_frame);
  capture_o2_state(o, opt, before_o2);

  /* Prepare temporary K1 tensor views backed by the workspace's own attention
   * tensors so any unauthorized write on invalid shape would be detected. */
  et_f32_scoped_guard_internal gq = {0}, gk = {0}, gv = {0}, gdah = {0};
  et_f32_scoped_guard_internal gah = {0}, gdq = {0}, gdk = {0}, gdv = {0};
  et_f32_tensor_error ferr;
  OK(et_f32_tensor_scoped_begin_internal(w->slots[QH], &gq, &ferr));
  OK(et_f32_tensor_scoped_begin_internal(w->slots[KH], &gk, &ferr));
  OK(et_f32_tensor_scoped_begin_internal(w->slots[VH], &gv, &ferr));
  OK(et_f32_tensor_scoped_begin_internal(w->slots[DAH], &gdah, &ferr));
  OK(et_f32_tensor_scoped_begin_internal(w->slots[AH], &gah, &ferr));
  OK(et_f32_tensor_scoped_begin_internal(w->slots[DQH], &gdq, &ferr));
  OK(et_f32_tensor_scoped_begin_internal(w->slots[DKH], &gdk, &ferr));
  OK(et_f32_tensor_scoped_begin_internal(w->slots[DVH], &gdv, &ferr));

  et_i64_tensor_borrow *pos_borrow = NULL;
  const et_kernel_tensor_view_v1 *pos_view = NULL;
  et_i64_tensor_error ierr;
  OK(et_i64_tensor_borrow_begin_v1(w->positions, &pos_borrow, &ierr));
  OK(et_i64_tensor_borrow_view_v1(pos_borrow, &pos_view, &ierr));

  const uint64_t keep_shape[] = {1, 2, 2};
  const uint64_t valid_req_shape[] = {1, 2, 2, 2, 2, 2};
  const uint64_t too_long_shape[] = {1, 2, 2, 2, 65, 2};
  const uint64_t bad_heads_shape[] = {1, 3, 2, 2, 2, 2};
  const uint64_t bad_out_shape[] = {1, 1, 4, 2};
  const char *op =
      reverse_phase ? "causal-attention.backward" : "causal-attention.forward";

  et_kernel_tensor_view_v1 inputs[7] = {
      gq.view,
      gk.view,
      gv.view,
      *pos_view,
      *pos_view,
      view(w->keep, sizeof(w->keep), "bool", 3u, keep_shape),
      gdah.view};
  et_kernel_tensor_view_v1 outputs[3];
  size_t ni = reverse_phase ? 7u : 6u;
  size_t no = reverse_phase ? 3u : 1u;
  if (reverse_phase) {
    outputs[0] = gdq.view;
    outputs[1] = gdk.view;
    outputs[2] = gdv.view;
  } else {
    outputs[0] = gah.view;
  }

  /* 1. Out-of-range Tk=65 request shape (rejected at K1 capability gate). */
  {
    et_kernel_request_v1 req = {sizeof(req), op,  "f32", "cpu", 6u,
                                too_long_shape, 1u, {0}};
    et_kernel_call_v1 call = {sizeof(call),
                              "kernel.causal-attention",
                              &req,
                              ni,
                              sizeof(*inputs),
                              ni * sizeof(*inputs),
                              inputs,
                              no,
                              sizeof(*outputs),
                              no * sizeof(*outputs),
                              outputs};
    et_kernel_error kerr;
    CHECK(et_kernel_runtime_dispatch(runtimes[2], &call, &kerr) ==
          ET_KERNEL_ERROR_UNSUPPORTED);
    CHECK(kerr.category == ET_KERNEL_ERROR_UNSUPPORTED &&
          kerr.code == ET_KERNEL_CODE_CAPABILITY_NOT_VERIFIED);
  }

  /* 2. Indivisible Hq/Hkv request shape [1,3,2,2,2,2] (rejected at K1 gate). */
  {
    et_kernel_request_v1 req = {sizeof(req), op,   "f32", "cpu", 6u,
                                bad_heads_shape, 1u, {0}};
    et_kernel_call_v1 call = {sizeof(call),
                              "kernel.causal-attention",
                              &req,
                              ni,
                              sizeof(*inputs),
                              ni * sizeof(*inputs),
                              inputs,
                              no,
                              sizeof(*outputs),
                              no * sizeof(*outputs),
                              outputs};
    et_kernel_error kerr;
    CHECK(et_kernel_runtime_dispatch(runtimes[2], &call, &kerr) ==
          ET_KERNEL_ERROR_UNSUPPORTED);
    CHECK(kerr.category == ET_KERNEL_ERROR_UNSUPPORTED &&
          kerr.code == ET_KERNEL_CODE_CAPABILITY_NOT_VERIFIED);
  }

  /* 3. Invalid request rank (5 instead of 6, rejected at K1 gate). */
  {
    et_kernel_request_v1 req = {sizeof(req), op,   "f32", "cpu", 5u,
                                valid_req_shape, 1u, {0}};
    et_kernel_call_v1 call = {sizeof(call),
                              "kernel.causal-attention",
                              &req,
                              ni,
                              sizeof(*inputs),
                              ni * sizeof(*inputs),
                              inputs,
                              no,
                              sizeof(*outputs),
                              no * sizeof(*outputs),
                              outputs};
    et_kernel_error kerr;
    CHECK(et_kernel_runtime_dispatch(runtimes[2], &call, &kerr) ==
          ET_KERNEL_ERROR_UNSUPPORTED);
    CHECK(kerr.category == ET_KERNEL_ERROR_UNSUPPORTED &&
          kerr.code == ET_KERNEL_CODE_CAPABILITY_NOT_VERIFIED);
  }

  /* 4. Valid request shape and matching 32-byte view length, but mismatched
   *    output tensor extents [1,1,4,2] vs [1,2,2,2] (reaches provider
   *    validate_call). */
  {
    et_kernel_tensor_view_v1 bad_outputs[3] = {outputs[0], outputs[1],
                                               outputs[2]};
    bad_outputs[0].shape = bad_out_shape;
    et_kernel_request_v1 req = {sizeof(req), op,   "f32", "cpu", 6u,
                                valid_req_shape, 1u, {0}};
    et_kernel_call_v1 call = {sizeof(call),
                              "kernel.causal-attention",
                              &req,
                              ni,
                              sizeof(*inputs),
                              ni * sizeof(*inputs),
                              inputs,
                              no,
                              sizeof(*bad_outputs),
                              no * sizeof(*bad_outputs),
                              bad_outputs};
    et_kernel_error kerr;
    CHECK(et_kernel_runtime_dispatch(runtimes[2], &call, &kerr) ==
          ET_KERNEL_ERROR_SHAPE_MISMATCH);
    CHECK(kerr.category == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
          kerr.code == ET_KERNEL_CODE_INVALID_SHAPE);
  }

  /* 5. Valid request shape and matching 32-byte view length, but mismatched
   *    input K tensor extents [1,1,4,2] vs [1,2,2,2] (reaches provider
   *    validate_call). */
  {
    et_kernel_tensor_view_v1 bad_inputs[7];
    memcpy(bad_inputs, inputs, sizeof(inputs));
    bad_inputs[1].shape = bad_out_shape;
    et_kernel_request_v1 req = {sizeof(req), op,   "f32", "cpu", 6u,
                                valid_req_shape, 1u, {0}};
    et_kernel_call_v1 call = {sizeof(call),
                              "kernel.causal-attention",
                              &req,
                              ni,
                              sizeof(*bad_inputs),
                              ni * sizeof(*bad_inputs),
                              bad_inputs,
                              no,
                              sizeof(*outputs),
                              no * sizeof(*outputs),
                              outputs};
    et_kernel_error kerr;
    CHECK(et_kernel_runtime_dispatch(runtimes[2], &call, &kerr) ==
          ET_KERNEL_ERROR_SHAPE_MISMATCH);
    CHECK(kerr.category == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
          kerr.code == ET_KERNEL_CODE_INVALID_SHAPE);
  }

  /* 6. Direct provider validate_call on out-of-range request shape for
   *    PA4-Wider providers leaves workspace output buffers untouched. */
  if (selected_provider != PROVIDER_A2) {
    const et_kernel_provider_v1 *prov =
        selected_provider == PROVIDER_ONLINE
            ? et_pa4_wider_online_provider_v1()
            : et_pa4_wider_ref_provider_v1();
    et_kernel_request_v1 req = {sizeof(req), op,  "f32", "cpu", 6u,
                                too_long_shape, 1u, {0}};
    et_kernel_call_v1 call = {sizeof(call),
                              "kernel.causal-attention",
                              &req,
                              ni,
                              sizeof(*inputs),
                              ni * sizeof(*inputs),
                              inputs,
                              no,
                              sizeof(*outputs),
                              no * sizeof(*outputs),
                              outputs};
    et_kernel_error kerr;
    CHECK(prov->validate_call(&call, &kerr) == ET_KERNEL_ERROR_SHAPE_MISMATCH);
    CHECK(kerr.category == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
          kerr.code == ET_KERNEL_CODE_INVALID_SHAPE);
  }

  OK(et_i64_tensor_borrow_end_v1(&pos_borrow, &ierr));
  OK(et_f32_tensor_scoped_end_internal(&gdv));
  OK(et_f32_tensor_scoped_end_internal(&gdk));
  OK(et_f32_tensor_scoped_end_internal(&gdq));
  OK(et_f32_tensor_scoped_end_internal(&gah));
  OK(et_f32_tensor_scoped_end_internal(&gdah));
  OK(et_f32_tensor_scoped_end_internal(&gv));
  OK(et_f32_tensor_scoped_end_internal(&gk));
  OK(et_f32_tensor_scoped_end_internal(&gq));

  check_frame_unchanged(w, before_frame);
  check_o2_unchanged(o, opt, before_o2);
  check_f32_live_same(before_f32);
  check_positions_borrowable(w);
}

static void reject_nonfinite_input(workspace *w, owner *o, et_o2_optimizer *opt,
                                   int reverse_phase, int slot, size_t elem,
                                   uint32_t bad_bits, frame_copy *before_frame,
                                   o2_state_copy *before_o2) {
  const et_f32_test_live_counts_v1 before_f32 = f32_live_counts();
  uint32_t saved[ATTN_ELEMS], poisoned[ATTN_ELEMS];
  et_f32_tensor_error ferr;
  CHECK(elem < ATTN_ELEMS);
  OK(et_f32_tensor_copy_bits_to_v1(w->slots[slot], saved, ATTN_ELEMS, &ferr));
  memcpy(poisoned, saved, sizeof(saved));
  poisoned[elem] = bad_bits;
  OK(et_f32_tensor_copy_bits_from_v1(w->slots[slot], poisoned, ATTN_ELEMS,
                                     &ferr));

  capture_frame(w, before_frame);
  capture_o2_state(o, opt, before_o2);

  CHECK(et_m3t_private_attention_v1(w, reverse_phase) ==
        ET_KERNEL_ERROR_INVALID_ARGUMENT);
  CHECK(error_domain == 1 &&
        error_category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
        error_code == ET_KERNEL_CODE_INVALID_BUFFER);
  CHECK(!w->busy && w->r.state == 1 + reverse_phase && w->model->active == w);

  check_frame_unchanged(w, before_frame);
  check_o2_unchanged(o, opt, before_o2);
  check_f32_live_same(before_f32);
  check_positions_borrowable(w);

  OK(et_f32_tensor_copy_bits_from_v1(w->slots[slot], saved, ATTN_ELEMS, &ferr));
}

static void reject_o2_absent_gradients(owner *o, et_o2_optimizer *opt,
                                       o2_state_copy *before_o2) {
  const et_f32_test_live_counts_v1 before_f32 = f32_live_counts();
  et_o2_error_v1 err;
  capture_o2_state(o, opt, before_o2);
  CHECK(et_o2_optimizer_step_v1(opt, &err) == ET_O2_STATUS_INVALID_STATE);
  CHECK(err.category == ET_O2_STATUS_INVALID_STATE &&
        err.code == ET_O2_CODE_GRADIENT_ABSENT);
  check_o2_unchanged(o, opt, before_o2);
  check_f32_live_same(before_f32);
}

/* Direct Richardson-extrapolated central finite-difference check on all 24
 * (QH, KH, VH) coordinates through the live M3T online attention runtime. */
static void check_online_attention_fd(workspace *w, size_t step,
                                      double *out_max_abs,
                                      size_t *out_checks) {
  uint32_t q_bits[ATTN_ELEMS], k_bits[ATTN_ELEMS], v_bits[ATTN_ELEMS];
  uint32_t dah_bits[ATTN_ELEMS];
  uint32_t dq_bits[ATTN_ELEMS], dk_bits[ATTN_ELEMS], dv_bits[ATTN_ELEMS];
  et_f32_tensor_error ferr;
  OK(et_f32_tensor_copy_bits_to_v1(w->slots[QH], q_bits, ATTN_ELEMS, &ferr));
  OK(et_f32_tensor_copy_bits_to_v1(w->slots[KH], k_bits, ATTN_ELEMS, &ferr));
  OK(et_f32_tensor_copy_bits_to_v1(w->slots[VH], v_bits, ATTN_ELEMS, &ferr));
  OK(et_f32_tensor_copy_bits_to_v1(w->slots[DAH], dah_bits, ATTN_ELEMS, &ferr));
  OK(et_f32_tensor_copy_bits_to_v1(w->slots[DQH], dq_bits, ATTN_ELEMS, &ferr));
  OK(et_f32_tensor_copy_bits_to_v1(w->slots[DKH], dk_bits, ATTN_ELEMS, &ferr));
  OK(et_f32_tensor_copy_bits_to_v1(w->slots[DVH], dv_bits, ATTN_ELEMS, &ferr));

  float q[ATTN_ELEMS], k[ATTN_ELEMS], v[ATTN_ELEMS], dah[ATTN_ELEMS];
  float analytic[3][ATTN_ELEMS];
  for (size_t i = 0; i < ATTN_ELEMS; ++i) {
    q[i] = bits_to_f32(q_bits[i]);
    k[i] = bits_to_f32(k_bits[i]);
    v[i] = bits_to_f32(v_bits[i]);
    dah[i] = bits_to_f32(dah_bits[i]);
    analytic[0][i] = bits_to_f32(dq_bits[i]);
    analytic[1][i] = bits_to_f32(dk_bits[i]);
    analytic[2][i] = bits_to_f32(dv_bits[i]);
  }

  float out_buf[ATTN_ELEMS];
  int64_t pos[2] = {0, 1};
  unsigned char keep[4] = {1, 1, 1, 1};
  const uint64_t req_shape[6] = {1, 2, 2, 2, 2, 2};
  const uint64_t qkv_shape[4] = {1, 2, 2, 2};
  const uint64_t pos_shape[2] = {1, 2};
  const uint64_t keep_shape[3] = {1, 2, 2};

  et_kernel_tensor_view_v1 in_views[6] = {
      view(q, sizeof(q), "f32", 4u, qkv_shape),
      view(k, sizeof(k), "f32", 4u, qkv_shape),
      view(v, sizeof(v), "f32", 4u, qkv_shape),
      view(pos, sizeof(pos), "i64", 2u, pos_shape),
      view(pos, sizeof(pos), "i64", 2u, pos_shape),
      view(keep, sizeof(keep), "bool", 3u, keep_shape)};
  et_kernel_tensor_view_v1 out_view =
      view(out_buf, sizeof(out_buf), "f32", 4u, qkv_shape);
  et_kernel_request_v1 req = {sizeof(req),
                              "causal-attention.forward",
                              "f32",
                              "cpu",
                              6u,
                              req_shape,
                              1u,
                              {0}};
  et_kernel_call_v1 call = {sizeof(call),
                            "kernel.causal-attention",
                            &req,
                            6u,
                            sizeof(*in_views),
                            sizeof(in_views),
                            in_views,
                            1u,
                            sizeof(out_view),
                            sizeof(out_view),
                            &out_view};

  float *const targets[3] = {q, k, v};
  const float steps[2] = {0x1p-4f, 0x1p-5f};
  for (size_t t = 0; t < 3u; ++t) {
    size_t active = 0u;
    for (size_t i = 0; i < ATTN_ELEMS; ++i) {
      const float orig = targets[t][i];
      double diff[2] = {0.0, 0.0};
      for (size_t s = 0; s < 2u; ++s) {
        const float h = steps[s];
        double eval[2] = {0.0, 0.0};
        for (int dir = 0; dir < 2; ++dir) {
          targets[t][i] = dir == 0 ? orig + h : orig - h;
          et_kernel_error kerr;
          OK(et_kernel_runtime_dispatch(runtimes[2], &call, &kerr));
          double loss = 0.0;
          for (size_t j = 0; j < ATTN_ELEMS; ++j)
            loss += (double)out_buf[j] * (double)dah[j];
          eval[dir] = loss;
        }
        diff[s] = (eval[0] - eval[1]) / (2.0 * (double)h);
      }
      targets[t][i] = orig;
      const double numeric = (4.0 * diff[1] - diff[0]) / 3.0;
      const double grad = (double)analytic[t][i];
      const double delta = fabs(numeric - grad);
      if (delta > *out_max_abs)
        *out_max_abs = delta;
      if (fabs(grad) > 1e-5)
        ++active;
      if (delta > 4e-5 + 3e-4 * fabs(grad)) {
        fprintf(stderr,
                "online attn FD FAIL step=%zu tensor=%zu coord=%zu "
                "num=%.12g analytic=%.12g err=%.12g\n",
                step, t, i, numeric, grad, delta);
        exit(1);
      }
      ++(*out_checks);
    }
    CHECK(active >= 2u);
  }
}

static float step_logit_coeff(size_t step, size_t j) {
  return (j + step) % 3u == 0u ? -0.5f : 0.25f;
}

static double eval_m3t_loss(owner *o, workspace *fd_w, input *in,
                            logits *out_logits, size_t step) {
  OK(et_m3t_private_workspace_begin_v1(fd_w, in, 0));
  forward_before_attention(fd_w);
  OK(et_m3t_private_attention_v1(fd_w, 0));
  forward_after_attention(fd_w);
  OK(et_m3t_private_workspace_copy_logits_v1(fd_w, out_logits));
  OK(et_m3t_private_workspace_reset_v1(fd_w));
  CHECK(o->active == NULL);

  uint32_t z_bits[LOGITS_ELEMS];
  et_f32_tensor_error ferr;
  OK(et_f32_tensor_copy_bits_to_v1(out_logits->tensor, z_bits, LOGITS_ELEMS,
                                   &ferr));
  double loss = 0.0;
  for (size_t j = 0; j < LOGITS_ELEMS; ++j) {
    const double z = (double)bits_to_f32(z_bits[j]);
    const double c = (double)step_logit_coeff(step, j);
    loss += 0.125 * z * z + c * z;
  }
  return loss;
}

/* End-to-end M3T parameter central finite-difference check on all 64
 * coordinates of W_K, W_O, W_Q, W_V through the full M3T forward graph using
 * PA4-Wider online attention. Caller must invoke with no active workspace. */
static void check_online_e2e_param_fd(owner *o, input *in, size_t step,
                                      const uint32_t vjp[TOTAL_PARAM_ELEMS],
                                      double *out_max_abs,
                                      size_t *out_checks) {
  CHECK(o->active == NULL);
  workspace *fd_w = et_m3t_private_workspace_create_v1(o);
  logits *fd_logits = et_m3t_private_logits_create_v1();
  CHECK(fd_w != NULL && fd_logits != NULL);

  const float steps[2] = {0x1p-4f, 0x1p-5f};
  for (size_t p = 0; p < 4u; ++p) {
    const size_t count = param_elem_count(p);
    const size_t base = param_flat_offset(p);
    CHECK(count == 16u);
    et_f32_tensor *val = value(o, p);
    CHECK(val != NULL);
    uint32_t orig_bits[16], work_bits[16];
    et_f32_tensor_error ferr;
    OK(et_f32_tensor_copy_bits_to_v1(val, orig_bits, count, &ferr));

    size_t active = 0u;
    for (size_t i = 0; i < count; ++i) {
      const float orig = bits_to_f32(orig_bits[i]);
      double diff[2] = {0.0, 0.0};
      for (size_t s = 0; s < 2u; ++s) {
        const float h = steps[s];
        memcpy(work_bits, orig_bits, sizeof(orig_bits));
        work_bits[i] = f32_to_bits(orig + h);
        OK(et_f32_tensor_copy_bits_from_v1(val, work_bits, count, &ferr));
        const double plus = eval_m3t_loss(o, fd_w, in, fd_logits, step);

        work_bits[i] = f32_to_bits(orig - h);
        OK(et_f32_tensor_copy_bits_from_v1(val, work_bits, count, &ferr));
        const double minus = eval_m3t_loss(o, fd_w, in, fd_logits, step);

        diff[s] = (plus - minus) / (2.0 * (double)h);
      }
      OK(et_f32_tensor_copy_bits_from_v1(val, orig_bits, count, &ferr));

      const double numeric = (4.0 * diff[1] - diff[0]) / 3.0;
      const double grad = (double)bits_to_f32(vjp[base + i]);
      const double delta = fabs(numeric - grad);
      if (delta > *out_max_abs)
        *out_max_abs = delta;
      if (fabs(grad) > 1e-5)
        ++active;
      if (delta > 5e-4 + 1e-3 * fabs(grad)) {
        fprintf(stderr,
                "online e2e M3T FD FAIL step=%zu param=%zu coord=%zu "
                "num=%.12g analytic=%.12g err=%.12g\n",
                step, p, i, numeric, grad, delta);
        exit(1);
      }
      ++(*out_checks);
    }
    CHECK(active >= 2u);
  }

  OK(et_m3t_private_workspace_release_v1(fd_w));
  OK(et_m3t_private_logits_release_v1(fd_logits));
}

static void check_finite_nonzero(const uint32_t *bits, size_t count) {
  uint32_t mag = 0u;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t abs_bits = bits[i] & UINT32_C(0x7fffffff);
    CHECK(abs_bits < UINT32_C(0x7f800000));
    mag |= abs_bits;
  }
  CHECK(mag != 0u);
}

static int run_provider(const char *provider_name, const char *out_path) {
  if (strcmp(provider_name, "a2") == 0) {
    selected_provider = PROVIDER_A2;
  } else if (strcmp(provider_name, "reference") == 0) {
    selected_provider = PROVIDER_REFERENCE;
  } else if (strcmp(provider_name, "online") == 0) {
    selected_provider = PROVIDER_ONLINE;
  } else {
    fprintf(stderr, "unknown provider: %s\n", provider_name);
    return 2;
  }

  initializer *init = et_m3t_private_initializer_create_v1(1729);
  CHECK(init != NULL);
  OK(et_m3t_private_initializer_seal_v1(init));
  owner *o = create_m3t_owner(init);
  check_selected_provider();

  et_o2_optimizer *opt = create_o2_optimizer(o);
  const et_f32_test_live_counts_v1 baseline_f32 = f32_live_counts();

  workspace *w = et_m3t_private_workspace_create_v1(o);
  input *in = et_m3t_private_input_create_v1();
  logits *upstream = et_m3t_private_logits_create_v1();
  logits *output = et_m3t_private_logits_create_v1();
  frame_copy *before_frame = malloc(sizeof(*before_frame));
  o2_state_copy *before_o2 = malloc(sizeof(*before_o2));
  step_record *records = calloc(NUM_STEPS, sizeof(*records));
  CHECK(w && in && upstream && output && before_frame && before_o2 && records);

  const int64_t token_pairs[NUM_STEPS][2] = {
      {65, 66}, {255, 0}, {12, 137}, {200, 42}};
  const uint32_t expected_schedule[NUM_STEPS] = {
      UINT32_C(0x3f800000), /* after step 1: next warmup factor 1.0 */
      UINT32_C(0x3f200000), /* after step 2: next decay factor 0.625 */
      UINT32_C(0x3e800000), /* after step 3: next decay factor 0.25 */
      UINT32_C(0x3e800000), /* after step 4: clamped min_ratio 0.25 */
  };
  double attn_fd_max_abs = 0.0;
  double e2e_fd_max_abs = 0.0;
  size_t attn_fd_checks = 0u;
  size_t e2e_fd_checks = 0u;
  unsigned online_rescale_hits = 0u;
  unsigned online_weight_hits = 0u;
  uint32_t prev_weights[TOTAL_PARAM_ELEMS];
  copy_all_weights(o, prev_weights);

  for (size_t step = 0; step < NUM_STEPS; ++step) {
    step_record *rec = &records[step];
    et_f32_tensor_error ferr;
    et_o2_error_v1 o2err;

    OK(et_m3t_private_input_copy_v1(in, token_pairs[step][0],
                                    token_pairs[step][1]));
    OK(et_m3t_private_workspace_begin_v1(w, in, 1));
    forward_before_attention(w);

    if (step == 0u || step == 2u) {
      reject_malformed_mask(w, o, opt, 0, before_frame, before_o2);
      reject_invalid_shapes(w, o, opt, 0, before_frame, before_o2);
      reject_nonfinite_input(w, o, opt, 0, step == 0u ? QH : VH,
                             step == 0u ? 0u : 7u,
                             step == 0u ? UINT32_C(0x7fc00000)
                                        : UINT32_C(0x7f800000),
                             before_frame, before_o2);
      reject_nonfinite_input(w, o, opt, 0, KH, step == 0u ? 3u : 5u,
                             UINT32_C(0xff800000), before_frame, before_o2);
    }

    /* Observe query tq=1 score ordering across heads so we confirm online
     * exercises both the running-maximum rescale branch and weight branch. */
    {
      uint32_t qb[ATTN_ELEMS], kb[ATTN_ELEMS];
      OK(et_f32_tensor_copy_bits_to_v1(w->slots[QH], qb, ATTN_ELEMS, &ferr));
      OK(et_f32_tensor_copy_bits_to_v1(w->slots[KH], kb, ATTN_ELEMS, &ferr));
      const float scale = 1.0f / sqrtf(2.0f);
      for (size_t h = 0; h < 2u; ++h) {
        const size_t q1 = h * 4u + 2u;
        const size_t k0 = h * 4u;
        const size_t k1 = h * 4u + 2u;
        const float s0 = (bits_to_f32(qb[q1]) * bits_to_f32(kb[k0]) +
                          bits_to_f32(qb[q1 + 1u]) * bits_to_f32(kb[k0 + 1u])) *
                         scale;
        const float s1 = (bits_to_f32(qb[q1]) * bits_to_f32(kb[k1]) +
                          bits_to_f32(qb[q1 + 1u]) * bits_to_f32(kb[k1 + 1u])) *
                         scale;
        if (s1 > s0)
          ++online_rescale_hits;
        else
          ++online_weight_hits;
      }
    }

    OK(et_m3t_private_attention_v1(w, 0));
    forward_after_attention(w);
    OK(et_m3t_private_workspace_copy_logits_v1(w, output));
    OK(et_f32_tensor_copy_bits_to_v1(output->tensor, rec->logits, LOGITS_ELEMS,
                                     &ferr));
    check_finite_nonzero(rec->logits, LOGITS_ELEMS);

    /* Coupled quadratic-linear objective derivative: dZ[j] = 0.25 * Z[j] + c[j].
     */
    uint32_t dz_bits[LOGITS_ELEMS];
    for (size_t j = 0; j < LOGITS_ELEMS; ++j) {
      const float z = bits_to_f32(rec->logits[j]);
      const float dz = 0.25f * z + step_logit_coeff(step, j);
      dz_bits[j] = f32_to_bits(dz);
    }
    OK(et_f32_tensor_copy_bits_from_v1(upstream->tensor, dz_bits, LOGITS_ELEMS,
                                       &ferr));

    OK(et_m3t_private_workspace_vjp_begin_v1(w, upstream));
    reverse_before_attention(w);

    if (step == 0u || step == 2u) {
      reject_malformed_mask(w, o, opt, 1, before_frame, before_o2);
      reject_invalid_shapes(w, o, opt, 1, before_frame, before_o2);
      reject_nonfinite_input(w, o, opt, 1, DAH, step == 0u ? 0u : 7u,
                             step == 0u ? UINT32_C(0x7fc00000)
                                        : UINT32_C(0xff800000),
                             before_frame, before_o2);
      reject_nonfinite_input(w, o, opt, 1, step == 0u ? QH : VH,
                             step == 0u ? 5u : 2u, UINT32_C(0x7fc00000),
                             before_frame, before_o2);
    }

    OK(et_m3t_private_attention_v1(w, 1));

    if (selected_provider == PROVIDER_ONLINE &&
        (step == 0u || step == NUM_STEPS - 1u)) {
      check_online_attention_fd(w, step, &attn_fd_max_abs, &attn_fd_checks);
    }

    reverse_after_attention(w);
    OK(et_m3t_private_workspace_check_primals_v1(w, 1));

    OK(et_f32_tensor_copy_bits_to_v1(w->slots[AH], rec->attention + 0u,
                                     ATTN_ELEMS, &ferr));
    OK(et_f32_tensor_copy_bits_to_v1(w->slots[DQH], rec->attention + 8u,
                                     ATTN_ELEMS, &ferr));
    OK(et_f32_tensor_copy_bits_to_v1(w->slots[DKH], rec->attention + 16u,
                                     ATTN_ELEMS, &ferr));
    OK(et_f32_tensor_copy_bits_to_v1(w->slots[DVH], rec->attention + 24u,
                                     ATTN_ELEMS, &ferr));
    check_finite_nonzero(rec->attention, 4u * ATTN_ELEMS);

    et_f32_gradient_contribution_v1 contributions[NUM_PARAMS];
    size_t offset = 0u;
    for (size_t p = 0; p < NUM_PARAMS; ++p) {
      et_f32_tensor *grad = et_m3t_private_workspace_gradient_v1(w, (int64_t)p);
      CHECK(grad != NULL);
      const size_t count = param_elem_count(p);
      OK(et_f32_tensor_copy_bits_to_v1(grad, rec->vjp + offset, count, &ferr));
      offset += count;
      contributions[p] = (et_f32_gradient_contribution_v1){
          .struct_size = sizeof(contributions[p]),
          .destination = o->p[p],
          .weighted_numerator = grad,
          .expected_ordinal = 0u};
    }
    CHECK(offset == TOTAL_PARAM_ELEMS);
    check_finite_nonzero(rec->vjp, TOTAL_PARAM_ELEMS);

    if (step == 0u || step == 2u) {
      reject_o2_absent_gradients(o, opt, before_o2);
    }

    et_f32_gradient_plan *plan = NULL;
    OK(et_f32_gradient_plan_prepare_v1(NUM_PARAMS, contributions,
                                       UINT32_C(0x3f800000), &plan, &ferr));
    OK(et_f32_gradient_plan_commit_v1(plan, &ferr));
    OK(et_f32_gradient_plan_release_v1(&plan, &ferr));

    OK(et_m3t_private_workspace_reset_v1(w));
    CHECK(o->active == NULL &&
          et_m3t_private_workspace_gradient_v1(w, 0) == NULL);

    if (selected_provider == PROVIDER_ONLINE &&
        (step == 0u || step == NUM_STEPS - 1u)) {
      const et_f32_test_live_counts_v1 fd_live = f32_live_counts();
      uint32_t w_before[TOTAL_PARAM_ELEMS], w_after[TOTAL_PARAM_ELEMS];
      copy_all_weights(o, w_before);
      check_online_e2e_param_fd(o, in, step, rec->vjp, &e2e_fd_max_abs,
                                &e2e_fd_checks);
      copy_all_weights(o, w_after);
      CHECK(memcmp(w_before, w_after, sizeof(w_before)) == 0);
      check_f32_live_same(fd_live);
    }

    OK(et_o2_optimizer_step_v1(opt, &o2err));
    OK(et_o2_optimizer_zero_grad_v1(opt, &o2err));
    OK(et_o2_optimizer_require_absent_gradients_v1(opt, &o2err));

    o2_state_copy *post = malloc(sizeof(*post));
    CHECK(post != NULL);
    capture_o2_state(o, opt, post);
    CHECK(post->completed_updates == (uint64_t)(step + 1u));
    CHECK(post->schedule_factor_bits == expected_schedule[step]);
    CHECK(memcmp(prev_weights, post->weights, sizeof(prev_weights)) != 0);
    memcpy(prev_weights, post->weights, sizeof(prev_weights));
    rec->completed_updates = post->completed_updates;
    rec->schedule_factor_bits = post->schedule_factor_bits;
    memcpy(rec->weights, post->weights, sizeof(rec->weights));
    memcpy(rec->exp_avg, post->exp_avg, sizeof(rec->exp_avg));
    memcpy(rec->exp_avg_sq, post->exp_avg_sq, sizeof(rec->exp_avg_sq));
    free(post);

    check_finite_nonzero(rec->weights, TOTAL_PARAM_ELEMS);
    check_finite_nonzero(rec->exp_avg, TOTAL_PARAM_ELEMS);
    check_finite_nonzero(rec->exp_avg_sq, TOTAL_PARAM_ELEMS);
  }

  CHECK(online_rescale_hits > 0u && online_weight_hits > 0u);
  if (selected_provider == PROVIDER_ONLINE) {
    CHECK(attn_fd_checks == 48u);
    CHECK(e2e_fd_checks == 128u);
    fprintf(stderr,
            "PA4-Wider online FD checks PASS: attention=%zu (max_abs=%.9g), "
            "e2e_m3t=%zu (max_abs=%.9g); online branches rescale=%u weight=%u\n",
            attn_fd_checks, attn_fd_max_abs, e2e_fd_checks, e2e_fd_max_abs,
            online_rescale_hits, online_weight_hits);
  }

  FILE *fp = fopen(out_path, "wb");
  CHECK(fp != NULL);
  CHECK(fwrite(records, sizeof(*records), NUM_STEPS, fp) == NUM_STEPS);
  CHECK(fclose(fp) == 0);

  free(records);
  free(before_o2);
  free(before_frame);
  OK(et_m3t_private_workspace_release_v1(w));
  OK(et_m3t_private_workspace_release_v1(w));
  CHECK(et_m3t_private_workspace_begin_v1(w, in, 1) == ET_M3T_INVALID_STATE);
  OK(et_m3t_private_input_release_v1(in));
  OK(et_m3t_private_logits_release_v1(upstream));
  OK(et_m3t_private_logits_release_v1(output));
  check_f32_live_same(baseline_f32);
  return 0;
}

static void read_exact_file(const char *path, void *buf, size_t bytes) {
  FILE *fp = fopen(path, "rb");
  CHECK(fp != NULL);
  CHECK(fread(buf, 1u, bytes, fp) == bytes);
  CHECK(fgetc(fp) == EOF);
  CHECK(fclose(fp) == 0);
}

static int compare_m3t_bins(const char *a2_path, const char *ref_path,
                            const char *online_path) {
  const size_t total_bytes = M3T_DIAG_TOTAL_ELEMS * sizeof(uint32_t);
  uint32_t *a2 = malloc(total_bytes);
  uint32_t *ref = malloc(total_bytes);
  uint32_t *online = malloc(total_bytes);
  CHECK(a2 && ref && online);

  read_exact_file(a2_path, a2, total_bytes);
  read_exact_file(ref_path, ref, total_bytes);
  read_exact_file(online_path, online, total_bytes);

  CHECK(memcmp(a2, ref, total_bytes) == 0);

  diff_metrics logits_m = {0}, attn_m = {0}, vjp_m = {0};
  for (size_t c = 0; c < M3T_DIAG_CASES; ++c) {
    const size_t base = c * M3T_DIAG_CASE_ELEMS;
    for (size_t i = 0; i < LOGITS_ELEMS; ++i)
      CHECK(within_pa4_tolerance(a2[base + i], online[base + i], &logits_m));
    const size_t attn_base = base + LOGITS_ELEMS;
    for (size_t i = 0; i < 4u * ATTN_ELEMS; ++i)
      CHECK(within_pa4_tolerance(a2[attn_base + i], online[attn_base + i],
                                 &attn_m));
    const size_t vjp_base = attn_base + 4u * ATTN_ELEMS;
    for (size_t i = 0; i < TOTAL_PARAM_ELEMS; ++i)
      CHECK(within_pa4_tolerance(a2[vjp_base + i], online[vjp_base + i],
                                 &vjp_m));
  }

  printf("PA4-Wider M3T three-way compare PASS: ref==a2 bitwise (%zu words); "
         "online vs a2 within 3e-7+3e-6*max(|a|,|b|): "
         "logits(diffs=%zu/%zu max_abs=%.9g max_rel=%.9g ulps=%" PRIu32 ") "
         "attn(diffs=%zu/%zu max_abs=%.9g max_rel=%.9g ulps=%" PRIu32 ") "
         "vjp(diffs=%zu/%zu max_abs=%.9g max_rel=%.9g ulps=%" PRIu32 ")\n",
         (size_t)M3T_DIAG_TOTAL_ELEMS, logits_m.bit_diffs, logits_m.words,
         logits_m.max_abs, logits_m.max_rel, logits_m.max_ulps,
         attn_m.bit_diffs, attn_m.words, attn_m.max_abs, attn_m.max_rel,
         attn_m.max_ulps, vjp_m.bit_diffs, vjp_m.words, vjp_m.max_abs,
         vjp_m.max_rel, vjp_m.max_ulps);

  free(online);
  free(ref);
  free(a2);
  return 0;
}

static int compare_o2_bins(const char *a2_path, const char *ref_path,
                           const char *online_path) {
  const size_t total_bytes = NUM_STEPS * sizeof(step_record);
  step_record *a2 = malloc(total_bytes);
  step_record *ref = malloc(total_bytes);
  step_record *online = malloc(total_bytes);
  CHECK(a2 && ref && online);

  read_exact_file(a2_path, a2, total_bytes);
  read_exact_file(ref_path, ref, total_bytes);
  read_exact_file(online_path, online, total_bytes);

  CHECK(memcmp(a2, ref, total_bytes) == 0);

  diff_metrics m_logits = {0}, m_attn = {0}, m_vjp = {0};
  diff_metrics m_weights = {0}, m_exp_avg = {0}, m_exp_avg_sq = {0};

  for (size_t s = 0; s < NUM_STEPS; ++s) {
    CHECK(online[s].completed_updates == a2[s].completed_updates);
    CHECK(online[s].schedule_factor_bits == a2[s].schedule_factor_bits);
    CHECK(online[s].completed_updates == (uint64_t)(s + 1u));

    for (size_t i = 0; i < LOGITS_ELEMS; ++i)
      CHECK(within_pa4_tolerance(a2[s].logits[i], online[s].logits[i],
                                 &m_logits));
    for (size_t i = 0; i < 4u * ATTN_ELEMS; ++i)
      CHECK(within_pa4_tolerance(a2[s].attention[i], online[s].attention[i],
                                 &m_attn));
    for (size_t i = 0; i < TOTAL_PARAM_ELEMS; ++i) {
      CHECK(within_pa4_tolerance(a2[s].vjp[i], online[s].vjp[i], &m_vjp));
      CHECK(within_pa4_tolerance(a2[s].weights[i], online[s].weights[i],
                                 &m_weights));
      CHECK(within_pa4_tolerance(a2[s].exp_avg[i], online[s].exp_avg[i],
                                 &m_exp_avg));
      CHECK(within_pa4_tolerance(a2[s].exp_avg_sq[i], online[s].exp_avg_sq[i],
                                 &m_exp_avg_sq));
    }
  }

  printf("PA4-Wider M3T+O2 4-step compare PASS: ref==a2 bitwise (%zu f32s + "
         "counters/schedule); online vs a2 within 3e-7+3e-6*max(|a|,|b|):\n"
         "  logits:     diffs=%zu/%zu max_abs=%.9g max_rel=%.9g ulps=%" PRIu32
         "\n"
         "  attention:  diffs=%zu/%zu max_abs=%.9g max_rel=%.9g ulps=%" PRIu32
         "\n"
         "  vjp:        diffs=%zu/%zu max_abs=%.9g max_rel=%.9g ulps=%" PRIu32
         "\n"
         "  weights:    diffs=%zu/%zu max_abs=%.9g max_rel=%.9g ulps=%" PRIu32
         "\n"
         "  exp_avg:    diffs=%zu/%zu max_abs=%.9g max_rel=%.9g ulps=%" PRIu32
         "\n"
         "  exp_avg_sq: diffs=%zu/%zu max_abs=%.9g max_rel=%.9g ulps=%" PRIu32
         "\n",
         m_logits.words + m_attn.words + m_vjp.words + m_weights.words +
             m_exp_avg.words + m_exp_avg_sq.words,
         m_logits.bit_diffs, m_logits.words, m_logits.max_abs, m_logits.max_rel,
         m_logits.max_ulps, m_attn.bit_diffs, m_attn.words, m_attn.max_abs,
         m_attn.max_rel, m_attn.max_ulps, m_vjp.bit_diffs, m_vjp.words,
         m_vjp.max_abs, m_vjp.max_rel, m_vjp.max_ulps, m_weights.bit_diffs,
         m_weights.words, m_weights.max_abs, m_weights.max_rel,
         m_weights.max_ulps, m_exp_avg.bit_diffs, m_exp_avg.words,
         m_exp_avg.max_abs, m_exp_avg.max_rel, m_exp_avg.max_ulps,
         m_exp_avg_sq.bit_diffs, m_exp_avg_sq.words, m_exp_avg_sq.max_abs,
         m_exp_avg_sq.max_rel, m_exp_avg_sq.max_ulps);

  free(online);
  free(ref);
  free(a2);
  return 0;
}

int main(int argc, char **argv) {
  if (argc == 4 && strcmp(argv[1], "run") == 0)
    return run_provider(argv[2], argv[3]);
  if (argc == 5 && strcmp(argv[1], "compare-m3t") == 0)
    return compare_m3t_bins(argv[2], argv[3], argv[4]);
  if (argc == 5 && strcmp(argv[1], "compare-o2") == 0)
    return compare_o2_bins(argv[2], argv[3], argv[4]);
  fprintf(stderr,
          "Usage:\n"
          "  %s run <a2|reference|online> <out.bin>\n"
          "  %s compare-m3t <a2.bin> <reference.bin> <online.bin>\n"
          "  %s compare-o2 <a2.bin> <reference.bin> <online.bin>\n",
          argv[0], argv[0], argv[0]);
  return 2;
}
