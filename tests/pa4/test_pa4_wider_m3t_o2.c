#define ET_M3T_TESTING 1
#define ET_G3R_SAME_OWNER_SAVE_PRIVATE 1
/* Native M3T + O2 AdamW multi-step training parity & boundary-fault witness. */
#include "../../src/eshkol_transformer/m3t_transport.c"
#include "eshkol_transformer/pa4_wider_attention_abi.h"
#include "o2_optimizer_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr,                                                          \
              "FAIL %s:%d %s [m3t domain=%lld category=%lld code=%lld]\n",      \
              __FILE__, __LINE__, #cond, (long long)error_domain,              \
              (long long)error_category, (long long)error_code);               \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define OK(expr) CHECK((expr) == 0)

enum {
  PROVIDER_A2 = 0,
  PROVIDER_PA4_WIDER_REF = 1,
  PROVIDER_PA4_WIDER_ONLINE = 2
};

enum {
  NUM_UPDATES = 4,
  NUM_MICROBATCHES = 2,
  NUM_PARAMS = 14,
  NUM_MOMENTS = 2,
  NUM_OPTIONS = ET_O2_OPTION_WEIGHT_DECAY + 1,
  VOCAB_SIZE = 256,
  SEQ_LEN = 2,
  LOGITS_COUNT = SEQ_LEN * VOCAB_SIZE,
  ATTN_TENSOR_COUNT = 8,
  TOTAL_PARAM_ELEMS = 1184,
  TRACE_MAGIC = 0x5041344Fu, /* "PA4O" */
  TRACE_VERSION = 1u
};

/* Parameter layout in canonical M3T order (sums to 1,184 f32 elements). */
static const size_t param_counts[NUM_PARAMS] = {
    16, 16, 16, 16, 32, 32, 4, 4, 4, 4, 1024, 4, 4, 8};
static const size_t param_offsets[NUM_PARAMS] = {
    0, 16, 32, 48, 64, 96, 128, 132, 136, 140, 144, 1168, 1172, 1176};

/* Two deterministic token pairs and next-token targets per AdamW update. */
static const int64_t batch_inputs[NUM_MICROBATCHES][SEQ_LEN] = {
    {65, 66}, {255, 0}};
static const size_t batch_targets[NUM_MICROBATCHES][SEQ_LEN] = {
    {66, 67}, {0, 1}};

/* Linear schedule: warmup=2, total=4, min_ratio=0.25 ->
 * update 1: 0.5, update 2: 1.0, update 3: 0.625, update 4: 0.25. */
static const uint32_t expected_schedule_factors[NUM_UPDATES] = {
    UINT32_C(0x3f000000), /* 0.5 */
    UINT32_C(0x3f800000), /* 1.0 */
    UINT32_C(0x3f200000), /* 0.625 */
    UINT32_C(0x3e800000), /* 0.25 */
};

static const uint32_t adamw_options[NUM_OPTIONS] = {
    UINT32_C(0x3d800000), /* lr = 0.0625 */
    UINT32_C(0x3f600000), /* beta1 = 0.875 */
    UINT32_C(0x3f780000), /* beta2 = 0.96875 */
    UINT32_C(0x35800000), /* epsilon = 2^-20 */
    UINT32_C(0x3c800000), /* weight_decay = 0.015625 */
};

/* Isolated linker overrides: attention provider selection + O2/I2 counters. */
static int selected_provider = PROVIDER_A2;
static unsigned attention_resolutions = 0;
static unsigned gradient_plan_prepare_calls = 0;
static unsigned o2_optimizer_step_calls = 0;

const et_kernel_provider_v1 *__real_et_a2_kernel_provider_v1(void);
const et_kernel_provider_v1 *__wrap_et_a2_kernel_provider_v1(void) {
  ++attention_resolutions;
  if (selected_provider == PROVIDER_PA4_WIDER_REF)
    return et_pa4_wider_ref_provider_v1();
  if (selected_provider == PROVIDER_PA4_WIDER_ONLINE)
    return et_pa4_wider_online_provider_v1();
  return __real_et_a2_kernel_provider_v1();
}

int32_t __real_et_f32_gradient_plan_prepare_v1(
    size_t, const et_f32_gradient_contribution_v1 *, uint32_t,
    et_f32_gradient_plan **, et_f32_tensor_error *);
int32_t __wrap_et_f32_gradient_plan_prepare_v1(
    size_t count, const et_f32_gradient_contribution_v1 *rows, uint32_t weight,
    et_f32_gradient_plan **plan, et_f32_tensor_error *error) {
  ++gradient_plan_prepare_calls;
  return __real_et_f32_gradient_plan_prepare_v1(count, rows, weight, plan,
                                                error);
}

int32_t __real_et_o2_optimizer_step_v1(et_o2_optimizer *, et_o2_error_v1 *);
int32_t __wrap_et_o2_optimizer_step_v1(et_o2_optimizer *optimizer,
                                       et_o2_error_v1 *error) {
  ++o2_optimizer_step_calls;
  return __real_et_o2_optimizer_step_v1(optimizer, error);
}

/* Testing helper provided by src/eshkol_transformer/m3t_f32_integration.c. */
extern et_f32_tensor *et_m3t_test_parameter_gradient(et_f32_parameter *);

typedef struct frame_copy {
  uint32_t bits[SLOT_COUNT][1024];
  unsigned char ready[SLOT_COUNT];
} frame_copy;

typedef struct model_state_bits {
  uint32_t weights[TOTAL_PARAM_ELEMS];
  uint32_t moments[NUM_MOMENTS][TOTAL_PARAM_ELEMS];
  uint32_t options[NUM_PARAMS][NUM_OPTIONS];
  uint64_t completed_updates;
  uint32_t schedule_factor_bits;
} model_state_bits;

typedef struct update_record {
  uint32_t completed_updates;
  uint32_t schedule_factor_bits;
  uint32_t pair_loss_bits[NUM_MICROBATCHES];
  uint32_t batch_loss_bits;
  uint32_t reserved0;
  uint32_t logits_bits[NUM_MICROBATCHES][LOGITS_COUNT];
  uint32_t attn_o_bits[NUM_MICROBATCHES][ATTN_TENSOR_COUNT];
  uint32_t attn_do_bits[NUM_MICROBATCHES][ATTN_TENSOR_COUNT];
  uint32_t attn_dq_bits[NUM_MICROBATCHES][ATTN_TENSOR_COUNT];
  uint32_t attn_dk_bits[NUM_MICROBATCHES][ATTN_TENSOR_COUNT];
  uint32_t attn_dv_bits[NUM_MICROBATCHES][ATTN_TENSOR_COUNT];
  uint32_t grad_bits[TOTAL_PARAM_ELEMS];
  uint32_t weight_bits[TOTAL_PARAM_ELEMS];
  uint32_t moment_bits[NUM_MOMENTS][TOTAL_PARAM_ELEMS];
} update_record;

typedef struct trace_file {
  uint32_t magic;
  uint32_t version;
  uint32_t provider_id;
  uint32_t total_plans;
  uint32_t total_updates;
  uint32_t step1_pair0_grad_bits[TOTAL_PARAM_ELEMS];
  uint32_t options_bits[NUM_PARAMS][NUM_OPTIONS];
  update_record steps[NUM_UPDATES];
} trace_file;

_Static_assert(sizeof(update_record) ==
                   (6u + NUM_MICROBATCHES * LOGITS_COUNT +
                    5u * NUM_MICROBATCHES * ATTN_TENSOR_COUNT +
                    (2u + NUM_MOMENTS) * TOTAL_PARAM_ELEMS) *
                       sizeof(uint32_t),
               "update_record must have no padding");
_Static_assert(sizeof(trace_file) ==
                   (5u + TOTAL_PARAM_ELEMS + NUM_PARAMS * NUM_OPTIONS) *
                           sizeof(uint32_t) +
                       NUM_UPDATES * sizeof(update_record),
               "trace_file must have no padding");

static uint32_t float_to_bits(float v) {
  uint32_t bits = 0;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

static float bits_to_float(uint32_t bits) {
  float v = 0.0f;
  memcpy(&v, &bits, sizeof(v));
  return v;
}

static int bits_are_finite(uint32_t bits) {
  return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}

static et_f32_test_live_counts_v1 live_counts(void) {
  et_f32_test_live_counts_v1 c = {.struct_size = sizeof(c)};
  et_f32_test_live_counts_snapshot_v1(&c);
  return c;
}

static void same_live(et_f32_test_live_counts_v1 before) {
  et_f32_test_live_counts_v1 after = live_counts();
  CHECK(memcmp(&before, &after, sizeof(before)) == 0);
}

static void capture_frame(workspace *w, frame_copy *f) {
  memset(f, 0, sizeof(*f));
  memcpy(f->ready, w->ready, sizeof(w->ready));
  for (size_t i = 0; i < SLOT_COUNT; ++i) {
    size_t n = 0;
    et_f32_tensor_error e;
    OK(et_f32_tensor_element_count_v1(w->slots[i], &n, &e));
    CHECK(n <= 1024u);
    OK(et_f32_tensor_copy_bits_to_v1(w->slots[i], f->bits[i], n, &e));
  }
}

static void assert_frame_unchanged(workspace *w, const frame_copy *before) {
  frame_copy *after = malloc(sizeof(*after));
  CHECK(after != NULL);
  capture_frame(w, after);
  CHECK(memcmp(before, after, sizeof(*after)) == 0);
  free(after);
}

static unsigned char model_handles[NUM_PARAMS];

static owner *make_seeded_owner(initializer *s) {
  owner *o = et_m3t_private_owner_create_v1(s);
  CHECK(o != NULL);
  for (int i = 0; i < NUM_PARAMS; ++i)
    OK(et_m3t_private_owner_bind_v1(o, i, &model_handles[i]));
  for (int i = 0; i < NUM_PARAMS; ++i)
    OK(et_m3t_private_owner_initialize_v1(o, i));
  CHECK(et_m3t_private_owner_successor_v1(o) == o->successor);
  OK(et_m3t_private_owner_seal_v1(o));
  OK(et_m3t_private_initializer_seal_v1(o->successor));
  size_t total = 0;
  for (size_t p = 0; p < NUM_PARAMS; ++p) {
    size_t n = 0;
    et_f32_tensor_error e;
    OK(et_f32_tensor_element_count_v1(value(o, p), &n, &e));
    CHECK(n == param_counts[p]);
    CHECK(total == param_offsets[p]);
    total += n;
  }
  CHECK(total == TOTAL_PARAM_ELEMS);
  return o;
}

static et_o2_optimizer *create_o2_optimizer(owner *o) {
  et_o2_optimizer_builder *builder = NULL;
  et_o2_optimizer *optimizer = NULL;
  et_o2_error_v1 err;
  OK(et_o2_optimizer_builder_create_v1(
      NUM_PARAMS, ET_O2_CLIP_NONE, 0u, ET_O2_SCHEDULE_LINEAR,
      2u /* warmup_updates */, NUM_UPDATES /* total_updates */,
      UINT32_C(0x3e800000) /* min_ratio = 0.25 */, &builder, &err));
  for (size_t p = 0; p < NUM_PARAMS; ++p) {
    OK(et_o2_optimizer_builder_set_v1(
        builder, p, o->p[p], o->handles[p],
        adamw_options[ET_O2_OPTION_LEARNING_RATE],
        adamw_options[ET_O2_OPTION_BETA1], adamw_options[ET_O2_OPTION_BETA2],
        adamw_options[ET_O2_OPTION_EPSILON],
        adamw_options[ET_O2_OPTION_WEIGHT_DECAY], &err));
  }
  OK(et_o2_optimizer_builder_finish_v1(&builder, &optimizer, &err));
  CHECK(builder == NULL && optimizer != NULL);
  return optimizer;
}

static const char *expected_provider_impl(int mode) {
  if (mode == PROVIDER_PA4_WIDER_REF)
    return "pa4-wider.cpu-f32.reference";
  if (mode == PROVIDER_PA4_WIDER_ONLINE)
    return "pa4-wider.cpu-f32.online";
  return "a2.cpu-f32.serial";
}

static const char *provider_cli_name(int mode) {
  if (mode == PROVIDER_PA4_WIDER_REF)
    return "pa4-wider-ref";
  if (mode == PROVIDER_PA4_WIDER_ONLINE)
    return "pa4-wider-online";
  return "a2";
}

static void check_attention_provider(void) {
  const uint64_t shape[] = {1, 2, 2, 2, 2, 2};
  const char *operations[] = {"causal-attention.forward",
                              "causal-attention.backward"};
  const char *expected = expected_provider_impl(selected_provider);
  CHECK(attention_resolutions == 1u);
  for (size_t i = 0; i < 2; ++i) {
    et_kernel_request_v1 request = {sizeof(request), operations[i], "f32",
                                    "cpu",           6,             shape,
                                    1,               {0}};
    const et_kernel_capability_v1 *capability = NULL;
    et_kernel_error error;
    OK(et_kernel_runtime_capability_require(
        runtimes[2], "kernel.causal-attention", &request, &capability, &error));
    CHECK(capability != NULL &&
          strcmp(capability->implementation, expected) == 0);
  }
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

/* Exact binary32 mean cross-entropy loss and softmax gradient over [1, 2, 256].
 */
static float compute_ce_loss_and_grad(const uint32_t logits_bits[LOGITS_COUNT],
                                      const size_t targets[SEQ_LEN],
                                      uint32_t dz_bits[LOGITS_COUNT]) {
  float total_loss = 0.0f;
  for (size_t t = 0; t < SEQ_LEN; ++t) {
    const size_t base = t * VOCAB_SIZE;
    const size_t target = targets[t];
    CHECK(target < VOCAB_SIZE);
    float max_logit = bits_to_float(logits_bits[base]);
    CHECK(isfinite(max_logit));
    for (size_t v = 1; v < VOCAB_SIZE; ++v) {
      const float val = bits_to_float(logits_bits[base + v]);
      CHECK(isfinite(val));
      if (val > max_logit)
        max_logit = val;
    }
    float weights[VOCAB_SIZE];
    float sum = 0.0f;
    for (size_t v = 0; v < VOCAB_SIZE; ++v) {
      const float val = bits_to_float(logits_bits[base + v]);
      weights[v] = expf(val - max_logit);
      CHECK(isfinite(weights[v]));
      sum += weights[v];
    }
    CHECK(isfinite(sum) && sum > 0.0f);
    const float target_logit = bits_to_float(logits_bits[base + target]);
    const float pos_loss = (max_logit - target_logit) + logf(sum);
    CHECK(isfinite(pos_loss) && pos_loss >= 0.0f);
    total_loss += pos_loss;
    for (size_t v = 0; v < VOCAB_SIZE; ++v) {
      const float prob = weights[v] / sum;
      const float grad = 0.5f * (prob - (v == target ? 1.0f : 0.0f));
      CHECK(isfinite(grad));
      dz_bits[base + v] = float_to_bits(grad);
    }
  }
  const float mean_loss = 0.5f * total_loss;
  CHECK(isfinite(mean_loss) && mean_loss > 0.0f);
  return mean_loss;
}

static void capture_model_state(owner *o, et_o2_optimizer *optimizer,
                                model_state_bits *out) {
  memset(out, 0, sizeof(*out));
  et_f32_tensor_error fe;
  for (size_t p = 0; p < NUM_PARAMS; ++p) {
    et_f32_tensor *clone = NULL;
    OK(et_f32_parameter_value_snapshot_v1(o->p[p], &clone, &fe));
    OK(et_f32_tensor_copy_bits_to_v1(clone, out->weights + param_offsets[p],
                                     param_counts[p], &fe));
    OK(et_f32_tensor_destroy_v1(&clone, &fe));
  }
  et_o2_optimizer_state *snapshot = NULL;
  et_o2_error_v1 oe;
  size_t entries = 0;
  OK(et_o2_optimizer_state_snapshot_v1(optimizer, &snapshot, &oe));
  OK(et_o2_optimizer_state_entry_count_v1(snapshot, &entries, &oe));
  CHECK(entries == NUM_PARAMS);
  OK(et_o2_optimizer_state_completed_updates_v1(
      snapshot, &out->completed_updates, &oe));
  OK(et_o2_optimizer_schedule_factor_bits_v1(optimizer,
                                             &out->schedule_factor_bits, &oe));
  for (size_t p = 0; p < NUM_PARAMS; ++p) {
    for (uint32_t kind = 0; kind < NUM_MOMENTS; ++kind) {
      OK(et_o2_optimizer_state_copy_moment_bits_v1(
          snapshot, p, kind, out->moments[kind] + param_offsets[p],
          param_counts[p], &oe));
    }
    for (uint32_t opt = 0; opt < NUM_OPTIONS; ++opt) {
      OK(et_o2_optimizer_state_option_bits_v1(snapshot, p, opt,
                                              &out->options[p][opt], &oe));
    }
  }
  OK(et_o2_optimizer_state_release_v1(snapshot, &oe));
}

static void assert_same_model_state(const model_state_bits *a,
                                    const model_state_bits *b) {
  CHECK(memcmp(a->weights, b->weights, sizeof(a->weights)) == 0);
  CHECK(memcmp(a->moments, b->moments, sizeof(a->moments)) == 0);
  CHECK(memcmp(a->options, b->options, sizeof(a->options)) == 0);
  CHECK(a->completed_updates == b->completed_updates);
  CHECK(a->schedule_factor_bits == b->schedule_factor_bits);
}

static void check_all_28_moments_finite_and_nonzero(
    const model_state_bits *state) {
  for (size_t p = 0; p < NUM_PARAMS; ++p) {
    for (uint32_t kind = 0; kind < NUM_MOMENTS; ++kind) {
      uint32_t active = 0;
      for (size_t i = 0; i < param_counts[p]; ++i) {
        const uint32_t bits = state->moments[kind][param_offsets[p] + i];
        CHECK(bits_are_finite(bits));
        if (kind == ET_O2_MOMENT_EXP_AVG_SQ)
          CHECK((bits & UINT32_C(0x80000000)) == 0u);
        active |= bits & UINT32_C(0x7fffffff);
      }
      CHECK(active != 0u);
    }
  }
}

static void check_all_weights_finite(const model_state_bits *state) {
  for (size_t i = 0; i < TOTAL_PARAM_ELEMS; ++i)
    CHECK(bits_are_finite(state->weights[i]));
}

static void read_tensor_bits(const et_f32_tensor *t, uint32_t *dst,
                             size_t expected_count) {
  size_t count = 0;
  et_f32_tensor_error fe;
  OK(et_f32_tensor_element_count_v1(t, &count, &fe));
  CHECK(count == expected_count);
  OK(et_f32_tensor_copy_bits_to_v1(t, dst, count, &fe));
  for (size_t i = 0; i < count; ++i)
    CHECK(bits_are_finite(dst[i]));
}

static void inject_boundary_fault_and_verify_atomicity(
    owner *o, et_o2_optimizer *optimizer, workspace *w, input *in,
    logits *output, logits *upstream, frame_copy *frame_before,
    int reverse_phase, uint32_t pre_fault_logits_out[LOGITS_COUNT]) {
  model_state_bits state_before, state_after;
  capture_model_state(o, optimizer, &state_before);
  const unsigned plans_before = gradient_plan_prepare_calls;
  const unsigned steps_before = o2_optimizer_step_calls;
  const et_f32_test_live_counts_v1 live_before = live_counts();

  OK(et_m3t_private_input_copy_v1(in, batch_inputs[0][0], batch_inputs[0][1]));
  OK(et_m3t_private_workspace_begin_v1(w, in, 1));
  forward_before_attention(w);

  if (reverse_phase) {
    /* Complete forward cleanly, then inject malformed mask at backward. */
    OK(et_m3t_private_attention_v1(w, 0));
    forward_after_attention(w);
    OK(et_m3t_private_workspace_copy_logits_v1(w, output));
    uint32_t z_bits[LOGITS_COUNT], dz_bits[LOGITS_COUNT];
    read_tensor_bits(output->tensor, z_bits, LOGITS_COUNT);
    if (pre_fault_logits_out != NULL)
      memcpy(pre_fault_logits_out, z_bits, sizeof(z_bits));
    (void)compute_ce_loss_and_grad(z_bits, batch_targets[0], dz_bits);
    et_f32_tensor_error fe;
    OK(et_f32_tensor_copy_bits_from_v1(upstream->tensor, dz_bits, LOGITS_COUNT,
                                       &fe));
    OK(et_m3t_private_workspace_vjp_begin_v1(w, upstream));
    reverse_before_attention(w);
  }

  CHECK(w->keep[0] == 1u);
  w->keep[0] = 2u;
  capture_frame(w, frame_before);
  const et_f32_test_live_counts_v1 live_at_call = live_counts();

  CHECK(et_m3t_private_attention_v1(w, reverse_phase) ==
        ET_KERNEL_ERROR_INVALID_ARGUMENT);
  CHECK(error_domain == 1 &&
        error_category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
        error_code == ET_KERNEL_CODE_INVALID_BUFFER);
  CHECK(w->keep[0] == 2u && !w->busy && w->r.state == 1 + reverse_phase &&
        w->model->active == w);
  assert_frame_unchanged(w, frame_before);
  same_live(live_at_call);

  /* Verify all tensor borrows (including i64 positions & f32 slots) released. */
  et_i64_tensor_borrow *pos_borrow = NULL;
  et_i64_tensor_error ie;
  OK(et_i64_tensor_borrow_begin_v1(w->positions, &pos_borrow, &ie));
  OK(et_i64_tensor_borrow_end_v1(&pos_borrow, &ie));
  CHECK(pos_borrow == NULL);

  /* Restore mask and reset workspace cleanly (workspace_unborrowed checks all
   * 14 saved tensors, all SLOT_COUNT slot tensors, epsilon, ids, positions). */
  w->keep[0] = 1u;
  OK(et_m3t_private_workspace_reset_v1(w));
  CHECK(o->active == NULL && w->r.state == 0);
  same_live(live_before);

  /* Verify 0 O2 gradient-plan/step calls and byte-identical model + O2 state. */
  CHECK(gradient_plan_prepare_calls == plans_before);
  CHECK(o2_optimizer_step_calls == steps_before);
  OK(et_o2_optimizer_require_absent_gradients_v1(optimizer, NULL));
  capture_model_state(o, optimizer, &state_after);
  assert_same_model_state(&state_after, &state_before);
}

/* Verify that when pa4-wider-online backward receives a2's exact step-1 forward
 * output (AH) and therefore exact upstream dO (DAH), its backward attention
 * outputs (dQ, dK, dV) and all 14 M3T parameter gradients match a2 bit-for-bit.
 */
static void verify_online_backward_matches_a2_step1(
    owner *o, workspace *w, input *in, logits *output, logits *upstream,
    const char *a2_trace_path) {
  trace_file *a2 = malloc(sizeof(*a2));
  CHECK(a2 != NULL);
  FILE *fp = fopen(a2_trace_path, "rb");
  CHECK(fp != NULL);
  CHECK(fread(a2, sizeof(*a2), 1, fp) == 1u);
  CHECK(fclose(fp) == 0);
  CHECK(a2->magic == TRACE_MAGIC && a2->version == TRACE_VERSION &&
        a2->provider_id == PROVIDER_A2);

  OK(et_m3t_private_input_copy_v1(in, batch_inputs[0][0], batch_inputs[0][1]));
  OK(et_m3t_private_workspace_begin_v1(w, in, 1));
  forward_before_attention(w);

  /* Inject A2's exact forward attention output AH into slot AH. */
  et_f32_tensor_error fe;
  OK(et_f32_tensor_copy_bits_from_v1(
      w->slots[AH], a2->steps[0].attn_o_bits[0], ATTN_TENSOR_COUNT, &fe));
  w->ready[AH] = 1u;

  forward_after_attention(w);
  OK(et_m3t_private_workspace_copy_logits_v1(w, output));
  uint32_t z_bits[LOGITS_COUNT], dz_bits[LOGITS_COUNT];
  read_tensor_bits(output->tensor, z_bits, LOGITS_COUNT);
  CHECK(memcmp(z_bits, a2->steps[0].logits_bits[0], sizeof(z_bits)) == 0);

  (void)compute_ce_loss_and_grad(z_bits, batch_targets[0], dz_bits);
  OK(et_f32_tensor_copy_bits_from_v1(upstream->tensor, dz_bits, LOGITS_COUNT,
                                     &fe));
  OK(et_m3t_private_workspace_vjp_begin_v1(w, upstream));
  reverse_before_attention(w);

  /* Upstream dO entering attention backward must match A2 bit-for-bit. */
  uint32_t dah_bits[ATTN_TENSOR_COUNT];
  read_tensor_bits(w->slots[DAH], dah_bits, ATTN_TENSOR_COUNT);
  CHECK(memcmp(dah_bits, a2->steps[0].attn_do_bits[0], sizeof(dah_bits)) == 0);

  /* Run PA4-Wider online backward on A2's exact dO. */
  OK(et_m3t_private_attention_v1(w, 1));
  reverse_after_attention(w);
  OK(et_m3t_private_workspace_check_primals_v1(w, 1));

  uint32_t dq[ATTN_TENSOR_COUNT], dk[ATTN_TENSOR_COUNT], dv[ATTN_TENSOR_COUNT];
  read_tensor_bits(w->slots[DQH], dq, ATTN_TENSOR_COUNT);
  read_tensor_bits(w->slots[DKH], dk, ATTN_TENSOR_COUNT);
  read_tensor_bits(w->slots[DVH], dv, ATTN_TENSOR_COUNT);
  CHECK(memcmp(dq, a2->steps[0].attn_dq_bits[0], sizeof(dq)) == 0);
  CHECK(memcmp(dk, a2->steps[0].attn_dk_bits[0], sizeof(dk)) == 0);
  CHECK(memcmp(dv, a2->steps[0].attn_dv_bits[0], sizeof(dv)) == 0);

  uint32_t param_grads[TOTAL_PARAM_ELEMS];
  for (size_t p = 0; p < NUM_PARAMS; ++p) {
    et_f32_tensor *g = et_m3t_private_workspace_gradient_v1(w, (int64_t)p);
    CHECK(g != NULL);
    read_tensor_bits(g, param_grads + param_offsets[p], param_counts[p]);
  }
  CHECK(memcmp(param_grads, a2->step1_pair0_grad_bits, sizeof(param_grads)) ==
        0);

  OK(et_m3t_private_workspace_reset_v1(w));
  CHECK(o->active == NULL);
  free(a2);
  printf("STEP1-ONLINE-BWD-ON-A2-DO: 24/24 attn grad words and 1184/1184 "
         "param grad words bitwise equal\n");
}

static int run_provider(const char *provider_name, const char *trace_path,
                        const char *step1_a2_trace_path) {
  if (strcmp(provider_name, "a2") == 0)
    selected_provider = PROVIDER_A2;
  else if (strcmp(provider_name, "pa4-wider-ref") == 0)
    selected_provider = PROVIDER_PA4_WIDER_REF;
  else if (strcmp(provider_name, "pa4-wider-online") == 0)
    selected_provider = PROVIDER_PA4_WIDER_ONLINE;
  else {
    fprintf(stderr, "unknown provider: %s\n", provider_name);
    return EXIT_FAILURE;
  }

  initializer *seed = et_m3t_private_initializer_create_v1(1729);
  CHECK(seed != NULL);
  OK(et_m3t_private_initializer_seal_v1(seed));

  owner *o = make_seeded_owner(seed);
  check_attention_provider();
  et_o2_optimizer *optimizer = create_o2_optimizer(o);

  const et_f32_test_live_counts_v1 baseline = live_counts();
  workspace *w = et_m3t_private_workspace_create_v1(o);
  input *in = et_m3t_private_input_create_v1();
  logits *upstream = et_m3t_private_logits_create_v1();
  logits *output = et_m3t_private_logits_create_v1();
  frame_copy *frame_before = malloc(sizeof(*frame_before));
  trace_file *trace = calloc(1u, sizeof(*trace));
  CHECK(w && in && upstream && output && frame_before && trace);

  /* Optional step-1 online backward exactness check using A2's forward AH/dO
   * before any weight update occurs (leaves optimizer and weights untouched). */
  if (selected_provider == PROVIDER_PA4_WIDER_ONLINE &&
      step1_a2_trace_path != NULL) {
    verify_online_backward_matches_a2_step1(o, w, in, output, upstream,
                                            step1_a2_trace_path);
  }

  trace->magic = TRACE_MAGIC;
  trace->version = TRACE_VERSION;
  trace->provider_id = (uint32_t)selected_provider;

  float prev_batch_loss = 0.0f;

  for (size_t u = 0; u < NUM_UPDATES; ++u) {
    update_record *rec = &trace->steps[u];
    uint32_t pre_fault_logits[LOGITS_COUNT];
    int check_retry_logits = 0;

    /* Boundary fault #1: before update 2 (u == 1), malformed mask at attention
     * forward boundary. */
    if (u == 1) {
      inject_boundary_fault_and_verify_atomicity(o, optimizer, w, in, output,
                                                 upstream, frame_before, 0,
                                                 NULL);
    }

    /* Boundary fault #2: before update 3 (u == 2), malformed mask at attention
     * backward boundary (after forward completes). */
    if (u == 2) {
      inject_boundary_fault_and_verify_atomicity(o, optimizer, w, in, output,
                                                 upstream, frame_before, 1,
                                                 pre_fault_logits);
      check_retry_logits = 1;
    }

    uint32_t sched_before = 0;
    et_o2_error_v1 oe;
    OK(et_o2_optimizer_schedule_factor_bits_v1(optimizer, &sched_before, &oe));
    CHECK(sched_before == expected_schedule_factors[u]);
    rec->schedule_factor_bits = sched_before;

    model_state_bits state_before;
    capture_model_state(o, optimizer, &state_before);
    CHECK(state_before.completed_updates == (uint64_t)u);

    const unsigned plans_before_update = gradient_plan_prepare_calls;
    const unsigned steps_before_update = o2_optimizer_step_calls;

    float pair_losses[NUM_MICROBATCHES];
    for (size_t mb = 0; mb < NUM_MICROBATCHES; ++mb) {
      OK(et_m3t_private_input_copy_v1(in, batch_inputs[mb][0],
                                      batch_inputs[mb][1]));
      OK(et_m3t_private_workspace_begin_v1(w, in, 1));
      forward_before_attention(w);
      OK(et_m3t_private_attention_v1(w, 0));
      forward_after_attention(w);
      OK(et_m3t_private_workspace_copy_logits_v1(w, output));

      read_tensor_bits(output->tensor, rec->logits_bits[mb], LOGITS_COUNT);
      if (check_retry_logits && mb == 0) {
        /* Exact same-batch retry after aborted backward reproduces forward
         * logits bit-for-bit. */
        CHECK(memcmp(rec->logits_bits[mb], pre_fault_logits,
                     sizeof(pre_fault_logits)) == 0);
      }

      uint32_t dz_bits[LOGITS_COUNT];
      pair_losses[mb] = compute_ce_loss_and_grad(
          rec->logits_bits[mb], batch_targets[mb], dz_bits);
      rec->pair_loss_bits[mb] = float_to_bits(pair_losses[mb]);

      et_f32_tensor_error fe;
      OK(et_f32_tensor_copy_bits_from_v1(upstream->tensor, dz_bits,
                                         LOGITS_COUNT, &fe));
      OK(et_m3t_private_workspace_vjp_begin_v1(w, upstream));
      reverse_before_attention(w);
      OK(et_m3t_private_attention_v1(w, 1));
      reverse_after_attention(w);
      OK(et_m3t_private_workspace_check_primals_v1(w, 1));

      read_tensor_bits(w->slots[AH], rec->attn_o_bits[mb], ATTN_TENSOR_COUNT);
      read_tensor_bits(w->slots[DAH], rec->attn_do_bits[mb], ATTN_TENSOR_COUNT);
      read_tensor_bits(w->slots[DQH], rec->attn_dq_bits[mb], ATTN_TENSOR_COUNT);
      read_tensor_bits(w->slots[DKH], rec->attn_dk_bits[mb], ATTN_TENSOR_COUNT);
      read_tensor_bits(w->slots[DVH], rec->attn_dv_bits[mb], ATTN_TENSOR_COUNT);

      if (u == 0 && mb == 0) {
        for (size_t p = 0; p < NUM_PARAMS; ++p) {
          et_f32_tensor *g = et_m3t_private_workspace_gradient_v1(w, (int64_t)p);
          CHECK(g != NULL);
          read_tensor_bits(g, trace->step1_pair0_grad_bits + param_offsets[p],
                           param_counts[p]);
        }
      }

      et_f32_gradient_contribution_v1 contributions[NUM_PARAMS];
      for (size_t p = 0; p < NUM_PARAMS; ++p) {
        et_f32_tensor *g = et_m3t_private_workspace_gradient_v1(w, (int64_t)p);
        CHECK(g != NULL);
        contributions[p] = (et_f32_gradient_contribution_v1){
            .struct_size = sizeof(contributions[p]),
            .destination = o->p[p],
            .weighted_numerator = g,
            .expected_ordinal = (uint64_t)mb,
        };
      }
      et_f32_gradient_plan *plan = NULL;
      OK(et_f32_gradient_plan_prepare_v1(
          NUM_PARAMS, contributions, UINT32_C(0x3f800000) /* weight = 1.0 */,
          &plan, &fe));
      OK(et_f32_gradient_plan_commit_v1(plan, &fe));
      OK(et_f32_gradient_plan_release_v1(&plan, &fe));
      CHECK(plan == NULL);

      OK(et_m3t_private_workspace_reset_v1(w));
      CHECK(o->active == NULL && et_m3t_private_workspace_gradient_v1(w, 0) == NULL);
    }

    const float batch_loss = 0.5f * (pair_losses[0] + pair_losses[1]);
    CHECK(isfinite(batch_loss) && batch_loss > 0.0f);
    if (u > 0)
      CHECK(batch_loss < prev_batch_loss);
    prev_batch_loss = batch_loss;
    rec->batch_loss_bits = float_to_bits(batch_loss);

    /* Record accumulated 14 parameter gradient numerators right before O2 step. */
    for (size_t p = 0; p < NUM_PARAMS; ++p) {
      et_f32_tensor *acc = et_m3t_test_parameter_gradient(o->p[p]);
      CHECK(acc != NULL);
      read_tensor_bits(acc, rec->grad_bits + param_offsets[p], param_counts[p]);
    }

    OK(et_o2_optimizer_step_v1(optimizer, &oe));
    OK(et_o2_optimizer_zero_grad_v1(optimizer, &oe));
    OK(et_o2_optimizer_require_absent_gradients_v1(optimizer, &oe));

    CHECK(gradient_plan_prepare_calls == plans_before_update + NUM_MICROBATCHES);
    CHECK(o2_optimizer_step_calls == steps_before_update + 1u);

    model_state_bits state_after;
    capture_model_state(o, optimizer, &state_after);
    CHECK(state_after.completed_updates == (uint64_t)(u + 1u));
    CHECK(memcmp(state_after.weights, state_before.weights,
                 sizeof(state_after.weights)) != 0);
    check_all_weights_finite(&state_after);
    check_all_28_moments_finite_and_nonzero(&state_after);

    rec->completed_updates = (uint32_t)state_after.completed_updates;
    memcpy(rec->weight_bits, state_after.weights, sizeof(rec->weight_bits));
    memcpy(rec->moment_bits, state_after.moments, sizeof(rec->moment_bits));
    if (u == NUM_UPDATES - 1u)
      memcpy(trace->options_bits, state_after.options,
             sizeof(trace->options_bits));
  }

  /* Prove --wrap interceptors fired the exact expected number of times. */
  CHECK(gradient_plan_prepare_calls == NUM_UPDATES * NUM_MICROBATCHES);
  CHECK(o2_optimizer_step_calls == NUM_UPDATES);
  trace->total_plans = gradient_plan_prepare_calls;
  trace->total_updates = o2_optimizer_step_calls;

  FILE *out_fp = fopen(trace_path, "wb");
  CHECK(out_fp != NULL);
  CHECK(fwrite(trace, sizeof(*trace), 1u, out_fp) == 1u);
  CHECK(fclose(out_fp) == 0);

  printf("PROVIDER %s (%s): updates=%u plans=%u losses=%.9g->%.9g->%.9g->%.9g "
         "fwd_fault_atomic=PASS bwd_fault_atomic=PASS\n",
         provider_cli_name(selected_provider),
         expected_provider_impl(selected_provider), trace->total_updates,
         trace->total_plans,
         (double)bits_to_float(trace->steps[0].batch_loss_bits),
         (double)bits_to_float(trace->steps[1].batch_loss_bits),
         (double)bits_to_float(trace->steps[2].batch_loss_bits),
         (double)bits_to_float(trace->steps[3].batch_loss_bits));

  free(trace);
  free(frame_before);
  OK(et_m3t_private_workspace_release_v1(w));
  OK(et_m3t_private_workspace_release_v1(w));
  CHECK(et_m3t_private_workspace_begin_v1(w, in, 1) == ET_M3T_INVALID_STATE);
  OK(et_m3t_private_input_release_v1(in));
  OK(et_m3t_private_logits_release_v1(upstream));
  OK(et_m3t_private_logits_release_v1(output));
  same_live(baseline);
  CHECK(fflush(stdout) == 0);
  return EXIT_SUCCESS;
}

typedef struct diff_stats {
  double max_abs;
  double max_rel;
  size_t diff_words;
  size_t total_words;
} diff_stats;

static void accumulate_diff(const uint32_t *a, const uint32_t *b, size_t count,
                            diff_stats *stats) {
  for (size_t i = 0; i < count; ++i) {
    CHECK(bits_are_finite(a[i]) && bits_are_finite(b[i]));
    ++stats->total_words;
    if (a[i] != b[i]) {
      ++stats->diff_words;
      const double fa = (double)bits_to_float(a[i]);
      const double fb = (double)bits_to_float(b[i]);
      const double abs_diff = fabs(fa - fb);
      const double scale = fmax(fabs(fa), fabs(fb));
      const double rel_diff = scale > 0.0 ? abs_diff / scale : 0.0;
      if (abs_diff > stats->max_abs)
        stats->max_abs = abs_diff;
      if (rel_diff > stats->max_rel)
        stats->max_rel = rel_diff;
    }
  }
}

static void check_tol(const uint32_t *a, const uint32_t *b, size_t count,
                      double abs_tol, double rel_tol, const char *label,
                      size_t update_num) {
  for (size_t i = 0; i < count; ++i) {
    const double fa = (double)bits_to_float(a[i]);
    const double fb = (double)bits_to_float(b[i]);
    const double abs_diff = fabs(fa - fb);
    const double limit = abs_tol + rel_tol * fmax(fabs(fa), fabs(fb));
    if (abs_diff > limit) {
      fprintf(stderr,
              "TOLERANCE FAIL update=%zu field=%s idx=%zu a=%.9g b=%.9g "
              "abs=%.9g limit=%.9g\n",
              update_num, label, i, fa, fb, abs_diff, limit);
      exit(EXIT_FAILURE);
    }
  }
}

static trace_file *load_trace(const char *path, uint32_t expected_provider) {
  trace_file *t = malloc(sizeof(*t));
  CHECK(t != NULL);
  FILE *fp = fopen(path, "rb");
  CHECK(fp != NULL);
  CHECK(fread(t, sizeof(*t), 1u, fp) == 1u);
  int extra = fgetc(fp);
  CHECK(extra == EOF);
  CHECK(fclose(fp) == 0);
  CHECK(t->magic == TRACE_MAGIC && t->version == TRACE_VERSION);
  CHECK(t->provider_id == expected_provider);
  CHECK(t->total_plans == NUM_UPDATES * NUM_MICROBATCHES);
  CHECK(t->total_updates == NUM_UPDATES);
  return t;
}

static int compare_traces(const char *a2_path, const char *ref_path,
                          const char *online_path) {
  trace_file *a2 = load_trace(a2_path, PROVIDER_A2);
  trace_file *ref = load_trace(ref_path, PROVIDER_PA4_WIDER_REF);
  trace_file *online = load_trace(online_path, PROVIDER_PA4_WIDER_ONLINE);

  /* 1. PA4-Wider reference vs A2: BIT-FOR-BIT EXACT EQUALITY on every word. */
  CHECK(ref->total_plans == a2->total_plans);
  CHECK(ref->total_updates == a2->total_updates);
  CHECK(memcmp(ref->step1_pair0_grad_bits, a2->step1_pair0_grad_bits,
               sizeof(a2->step1_pair0_grad_bits)) == 0);
  CHECK(memcmp(ref->options_bits, a2->options_bits, sizeof(a2->options_bits)) ==
        0);
  CHECK(memcmp(ref->steps, a2->steps, sizeof(a2->steps)) == 0);

  const size_t per_update_words =
      1u /* schedule_factor */ + NUM_MICROBATCHES + 1u /* losses */ +
      NUM_MICROBATCHES * LOGITS_COUNT +
      5u * NUM_MICROBATCHES * ATTN_TENSOR_COUNT +
      (2u + NUM_MOMENTS) * TOTAL_PARAM_ELEMS;
  const size_t total_ref_words = NUM_UPDATES * per_update_words;

  /* 2. PA4-Wider online vs A2: tight finite tolerances + detailed metrics. */
  CHECK(memcmp(online->options_bits, a2->options_bits,
               sizeof(a2->options_bits)) == 0);

  /* Tight PA4-Wider finite tolerance across 4 live AdamW updates on seed-1729
   * M3T (matches the standalone PA4-Wider parity bound 3e-7 + 3e-6 * scale). */
  const double ABS_TOL = 3.0e-7, REL_TOL = 3.0e-6;

  diff_stats all_logits = {0}, all_losses = {0}, all_attn = {0},
             all_grads = {0}, all_weights = {0}, all_moments = {0};

  for (size_t u = 0; u < NUM_UPDATES; ++u) {
    const update_record *ua = &a2->steps[u];
    const update_record *uo = &online->steps[u];
    CHECK(ua->completed_updates == (uint32_t)(u + 1u));
    CHECK(uo->completed_updates == ua->completed_updates);
    CHECK(uo->schedule_factor_bits == ua->schedule_factor_bits);
    if (u > 0) {
      CHECK(bits_to_float(ua->batch_loss_bits) <
            bits_to_float(a2->steps[u - 1u].batch_loss_bits));
      CHECK(bits_to_float(uo->batch_loss_bits) <
            bits_to_float(online->steps[u - 1u].batch_loss_bits));
    }

    diff_stats ul = {0}, uloss = {0}, uattn = {0}, ug = {0}, uw = {0}, um = {0};

    accumulate_diff(&ua->logits_bits[0][0], &uo->logits_bits[0][0],
                    NUM_MICROBATCHES * LOGITS_COUNT, &ul);
    accumulate_diff(&ua->logits_bits[0][0], &uo->logits_bits[0][0],
                    NUM_MICROBATCHES * LOGITS_COUNT, &all_logits);
    check_tol(&ua->logits_bits[0][0], &uo->logits_bits[0][0],
              NUM_MICROBATCHES * LOGITS_COUNT, ABS_TOL, REL_TOL, "logits",
              u + 1u);

    uint32_t la[3] = {ua->pair_loss_bits[0], ua->pair_loss_bits[1],
                      ua->batch_loss_bits};
    uint32_t lo[3] = {uo->pair_loss_bits[0], uo->pair_loss_bits[1],
                      uo->batch_loss_bits};
    accumulate_diff(la, lo, 3u, &uloss);
    accumulate_diff(la, lo, 3u, &all_losses);
    check_tol(la, lo, 3u, ABS_TOL, REL_TOL, "loss", u + 1u);

    const uint32_t *attn_a[5] = {
        &ua->attn_o_bits[0][0], &ua->attn_do_bits[0][0],
        &ua->attn_dq_bits[0][0], &ua->attn_dk_bits[0][0],
        &ua->attn_dv_bits[0][0]};
    const uint32_t *attn_o[5] = {
        &uo->attn_o_bits[0][0], &uo->attn_do_bits[0][0],
        &uo->attn_dq_bits[0][0], &uo->attn_dk_bits[0][0],
        &uo->attn_dv_bits[0][0]};
    const char *attn_names[5] = {"attn_o", "attn_do", "attn_dq", "attn_dk",
                                 "attn_dv"};
    for (size_t k = 0; k < 5u; ++k) {
      accumulate_diff(attn_a[k], attn_o[k],
                      NUM_MICROBATCHES * ATTN_TENSOR_COUNT, &uattn);
      accumulate_diff(attn_a[k], attn_o[k],
                      NUM_MICROBATCHES * ATTN_TENSOR_COUNT, &all_attn);
      check_tol(attn_a[k], attn_o[k], NUM_MICROBATCHES * ATTN_TENSOR_COUNT,
                ABS_TOL, REL_TOL, attn_names[k], u + 1u);
    }

    accumulate_diff(ua->grad_bits, uo->grad_bits, TOTAL_PARAM_ELEMS, &ug);
    accumulate_diff(ua->grad_bits, uo->grad_bits, TOTAL_PARAM_ELEMS,
                    &all_grads);
    check_tol(ua->grad_bits, uo->grad_bits, TOTAL_PARAM_ELEMS, ABS_TOL, REL_TOL,
              "grads", u + 1u);

    accumulate_diff(ua->weight_bits, uo->weight_bits, TOTAL_PARAM_ELEMS, &uw);
    accumulate_diff(ua->weight_bits, uo->weight_bits, TOTAL_PARAM_ELEMS,
                    &all_weights);
    check_tol(ua->weight_bits, uo->weight_bits, TOTAL_PARAM_ELEMS, ABS_TOL,
              REL_TOL, "weights", u + 1u);

    accumulate_diff(&ua->moment_bits[0][0], &uo->moment_bits[0][0],
                    NUM_MOMENTS * TOTAL_PARAM_ELEMS, &um);
    accumulate_diff(&ua->moment_bits[0][0], &uo->moment_bits[0][0],
                    NUM_MOMENTS * TOTAL_PARAM_ELEMS, &all_moments);
    check_tol(&ua->moment_bits[0][0], &uo->moment_bits[0][0],
              NUM_MOMENTS * TOTAL_PARAM_ELEMS, ABS_TOL, REL_TOL, "moments",
              u + 1u);

    printf("ONLINE-VS-A2 update=%zu sched=%.6g "
           "logits(diff=%zu/%zu max_abs=%.6e max_rel=%.6e) "
           "loss(diff=%zu/%zu max_abs=%.6e max_rel=%.6e) "
           "attn(diff=%zu/%zu max_abs=%.6e max_rel=%.6e) "
           "grads(diff=%zu/%zu max_abs=%.6e max_rel=%.6e) "
           "weights(diff=%zu/%zu max_abs=%.6e max_rel=%.6e) "
           "moments(diff=%zu/%zu max_abs=%.6e max_rel=%.6e)\n",
           u + 1u, (double)bits_to_float(ua->schedule_factor_bits),
           ul.diff_words, ul.total_words, ul.max_abs, ul.max_rel,
           uloss.diff_words, uloss.total_words, uloss.max_abs, uloss.max_rel,
           uattn.diff_words, uattn.total_words, uattn.max_abs, uattn.max_rel,
           ug.diff_words, ug.total_words, ug.max_abs, ug.max_rel,
           uw.diff_words, uw.total_words, uw.max_abs, uw.max_rel,
           um.diff_words, um.total_words, um.max_abs, um.max_rel);
  }

  printf("PA4-WIDER-M3T-O2-COMPARE-PASS: ref_vs_a2_bitwise_words=%zu/%zu "
         "online_diff_words(logits=%zu/%zu loss=%zu/%zu attn=%zu/%zu "
         "grads=%zu/%zu weights=%zu/%zu moments=%zu/%zu) "
         "online_max_abs(logits=%.6e loss=%.6e attn=%.6e grads=%.6e "
         "weights=%.6e moments=%.6e) "
         "online_max_rel(logits=%.6e loss=%.6e attn=%.6e grads=%.6e "
         "weights=%.6e moments=%.6e)\n",
         total_ref_words, total_ref_words, all_logits.diff_words,
         all_logits.total_words, all_losses.diff_words, all_losses.total_words,
         all_attn.diff_words, all_attn.total_words, all_grads.diff_words,
         all_grads.total_words, all_weights.diff_words, all_weights.total_words,
         all_moments.diff_words, all_moments.total_words, all_logits.max_abs,
         all_losses.max_abs, all_attn.max_abs, all_grads.max_abs,
         all_weights.max_abs, all_moments.max_abs, all_logits.max_rel,
         all_losses.max_rel, all_attn.max_rel, all_grads.max_rel,
         all_weights.max_rel, all_moments.max_rel);

  free(a2);
  free(ref);
  free(online);
  CHECK(fflush(stdout) == 0);
  return EXIT_SUCCESS;
}

int main(int argc, char **argv) {
  if (argc >= 4 && strcmp(argv[1], "run") == 0 && argc <= 5) {
    return run_provider(argv[2], argv[3], argc == 5 ? argv[4] : NULL);
  }
  if (argc == 5 && strcmp(argv[1], "compare") == 0) {
    return compare_traces(argv[2], argv[3], argv[4]);
  }
  fprintf(stderr,
          "usage:\n"
          "  %s run <a2|pa4-wider-ref|pa4-wider-online> <trace.bin> "
          "[a2_step1_trace.bin]\n"
          "  %s compare <a2.bin> <ref.bin> <online.bin>\n",
          argv[0], argv[0]);
  return EXIT_FAILURE;
}
