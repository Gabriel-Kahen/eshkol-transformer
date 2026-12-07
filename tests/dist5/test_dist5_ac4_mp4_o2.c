#define _POSIX_C_SOURCE 200809L

#include "eshkol_transformer/ac4_checkpointing_abi.h"
#include "eshkol_transformer/dist5_collectives_abi.h"
#include "eshkol_transformer/kernel_abi.h"
#include "eshkol_transformer/mp4_loss_scaler_record.h"
#include "eshkol_transformer/mp4_mixed_precision_abi.h"
#include "o2_optimizer_internal.h"

#include <errno.h>
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))
#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,         \
              #condition);                                                     \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

enum {
  WORLD = 3,
  LAYERS = 3,
  BATCH = 2,
  TOKENS = 3,
  Q_HEADS = 4,
  KV_HEADS = 2,
  HEAD_DIM = 2,
  WIDTH = Q_HEADS * HEAD_DIM,
  KV_WIDTH = KV_HEADS * HEAD_DIM,
  ROWS = BATCH * TOKENS,
  ACT_FLOATS = ROWS * WIDTH,
  PER_LAYER = 2 * WIDTH + 5 * WIDTH * WIDTH + 2 * KV_WIDTH * WIDTH,
  TENSORS = 9 * LAYERS,
  WEIGHT_WORDS = LAYERS * PER_LAYER,
  TILE = 8,
  ATTEMPTS = 5,
  ACCEPTED_UPDATES = 4,
  OPTION_COUNT = ET_O2_OPTION_WEIGHT_DECAY + 1,
  TIMEOUT_MS = 10000,
  RETAINED_WORKSPACE_BYTES = 11712,
  REPLAY_WORKSPACE_BYTES = 5056,
  EXPECTED_REPLAY_FORWARDS = 8
};

enum {
  GRAD_CLEAN = 0,
  GRAD_NARROW_REJECT = 1,
  GRAD_UNSCALE_OVERFLOW = 2,
  GRAD_F32_SCALE_OVERFLOW = 3
};

enum {
  TAG_AC4_PRE_CAP = 100,
  TAG_AC4_PRE_CAP_GATHER = 101,
  TAG_DIST5_PRE_NAN = 102,
  TAG_DIST5_PRE_INF = 103,
  TAG_DIST5_PRE_GATHER = 104,
  TAG_AC4_LIVE_CAP = 105,
  TAG_AC4_LIVE_CAP_GATHER = 106,
  TAG_DIST5_LIVE_NAN = 107,
  TAG_DIST5_LIVE_GATHER = 108,
  TAG_CALIBRATE_BASE = 200,
  TAG_STEP_WEIGHTED_BASE = 300,
  TAG_STEP_GATHER_BASE = 400
};

_Static_assert(WIDTH == 8 && KV_WIDTH == 4 && ROWS == 6 && ACT_FLOATS == 48,
               "unexpected AC4 GQA geometry");
_Static_assert(PER_LAYER == 400 && TENSORS == 27 && WEIGHT_WORDS == 1200,
               "unexpected AC4 parameter layout");
_Static_assert(WEIGHT_WORDS % TILE == 0, "weights must tile cleanly for MP4");

static const float DROPOUT_RATE = 0.2f;
static const float RMS_EPSILON = 0.125f;
static const float DIST5_PROBE_LR = 0x1p-20f;
static const uint64_t BASE_SEED = UINT64_C(0x570efdb000311fb0);
static const uint64_t TILE_SHAPE[1] = {TILE};

static const et_ac4_shape_v1 MODEL_SHAPE = {
    .layers = LAYERS,
    .batch = BATCH,
    .tokens = TOKENS,
    .query_heads = Q_HEADS,
    .kv_heads = KV_HEADS,
    .head_dim = HEAD_DIM,
};

typedef struct mp4_format {
  const char *dtype;
  const char *cast_cap;
  const char *cast_op;
  const char *unscale_op;
  float max_scale;
  float desired_raw_fault;
  float finite_narrow_limit;
  float atol;
  float rtol;
} mp4_format;

static const mp4_format FORMATS[2] = {
    {"f16", "kernel.cast-f16", "cast.f32-to-f16", "grad.unscale-f16-to-f32",
     32.0f, 2200.0f, 65504.0f, 2e-5f, 0.005f},
    {"bf16", "kernel.cast-bf16", "cast.f32-to-bf16", "grad.unscale-bf16-to-f32",
     0x1p127f, 0x1.ff8p0f, 0x1.ffp127f, 1e-4f, 0.02f},
};

typedef struct attempt_spec {
  uint64_t ac4_step;
  unsigned masks[WORLD];
  int64_t counts[WORLD];
  int64_t total_count;
  uint8_t is_overflow_reject;
  uint8_t is_overflow_retry;
  uint8_t expected_at_max_scale;
  uint32_t expected_clean_steps;
  uint64_t expected_completed_updates;
  uint32_t expected_schedule_factor_bits;
} attempt_spec;

static const attempt_spec SCHEDULE[ATTEMPTS] = {
    /* Attempt 0: Update 1, counts (2,5,1)->8, warmup factor 0.5 -> 1.0 */
    {0u, {0x05u, 0x3eu, 0x10u}, {2, 5, 1}, 8, 0u, 0u, 0u, 1u, 1u,
     UINT32_C(0x3f800000)},
    /* Attempt 1: Update 2, counts (3,0,4)->7 (rank 1 empty), scale grows */
    {1u, {0x15u, 0x00u, 0x2du}, {3, 0, 4}, 7, 0u, 0u, 1u, 0u, 2u,
     UINT32_C(0x3f400000)},
    /* Attempt 2: Update 3 reject, counts (1,2,3)->6, calibrated overflow */
    {2u, {0x08u, 0x22u, 0x29u}, {1, 2, 3}, 6, 1u, 0u, 0u, 0u, 2u,
     UINT32_C(0x3f400000)},
    /* Attempt 3: Update 3 retry, exact same step/counts/target, accepted */
    {2u, {0x08u, 0x22u, 0x29u}, {1, 2, 3}, 6, 0u, 1u, 0u, 1u, 3u,
     UINT32_C(0x3f000000)},
    /* Attempt 4: Update 4, counts (4,1,2)->7, final scale regrowth */
    {3u, {0x33u, 0x04u, 0x21u}, {4, 1, 2}, 7, 0u, 0u, 1u, 0u, 4u,
     UINT32_C(0x3e800000)},
};

/* --wrap interceptors prove zero O2 plan/step calls on rejected attempts. */
static uint32_t g_wrap_plans = 0;
static uint32_t g_wrap_updates = 0;

int32_t __real_et_f32_gradient_plan_prepare_v1(
    size_t count, const et_f32_gradient_contribution_v1 *rows, uint32_t weight,
    et_f32_gradient_plan **plan, et_f32_tensor_error *error);
int32_t __wrap_et_f32_gradient_plan_prepare_v1(
    size_t count, const et_f32_gradient_contribution_v1 *rows, uint32_t weight,
    et_f32_gradient_plan **plan, et_f32_tensor_error *error) {
  ++g_wrap_plans;
  return __real_et_f32_gradient_plan_prepare_v1(count, rows, weight, plan,
                                                error);
}

int32_t __real_et_o2_optimizer_step_v1(et_o2_optimizer *optimizer,
                                       et_o2_error_v1 *error);
int32_t __wrap_et_o2_optimizer_step_v1(et_o2_optimizer *optimizer,
                                       et_o2_error_v1 *error) {
  ++g_wrap_updates;
  return __real_et_o2_optimizer_step_v1(optimizer, error);
}

typedef struct tensor_span {
  uint64_t dims[2];
  size_t rank;
  size_t words;
  size_t offset;
} tensor_span;

typedef struct live_model {
  float parameters[WEIGHT_WORDS];
  et_f32_parameter *handles[TENSORS];
  et_o2_optimizer *optimizer;
} live_model;

typedef struct ac4_runner {
  et_ac4_config_v1 config;
  et_ac4_memory_v1 plan;
  et_ac4_result_v1 result;
  et_ac4_io_v1 io;
  float output[ACT_FLOATS];
  float dx[ACT_FLOATS];
  float grad[WEIGHT_WORDS];
  float *workspace;
} ac4_runner;

typedef struct o2_snapshot {
  uint32_t weights_bits[WEIGHT_WORDS];
  uint32_t exp_avg_bits[WEIGHT_WORDS];
  uint32_t exp_avg_sq_bits[WEIGHT_WORDS];
  uint32_t options_bits[TENSORS][OPTION_COUNT];
  uint64_t completed_updates;
  uint32_t schedule_factor_bits;
} o2_snapshot;

typedef struct fault_check_record {
  int64_t status_a;
  int64_t status_b;
  uint32_t wrap_plans;
  uint32_t wrap_updates;
  uint32_t completed_lo;
  uint32_t completed_hi;
  uint32_t schedule_factor_bits;
  uint32_t pad0;
  uint8_t scaler_record[ET_MP4_LOSS_SCALER_RECORD_V1_BYTES];
  uint8_t pad1[4];
  uint32_t weights_bits[WEIGHT_WORDS];
  uint32_t exp_avg_bits[WEIGHT_WORDS];
  uint32_t exp_avg_sq_bits[WEIGHT_WORDS];
} fault_check_record;

typedef struct attempt_record {
  int64_t global_count;
  uint32_t global_mean_bits[WEIGHT_WORDS + 1];
  uint32_t scaled_bits[WEIGHT_WORDS];
  uint16_t narrow[WEIGHT_WORDS];
  uint32_t unscaled_bits[WEIGHT_WORDS];
  uint8_t gradient_status;
  uint8_t pad0[3];
  uint32_t scaler_status;
  uint8_t scaler_record[ET_MP4_LOSS_SCALER_RECORD_V1_BYTES];
  uint32_t fault_peak_scaled_bits;
  uint32_t wrap_plans;
  uint32_t wrap_updates;
  uint32_t completed_lo;
  uint32_t completed_hi;
  uint32_t schedule_factor_bits;
  uint32_t pad1;
  uint32_t weights_bits[WEIGHT_WORDS];
  uint32_t exp_avg_bits[WEIGHT_WORDS];
  uint32_t exp_avg_sq_bits[WEIGHT_WORDS];
  uint32_t options_bits[TENSORS][OPTION_COUNT];
} attempt_record;

typedef struct format_record {
  uint64_t workspace_bytes;
  uint64_t activation_peak_bytes;
  uint64_t gradient_staging_bytes;
  uint32_t rematerialized_layers;
  uint32_t calibrated_alpha_bits;
  uint32_t overflow_peak_bits;
  uint32_t retry_peak_bits;
  uint32_t pre_enroll_ac4_cap_status;
  uint32_t pre_enroll_ac4_cap_plans;
  uint32_t pre_enroll_ac4_cap_updates;
  int32_t pre_enroll_dist5_nan_status;
  int32_t pre_enroll_dist5_inf_status;
  uint32_t pre_enroll_dist5_plans;
  uint32_t pre_enroll_dist5_updates;
  uint32_t live_ac4_cap_status;
  uint32_t live_ac4_cap_plans_delta;
  uint32_t live_ac4_cap_updates_delta;
  int32_t live_dist5_nan_status;
  uint32_t live_dist5_nan_plans_delta;
  uint32_t live_dist5_nan_updates_delta;
  uint32_t final_wrap_plans;
  uint32_t final_wrap_updates;
  uint32_t pad0;
  attempt_record attempts[ATTEMPTS];
} format_record;

_Static_assert(sizeof(fault_check_record) % sizeof(int64_t) == 0,
               "fault_check_record must align to int64_t for allgather");
_Static_assert(sizeof(attempt_record) % sizeof(int64_t) == 0,
               "attempt_record must align to int64_t for allgather");

static uint32_t f32_to_bits(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static float bits_to_f32(uint32_t bits) {
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

static int64_t popcount_mask(unsigned mask) {
  int64_t count = 0;
  for (size_t token = 0; token < ROWS; ++token)
    count += (int64_t)((mask >> token) & 1u);
  return count;
}

static float sample_lcg(uint32_t *state) {
  *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
  return (float)(*state >> 16) * 0x1p-15f - 1.0f;
}

static uint64_t rank_seed(unsigned rank) {
  return BASE_SEED ^ ((uint64_t)(rank + 1u) * UINT64_C(0x9e3779b97f4a7c15));
}

static void fill_initial_parameters(float parameters[WEIGHT_WORDS]) {
  const size_t gamma2 = WIDTH + 2 * WIDTH * WIDTH + 2 * KV_WIDTH * WIDTH;
  uint32_t state = 41u;
  /* Advance past the single-fixture input/target draws to match AC4 scale. */
  for (size_t i = 0; i < ACT_FLOATS * 2u; ++i)
    (void)sample_lcg(&state);
  for (size_t i = 0; i < WEIGHT_WORDS; ++i)
    parameters[i] = 0.28f * sample_lcg(&state);
  for (uint32_t layer = 0; layer < LAYERS; ++layer) {
    float *base = parameters + layer * PER_LAYER;
    for (size_t i = 0; i < WIDTH; ++i) {
      base[i] = 0.92f + 0.16f * sample_lcg(&state);
      base[gamma2 + i] = 0.87f + 0.16f * sample_lcg(&state);
    }
  }
}

static void fill_rank_shard(unsigned rank, uint64_t ac4_step,
                            float input[ACT_FLOATS], float target[ACT_FLOATS]) {
  uint32_t state =
      UINT32_C(41) + (uint32_t)rank * UINT32_C(1009) +
      (uint32_t)ac4_step * UINT32_C(9173);
  for (size_t i = 0; i < ACT_FLOATS; ++i) {
    input[i] = 0.65f * sample_lcg(&state);
    target[i] = 0.62f * input[i] + 0.27f * sample_lcg(&state);
  }
}

static void describe_spans(tensor_span spans[TENSORS]) {
  static const uint64_t dims[][2] = {
      {WIDTH, 0},     {WIDTH, WIDTH}, {KV_WIDTH, WIDTH},
      {KV_WIDTH, WIDTH}, {WIDTH, WIDTH}, {WIDTH, 0},
      {WIDTH, WIDTH}, {WIDTH, WIDTH}, {WIDTH, WIDTH}};
  size_t offset = 0;
  for (size_t i = 0; i < TENSORS; ++i) {
    const uint64_t *shape = dims[i % COUNT(dims)];
    const size_t rank = shape[1] ? 2u : 1u;
    const size_t words = (size_t)(shape[0] * (rank == 2u ? shape[1] : 1u));
    CHECK(words % TILE == 0);
    spans[i] = (tensor_span){{shape[0], shape[1]}, rank, words, offset};
    offset += words;
  }
  CHECK(offset == WEIGHT_WORDS);
}

static et_f32_tensor *tensor_from_f32(const tensor_span *span,
                                      const float *flat) {
  et_f32_tensor *tensor = NULL;
  uint32_t bits[WIDTH * WIDTH];
  CHECK(span->words <= COUNT(bits));
  memcpy(bits, flat + span->offset, span->words * sizeof(*bits));
  CHECK(et_f32_tensor_create_v1(span->rank, span->dims, &tensor, NULL) == 0);
  CHECK(et_f32_tensor_copy_bits_from_v1(tensor, bits, span->words, NULL) == 0);
  return tensor;
}

static void allocate_parameters(live_model *model,
                                const tensor_span spans[TENSORS]) {
  for (size_t i = 0; i < TENSORS; ++i) {
    et_f32_tensor *value = tensor_from_f32(&spans[i], model->parameters);
    CHECK(et_f32_parameter_create_v1(value, &model->handles[i], NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&value, NULL) == 0);
    CHECK(et_f32_parameter_bind_identity_v1(model->handles[i],
                                            model->handles[i], NULL) == 0);
  }
}

static void enroll_optimizer(live_model *model) {
  static const uint32_t base_options[OPTION_COUNT] = {
      UINT32_C(0x3c800000), /* lr 0.015625 */
      UINT32_C(0x3f600000), /* beta1 0.875 */
      UINT32_C(0x3f780000), /* beta2 0.96875 */
      UINT32_C(0x35800000), /* eps 2^-20 */
      UINT32_C(0x3c800000), /* weight decay 0.015625 */
  };
  et_o2_optimizer_builder *builder = NULL;
  CHECK(et_o2_optimizer_builder_create_v1(
            TENSORS, ET_O2_CLIP_NONE, 0u, ET_O2_SCHEDULE_LINEAR, 2u, 5u,
            UINT32_C(0x3e800000), &builder, NULL) == 0);
  for (size_t i = 0; i < TENSORS; ++i) {
    const uint32_t lr =
        base_options[ET_O2_OPTION_LEARNING_RATE] + (uint32_t)(i % 9u) * 0x2000u;
    CHECK(et_o2_optimizer_builder_set_v1(
              builder, i, model->handles[i], model->handles[i], lr,
              base_options[ET_O2_OPTION_BETA1],
              base_options[ET_O2_OPTION_BETA2],
              base_options[ET_O2_OPTION_EPSILON],
              base_options[ET_O2_OPTION_WEIGHT_DECAY], NULL) == 0);
  }
  CHECK(et_o2_optimizer_builder_finish_v1(&builder, &model->optimizer, NULL) ==
        0);
  uint32_t initial_factor = 0;
  CHECK(et_o2_optimizer_schedule_factor_bits_v1(model->optimizer,
                                                &initial_factor, NULL) == 0);
  CHECK(initial_factor == UINT32_C(0x3f000000)); /* 0.5f at update 1/2 */
}

static void copy_live_weights(const live_model *model,
                              const tensor_span spans[TENSORS],
                              uint32_t bits[WEIGHT_WORDS]) {
  for (size_t i = 0; i < TENSORS; ++i) {
    const et_f32_tensor *value = NULL;
    CHECK(et_f32_parameter_value_tensor_v1(model->handles[i], &value, NULL) ==
          0);
    CHECK(et_f32_tensor_copy_bits_to_v1(value, bits + spans[i].offset,
                                        spans[i].words, NULL) == 0);
  }
}

static void check_gradient_count(const live_model *model, uint64_t expected) {
  for (size_t i = 0; i < TENSORS; ++i) {
    et_f32_gradient_metadata_v1 meta = {.struct_size = sizeof(meta)};
    CHECK(et_f32_parameter_gradient_metadata_v1(model->handles[i], &meta,
                                                NULL) == 0);
    CHECK(meta.contribution_count == expected);
    CHECK(meta.normalization_weight_bits ==
          (expected ? UINT32_C(0x3f800000) : 0u));
  }
}

static void apply_o2_step(live_model *model, const tensor_span spans[TENSORS],
                          const float unscaled[WEIGHT_WORDS]) {
  if (model->optimizer == NULL)
    enroll_optimizer(model);
  check_gradient_count(model, 0u);
  et_f32_tensor *numerators[TENSORS];
  et_f32_gradient_contribution_v1 rows[TENSORS];
  for (size_t i = 0; i < TENSORS; ++i) {
    numerators[i] = tensor_from_f32(&spans[i], unscaled);
    rows[i] = (et_f32_gradient_contribution_v1){
        .struct_size = sizeof(rows[i]),
        .destination = model->handles[i],
        .weighted_numerator = numerators[i],
        .expected_ordinal = 0u,
    };
  }
  et_f32_gradient_plan *plan = NULL;
  CHECK(et_f32_gradient_plan_prepare_v1(TENSORS, rows, UINT32_C(0x3f800000),
                                        &plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_commit_v1(plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_release_v1(&plan, NULL) == 0);
  for (size_t i = 0; i < TENSORS; ++i)
    CHECK(et_f32_tensor_destroy_v1(&numerators[i], NULL) == 0);
  check_gradient_count(model, 1u);
  CHECK(et_o2_optimizer_step_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_zero_grad_v1(model->optimizer, NULL) == 0);
  check_gradient_count(model, 0u);
  CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
        0);
  uint32_t updated_bits[WEIGHT_WORDS];
  copy_live_weights(model, spans, updated_bits);
  memcpy(model->parameters, updated_bits, sizeof(model->parameters));
}

static void capture_o2_snapshot(const live_model *model,
                                const tensor_span spans[TENSORS],
                                int require_nonzero_moments,
                                o2_snapshot *out) {
  memset(out, 0, sizeof(*out));
  copy_live_weights(model, spans, out->weights_bits);
  CHECK(model->optimizer != NULL);
  et_o2_optimizer_state *state = NULL;
  size_t entry_count = 0;
  CHECK(et_o2_optimizer_state_snapshot_v1(model->optimizer, &state, NULL) == 0);
  CHECK(et_o2_optimizer_state_entry_count_v1(state, &entry_count, NULL) == 0 &&
        entry_count == TENSORS);
  CHECK(et_o2_optimizer_state_completed_updates_v1(
            state, &out->completed_updates, NULL) == 0);
  CHECK(et_o2_optimizer_schedule_factor_bits_v1(
            model->optimizer, &out->schedule_factor_bits, NULL) == 0);
  for (size_t i = 0; i < TENSORS; ++i) {
    const tensor_span *s = &spans[i];
    uint32_t *m1 = out->exp_avg_bits + s->offset;
    uint32_t *m2 = out->exp_avg_sq_bits + s->offset;
    CHECK(et_o2_optimizer_state_copy_moment_bits_v1(
              state, i, ET_O2_MOMENT_EXP_AVG, m1, s->words, NULL) == 0);
    CHECK(et_o2_optimizer_state_copy_moment_bits_v1(
              state, i, ET_O2_MOMENT_EXP_AVG_SQ, m2, s->words, NULL) == 0);
    for (uint32_t opt = 0; opt < OPTION_COUNT; ++opt) {
      CHECK(et_o2_optimizer_state_option_bits_v1(
                state, i, opt, &out->options_bits[i][opt], NULL) == 0);
    }
    uint32_t active1 = 0, active2 = 0;
    for (size_t j = 0; j < s->words; ++j) {
      CHECK((m1[j] & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000));
      CHECK((m2[j] & UINT32_C(0xff800000)) < UINT32_C(0x7f800000));
      active1 |= m1[j] & UINT32_C(0x7fffffff);
      active2 |= m2[j];
    }
    if (require_nonzero_moments)
      CHECK(active1 != 0u && active2 != 0u);
  }
  CHECK(et_o2_optimizer_state_release_v1(state, NULL) == 0);
}

static void ac4_runner_init(ac4_runner *r, et_ac4_mode mode,
                            et_ac4_policy policy, uint32_t checkpoint_every,
                            uint64_t seed) {
  memset(r, 0, sizeof(*r));
  r->config = (et_ac4_config_v1){
      .shape = MODEL_SHAPE,
      .mode = mode,
      .policy = policy,
      .checkpoint_every = checkpoint_every,
      .epsilon = RMS_EPSILON,
      .dropout_rate = DROPOUT_RATE,
      .seed = seed,
      .step = 0u,
      .activation_limit_bytes = 0u,
  };
  CHECK(et_ac4_plan_v1(&r->config, &r->plan) == ET_AC4_OK);
  CHECK(r->plan.activation_floats == ACT_FLOATS);
  CHECK(r->plan.parameter_floats_per_layer == PER_LAYER);
  CHECK(r->plan.parameter_floats == WEIGHT_WORDS);
  CHECK(r->plan.workspace_bytes ==
        r->plan.activation_peak_bytes + r->plan.gradient_staging_bytes);
  r->config.activation_limit_bytes = r->plan.activation_peak_bytes;
  r->workspace = malloc(r->plan.workspace_bytes);
  CHECK(r->workspace != NULL);
  r->io = (et_ac4_io_v1){
      .output = {r->output, ACT_FLOATS},
      .workspace = r->workspace,
      .workspace_bytes = r->plan.workspace_bytes,
  };
  if (mode == ET_AC4_FORWARD_BACKWARD) {
    r->io.d_input = (et_ac4_span_v1){r->dx, ACT_FLOATS};
    r->io.d_parameters = (et_ac4_span_v1){r->grad, WEIGHT_WORDS};
  }
}

static void ac4_runner_destroy(ac4_runner *r) {
  free(r->workspace);
  r->workspace = NULL;
}

static void ac4_check_stats(const ac4_runner *r) {
  const et_ac4_memory_v1 *p = &r->plan;
  const et_ac4_memory_v1 *m = &r->result.memory;
  CHECK(m->activation_floats == p->activation_floats);
  CHECK(m->parameter_floats_per_layer == p->parameter_floats_per_layer);
  CHECK(m->parameter_floats == p->parameter_floats);
  CHECK(m->activation_peak_bytes == p->activation_peak_bytes);
  CHECK(m->gradient_staging_bytes == p->gradient_staging_bytes);
  CHECK(m->workspace_bytes == p->workspace_bytes);
  CHECK(m->retained_checkpoints == p->retained_checkpoints);
  CHECK(m->retained_tapes == p->retained_tapes);
  CHECK(m->rematerialized_layers == p->rematerialized_layers);
}

static et_ac4_status compute_local_masked_ac4(
    ac4_runner *fwd, ac4_runner *bwd, const float parameters[WEIGHT_WORDS],
    const float input[ACT_FLOATS], const float base_target[ACT_FLOATS],
    unsigned mask, uint64_t seed, uint64_t ac4_step, float alpha,
    float packed[WEIGHT_WORDS + 1]) {
  const int64_t local_count = popcount_mask(mask);
  CHECK(local_count > 0);
  float target[ACT_FLOATS];
  for (size_t i = 0; i < ACT_FLOATS; ++i)
    target[i] = base_target[i] + alpha;

  fwd->config.seed = seed;
  fwd->config.step = ac4_step;
  fwd->io.input = (et_ac4_const_span_v1){input, ACT_FLOATS};
  fwd->io.target = (et_ac4_const_span_v1){target, ACT_FLOATS};
  fwd->io.parameters = (et_ac4_const_span_v1){parameters, WEIGHT_WORDS};
  CHECK(et_ac4_run_v1(&fwd->config, &fwd->io, &fwd->result) == ET_AC4_OK);

  /* Excluded rows match forward output identically so upstream dL/dy is 0. */
  for (size_t token = 0; token < ROWS; ++token) {
    if (((mask >> token) & 1u) == 0u) {
      memcpy(target + token * WIDTH, fwd->output + token * WIDTH,
             WIDTH * sizeof(float));
    }
  }

  bwd->config.seed = seed;
  bwd->config.step = ac4_step;
  bwd->io.input = (et_ac4_const_span_v1){input, ACT_FLOATS};
  bwd->io.target = (et_ac4_const_span_v1){target, ACT_FLOATS};
  bwd->io.parameters = (et_ac4_const_span_v1){parameters, WEIGHT_WORDS};
  const et_ac4_status status =
      et_ac4_run_v1(&bwd->config, &bwd->io, &bwd->result);
  if (status != ET_AC4_OK)
    return status;

  ac4_check_stats(bwd);
  CHECK(isfinite(bwd->result.loss));
  CHECK(memcmp(fwd->output, bwd->output, sizeof(fwd->output)) == 0);
  packed[0] = (float)(bwd->result.loss * (double)ROWS / (double)local_count);
  const float scale = (float)ROWS / (float)local_count;
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    CHECK(isfinite(bwd->grad[i]));
    packed[1u + i] = bwd->grad[i] * scale;
    CHECK(isfinite(packed[1u + i]));
  }
  return ET_AC4_OK;
}

static const et_kernel_provider_v1 *resolve_mp4(void *context,
                                                const char *symbol) {
  (void)context;
  return strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0
             ? et_mp4_kernel_provider_v1()
             : NULL;
}

static et_kernel_tensor_view_v1 mp4_view(void *data, const char *dtype,
                                         size_t rank, const uint64_t *shape) {
  const size_t width = strcmp(dtype, "f32") == 0
                           ? sizeof(float)
                           : (strcmp(dtype, "bool") == 0 ? 1u
                                                         : sizeof(uint16_t));
  return (et_kernel_tensor_view_v1){
      .struct_size = sizeof(et_kernel_tensor_view_v1),
      .data = data,
      .byte_length = rank == 0u ? width : TILE * width,
      .dtype = dtype,
      .device = "cpu",
      .layout = ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR,
      .offset_bytes = 0u,
      .rank = rank,
      .shape = shape,
  };
}

static et_kernel_call_v1 mp4_call(const char *capability,
                                  const et_kernel_request_v1 *request,
                                  size_t in_count,
                                  const et_kernel_tensor_view_v1 *in,
                                  size_t out_count,
                                  et_kernel_tensor_view_v1 *out) {
  return (et_kernel_call_v1){
      .struct_size = sizeof(et_kernel_call_v1),
      .capability = capability,
      .request = request,
      .inputs = in,
      .input_count = in_count,
      .input_stride = sizeof(*in),
      .input_bytes = in_count * sizeof(*in),
      .outputs = out,
      .output_count = out_count,
      .output_stride = sizeof(*out),
      .output_bytes = out_count * sizeof(*out),
  };
}

static int mp4_cast_tile(const et_kernel_runtime *mp4, const mp4_format *fmt,
                         float *scaled, uint16_t *narrow) {
  const et_kernel_request_v1 req = {sizeof(req), fmt->cast_op, "f32", "cpu",
                                    1u,          TILE_SHAPE,   1u,    {0}};
  const et_kernel_tensor_view_v1 in = mp4_view(scaled, "f32", 1u, TILE_SHAPE);
  et_kernel_tensor_view_v1 out = mp4_view(narrow, fmt->dtype, 1u, TILE_SHAPE);
  const et_kernel_call_v1 call =
      mp4_call(fmt->cast_cap, &req, 1u, &in, 1u, &out);
  et_kernel_error error;
  const int status = et_kernel_runtime_dispatch(mp4, &call, &error);
  if (status != 0)
    CHECK(error.code == ET_KERNEL_CODE_PROVIDER_REJECTED);
  return status;
}

static uint8_t mp4_unscale_tile(const et_kernel_runtime *mp4,
                                const mp4_format *fmt, uint16_t *narrow,
                                float inverse, float *unscaled) {
  const et_kernel_request_v1 req = {sizeof(req), fmt->unscale_op, "f32", "cpu",
                                    1u,          TILE_SHAPE,      1u,    {0}};
  const et_kernel_tensor_view_v1 in[2] = {
      mp4_view(narrow, fmt->dtype, 1u, TILE_SHAPE),
      mp4_view(&inverse, "f32", 0u, NULL),
  };
  uint8_t overflow = UINT8_MAX;
  et_kernel_tensor_view_v1 out[2] = {
      mp4_view(unscaled, "f32", 1u, TILE_SHAPE),
      mp4_view(&overflow, "bool", 0u, NULL),
  };
  const et_kernel_call_v1 call =
      mp4_call("kernel.grad-unscale", &req, 2u, in, 2u, out);
  et_kernel_error error;
  CHECK(et_kernel_runtime_dispatch(mp4, &call, &error) == 0);
  CHECK(overflow <= 1u);
  return overflow;
}

static uint8_t mp4_scale_cast_unscale(const et_kernel_runtime *mp4,
                                      const mp4_format *fmt, float scale,
                                      const float raw[WEIGHT_WORDS],
                                      float scaled[WEIGHT_WORDS],
                                      uint16_t narrow[WEIGHT_WORDS],
                                      float unscaled[WEIGHT_WORDS]) {
  memset(scaled, 0, WEIGHT_WORDS * sizeof(float));
  memset(narrow, 0, WEIGHT_WORDS * sizeof(uint16_t));
  memset(unscaled, 0, WEIGHT_WORDS * sizeof(float));
  double activity = 0.0;
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    CHECK(isfinite(raw[i]));
    activity += fabs((double)raw[i]);
  }
  CHECK(activity > 0.001);
  for (size_t offset = 0; offset < WEIGHT_WORDS; offset += TILE) {
    for (size_t i = 0; i < TILE; ++i) {
      const float val = raw[offset + i] * scale;
      scaled[offset + i] = val;
      if (!isfinite(val))
        return GRAD_F32_SCALE_OVERFLOW;
    }
    if (mp4_cast_tile(mp4, fmt, scaled + offset, narrow + offset) != 0)
      return GRAD_NARROW_REJECT;
    if (mp4_unscale_tile(mp4, fmt, narrow + offset, 1.0f / scale,
                         unscaled + offset) != 0)
      return GRAD_UNSCALE_OVERFLOW;
  }
  return GRAD_CLEAN;
}

static float peak_scaled_abs(const float raw[WEIGHT_WORDS], float scale) {
  float peak = 0.0f;
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    const float s = raw[i] * scale;
    CHECK(isfinite(raw[i]) && isfinite(s));
    peak = fmaxf(peak, fabsf(s));
  }
  return peak;
}

static float max_abs_f32(const float values[WEIGHT_WORDS]) {
  float peak = 0.0f;
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    CHECK(isfinite(values[i]));
    peak = fmaxf(peak, fabsf(values[i]));
  }
  return peak;
}

static void check_unscaled_close(const float unscaled[WEIGHT_WORDS],
                                 const float raw[WEIGHT_WORDS],
                                 const mp4_format *fmt) {
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    const double diff = fabs((double)unscaled[i] - (double)raw[i]);
    const double bound =
        (double)fmt->atol + (double)fmt->rtol * fabs((double)raw[i]);
    CHECK(diff <= bound);
  }
}

static void encode_and_verify_scaler(const et_mp4_loss_scaler_v1 *scaler,
                                     uint8_t record[ET_MP4_LOSS_SCALER_RECORD_V1_BYTES]) {
  CHECK(et_mp4_loss_scaler_encode_v1(scaler, record,
                                     ET_MP4_LOSS_SCALER_RECORD_V1_BYTES) ==
        ET_MP4_LOSS_SCALER_RECORD_OK);
  et_mp4_loss_scaler_v1 decoded;
  memset(&decoded, 0x55, sizeof(decoded));
  CHECK(et_mp4_loss_scaler_decode_v1(record, ET_MP4_LOSS_SCALER_RECORD_V1_BYTES,
                                     &decoded) == ET_MP4_LOSS_SCALER_RECORD_OK);
  CHECK(memcmp(&decoded, scaler, sizeof(*scaler)) == 0);
}

static et_mp4_loss_scaler_v1 init_scaler(const mp4_format *fmt) {
  et_mp4_loss_scaler_v1 scaler;
  CHECK(et_mp4_loss_scaler_init(&scaler, fmt->max_scale * 0.5f, 2.0f, 0.5f, 2u,
                                1.0f, fmt->max_scale) ==
        ET_MP4_LOSS_SCALER_STEP_ACCEPTED);
  return scaler;
}

static int rank_rounding_mode(unsigned rank) {
  if (rank == 1u)
    return FE_UPWARD;
  if (rank == 2u)
    return FE_DOWNWARD;
  return FE_TONEAREST;
}

static et_dist5_status_t reduce_weighted_with_fenv(
    et_dist5_comm_t *comm, unsigned rank, int64_t local_count,
    const float *local_mean, float probe_params[WEIGHT_WORDS],
    float global_mean[WEIGHT_WORDS + 1], int64_t *global_count, uint64_t tag) {
  const int mode = rank_rounding_mode(rank);
  CHECK(fesetround(mode) == 0);
  const et_dist5_status_t status = et_dist5_weighted_sgd_f32(
      comm, local_count, local_count == 0 ? NULL : local_mean, WEIGHT_WORDS,
      DIST5_PROBE_LR, probe_params, global_mean, global_count, tag, TIMEOUT_MS);
  CHECK(fegetround() == mode);
  CHECK(fesetround(FE_TONEAREST) == 0);
  return status;
}

static void oracle_weighted_reduce(
    ac4_runner *fwd, ac4_runner *bwd, const float parameters[WEIGHT_WORDS],
    const attempt_spec *spec, float alpha, float global_mean[WEIGHT_WORDS + 1],
    int64_t *global_count) {
  double numerators[WEIGHT_WORDS + 1];
  memset(numerators, 0, sizeof(numerators));
  int64_t total = 0;
  for (unsigned r = 0; r < WORLD; ++r) {
    const int64_t count = popcount_mask(spec->masks[r]);
    CHECK(count == spec->counts[r]);
    total += count;
    if (count == 0)
      continue;
    float input[ACT_FLOATS], target[ACT_FLOATS], packed[WEIGHT_WORDS + 1];
    fill_rank_shard(r, spec->ac4_step, input, target);
    CHECK(compute_local_masked_ac4(fwd, bwd, parameters, input, target,
                                   spec->masks[r], rank_seed(r), spec->ac4_step,
                                   alpha, packed) == ET_AC4_OK);
    const double weight = (double)count;
    for (size_t i = 0; i <= WEIGHT_WORDS; ++i)
      numerators[i] += (double)packed[i] * weight;
  }
  CHECK(total == spec->total_count && total > 0);
  const double divisor = (double)total;
  for (size_t i = 0; i <= WEIGHT_WORDS; ++i) {
    global_mean[i] = (float)(numerators[i] / divisor);
    CHECK(isfinite(global_mean[i]));
  }
  *global_count = total;
}

static float worker_calibrate_alpha(et_dist5_comm_t *comm, unsigned rank,
                                    ac4_runner *fwd, ac4_runner *bwd,
                                    const float parameters[WEIGHT_WORDS],
                                    const attempt_spec *spec,
                                    const mp4_format *fmt) {
  float input[ACT_FLOATS], target[ACT_FLOATS];
  fill_rank_shard(rank, spec->ac4_step, input, target);
  const int64_t local_count = popcount_mask(spec->masks[rank]);
  CHECK(local_count == spec->counts[rank] && local_count > 0);

  float low = 0.0f, high = 1.0f;
  uint64_t tag = TAG_CALIBRATE_BASE;
  /* Verify baseline alpha=0 is below the desired fault peak. */
  {
    float packed[WEIGHT_WORDS + 1], global_mean[WEIGHT_WORDS + 1];
    float probe_params[WEIGHT_WORDS];
    int64_t total = -1;
    memcpy(probe_params, parameters, sizeof(probe_params));
    CHECK(compute_local_masked_ac4(fwd, bwd, parameters, input, target,
                                   spec->masks[rank], rank_seed(rank),
                                   spec->ac4_step, 0.0f, packed) == ET_AC4_OK);
    CHECK(reduce_weighted_with_fenv(comm, rank, local_count, packed,
                                    probe_params, global_mean, &total,
                                    tag++) == ET_DIST5_OK);
    CHECK(total == spec->total_count);
    CHECK(max_abs_f32(global_mean + 1) < fmt->desired_raw_fault);
  }
  for (unsigned exp = 0; exp < 32u; ++exp) {
    float packed[WEIGHT_WORDS + 1], global_mean[WEIGHT_WORDS + 1];
    float probe_params[WEIGHT_WORDS];
    int64_t total = -1;
    memcpy(probe_params, parameters, sizeof(probe_params));
    CHECK(compute_local_masked_ac4(fwd, bwd, parameters, input, target,
                                   spec->masks[rank], rank_seed(rank),
                                   spec->ac4_step, high, packed) == ET_AC4_OK);
    CHECK(reduce_weighted_with_fenv(comm, rank, local_count, packed,
                                    probe_params, global_mean, &total,
                                    tag++) == ET_DIST5_OK);
    CHECK(total == spec->total_count);
    if (max_abs_f32(global_mean + 1) >= fmt->desired_raw_fault)
      break;
    low = high;
    high *= 2.0f;
    CHECK(isfinite(high) && exp < 31u);
  }
  for (unsigned iter = 0; iter < 32u; ++iter) {
    const float mid = (low + high) * 0.5f;
    if (mid == low || mid == high)
      break;
    float packed[WEIGHT_WORDS + 1], global_mean[WEIGHT_WORDS + 1];
    float probe_params[WEIGHT_WORDS];
    int64_t total = -1;
    memcpy(probe_params, parameters, sizeof(probe_params));
    CHECK(compute_local_masked_ac4(fwd, bwd, parameters, input, target,
                                   spec->masks[rank], rank_seed(rank),
                                   spec->ac4_step, mid, packed) == ET_AC4_OK);
    CHECK(reduce_weighted_with_fenv(comm, rank, local_count, packed,
                                    probe_params, global_mean, &total,
                                    tag++) == ET_DIST5_OK);
    CHECK(total == spec->total_count);
    if (max_abs_f32(global_mean + 1) < fmt->desired_raw_fault)
      low = mid;
    else
      high = mid;
  }
  return high;
}

static float oracle_calibrate_alpha(ac4_runner *fwd, ac4_runner *bwd,
                                    const float parameters[WEIGHT_WORDS],
                                    const attempt_spec *spec,
                                    const mp4_format *fmt) {
  float low = 0.0f, high = 1.0f;
  float global_mean[WEIGHT_WORDS + 1];
  int64_t total = -1;
  oracle_weighted_reduce(fwd, bwd, parameters, spec, 0.0f, global_mean, &total);
  CHECK(max_abs_f32(global_mean + 1) < fmt->desired_raw_fault);
  for (unsigned exp = 0; exp < 32u; ++exp) {
    oracle_weighted_reduce(fwd, bwd, parameters, spec, high, global_mean,
                           &total);
    if (max_abs_f32(global_mean + 1) >= fmt->desired_raw_fault)
      break;
    low = high;
    high *= 2.0f;
    CHECK(isfinite(high) && exp < 31u);
  }
  for (unsigned iter = 0; iter < 32u; ++iter) {
    const float mid = (low + high) * 0.5f;
    if (mid == low || mid == high)
      break;
    oracle_weighted_reduce(fwd, bwd, parameters, spec, mid, global_mean,
                           &total);
    if (max_abs_f32(global_mean + 1) < fmt->desired_raw_fault)
      low = mid;
    else
      high = mid;
  }
  return high;
}

static void check_allgather_fault_record(et_dist5_comm_t *comm,
                                         const fault_check_record *local,
                                         uint64_t tag) {
  fault_check_record gathered[WORLD];
  memset(gathered, 0, sizeof(gathered));
  CHECK(et_dist5_allgather(comm, local, sizeof(*local) / sizeof(int64_t),
                           gathered, ET_DIST5_I64, tag,
                           TIMEOUT_MS) == ET_DIST5_OK);
  for (unsigned r = 1u; r < WORLD; ++r)
    CHECK(memcmp(&gathered[r], &gathered[0], sizeof(*local)) == 0);
}

static void check_allgather_attempt_record(et_dist5_comm_t *comm,
                                           const attempt_record *local,
                                           uint64_t tag) {
  attempt_record gathered[WORLD];
  memset(gathered, 0, sizeof(gathered));
  CHECK(et_dist5_allgather(comm, local, sizeof(*local) / sizeof(int64_t),
                           gathered, ET_DIST5_I64, tag,
                           TIMEOUT_MS) == ET_DIST5_OK);
  for (unsigned r = 1u; r < WORLD; ++r)
    CHECK(memcmp(&gathered[r], &gathered[0], sizeof(*local)) == 0);
}

static void run_ac4_cap_fault_probe(
    et_dist5_comm_t *comm, unsigned rank, live_model *model,
    const tensor_span spans[TENSORS], ac4_runner *fwd, ac4_runner *bwd,
    const et_mp4_loss_scaler_v1 *scaler, const attempt_spec *spec,
    int pre_enrollment, uint64_t reduce_tag, uint64_t gather_tag,
    uint32_t *out_status, uint32_t *out_plans_delta,
    uint32_t *out_updates_delta) {
  const uint32_t before_plans = g_wrap_plans;
  const uint32_t before_updates = g_wrap_updates;
  uint32_t before_weights[WEIGHT_WORDS];
  copy_live_weights(model, spans, before_weights);
  uint8_t before_scaler[ET_MP4_LOSS_SCALER_RECORD_V1_BYTES];
  encode_and_verify_scaler(scaler, before_scaler);

  et_o2_test_live_counts_v1 counts_before = {.struct_size =
                                                 sizeof(counts_before)};
  et_o2_test_live_counts_v1 counts_after = {.struct_size =
                                                sizeof(counts_after)};
  o2_snapshot o2_before, o2_after;
  if (pre_enrollment) {
    CHECK(model->optimizer == NULL);
    et_o2_test_live_counts_snapshot_v1(&counts_before);
  } else {
    capture_o2_snapshot(model, spans, 1, &o2_before);
  }

  float input[ACT_FLOATS], target[ACT_FLOATS], packed[WEIGHT_WORDS + 1];
  fill_rank_shard(rank, spec->ac4_step, input, target);
  const size_t saved_cap = bwd->config.activation_limit_bytes;
  if (rank == 2u) {
    memset(bwd->output, 0xa1, sizeof(bwd->output));
    memset(bwd->dx, 0xa1, sizeof(bwd->dx));
    memset(bwd->grad, 0xa1, sizeof(bwd->grad));
    memset(&bwd->result, 0xa1, sizeof(bwd->result));
    memset(bwd->workspace, 0xa1, bwd->plan.workspace_bytes);
    bwd->config.activation_limit_bytes = saved_cap - 1u;
  }

  et_ac4_status local_status = ET_AC4_OK;
  if (popcount_mask(spec->masks[rank]) > 0) {
    local_status = compute_local_masked_ac4(
        fwd, bwd, model->parameters, input, target, spec->masks[rank],
        rank_seed(rank), spec->ac4_step, 0.0f, packed);
  }
  if (rank == 2u) {
    CHECK(local_status == ET_AC4_ACTIVATION_LIMIT);
    const void *bufs[] = {bwd->output, bwd->dx, bwd->grad, &bwd->result,
                          bwd->workspace};
    const size_t sizes[] = {sizeof(bwd->output), sizeof(bwd->dx),
                            sizeof(bwd->grad), sizeof(bwd->result),
                            bwd->plan.workspace_bytes};
    for (size_t i = 0; i < COUNT(bufs); ++i)
      for (size_t j = 0; j < sizes[i]; ++j)
        CHECK(((const unsigned char *)bufs[i])[j] == 0xa1u);
    bwd->config.activation_limit_bytes = saved_cap;
  } else {
    CHECK(local_status == ET_AC4_OK);
  }

  int64_t local_code = (int64_t)local_status, global_code = -1;
  CHECK(et_dist5_allreduce(comm, &local_code, &global_code, 1u, ET_DIST5_I64,
                           ET_DIST5_MAX, reduce_tag,
                           TIMEOUT_MS) == ET_DIST5_OK);
  CHECK(global_code == (int64_t)ET_AC4_ACTIVATION_LIMIT);

  /* Abort before weighted collective, MP4 scaler, and O2 enrollment/step. */
  CHECK(g_wrap_plans == before_plans);
  CHECK(g_wrap_updates == before_updates);
  uint32_t after_weights[WEIGHT_WORDS];
  copy_live_weights(model, spans, after_weights);
  CHECK(memcmp(after_weights, before_weights, sizeof(before_weights)) == 0);
  check_gradient_count(model, 0u);
  uint8_t after_scaler[ET_MP4_LOSS_SCALER_RECORD_V1_BYTES];
  encode_and_verify_scaler(scaler, after_scaler);
  CHECK(memcmp(after_scaler, before_scaler, sizeof(before_scaler)) == 0);

  fault_check_record rec;
  memset(&rec, 0, sizeof(rec));
  rec.status_a = global_code;
  rec.wrap_plans = g_wrap_plans;
  rec.wrap_updates = g_wrap_updates;
  memcpy(rec.scaler_record, after_scaler, sizeof(after_scaler));
  memcpy(rec.weights_bits, after_weights, sizeof(after_weights));
  if (pre_enrollment) {
    et_o2_test_live_counts_snapshot_v1(&counts_after);
    CHECK(model->optimizer == NULL);
    CHECK(memcmp(&counts_before, &counts_after, sizeof(counts_before)) == 0);
  } else {
    CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
          0);
    capture_o2_snapshot(model, spans, 1, &o2_after);
    CHECK(memcmp(&o2_before, &o2_after, sizeof(o2_before)) == 0);
    rec.completed_lo = (uint32_t)(o2_after.completed_updates & UINT32_MAX);
    rec.completed_hi = (uint32_t)(o2_after.completed_updates >> 32);
    rec.schedule_factor_bits = o2_after.schedule_factor_bits;
    memcpy(rec.exp_avg_bits, o2_after.exp_avg_bits, sizeof(rec.exp_avg_bits));
    memcpy(rec.exp_avg_sq_bits, o2_after.exp_avg_sq_bits,
           sizeof(rec.exp_avg_sq_bits));
  }
  check_allgather_fault_record(comm, &rec, gather_tag);

  *out_status = (uint32_t)global_code;
  *out_plans_delta = g_wrap_plans - before_plans;
  *out_updates_delta = g_wrap_updates - before_updates;
}

static void run_dist5_nonfinite_fault_probe(
    et_dist5_comm_t *comm, unsigned rank, live_model *model,
    const tensor_span spans[TENSORS], const float packed[WEIGHT_WORDS + 1],
    int64_t local_count, const et_mp4_loss_scaler_v1 *scaler,
    int pre_enrollment, int test_inf_too, uint64_t nan_tag, uint64_t inf_tag,
    uint64_t gather_tag, int32_t *out_nan_status, int32_t *out_inf_status,
    uint32_t *out_plans_delta, uint32_t *out_updates_delta) {
  const uint32_t before_plans = g_wrap_plans;
  const uint32_t before_updates = g_wrap_updates;
  uint32_t before_weights[WEIGHT_WORDS];
  copy_live_weights(model, spans, before_weights);
  uint8_t before_scaler[ET_MP4_LOSS_SCALER_RECORD_V1_BYTES];
  encode_and_verify_scaler(scaler, before_scaler);

  et_o2_test_live_counts_v1 counts_before = {.struct_size =
                                                 sizeof(counts_before)};
  et_o2_test_live_counts_v1 counts_after = {.struct_size =
                                                sizeof(counts_after)};
  o2_snapshot o2_before, o2_after;
  if (pre_enrollment) {
    CHECK(model->optimizer == NULL);
    et_o2_test_live_counts_snapshot_v1(&counts_before);
  } else {
    capture_o2_snapshot(model, spans, 1, &o2_before);
  }

  float fault_packed[WEIGHT_WORDS + 1];
  memcpy(fault_packed, packed, sizeof(fault_packed));
  if (rank == 1u)
    fault_packed[1u + 17u] = NAN;

  float probe_params[WEIGHT_WORDS], sentinel_mean[WEIGHT_WORDS + 1];
  memcpy(probe_params, model->parameters, sizeof(probe_params));
  for (size_t i = 0; i <= WEIGHT_WORDS; ++i)
    sentinel_mean[i] = 17.5f;
  int64_t total = -7;
  const et_dist5_status_t nan_status = reduce_weighted_with_fenv(
      comm, rank, local_count, fault_packed, probe_params, sentinel_mean,
      &total, nan_tag);
  CHECK(nan_status == ET_DIST5_ERR_NONFINITE);
  CHECK(total == -7);
  CHECK(memcmp(probe_params, model->parameters, sizeof(probe_params)) == 0);
  for (size_t i = 0; i <= WEIGHT_WORDS; ++i)
    CHECK(sentinel_mean[i] == 17.5f);

  et_dist5_status_t inf_status = ET_DIST5_OK;
  if (test_inf_too) {
    memcpy(fault_packed, packed, sizeof(fault_packed));
    if (rank == 1u)
      fault_packed[1u + PER_LAYER] = INFINITY;
    inf_status = reduce_weighted_with_fenv(
        comm, rank, local_count, fault_packed, probe_params, sentinel_mean,
        &total, inf_tag);
    CHECK(inf_status == ET_DIST5_ERR_NONFINITE);
    CHECK(total == -7);
    CHECK(memcmp(probe_params, model->parameters, sizeof(probe_params)) == 0);
    for (size_t i = 0; i <= WEIGHT_WORDS; ++i)
      CHECK(sentinel_mean[i] == 17.5f);
  }

  /* Zero MP4 scaler updates and zero O2 plan/step calls across all ranks. */
  CHECK(g_wrap_plans == before_plans);
  CHECK(g_wrap_updates == before_updates);
  uint32_t after_weights[WEIGHT_WORDS];
  copy_live_weights(model, spans, after_weights);
  CHECK(memcmp(after_weights, before_weights, sizeof(before_weights)) == 0);
  check_gradient_count(model, 0u);
  uint8_t after_scaler[ET_MP4_LOSS_SCALER_RECORD_V1_BYTES];
  encode_and_verify_scaler(scaler, after_scaler);
  CHECK(memcmp(after_scaler, before_scaler, sizeof(before_scaler)) == 0);

  fault_check_record rec;
  memset(&rec, 0, sizeof(rec));
  rec.status_a = nan_status;
  rec.status_b = inf_status;
  rec.wrap_plans = g_wrap_plans;
  rec.wrap_updates = g_wrap_updates;
  memcpy(rec.scaler_record, after_scaler, sizeof(after_scaler));
  memcpy(rec.weights_bits, after_weights, sizeof(after_weights));
  if (pre_enrollment) {
    et_o2_test_live_counts_snapshot_v1(&counts_after);
    CHECK(model->optimizer == NULL);
    CHECK(memcmp(&counts_before, &counts_after, sizeof(counts_before)) == 0);
  } else {
    CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
          0);
    capture_o2_snapshot(model, spans, 1, &o2_after);
    CHECK(memcmp(&o2_before, &o2_after, sizeof(o2_before)) == 0);
    rec.completed_lo = (uint32_t)(o2_after.completed_updates & UINT32_MAX);
    rec.completed_hi = (uint32_t)(o2_after.completed_updates >> 32);
    rec.schedule_factor_bits = o2_after.schedule_factor_bits;
    memcpy(rec.exp_avg_bits, o2_after.exp_avg_bits, sizeof(rec.exp_avg_bits));
    memcpy(rec.exp_avg_sq_bits, o2_after.exp_avg_sq_bits,
           sizeof(rec.exp_avg_sq_bits));
  }
  check_allgather_fault_record(comm, &rec, gather_tag);

  *out_nan_status = nan_status;
  if (out_inf_status != NULL)
    *out_inf_status = inf_status;
  *out_plans_delta = g_wrap_plans - before_plans;
  *out_updates_delta = g_wrap_updates - before_updates;
}

static void write_all(int fd, const void *buf, size_t len) {
  const unsigned char *p = buf;
  while (len > 0u) {
    const ssize_t n = write(fd, p, len);
    if (n < 0 && errno == EINTR)
      continue;
    CHECK(n > 0);
    p += (size_t)n;
    len -= (size_t)n;
  }
}

static int read_all(int fd, void *buf, size_t len) {
  unsigned char *p = buf;
  while (len > 0u) {
    const ssize_t n = read(fd, p, len);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return 0;
    p += (size_t)n;
    len -= (size_t)n;
  }
  return 1;
}

static void worker_main(const mp4_format *fmt, unsigned rank, const int *fds,
                        size_t fd_count, int report_fd) {
  alarm(20u);
  CHECK(g_wrap_plans == 0u && g_wrap_updates == 0u);

  et_dist5_comm_t *comm = NULL;
  CHECK(et_dist5_comm_create(ET_DIST5_ABI_MAJOR, ET_DIST5_ABI_MINOR, rank,
                             WORLD, fds, fd_count, &comm) == ET_DIST5_OK);
  for (size_t i = 0; i < fd_count; ++i)
    CHECK(close(fds[i]) == 0);

  et_kernel_runtime *mp4 = NULL;
  et_kernel_error kerr;
  CHECK(et_kernel_runtime_discover(resolve_mp4, NULL, &mp4, &kerr) == 0);

  tensor_span spans[TENSORS];
  describe_spans(spans);

  live_model model;
  memset(&model, 0, sizeof(model));
  fill_initial_parameters(model.parameters);
  allocate_parameters(&model, spans);

  ac4_runner fwd, bwd;
  ac4_runner_init(&fwd, ET_AC4_FORWARD_ONLY, ET_AC4_POLICY_NONE, 0u,
                  rank_seed(rank));
  ac4_runner_init(&bwd, ET_AC4_FORWARD_BACKWARD,
                  ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS, 2u, rank_seed(rank));
  CHECK(bwd.plan.workspace_bytes == REPLAY_WORKSPACE_BYTES);
  CHECK(bwd.plan.gradient_staging_bytes == PER_LAYER * sizeof(float));
  CHECK(bwd.plan.rematerialized_layers == EXPECTED_REPLAY_FORWARDS);

  et_mp4_loss_scaler_v1 scaler = init_scaler(fmt);
  const float half_scale = fmt->max_scale * 0.5f;

  format_record *summary = calloc(1u, sizeof(*summary));
  CHECK(summary != NULL);
  summary->workspace_bytes = bwd.plan.workspace_bytes;
  summary->activation_peak_bytes = bwd.plan.activation_peak_bytes;
  summary->gradient_staging_bytes = bwd.plan.gradient_staging_bytes;
  summary->rematerialized_layers = bwd.plan.rematerialized_layers;

  /* Fault Probe 1 (Pre-Enrollment): Single-rank AC4 cap rejection (rank 2). */
  run_ac4_cap_fault_probe(
      comm, rank, &model, spans, &fwd, &bwd, &scaler, &SCHEDULE[0], 1,
      TAG_AC4_PRE_CAP, TAG_AC4_PRE_CAP_GATHER,
      &summary->pre_enroll_ac4_cap_status, &summary->pre_enroll_ac4_cap_plans,
      &summary->pre_enroll_ac4_cap_updates);
  CHECK(summary->pre_enroll_ac4_cap_status == ET_AC4_ACTIVATION_LIMIT);
  CHECK(summary->pre_enroll_ac4_cap_plans == 0u &&
        summary->pre_enroll_ac4_cap_updates == 0u);
  CHECK(g_wrap_plans == 0u && g_wrap_updates == 0u && model.optimizer == NULL);

  float calibrated_alpha = 0.0f;
  uint32_t rejected_mean_bits[WEIGHT_WORDS + 1];
  memset(rejected_mean_bits, 0, sizeof(rejected_mean_bits));

  for (size_t attempt = 0; attempt < ATTEMPTS; ++attempt) {
    const attempt_spec *spec = &SCHEDULE[attempt];
    const int64_t local_count = popcount_mask(spec->masks[rank]);
    CHECK(local_count == spec->counts[rank]);

    /* Fault Probe 3 (Live post-enrollment): single-rank AC4 cap after U1. */
    if (attempt == 1u) {
      run_ac4_cap_fault_probe(
          comm, rank, &model, spans, &fwd, &bwd, &scaler, &SCHEDULE[1], 0,
          TAG_AC4_LIVE_CAP, TAG_AC4_LIVE_CAP_GATHER,
          &summary->live_ac4_cap_status, &summary->live_ac4_cap_plans_delta,
          &summary->live_ac4_cap_updates_delta);
      CHECK(summary->live_ac4_cap_status == ET_AC4_ACTIVATION_LIMIT);
      CHECK(summary->live_ac4_cap_plans_delta == 0u &&
            summary->live_ac4_cap_updates_delta == 0u);
    }

    if (spec->is_overflow_reject) {
      calibrated_alpha = worker_calibrate_alpha(
          comm, rank, &fwd, &bwd, model.parameters, spec, fmt);
      summary->calibrated_alpha_bits = f32_to_bits(calibrated_alpha);
    }
    const float alpha =
        (spec->is_overflow_reject || spec->is_overflow_retry)
            ? calibrated_alpha
            : 0.0f;

    float packed[WEIGHT_WORDS + 1];
    memset(packed, 0, sizeof(packed));
    if (local_count > 0) {
      float input[ACT_FLOATS], target[ACT_FLOATS];
      fill_rank_shard(rank, spec->ac4_step, input, target);
      CHECK(compute_local_masked_ac4(&fwd, &bwd, model.parameters, input,
                                     target, spec->masks[rank], rank_seed(rank),
                                     spec->ac4_step, alpha,
                                     packed) == ET_AC4_OK);
    }

    /* Fault Probe 2 (Pre-Enrollment): Rank-1 NaN & Inf rejected by DIST5. */
    if (attempt == 0u) {
      run_dist5_nonfinite_fault_probe(
          comm, rank, &model, spans, packed, local_count, &scaler, 1, 1,
          TAG_DIST5_PRE_NAN, TAG_DIST5_PRE_INF, TAG_DIST5_PRE_GATHER,
          &summary->pre_enroll_dist5_nan_status,
          &summary->pre_enroll_dist5_inf_status,
          &summary->pre_enroll_dist5_plans, &summary->pre_enroll_dist5_updates);
      CHECK(summary->pre_enroll_dist5_nan_status == ET_DIST5_ERR_NONFINITE);
      CHECK(summary->pre_enroll_dist5_inf_status == ET_DIST5_ERR_NONFINITE);
      CHECK(summary->pre_enroll_dist5_plans == 0u &&
            summary->pre_enroll_dist5_updates == 0u);
      CHECK(g_wrap_plans == 0u && g_wrap_updates == 0u &&
            model.optimizer == NULL);
    }

    /* Fault Probe 4 (Live post-enrollment): Rank-1 NaN rejected before U4. */
    if (attempt == 4u) {
      run_dist5_nonfinite_fault_probe(
          comm, rank, &model, spans, packed, local_count, &scaler, 0, 0,
          TAG_DIST5_LIVE_NAN, 0u, TAG_DIST5_LIVE_GATHER,
          &summary->live_dist5_nan_status, NULL,
          &summary->live_dist5_nan_plans_delta,
          &summary->live_dist5_nan_updates_delta);
      CHECK(summary->live_dist5_nan_status == ET_DIST5_ERR_NONFINITE);
      CHECK(summary->live_dist5_nan_plans_delta == 0u &&
            summary->live_dist5_nan_updates_delta == 0u);
    }

    float probe_params[WEIGHT_WORDS], global_mean[WEIGHT_WORDS + 1];
    int64_t global_count = -1;
    memcpy(probe_params, model.parameters, sizeof(probe_params));
    CHECK(reduce_weighted_with_fenv(comm, rank, local_count, packed,
                                    probe_params, global_mean, &global_count,
                                    TAG_STEP_WEIGHTED_BASE + attempt) ==
          ET_DIST5_OK);
    CHECK(global_count == spec->total_count);
    CHECK(isfinite(global_mean[0]) && global_mean[0] > 0.0f);
    for (size_t i = 0; i <= WEIGHT_WORDS; ++i)
      CHECK(isfinite(global_mean[i]));
    CHECK(memcmp(probe_params, model.parameters, sizeof(probe_params)) != 0);

    o2_snapshot before_o2;
    if (model.optimizer != NULL)
      capture_o2_snapshot(&model, spans, 1, &before_o2);

    float fault_peak = 0.0f;
    if (spec->is_overflow_reject || spec->is_overflow_retry) {
      fault_peak = peak_scaled_abs(global_mean + 1, scaler.scale);
      if (spec->is_overflow_reject) {
        CHECK(fault_peak > fmt->finite_narrow_limit);
        summary->overflow_peak_bits = f32_to_bits(fault_peak);
        memcpy(rejected_mean_bits, global_mean, sizeof(rejected_mean_bits));
      } else {
        CHECK(fault_peak < fmt->finite_narrow_limit);
        summary->retry_peak_bits = f32_to_bits(fault_peak);
        CHECK(memcmp(global_mean, rejected_mean_bits,
                     sizeof(rejected_mean_bits)) == 0);
      }
    }

    const uint32_t before_plans = g_wrap_plans;
    const uint32_t before_updates = g_wrap_updates;
    float scaled[WEIGHT_WORDS], unscaled[WEIGHT_WORDS];
    uint16_t narrow[WEIGHT_WORDS];
    const uint8_t grad_status = mp4_scale_cast_unscale(
        mp4, fmt, scaler.scale, global_mean + 1, scaled, narrow, unscaled);
    const et_mp4_loss_scaler_status scaler_status =
        et_mp4_loss_scaler_update(&scaler, grad_status != GRAD_CLEAN);

    if (scaler_status == ET_MP4_LOSS_SCALER_STEP_ACCEPTED) {
      CHECK(grad_status == GRAD_CLEAN);
      check_unscaled_close(unscaled, global_mean + 1, fmt);
      apply_o2_step(&model, spans, unscaled);
    }

    CHECK(et_o2_optimizer_require_absent_gradients_v1(model.optimizer, NULL) ==
          0);
    o2_snapshot after_o2;
    capture_o2_snapshot(&model, spans, 1, &after_o2);

    if (spec->is_overflow_reject) {
      CHECK(grad_status == GRAD_NARROW_REJECT);
      CHECK(scaler_status == ET_MP4_LOSS_SCALER_OVERFLOW_BACKOFF);
      CHECK(g_wrap_plans == before_plans);
      CHECK(g_wrap_updates == before_updates);
      CHECK(memcmp(&after_o2, &before_o2, sizeof(before_o2)) == 0);
    } else {
      CHECK(grad_status == GRAD_CLEAN);
      CHECK(scaler_status == ET_MP4_LOSS_SCALER_STEP_ACCEPTED);
      CHECK(g_wrap_plans == before_plans + 1u);
      CHECK(g_wrap_updates == before_updates + 1u);
      if (attempt > 0u)
        CHECK(memcmp(after_o2.weights_bits, before_o2.weights_bits,
                     sizeof(after_o2.weights_bits)) != 0);
    }

    CHECK(scaler.scale ==
          (spec->expected_at_max_scale ? fmt->max_scale : half_scale));
    CHECK(scaler.clean_steps == spec->expected_clean_steps);
    CHECK(after_o2.completed_updates == spec->expected_completed_updates);
    CHECK(after_o2.schedule_factor_bits == spec->expected_schedule_factor_bits);

    attempt_record *rec = &summary->attempts[attempt];
    memset(rec, 0, sizeof(*rec));
    rec->global_count = global_count;
    memcpy(rec->global_mean_bits, global_mean, sizeof(rec->global_mean_bits));
    memcpy(rec->scaled_bits, scaled, sizeof(rec->scaled_bits));
    memcpy(rec->narrow, narrow, sizeof(rec->narrow));
    memcpy(rec->unscaled_bits, unscaled, sizeof(rec->unscaled_bits));
    rec->gradient_status = grad_status;
    rec->scaler_status = scaler_status;
    encode_and_verify_scaler(&scaler, rec->scaler_record);
    rec->fault_peak_scaled_bits = f32_to_bits(fault_peak);
    rec->wrap_plans = g_wrap_plans;
    rec->wrap_updates = g_wrap_updates;
    rec->completed_lo = (uint32_t)(after_o2.completed_updates & UINT32_MAX);
    rec->completed_hi = (uint32_t)(after_o2.completed_updates >> 32);
    rec->schedule_factor_bits = after_o2.schedule_factor_bits;
    memcpy(rec->weights_bits, after_o2.weights_bits, sizeof(rec->weights_bits));
    memcpy(rec->exp_avg_bits, after_o2.exp_avg_bits, sizeof(rec->exp_avg_bits));
    memcpy(rec->exp_avg_sq_bits, after_o2.exp_avg_sq_bits,
           sizeof(rec->exp_avg_sq_bits));
    memcpy(rec->options_bits, after_o2.options_bits, sizeof(rec->options_bits));

    /* Prove exact cross-rank bit-for-bit parity on every single attempt. */
    check_allgather_attempt_record(comm, rec, TAG_STEP_GATHER_BASE + attempt);
  }

  CHECK(g_wrap_plans == ACCEPTED_UPDATES && g_wrap_updates == ACCEPTED_UPDATES);
  summary->final_wrap_plans = g_wrap_plans;
  summary->final_wrap_updates = g_wrap_updates;

  if (rank == 0u) {
    write_all(report_fd, summary, sizeof(*summary));
    CHECK(close(report_fd) == 0);
  }

  free(summary);
  ac4_runner_destroy(&fwd);
  ac4_runner_destroy(&bwd);
  et_kernel_runtime_destroy(mp4);
  et_dist5_comm_destroy(comm);
}

static void spawn_world(const mp4_format *fmt, format_record *out_rank0) {
  int sockets[WORLD - 1][2];
  for (unsigned i = 0; i + 1u < WORLD; ++i)
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets[i]) == 0);
  int report_pipe[2];
  CHECK(pipe(report_pipe) == 0);

  pid_t children[WORLD] = {0};
  for (unsigned rank = 0; rank < WORLD; ++rank) {
    children[rank] = fork();
    if (children[rank] < 0) {
      for (unsigned prior = 0; prior < rank; ++prior) {
        (void)kill(children[prior], SIGKILL);
        (void)waitpid(children[prior], NULL, 0);
      }
      CHECK(children[rank] >= 0);
    }
    if (children[rank] == 0) {
      CHECK(close(report_pipe[0]) == 0);
      int report_fd = -1;
      if (rank == 0u)
        report_fd = report_pipe[1];
      else
        CHECK(close(report_pipe[1]) == 0);

      int fds[WORLD - 1];
      size_t fd_count = 0u;
      for (unsigned r = 1u; r < WORLD; ++r) {
        for (unsigned end = 0u; end < 2u; ++end) {
          const int fd = sockets[r - 1u][end];
          if (rank == (end == 0u ? 0u : r))
            fds[fd_count++] = fd;
          else
            CHECK(close(fd) == 0);
        }
      }
      worker_main(fmt, rank, fds, fd_count, report_fd);
      exit(EXIT_SUCCESS);
    }
  }

  for (unsigned i = 0; i + 1u < WORLD; ++i) {
    CHECK(close(sockets[i][0]) == 0);
    CHECK(close(sockets[i][1]) == 0);
  }
  CHECK(close(report_pipe[1]) == 0);

  const int got_report = read_all(report_pipe[0], out_rank0, sizeof(*out_rank0));
  CHECK(close(report_pipe[0]) == 0);

  int passed = got_report;
  for (unsigned rank = 0; rank < WORLD; ++rank) {
    int status = 0;
    pid_t waited;
    do {
      waited = waitpid(children[rank], &status, 0);
    } while (waited < 0 && errno == EINTR);
    CHECK(waited == children[rank]);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      fprintf(stderr, "format %s rank %u failed (status %#x)\n", fmt->dtype,
              rank, status);
      passed = 0;
    }
  }
  CHECK(passed);
}

static void run_single_process_oracle(const mp4_format *fmt,
                                      format_record *out_oracle) {
  memset(out_oracle, 0, sizeof(*out_oracle));
  g_wrap_plans = 0u;
  g_wrap_updates = 0u;

  et_kernel_runtime *mp4 = NULL;
  et_kernel_error kerr;
  CHECK(et_kernel_runtime_discover(resolve_mp4, NULL, &mp4, &kerr) == 0);

  tensor_span spans[TENSORS];
  describe_spans(spans);

  live_model model;
  memset(&model, 0, sizeof(model));
  fill_initial_parameters(model.parameters);
  allocate_parameters(&model, spans);

  ac4_runner fwd, bwd;
  ac4_runner_init(&fwd, ET_AC4_FORWARD_ONLY, ET_AC4_POLICY_NONE, 0u,
                  rank_seed(0u));
  ac4_runner_init(&bwd, ET_AC4_FORWARD_BACKWARD, ET_AC4_POLICY_NONE, 0u,
                  rank_seed(0u));
  CHECK(bwd.plan.workspace_bytes == RETAINED_WORKSPACE_BYTES);
  CHECK(bwd.plan.gradient_staging_bytes == WEIGHT_WORDS * sizeof(float));
  CHECK(bwd.plan.rematerialized_layers == 0u);

  out_oracle->workspace_bytes = bwd.plan.workspace_bytes;
  out_oracle->activation_peak_bytes = bwd.plan.activation_peak_bytes;
  out_oracle->gradient_staging_bytes = bwd.plan.gradient_staging_bytes;
  out_oracle->rematerialized_layers = bwd.plan.rematerialized_layers;

  et_mp4_loss_scaler_v1 scaler = init_scaler(fmt);
  const float half_scale = fmt->max_scale * 0.5f;
  float calibrated_alpha = 0.0f;

  for (size_t attempt = 0; attempt < ATTEMPTS; ++attempt) {
    const attempt_spec *spec = &SCHEDULE[attempt];
    if (spec->is_overflow_reject) {
      calibrated_alpha =
          oracle_calibrate_alpha(&fwd, &bwd, model.parameters, spec, fmt);
      out_oracle->calibrated_alpha_bits = f32_to_bits(calibrated_alpha);
    }
    const float alpha =
        (spec->is_overflow_reject || spec->is_overflow_retry)
            ? calibrated_alpha
            : 0.0f;

    float global_mean[WEIGHT_WORDS + 1];
    int64_t global_count = -1;
    oracle_weighted_reduce(&fwd, &bwd, model.parameters, spec, alpha,
                           global_mean, &global_count);

    float fault_peak = 0.0f;
    if (spec->is_overflow_reject || spec->is_overflow_retry) {
      fault_peak = peak_scaled_abs(global_mean + 1, scaler.scale);
      if (spec->is_overflow_reject) {
        CHECK(fault_peak > fmt->finite_narrow_limit);
        out_oracle->overflow_peak_bits = f32_to_bits(fault_peak);
      } else {
        CHECK(fault_peak < fmt->finite_narrow_limit);
        out_oracle->retry_peak_bits = f32_to_bits(fault_peak);
      }
    }

    float scaled[WEIGHT_WORDS], unscaled[WEIGHT_WORDS];
    uint16_t narrow[WEIGHT_WORDS];
    const uint8_t grad_status = mp4_scale_cast_unscale(
        mp4, fmt, scaler.scale, global_mean + 1, scaled, narrow, unscaled);
    const et_mp4_loss_scaler_status scaler_status =
        et_mp4_loss_scaler_update(&scaler, grad_status != GRAD_CLEAN);
    if (scaler_status == ET_MP4_LOSS_SCALER_STEP_ACCEPTED) {
      CHECK(grad_status == GRAD_CLEAN);
      apply_o2_step(&model, spans, unscaled);
    }
    CHECK(scaler.scale ==
          (spec->expected_at_max_scale ? fmt->max_scale : half_scale));
    CHECK(scaler.clean_steps == spec->expected_clean_steps);

    o2_snapshot after_o2;
    capture_o2_snapshot(&model, spans, 1, &after_o2);

    attempt_record *rec = &out_oracle->attempts[attempt];
    memset(rec, 0, sizeof(*rec));
    rec->global_count = global_count;
    memcpy(rec->global_mean_bits, global_mean, sizeof(rec->global_mean_bits));
    memcpy(rec->scaled_bits, scaled, sizeof(rec->scaled_bits));
    memcpy(rec->narrow, narrow, sizeof(rec->narrow));
    memcpy(rec->unscaled_bits, unscaled, sizeof(rec->unscaled_bits));
    rec->gradient_status = grad_status;
    rec->scaler_status = scaler_status;
    encode_and_verify_scaler(&scaler, rec->scaler_record);
    rec->fault_peak_scaled_bits = f32_to_bits(fault_peak);
    rec->wrap_plans = g_wrap_plans;
    rec->wrap_updates = g_wrap_updates;
    rec->completed_lo = (uint32_t)(after_o2.completed_updates & UINT32_MAX);
    rec->completed_hi = (uint32_t)(after_o2.completed_updates >> 32);
    rec->schedule_factor_bits = after_o2.schedule_factor_bits;
    memcpy(rec->weights_bits, after_o2.weights_bits, sizeof(rec->weights_bits));
    memcpy(rec->exp_avg_bits, after_o2.exp_avg_bits, sizeof(rec->exp_avg_bits));
    memcpy(rec->exp_avg_sq_bits, after_o2.exp_avg_sq_bits,
           sizeof(rec->exp_avg_sq_bits));
    memcpy(rec->options_bits, after_o2.options_bits, sizeof(rec->options_bits));
  }

  CHECK(g_wrap_plans == ACCEPTED_UPDATES && g_wrap_updates == ACCEPTED_UPDATES);
  out_oracle->final_wrap_plans = g_wrap_plans;
  out_oracle->final_wrap_updates = g_wrap_updates;

  ac4_runner_destroy(&fwd);
  ac4_runner_destroy(&bwd);
  et_kernel_runtime_destroy(mp4);
}

int main(int argc, char **argv) {
  alarm(20u);
  CHECK(argc == 1 || argc == 2);
  FILE *trace = NULL;
  if (argc == 2) {
    trace = fopen(argv[1], "wb");
    CHECK(trace != NULL);
  }

  format_record *rank0 = calloc(COUNT(FORMATS), sizeof(*rank0));
  format_record *oracle = calloc(COUNT(FORMATS), sizeof(*oracle));
  CHECK(rank0 != NULL && oracle != NULL);

  /* Spawn all multi-rank worlds while parent O2/wrap state is completely empty. */
  for (size_t f = 0; f < COUNT(FORMATS); ++f)
    spawn_world(&FORMATS[f], &rank0[f]);

  /* Now run the independent single-process AC4 NONE reference oracle. */
  for (size_t f = 0; f < COUNT(FORMATS); ++f) {
    run_single_process_oracle(&FORMATS[f], &oracle[f]);
    CHECK(rank0[f].workspace_bytes == REPLAY_WORKSPACE_BYTES);
    CHECK(oracle[f].workspace_bytes == RETAINED_WORKSPACE_BYTES);
    CHECK(rank0[f].workspace_bytes < oracle[f].workspace_bytes);
    CHECK(rank0[f].rematerialized_layers == EXPECTED_REPLAY_FORWARDS);
    CHECK(oracle[f].rematerialized_layers == 0u);
    CHECK(rank0[f].calibrated_alpha_bits == oracle[f].calibrated_alpha_bits);
    CHECK(rank0[f].overflow_peak_bits == oracle[f].overflow_peak_bits);
    CHECK(rank0[f].retry_peak_bits == oracle[f].retry_peak_bits);
    CHECK(rank0[f].final_wrap_plans == ACCEPTED_UPDATES &&
          rank0[f].final_wrap_updates == ACCEPTED_UPDATES);
    CHECK(oracle[f].final_wrap_plans == ACCEPTED_UPDATES &&
          oracle[f].final_wrap_updates == ACCEPTED_UPDATES);
    CHECK(memcmp(rank0[f].attempts, oracle[f].attempts,
                 sizeof(rank0[f].attempts)) == 0);
    if (trace != NULL) {
      CHECK(fwrite(&rank0[f], sizeof(rank0[f]), 1u, trace) == 1u);
      CHECK(fwrite(&oracle[f], sizeof(oracle[f]), 1u, trace) == 1u);
    }
    const double saved_pct =
        100.0 * (double)(oracle[f].workspace_bytes - rank0[f].workspace_bytes) /
        (double)oracle[f].workspace_bytes;
    printf("DIST5+AC4+MP4+O2 %s PASS: world=%d layers=%d tensors=%d "
           "weights=%d moments=%d updates=%d workspace=%llu/%lluB "
           "(%.2f%% saved, replays=%u) overflow_peak=%.9g retry_peak=%.9g "
           "pre_enroll_wraps=%u/%u live_fault_deltas=%u/%u\n",
           FORMATS[f].dtype, WORLD, LAYERS, TENSORS, WEIGHT_WORDS, 2 * TENSORS,
           ACCEPTED_UPDATES, (unsigned long long)rank0[f].workspace_bytes,
           (unsigned long long)oracle[f].workspace_bytes, saved_pct,
           rank0[f].rematerialized_layers,
           (double)bits_to_f32(rank0[f].overflow_peak_bits),
           (double)bits_to_f32(rank0[f].retry_peak_bits),
           rank0[f].pre_enroll_ac4_cap_plans + rank0[f].pre_enroll_dist5_plans,
           rank0[f].pre_enroll_ac4_cap_updates +
               rank0[f].pre_enroll_dist5_updates,
           rank0[f].live_ac4_cap_plans_delta +
               rank0[f].live_dist5_nan_plans_delta,
           rank0[f].live_ac4_cap_updates_delta +
               rank0[f].live_dist5_nan_updates_delta);
  }

  if (trace != NULL)
    CHECK(fclose(trace) == 0);
  free(oracle);
  free(rank0);
  printf("DIST5+AC4+MP4+O2 witness PASS: W=%d F16+BF16 exact cross-rank and "
         "AC4-NONE oracle parity, lockstep overflow backoff/retry/regrowth, "
         "pre-enrollment and live fault atomicity (wrap=0 on rejects, "
         "wrap=%d on accepts)\n",
         WORLD, ACCEPTED_UPDATES);
  return EXIT_SUCCESS;
}
