#define _POSIX_C_SOURCE 200809L

#include "eshkol_transformer/ac4_checkpointing_abi.h"
#include "eshkol_transformer/f32_tensor.h"
#include "eshkol_transformer/kernel_abi.h"
#include "eshkol_transformer/mp4_loss_scaler_record.h"
#include "eshkol_transformer/mp4_mixed_precision_abi.h"
#include "o2_optimizer_internal.h"

#include <fenv.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))
#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__,         \
              #condition);                                                     \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

enum {
  LAYERS = 3,
  BATCH = 2,
  TOKENS = 3,
  QUERY_HEADS = 4,
  KV_HEADS = 2,
  HEAD_DIM = 2,
  WIDTH = QUERY_HEADS * HEAD_DIM,
  KV_WIDTH = KV_HEADS * HEAD_DIM,
  X_ELEMS = BATCH * TOKENS * WIDTH,
  PER_LAYER = 2 * WIDTH + 5 * WIDTH * WIDTH + 2 * KV_WIDTH * WIDTH,
  TENSORS = 9 * LAYERS,
  WEIGHT_WORDS = LAYERS * PER_LAYER,
  MOMENT_COUNT = 2,
  OPTION_COUNT = ET_O2_OPTION_WEIGHT_DECAY + 1,
  SCHEDULE_WARMUP = 3,
  SCHEDULE_TOTAL = 6,
  SCALER_RECORD_BYTES = ET_MP4_LOSS_SCALER_RECORD_V1_BYTES,
  GRAD_CLEAN = 0,
  GRAD_NARROW_REJECT = 1,
  GRAD_UNSCALE_OVERFLOW = 2,
  GRAD_F32_SCALE_OVERFLOW = 3,
  SNAPSHOT_VERSION = 1u
};

_Static_assert(WIDTH == 8 && KV_WIDTH == 4 && X_ELEMS == 48,
               "unexpected GQA geometry");
_Static_assert(PER_LAYER == 400 && TENSORS == 27 && WEIGHT_WORDS == 1200,
               "unexpected 3-layer packed parameter layout");

/* Link-time --wrap interceptors to prove zero O2/MP4 calls on rejected attempts
 * and exact non-zero counts on accepted updates. */
static uint32_t wrapped_plans = 0;
static uint32_t wrapped_updates = 0;
static uint32_t wrapped_scaler_updates = 0;

int32_t __real_et_f32_gradient_plan_prepare_v1(
    size_t, const et_f32_gradient_contribution_v1 *, uint32_t,
    et_f32_gradient_plan **, et_f32_tensor_error *);
int32_t __wrap_et_f32_gradient_plan_prepare_v1(
    size_t count, const et_f32_gradient_contribution_v1 *rows, uint32_t weight,
    et_f32_gradient_plan **plan, et_f32_tensor_error *error) {
  ++wrapped_plans;
  return __real_et_f32_gradient_plan_prepare_v1(count, rows, weight, plan,
                                                error);
}

int32_t __real_et_o2_optimizer_step_v1(et_o2_optimizer *, et_o2_error_v1 *);
int32_t __wrap_et_o2_optimizer_step_v1(et_o2_optimizer *optimizer,
                                       et_o2_error_v1 *error) {
  ++wrapped_updates;
  return __real_et_o2_optimizer_step_v1(optimizer, error);
}

et_mp4_loss_scaler_status
__real_et_mp4_loss_scaler_update(et_mp4_loss_scaler_v1 *, uint8_t);
et_mp4_loss_scaler_status
__wrap_et_mp4_loss_scaler_update(et_mp4_loss_scaler_v1 *state,
                                 uint8_t overflow_detected) {
  ++wrapped_scaler_updates;
  return __real_et_mp4_loss_scaler_update(state, overflow_detected);
}

typedef struct format_spec {
  uint32_t id;
  const char *dtype;
  const char *cast_cap;
  const char *cast_op;
  const char *unscale_op;
  float max_scale;
  float desired_raw_fault;
  float finite_narrow_limit;
  float atol;
  float rtol;
} format_spec;

static const format_spec formats[] = {
    {0u, "f16", "kernel.cast-f16", "cast.f32-to-f16", "grad.unscale-f16-to-f32",
     32.0f, 2200.0f, 65504.0f, 2e-5f, 0.005f},
    {1u, "bf16", "kernel.cast-bf16", "cast.f32-to-bf16",
     "grad.unscale-bf16-to-f32", 0x1p127f, 0x1.ff8p0f, 0x1.ffp127f, 1e-4f,
     0.02f},
};

static const et_ac4_shape_v1 gqa_shape = {
    LAYERS, BATCH, TOKENS, QUERY_HEADS, KV_HEADS, HEAD_DIM};
static const float k_epsilon = 0.125f;
static const float k_dropout = 0.2f;
static const uint64_t k_seed = UINT64_C(0x570efdb000311fb0);

static const et_o2_state_reconstruct_config_v1 linear_o2_config = {
    .struct_size = sizeof(linear_o2_config),
    .clip_kind = ET_O2_CLIP_NONE,
    .clip_max_bits = 0u,
    .schedule_kind = ET_O2_SCHEDULE_LINEAR,
    .minimum_ratio_bits = 0x3e800000u, /* 0.25 */
    .warmup_updates = SCHEDULE_WARMUP,
    .total_updates = SCHEDULE_TOTAL,
    .completed_updates = 0u,
    .parameter_count = TENSORS,
};

static const uint32_t base_o2_options[OPTION_COUNT] = {
    0x3c800000u, /* learning_rate 0.015625 */
    0x3f600000u, /* beta1 0.875 */
    0x3f780000u, /* beta2 0.96875 */
    0x35800000u, /* epsilon 2^-20 */
    0x3c800000u, /* weight_decay 0.015625 */
};

static const uint32_t dummy_o2_options[OPTION_COUNT] = {
    0x00000000u, /* learning_rate 0 */
    0x3f000000u, /* beta1 0.5 */
    0x3f400000u, /* beta2 0.75 */
    0x37800000u, /* epsilon 2^-16 */
    0x00000000u, /* weight_decay 0 */
};

typedef struct span_desc {
  uint64_t dims[2];
  size_t rank;
  size_t words;
  size_t offset;
} span_desc;

typedef struct fixture_data {
  float input[X_ELEMS];
  float target[X_ELEMS];
  float parameters[WEIGHT_WORDS];
} fixture_data;

typedef struct ac4_runner {
  et_ac4_config_v1 config;
  et_ac4_memory_v1 plan;
  et_ac4_result_v1 result;
  et_ac4_io_v1 io;
  float output[X_ELEMS];
  float dx[X_ELEMS];
  float grad[WEIGHT_WORDS];
  float *workspace;
} ac4_runner;

typedef struct live_model {
  fixture_data data;
  et_f32_parameter *parameters[TENSORS];
  et_o2_optimizer *optimizer;
  et_mp4_loss_scaler_v1 scaler;
  ac4_runner ac4;
} live_model;

typedef struct model_state_bits {
  uint32_t values[WEIGHT_WORDS];
  uint32_t moments[MOMENT_COUNT][WEIGHT_WORDS];
  uint32_t options[TENSORS][OPTION_COUNT];
  uint64_t completed;
  uint32_t schedule_factor;
} model_state_bits;

typedef struct mp4_step_buffers {
  float scaled[WEIGHT_WORDS];
  uint16_t narrow[WEIGHT_WORDS];
  float unscaled[WEIGHT_WORDS];
  float peak_scaled;
  uint8_t gradient_status;
  et_mp4_loss_scaler_status scaler_status;
  uint8_t scaler_record[SCALER_RECORD_BYTES];
  uint32_t delta_scaler_calls;
  uint32_t delta_plan_calls;
  uint32_t delta_step_calls;
} mp4_step_buffers;

typedef struct snapshot_payload {
  uint8_t magic[8];
  uint32_t version;
  uint32_t format_id;
  et_ac4_shape_v1 shape;
  uint32_t epsilon_bits;
  uint32_t dropout_bits;
  uint64_t seed;
  uint64_t next_ac4_step;
  uint32_t clip_kind;
  uint32_t clip_max_bits;
  uint32_t schedule_kind;
  uint32_t minimum_ratio_bits;
  uint64_t warmup_updates;
  uint64_t total_updates;
  uint64_t completed_updates;
  uint32_t schedule_factor;
  uint32_t reserved;
  uint32_t values[WEIGHT_WORDS];
  uint32_t moments[MOMENT_COUNT][WEIGHT_WORDS];
  uint32_t options[TENSORS][OPTION_COUNT];
  uint32_t crc32;
} snapshot_payload;

_Static_assert(offsetof(snapshot_payload, crc32) == 15052u &&
                   sizeof(snapshot_payload) == 15056u,
               "snapshot_payload must have zero padding");

static uint32_t bits_of_f32(float v) {
  uint32_t bits;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

static uint32_t crc32_ieee(const void *data, size_t bytes) {
  const uint8_t *p = (const uint8_t *)data;
  uint32_t crc = UINT32_MAX;
  for (size_t i = 0; i < bytes; ++i) {
    crc ^= p[i];
    for (unsigned bit = 0; bit < 8u; ++bit)
      crc = (crc >> 1u) ^ (UINT32_C(0xedb88320) & (0u - (crc & 1u)));
  }
  return ~crc;
}

static uint64_t fnv1a_64(const void *data, size_t bytes) {
  const uint8_t *p = (const uint8_t *)data;
  uint64_t h = UINT64_C(0xcbf29ce484222325);
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= UINT64_C(0x100000001b3);
  }
  return h;
}

static float sample_lcg(uint32_t *state) {
  *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
  return (float)(*state >> 16) * 0x1p-15f - 1.0f;
}

static void fill_fixture(fixture_data *data) {
  const size_t gamma2 = WIDTH + 2 * WIDTH * WIDTH + 2 * KV_WIDTH * WIDTH;
  uint32_t state = 41u;
  for (size_t i = 0; i < X_ELEMS; ++i) {
    data->input[i] = 0.65f * sample_lcg(&state);
    data->target[i] = 0.62f * data->input[i] + 0.27f * sample_lcg(&state);
  }
  for (size_t i = 0; i < WEIGHT_WORDS; ++i)
    data->parameters[i] = 0.28f * sample_lcg(&state);
  for (uint32_t layer = 0; layer < LAYERS; ++layer) {
    float *layer_params = data->parameters + layer * PER_LAYER;
    for (size_t i = 0; i < WIDTH; ++i) {
      layer_params[i] = 0.92f + 0.16f * sample_lcg(&state);
      layer_params[gamma2 + i] = 0.87f + 0.16f * sample_lcg(&state);
    }
  }
}

static void describe_spans(span_desc spans[TENSORS]) {
  static const uint64_t dims[][2] = {
      {WIDTH, 0}, {WIDTH, WIDTH}, {KV_WIDTH, WIDTH}, {KV_WIDTH, WIDTH},
      {WIDTH, WIDTH}, {WIDTH, 0}, {WIDTH, WIDTH}, {WIDTH, WIDTH},
      {WIDTH, WIDTH}};
  size_t offset = 0;
  for (size_t i = 0; i < TENSORS; ++i) {
    const uint64_t *shape = dims[i % COUNT(dims)];
    const size_t rank = shape[1] ? 2u : 1u;
    const size_t words = (size_t)(shape[0] * (rank == 2u ? shape[1] : 1u));
    spans[i] = (span_desc){{shape[0], shape[1]}, rank, words, offset};
    offset += words;
    if ((i + 1u) % COUNT(dims) == 0u)
      CHECK(offset == ((i + 1u) / COUNT(dims)) * PER_LAYER);
  }
  CHECK(offset == WEIGHT_WORDS);
}

static et_ac4_config_v1 make_ac4_config(et_ac4_policy policy, uint32_t k) {
  return (et_ac4_config_v1){
      .shape = gqa_shape,
      .mode = ET_AC4_FORWARD_BACKWARD,
      .policy = policy,
      .checkpoint_every = k,
      .epsilon = k_epsilon,
      .dropout_rate = k_dropout,
      .seed = k_seed,
      .step = 0u,
      .activation_limit_bytes = 0u,
  };
}

static void bind_ac4_inputs(ac4_runner *runner, const fixture_data *data,
                            const float *active_target) {
  runner->io.input = (et_ac4_const_span_v1){data->input, X_ELEMS};
  runner->io.target = (et_ac4_const_span_v1){active_target, X_ELEMS};
  runner->io.parameters = (et_ac4_const_span_v1){data->parameters, WEIGHT_WORDS};
}

static void init_ac4_runner(ac4_runner *runner, et_ac4_config_v1 cfg,
                            const fixture_data *data) {
  memset(runner, 0, sizeof(*runner));
  runner->config = cfg;
  CHECK(et_ac4_plan_v1(&runner->config, &runner->plan) == ET_AC4_OK);
  CHECK(runner->plan.activation_floats == X_ELEMS);
  CHECK(runner->plan.parameter_floats == WEIGHT_WORDS);
  CHECK(runner->plan.parameter_floats_per_layer == PER_LAYER);
  CHECK(runner->plan.workspace_bytes ==
        runner->plan.activation_peak_bytes + runner->plan.gradient_staging_bytes);
  runner->workspace = (float *)malloc(runner->plan.workspace_bytes);
  CHECK(runner->workspace != NULL);
  runner->config.activation_limit_bytes = runner->plan.activation_peak_bytes;
  runner->io = (et_ac4_io_v1){
      .output = {runner->output, X_ELEMS},
      .d_input = {runner->dx, X_ELEMS},
      .d_parameters = {runner->grad, WEIGHT_WORDS},
      .workspace = runner->workspace,
      .workspace_bytes = runner->plan.workspace_bytes,
  };
  bind_ac4_inputs(runner, data, data->target);
}

static void close_ac4_runner(ac4_runner *runner) {
  free(runner->workspace);
  runner->workspace = NULL;
}

static void check_ac4_stats(const ac4_runner *runner) {
  const et_ac4_memory_v1 *p = &runner->plan;
  const et_ac4_memory_v1 *m = &runner->result.memory;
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

/* MP4 K1 provider discovery and arbitrary-length multi-tile cast/unscale. */
static const et_kernel_provider_v1 *resolve_mp4(void *context,
                                                const char *symbol) {
  (void)context;
  return strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0
             ? et_mp4_kernel_provider_v1()
             : NULL;
}

static et_kernel_tensor_view_v1 mp4_view(void *data, const char *dtype,
                                         size_t rank, const uint64_t *shape) {
  const size_t elem_bytes = strcmp(dtype, "f32") == 0
                                ? sizeof(float)
                                : strcmp(dtype, "bool") == 0 ? 1u
                                                             : sizeof(uint16_t);
  const size_t elems = rank == 0u ? 1u : (size_t)shape[0];
  return (et_kernel_tensor_view_v1){
      .struct_size = sizeof(et_kernel_tensor_view_v1),
      .data = data,
      .byte_length = elems * elem_bytes,
      .dtype = dtype,
      .device = "cpu",
      .layout = ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR,
      .offset_bytes = 0u,
      .rank = rank,
      .shape = shape,
  };
}

static et_kernel_call_v1 make_kernel_call(const char *capability,
                                          const et_kernel_request_v1 *request,
                                          size_t input_count,
                                          const et_kernel_tensor_view_v1 *in,
                                          size_t output_count,
                                          et_kernel_tensor_view_v1 *out) {
  return (et_kernel_call_v1){
      .struct_size = sizeof(et_kernel_call_v1),
      .capability = capability,
      .request = request,
      .input_count = input_count,
      .input_stride = sizeof(et_kernel_tensor_view_v1),
      .input_bytes = input_count * sizeof(et_kernel_tensor_view_v1),
      .inputs = in,
      .output_count = output_count,
      .output_stride = sizeof(et_kernel_tensor_view_v1),
      .output_bytes = output_count * sizeof(et_kernel_tensor_view_v1),
      .outputs = out,
  };
}

static int mp4_cast_tile(const et_kernel_runtime *mp4, const format_spec *fmt,
                         uint64_t tile_len, float *scaled, uint16_t *narrow) {
  const uint64_t shape[1] = {tile_len};
  const et_kernel_request_v1 request = {
      .struct_size = sizeof(request),
      .operation = fmt->cast_op,
      .dtype = "f32",
      .device = "cpu",
      .rank = 1u,
      .shape = shape,
      .deterministic = 1u,
      .reserved = {0},
  };
  const et_kernel_tensor_view_v1 in = mp4_view(scaled, "f32", 1u, shape);
  et_kernel_tensor_view_v1 out = mp4_view(narrow, fmt->dtype, 1u, shape);
  const et_kernel_call_v1 call =
      make_kernel_call(fmt->cast_cap, &request, 1u, &in, 1u, &out);
  et_kernel_error error;
  const int status = et_kernel_runtime_dispatch(mp4, &call, &error);
  if (status != 0)
    CHECK(error.code == ET_KERNEL_CODE_PROVIDER_REJECTED);
  return status;
}

static uint8_t mp4_unscale_tile(const et_kernel_runtime *mp4,
                                const format_spec *fmt, uint64_t tile_len,
                                uint16_t *narrow, float inverse,
                                float *unscaled) {
  const uint64_t shape[1] = {tile_len};
  const et_kernel_request_v1 request = {
      .struct_size = sizeof(request),
      .operation = fmt->unscale_op,
      .dtype = "f32",
      .device = "cpu",
      .rank = 1u,
      .shape = shape,
      .deterministic = 1u,
      .reserved = {0},
  };
  const et_kernel_tensor_view_v1 in[2] = {
      mp4_view(narrow, fmt->dtype, 1u, shape),
      mp4_view(&inverse, "f32", 0u, NULL),
  };
  uint8_t overflow = UINT8_MAX;
  et_kernel_tensor_view_v1 out[2] = {
      mp4_view(unscaled, "f32", 1u, shape),
      mp4_view(&overflow, "bool", 0u, NULL),
  };
  const et_kernel_call_v1 call =
      make_kernel_call("kernel.grad-unscale", &request, 2u, in, 2u, out);
  et_kernel_error error;
  CHECK(et_kernel_runtime_dispatch(mp4, &call, &error) == 0);
  CHECK(overflow <= 1u);
  return overflow;
}

/* Handles arbitrary tensor lengths cleanly by greedily decomposing into
 * accepted MP4 K1 1D shapes: [256], [64], [16], [8], [1]. */
static uint8_t mp4_scale_cast_unscale_all(const et_kernel_runtime *mp4,
                                          const format_spec *fmt,
                                          const span_desc spans[TENSORS],
                                          float scale,
                                          const float raw[WEIGHT_WORDS],
                                          mp4_step_buffers *out) {
  static const uint64_t valid_tiles[] = {256u, 64u, 16u, 8u, 1u};
  double activity = 0.0;
  float peak = 0.0f;
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    CHECK(isfinite(raw[i]));
    activity += fabs((double)raw[i]);
    const float scaled = raw[i] * scale;
    out->scaled[i] = scaled;
    if (!isfinite(scaled))
      return GRAD_F32_SCALE_OVERFLOW;
    peak = fmaxf(peak, fabsf(scaled));
  }
  CHECK(activity > 0.001);
  out->peak_scaled = peak;

  const float inverse = 1.0f / scale;
  CHECK(isfinite(inverse) && inverse > 0.0f);
  for (size_t p = 0; p < TENSORS; ++p) {
    size_t pos = spans[p].offset;
    size_t remaining = spans[p].words;
    while (remaining > 0u) {
      uint64_t tile = 1u;
      for (size_t t = 0; t < COUNT(valid_tiles); ++t) {
        if (valid_tiles[t] <= (uint64_t)remaining) {
          tile = valid_tiles[t];
          break;
        }
      }
      if (mp4_cast_tile(mp4, fmt, tile, out->scaled + pos, out->narrow + pos) !=
          0)
        return GRAD_NARROW_REJECT;
      if (mp4_unscale_tile(mp4, fmt, tile, out->narrow + pos, inverse,
                           out->unscaled + pos) != 0u)
        return GRAD_UNSCALE_OVERFLOW;
      pos += (size_t)tile;
      remaining -= (size_t)tile;
    }
  }
  return GRAD_CLEAN;
}

static void check_unscale_close(const float actual[WEIGHT_WORDS],
                                const float baseline[WEIGHT_WORDS],
                                const format_spec *fmt) {
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    CHECK(isfinite(actual[i]) && isfinite(baseline[i]));
    const float diff = fabsf(actual[i] - baseline[i]);
    const float limit = fmt->atol + fmt->rtol * fabsf(baseline[i]);
    if (diff > limit) {
      fprintf(stderr, "unscale parity mismatch fmt=%s i=%zu actual=%.9g "
                      "raw=%.9g diff=%.9g limit=%.9g\n",
              fmt->dtype, i, (double)actual[i], (double)baseline[i],
              (double)diff, (double)limit);
      exit(EXIT_FAILURE);
    }
  }
}

/* Native F32 parameters & O2 AdamW helpers. */
static et_f32_tensor *tensor_from_words(const span_desc *entry,
                                        const uint32_t *words) {
  et_f32_tensor *tensor = NULL;
  CHECK(et_f32_tensor_create_v1(entry->rank, entry->dims, &tensor, NULL) == 0);
  CHECK(et_f32_tensor_copy_bits_from_v1(tensor, words, entry->words, NULL) ==
        0);
  return tensor;
}

static et_f32_tensor *tensor_from_floats(const span_desc *entry,
                                         const float *data) {
  uint32_t bits[WIDTH * WIDTH];
  CHECK(entry->words <= COUNT(bits));
  memcpy(bits, data + entry->offset, entry->words * sizeof(uint32_t));
  return tensor_from_words(entry, bits);
}

static void allocate_parameters(live_model *model,
                                const span_desc spans[TENSORS]) {
  for (size_t i = 0; i < TENSORS; ++i) {
    et_f32_tensor *value = tensor_from_floats(&spans[i], model->data.parameters);
    CHECK(et_f32_parameter_create_v1(value, &model->parameters[i], NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&value, NULL) == 0);
    CHECK(et_f32_parameter_bind_identity_v1(model->parameters[i],
                                            model->parameters[i], NULL) == 0);
  }
}

static void enroll_optimizer(live_model *model, int dummy_for_restore) {
  et_o2_optimizer_builder *builder = NULL;
  CHECK(et_o2_optimizer_builder_create_v1(
            TENSORS, linear_o2_config.clip_kind, linear_o2_config.clip_max_bits,
            dummy_for_restore ? ET_O2_SCHEDULE_CONSTANT
                              : linear_o2_config.schedule_kind,
            dummy_for_restore ? 0u : linear_o2_config.warmup_updates,
            dummy_for_restore ? 0u : linear_o2_config.total_updates,
            dummy_for_restore ? 0x3f800000u
                              : linear_o2_config.minimum_ratio_bits,
            &builder, NULL) == 0);
  for (size_t p = 0; p < TENSORS; ++p) {
    uint32_t opts[OPTION_COUNT];
    for (size_t o = 0; o < OPTION_COUNT; ++o) {
      opts[o] = dummy_for_restore ? dummy_o2_options[o]
                                  : base_o2_options[o] + (uint32_t)p * 0x1000u;
    }
    CHECK(et_o2_optimizer_builder_set_v1(
              builder, p, model->parameters[p], model->parameters[p],
              opts[ET_O2_OPTION_LEARNING_RATE], opts[ET_O2_OPTION_BETA1],
              opts[ET_O2_OPTION_BETA2], opts[ET_O2_OPTION_EPSILON],
              opts[ET_O2_OPTION_WEIGHT_DECAY], NULL) == 0);
  }
  CHECK(et_o2_optimizer_builder_finish_v1(&builder, &model->optimizer, NULL) ==
        0);
}

static void check_gradient_count(const live_model *model, uint64_t count) {
  for (size_t i = 0; i < TENSORS; ++i) {
    et_f32_gradient_metadata_v1 meta = {.struct_size = sizeof(meta)};
    CHECK(et_f32_parameter_gradient_metadata_v1(model->parameters[i], &meta,
                                                NULL) == 0);
    CHECK(meta.contribution_count == count);
    CHECK(meta.normalization_weight_bits == (count ? 0x3f800000u : 0u));
  }
}

static void copy_param_values(const live_model *model,
                              const span_desc spans[TENSORS],
                              uint32_t values[WEIGHT_WORDS]) {
  for (size_t i = 0; i < TENSORS; ++i) {
    const et_f32_tensor *value = NULL;
    CHECK(et_f32_parameter_value_tensor_v1(model->parameters[i], &value,
                                           NULL) == 0);
    CHECK(et_f32_tensor_copy_bits_to_v1(value, values + spans[i].offset,
                                        spans[i].words, NULL) == 0);
  }
}

static void capture_model_state(const live_model *model,
                                const span_desc spans[TENSORS],
                                model_state_bits *out) {
  memset(out, 0, sizeof(*out));
  copy_param_values(model, spans, out->values);
  CHECK(model->optimizer != NULL);
  et_o2_optimizer_state *snapshot = NULL;
  size_t count = 0u;
  CHECK(et_o2_optimizer_state_snapshot_v1(model->optimizer, &snapshot, NULL) ==
        0);
  CHECK(et_o2_optimizer_state_entry_count_v1(snapshot, &count, NULL) == 0);
  CHECK(count == TENSORS);
  CHECK(et_o2_optimizer_state_completed_updates_v1(snapshot, &out->completed,
                                                   NULL) == 0);
  uint64_t live_completed = UINT64_MAX;
  CHECK(et_o2_optimizer_completed_updates_v1(model->optimizer, &live_completed,
                                             NULL) == 0);
  CHECK(live_completed == out->completed);
  CHECK(et_o2_optimizer_schedule_factor_bits_v1(
            model->optimizer, &out->schedule_factor, NULL) == 0);
  for (size_t p = 0; p < TENSORS; ++p) {
    const span_desc *sp = &spans[p];
    for (uint32_t m = 0; m < MOMENT_COUNT; ++m) {
      CHECK(et_o2_optimizer_state_copy_moment_bits_v1(
                snapshot, p, m, out->moments[m] + sp->offset, sp->words,
                NULL) == 0);
    }
    for (uint32_t o = 0; o < OPTION_COUNT; ++o) {
      CHECK(et_o2_optimizer_state_option_bits_v1(snapshot, p, o,
                                                 &out->options[p][o], NULL) ==
            0);
    }
  }
  CHECK(et_o2_optimizer_state_release_v1(snapshot, NULL) == 0);
}

static void check_nonzero_finite_moments(const model_state_bits *state,
                                         const span_desc spans[TENSORS]) {
  for (size_t p = 0; p < TENSORS; ++p) {
    const span_desc *sp = &spans[p];
    for (uint32_t m = 0; m < MOMENT_COUNT; ++m) {
      uint32_t active = 0u;
      for (size_t j = 0; j < sp->words; ++j) {
        const uint32_t bits = state->moments[m][sp->offset + j];
        CHECK((bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000));
        if (m == ET_O2_MOMENT_EXP_AVG_SQ)
          CHECK((bits & UINT32_C(0x80000000)) == 0u);
        active |= bits & UINT32_C(0x7fffffff);
      }
      CHECK(active != 0u);
    }
  }
}

static void check_same_model_state(const model_state_bits *a,
                                   const model_state_bits *b) {
  CHECK(memcmp(a->values, b->values, sizeof(a->values)) == 0);
  CHECK(memcmp(a->moments, b->moments, sizeof(a->moments)) == 0);
  CHECK(memcmp(a->options, b->options, sizeof(a->options)) == 0);
  CHECK(a->completed == b->completed);
  CHECK(a->schedule_factor == b->schedule_factor);
}

static void apply_o2_update(live_model *model, const span_desc spans[TENSORS],
                            const float unscaled[WEIGHT_WORDS]) {
  if (model->optimizer == NULL)
    enroll_optimizer(model, 0);
  check_gradient_count(model, 0u);
  et_f32_tensor *numerators[TENSORS];
  et_f32_gradient_contribution_v1 rows[TENSORS];
  for (size_t i = 0; i < TENSORS; ++i) {
    numerators[i] = tensor_from_floats(&spans[i], unscaled);
    rows[i] = (et_f32_gradient_contribution_v1){
        .struct_size = sizeof(rows[i]),
        .destination = model->parameters[i],
        .weighted_numerator = numerators[i],
        .expected_ordinal = 0u,
    };
  }
  et_f32_gradient_plan *plan = NULL;
  CHECK(et_f32_gradient_plan_prepare_v1(TENSORS, rows, 0x3f800000u, &plan,
                                        NULL) == 0);
  CHECK(et_f32_gradient_plan_commit_v1(plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_release_v1(&plan, NULL) == 0);
  for (size_t i = 0; i < TENSORS; ++i)
    CHECK(et_f32_tensor_destroy_v1(&numerators[i], NULL) == 0);
  check_gradient_count(model, 1u);
  CHECK(et_o2_optimizer_step_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_zero_grad_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
        0);
  check_gradient_count(model, 0u);
}

static void encode_scaler(const et_mp4_loss_scaler_v1 *scaler,
                          uint8_t record[SCALER_RECORD_BYTES]) {
  CHECK(et_mp4_loss_scaler_encode_v1(scaler, record, SCALER_RECORD_BYTES) ==
        ET_MP4_LOSS_SCALER_RECORD_OK);
}

static void init_scaler(et_mp4_loss_scaler_v1 *scaler, const format_spec *fmt) {
  CHECK(et_mp4_loss_scaler_init(scaler, fmt->max_scale, 2.0f, 0.5f, 2u, 1.0f,
                                fmt->max_scale) ==
        ET_MP4_LOSS_SCALER_STEP_ACCEPTED);
}

static void reconstruct_and_load_o2(live_model *model,
                                    const span_desc spans[TENSORS],
                                    const model_state_bits *saved) {
  et_o2_state_reconstruct_config_v1 cfg = linear_o2_config;
  cfg.completed_updates = saved->completed;
  et_o2_state_reconstruct_builder *builder = NULL;
  CHECK(et_o2_optimizer_state_reconstruct_create_v1(&cfg, &builder, NULL) == 0);
  for (size_t p = 0; p < TENSORS; ++p) {
    const span_desc *sp = &spans[p];
    const et_o2_state_reconstruct_entry_v1 entry = {
        .struct_size = sizeof(entry),
        .rank = sp->rank,
        .shape = sp->dims,
        .exp_avg_bits = saved->moments[ET_O2_MOMENT_EXP_AVG] + sp->offset,
        .exp_avg_sq_bits = saved->moments[ET_O2_MOMENT_EXP_AVG_SQ] + sp->offset,
        .element_count = sp->words,
        .learning_rate_bits = saved->options[p][ET_O2_OPTION_LEARNING_RATE],
        .beta1_bits = saved->options[p][ET_O2_OPTION_BETA1],
        .beta2_bits = saved->options[p][ET_O2_OPTION_BETA2],
        .epsilon_bits = saved->options[p][ET_O2_OPTION_EPSILON],
        .weight_decay_bits = saved->options[p][ET_O2_OPTION_WEIGHT_DECAY],
        .reserved = 0u,
    };
    CHECK(et_o2_optimizer_state_reconstruct_set_v1(builder, p, &entry, NULL) ==
          0);
  }
  et_o2_optimizer_state *restored = NULL;
  CHECK(et_o2_optimizer_state_reconstruct_prepare_v1(builder, NULL) == 0);
  CHECK(et_o2_optimizer_state_reconstruct_commit_v1(&builder, &restored,
                                                    NULL) == 0);
  CHECK(et_o2_optimizer_state_reconstruct_abort_v1(&builder, NULL) == 0);
  CHECK(et_o2_optimizer_load_state_v1(model->optimizer, restored, NULL) == 0);
  CHECK(et_o2_optimizer_state_release_v1(restored, NULL) == 0);
}

/* Calibrate a target offset against the live 3-layer AC4 model so all raw
 * gradients and all scaled f32 values at max_scale are finite, yet the peak
 * scaled gradient exceeds fmt->finite_narrow_limit (and at half_scale is well
 * below fmt->finite_narrow_limit). */
static int probe_ac4_max_grad(const fixture_data *data, const float *target,
                              uint64_t ac4_step, float *max_grad_out) {
  ac4_runner probe;
  et_ac4_config_v1 cfg = make_ac4_config(ET_AC4_POLICY_NONE, 0u);
  cfg.step = ac4_step;
  init_ac4_runner(&probe, cfg, data);
  bind_ac4_inputs(&probe, data, target);
  const et_ac4_status status =
      et_ac4_run_v1(&probe.config, &probe.io, &probe.result);
  if (status != ET_AC4_OK) {
    CHECK(status == ET_AC4_NUMERIC_ERROR);
    close_ac4_runner(&probe);
    return 0;
  }
  CHECK(isfinite(probe.result.loss));
  float largest = 0.0f;
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    CHECK(isfinite(probe.grad[i]));
    largest = fmaxf(largest, fabsf(probe.grad[i]));
  }
  close_ac4_runner(&probe);
  *max_grad_out = largest;
  return 1;
}

static void make_fault_target(const fixture_data *data, uint64_t ac4_step,
                              const format_spec *fmt,
                              float fault_target[X_ELEMS]) {
  float normal_max = 0.0f;
  CHECK(probe_ac4_max_grad(data, data->target, ac4_step, &normal_max));
  CHECK(normal_max < fmt->desired_raw_fault);

  float low = 0.0f, high = 1.0f;
  for (unsigned expansion = 0; expansion < 40u; ++expansion) {
    for (size_t i = 0; i < X_ELEMS; ++i)
      fault_target[i] = data->target[i] + high;
    float gmax = 0.0f;
    if (!probe_ac4_max_grad(data, fault_target, ac4_step, &gmax) ||
        gmax >= fmt->desired_raw_fault)
      break;
    low = high;
    high *= 2.0f;
    CHECK(isfinite(high) && expansion < 39u);
  }
  for (unsigned iter = 0; iter < 48u; ++iter) {
    const float mid = (low + high) * 0.5f;
    if (mid == low || mid == high)
      break;
    for (size_t i = 0; i < X_ELEMS; ++i)
      fault_target[i] = data->target[i] + mid;
    float gmax = 0.0f;
    if (probe_ac4_max_grad(data, fault_target, ac4_step, &gmax) &&
        gmax < fmt->desired_raw_fault)
      low = mid;
    else
      high = mid;
  }
  for (size_t i = 0; i < X_ELEMS; ++i)
    fault_target[i] = data->target[i] + high;
  float final_max = 0.0f;
  CHECK(probe_ac4_max_grad(data, fault_target, ac4_step, &final_max));
  const float scaled_at_max = final_max * fmt->max_scale;
  const float scaled_at_half = final_max * (fmt->max_scale * 0.5f);
  CHECK(isfinite(scaled_at_max) && scaled_at_max > fmt->finite_narrow_limit);
  CHECK(isfinite(scaled_at_half) && scaled_at_half < fmt->finite_narrow_limit);
}

/* Verify AC4 activation-cap rejection BEFORE O2 enrollment. */
static void verify_cap_rejection_pre_enroll(live_model *replay,
                                            const span_desc spans[TENSORS],
                                            uint64_t ac4_step) {
  et_o2_test_live_counts_v1 counts_before = {.struct_size =
                                                 sizeof(counts_before)};
  et_o2_test_live_counts_v1 counts_after = {.struct_size = sizeof(counts_after)};
  et_o2_test_live_counts_snapshot_v1(&counts_before);
  const fixture_data orig_data = replay->data;
  const et_mp4_loss_scaler_v1 orig_scaler = replay->scaler;
  uint8_t scaler_rec_before[SCALER_RECORD_BYTES];
  uint8_t scaler_rec_after[SCALER_RECORD_BYTES];
  encode_scaler(&replay->scaler, scaler_rec_before);
  uint32_t weights_before[WEIGHT_WORDS], weights_after[WEIGHT_WORDS];
  copy_param_values(replay, spans, weights_before);

  const uint32_t sc_before = wrapped_scaler_updates;
  const uint32_t pl_before = wrapped_plans;
  const uint32_t up_before = wrapped_updates;

  const size_t cap = replay->ac4.config.activation_limit_bytes;
  memset(replay->ac4.output, 0xa1, sizeof(replay->ac4.output));
  memset(replay->ac4.dx, 0xa1, sizeof(replay->ac4.dx));
  memset(replay->ac4.grad, 0xa1, sizeof(replay->ac4.grad));
  memset(&replay->ac4.result, 0xa1, sizeof(replay->ac4.result));
  memset(replay->ac4.workspace, 0xa1, replay->ac4.plan.workspace_bytes);

  replay->ac4.config.step = ac4_step;
  replay->ac4.config.activation_limit_bytes = cap - 1u;
  bind_ac4_inputs(&replay->ac4, &replay->data, replay->data.target);
  const et_ac4_status status =
      et_ac4_run_v1(&replay->ac4.config, &replay->ac4.io, &replay->ac4.result);
  CHECK(status == ET_AC4_ACTIVATION_LIMIT);
  replay->ac4.config.activation_limit_bytes = cap;

  const void *buffers[] = {replay->ac4.output, replay->ac4.dx, replay->ac4.grad,
                           &replay->ac4.result, replay->ac4.workspace};
  const size_t sizes[] = {sizeof(replay->ac4.output), sizeof(replay->ac4.dx),
                          sizeof(replay->ac4.grad), sizeof(replay->ac4.result),
                          replay->ac4.plan.workspace_bytes};
  for (size_t b = 0; b < COUNT(buffers); ++b) {
    const unsigned char *bytes = (const unsigned char *)buffers[b];
    for (size_t j = 0; j < sizes[b]; ++j)
      CHECK(bytes[j] == 0xa1u);
  }
  CHECK(wrapped_scaler_updates == sc_before);
  CHECK(wrapped_plans == pl_before);
  CHECK(wrapped_updates == up_before);
  CHECK(replay->optimizer == NULL);
  et_o2_test_live_counts_snapshot_v1(&counts_after);
  CHECK(memcmp(&counts_before, &counts_after, sizeof(counts_before)) == 0);
  CHECK(memcmp(&orig_scaler, &replay->scaler, sizeof(orig_scaler)) == 0);
  encode_scaler(&replay->scaler, scaler_rec_after);
  CHECK(memcmp(scaler_rec_before, scaler_rec_after, SCALER_RECORD_BYTES) == 0);
  CHECK(memcmp(&orig_data, &replay->data, sizeof(orig_data)) == 0);
  copy_param_values(replay, spans, weights_after);
  CHECK(memcmp(weights_before, weights_after, sizeof(weights_before)) == 0);
  check_gradient_count(replay, 0u);
}

/* Verify AC4 activation-cap rejection AFTER O2 enrollment with live nonzero
 * 54 moments, O2 schedule/counters, and scaler state intact. */
static void verify_cap_rejection_post_enroll(live_model *replay,
                                             const span_desc spans[TENSORS],
                                             uint64_t ac4_step) {
  CHECK(replay->optimizer != NULL);
  model_state_bits state_before, state_after;
  capture_model_state(replay, spans, &state_before);
  check_nonzero_finite_moments(&state_before, spans);
  const et_mp4_loss_scaler_v1 orig_scaler = replay->scaler;
  uint8_t scaler_rec_before[SCALER_RECORD_BYTES];
  uint8_t scaler_rec_after[SCALER_RECORD_BYTES];
  encode_scaler(&replay->scaler, scaler_rec_before);

  const uint32_t sc_before = wrapped_scaler_updates;
  const uint32_t pl_before = wrapped_plans;
  const uint32_t up_before = wrapped_updates;

  const size_t cap = replay->ac4.config.activation_limit_bytes;
  memset(replay->ac4.output, 0xa5, sizeof(replay->ac4.output));
  memset(replay->ac4.dx, 0xa5, sizeof(replay->ac4.dx));
  memset(replay->ac4.grad, 0xa5, sizeof(replay->ac4.grad));
  memset(&replay->ac4.result, 0xa5, sizeof(replay->ac4.result));
  memset(replay->ac4.workspace, 0xa5, replay->ac4.plan.workspace_bytes);

  replay->ac4.config.step = ac4_step;
  replay->ac4.config.activation_limit_bytes = cap - 1u;
  bind_ac4_inputs(&replay->ac4, &replay->data, replay->data.target);
  const et_ac4_status status =
      et_ac4_run_v1(&replay->ac4.config, &replay->ac4.io, &replay->ac4.result);
  CHECK(status == ET_AC4_ACTIVATION_LIMIT);
  replay->ac4.config.activation_limit_bytes = cap;

  const void *buffers[] = {replay->ac4.output, replay->ac4.dx, replay->ac4.grad,
                           &replay->ac4.result, replay->ac4.workspace};
  const size_t sizes[] = {sizeof(replay->ac4.output), sizeof(replay->ac4.dx),
                          sizeof(replay->ac4.grad), sizeof(replay->ac4.result),
                          replay->ac4.plan.workspace_bytes};
  for (size_t b = 0; b < COUNT(buffers); ++b) {
    const unsigned char *bytes = (const unsigned char *)buffers[b];
    for (size_t j = 0; j < sizes[b]; ++j)
      CHECK(bytes[j] == 0xa5u);
  }
  CHECK(wrapped_scaler_updates == sc_before);
  CHECK(wrapped_plans == pl_before);
  CHECK(wrapped_updates == up_before);
  CHECK(memcmp(&orig_scaler, &replay->scaler, sizeof(orig_scaler)) == 0);
  encode_scaler(&replay->scaler, scaler_rec_after);
  CHECK(memcmp(scaler_rec_before, scaler_rec_after, SCALER_RECORD_BYTES) == 0);
  capture_model_state(replay, spans, &state_after);
  check_same_model_state(&state_after, &state_before);
  check_gradient_count(replay, 0u);
}

static void run_single_attempt(const et_kernel_runtime *mp4,
                               const format_spec *fmt,
                               const span_desc spans[TENSORS],
                               live_model *model, uint64_t ac4_step,
                               const float *active_target, int expect_reject,
                               mp4_step_buffers *step_out,
                               model_state_bits *state_out) {
  memset(step_out, 0, sizeof(*step_out));
  model_state_bits before_state;
  const int had_optimizer = model->optimizer != NULL;
  if (had_optimizer)
    capture_model_state(model, spans, &before_state);

  model->ac4.config.step = ac4_step;
  bind_ac4_inputs(&model->ac4, &model->data, active_target);
  CHECK(et_ac4_run_v1(&model->ac4.config, &model->ac4.io,
                      &model->ac4.result) == ET_AC4_OK);
  check_ac4_stats(&model->ac4);
  CHECK(isfinite(model->ac4.result.loss));

  const uint32_t sc_before = wrapped_scaler_updates;
  const uint32_t pl_before = wrapped_plans;
  const uint32_t up_before = wrapped_updates;

  step_out->gradient_status = mp4_scale_cast_unscale_all(
      mp4, fmt, spans, model->scaler.scale, model->ac4.grad, step_out);
  step_out->scaler_status = et_mp4_loss_scaler_update(
      &model->scaler, step_out->gradient_status != GRAD_CLEAN);
  if (step_out->scaler_status == ET_MP4_LOSS_SCALER_STEP_ACCEPTED) {
    CHECK(!expect_reject);
    CHECK(step_out->gradient_status == GRAD_CLEAN);
    check_unscale_close(step_out->unscaled, model->ac4.grad, fmt);
    apply_o2_update(model, spans, step_out->unscaled);
  } else {
    CHECK(expect_reject);
    CHECK(step_out->gradient_status == GRAD_NARROW_REJECT);
    CHECK(step_out->scaler_status == ET_MP4_LOSS_SCALER_OVERFLOW_BACKOFF);
    CHECK(step_out->peak_scaled > fmt->finite_narrow_limit);
    CHECK(had_optimizer);
    CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
          0);
  }

  step_out->delta_scaler_calls = wrapped_scaler_updates - sc_before;
  step_out->delta_plan_calls = wrapped_plans - pl_before;
  step_out->delta_step_calls = wrapped_updates - up_before;
  encode_scaler(&model->scaler, step_out->scaler_record);

  capture_model_state(model, spans, state_out);
  check_nonzero_finite_moments(state_out, spans);
  if (expect_reject) {
    CHECK(step_out->delta_scaler_calls == 1u);
    CHECK(step_out->delta_plan_calls == 0u);
    CHECK(step_out->delta_step_calls == 0u);
    check_same_model_state(state_out, &before_state);
  } else {
    CHECK(step_out->delta_scaler_calls == 1u);
    CHECK(step_out->delta_plan_calls == 1u);
    CHECK(step_out->delta_step_calls == 1u);
    if (had_optimizer) {
      CHECK(state_out->completed == before_state.completed + 1u);
      CHECK(state_out->schedule_factor != before_state.schedule_factor);
      CHECK(memcmp(state_out->values, before_state.values,
                   sizeof(before_state.values)) != 0);
    } else {
      CHECK(state_out->completed == 1u);
      CHECK(memcmp(state_out->values, model->data.parameters,
                   sizeof(state_out->values)) != 0);
    }
    memcpy(model->data.parameters, state_out->values, sizeof(state_out->values));
  }
}

static void verify_pair_parity(const live_model *retained,
                               const live_model *replay,
                               const mp4_step_buffers *ret_buf,
                               const mp4_step_buffers *rep_buf,
                               const model_state_bits *ret_state,
                               const model_state_bits *rep_state) {
  CHECK(retained->optimizer != replay->optimizer);
  CHECK(retained->ac4.result.memory.rematerialized_layers == 0u);
  CHECK(replay->ac4.result.memory.rematerialized_layers > 0u);
  CHECK(replay->ac4.result.memory.workspace_bytes <
        retained->ac4.result.memory.workspace_bytes);
  CHECK(memcmp(&retained->ac4.result.loss, &replay->ac4.result.loss,
               sizeof(double)) == 0);
  CHECK(memcmp(retained->ac4.output, replay->ac4.output,
               sizeof(retained->ac4.output)) == 0);
  CHECK(memcmp(retained->ac4.dx, replay->ac4.dx, sizeof(retained->ac4.dx)) ==
        0);
  CHECK(memcmp(retained->ac4.grad, replay->ac4.grad,
               sizeof(retained->ac4.grad)) == 0);
  CHECK(ret_buf->gradient_status == rep_buf->gradient_status);
  CHECK(ret_buf->scaler_status == rep_buf->scaler_status);
  CHECK(memcmp(&ret_buf->peak_scaled, &rep_buf->peak_scaled, sizeof(float)) ==
        0);
  CHECK(memcmp(ret_buf->scaled, rep_buf->scaled, sizeof(ret_buf->scaled)) == 0);
  CHECK(memcmp(ret_buf->narrow, rep_buf->narrow, sizeof(ret_buf->narrow)) == 0);
  CHECK(memcmp(ret_buf->unscaled, rep_buf->unscaled,
               sizeof(ret_buf->unscaled)) == 0);
  CHECK(memcmp(ret_buf->scaler_record, rep_buf->scaler_record,
               SCALER_RECORD_BYTES) == 0);
  CHECK(ret_buf->delta_scaler_calls == rep_buf->delta_scaler_calls);
  CHECK(ret_buf->delta_plan_calls == rep_buf->delta_plan_calls);
  CHECK(ret_buf->delta_step_calls == rep_buf->delta_step_calls);
  check_same_model_state(ret_state, rep_state);
}

static void write_exact(FILE *f, const void *data, size_t bytes) {
  CHECK(fwrite(data, 1u, bytes, f) == bytes);
}

static void read_exact(FILE *f, void *data, size_t bytes) {
  CHECK(fread(data, 1u, bytes, f) == bytes);
  CHECK(fgetc(f) == EOF);
}

static void write_post_split_attempt(FILE *trace, uint64_t ac4_step,
                                     const live_model *retained,
                                     const live_model *replay,
                                     const mp4_step_buffers *buf,
                                     const model_state_bits *state) {
  if (trace == NULL)
    return;
  const uint64_t ret_ws = (uint64_t)retained->ac4.result.memory.workspace_bytes;
  const uint64_t rep_ws = (uint64_t)replay->ac4.result.memory.workspace_bytes;
  const uint32_t rep_fw = replay->ac4.result.memory.rematerialized_layers;
  write_exact(trace, &ac4_step, sizeof(ac4_step));
  write_exact(trace, &ret_ws, sizeof(ret_ws));
  write_exact(trace, &rep_ws, sizeof(rep_ws));
  write_exact(trace, &rep_fw, sizeof(rep_fw));
  write_exact(trace, replay->ac4.output, sizeof(replay->ac4.output));
  write_exact(trace, &replay->ac4.result.loss, sizeof(double));
  write_exact(trace, replay->ac4.dx, sizeof(replay->ac4.dx));
  write_exact(trace, replay->ac4.grad, sizeof(replay->ac4.grad));
  write_exact(trace, buf->scaled, sizeof(buf->scaled));
  write_exact(trace, buf->narrow, sizeof(buf->narrow));
  write_exact(trace, buf->unscaled, sizeof(buf->unscaled));
  write_exact(trace, &buf->peak_scaled, sizeof(buf->peak_scaled));
  write_exact(trace, &buf->gradient_status, sizeof(buf->gradient_status));
  write_exact(trace, &buf->scaler_status, sizeof(buf->scaler_status));
  write_exact(trace, buf->scaler_record, SCALER_RECORD_BYTES);
  write_exact(trace, &buf->delta_scaler_calls, sizeof(buf->delta_scaler_calls));
  write_exact(trace, &buf->delta_plan_calls, sizeof(buf->delta_plan_calls));
  write_exact(trace, &buf->delta_step_calls, sizeof(buf->delta_step_calls));
  write_exact(trace, &state->completed, sizeof(state->completed));
  write_exact(trace, &state->schedule_factor, sizeof(state->schedule_factor));
  write_exact(trace, state->values, sizeof(state->values));
  write_exact(trace, state->moments, sizeof(state->moments));
  write_exact(trace, state->options, sizeof(state->options));
}

static void format_path(char *dst, size_t cap, const char *dir,
                        const char *name) {
  const int n = snprintf(dst, cap, "%s/%s", dir, name);
  CHECK(n > 0 && (size_t)n < cap);
}

static void save_checkpoint(const char *state_dir, const format_spec *fmt,
                            uint64_t next_ac4_step,
                            const model_state_bits *state,
                            const et_mp4_loss_scaler_v1 *scaler) {
  uint8_t scaler_record[SCALER_RECORD_BYTES];
  encode_scaler(scaler, scaler_record);
  char path[1024];
  format_path(path, sizeof(path), state_dir, "scaler_record_v1.bin");
  FILE *f = fopen(path, "wb");
  CHECK(f != NULL);
  write_exact(f, scaler_record, SCALER_RECORD_BYTES);
  CHECK(fclose(f) == 0);

  snapshot_payload snap;
  memset(&snap, 0, sizeof(snap));
  memcpy(snap.magic, "ETAC4MP4", 8u);
  snap.version = SNAPSHOT_VERSION;
  snap.format_id = fmt->id;
  snap.shape = gqa_shape;
  snap.epsilon_bits = bits_of_f32(k_epsilon);
  snap.dropout_bits = bits_of_f32(k_dropout);
  snap.seed = k_seed;
  snap.next_ac4_step = next_ac4_step;
  snap.clip_kind = linear_o2_config.clip_kind;
  snap.clip_max_bits = linear_o2_config.clip_max_bits;
  snap.schedule_kind = linear_o2_config.schedule_kind;
  snap.minimum_ratio_bits = linear_o2_config.minimum_ratio_bits;
  snap.warmup_updates = linear_o2_config.warmup_updates;
  snap.total_updates = linear_o2_config.total_updates;
  snap.completed_updates = state->completed;
  snap.schedule_factor = state->schedule_factor;
  memcpy(snap.values, state->values, sizeof(snap.values));
  memcpy(snap.moments, state->moments, sizeof(snap.moments));
  memcpy(snap.options, state->options, sizeof(snap.options));
  snap.crc32 = crc32_ieee(&snap, offsetof(snapshot_payload, crc32));

  format_path(path, sizeof(path), state_dir, "snapshot_v1.bin");
  f = fopen(path, "wb");
  CHECK(f != NULL);
  write_exact(f, &snap, sizeof(snap));
  CHECK(fclose(f) == 0);
}

static int validate_snapshot(const snapshot_payload *snap,
                             const format_spec *fmt) {
  if (memcmp(snap->magic, "ETAC4MP4", 8u) != 0)
    return 0;
  if (snap->version != SNAPSHOT_VERSION || snap->format_id != fmt->id)
    return 0;
  if (snap->crc32 != crc32_ieee(snap, offsetof(snapshot_payload, crc32)))
    return 0;
  if (memcmp(&snap->shape, &gqa_shape, sizeof(gqa_shape)) != 0)
    return 0;
  if (snap->epsilon_bits != bits_of_f32(k_epsilon) ||
      snap->dropout_bits != bits_of_f32(k_dropout) || snap->seed != k_seed)
    return 0;
  if (snap->clip_kind != linear_o2_config.clip_kind ||
      snap->clip_max_bits != linear_o2_config.clip_max_bits ||
      snap->schedule_kind != linear_o2_config.schedule_kind ||
      snap->minimum_ratio_bits != linear_o2_config.minimum_ratio_bits ||
      snap->warmup_updates != linear_o2_config.warmup_updates ||
      snap->total_updates != linear_o2_config.total_updates)
    return 0;
  return 1;
}

static void load_checkpoint(const char *state_dir, const format_spec *fmt,
                            uint64_t *next_ac4_step, model_state_bits *state,
                            et_mp4_loss_scaler_v1 *scaler) {
  char path[1024];
  uint8_t scaler_record[SCALER_RECORD_BYTES];
  format_path(path, sizeof(path), state_dir, "scaler_record_v1.bin");
  FILE *f = fopen(path, "rb");
  CHECK(f != NULL);
  read_exact(f, scaler_record, SCALER_RECORD_BYTES);
  CHECK(fclose(f) == 0);
  CHECK(et_mp4_loss_scaler_decode_v1(scaler_record, SCALER_RECORD_BYTES,
                                     scaler) == ET_MP4_LOSS_SCALER_RECORD_OK);

  snapshot_payload snap;
  format_path(path, sizeof(path), state_dir, "snapshot_v1.bin");
  f = fopen(path, "rb");
  CHECK(f != NULL);
  read_exact(f, &snap, sizeof(snap));
  CHECK(fclose(f) == 0);
  CHECK(validate_snapshot(&snap, fmt));

  *next_ac4_step = snap.next_ac4_step;
  memset(state, 0, sizeof(*state));
  state->completed = snap.completed_updates;
  state->schedule_factor = snap.schedule_factor;
  memcpy(state->values, snap.values, sizeof(state->values));
  memcpy(state->moments, snap.moments, sizeof(state->moments));
  memcpy(state->options, snap.options, sizeof(state->options));
}

static void init_model_pair(live_model *retained, live_model *replay,
                            const span_desc spans[TENSORS],
                            const format_spec *fmt,
                            const model_state_bits *restored_state,
                            const et_mp4_loss_scaler_v1 *restored_scaler) {
  memset(retained, 0, sizeof(*retained));
  memset(replay, 0, sizeof(*replay));
  fill_fixture(&retained->data);
  if (restored_state != NULL)
    memcpy(retained->data.parameters, restored_state->values,
           sizeof(restored_state->values));
  replay->data = retained->data;

  allocate_parameters(retained, spans);
  allocate_parameters(replay, spans);
  for (size_t i = 0; i < TENSORS; ++i)
    CHECK(retained->parameters[i] != replay->parameters[i]);

  if (restored_scaler != NULL) {
    retained->scaler = *restored_scaler;
    replay->scaler = *restored_scaler;
  } else {
    init_scaler(&retained->scaler, fmt);
    init_scaler(&replay->scaler, fmt);
  }

  init_ac4_runner(&retained->ac4, make_ac4_config(ET_AC4_POLICY_NONE, 0u),
                  &retained->data);
  init_ac4_runner(&replay->ac4,
                  make_ac4_config(ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS, 2u),
                  &replay->data);
  CHECK(retained->ac4.workspace != replay->ac4.workspace);
  CHECK(replay->ac4.plan.workspace_bytes < retained->ac4.plan.workspace_bytes);
  CHECK(retained->ac4.plan.gradient_staging_bytes ==
        WEIGHT_WORDS * sizeof(float));
  CHECK(replay->ac4.plan.gradient_staging_bytes == PER_LAYER * sizeof(float));

  if (restored_state != NULL) {
    enroll_optimizer(retained, 1);
    enroll_optimizer(replay, 1);
    reconstruct_and_load_o2(retained, spans, restored_state);
    reconstruct_and_load_o2(replay, spans, restored_state);
    model_state_bits check_ret, check_rep;
    capture_model_state(retained, spans, &check_ret);
    capture_model_state(replay, spans, &check_rep);
    check_same_model_state(&check_ret, restored_state);
    check_same_model_state(&check_rep, restored_state);
  }
}

static void close_model_pair(live_model *retained, live_model *replay) {
  close_ac4_runner(&retained->ac4);
  close_ac4_runner(&replay->ac4);
}

/* Prefix: pre-enrollment cap rejection + Updates 1..2 (with calibrated
 * overflow #1 + same-target retry) stopping with clean_steps=1 pending growth.
 */
static void run_prefix(const et_kernel_runtime *mp4, const format_spec *fmt,
                       const span_desc spans[TENSORS], live_model *retained,
                       live_model *replay, float *peak1_out,
                       model_state_bits *split_state_out) {
  const float half = fmt->max_scale * 0.5f;
  /* Expected distinct linear schedule factors (warmup=3, total=6, min=0.25):
   * before u1: 1/3 (0x3eaaaaab), after u1: 2/3 (0x3f2aaaab), after u2: 1.0
   * (0x3f800000). */
  verify_cap_rejection_pre_enroll(replay, spans, 0u);

  mp4_step_buffers ret_buf, rep_buf;
  model_state_bits ret_state, rep_state;

  /* Attempt 0 -> Accepted Update 1 (ac4_step=0, normal target, scale=max ->
   * clean_steps=1). */
  run_single_attempt(mp4, fmt, spans, replay, 0u, replay->data.target, 0,
                     &rep_buf, &rep_state);
  run_single_attempt(mp4, fmt, spans, retained, 0u, retained->data.target, 0,
                     &ret_buf, &ret_state);
  verify_pair_parity(retained, replay, &ret_buf, &rep_buf, &ret_state,
                     &rep_state);
  CHECK(rep_state.completed == 1u);
  CHECK(rep_state.schedule_factor == 0x3f2aaaabu); /* Next update 2 -> 2/3 */
  CHECK(replay->scaler.scale == fmt->max_scale &&
        replay->scaler.clean_steps == 1u);

  /* Attempt 1 -> Calibrated Overflow Rejection #1 (ac4_step=1, fault_target_1,
   * scale=max -> backoff to half, clean_steps=0, 0 O2 calls). */
  float fault_target[X_ELEMS];
  make_fault_target(&replay->data, 1u, fmt, fault_target);
  run_single_attempt(mp4, fmt, spans, replay, 1u, fault_target, 1, &rep_buf,
                     &rep_state);
  run_single_attempt(mp4, fmt, spans, retained, 1u, fault_target, 1, &ret_buf,
                     &ret_state);
  verify_pair_parity(retained, replay, &ret_buf, &rep_buf, &ret_state,
                     &rep_state);
  CHECK(rep_state.completed == 1u);
  CHECK(replay->scaler.scale == half && replay->scaler.clean_steps == 0u);
  const double rejected_loss = replay->ac4.result.loss;
  float rejected_grad[WEIGHT_WORDS];
  memcpy(rejected_grad, replay->ac4.grad, sizeof(rejected_grad));
  *peak1_out = rep_buf.peak_scaled;

  /* Attempt 2 -> Accepted Update 2 (same-target retry #1 at half ->
   * clean_steps=1 pending growth!, completed=2). */
  run_single_attempt(mp4, fmt, spans, replay, 1u, fault_target, 0, &rep_buf,
                     &rep_state);
  run_single_attempt(mp4, fmt, spans, retained, 1u, fault_target, 0, &ret_buf,
                     &ret_state);
  verify_pair_parity(retained, replay, &ret_buf, &rep_buf, &ret_state,
                     &rep_state);
  CHECK(memcmp(&replay->ac4.result.loss, &rejected_loss, sizeof(double)) == 0);
  CHECK(memcmp(replay->ac4.grad, rejected_grad, sizeof(rejected_grad)) == 0);
  CHECK(rep_state.completed == 2u);
  CHECK(rep_state.schedule_factor == 0x3f800000u); /* Next update 3 -> 1.0 */
  CHECK(replay->scaler.scale == half && replay->scaler.clean_steps == 1u);
  *split_state_out = rep_state;
}

/* Suffix (post-split): post-enrollment cap rejection + Update 3 (pending
 * growth) + Calibrated Overflow #2 + Update 4 (same-target retry) + Update 5
 * (final growth). Identical code path in uninterrupted and receiver! */
static void run_suffix(const et_kernel_runtime *mp4, const format_spec *fmt,
                       const span_desc spans[TENSORS], live_model *retained,
                       live_model *replay, uint64_t start_ac4_step, FILE *trace,
                       float *peak2_out, model_state_bits *final_state_out,
                       uint64_t *final_grad_hash_out, double *final_loss_out) {
  const float half = fmt->max_scale * 0.5f;
  CHECK(start_ac4_step == 2u);
  CHECK(replay->scaler.scale == half && replay->scaler.clean_steps == 1u);
  CHECK(retained->scaler.scale == half && retained->scaler.clean_steps == 1u);

  /* Post-enrollment AC4 activation-cap rejection with live 54 nonzero moments
   * and O2 schedule/counters. */
  verify_cap_rejection_post_enroll(replay, spans, start_ac4_step);

  mp4_step_buffers ret_buf, rep_buf;
  model_state_bits ret_state, rep_state;
  uint32_t seen_factors[3] = {0};

  /* Attempt 3 -> Accepted Update 3 (ac4_step=2, normal target -> pending scale
   * growth half -> max, clean_steps=0, completed=3, next schedule=0.75). */
  run_single_attempt(mp4, fmt, spans, replay, start_ac4_step,
                     replay->data.target, 0, &rep_buf, &rep_state);
  run_single_attempt(mp4, fmt, spans, retained, start_ac4_step,
                     retained->data.target, 0, &ret_buf, &ret_state);
  verify_pair_parity(retained, replay, &ret_buf, &rep_buf, &ret_state,
                     &rep_state);
  CHECK(rep_state.completed == 3u);
  CHECK(rep_state.schedule_factor == 0x3f400000u); /* 0.75 */
  CHECK(replay->scaler.scale == fmt->max_scale &&
        replay->scaler.clean_steps == 0u);
  seen_factors[0] = rep_state.schedule_factor;
  write_post_split_attempt(trace, start_ac4_step, retained, replay, &rep_buf,
                           &rep_state);

  /* Attempt 4 -> Calibrated Overflow Rejection #2 (ac4_step=3, fault_target_2,
   * scale=max -> backoff to half, clean_steps=0, 0 O2 calls). */
  float fault_target[X_ELEMS];
  make_fault_target(&replay->data, start_ac4_step + 1u, fmt, fault_target);
  run_single_attempt(mp4, fmt, spans, replay, start_ac4_step + 1u, fault_target,
                     1, &rep_buf, &rep_state);
  run_single_attempt(mp4, fmt, spans, retained, start_ac4_step + 1u,
                     fault_target, 1, &ret_buf, &ret_state);
  verify_pair_parity(retained, replay, &ret_buf, &rep_buf, &ret_state,
                     &rep_state);
  CHECK(rep_state.completed == 3u);
  CHECK(rep_state.schedule_factor == 0x3f400000u);
  CHECK(replay->scaler.scale == half && replay->scaler.clean_steps == 0u);
  const double rejected_loss = replay->ac4.result.loss;
  float rejected_grad[WEIGHT_WORDS];
  memcpy(rejected_grad, replay->ac4.grad, sizeof(rejected_grad));
  *peak2_out = rep_buf.peak_scaled;
  write_post_split_attempt(trace, start_ac4_step + 1u, retained, replay,
                           &rep_buf, &rep_state);

  /* Attempt 5 -> Accepted Update 4 (same-target retry #2 at half ->
   * clean_steps=1, completed=4, next schedule=0.50). */
  run_single_attempt(mp4, fmt, spans, replay, start_ac4_step + 1u, fault_target,
                     0, &rep_buf, &rep_state);
  run_single_attempt(mp4, fmt, spans, retained, start_ac4_step + 1u,
                     fault_target, 0, &ret_buf, &ret_state);
  verify_pair_parity(retained, replay, &ret_buf, &rep_buf, &ret_state,
                     &rep_state);
  CHECK(memcmp(&replay->ac4.result.loss, &rejected_loss, sizeof(double)) == 0);
  CHECK(memcmp(replay->ac4.grad, rejected_grad, sizeof(rejected_grad)) == 0);
  CHECK(rep_state.completed == 4u);
  CHECK(rep_state.schedule_factor == 0x3f000000u); /* 0.50 */
  CHECK(replay->scaler.scale == half && replay->scaler.clean_steps == 1u);
  seen_factors[1] = rep_state.schedule_factor;
  write_post_split_attempt(trace, start_ac4_step + 1u, retained, replay,
                           &rep_buf, &rep_state);

  /* Attempt 6 -> Accepted Update 5 (ac4_step=4, normal target -> final scale
   * growth half -> max, clean_steps=0, completed=5, next schedule=0.25). */
  run_single_attempt(mp4, fmt, spans, replay, start_ac4_step + 2u,
                     replay->data.target, 0, &rep_buf, &rep_state);
  run_single_attempt(mp4, fmt, spans, retained, start_ac4_step + 2u,
                     retained->data.target, 0, &ret_buf, &ret_state);
  verify_pair_parity(retained, replay, &ret_buf, &rep_buf, &ret_state,
                     &rep_state);
  CHECK(rep_state.completed == 5u);
  CHECK(rep_state.schedule_factor == 0x3e800000u); /* 0.25 */
  CHECK(replay->scaler.scale == fmt->max_scale &&
        replay->scaler.clean_steps == 0u);
  seen_factors[2] = rep_state.schedule_factor;
  CHECK(seen_factors[0] != seen_factors[1] &&
        seen_factors[1] != seen_factors[2] &&
        seen_factors[0] != seen_factors[2]);
  write_post_split_attempt(trace, start_ac4_step + 2u, retained, replay,
                           &rep_buf, &rep_state);

  *final_state_out = rep_state;
  *final_grad_hash_out =
      fnv1a_64(rep_buf.unscaled, sizeof(rep_buf.unscaled)) ^
      fnv1a_64(rep_buf.narrow, sizeof(rep_buf.narrow));
  *final_loss_out = replay->ac4.result.loss;
}

static void run_corrupt_scaler_reject(const char *state_dir,
                                      const format_spec *fmt,
                                      const span_desc spans[TENSORS]) {
  uint64_t next_step = 0u;
  model_state_bits saved_state;
  et_mp4_loss_scaler_v1 saved_scaler;
  load_checkpoint(state_dir, fmt, &next_step, &saved_state, &saved_scaler);

  /* Pre-populate a live model with valid weights, 54 nonzero moments, live O2
   * state, and a distinct pre-populated live scaler. */
  live_model live;
  memset(&live, 0, sizeof(live));
  fill_fixture(&live.data);
  memcpy(live.data.parameters, saved_state.values, sizeof(saved_state.values));
  allocate_parameters(&live, spans);
  enroll_optimizer(&live, 1);
  reconstruct_and_load_o2(&live, spans, &saved_state);
  CHECK(et_mp4_loss_scaler_init(&live.scaler, fmt->max_scale, 2.0f, 0.5f, 4u,
                                1.0f, fmt->max_scale) ==
        ET_MP4_LOSS_SCALER_STEP_ACCEPTED);
  CHECK(memcmp(&live.scaler, &saved_scaler, sizeof(saved_scaler)) != 0);

  model_state_bits state_before, state_after;
  capture_model_state(&live, spans, &state_before);
  check_nonzero_finite_moments(&state_before, spans);
  const et_mp4_loss_scaler_v1 scaler_before = live.scaler;

  /* Read saved 44-byte scaler record from disk and flip bytes in memory. */
  char path[1024];
  uint8_t record[SCALER_RECORD_BYTES];
  format_path(path, sizeof(path), state_dir, "scaler_record_v1.bin");
  FILE *f = fopen(path, "rb");
  CHECK(f != NULL);
  read_exact(f, record, SCALER_RECORD_BYTES);
  CHECK(fclose(f) == 0);

  const uint32_t sc_before = wrapped_scaler_updates;
  const uint32_t pl_before = wrapped_plans;
  const uint32_t up_before = wrapped_updates;

  static const size_t flip_offsets[] = {0u, 8u, 15u, 28u, 43u};
  for (size_t i = 0; i < COUNT(flip_offsets); ++i) {
    uint8_t corrupted[SCALER_RECORD_BYTES];
    memcpy(corrupted, record, SCALER_RECORD_BYTES);
    corrupted[flip_offsets[i]] ^= 0x01u;
    CHECK(et_mp4_loss_scaler_decode_v1(corrupted, SCALER_RECORD_BYTES,
                                       &live.scaler) ==
          ET_MP4_LOSS_SCALER_RECORD_INVALID_RECORD);
    CHECK(memcmp(&live.scaler, &scaler_before, sizeof(scaler_before)) == 0);
    capture_model_state(&live, spans, &state_after);
    check_same_model_state(&state_after, &state_before);
    CHECK(wrapped_scaler_updates == sc_before);
    CHECK(wrapped_plans == pl_before);
    CHECK(wrapped_updates == up_before);
  }

  /* Also verify snapshot CRC rejects a flipped byte in snapshot_v1.bin. */
  snapshot_payload snap;
  format_path(path, sizeof(path), state_dir, "snapshot_v1.bin");
  f = fopen(path, "rb");
  CHECK(f != NULL);
  read_exact(f, &snap, sizeof(snap));
  CHECK(fclose(f) == 0);
  CHECK(validate_snapshot(&snap, fmt) == 1);
  ((uint8_t *)&snap)[sizeof(snap) / 2u] ^= 0x80u;
  CHECK(validate_snapshot(&snap, fmt) == 0);

  printf("AC4-MP4-O2 %s corrupt-scaler-reject PASS: %zu scaler byte flips + "
         "snapshot CRC flip rejected, 0 O2/scaler mutations\n",
         fmt->dtype, COUNT(flip_offsets));
}

int main(int argc, char **argv) {
  const char *fmt_name = NULL;
  const char *mode = NULL;
  const char *state_dir = NULL;
  const char *trace_path = NULL;
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
      fmt_name = argv[++i];
    } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      mode = argv[++i];
    } else if (strcmp(argv[i], "--state-dir") == 0 && i + 1 < argc) {
      state_dir = argv[++i];
    } else if (strcmp(argv[i], "--trace") == 0 && i + 1 < argc) {
      trace_path = argv[++i];
    } else {
      fprintf(stderr, "unexpected argument: %s\n", argv[i]);
      return EXIT_FAILURE;
    }
  }
  CHECK(fmt_name != NULL && mode != NULL);
  const format_spec *fmt = NULL;
  for (size_t i = 0; i < COUNT(formats); ++i) {
    if (strcmp(fmt_name, formats[i].dtype) == 0)
      fmt = &formats[i];
  }
  CHECK(fmt != NULL);

  span_desc spans[TENSORS];
  describe_spans(spans);

  if (strcmp(mode, "corrupt-scaler-reject") == 0) {
    CHECK(state_dir != NULL);
    run_corrupt_scaler_reject(state_dir, fmt, spans);
    return EXIT_SUCCESS;
  }

  et_kernel_runtime *mp4 = NULL;
  et_kernel_error kerr;
  CHECK(et_kernel_runtime_discover(resolve_mp4, NULL, &mp4, &kerr) == 0);

  if (strcmp(mode, "uninterrupted") == 0) {
    CHECK(trace_path != NULL);
    FILE *trace = fopen(trace_path, "wb");
    CHECK(trace != NULL);
    live_model retained, replay;
    init_model_pair(&retained, &replay, spans, fmt, NULL, NULL);
    float peak1 = 0.0f, peak2 = 0.0f;
    model_state_bits split_state, final_state;
    uint64_t final_grad_hash = 0u;
    double final_loss = 0.0;
    run_prefix(mp4, fmt, spans, &retained, &replay, &peak1, &split_state);
    run_suffix(mp4, fmt, spans, &retained, &replay, 2u, trace, &peak2,
               &final_state, &final_grad_hash, &final_loss);
    CHECK(fclose(trace) == 0);
    /* Verify --wrap interceptors fired for every accepted update and every
     * scaler update across both retained and replay models (5 accepted updates
     * + 2 overflow rejections = 7 scaler updates per model -> 14 total; 5 O2
     * plans/steps per model -> 10 total). */
    CHECK(wrapped_scaler_updates == 14u);
    CHECK(wrapped_plans == 10u && wrapped_updates == 10u);
    const uint64_t final_w_hash =
        fnv1a_64(final_state.values, sizeof(final_state.values));
    const uint64_t final_m_hash =
        fnv1a_64(final_state.moments, sizeof(final_state.moments));
    printf("AC4-MP4-O2 %s uninterrupted PASS: layers=%d tensors=%d updates=%" PRIu64
           " ws=%zu/%zu replay_fw=%u peaks=%.9g/%.9g loss=%.9g "
           "w_hash=%016" PRIx64 " m_hash=%016" PRIx64 " g_hash=%016" PRIx64
           " wraps=%u/%u/%u\n",
           fmt->dtype, LAYERS, TENSORS, final_state.completed,
           retained.ac4.result.memory.workspace_bytes,
           replay.ac4.result.memory.workspace_bytes,
           replay.ac4.result.memory.rematerialized_layers, (double)peak1,
           (double)peak2, final_loss, final_w_hash, final_m_hash,
           final_grad_hash, wrapped_scaler_updates, wrapped_plans,
           wrapped_updates);
    close_model_pair(&retained, &replay);
  } else if (strcmp(mode, "producer") == 0) {
    CHECK(state_dir != NULL);
    live_model retained, replay;
    init_model_pair(&retained, &replay, spans, fmt, NULL, NULL);
    float peak1 = 0.0f;
    model_state_bits split_state;
    run_prefix(mp4, fmt, spans, &retained, &replay, &peak1, &split_state);
    /* 2 accepted updates + 1 overflow rejection per model -> 6 scaler, 4 O2. */
    CHECK(wrapped_scaler_updates == 6u);
    CHECK(wrapped_plans == 4u && wrapped_updates == 4u);
    save_checkpoint(state_dir, fmt, 2u, &split_state, &replay.scaler);
    printf("AC4-MP4-O2 %s producer PASS: updates=%" PRIu64
           " clean_steps=%u scale=%.9g peak1=%.9g wraps=%u/%u/%u\n",
           fmt->dtype, split_state.completed, replay.scaler.clean_steps,
           (double)replay.scaler.scale, (double)peak1, wrapped_scaler_updates,
           wrapped_plans, wrapped_updates);
    close_model_pair(&retained, &replay);
  } else if (strcmp(mode, "receiver") == 0) {
    CHECK(state_dir != NULL && trace_path != NULL);
    uint64_t next_ac4_step = 0u;
    model_state_bits restored_state;
    et_mp4_loss_scaler_v1 restored_scaler;
    load_checkpoint(state_dir, fmt, &next_ac4_step, &restored_state,
                    &restored_scaler);
    CHECK(next_ac4_step == 2u);
    CHECK(restored_state.completed == 2u);
    CHECK(restored_scaler.clean_steps == 1u);

    FILE *trace = fopen(trace_path, "wb");
    CHECK(trace != NULL);
    live_model retained, replay;
    init_model_pair(&retained, &replay, spans, fmt, &restored_state,
                    &restored_scaler);
    float peak2 = 0.0f;
    model_state_bits final_state;
    uint64_t final_grad_hash = 0u;
    double final_loss = 0.0;
    run_suffix(mp4, fmt, spans, &retained, &replay, next_ac4_step, trace,
               &peak2, &final_state, &final_grad_hash, &final_loss);
    CHECK(fclose(trace) == 0);
    /* 3 accepted updates + 1 overflow rejection per model -> 8 scaler, 6 O2. */
    CHECK(wrapped_scaler_updates == 8u);
    CHECK(wrapped_plans == 6u && wrapped_updates == 6u);
    const uint64_t final_w_hash =
        fnv1a_64(final_state.values, sizeof(final_state.values));
    const uint64_t final_m_hash =
        fnv1a_64(final_state.moments, sizeof(final_state.moments));
    printf("AC4-MP4-O2 %s receiver PASS: updates=%" PRIu64
           " ws=%zu/%zu replay_fw=%u peak2=%.9g loss=%.9g "
           "w_hash=%016" PRIx64 " m_hash=%016" PRIx64 " g_hash=%016" PRIx64
           " wraps=%u/%u/%u\n",
           fmt->dtype, final_state.completed,
           retained.ac4.result.memory.workspace_bytes,
           replay.ac4.result.memory.workspace_bytes,
           replay.ac4.result.memory.rematerialized_layers, (double)peak2,
           final_loss, final_w_hash, final_m_hash, final_grad_hash,
           wrapped_scaler_updates, wrapped_plans, wrapped_updates);
    close_model_pair(&retained, &replay);
  } else {
    fprintf(stderr, "unknown mode: %s\n", mode);
    et_kernel_runtime_destroy(mp4);
    return EXIT_FAILURE;
  }

  et_kernel_runtime_destroy(mp4);
  return EXIT_SUCCESS;
}
