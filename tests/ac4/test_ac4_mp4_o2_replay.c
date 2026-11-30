#define main ac4_checkpointing_main
#include "test_ac4_checkpointing.c"
#undef main

#include "eshkol_transformer/mp4_loss_scaler_record.h"
#include "eshkol_transformer/mp4_mixed_precision_abi.h"
#include "o2_optimizer_internal.h"

enum {
  LAYERS = 4,
  WIDTH = 8,
  KV_WIDTH = 4,
  ELEMENTS = 2 * 3 * WIDTH,
  TENSORS = 9 * LAYERS,
  PER_LAYER = 2 * WIDTH + 5 * WIDTH * WIDTH + 2 * KV_WIDTH * WIDTH,
  WEIGHT_WORDS = LAYERS * PER_LAYER,
  TILE = 8,
  POLICY_SCHEDULES = 6,
  ACCEPTED_UPDATES = 6,
  OPTION_COUNT = ET_O2_OPTION_WEIGHT_DECAY + 1,
  GRAD_CLEAN = 0,
  GRAD_NARROW_REJECT = 1,
  GRAD_UNSCALE_OVERFLOW = 2,
  GRAD_F32_SCALE_OVERFLOW = 3
};

_Static_assert(WEIGHT_WORDS % TILE == 0,
               "AC4 packed parameter count must tile cleanly for MP4");
_Static_assert(PER_LAYER == 400, "GQA per-layer parameter count changed");
_Static_assert(WEIGHT_WORDS == 1600, "4-layer GQA parameter count changed");

static const uint64_t tile_shape[] = {TILE};
static unsigned wrapped_plan_calls, wrapped_step_calls;

int32_t __real_et_f32_gradient_plan_prepare_v1(
    size_t, const et_f32_gradient_contribution_v1 *, uint32_t,
    et_f32_gradient_plan **, et_f32_tensor_error *);
int32_t __wrap_et_f32_gradient_plan_prepare_v1(
    size_t count, const et_f32_gradient_contribution_v1 *rows, uint32_t weight,
    et_f32_gradient_plan **plan, et_f32_tensor_error *error) {
  ++wrapped_plan_calls;
  return __real_et_f32_gradient_plan_prepare_v1(count, rows, weight, plan,
                                                error);
}

int32_t __real_et_o2_optimizer_step_v1(et_o2_optimizer *, et_o2_error_v1 *);
int32_t __wrap_et_o2_optimizer_step_v1(et_o2_optimizer *optimizer,
                                       et_o2_error_v1 *error) {
  ++wrapped_step_calls;
  return __real_et_o2_optimizer_step_v1(optimizer, error);
}

typedef struct mp4_format {
  const char *dtype;
  const char *cast_capability;
  const char *cast_op;
  const char *unscale_op;
  float max_scale;
  float finite_narrow_limit;
  float desired_raw_narrow_fault;
  float desired_raw_f32_overflow;
  float atol;
  float rtol;
} mp4_format;

static const mp4_format mp4_formats[] = {
    {"f16", "kernel.cast-f16", "cast.f32-to-f16", "grad.unscale-f16-to-f32",
     2048.0f, 65504.0f, 34.0f, 3.6e35f, 2e-5f, 0.005f},
    {"bf16", "kernel.cast-bf16", "cast.f32-to-bf16", "grad.unscale-bf16-to-f32",
     0x1p127f, 0x1.ffp127f, 0x1.ff8p0f, 4.5f, 1e-4f, 0.02f},
};

typedef struct policy_spec {
  const char *name;
  et_ac4_policy policy;
  uint32_t k;
  size_t expected_peak_bytes;
  size_t expected_staging_bytes;
  size_t expected_workspace_bytes;
  uint32_t expected_replays;
} policy_spec;

static const policy_spec policy_specs[POLICY_SCHEDULES] = {
    {"none", ET_AC4_POLICY_NONE, 0, 8832u, 6400u, 15232u, 0u},
    {"every-layer", ET_AC4_POLICY_EVERY_LAYER, 0, 3648u, 6400u, 10048u, 4u},
    {"sqrt-segments", ET_AC4_POLICY_SQRT_SEGMENTS, 0, 3456u, 6400u, 9856u, 6u},
    {"every-k(k=2)", ET_AC4_POLICY_EVERY_K, 2, 3456u, 6400u, 9856u, 6u},
    {"every-k(k=4)", ET_AC4_POLICY_EVERY_K, 4, 3264u, 6400u, 9664u, 10u},
    {"every-k-replay-gradients(k=4)", ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS, 4,
     3264u, 1600u, 4864u, 20u},
};

typedef struct param_span {
  uint64_t dims[2];
  size_t rank;
  size_t words;
  size_t offset;
} param_span;

typedef struct mp4_grad_buffers {
  float scaled[WEIGHT_WORDS];
  uint16_t narrow[WEIGHT_WORDS];
  float unscaled[WEIGHT_WORDS];
  uint8_t status;
  et_mp4_loss_scaler_status scaler_status;
} mp4_grad_buffers;

typedef struct policy_model {
  fixture data;
  run trial;
  et_f32_parameter *parameters[TENSORS];
  et_o2_optimizer *optimizer;
  et_mp4_loss_scaler_v1 scaler;
} policy_model;

typedef struct full_state {
  uint32_t values[WEIGHT_WORDS];
  uint32_t first[WEIGHT_WORDS];
  uint32_t second[WEIGHT_WORDS];
  uint32_t options[TENSORS][OPTION_COUNT];
  uint64_t completed;
  uint32_t schedule_factor;
  et_mp4_loss_scaler_v1 scaler;
  uint8_t scaler_record[ET_MP4_LOSS_SCALER_RECORD_V1_BYTES];
} full_state;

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
                           : strcmp(dtype, "bool") == 0 ? 1u : sizeof(uint16_t);
  return (et_kernel_tensor_view_v1){
      .struct_size = sizeof(et_kernel_tensor_view_v1),
      .data = data,
      .byte_length = rank == 0 ? width : TILE * width,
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
                                  size_t input_count,
                                  const et_kernel_tensor_view_v1 *inputs,
                                  size_t output_count,
                                  et_kernel_tensor_view_v1 *outputs) {
  return (et_kernel_call_v1){
      .struct_size = sizeof(et_kernel_call_v1),
      .capability = capability,
      .request = request,
      .input_count = input_count,
      .input_stride = sizeof(*inputs),
      .input_bytes = input_count * sizeof(*inputs),
      .inputs = inputs,
      .output_count = output_count,
      .output_stride = sizeof(*outputs),
      .output_bytes = output_count * sizeof(*outputs),
      .outputs = outputs,
  };
}

static int mp4_cast_tile(const et_kernel_runtime *mp4, const mp4_format *fmt,
                         float *scaled, uint16_t *narrow) {
  const et_kernel_request_v1 request = {sizeof(request), fmt->cast_op, "f32",
                                        "cpu",           1u,           tile_shape,
                                        1u,              {0}};
  const et_kernel_tensor_view_v1 in = mp4_view(scaled, "f32", 1u, tile_shape);
  et_kernel_tensor_view_v1 out = mp4_view(narrow, fmt->dtype, 1u, tile_shape);
  CHECK(in.byte_length == 2u * out.byte_length);
  const et_kernel_call_v1 call =
      mp4_call(fmt->cast_capability, &request, 1u, &in, 1u, &out);
  et_kernel_error error;
  const int status = et_kernel_runtime_dispatch(mp4, &call, &error);
  if (status != 0)
    CHECK(error.code == ET_KERNEL_CODE_PROVIDER_REJECTED);
  return status;
}

static uint8_t mp4_unscale_tile(const et_kernel_runtime *mp4,
                                const mp4_format *fmt, uint16_t *narrow,
                                float inverse_scale, float *unscaled) {
  const et_kernel_request_v1 request = {
      sizeof(request), fmt->unscale_op, "f32", "cpu", 1u, tile_shape, 1u, {0}};
  const et_kernel_tensor_view_v1 in[] = {
      mp4_view(narrow, fmt->dtype, 1u, tile_shape),
      mp4_view(&inverse_scale, "f32", 0u, NULL),
  };
  uint8_t overflow = UINT8_MAX;
  et_kernel_tensor_view_v1 out[] = {
      mp4_view(unscaled, "f32", 1u, tile_shape),
      mp4_view(&overflow, "bool", 0u, NULL),
  };
  CHECK(out[0].byte_length == 2u * in[0].byte_length);
  const et_kernel_call_v1 call =
      mp4_call("kernel.grad-unscale", &request, 2u, in, 2u, out);
  et_kernel_error error;
  CHECK(et_kernel_runtime_dispatch(mp4, &call, &error) == 0);
  CHECK(overflow <= 1u);
  return overflow;
}

static uint8_t mp4_store_and_unscale(const et_kernel_runtime *mp4,
                                     const mp4_format *fmt, float scale,
                                     const float *raw, mp4_grad_buffers *out) {
  memset(out, 0, sizeof(*out));
  double activity = 0.0;
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    CHECK(isfinite(raw[i]));
    activity += fabs((double)raw[i]);
  }
  CHECK(activity > 1e-4);
  const float inverse = 1.0f / scale;
  CHECK(isfinite(inverse) && inverse > 0.0f);
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    const float scaled = raw[i] * scale;
    out->scaled[i] = scaled;
    if (!isfinite(scaled))
      return GRAD_F32_SCALE_OVERFLOW;
  }
  for (size_t offset = 0; offset < WEIGHT_WORDS; offset += TILE) {
    if (mp4_cast_tile(mp4, fmt, &out->scaled[offset], &out->narrow[offset]) !=
        0)
      return GRAD_NARROW_REJECT;
    if (mp4_unscale_tile(mp4, fmt, &out->narrow[offset], inverse,
                         &out->unscaled[offset]) != 0)
      return GRAD_UNSCALE_OVERFLOW;
  }
  return GRAD_CLEAN;
}

static void describe_spans(const fixture *data, param_span spans[TENSORS]) {
  static const uint64_t dims[][2] = {
      {WIDTH, 0},     {WIDTH, WIDTH}, {KV_WIDTH, WIDTH},
      {KV_WIDTH, WIDTH}, {WIDTH, WIDTH}, {WIDTH, 0},
      {WIDTH, WIDTH}, {WIDTH, WIDTH}, {WIDTH, WIDTH},
  };
  size_t offset = 0;
  for (size_t i = 0; i < TENSORS; ++i) {
    const uint64_t *shape = dims[i % COUNT(dims)];
    const size_t rank = shape[1] ? 2u : 1u;
    const size_t words = (size_t)(shape[0] * (rank == 2 ? shape[1] : 1u));
    CHECK(words % TILE == 0);
    spans[i] = (param_span){{shape[0], shape[1]}, rank, words, offset};
    offset += words;
    if ((i + 1u) % COUNT(dims) == 0)
      CHECK(offset == ((i + 1u) / COUNT(dims)) * data->per_layer);
  }
  CHECK(offset == data->p && offset == WEIGHT_WORDS);
}

static et_f32_tensor *tensor_from_floats(const param_span *entry,
                                         const float *data) {
  et_f32_tensor *tensor = NULL;
  uint32_t bits[WIDTH * WIDTH];
  memcpy(bits, data + entry->offset, entry->words * sizeof(*bits));
  CHECK(et_f32_tensor_create_v1(entry->rank, entry->dims, &tensor, NULL) == 0);
  CHECK(et_f32_tensor_copy_bits_from_v1(tensor, bits, entry->words, NULL) == 0);
  return tensor;
}

static void allocate_model_parameters(policy_model *live,
                                      const param_span spans[TENSORS]) {
  for (size_t i = 0; i < TENSORS; ++i) {
    et_f32_tensor *value = tensor_from_floats(&spans[i], live->data.parameters);
    CHECK(et_f32_parameter_create_v1(value, &live->parameters[i], NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&value, NULL) == 0);
    CHECK(et_f32_parameter_bind_identity_v1(live->parameters[i],
                                            live->parameters[i], NULL) == 0);
  }
}

static void enroll_model_optimizer(policy_model *live) {
  et_o2_optimizer_builder *builder = NULL;
  /* Linear warmup (3) + decay to 0.25 over ACCEPTED_UPDATES (6) updates so
   * schedule_factor changes across steps and is verified byte-for-byte. */
  CHECK(et_o2_optimizer_builder_create_v1(
            TENSORS, ET_O2_CLIP_NONE, 0u, ET_O2_SCHEDULE_LINEAR, 3u,
            ACCEPTED_UPDATES, 0x3e800000u, &builder, NULL) == 0);
  for (size_t i = 0; i < TENSORS; ++i) {
    const uint32_t lr = 0x3c800000u + (uint32_t)(i % 9u) * 0x2000u;
    CHECK(et_o2_optimizer_builder_set_v1(
              builder, i, live->parameters[i], live->parameters[i], lr,
              0x3f600000u, 0x3f780000u, 0x35800000u, 0x3c800000u, NULL) == 0);
  }
  CHECK(et_o2_optimizer_builder_finish_v1(&builder, &live->optimizer, NULL) ==
        0);
}

static void check_model_grad_count(const policy_model *live, uint64_t count) {
  for (size_t i = 0; i < TENSORS; ++i) {
    et_f32_gradient_metadata_v1 meta = {.struct_size = sizeof(meta)};
    CHECK(et_f32_parameter_gradient_metadata_v1(live->parameters[i], &meta,
                                                NULL) == 0);
    CHECK(meta.contribution_count == count);
    CHECK(meta.normalization_weight_bits == (count ? 0x3f800000u : 0u));
  }
}

static void apply_o2_gradients(const policy_model *live,
                               const param_span spans[TENSORS],
                               const float *unscaled_grad) {
  et_f32_tensor *numerators[TENSORS];
  et_f32_gradient_contribution_v1 rows[TENSORS];
  for (size_t i = 0; i < TENSORS; ++i) {
    numerators[i] = tensor_from_floats(&spans[i], unscaled_grad);
    rows[i] = (et_f32_gradient_contribution_v1){
        .struct_size = sizeof(rows[i]),
        .destination = live->parameters[i],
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
  check_model_grad_count(live, 1u);
  CHECK(et_o2_optimizer_step_v1(live->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_zero_grad_v1(live->optimizer, NULL) == 0);
  check_model_grad_count(live, 0u);
}

static void copy_parameter_bits(const policy_model *live,
                                const param_span spans[TENSORS],
                                uint32_t bits[WEIGHT_WORDS]) {
  for (size_t i = 0; i < TENSORS; ++i) {
    const et_f32_tensor *value = NULL;
    CHECK(et_f32_parameter_value_tensor_v1(live->parameters[i], &value, NULL) ==
          0);
    CHECK(et_f32_tensor_copy_bits_to_v1(value, bits + spans[i].offset,
                                        spans[i].words, NULL) == 0);
  }
}

static void capture_full_state(const policy_model *live,
                               const param_span spans[TENSORS],
                               full_state *saved, int require_nonzero_moments) {
  memset(saved, 0, sizeof(*saved));
  copy_parameter_bits(live, spans, saved->values);
  et_o2_optimizer_state *state = NULL;
  size_t count = 0;
  CHECK(et_o2_optimizer_state_snapshot_v1(live->optimizer, &state, NULL) == 0);
  CHECK(et_o2_optimizer_state_completed_updates_v1(state, &saved->completed,
                                                   NULL) == 0);
  CHECK(et_o2_optimizer_schedule_factor_bits_v1(
            live->optimizer, &saved->schedule_factor, NULL) == 0);
  CHECK(et_o2_optimizer_state_entry_count_v1(state, &count, NULL) == 0 &&
        count == TENSORS);
  for (size_t i = 0; i < TENSORS; ++i) {
    const param_span *entry = &spans[i];
    uint32_t *first = saved->first + entry->offset;
    uint32_t *second = saved->second + entry->offset;
    CHECK(et_o2_optimizer_state_copy_moment_bits_v1(
              state, i, ET_O2_MOMENT_EXP_AVG, first, entry->words, NULL) == 0);
    CHECK(et_o2_optimizer_state_copy_moment_bits_v1(
              state, i, ET_O2_MOMENT_EXP_AVG_SQ, second, entry->words, NULL) ==
          0);
    for (uint32_t opt = 0; opt < OPTION_COUNT; ++opt)
      CHECK(et_o2_optimizer_state_option_bits_v1(
                state, i, opt, &saved->options[i][opt], NULL) == 0);
    uint32_t used_first = 0, used_second = 0;
    for (size_t j = 0; j < entry->words; ++j) {
      CHECK((first[j] & 0x7f800000u) != 0x7f800000u);
      CHECK((second[j] & 0xff800000u) < 0x7f800000u);
      used_first |= first[j] & 0x7fffffffu;
      used_second |= second[j];
    }
    if (require_nonzero_moments)
      CHECK(used_first != 0u && used_second != 0u);
  }
  CHECK(et_o2_optimizer_state_release_v1(state, NULL) == 0);
  saved->scaler = live->scaler;
  CHECK(et_mp4_loss_scaler_encode_v1(&live->scaler, saved->scaler_record,
                                     sizeof(saved->scaler_record)) ==
        ET_MP4_LOSS_SCALER_RECORD_OK);
}

static void check_same_full_state(const full_state *a, const full_state *b) {
  CHECK(memcmp(a->values, b->values, sizeof(a->values)) == 0);
  CHECK(memcmp(a->first, b->first, sizeof(a->first)) == 0);
  CHECK(memcmp(a->second, b->second, sizeof(a->second)) == 0);
  CHECK(memcmp(a->options, b->options, sizeof(a->options)) == 0);
  CHECK(a->completed == b->completed);
  CHECK(a->schedule_factor == b->schedule_factor);
  CHECK(memcmp(&a->scaler, &b->scaler, sizeof(a->scaler)) == 0);
  CHECK(memcmp(a->scaler_record, b->scaler_record, sizeof(a->scaler_record)) ==
        0);
}

static void check_same_o2_state(const full_state *a, const full_state *b) {
  CHECK(memcmp(a->values, b->values, sizeof(a->values)) == 0);
  CHECK(memcmp(a->first, b->first, sizeof(a->first)) == 0);
  CHECK(memcmp(a->second, b->second, sizeof(a->second)) == 0);
  CHECK(memcmp(a->options, b->options, sizeof(a->options)) == 0);
  CHECK(a->completed == b->completed);
  CHECK(a->schedule_factor == b->schedule_factor);
}

static et_mp4_loss_scaler_v1 init_scaler(const mp4_format *fmt) {
  et_mp4_loss_scaler_v1 scaler;
  CHECK(et_mp4_loss_scaler_init(&scaler, fmt->max_scale * 0.5f, 2.0f, 0.5f, 2u,
                                1.0f, fmt->max_scale) ==
        ET_MP4_LOSS_SCALER_STEP_ACCEPTED);
  return scaler;
}

static float ac4_max_gradient(const et_ac4_shape_v1 shape, const fixture *base,
                              const float *target, uint64_t step_index) {
  fixture probe = *base;
  memcpy(probe.target, target, ELEMENTS * sizeof(float));
  run r = {0};
  et_ac4_config_v1 cfg =
      config_for(shape, ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS, 0.2f, LAYERS);
  cfg.step = step_index;
  init_run(&r, cfg, &probe);
  const et_ac4_status status = et_ac4_run_v1(&r.config, &r.io, &r.result);
  float peak = -1.0f;
  if (status == ET_AC4_OK && isfinite(r.result.loss)) {
    peak = 0.0f;
    for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
      CHECK(isfinite(r.grad[i]));
      peak = fmaxf(peak, fabsf(r.grad[i]));
    }
  } else {
    CHECK(status == ET_AC4_NUMERIC_ERROR);
  }
  close_run(&r);
  return peak;
}

static void calibrate_target_for_raw_peak(const et_ac4_shape_v1 shape,
                                          const fixture *base,
                                          uint64_t step_index,
                                          float desired_raw_peak,
                                          float out_target[ELEMENTS]) {
  float low = 0.0f, high = 1.0f;
  const float base_peak =
      ac4_max_gradient(shape, base, base->target, step_index);
  CHECK(base_peak > 0.0f && base_peak < desired_raw_peak);
  for (unsigned expansion = 0; expansion < 126u; ++expansion) {
    for (size_t i = 0; i < ELEMENTS; ++i)
      out_target[i] = base->target[i] + high;
    const float peak = ac4_max_gradient(shape, base, out_target, step_index);
    if (peak < 0.0f || peak >= desired_raw_peak)
      break;
    low = high;
    high *= 2.0f;
    CHECK(isfinite(high));
  }
  for (unsigned iter = 0; iter < 48u; ++iter) {
    const float mid = low + (high - low) * 0.5f;
    if (mid == low || mid == high)
      break;
    for (size_t i = 0; i < ELEMENTS; ++i)
      out_target[i] = base->target[i] + mid;
    const float peak = ac4_max_gradient(shape, base, out_target, step_index);
    if (peak >= 0.0f && peak < desired_raw_peak)
      low = mid;
    else
      high = mid;
  }
  for (size_t i = 0; i < ELEMENTS; ++i)
    out_target[i] = base->target[i] + high;
  const float final_peak =
      ac4_max_gradient(shape, base, out_target, step_index);
  CHECK(final_peak >= desired_raw_peak && isfinite(final_peak));
}

static float peak_scaled_value(const float *raw, float scale,
                               int *any_nonfinite) {
  float peak = 0.0f;
  *any_nonfinite = 0;
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    CHECK(isfinite(raw[i]));
    const float scaled = raw[i] * scale;
    if (!isfinite(scaled))
      *any_nonfinite = 1;
    else
      peak = fmaxf(peak, fabsf(scaled));
  }
  return peak;
}

static void check_mp4_unscale_close(const float *unscaled, const float *raw,
                                    const mp4_format *fmt) {
  for (size_t i = 0; i < WEIGHT_WORDS; ++i) {
    const double diff = fabs((double)unscaled[i] - (double)raw[i]);
    const double limit = (double)fmt->atol + (double)fmt->rtol * fabs(raw[i]);
    if (diff > limit)
      fprintf(stderr, "MP4 unscale parity %s i=%zu raw=%.9g unscaled=%.9g\n",
              fmt->dtype, i, raw[i], unscaled[i]);
    CHECK(diff <= limit);
  }
}

static void verify_central_differences_and_mp4(const et_kernel_runtime *mp4,
                                               const et_ac4_shape_v1 shape,
                                               const mp4_format *fmt) {
  fixture data;
  fill_fixture(&data, shape);
  et_ac4_config_v1 cfg =
      config_for(shape, ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS, 0.2f, LAYERS);
  cfg.step = 0u;
  run replay = {0};
  init_run(&replay, cfg, &data);
  execute(&replay);
  check_stats(&replay);
  CHECK(replay.result.memory.rematerialized_layers == 20u);

  et_ac4_config_v1 fwd_cfg = cfg;
  fwd_cfg.mode = ET_AC4_FORWARD_ONLY;
  run numeric = {0};
  init_run(&numeric, fwd_cfg, &data);
  execute(&numeric);
  check_forward_parity(&replay, &numeric);

  double max_abs_err = 0.0;
  size_t checked = 0;
  for (size_t i = 0; i < data.p + data.x; ++i) {
    float *slot = i < data.p ? &data.parameters[i] : &data.input[i - data.p];
    const float orig = *slot;
    const float hi = orig + 0x1p-9f;
    const float lo = orig - 0x1p-9f;
    *slot = hi;
    execute(&numeric);
    const double plus = numeric.result.loss;
    *slot = lo;
    execute(&numeric);
    const double minus = numeric.result.loss;
    *slot = orig;
    const double estimate = (plus - minus) / ((double)hi - (double)lo);
    const double analytic =
        i < data.p ? (double)replay.grad[i] : (double)replay.dx[i - data.p];
    const double err = fabs(estimate - analytic);
    if (err > max_abs_err)
      max_abs_err = err;
    if (err > 7e-6 + 0.003 * fabs(analytic))
      fprintf(stderr,
              "central-diff %s i=%zu analytic=%.9g numeric=%.9g err=%.9g\n",
              fmt->dtype, i, analytic, estimate, err);
    CHECK(err <= 7e-6 + 0.003 * fabs(analytic));
    ++checked;
  }
  CHECK(checked == WEIGHT_WORDS + ELEMENTS);

  mp4_grad_buffers grads;
  const float scale = fmt->max_scale * 0.5f;
  CHECK(mp4_store_and_unscale(mp4, fmt, scale, replay.grad, &grads) ==
        GRAD_CLEAN);
  check_mp4_unscale_close(grads.unscaled, replay.grad, fmt);

  close_run(&numeric);
  close_run(&replay);
  printf("AC4/MP4 %s central differences PASS: %zu replay derivatives "
         "(max_abs_err=%.9g) + MP4 unscale parity\n",
         fmt->dtype, checked, max_abs_err);
}

static void verify_pre_enrollment_cap_rejection(policy_model *live,
                                                const param_span spans[TENSORS]) {
  uint32_t values[WEIGHT_WORDS];
  et_o2_test_live_counts_v1 before_counts = {.struct_size =
                                                 sizeof(before_counts)};
  et_o2_test_live_counts_v1 after_counts = {.struct_size =
                                                sizeof(after_counts)};
  const fixture original_fixture = live->data;
  const et_mp4_loss_scaler_v1 original_scaler = live->scaler;
  const size_t saved_cap = live->trial.config.activation_limit_bytes;
  const unsigned before_plans = wrapped_plan_calls;
  const unsigned before_steps = wrapped_step_calls;

  et_o2_test_live_counts_snapshot_v1(&before_counts);
  memset(live->trial.output, 0xa1, sizeof(live->trial.output));
  memset(live->trial.dx, 0xa1, sizeof(live->trial.dx));
  memset(live->trial.grad, 0xa1, sizeof(live->trial.grad));
  memset(&live->trial.result, 0xa1, sizeof(live->trial.result));
  memset(live->trial.workspace, 0xa1, live->trial.plan.workspace_bytes);

  live->trial.config.activation_limit_bytes = saved_cap - 1u;
  CHECK(et_ac4_run_v1(&live->trial.config, &live->trial.io,
                      &live->trial.result) == ET_AC4_ACTIVATION_LIMIT);
  live->trial.config.activation_limit_bytes = saved_cap;

  const void *buffers[] = {live->trial.output, live->trial.dx, live->trial.grad,
                           &live->trial.result, live->trial.workspace};
  const size_t sizes[] = {sizeof(live->trial.output), sizeof(live->trial.dx),
                          sizeof(live->trial.grad), sizeof(live->trial.result),
                          live->trial.plan.workspace_bytes};
  for (size_t b = 0; b < COUNT(buffers); ++b)
    for (size_t i = 0; i < sizes[b]; ++i)
      CHECK(((const unsigned char *)buffers[b])[i] == 0xa1);

  et_o2_test_live_counts_snapshot_v1(&after_counts);
  CHECK(live->optimizer == NULL);
  CHECK(memcmp(&before_counts, &after_counts, sizeof(before_counts)) == 0);
  CHECK(memcmp(&original_fixture, &live->data, sizeof(original_fixture)) == 0);
  CHECK(memcmp(&original_scaler, &live->scaler, sizeof(original_scaler)) == 0);
  CHECK(wrapped_plan_calls == before_plans &&
        wrapped_step_calls == before_steps);
  copy_parameter_bits(live, spans, values);
  CHECK(memcmp(values, original_fixture.parameters, sizeof(values)) == 0);
  check_model_grad_count(live, 0u);
}

static void verify_mid_training_rollbacks(policy_model models[POLICY_SCHEDULES],
                                          const param_span spans[TENSORS],
                                          uint64_t step_index) {
  float huge_target[ELEMENTS];
  for (size_t i = 0; i < ELEMENTS; ++i)
    huge_target[i] = FLT_MAX;

  for (size_t p = 0; p < POLICY_SCHEDULES; ++p) {
    policy_model *m = &models[p];
    full_state before, after;
    capture_full_state(m, spans, &before, 1);
    const unsigned before_plans = wrapped_plan_calls;
    const unsigned before_steps = wrapped_step_calls;

    /* 1. Activation cap - 1 mid-training rejection. */
    const size_t cap = m->trial.config.activation_limit_bytes;
    memset(m->trial.output, 0xb1, sizeof(m->trial.output));
    memset(m->trial.dx, 0xb2, sizeof(m->trial.dx));
    memset(m->trial.grad, 0xb3, sizeof(m->trial.grad));
    memset(&m->trial.result, 0xb4, sizeof(m->trial.result));
    memset(m->trial.workspace, 0xb5, m->trial.plan.workspace_bytes);
    m->trial.config.step = step_index;
    m->trial.config.activation_limit_bytes = cap - 1u;
    CHECK(et_ac4_run_v1(&m->trial.config, &m->trial.io, &m->trial.result) ==
          ET_AC4_ACTIVATION_LIMIT);
    m->trial.config.activation_limit_bytes = cap;
    for (size_t i = 0; i < m->trial.plan.workspace_bytes; ++i)
      CHECK(((const unsigned char *)m->trial.workspace)[i] == 0xb5);

    /* 2. Workspace - 1 mid-training rejection. */
    const size_t ws = m->trial.io.workspace_bytes;
    m->trial.io.workspace_bytes = ws - 1u;
    CHECK(et_ac4_run_v1(&m->trial.config, &m->trial.io, &m->trial.result) ==
          ET_AC4_WORKSPACE_TOO_SMALL);
    m->trial.io.workspace_bytes = ws;
    for (size_t i = 0; i < m->trial.plan.workspace_bytes; ++i)
      CHECK(((const unsigned char *)m->trial.workspace)[i] == 0xb5);

    /* 3. Live-weights late backward numeric failure (forward succeeds with
     * layer-0 gamma1 amplified to 100 and target=FLT_MAX; backward traverses
     * layers 3..1 and overflows at layer 0 before publication, dirtying
     * scratch workspace while leaving outputs, O2 state, and MP4 scaler
     * byte-for-byte untouched). */
    fixture fwd_data = m->data;
    fwd_data.parameters[0] = 100.0f;
    memcpy(fwd_data.target, huge_target, sizeof(huge_target));
    et_ac4_config_v1 fwd_cfg = m->trial.config;
    fwd_cfg.mode = ET_AC4_FORWARD_ONLY;
    run fwd_check = {0};
    init_run(&fwd_check, fwd_cfg, &fwd_data);
    CHECK(et_ac4_run_v1(&fwd_check.config, &fwd_check.io, &fwd_check.result) ==
          ET_AC4_OK);
    close_run(&fwd_check);

    bind_inputs(&m->trial, &fwd_data);
    CHECK(et_ac4_run_v1(&m->trial.config, &m->trial.io, &m->trial.result) ==
          ET_AC4_NUMERIC_ERROR);
    bind_inputs(&m->trial, &m->data);

    for (size_t i = 0; i < sizeof(m->trial.output); ++i)
      CHECK(((const unsigned char *)m->trial.output)[i] == 0xb1);
    for (size_t i = 0; i < sizeof(m->trial.dx); ++i)
      CHECK(((const unsigned char *)m->trial.dx)[i] == 0xb2);
    for (size_t i = 0; i < sizeof(m->trial.grad); ++i)
      CHECK(((const unsigned char *)m->trial.grad)[i] == 0xb3);
    for (size_t i = 0; i < sizeof(m->trial.result); ++i)
      CHECK(((const unsigned char *)&m->trial.result)[i] == 0xb4);
    size_t dirtied = 0;
    for (size_t i = 0; i < m->trial.plan.workspace_bytes; ++i)
      dirtied += ((const unsigned char *)m->trial.workspace)[i] != 0xb5;
    CHECK(dirtied > 0u);

    capture_full_state(m, spans, &after, 1);
    check_same_full_state(&before, &after);
    check_model_grad_count(m, 0u);
    CHECK(wrapped_plan_calls == before_plans &&
          wrapped_step_calls == before_steps);
  }
}

static void verify_late_layer0_replay_rollback(const et_kernel_runtime *mp4,
                                               const et_ac4_shape_v1 shape,
                                               const param_span spans[TENSORS],
                                               const mp4_format *fmt) {
  /* Construct a 4-layer stack where forward succeeds completely, backward on
   * layers 3, 2, 1 succeeds, and ONLY layer 0 (the final layer visited in
   * reverse during EVERY_K_REPLAY_GRADIENTS validation pass) overflows in
   * backward: first via Wdown=FLT_MAX (MOD5 backward overflow) and then via
   * Wv=128 + target=FLT_MAX (dWo weight-gradient overflow). Verify live O2
   * state and MP4 scaler are byte-for-byte untouched, followed by clean retry. */
  policy_model live = {0};
  fill_fixture(&live.data, shape);
  live.scaler = init_scaler(fmt);
  allocate_model_parameters(&live, spans);
  enroll_model_optimizer(&live);
  init_run(&live.trial,
           config_for(shape, ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS, 0.0f,
                      LAYERS),
           &live.data);
  live.trial.config.activation_limit_bytes =
      live.trial.plan.activation_peak_bytes;

  /* Perform one normal step so O2 moments and completed_updates are live. */
  CHECK(et_ac4_run_v1(&live.trial.config, &live.trial.io, &live.trial.result) ==
        ET_AC4_OK);
  mp4_grad_buffers grads;
  CHECK(mp4_store_and_unscale(mp4, fmt, live.scaler.scale, live.trial.grad,
                              &grads) == GRAD_CLEAN);
  CHECK(et_mp4_loss_scaler_update(&live.scaler, 0u) ==
        ET_MP4_LOSS_SCALER_STEP_ACCEPTED);
  apply_o2_gradients(&live, spans, grads.unscaled);
  uint32_t updated_bits[WEIGHT_WORDS];
  copy_parameter_bits(&live, spans, updated_bits);
  memcpy(live.data.parameters, updated_bits, sizeof(updated_bits));

  full_state before, after;
  capture_full_state(&live, spans, &before, 1);

  fixture fault_fixture = live.data;
  for (size_t i = 0; i < ELEMENTS; ++i) {
    fault_fixture.input[i] = 1.0f;
    fault_fixture.target[i] = -2.0f * (float)ELEMENTS;
  }
  memset(fault_fixture.parameters, 0, WEIGHT_WORDS * sizeof(float));
  for (uint32_t l = 0; l < LAYERS; ++l)
    for (size_t d = 0; d < WIDTH; ++d)
      fault_fixture.parameters[l * PER_LAYER + d] = 1.0f;

  const size_t wdown = PER_LAYER - WIDTH * WIDTH;
  const size_t wv = WIDTH + WIDTH * WIDTH + KV_WIDTH * WIDTH;

  for (int mode = 0; mode < 2; ++mode) {
    if (mode == 0) {
      fault_fixture.parameters[wdown] = FLT_MAX;
    } else {
      fault_fixture.parameters[wdown] = 0.0f;
      fault_fixture.parameters[wv] = 128.0f;
      for (size_t i = 0; i < ELEMENTS; ++i)
        fault_fixture.target[i] = FLT_MAX;
    }
    et_ac4_config_v1 fwd_cfg = live.trial.config;
    fwd_cfg.mode = ET_AC4_FORWARD_ONLY;
    run fwd = {0};
    init_run(&fwd, fwd_cfg, &fault_fixture);
    CHECK(et_ac4_run_v1(&fwd.config, &fwd.io, &fwd.result) == ET_AC4_OK);
    close_run(&fwd);

    const unsigned before_plans = wrapped_plan_calls;
    const unsigned before_steps = wrapped_step_calls;
    bind_inputs(&live.trial, &fault_fixture);
    memset(live.trial.output, 0xc1, sizeof(live.trial.output));
    memset(live.trial.dx, 0xc2, sizeof(live.trial.dx));
    memset(live.trial.grad, 0xc3, sizeof(live.trial.grad));
    memset(&live.trial.result, 0xc4, sizeof(live.trial.result));
    memset(live.trial.workspace, 0xc5, live.trial.plan.workspace_bytes);

    CHECK(et_ac4_run_v1(&live.trial.config, &live.trial.io,
                        &live.trial.result) == ET_AC4_NUMERIC_ERROR);

    for (size_t i = 0; i < sizeof(live.trial.output); ++i)
      CHECK(((const unsigned char *)live.trial.output)[i] == 0xc1);
    for (size_t i = 0; i < sizeof(live.trial.dx); ++i)
      CHECK(((const unsigned char *)live.trial.dx)[i] == 0xc2);
    for (size_t i = 0; i < sizeof(live.trial.grad); ++i)
      CHECK(((const unsigned char *)live.trial.grad)[i] == 0xc3);
    for (size_t i = 0; i < sizeof(live.trial.result); ++i)
      CHECK(((const unsigned char *)&live.trial.result)[i] == 0xc4);
    size_t dirtied = 0;
    for (size_t i = 0; i < live.trial.plan.workspace_bytes; ++i)
      dirtied += ((const unsigned char *)live.trial.workspace)[i] != 0xc5;
    CHECK(dirtied > 0u);

    capture_full_state(&live, spans, &after, 1);
    check_same_full_state(&before, &after);
    check_model_grad_count(&live, 0u);
    CHECK(wrapped_plan_calls == before_plans &&
          wrapped_step_calls == before_steps);
  }

  /* Also verify MP4 unscale overflow flag path (overflow == 1 -> zeroed output,
   * scaler backoff, zero O2 step, byte-exact O2 state). */
  uint16_t finite_narrow[TILE];
  float scaled_probe[TILE] = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, -8.0f};
  float unscaled_probe[TILE];
  memset(unscaled_probe, 0xdd, sizeof(unscaled_probe));
  CHECK(mp4_cast_tile(mp4, fmt, scaled_probe, finite_narrow) == 0);
  const uint8_t unscale_ovf =
      mp4_unscale_tile(mp4, fmt, finite_narrow, 0x1p127f, unscaled_probe);
  CHECK(unscale_ovf == 1u);
  for (size_t i = 0; i < TILE; ++i) {
    uint32_t bits;
    memcpy(&bits, &unscaled_probe[i], sizeof(bits));
    CHECK(bits == 0u);
  }
  const float scale_before_ovf = live.scaler.scale;
  const unsigned plans_before_ovf = wrapped_plan_calls;
  const unsigned steps_before_ovf = wrapped_step_calls;
  CHECK(et_mp4_loss_scaler_update(&live.scaler, unscale_ovf) ==
        ET_MP4_LOSS_SCALER_OVERFLOW_BACKOFF);
  CHECK(live.scaler.scale == scale_before_ovf * 0.5f &&
        live.scaler.clean_steps == 0u);
  CHECK(wrapped_plan_calls == plans_before_ovf &&
        wrapped_step_calls == steps_before_ovf);
  capture_full_state(&live, spans, &after, 1);
  check_same_o2_state(&before, &after);

  /* Clean retry with restored live weights and target must succeed and advance
   * O2 completed_updates from 1 to 2. */
  bind_inputs(&live.trial, &live.data);
  live.trial.config.step = 1u;
  CHECK(et_ac4_run_v1(&live.trial.config, &live.trial.io, &live.trial.result) ==
        ET_AC4_OK);
  CHECK(mp4_store_and_unscale(mp4, fmt, live.scaler.scale, live.trial.grad,
                              &grads) == GRAD_CLEAN);
  CHECK(et_mp4_loss_scaler_update(&live.scaler, 0u) ==
        ET_MP4_LOSS_SCALER_STEP_ACCEPTED);
  apply_o2_gradients(&live, spans, grads.unscaled);
  capture_full_state(&live, spans, &after, 1);
  CHECK(after.completed == before.completed + 1u);
  CHECK(memcmp(after.values, before.values, sizeof(after.values)) != 0);
  close_run(&live.trial);
}

static void write_bytes(FILE *trace, const void *data, size_t bytes) {
  CHECK(fwrite(data, 1u, bytes, trace) == bytes);
}

static void write_trace_step(FILE *trace, const run *trial,
                             const mp4_grad_buffers *grads,
                             const full_state *state) {
  write_bytes(trace, &trial->result.loss, sizeof(trial->result.loss));
  write_bytes(trace, trial->output, ELEMENTS * sizeof(float));
  write_bytes(trace, trial->dx, ELEMENTS * sizeof(float));
  write_bytes(trace, trial->grad, WEIGHT_WORDS * sizeof(float));
  write_bytes(trace, &grads->status, sizeof(grads->status));
  write_bytes(trace, &grads->scaler_status, sizeof(grads->scaler_status));
  write_bytes(trace, grads->scaled, sizeof(grads->scaled));
  write_bytes(trace, grads->narrow, sizeof(grads->narrow));
  write_bytes(trace, grads->unscaled, sizeof(grads->unscaled));
  write_bytes(trace, &state->completed, sizeof(state->completed));
  write_bytes(trace, &state->schedule_factor, sizeof(state->schedule_factor));
  write_bytes(trace, state->values, sizeof(state->values));
  write_bytes(trace, state->first, sizeof(state->first));
  write_bytes(trace, state->second, sizeof(state->second));
  write_bytes(trace, state->options, sizeof(state->options));
  write_bytes(trace, state->scaler_record, sizeof(state->scaler_record));
}

static double evaluate_loss(const et_ac4_shape_v1 shape, const fixture *data) {
  et_ac4_config_v1 cfg = config_for(shape, ET_AC4_POLICY_NONE, 0.0f, 0u);
  cfg.mode = ET_AC4_FORWARD_ONLY;
  run eval = {0};
  init_run(&eval, cfg, data);
  execute(&eval);
  const double loss = eval.result.loss;
  CHECK(isfinite(loss));
  close_run(&eval);
  return loss;
}

static void run_format_suite(const et_kernel_runtime *mp4,
                             const mp4_format *fmt, FILE *trace) {
  et_ac4_shape_v1 shape = shapes[2];
  shape.layers = LAYERS;
  CHECK(shape.batch == 2u && shape.tokens == 3u && shape.query_heads == 4u &&
        shape.kv_heads == 2u && shape.head_dim == 2u);

  /* 1. Central finite-difference verification on AC4 replay gradients + MP4. */
  verify_central_differences_and_mp4(mp4, shape, fmt);

  /* 2. Set up all 6 policy trajectories (covering all 5 AC4 policies + k=2/k=4)
   * with independent fixtures, I2 parameters, O2 optimizers, workspaces, and
   * MP4 loss scalers. */
  fixture initial_fixture;
  fill_fixture(&initial_fixture, shape);
  param_span spans[TENSORS];
  describe_spans(&initial_fixture, spans);

  policy_model models[POLICY_SCHEDULES];
  memset(models, 0, sizeof(models));
  for (size_t p = 0; p < POLICY_SCHEDULES; ++p) {
    models[p].data = initial_fixture;
    models[p].scaler = init_scaler(fmt);
    allocate_model_parameters(&models[p], spans);
    init_run(&models[p].trial,
             config_for(shape, policy_specs[p].policy, 0.2f, policy_specs[p].k),
             &models[p].data);
    models[p].trial.config.activation_limit_bytes =
        models[p].trial.plan.activation_peak_bytes;
    CHECK(models[p].trial.plan.activation_peak_bytes ==
          policy_specs[p].expected_peak_bytes);
    CHECK(models[p].trial.plan.gradient_staging_bytes ==
          policy_specs[p].expected_staging_bytes);
    CHECK(models[p].trial.plan.workspace_bytes ==
          policy_specs[p].expected_workspace_bytes);
    CHECK(models[p].trial.plan.rematerialized_layers ==
          policy_specs[p].expected_replays);
  }
  /* Pairwise distinct workspaces and I2 parameters across all policies. */
  for (size_t i = 0; i < POLICY_SCHEDULES; ++i) {
    for (size_t j = i + 1u; j < POLICY_SCHEDULES; ++j) {
      CHECK(models[i].trial.workspace != models[j].trial.workspace);
      for (size_t t = 0; t < TENSORS; ++t)
        CHECK(models[i].parameters[t] != models[j].parameters[t]);
    }
  }
  /* Verify workspace reduction from NONE (index 0) to max-replay (index 5). */
  const size_t none_ws = models[0].trial.plan.workspace_bytes;
  const size_t max_replay_ws =
      models[POLICY_SCHEDULES - 1u].trial.plan.workspace_bytes;
  const size_t none_peak = models[0].trial.plan.activation_peak_bytes;
  const size_t max_replay_peak =
      models[POLICY_SCHEDULES - 1u].trial.plan.activation_peak_bytes;
  CHECK(max_replay_ws < none_ws && max_replay_peak < none_peak);

  /* 3. Pre-enrollment cap - 1 rejection on max-replay policy. */
  verify_pre_enrollment_cap_rejection(&models[POLICY_SCHEDULES - 1u], spans);

  const double initial_eval_loss = evaluate_loss(shape, &initial_fixture);

  /* 4. Multi-step trajectory with scaler growth, narrow overflow backoff +
   * retry, f32-scaling overflow backoff, mid-training late-backward rollback,
   * and recovery with regrowth:
   *   attempt 0: clean step 0 -> completed=1, scale=half, clean_steps=1
   *   attempt 1: clean step 1 -> completed=2, scale=max,  clean_steps=0 (grew!)
   *   attempt 2: narrow overflow (step 2, calibrated target) -> backoff!
   *              completed=2, scale=half, clean_steps=0, ZERO plans/steps
   *   attempt 3: retry same step 2 + same fault target at scale=half -> clean!
   *              completed=3, scale=half, clean_steps=1
   *   attempt 4: f32-scaling overflow (step 3, calibrated target) -> backoff!
   *              completed=3, scale=quarter, clean_steps=0, ZERO plans/steps
   *   [mid-training rollbacks: cap-1, ws-1, live late backward overflow]
   *   attempt 5: clean step 3 (normal target) -> completed=4, scale=quarter, clean_steps=1
   *   attempt 6: clean step 4 (normal target) -> completed=5, scale=half,    clean_steps=0 (regrew!)
   *   attempt 7: clean step 5 (normal target) -> completed=6, scale=half,    clean_steps=1
   */
  enum {
    ATTEMPT_CLEAN = 0,
    ATTEMPT_NARROW_FAULT = 1,
    ATTEMPT_NARROW_RETRY = 2,
    ATTEMPT_F32_SCALE_FAULT = 3
  };
  static const struct {
    int kind;
    uint64_t ac4_step;
    uint64_t expected_completed;
    float scale_divisor; /* expected scale == max_scale / scale_divisor */
    uint32_t expected_clean_steps;
    int run_mid_rollbacks_after;
  } schedule[] = {
      {ATTEMPT_CLEAN, 0u, 1u, 2.0f, 1u, 0},
      {ATTEMPT_CLEAN, 1u, 2u, 1.0f, 0u, 0},
      {ATTEMPT_NARROW_FAULT, 2u, 2u, 2.0f, 0u, 0},
      {ATTEMPT_NARROW_RETRY, 2u, 3u, 2.0f, 1u, 0},
      {ATTEMPT_F32_SCALE_FAULT, 3u, 3u, 4.0f, 0u, 1},
      {ATTEMPT_CLEAN, 3u, 4u, 4.0f, 1u, 0},
      {ATTEMPT_CLEAN, 4u, 5u, 2.0f, 0u, 0},
      {ATTEMPT_CLEAN, 5u, 6u, 2.0f, 1u, 0},
  };

  float narrow_fault_target[ELEMENTS];
  float f32_fault_target[ELEMENTS];
  double rejected_narrow_loss = 0.0;
  float rejected_narrow_grad[WEIGHT_WORDS];
  float measured_narrow_peak = 0.0f;
  const unsigned suite_plans_before = wrapped_plan_calls;
  const unsigned suite_steps_before = wrapped_step_calls;
  uint32_t first_schedule_factor = 0u;
  uint32_t last_schedule_factor = 0u;
  unsigned schedule_transitions = 0u;

  for (size_t attempt = 0; attempt < COUNT(schedule); ++attempt) {
    const int kind = schedule[attempt].kind;
    const uint64_t ac4_step = schedule[attempt].ac4_step;
    if (kind == ATTEMPT_NARROW_FAULT)
      calibrate_target_for_raw_peak(shape, &models[0].data, ac4_step,
                                    fmt->desired_raw_narrow_fault,
                                    narrow_fault_target);
    else if (kind == ATTEMPT_F32_SCALE_FAULT)
      calibrate_target_for_raw_peak(shape, &models[0].data, ac4_step,
                                    fmt->desired_raw_f32_overflow,
                                    f32_fault_target);

    const float *active_target =
        (kind == ATTEMPT_NARROW_FAULT || kind == ATTEMPT_NARROW_RETRY)
            ? narrow_fault_target
            : (kind == ATTEMPT_F32_SCALE_FAULT ? f32_fault_target
                                               : initial_fixture.target);

    mp4_grad_buffers grads[POLICY_SCHEDULES];
    full_state states[POLICY_SCHEDULES];

    for (size_t p = 0; p < POLICY_SCHEDULES; ++p) {
      policy_model *m = &models[p];
      if (m->optimizer == NULL)
        enroll_model_optimizer(m);

      full_state before;
      capture_full_state(m, spans, &before, attempt > 0u);
      const unsigned before_plans = wrapped_plan_calls;
      const unsigned before_steps = wrapped_step_calls;

      m->trial.config.step = ac4_step;
      m->trial.io.target = (et_ac4_const_span_v1){active_target, ELEMENTS};
      execute(&m->trial);
      check_stats(&m->trial);
      CHECK(m->trial.result.memory.rematerialized_layers ==
            policy_specs[p].expected_replays);
      CHECK(isfinite(m->trial.result.loss));

      if (kind == ATTEMPT_NARROW_FAULT) {
        int any_nonfinite = 0;
        const float peak =
            peak_scaled_value(m->trial.grad, m->scaler.scale, &any_nonfinite);
        CHECK(!any_nonfinite && peak > fmt->finite_narrow_limit);
        if (p == 0u) {
          measured_narrow_peak = peak;
          rejected_narrow_loss = m->trial.result.loss;
          memcpy(rejected_narrow_grad, m->trial.grad,
                 sizeof(rejected_narrow_grad));
        }
      } else if (kind == ATTEMPT_NARROW_RETRY) {
        int any_nonfinite = 0;
        const float peak =
            peak_scaled_value(m->trial.grad, m->scaler.scale, &any_nonfinite);
        CHECK(!any_nonfinite && peak < fmt->finite_narrow_limit);
        CHECK(memcmp(&m->trial.result.loss, &rejected_narrow_loss,
                     sizeof(rejected_narrow_loss)) == 0);
        CHECK(memcmp(m->trial.grad, rejected_narrow_grad,
                     sizeof(rejected_narrow_grad)) == 0);
      } else if (kind == ATTEMPT_F32_SCALE_FAULT) {
        int any_nonfinite = 0;
        (void)peak_scaled_value(m->trial.grad, m->scaler.scale, &any_nonfinite);
        CHECK(any_nonfinite);
      }

      grads[p].status = mp4_store_and_unscale(mp4, fmt, m->scaler.scale,
                                              m->trial.grad, &grads[p]);
      grads[p].scaler_status = et_mp4_loss_scaler_update(
          &m->scaler, grads[p].status != GRAD_CLEAN);

      if (kind == ATTEMPT_NARROW_FAULT) {
        CHECK(grads[p].status == GRAD_NARROW_REJECT);
        CHECK(grads[p].scaler_status == ET_MP4_LOSS_SCALER_OVERFLOW_BACKOFF);
        CHECK(wrapped_plan_calls == before_plans &&
              wrapped_step_calls == before_steps);
      } else if (kind == ATTEMPT_F32_SCALE_FAULT) {
        CHECK(grads[p].status == GRAD_F32_SCALE_OVERFLOW);
        CHECK(grads[p].scaler_status == ET_MP4_LOSS_SCALER_OVERFLOW_BACKOFF);
        CHECK(wrapped_plan_calls == before_plans &&
              wrapped_step_calls == before_steps);
      } else {
        CHECK(grads[p].status == GRAD_CLEAN);
        CHECK(grads[p].scaler_status == ET_MP4_LOSS_SCALER_STEP_ACCEPTED);
        check_mp4_unscale_close(grads[p].unscaled, m->trial.grad, fmt);
        apply_o2_gradients(m, spans, grads[p].unscaled);
        CHECK(wrapped_plan_calls == before_plans + 1u &&
              wrapped_step_calls == before_steps + 1u);
      }

      CHECK(et_o2_optimizer_require_absent_gradients_v1(m->optimizer, NULL) ==
            0);
      capture_full_state(m, spans, &states[p], 1);

      if (kind == ATTEMPT_NARROW_FAULT || kind == ATTEMPT_F32_SCALE_FAULT) {
        check_same_o2_state(&states[p], &before);
      } else {
        CHECK(states[p].completed == before.completed + 1u);
        CHECK(memcmp(states[p].values, before.values, sizeof(before.values)) !=
              0);
        memcpy(m->data.parameters, states[p].values, sizeof(states[p].values));
      }

      CHECK(states[p].completed == schedule[attempt].expected_completed);
      CHECK(m->scaler.scale == fmt->max_scale / schedule[attempt].scale_divisor);
      CHECK(m->scaler.clean_steps == schedule[attempt].expected_clean_steps);
      m->trial.io.target = (et_ac4_const_span_v1){m->data.target, ELEMENTS};

      /* Byte-identical cross-policy parity against NONE baseline (p == 0). */
      if (p > 0u) {
        CHECK(m->optimizer != models[0].optimizer);
        check_parity(&models[0].trial, &m->trial);
        CHECK(grads[p].status == grads[0].status &&
              grads[p].scaler_status == grads[0].scaler_status);
        CHECK(memcmp(grads[p].scaled, grads[0].scaled,
                     sizeof(grads[p].scaled)) == 0);
        CHECK(memcmp(grads[p].narrow, grads[0].narrow,
                     sizeof(grads[p].narrow)) == 0);
        CHECK(memcmp(grads[p].unscaled, grads[0].unscaled,
                     sizeof(grads[p].unscaled)) == 0);
        check_same_full_state(&states[0], &states[p]);
      }
    }

    CHECK(sizeof(grads[0].scaled) == 2u * sizeof(grads[0].narrow) &&
          sizeof(grads[0].unscaled) == 2u * sizeof(grads[0].narrow));
    if (attempt == 0u) {
      first_schedule_factor = states[0].schedule_factor;
      last_schedule_factor = states[0].schedule_factor;
    } else if (states[0].schedule_factor != last_schedule_factor) {
      ++schedule_transitions;
      last_schedule_factor = states[0].schedule_factor;
    }

    write_trace_step(trace, &models[POLICY_SCHEDULES - 1u].trial,
                     &grads[POLICY_SCHEDULES - 1u],
                     &states[POLICY_SCHEDULES - 1u]);

    if (schedule[attempt].run_mid_rollbacks_after)
      verify_mid_training_rollbacks(models, spans, ac4_step);
  }

  CHECK(wrapped_plan_calls ==
            suite_plans_before + POLICY_SCHEDULES * ACCEPTED_UPDATES &&
        wrapped_step_calls ==
            suite_steps_before + POLICY_SCHEDULES * ACCEPTED_UPDATES);
  CHECK(schedule_transitions >= 3u &&
        first_schedule_factor != last_schedule_factor);

  /* 5. Verify evaluation loss decreased and matches byte-for-byte across all
   * policies. */
  const double final_eval_loss = evaluate_loss(shape, &models[0].data);
  CHECK(final_eval_loss < initial_eval_loss);
  for (size_t p = 1u; p < POLICY_SCHEDULES; ++p) {
    const double policy_eval_loss = evaluate_loss(shape, &models[p].data);
    CHECK(memcmp(&final_eval_loss, &policy_eval_loss,
                 sizeof(final_eval_loss)) == 0);
  }

  /* 6. Dedicated late layer-0 replay overflow + MP4 unscale overflow flag test
   * with clean retry. */
  verify_late_layer0_replay_rollback(mp4, shape, spans, fmt);

  for (size_t p = 0; p < POLICY_SCHEDULES; ++p)
    close_run(&models[p].trial);

  printf("AC4/MP4/O2 %s PASS: %d GQA layers, %d tensors, %d policies "
         "(replays 0/4/6/6/10/20), %d AdamW updates, workspace %zu->%zu B "
         "(peak %zu->%zu B, staging %zu->%zu B), narrow_peak=%.9g, "
         "eval_loss=%.9g->%.9g\n",
         fmt->dtype, LAYERS, TENSORS, POLICY_SCHEDULES, ACCEPTED_UPDATES,
         none_ws, max_replay_ws, none_peak, max_replay_peak,
         policy_specs[0].expected_staging_bytes,
         policy_specs[POLICY_SCHEDULES - 1u].expected_staging_bytes,
         (double)measured_narrow_peak, initial_eval_loss, final_eval_loss);
}

int main(int argc, char **argv) {
  CHECK(argc == 3);
  const mp4_format *fmt = NULL;
  for (size_t i = 0; i < COUNT(mp4_formats); ++i)
    if (strcmp(argv[1], mp4_formats[i].dtype) == 0)
      fmt = &mp4_formats[i];
  CHECK(fmt != NULL);
  FILE *trace = fopen(argv[2], "wb");
  CHECK(trace != NULL);
  et_kernel_runtime *mp4 = NULL;
  et_kernel_error error;
  CHECK(et_kernel_runtime_discover(resolve_mp4, NULL, &mp4, &error) == 0);
  run_format_suite(mp4, fmt, trace);
  CHECK(fclose(trace) == 0);
  et_kernel_runtime_destroy(mp4);
  return EXIT_SUCCESS;
}
