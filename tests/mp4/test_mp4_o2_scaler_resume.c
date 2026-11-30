#define ET_MP4_MOD5_TEST_ENTRY mp4_mod5_gradients_main
#include "test_mp4_mod5_gradients.c"
#undef ET_MP4_MOD5_TEST_ENTRY

#include "../mod5/mod5_o2_fixture.h"

enum {
  KV_HEADS = 2,
  RECORD_BYTES = ET_MP4_LOSS_SCALER_RECORD_V1_BYTES,
  TOTAL_ATTEMPTS = 7,
  REJECT_ATTEMPT = 2,
  RETRY_ATTEMPT = 3,
  SPLIT_A_AFTER_ATTEMPT = 0, /* pending growth: clean_steps == 1 of 2 */
  SPLIT_B_AFTER_ATTEMPT = 2  /* post-backoff: scale == half, clean_steps == 0 */
};

static unsigned wrapped_plans = 0;
static unsigned wrapped_updates = 0;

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

typedef struct o2_mp4_runner {
  live_model model;
  et_mp4_loss_scaler_v1 scaler;
} o2_mp4_runner;

typedef struct attempt_trace {
  weights raw_gradient;
  step_result step;
  state_bits o2_state;
  et_mp4_loss_scaler_v1 scaler;
  uint8_t scaler_record[RECORD_BYTES];
} attempt_trace;

typedef struct reload_result {
  et_mp4_loss_scaler_record_status scaler_status;
  int32_t o2_status;
} reload_result;

static uint32_t test_crc32_prefix(const uint8_t *record) {
  uint32_t crc = UINT32_MAX;
  for (size_t i = 0; i < 40u; ++i) {
    crc ^= record[i];
    for (unsigned bit = 0; bit < 8u; ++bit)
      crc = (crc >> 1u) ^ (UINT32_C(0xedb88320) & (0u - (crc & 1u)));
  }
  return ~crc;
}

static void put_le32_word(uint8_t *dst, size_t offset, uint32_t word) {
  for (unsigned i = 0; i < 4u; ++i)
    dst[offset + i] = (uint8_t)(word >> (8u * i));
}

static uint32_t get_le32_word(const uint8_t *src, size_t offset) {
  return (uint32_t)src[offset] | ((uint32_t)src[offset + 1u] << 8u) |
         ((uint32_t)src[offset + 2u] << 16u) |
         ((uint32_t)src[offset + 3u] << 24u);
}

static uint32_t f32_bits(float value) {
  uint32_t bits = 0;
  memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static void reseal_record_crc(uint8_t *record) {
  put_le32_word(record, 40u, test_crc32_prefix(record));
}

static float peak_scaled(const weights *gradient, float scale) {
  float peak = 0.0f;
  for (size_t p = 0; p < PARAMETERS; ++p) {
    for (size_t i = 0; i < param_size(p, KV_HEADS); ++i) {
      const float scaled = gradient->data[p][i] * scale;
      CHECK(isfinite(gradient->data[p][i]) && isfinite(scaled));
      peak = fmaxf(peak, fabsf(scaled));
    }
  }
  return peak;
}

static void check_moments_active_and_valid(const state_bits *state) {
  for (size_t p = 0; p < PARAMETERS; ++p) {
    for (size_t kind = 0; kind < MOMENT_COUNT; ++kind) {
      uint32_t active = 0;
      for (size_t i = 0; i < param_size(p, KV_HEADS); ++i) {
        const uint32_t bits = state->moments[p][kind][i];
        CHECK((bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000));
        CHECK(kind != ET_O2_MOMENT_EXP_AVG_SQ ||
              (bits & UINT32_C(0x80000000)) == 0u);
        active |= bits & UINT32_C(0x7fffffff);
      }
      CHECK(active != 0u);
    }
  }
}

static et_mp4_loss_scaler_v1 sentinel_scaler(void) {
  et_mp4_loss_scaler_v1 s;
  CHECK(et_mp4_loss_scaler_init(&s, 4.0f, 3.0f, 0.25f, 5u, 1.0f, 64.0f) ==
        ET_MP4_LOSS_SCALER_STEP_ACCEPTED);
  s.clean_steps = 3u;
  return s;
}

static int32_t reconstruct_o2_state(const state_bits *bits,
                                    et_o2_optimizer_state **state) {
  *state = NULL;
  et_o2_state_reconstruct_config_v1 config = run_config;
  config.completed_updates = bits->completed;
  et_o2_state_reconstruct_builder *builder = NULL;
  int32_t status =
      et_o2_optimizer_state_reconstruct_create_v1(&config, &builder, NULL);
  if (status != ET_O2_STATUS_OK)
    return status;
  for (size_t p = 0; p < PARAMETERS && status == ET_O2_STATUS_OK; ++p) {
    const parameter_shape shape = model_shape(p, KV_HEADS);
    const uint32_t *options = bits->options[p];
    const et_o2_state_reconstruct_entry_v1 entry = {
        .struct_size = sizeof(entry),
        .rank = shape.rank,
        .shape = shape.extents,
        .exp_avg_bits = bits->moments[p][ET_O2_MOMENT_EXP_AVG],
        .exp_avg_sq_bits = bits->moments[p][ET_O2_MOMENT_EXP_AVG_SQ],
        .element_count = param_size(p, KV_HEADS),
        .learning_rate_bits = options[ET_O2_OPTION_LEARNING_RATE],
        .beta1_bits = options[ET_O2_OPTION_BETA1],
        .beta2_bits = options[ET_O2_OPTION_BETA2],
        .epsilon_bits = options[ET_O2_OPTION_EPSILON],
        .weight_decay_bits = options[ET_O2_OPTION_WEIGHT_DECAY],
    };
    status = et_o2_optimizer_state_reconstruct_set_v1(builder, p, &entry, NULL);
  }
  if (status == ET_O2_STATUS_OK)
    status = et_o2_optimizer_state_reconstruct_prepare_v1(builder, NULL);
  if (status == ET_O2_STATUS_OK)
    status = et_o2_optimizer_state_reconstruct_commit_v1(&builder, state, NULL);
  CHECK(et_o2_optimizer_state_reconstruct_abort_v1(&builder, NULL) == 0);
  return status;
}

/* Staged reload: validates and decodes the MP4 scaler record and reconstructs
 * + loads O2 state before committing the new scaler. Any failure leaves both
 * the live O2 optimizer and the live MP4 scaler untouched. */
static reload_result staged_reload_o2_and_scaler(
    const live_model *target_model, et_mp4_loss_scaler_v1 *target_scaler,
    const state_bits *saved_o2, const uint8_t *scaler_record,
    size_t scaler_record_bytes) {
  reload_result out = {ET_MP4_LOSS_SCALER_RECORD_OK, ET_O2_STATUS_OK};
  et_mp4_loss_scaler_v1 decoded_scaler;
  memset(&decoded_scaler, 0xa5, sizeof(decoded_scaler));
  out.scaler_status = et_mp4_loss_scaler_decode_v1(
      scaler_record, scaler_record_bytes, &decoded_scaler);
  if (out.scaler_status != ET_MP4_LOSS_SCALER_RECORD_OK)
    return out;

  et_o2_optimizer_state *reconstructed = NULL;
  out.o2_status = reconstruct_o2_state(saved_o2, &reconstructed);
  if (out.o2_status != ET_O2_STATUS_OK) {
    CHECK(reconstructed == NULL);
    return out;
  }

  out.o2_status = et_o2_optimizer_load_state_v1(target_model->optimizer,
                                                reconstructed, NULL);
  CHECK(et_o2_optimizer_state_release_v1(reconstructed, NULL) == 0);
  if (out.o2_status != ET_O2_STATUS_OK)
    return out;

  *target_scaler = decoded_scaler;
  return out;
}

static void check_live_counts_unchanged(const et_o2_test_live_counts_v1 *a,
                                        const et_o2_test_live_counts_v1 *b) {
  CHECK(a->reconstruct_builders == b->reconstruct_builders);
  CHECK(a->live_states == b->live_states);
  CHECK(a->live_state_handles == b->live_state_handles);
  CHECK(a->owned_state_clones == b->owned_state_clones);
}

static void check_runner_untouched(const o2_mp4_runner *runner,
                                   const state_bits *expected_o2,
                                   const et_mp4_loss_scaler_v1 *expected_scaler,
                                   const et_o2_test_live_counts_v1 *counts_before) {
  const state_bits current_o2 = capture(&runner->model, KV_HEADS);
  check_same_state(&current_o2, expected_o2);
  CHECK(memcmp(&runner->scaler, expected_scaler, sizeof(*expected_scaler)) == 0);
  et_o2_test_live_counts_v1 counts_after = {.struct_size = sizeof(counts_after)};
  et_o2_test_live_counts_snapshot_v1(&counts_after);
  check_live_counts_unchanged(&counts_after, counts_before);
}

static size_t check_finite_difference_unscaled_gradients(
    const et_kernel_runtime *mod5, const et_kernel_runtime *mp4,
    const format *fmt, const weights *initial_master, float *x,
    const float *target) {
  weights w = *initial_master;
  weights raw;
  float dx[ELEMENTS];
  const double loss = block_loss(mod5, KV_HEADS, &w, x, target, &raw, dx);
  CHECK(isfinite(loss));

  step_result res = {0};
  const float scale = fmt->max_scale * 0.5f;
  CHECK(store_and_unscale(mp4, fmt, scale, &raw, &res) == GRAD_CLEAN);
  check_parity(&res.unscaled, &raw, fmt);

  const float eps = 0x1p-9f;
  size_t checked = 0;
  for (size_t p = 0; p < PARAMETERS; ++p) {
    for (size_t i = 0; i < param_size(p, KV_HEADS); ++i) {
      const float orig = w.data[p][i];
      w.data[p][i] = orig + eps;
      const double plus = block_loss(mod5, KV_HEADS, &w, x, target, NULL, NULL);
      w.data[p][i] = orig - eps;
      const double minus = block_loss(mod5, KV_HEADS, &w, x, target, NULL, NULL);
      w.data[p][i] = orig;
      const double fd = (plus - minus) / (2.0 * eps);
      check_close(raw.data[p][i], fd, 0.0000002, 0.003);
      check_close(res.unscaled.data[p][i], fd, fmt->atol, fmt->rtol);
      ++checked;
    }
  }
  CHECK(checked == 400u);
  return checked;
}

static void check_negative_reloads(o2_mp4_runner *live_target,
                                   const state_bits *valid_o2,
                                   const uint8_t valid_record[RECORD_BYTES],
                                   const et_mp4_loss_scaler_v1 *valid_scaler,
                                   const format *fmt) {
  CHECK(get_le32_word(valid_record, 40u) == test_crc32_prefix(valid_record));

  const et_mp4_loss_scaler_v1 expected_scaler = *valid_scaler;
  const state_bits o2_before = capture(&live_target->model, KV_HEADS);
  const et_mp4_loss_scaler_v1 scaler_before = live_target->scaler;
  et_o2_test_live_counts_v1 counts_before = {
      .struct_size = sizeof(counts_before)};
  et_o2_test_live_counts_snapshot_v1(&counts_before);

  /* 1. NULL, truncated, and oversized scaler records. */
  uint8_t oversized[RECORD_BYTES + 2u];
  memset(oversized, 0, sizeof(oversized));
  memcpy(oversized, valid_record, RECORD_BYTES);
  const size_t bad_lengths[] = {0u, 1u, 8u, 39u, RECORD_BYTES - 1u,
                                RECORD_BYTES + 1u, sizeof(oversized)};
  {
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, valid_o2, NULL,
        RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_INVALID_ARGUMENT);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }
  for (size_t i = 0; i < ARRAY_COUNT(bad_lengths); ++i) {
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, valid_o2, oversized,
        bad_lengths[i]);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_INVALID_ARGUMENT);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }

  /* 2. Corrupted checksum: every single-bit mutation across all 44 bytes
   * (352 bits), tested both directly on live scaler and via staged reload. */
  uint8_t mutated[RECORD_BYTES];
  memcpy(mutated, valid_record, RECORD_BYTES);
  for (size_t bit = 0; bit < 8u * RECORD_BYTES; ++bit) {
    const uint8_t mask = (uint8_t)(1u << (bit % 8u));
    mutated[bit / 8u] ^= mask;
    CHECK(et_mp4_loss_scaler_decode_v1(mutated, RECORD_BYTES,
                                       &live_target->scaler) ==
          ET_MP4_LOSS_SCALER_RECORD_INVALID_RECORD);
    CHECK(memcmp(&live_target->scaler, &scaler_before, sizeof(scaler_before)) ==
          0);
    if (bit % 29u == 0u || bit >= 320u) {
      const reload_result r = staged_reload_o2_and_scaler(
          &live_target->model, &live_target->scaler, valid_o2, mutated,
          RECORD_BYTES);
      CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_INVALID_RECORD);
      check_runner_untouched(live_target, &o2_before, &scaler_before,
                             &counts_before);
    }
    mutated[bit / 8u] ^= mask;
  }

  /* 3. Wrong magic with freshly computed valid CRC. */
  memcpy(mutated, valid_record, RECORD_BYTES);
  mutated[0] = 'X';
  reseal_record_crc(mutated);
  {
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, valid_o2, mutated,
        RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_INVALID_RECORD);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }
  memcpy(mutated, valid_record, RECORD_BYTES);
  mutated[7] = '1'; /* NUL terminator tampered */
  reseal_record_crc(mutated);
  {
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, valid_o2, mutated,
        RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_INVALID_RECORD);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }

  /* 4. Wrong version (0 and 2) with valid magic and valid CRC. */
  const uint32_t bad_versions[] = {0u, 2u, UINT32_MAX};
  for (size_t i = 0; i < ARRAY_COUNT(bad_versions); ++i) {
    memcpy(mutated, valid_record, RECORD_BYTES);
    put_le32_word(mutated, 8u, bad_versions[i]);
    reseal_record_crc(mutated);
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, valid_o2, mutated,
        RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_UNSUPPORTED_VERSION);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }

  /* 5. Non-finite and out-of-contract decoded scaler fields (valid CRC). */
  const struct {
    size_t offset;
    uint32_t word;
  } invalid_fields[] = {
      {12u, UINT32_C(0x7fc00000)}, /* scale = qNaN */
      {12u, UINT32_C(0x7f800001)}, /* scale = sNaN */
      {12u, UINT32_C(0x7f800000)}, /* scale = +Inf */
      {12u, UINT32_C(0xbf800000)}, /* scale = -1.0f */
      {12u, UINT32_C(0x00000000)}, /* scale = 0.0f (< min_scale) */
      {12u, f32_bits(0.5f)},       /* scale < min_scale (1.0) */
      {16u, UINT32_C(0x3f800000)}, /* growth_factor == 1.0 */
      {16u, UINT32_C(0x7f800000)}, /* growth_factor == +Inf */
      {16u, UINT32_C(0x7fc00000)}, /* growth_factor == NaN */
      {20u, UINT32_C(0x00000000)}, /* backoff_factor == 0.0 */
      {20u, UINT32_C(0x3f800000)}, /* backoff_factor == 1.0 */
      {20u, UINT32_C(0x7fc00000)}, /* backoff_factor == NaN */
      {24u, 0u},                   /* growth_interval == 0 */
      {28u, 2u},                   /* clean_steps == growth_interval (2) */
      {28u, 9u},                   /* clean_steps > growth_interval */
      {32u, UINT32_C(0x00000000)}, /* min_scale == +0.0 */
      {32u, UINT32_C(0x80000000)}, /* min_scale == -0.0 */
      {36u, UINT32_C(0x7f800000)}, /* max_scale == +Inf */
      {36u, f32_bits(0.5f)},       /* max_scale < scale */
  };
  for (size_t i = 0; i < ARRAY_COUNT(invalid_fields); ++i) {
    memcpy(mutated, valid_record, RECORD_BYTES);
    put_le32_word(mutated, invalid_fields[i].offset, invalid_fields[i].word);
    reseal_record_crc(mutated);
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, valid_o2, mutated,
        RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_INVALID_RECORD);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }
  /* Also test scale > max_scale explicitly for f16 (where max_scale < FLT_MAX). */
  if (strcmp(fmt->dtype, "f16") == 0) {
    memcpy(mutated, valid_record, RECORD_BYTES);
    put_le32_word(mutated, 12u, f32_bits(fmt->max_scale * 2.0f));
    reseal_record_crc(mutated);
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, valid_o2, mutated,
        RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_INVALID_RECORD);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }

  /* 6. Valid scaler record + tampered O2 snapshots: live O2 AND live scaler
   * must both remain byte-for-byte untouched. */
  {
    state_bits bad_o2 = *valid_o2;
    bad_o2.moments[WQ][ET_O2_MOMENT_EXP_AVG][0] = UINT32_C(0x7fc00000); /* NaN */
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, &bad_o2, valid_record,
        RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_OK);
    CHECK(r.o2_status == ET_O2_STATUS_CORRUPT_DATA);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }
  {
    state_bits bad_o2 = *valid_o2;
    bad_o2.moments[GAMMA2][ET_O2_MOMENT_EXP_AVG_SQ][WIDTH - 1u] =
        UINT32_C(0xbe800000); /* -0.25f negative second moment */
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, &bad_o2, valid_record,
        RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_OK);
    CHECK(r.o2_status == ET_O2_STATUS_CORRUPT_DATA);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }
  {
    state_bits bad_o2 = *valid_o2;
    bad_o2.options[WO][ET_O2_OPTION_BETA1] = UINT32_C(0x3f800000); /* beta1=1 */
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, &bad_o2, valid_record,
        RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_OK);
    CHECK(r.o2_status != ET_O2_STATUS_OK);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }
  {
    et_o2_test_fail_reconstruct_commit_v1(1);
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, valid_o2, valid_record,
        RECORD_BYTES);
    et_o2_test_fail_reconstruct_commit_v1(0);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_OK);
    CHECK(r.o2_status == ET_O2_STATUS_INTERNAL);
    check_runner_untouched(live_target, &o2_before, &scaler_before,
                           &counts_before);
  }

  /* 7. Valid scaler + valid O2 snapshot loaded into wrong-shape live model:
   * must reject with SHAPE_MISMATCH and leave both O2 and scaler untouched. */
  {
    o2_mp4_runner wrong = {create_model(valid_o2, KV_HEADS, 1, 1),
                           sentinel_scaler()};
    const state_bits wrong_o2_before = capture(&wrong.model, KV_HEADS);
    const et_mp4_loss_scaler_v1 wrong_scaler_before = wrong.scaler;
    et_o2_test_live_counts_v1 wrong_counts = {
        .struct_size = sizeof(wrong_counts)};
    et_o2_test_live_counts_snapshot_v1(&wrong_counts);
    const reload_result r = staged_reload_o2_and_scaler(
        &wrong.model, &wrong.scaler, valid_o2, valid_record, RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_OK);
    CHECK(r.o2_status == ET_O2_STATUS_SHAPE_MISMATCH);
    check_runner_untouched(&wrong, &wrong_o2_before, &wrong_scaler_before,
                           &wrong_counts);
  }

  /* 8. Clean retry on the exact same live target immediately after all
   * rejected reload attempts. */
  {
    const reload_result r = staged_reload_o2_and_scaler(
        &live_target->model, &live_target->scaler, valid_o2, valid_record,
        RECORD_BYTES);
    CHECK(r.scaler_status == ET_MP4_LOSS_SCALER_RECORD_OK);
    CHECK(r.o2_status == ET_O2_STATUS_OK);
    const state_bits loaded_o2 = capture(&live_target->model, KV_HEADS);
    CHECK(memcmp(loaded_o2.values, o2_before.values,
                 sizeof(loaded_o2.values)) == 0);
    CHECK(memcmp(loaded_o2.moments, valid_o2->moments,
                 sizeof(loaded_o2.moments)) == 0);
    CHECK(memcmp(loaded_o2.options, valid_o2->options,
                 sizeof(loaded_o2.options)) == 0);
    CHECK(loaded_o2.completed == valid_o2->completed);
    CHECK(loaded_o2.schedule_factor == valid_o2->schedule_factor);
    CHECK(memcmp(&live_target->scaler, &expected_scaler,
                 sizeof(expected_scaler)) == 0);
    check_record_parity(&live_target->scaler, &expected_scaler);
  }
}

static void execute_o2_mp4_attempt(const et_kernel_runtime *mod5,
                                   const et_kernel_runtime *mp4,
                                   const format *fmt, o2_mp4_runner *runner,
                                   float *x, const float *active_target,
                                   int expect_reject, int is_retry,
                                   const weights *rejected_gradient,
                                   double rejected_loss,
                                   attempt_trace *out) {
  memset(out, 0, sizeof(*out));
  const state_bits before = capture(&runner->model, KV_HEADS);
  weights master;
  memcpy(master.data, before.values, sizeof(before.values));
  float dx[ELEMENTS];
  out->step.loss =
      block_loss(mod5, KV_HEADS, &master, x, active_target, &out->raw_gradient,
                 dx);
  CHECK(isfinite(out->step.loss));
  if (expect_reject || is_retry) {
    out->step.fault_peak_scaled =
        peak_scaled(&out->raw_gradient, runner->scaler.scale);
    if (expect_reject)
      CHECK(out->step.fault_peak_scaled > fmt->finite_narrow_limit);
    else
      CHECK(out->step.fault_peak_scaled < fmt->finite_narrow_limit);
  }
  if (is_retry) {
    CHECK(memcmp(&out->step.loss, &rejected_loss, sizeof(rejected_loss)) == 0);
    CHECK(memcmp(&out->raw_gradient, rejected_gradient,
                 sizeof(*rejected_gradient)) == 0);
  }

  const unsigned before_plans = wrapped_plans;
  const unsigned before_updates = wrapped_updates;
  out->step.gradient_status = store_and_unscale(
      mp4, fmt, runner->scaler.scale, &out->raw_gradient, &out->step);
  out->step.scaler_status = et_mp4_loss_scaler_update(
      &runner->scaler, out->step.gradient_status != GRAD_CLEAN);
  if (out->step.scaler_status == ET_MP4_LOSS_SCALER_STEP_ACCEPTED) {
    CHECK(out->step.gradient_status == GRAD_CLEAN);
    check_parity(&out->step.unscaled, &out->raw_gradient, fmt);
    apply_o2_gradient(&runner->model, KV_HEADS, &out->step.unscaled);
  }
  CHECK(et_o2_optimizer_require_absent_gradients_v1(runner->model.optimizer,
                                                    NULL) == 0);
  out->o2_state = capture(&runner->model, KV_HEADS);
  out->scaler = runner->scaler;
  CHECK(et_mp4_loss_scaler_encode_v1(&runner->scaler, out->scaler_record,
                                     RECORD_BYTES) ==
        ET_MP4_LOSS_SCALER_RECORD_OK);
  check_moments_active_and_valid(&out->o2_state);

  if (expect_reject) {
    CHECK(out->step.gradient_status == GRAD_NARROW_REJECT);
    CHECK(out->step.scaler_status == ET_MP4_LOSS_SCALER_OVERFLOW_BACKOFF);
    CHECK(wrapped_plans == before_plans && wrapped_updates == before_updates);
    check_same_state(&out->o2_state, &before);
  } else {
    CHECK(out->step.gradient_status == GRAD_CLEAN);
    CHECK(out->step.scaler_status == ET_MP4_LOSS_SCALER_STEP_ACCEPTED);
    CHECK(wrapped_plans == before_plans + 1u &&
          wrapped_updates == before_updates + 1u);
    CHECK(out->o2_state.completed == before.completed + 1u);
    CHECK(memcmp(out->o2_state.values, before.values, sizeof(before.values)) !=
          0);
  }
}

static void check_trace_bit_exact(const attempt_trace *actual,
                                  const attempt_trace *expected) {
  CHECK(memcmp(&actual->raw_gradient, &expected->raw_gradient,
               sizeof(actual->raw_gradient)) == 0);
  CHECK(memcmp(&actual->step.loss, &expected->step.loss,
               sizeof(actual->step.loss)) == 0);
  CHECK(memcmp(&actual->step.fault_peak_scaled,
               &expected->step.fault_peak_scaled,
               sizeof(actual->step.fault_peak_scaled)) == 0);
  CHECK(actual->step.gradient_status == expected->step.gradient_status);
  CHECK(actual->step.scaler_status == expected->step.scaler_status);
  CHECK(memcmp(&actual->step.scaled, &expected->step.scaled,
               sizeof(actual->step.scaled)) == 0);
  CHECK(memcmp(actual->step.narrow, expected->step.narrow,
               sizeof(actual->step.narrow)) == 0);
  CHECK(memcmp(&actual->step.unscaled, &expected->step.unscaled,
               sizeof(actual->step.unscaled)) == 0);
  check_same_state(&actual->o2_state, &expected->o2_state);
  CHECK(memcmp(&actual->scaler, &expected->scaler, sizeof(actual->scaler)) == 0);
  CHECK(memcmp(actual->scaler_record, expected->scaler_record, RECORD_BYTES) ==
        0);
}

static void check_distinct_models(const live_model *a, const live_model *b) {
  CHECK(a->optimizer != b->optimizer);
  for (size_t p = 0; p < PARAMETERS; ++p)
    CHECK(a->parameters[p] != b->parameters[p]);
}

static void write_bytes(FILE *out, const void *data, size_t bytes) {
  CHECK(fwrite(data, 1u, bytes, out) == bytes);
}

static void write_trace_entry(FILE *out, const attempt_trace *t) {
  write_bytes(out, &t->raw_gradient, sizeof(t->raw_gradient));
  write_bytes(out, &t->step.loss, sizeof(t->step.loss));
  write_bytes(out, &t->step.fault_peak_scaled,
              sizeof(t->step.fault_peak_scaled));
  write_bytes(out, &t->step.gradient_status, sizeof(t->step.gradient_status));
  write_bytes(out, &t->step.scaler_status, sizeof(t->step.scaler_status));
  write_bytes(out, &t->step.scaled, sizeof(t->step.scaled));
  write_bytes(out, t->step.narrow, sizeof(t->step.narrow));
  write_bytes(out, &t->step.unscaled, sizeof(t->step.unscaled));
  write_bytes(out, &t->o2_state.completed, sizeof(t->o2_state.completed));
  write_bytes(out, &t->o2_state.schedule_factor,
              sizeof(t->o2_state.schedule_factor));
  write_bytes(out, t->o2_state.values, sizeof(t->o2_state.values));
  write_bytes(out, t->o2_state.moments, sizeof(t->o2_state.moments));
  write_bytes(out, t->o2_state.options, sizeof(t->o2_state.options));
  write_bytes(out, t->scaler_record, sizeof(t->scaler_record));
}

static void run_scaler_resume_suite(const et_kernel_runtime *mod5,
                                    const et_kernel_runtime *mp4,
                                    const format *fmt, FILE *trace) {
  static const struct {
    uint32_t expected_clean_steps;
    int at_max_scale;
    uint64_t expected_completed;
  } schedule[TOTAL_ATTEMPTS] = {
      {1u, 0, 1u}, /* attempt 0: clean -> pending growth -> SAVE/RELOAD A */
      {0u, 1, 2u}, /* attempt 1: clean -> scale growth (half -> max) */
      {0u, 0, 2u}, /* attempt 2: overflow -> backoff (max -> half) -> SAVE/RELOAD B */
      {1u, 0, 3u}, /* attempt 3: same-target retry -> clean */
      {0u, 1, 4u}, /* attempt 4: clean -> regrowth (half -> max), warmup done */
      {1u, 1, 5u}, /* attempt 5: clean -> linear decay */
      {0u, 1, 6u}, /* attempt 6: clean -> clamped growth at max, final decay */
  };

  wrapped_plans = 0;
  wrapped_updates = 0;

  weights master;
  float x[ELEMENTS], target[ELEMENTS], fault_target[ELEMENTS];
  initialize(&master, x, target);

  const size_t fd_checked = check_finite_difference_unscaled_gradients(
      mod5, mp4, fmt, &master, x, target);

  state_bits initial = {0};
  memcpy(initial.values, master.data, sizeof(initial.values));

  o2_mp4_runner control = {create_model(&initial, KV_HEADS, 0, 0),
                           new_scaler(fmt)};
  o2_mp4_runner prefix_a = {create_model(&initial, KV_HEADS, 0, 0),
                            new_scaler(fmt)};
  check_distinct_models(&control.model, &prefix_a.model);

  o2_mp4_runner resumed_a = {0};
  o2_mp4_runner resumed_b = {0};
  int has_resumed_a = 0;
  int has_resumed_b = 0;

  const float half_scale = fmt->max_scale * 0.5f;
  weights rejected_gradient = {0};
  double rejected_loss = 0.0;
  float overflow_peak = 0.0f;

  for (size_t attempt = 0; attempt < TOTAL_ATTEMPTS; ++attempt) {
    const int is_reject = attempt == REJECT_ATTEMPT;
    const int is_retry = attempt == RETRY_ATTEMPT;
    if (is_reject) {
      const state_bits live_bits = capture(&control.model, KV_HEADS);
      weights live_w;
      memcpy(live_w.data, live_bits.values, sizeof(live_bits.values));
      make_fault_target(mod5, &live_w, x, target, fault_target, fmt);
    }
    const float *active_target = (is_reject || is_retry) ? fault_target : target;

    attempt_trace ctrl_t;
    execute_o2_mp4_attempt(mod5, mp4, fmt, &control, x, active_target,
                           is_reject, is_retry, &rejected_gradient,
                           rejected_loss, &ctrl_t);
    CHECK(ctrl_t.scaler.scale ==
          (schedule[attempt].at_max_scale ? fmt->max_scale : half_scale));
    CHECK(ctrl_t.scaler.clean_steps == schedule[attempt].expected_clean_steps);
    CHECK(ctrl_t.o2_state.completed == schedule[attempt].expected_completed);

    if (attempt == 0u) {
      attempt_trace pref_t;
      execute_o2_mp4_attempt(mod5, mp4, fmt, &prefix_a, x, active_target, 0, 0,
                             NULL, 0.0, &pref_t);
      check_trace_bit_exact(&pref_t, &ctrl_t);
    }
    if (has_resumed_a) {
      attempt_trace resa_t;
      execute_o2_mp4_attempt(mod5, mp4, fmt, &resumed_a, x, active_target,
                             is_reject, is_retry, &rejected_gradient,
                             rejected_loss, &resa_t);
      check_trace_bit_exact(&resa_t, &ctrl_t);
    }
    if (has_resumed_b) {
      attempt_trace resb_t;
      execute_o2_mp4_attempt(mod5, mp4, fmt, &resumed_b, x, active_target,
                             is_reject, is_retry, &rejected_gradient,
                             rejected_loss, &resb_t);
      check_trace_bit_exact(&resb_t, &ctrl_t);
    }

    if (is_reject) {
      rejected_gradient = ctrl_t.raw_gradient;
      rejected_loss = ctrl_t.step.loss;
      overflow_peak = ctrl_t.step.fault_peak_scaled;
    }

      /* Boundary (a): save & reload across pending growth (clean_steps == 1). */
    if (attempt == SPLIT_A_AFTER_ATTEMPT) {
      const state_bits split_a = capture(&prefix_a.model, KV_HEADS);
      _Alignas(uint32_t) uint8_t wire_a[RECORD_BYTES + 2u];
      memset(wire_a, 0xa5, sizeof(wire_a));
      uint8_t *record_a = wire_a + 1u; /* unaligned wire buffer */
      CHECK(prefix_a.scaler.scale == half_scale &&
            prefix_a.scaler.clean_steps == 1u);
      CHECK(et_mp4_loss_scaler_encode_v1(&prefix_a.scaler, record_a,
                                         RECORD_BYTES) ==
            ET_MP4_LOSS_SCALER_RECORD_OK);
      CHECK(wire_a[0] == 0xa5u && wire_a[RECORD_BYTES + 1u] == 0xa5u);

      /* Build fresh model + fresh optimizer (distinct schedule/options) +
       * sentinel scaler, verify tampered reload fails cleanly, then reload. */
      resumed_a.model = create_model(&split_a, KV_HEADS, 1, 0);
      resumed_a.scaler = sentinel_scaler();
      check_distinct_models(&control.model, &resumed_a.model);
      check_distinct_models(&prefix_a.model, &resumed_a.model);
      check_negative_reloads(&resumed_a, &split_a, record_a, &prefix_a.scaler,
                             fmt);
      {
        const state_bits loaded_a = capture(&resumed_a.model, KV_HEADS);
        check_same_state(&loaded_a, &split_a);
      }
      CHECK(wire_a[0] == 0xa5u && wire_a[RECORD_BYTES + 1u] == 0xa5u);
      has_resumed_a = 1;
    }

    /* Boundary (b): save & reload across post-backoff (scale == half,
     * clean_steps == 0, completed == 2) from resumed_a. */
    if (attempt == SPLIT_B_AFTER_ATTEMPT) {
      CHECK(has_resumed_a);
      const state_bits split_b = capture(&resumed_a.model, KV_HEADS);
      _Alignas(uint32_t) uint8_t wire_b[RECORD_BYTES + 2u];
      memset(wire_b, 0xa5, sizeof(wire_b));
      uint8_t *record_b = wire_b + 1u; /* unaligned wire buffer */
      CHECK(resumed_a.scaler.scale == half_scale &&
            resumed_a.scaler.clean_steps == 0u && split_b.completed == 2u);
      CHECK(et_mp4_loss_scaler_encode_v1(&resumed_a.scaler, record_b,
                                         RECORD_BYTES) ==
            ET_MP4_LOSS_SCALER_RECORD_OK);
      CHECK(wire_b[0] == 0xa5u && wire_b[RECORD_BYTES + 1u] == 0xa5u);

      /* Exercise full negative reload suite on live trained prefix_a (which
       * holds distinct completed==1, clean_steps==1 state) with split_b /
       * record_b (completed==2, clean_steps==0), proving every tampered reload
       * leaves live trained O2 + scaler untouched before clean retry succeeds. */
      CHECK(prefix_a.scaler.clean_steps == 1u);
      check_negative_reloads(&prefix_a, &split_b, record_b, &resumed_a.scaler,
                             fmt);
      CHECK(prefix_a.scaler.clean_steps == 0u);

      resumed_b.model = create_model(&split_b, KV_HEADS, 1, 0);
      resumed_b.scaler = sentinel_scaler();
      check_distinct_models(&control.model, &resumed_b.model);
      check_distinct_models(&resumed_a.model, &resumed_b.model);
      check_negative_reloads(&resumed_b, &split_b, record_b, &resumed_a.scaler,
                             fmt);
      {
        const state_bits loaded_b = capture(&resumed_b.model, KV_HEADS);
        check_same_state(&loaded_b, &split_b);
      }
      CHECK(wire_b[0] == 0xa5u && wire_b[RECORD_BYTES + 1u] == 0xa5u);
      has_resumed_b = 1;
    }

    write_trace_entry(trace, &ctrl_t);
  }

  CHECK(has_resumed_a && has_resumed_b);
  /* 6 (control) + 1 (prefix_a) + 5 (resumed_a) + 4 (resumed_b) = 16 */
  CHECK(wrapped_plans == 16u && wrapped_updates == 16u);

  const state_bits final_ctrl = capture(&control.model, KV_HEADS);
  const state_bits final_a = capture(&resumed_a.model, KV_HEADS);
  const state_bits final_b = capture(&resumed_b.model, KV_HEADS);
  check_same_state(&final_a, &final_ctrl);
  check_same_state(&final_b, &final_ctrl);
  check_record_parity(&control.scaler, &resumed_a.scaler);
  check_record_parity(&control.scaler, &resumed_b.scaler);

  weights w_ctrl, w_a, w_b;
  memcpy(w_ctrl.data, final_ctrl.values, sizeof(final_ctrl.values));
  memcpy(w_a.data, final_a.values, sizeof(final_a.values));
  memcpy(w_b.data, final_b.values, sizeof(final_b.values));
  const double loss_ctrl =
      block_loss(mod5, KV_HEADS, &w_ctrl, x, target, NULL, NULL);
  const double loss_a =
      block_loss(mod5, KV_HEADS, &w_a, x, target, NULL, NULL);
  const double loss_b =
      block_loss(mod5, KV_HEADS, &w_b, x, target, NULL, NULL);
  CHECK(isfinite(loss_ctrl));
  CHECK(memcmp(&loss_a, &loss_ctrl, sizeof(loss_ctrl)) == 0);
  CHECK(memcmp(&loss_b, &loss_ctrl, sizeof(loss_ctrl)) == 0);
  write_bytes(trace, &loss_ctrl, sizeof(loss_ctrl));

  printf("MP4/MOD5/O2 scaler-resume %s PASS: %zu FD checks, 6 AdamW updates + "
         "1 overflow backoff (peak %.9g), bit-exact pending-growth & "
         "post-backoff save/reload parity, final loss %.9g\n",
         fmt->dtype, fd_checked, (double)overflow_peak, loss_ctrl);
}

int main(int argc, char **argv) {
  CHECK(argc == 3);
  const format *fmt = NULL;
  for (size_t i = 0; i < ARRAY_COUNT(formats); ++i)
    if (strcmp(argv[1], formats[i].dtype) == 0)
      fmt = &formats[i];
  CHECK(fmt != NULL);
  FILE *trace = fopen(argv[2], "wb");
  CHECK(trace != NULL);

  et_kernel_runtime *mod5 = discover_mod5();
  et_kernel_runtime *mp4 = NULL;
  et_kernel_error error;
  CHECK(et_kernel_runtime_discover(resolve_mp4, NULL, &mp4, &error) == 0);
  run_scaler_resume_suite(mod5, mp4, fmt, trace);
  CHECK(fclose(trace) == 0);
  et_kernel_runtime_destroy(mp4);
  et_kernel_runtime_destroy(mod5);
  return EXIT_SUCCESS;
}
