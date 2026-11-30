#define _POSIX_C_SOURCE 200809L
#define main mod5_training_smoke_main
#include "../mod5/test_mod5_training_smoke.c"
#undef main

#include "eshkol_transformer/dist5_collectives_abi.h"
#include "o2_optimizer_internal.h"

#include <errno.h>
#include <fenv.h>
#include <float.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

enum {
  WORLD = 2,
  EXTREME_WORLD = 3,
  TIMEOUT_MS = 2000,
  UPDATE_COUNT = 4,
  REJECT_AFTER_STEP = 2,
  MAX_PARAMETER_ELEMENTS = WIDTH * WIDTH,
  ACTIVE_PARAMS = 400,
  PACKED_COUNT = 1 + ACTIVE_PARAMS,
  MOMENT_COUNT = 2,
  OPTION_COUNT = ET_O2_OPTION_WEIGHT_DECAY + 1
};

static const size_t KV_HEADS = 2;
static const unsigned masks[UPDATE_COUNT][WORLD] = {
    {0x15, 0x3e}, {0x3f, 0}, {0, 0x3f}, {0x20, 0x37}};

static const uint32_t run_options[OPTION_COUNT] = {
    0x3c800000u, /* learning rate 0.015625 */
    0x3f600000u, /* beta1 0.875 */
    0x3f780000u, /* beta2 0.96875 */
    0x35800000u, /* epsilon 2^-20 */
    0x3c800000u, /* weight decay 0.015625 */
};

typedef struct parameter_shape {
  size_t rank;
  uint64_t extents[2];
} parameter_shape;

typedef struct live_model {
  et_f32_parameter *parameters[PARAMETERS];
  et_o2_optimizer *optimizer;
} live_model;

typedef struct state_bits {
  uint32_t values[PARAMETERS][MAX_PARAMETER_ELEMENTS];
  uint32_t moments[PARAMETERS][MOMENT_COUNT][MAX_PARAMETER_ELEMENTS];
  uint32_t options[PARAMETERS][OPTION_COUNT];
  uint64_t completed;
  uint32_t schedule_factor;
  uint32_t pad;
} state_bits;

_Static_assert(sizeof(state_bits) % sizeof(int64_t) == 0,
               "state_bits must be 8-byte divisible for broadcast check");

static size_t active_param_count(void) {
  size_t total = 0;
  for (size_t p = 0; p < PARAMETERS; ++p)
    total += param_size(p, KV_HEADS);
  return total;
}

static parameter_shape model_shape(size_t parameter) {
  if (parameter >= GAMMA1)
    return (parameter_shape){1, {WIDTH, 0}};
  return (parameter_shape){2, {param_size(parameter, KV_HEADS) / WIDTH, WIDTH}};
}

static et_f32_tensor *new_tensor(parameter_shape shape, const uint32_t *bits,
                                 size_t count) {
  et_f32_tensor *tensor = NULL;
  CHECK(et_f32_tensor_create_v1(shape.rank, shape.extents, &tensor, NULL) == 0);
  CHECK(et_f32_tensor_copy_bits_from_v1(tensor, bits, count, NULL) == 0);
  return tensor;
}

static void initial_values(uint32_t values[PARAMETERS][MAX_PARAMETER_ELEMENTS]) {
  memset(values, 0, PARAMETERS * MAX_PARAMETER_ELEMENTS * sizeof(uint32_t));
  for (size_t p = 0; p < PARAMETERS; ++p)
    for (size_t i = 0; i < param_size(p, KV_HEADS); ++i) {
      const int seed = (int)((p * 29u + i * 11u + i / 5u) % 37u) - 18;
      const float value = (p >= GAMMA1 ? 1.0f : 0.0f) + (float)seed * 0x1p-7f;
      memcpy(&values[p][i], &value, sizeof(value));
    }
}

static live_model
create_model(const uint32_t values[PARAMETERS][MAX_PARAMETER_ELEMENTS]) {
  live_model model = {0};
  et_o2_optimizer_builder *builder = NULL;
  CHECK(et_o2_optimizer_builder_create_v1(
            PARAMETERS, ET_O2_CLIP_GLOBAL_L2, 0x3f800000u, /* clip max 1.0 */
            ET_O2_SCHEDULE_LINEAR, 2, UPDATE_COUNT, 0x3e800000u, /* min 0.25 */
            &builder, NULL) == 0);
  for (size_t p = 0; p < PARAMETERS; ++p) {
    const parameter_shape shape = model_shape(p);
    et_f32_tensor *initial =
        new_tensor(shape, values[p], param_size(p, KV_HEADS));
    CHECK(et_f32_parameter_create_v1(initial, &model.parameters[p], NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&initial, NULL) == 0);
    CHECK(et_f32_parameter_bind_identity_v1(model.parameters[p],
                                            model.parameters[p], NULL) == 0);
    uint32_t options[OPTION_COUNT];
    for (size_t option = 0; option < OPTION_COUNT; ++option)
      options[option] = run_options[option] + (uint32_t)p * 0x4000u;
    CHECK(et_o2_optimizer_builder_set_v1(
              builder, p, model.parameters[p], model.parameters[p],
              options[ET_O2_OPTION_LEARNING_RATE], options[ET_O2_OPTION_BETA1],
              options[ET_O2_OPTION_BETA2], options[ET_O2_OPTION_EPSILON],
              options[ET_O2_OPTION_WEIGHT_DECAY], NULL) == 0);
  }
  CHECK(et_o2_optimizer_builder_finish_v1(&builder, &model.optimizer, NULL) ==
        0);
  return model;
}

static void copy_values(const live_model *model,
                        uint32_t values[PARAMETERS][MAX_PARAMETER_ELEMENTS]) {
  memset(values, 0, PARAMETERS * MAX_PARAMETER_ELEMENTS * sizeof(uint32_t));
  for (size_t p = 0; p < PARAMETERS; ++p) {
    et_f32_tensor *clone = NULL;
    CHECK(et_f32_parameter_value_snapshot_v1(model->parameters[p], &clone,
                                             NULL) == 0);
    CHECK(et_f32_tensor_copy_bits_to_v1(clone, values[p],
                                        param_size(p, KV_HEADS), NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&clone, NULL) == 0);
  }
}

static void read_weights(const live_model *model, weights *out) {
  uint32_t values[PARAMETERS][MAX_PARAMETER_ELEMENTS];
  copy_values(model, values);
  memcpy(out->data, values, sizeof(out->data));
}

static state_bits capture_state(const live_model *model) {
  state_bits result = {0};
  et_o2_optimizer_state *snapshot = NULL;
  size_t entries = 0;
  copy_values(model, result.values);
  CHECK(et_o2_optimizer_state_snapshot_v1(model->optimizer, &snapshot, NULL) ==
        0);
  CHECK(et_o2_optimizer_state_entry_count_v1(snapshot, &entries, NULL) == 0);
  CHECK(entries == PARAMETERS);
  CHECK(et_o2_optimizer_state_completed_updates_v1(snapshot, &result.completed,
                                                   NULL) == 0);
  CHECK(et_o2_optimizer_schedule_factor_bits_v1(
            model->optimizer, &result.schedule_factor, NULL) == 0);
  for (size_t p = 0; p < PARAMETERS; ++p) {
    for (uint32_t moment = 0; moment < MOMENT_COUNT; ++moment)
      CHECK(et_o2_optimizer_state_copy_moment_bits_v1(
                snapshot, p, moment, result.moments[p][moment],
                param_size(p, KV_HEADS), NULL) == 0);
    for (uint32_t option = 0; option < OPTION_COUNT; ++option)
      CHECK(et_o2_optimizer_state_option_bits_v1(
                snapshot, p, option, &result.options[p][option], NULL) == 0);
  }
  CHECK(et_o2_optimizer_state_release_v1(snapshot, NULL) == 0);
  return result;
}

static void check_same_state(const state_bits *actual,
                             const state_bits *expected) {
  CHECK(memcmp(actual->values, expected->values, sizeof(actual->values)) == 0);
  CHECK(memcmp(actual->moments, expected->moments, sizeof(actual->moments)) ==
        0);
  CHECK(memcmp(actual->options, expected->options, sizeof(actual->options)) ==
        0);
  CHECK(actual->completed == expected->completed);
  CHECK(actual->schedule_factor == expected->schedule_factor);
}

static void check_close_state(const state_bits *actual,
                              const state_bits *expected) {
  CHECK(actual->completed == expected->completed);
  CHECK(actual->schedule_factor == expected->schedule_factor);
  CHECK(memcmp(actual->options, expected->options, sizeof(actual->options)) ==
        0);
  for (size_t p = 0; p < PARAMETERS; ++p) {
    for (size_t i = 0; i < param_size(p, KV_HEADS); ++i) {
      float a, b;
      memcpy(&a, &actual->values[p][i], sizeof(a));
      memcpy(&b, &expected->values[p][i], sizeof(b));
      check_close(a, b, 1e-6, 1e-5);
      for (size_t m = 0; m < MOMENT_COUNT; ++m) {
        memcpy(&a, &actual->moments[p][m][i], sizeof(a));
        memcpy(&b, &expected->moments[p][m][i], sizeof(b));
        check_close(a, b, 1e-6, 1e-5);
      }
    }
  }
}

static void apply_o2_step(const live_model *model,
                          const float *flat_gradients) {
  et_f32_tensor *numerators[PARAMETERS] = {0};
  et_f32_gradient_contribution_v1 contributions[PARAMETERS];
  size_t offset = 0;
  for (size_t p = 0; p < PARAMETERS; ++p) {
    const size_t count = param_size(p, KV_HEADS);
    uint32_t words[MAX_PARAMETER_ELEMENTS];
    memcpy(words, flat_gradients + offset, count * sizeof(words[0]));
    offset += count;
    numerators[p] = new_tensor(model_shape(p), words, count);
    contributions[p] = (et_f32_gradient_contribution_v1){
        .struct_size = sizeof(contributions[p]),
        .destination = model->parameters[p],
        .weighted_numerator = numerators[p],
        .expected_ordinal = 0,
    };
  }
  CHECK(offset == ACTIVE_PARAMS);
  et_f32_gradient_plan *plan = NULL;
  CHECK(et_f32_gradient_plan_prepare_v1(PARAMETERS, contributions, 0x3f800000u,
                                        &plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_commit_v1(plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_release_v1(&plan, NULL) == 0);
  for (size_t p = 0; p < PARAMETERS; ++p)
    CHECK(et_f32_tensor_destroy_v1(&numerators[p], NULL) == 0);
  CHECK(et_o2_optimizer_step_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_zero_grad_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
        0);
}

static void batch(unsigned rank, float *x, float *target) {
  for (size_t i = 0; i < ELEMENTS; ++i) {
    const float base = (float)((int)((i * 7u + i / 5u) % 31u) - 15) * 0x1p-5f;
    x[i] = base + (float)rank * (float)((int)(i % 5u) - 2) * 0x1p-6f;
    target[i] = 0.65f * base +
                (float)((int)((i * 3u) % 13u) - 6) * 0x1p-6f +
                (float)rank * (float)((int)(i % 3u) - 1) * 0x1p-5f;
  }
}

static unsigned effective_tokens(unsigned mask) {
  unsigned count = 0;
  for (size_t token = 0; token < ROWS; ++token)
    count += (mask >> token) & 1u;
  return count;
}

static double serial_objective(const et_kernel_runtime *runtime, weights *model,
                               const unsigned *mask) {
  double sum = 0.0;
  unsigned count = 0;
  for (unsigned rank = 0; rank < WORLD; ++rank) {
    float x[ELEMENTS], target[ELEMENTS];
    activations a;
    batch(rank, x, target);
    block_forward(runtime, KV_HEADS, model, x, &a);
    for (size_t token = 0; token < ROWS; ++token) {
      if (((mask[rank] >> token) & 1u) == 0)
        continue;
      ++count;
      for (size_t d = 0; d < WIDTH; ++d) {
        const size_t i = token * WIDTH + d;
        const double delta = (double)a.output[i] - target[i];
        sum += 0.5 * delta * delta;
      }
    }
  }
  CHECK(count > 0);
  return sum / (count * WIDTH);
}

static double masked_gradient(const et_kernel_runtime *runtime, weights *model,
                              unsigned rank, unsigned mask, weights *gradient) {
  float x[ELEMENTS], target[ELEMENTS], dx[ELEMENTS];
  activations a;
  batch(rank, x, target);
  block_forward(runtime, KV_HEADS, model, x, &a);
  for (size_t token = 0; token < ROWS; ++token)
    if (((mask >> token) & 1u) == 0)
      memcpy(target + token * WIDTH, a.output + token * WIDTH,
             WIDTH * sizeof(float));
  const double loss =
      block_loss(runtime, KV_HEADS, model, x, target, gradient, dx);
  CHECK(isfinite(loss));
  for (size_t i = 0; i < ELEMENTS; ++i)
    CHECK(isfinite(dx[i]));
  return loss;
}

static void pack_local_mean(const et_kernel_runtime *runtime, weights *model,
                            unsigned rank, unsigned mask,
                            float packed[PACKED_COUNT]) {
  memset(packed, 0, PACKED_COUNT * sizeof(float));
  const unsigned local_count = effective_tokens(mask);
  if (local_count == 0)
    return;
  weights local;
  const double loss = masked_gradient(runtime, model, rank, mask, &local);
  packed[0] = (float)(loss * ROWS / local_count);
  size_t offset = 1;
  for (size_t p = 0; p < PARAMETERS; ++p)
    for (size_t i = 0; i < param_size(p, KV_HEADS); ++i)
      packed[offset++] = local.data[p][i] * ((float)ROWS / local_count);
  CHECK(offset == PACKED_COUNT);
}

static void check_numerical_gradients(const et_kernel_runtime *runtime,
                                      weights *model, const unsigned *mask,
                                      const float *synced_mean,
                                      const float *unpartitioned_mean) {
  size_t offset = 1;
  for (size_t p = 0; p < PARAMETERS; ++p) {
    const size_t size = param_size(p, KV_HEADS);
    const size_t i = size / 2;
    float *value = &model->data[p][i];
    const float original = *value, step = 0x1p-9f;
    *value = original + step;
    const double plus = serial_objective(runtime, model, mask);
    *value = original - step;
    const double minus = serial_objective(runtime, model, mask);
    *value = original;
    const double fd = (plus - minus) / (2.0 * step);
    check_close(unpartitioned_mean[offset + i], fd, 2e-7, 0.004);
    check_close(synced_mean[offset + i], fd, 2e-7, 0.004);
    offset += size;
  }
  CHECK(offset == PACKED_COUNT);
}

enum rejection {
  NONFINITE_OBJECTIVE,
  NONFINITE_GRADIENT,
  EMPTY_WORLD,
  NEGATIVE_COUNT,
  COUNT_OVERFLOW,
  ZERO_COUNT,
  OVERSIZED_COUNT,
  NULL_INPUT,
  NULL_OUTPUT,
  NULL_GLOBAL_COUNT,
  PARTIAL_ALIAS,
  OUTPUT_COUNT_OVERLAP,
  REJECTION_CASES
};

static void check_recoverable_rejections(et_dist5_comm_t *comm, unsigned rank,
                                         const live_model *dist_model) {
  const state_bits before = capture_state(dist_model);
  for (enum rejection test = NONFINITE_OBJECTIVE; test < REJECTION_CASES;
       ++test) {
    int64_t local_count = 1, total = -7;
    _Alignas(int64_t) float mean[4] = {17.0f, -19.0f, 23.0f, 29.0f};
    float packed[2] = {3.0f, 0.5f};
    const float *input = packed;
    float *output = mean;
    int64_t *count_out = &total;
    size_t count = 2;
    et_dist5_status_t expected = ET_DIST5_ERR_INVALID_ARG;
    if (test == EMPTY_WORLD)
      local_count = 0;
    if (test == NONFINITE_OBJECTIVE || test == NONFINITE_GRADIENT)
      expected = ET_DIST5_ERR_NONFINITE;
    if (rank == 1) {
      switch (test) {
      case NONFINITE_OBJECTIVE: packed[0] = NAN; break;
      case NONFINITE_GRADIENT: packed[1] = INFINITY; break;
      case NEGATIVE_COUNT: local_count = -1; break;
      case COUNT_OVERFLOW: local_count = INT64_MAX; break;
      case ZERO_COUNT: count = 0; break;
      case OVERSIZED_COUNT:
        count = ET_DIST5_MAX_BUFFER_BYTES / sizeof(float) + 1;
        break;
      case NULL_INPUT: input = NULL; break;
      case NULL_OUTPUT: output = NULL; break;
      case NULL_GLOBAL_COUNT: count_out = NULL; break;
      case PARTIAL_ALIAS: input = mean + 1; break;
      case OUTPUT_COUNT_OVERLAP: count_out = (int64_t *)(void *)mean; break;
      default: break;
      }
    }
    CHECK(et_dist5_weighted_sync_f32(comm, local_count, input, count, output,
                                     count_out, 20, TIMEOUT_MS) == expected);
    CHECK(mean[0] == 17.0f && mean[1] == -19.0f && mean[2] == 23.0f &&
          mean[3] == 29.0f && total == -7);
    const state_bits after = capture_state(dist_model);
    check_same_state(&after, &before);
    CHECK(et_o2_optimizer_require_absent_gradients_v1(dist_model->optimizer,
                                                      NULL) == 0);

    /* Confirm communicator recovery via exact INT64_MAX count & in-place IO. */
    float in_place[2] = {2.0f, FLT_MAX};
    const int64_t valid_count = rank == 0 ? INT64_MAX - 3 : 3;
    CHECK(et_dist5_weighted_sync_f32(comm, valid_count, in_place, 2, in_place,
                                     &total, 21, TIMEOUT_MS) == ET_DIST5_OK);
    CHECK(total == INT64_MAX && in_place[0] == 2.0f && in_place[1] == FLT_MAX);
  }
}

static void training(et_dist5_comm_t *comm, unsigned rank) {
  CHECK(active_param_count() == ACTIVE_PARAMS);
  et_kernel_runtime *runtime = discover_mod5();
  uint32_t init[PARAMETERS][MAX_PARAMETER_ELEMENTS];
  initial_values(init);

  const live_model dist_model = create_model(init);
  const live_model serial_weighted = create_model(init);
  const live_model serial_unpart = create_model(init);

  for (size_t step = 0; step < UPDATE_COUNT; ++step) {
    weights dist_w, sw_w, su_w;
    read_weights(&dist_model, &dist_w);
    read_weights(&serial_weighted, &sw_w);
    read_weights(&serial_unpart, &su_w);

    const unsigned local_count = effective_tokens(masks[step][rank]);
    const unsigned n0 = effective_tokens(masks[step][0]);
    const unsigned n1 = effective_tokens(masks[step][1]);
    const unsigned total = n0 + n1;

    /* Distributed local forward/backward and masked-token weighted sync. */
    float packed[PACKED_COUNT];
    pack_local_mean(runtime, &dist_w, rank, masks[step][rank], packed);
    float synced[PACKED_COUNT];
    int64_t global_count = -1;
    if (rank != 0)
      CHECK(fesetround(FE_UPWARD) == 0);
    const et_dist5_status_t status = et_dist5_weighted_sync_f32(
        comm, local_count, local_count == 0 ? NULL : packed, PACKED_COUNT,
        synced, &global_count, 10 + step, TIMEOUT_MS);
    CHECK(fegetround() == (rank == 0 ? FE_TONEAREST : FE_UPWARD));
    CHECK(fesetround(FE_TONEAREST) == 0);
    CHECK(status == ET_DIST5_OK && global_count == (int64_t)total);

    /* Exact serial weighted-microbatch reference. */
    float p0[PACKED_COUNT], p1[PACKED_COUNT], expected_weighted[PACKED_COUNT];
    pack_local_mean(runtime, &sw_w, 0, masks[step][0], p0);
    pack_local_mean(runtime, &sw_w, 1, masks[step][1], p1);
    for (size_t i = 0; i < PACKED_COUNT; ++i) {
      const double num =
          (n0 ? (double)p0[i] * (double)n0 : 0.0) +
          (n1 ? (double)p1[i] * (double)n1 : 0.0);
      expected_weighted[i] = (float)(num / (double)total);
    }
    CHECK(memcmp(synced, expected_weighted, sizeof(synced)) == 0);

    /* Direct unpartitioned serial masked-token reference. */
    const double before_dist = serial_objective(runtime, &dist_w, masks[step]);
    const double before_unpart = serial_objective(runtime, &su_w, masks[step]);
    weights raw[WORLD];
    for (unsigned r = 0; r < WORLD; ++r)
      (void)masked_gradient(runtime, &su_w, r, masks[step][r], &raw[r]);
    float unpart_mean[PACKED_COUNT] = {(float)before_unpart};
    size_t offset = 1;
    for (size_t p = 0; p < PARAMETERS; ++p)
      for (size_t i = 0; i < param_size(p, KV_HEADS); ++i)
        unpart_mean[offset++] =
            (float)(((double)raw[0].data[p][i] + raw[1].data[p][i]) * ROWS /
                    total);
    CHECK(offset == PACKED_COUNT);

    if (step == 0)
      check_numerical_gradients(runtime, &su_w, masks[step], synced,
                                unpart_mean);
    for (size_t i = 0; i < PACKED_COUNT; ++i)
      check_close(synced[i], unpart_mean[i], 1e-6, 1e-5);

    /* Commit synchronized gradients via I2 gradient plan -> O2 AdamW step. */
    apply_o2_step(&dist_model, synced + 1);
    apply_o2_step(&serial_weighted, expected_weighted + 1);
    apply_o2_step(&serial_unpart, unpart_mean + 1);

    const state_bits actual = capture_state(&dist_model);
    const state_bits expected_sw = capture_state(&serial_weighted);
    const state_bits expected_su = capture_state(&serial_unpart);
    CHECK(actual.completed == step + 1);
    check_same_state(&actual, &expected_sw);
    check_close_state(&actual, &expected_su);

    /* Verify strict objective decrease after O2 AdamW update. */
    read_weights(&dist_model, &dist_w);
    CHECK(serial_objective(runtime, &dist_w, masks[step]) < before_dist);

    /* Verify byte-identical rank replicas (weights, moments, options, step). */
    state_bits replica = actual;
    CHECK(et_dist5_broadcast(comm, &replica,
                             sizeof(replica) / sizeof(int64_t), ET_DIST5_I64, 0,
                             100 + step, TIMEOUT_MS) == ET_DIST5_OK);
    CHECK(memcmp(&replica, &actual, sizeof(replica)) == 0);

    /* Mid-training recoverable rejection suite must leave O2 state untouched. */
    if (step + 1 == REJECT_AFTER_STEP)
      check_recoverable_rejections(comm, rank, &dist_model);
  }

  /* Confirm nonzero AdamW moment activity across all 9 MOD5 parameters. */
  const state_bits final_state = capture_state(&dist_model);
  CHECK(final_state.completed == UPDATE_COUNT);
  for (size_t p = 0; p < PARAMETERS; ++p)
    for (size_t m = 0; m < MOMENT_COUNT; ++m) {
      uint32_t activity = 0;
      for (size_t i = 0; i < param_size(p, KV_HEADS); ++i)
        activity |= final_state.moments[p][m][i] & 0x7fffffffu;
      CHECK(activity != 0);
    }

  et_kernel_runtime_destroy(runtime);
}

enum group {
  TRAINING,
  MISMATCH_COUNT,
  MISMATCH_KIND_SGD,
  MISMATCH_KIND_BARRIER,
  MISMATCH_TAG,
  EXTREME_RANGE
};

static void mismatch(et_dist5_comm_t *comm, unsigned rank, enum group group) {
  float input[3] = {1.0f, 2.0f, 3.0f};
  float mean[3] = {-1.0f, -2.0f, -3.0f};
  float parameter = 4.0f;
  int64_t total = -1;
  et_dist5_status_t status;
  if (group == MISMATCH_COUNT) {
    status = et_dist5_weighted_sync_f32(comm, 1, input, rank == 0 ? 2 : 3, mean,
                                        &total, 30, TIMEOUT_MS);
  } else if (group == MISMATCH_KIND_SGD) {
    status = rank == 0
                 ? et_dist5_weighted_sync_f32(comm, 1, input, 2, mean, &total,
                                              31, TIMEOUT_MS)
                 : et_dist5_weighted_sgd_f32(comm, 1, input, 1, 0.5f,
                                             &parameter, mean, &total, 31,
                                             TIMEOUT_MS);
  } else if (group == MISMATCH_KIND_BARRIER) {
    /* Even with an invalid local_count on rank 0, kind mismatch is fatal. */
    status = rank == 0
                 ? et_dist5_weighted_sync_f32(comm, -1, input, 2, mean, &total,
                                              32, TIMEOUT_MS)
                 : et_dist5_barrier(comm, 32, TIMEOUT_MS);
  } else {
    status = et_dist5_weighted_sync_f32(comm, 1, input, 2, mean, &total,
                                        rank == 0 ? 50 : 51, TIMEOUT_MS);
  }
  CHECK(status == ET_DIST5_ERR_MISMATCH);
  CHECK(parameter == 4.0f && mean[0] == -1.0f && mean[1] == -2.0f &&
        mean[2] == -3.0f && total == -1);
  CHECK(et_dist5_barrier(comm, 60, TIMEOUT_MS) == ET_DIST5_ERR_MISMATCH);
}

static void extreme_range(et_dist5_comm_t *comm, unsigned rank) {
  const int64_t counts[EXTREME_WORLD] = {83, 8, 21};
  float input[2] = {FLT_MAX, -FLT_MAX};
  float output[2] = {-1.0f, -1.0f};
  int64_t total = -1;
  CHECK(et_dist5_weighted_sync_f32(comm, counts[rank], input, 2, output, &total,
                                   40, TIMEOUT_MS) == ET_DIST5_OK);
  CHECK(output[0] == FLT_MAX && output[1] == -FLT_MAX && total == 112);

  input[0] = FLT_TRUE_MIN;
  input[1] = -FLT_TRUE_MIN;
  CHECK(et_dist5_weighted_sync_f32(
            comm, rank == 0 ? 0 : 1, rank == 0 ? NULL : input, 2, output,
            &total, 41, TIMEOUT_MS) == ET_DIST5_OK);
  CHECK(output[0] == FLT_TRUE_MIN && output[1] == -FLT_TRUE_MIN && total == 2);

  double value = 1.0, result = -1.0;
  CHECK(et_dist5_allreduce(comm, &value, &result, 1, 3u, ET_DIST5_SUM, 42,
                           TIMEOUT_MS) == ET_DIST5_ERR_INVALID_ARG);
  CHECK(result == -1.0);
}

static void check_world_one(void) {
  float input[2] = {1.5f, -2.5f}, output[2] = {9.0f, 10.0f};
  int64_t total = -1;
  CHECK(et_dist5_weighted_sync_f32(NULL, 1, input, 2, output, &total, 0,
                                   TIMEOUT_MS) == ET_DIST5_ERR_INVALID_ARG);
  CHECK(output[0] == 9.0f && output[1] == 10.0f && total == -1);

  et_dist5_comm_t *comm = NULL;
  CHECK(et_dist5_comm_create(ET_DIST5_ABI_MAJOR, ET_DIST5_ABI_MINOR + 1, 0, 1,
                             NULL, 0, &comm) == ET_DIST5_ERR_INVALID_ARG);
  CHECK(comm == NULL);
  for (uint32_t minor = 0; minor <= ET_DIST5_ABI_MINOR; ++minor) {
    CHECK(et_dist5_comm_create(ET_DIST5_ABI_MAJOR, minor, 0, 1, NULL, 0,
                               &comm) == ET_DIST5_OK);
    CHECK(et_dist5_weighted_sync_f32(comm, 1, input, 2, output, &total, 0, 0) ==
          ET_DIST5_ERR_INVALID_ARG);
    CHECK(et_dist5_weighted_sync_f32(comm, 0, NULL, 2, output, &total, 1,
                                     TIMEOUT_MS) == ET_DIST5_ERR_INVALID_ARG);
    CHECK(output[0] == 9.0f && output[1] == 10.0f && total == -1);
    CHECK(et_dist5_weighted_sync_f32(comm, 4, input, 2, output, &total, 2,
                                     TIMEOUT_MS) == ET_DIST5_OK);
    CHECK(output[0] == 1.5f && output[1] == -2.5f && total == 4);
    output[0] = 9.0f;
    output[1] = 10.0f;
    total = -1;
    et_dist5_comm_destroy(comm);
  }
}

static void rank_run(enum group group, unsigned rank, unsigned world,
                     const int *fds, size_t fd_count) {
  alarm(15);
  et_dist5_comm_t *comm = NULL;
  const uint32_t minor =
      group == MISMATCH_KIND_BARRIER && rank == 1 ? 0 : ET_DIST5_ABI_MINOR;
  CHECK(et_dist5_comm_create(ET_DIST5_ABI_MAJOR, minor, rank, world, fds,
                             fd_count, &comm) == ET_DIST5_OK);
  for (size_t i = 0; i < fd_count; ++i)
    CHECK(close(fds[i]) == 0);
  if (group == TRAINING)
    training(comm, rank);
  else if (group == EXTREME_RANGE)
    extreme_range(comm, rank);
  else
    mismatch(comm, rank, group);
  et_dist5_comm_destroy(comm);
}

static void spawn_group(enum group group, unsigned world) {
  int sockets[EXTREME_WORLD - 1][2];
  for (unsigned i = 0; i + 1 < world; ++i)
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets[i]) == 0);
  pid_t child[EXTREME_WORLD] = {0};
  for (unsigned rank = 0; rank < world; ++rank) {
    child[rank] = fork();
    if (child[rank] < 0) {
      for (unsigned prior = 0; prior < rank; ++prior) {
        (void)kill(child[prior], SIGKILL);
        (void)waitpid(child[prior], NULL, 0);
      }
      CHECK(child[rank] >= 0);
    }
    if (child[rank] == 0) {
      int fds[EXTREME_WORLD - 1];
      size_t fd_count = 0;
      for (unsigned r = 1; r < world; ++r)
        for (unsigned peer_end = 0; peer_end < 2; ++peer_end) {
          int fd = sockets[r - 1][peer_end];
          if (rank == (peer_end == 0 ? 0 : r))
            fds[fd_count++] = fd;
          else
            CHECK(close(fd) == 0);
        }
      rank_run(group, rank, world, fds, fd_count);
      exit(EXIT_SUCCESS);
    }
  }
  for (unsigned i = 0; i + 1 < world; ++i) {
    CHECK(close(sockets[i][0]) == 0);
    CHECK(close(sockets[i][1]) == 0);
  }
  int passed = 1;
  for (unsigned rank = 0; rank < world; ++rank) {
    int status;
    pid_t waited;
    do {
      waited = waitpid(child[rank], &status, 0);
    } while (waited < 0 && errno == EINTR);
    CHECK(waited == child[rank]);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      fprintf(stderr, "weighted O2 group %d rank %u failed (status %#x)\n",
              group, rank, status);
      passed = 0;
    }
  }
  CHECK(passed);
}

int main(void) {
  check_world_one();
  spawn_group(TRAINING, WORLD);
  spawn_group(MISMATCH_COUNT, WORLD);
  spawn_group(MISMATCH_KIND_SGD, WORLD);
  spawn_group(MISMATCH_KIND_BARRIER, WORLD);
  spawn_group(MISMATCH_TAG, WORLD);
  spawn_group(EXTREME_RANGE, EXTREME_WORLD);
  puts("DIST5 weighted sync + O2 AdamW: PASS (4 MOD5/I2/O2 updates, 9 finite "
       "differences, 12 mid-training O2-preserving rejections/recoveries, 4 "
       "protocol mismatches, 2 range regressions and W=1 ABI checks)");
  return 0;
}
