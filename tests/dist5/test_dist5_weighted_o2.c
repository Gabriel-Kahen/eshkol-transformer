#define _POSIX_C_SOURCE 200809L
#define main mod5_training_smoke_main
#include "../mod5/test_mod5_training_smoke.c"
#undef main

#include "../mod5/mod5_o2_fixture.h"
#include "eshkol_transformer/dist5_collectives_abi.h"

#include <errno.h>
#include <fenv.h>
#include <float.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#pragma STDC FENV_ACCESS ON

enum {
  WORLD = 3,
  ACCEPTED_UPDATES = 4,
  REJECT_INDEX = 2,
  REJECT_CASES = 4,
  TIMEOUT_MS = 5000,
  PARAMS = PARAMETERS * WIDTH * WIDTH
};

enum reject_case {
  REJECT_NONFINITE_GRAD = 0,
  REJECT_ZERO_TOTAL_TOKENS = 1,
  REJECT_NEGATIVE_LOCAL_COUNT = 2,
  REJECT_ZERO_PARAM_COUNT = 3
};

static const size_t KV_HEADS = 2;
/* Positive finite rate passed to DIST5 ABI 1.1 staged SGD shadow buffer;
 * O2 AdamW owns the real parameter update on every rank. */
static const float SHADOW_RATE = 0x1p-16f;

/* Unequal per-rank active token masks across 6 tokens/rank (BATCHES=2, TOKENS=3):
 *   step 0: (2, 5, 1) -> total 8
 *   step 1: (3, 0, 4) -> total 7 (rank 1 exercises zero effective tokens / NULL input)
 *   step 2: (1, 2, 3) -> total 6
 *   step 3: (4, 1, 2) -> total 7
 */
static const unsigned STEP_MASKS[ACCEPTED_UPDATES][WORLD] = {
    {0x05u, 0x3eu, 0x10u},
    {0x15u, 0x00u, 0x27u},
    {0x08u, 0x12u, 0x34u},
    {0x33u, 0x04u, 0x21u},
};
static const unsigned EXPECTED_COUNTS[ACCEPTED_UPDATES][WORLD] = {
    {2u, 5u, 1u},
    {3u, 0u, 4u},
    {1u, 2u, 3u},
    {4u, 1u, 2u},
};
static const unsigned FULL_MASKS[WORLD] = {0x3fu, 0x3fu, 0x3fu};

typedef struct wrap_counts {
  unsigned prepares;
  unsigned commits;
  unsigned steps;
} wrap_counts;

static wrap_counts wrap_state = {0, 0, 0};

int32_t __real_et_f32_gradient_plan_prepare_v1(
    size_t, const et_f32_gradient_contribution_v1 *, uint32_t,
    et_f32_gradient_plan **, et_f32_tensor_error *);
int32_t __wrap_et_f32_gradient_plan_prepare_v1(
    size_t count, const et_f32_gradient_contribution_v1 *rows, uint32_t weight,
    et_f32_gradient_plan **plan, et_f32_tensor_error *error) {
  ++wrap_state.prepares;
  return __real_et_f32_gradient_plan_prepare_v1(count, rows, weight, plan, error);
}

int32_t __real_et_f32_gradient_plan_commit_v1(et_f32_gradient_plan *,
                                              et_f32_tensor_error *);
int32_t __wrap_et_f32_gradient_plan_commit_v1(et_f32_gradient_plan *plan,
                                              et_f32_tensor_error *error) {
  ++wrap_state.commits;
  return __real_et_f32_gradient_plan_commit_v1(plan, error);
}

int32_t __real_et_o2_optimizer_step_v1(et_o2_optimizer *, et_o2_error_v1 *);
int32_t __wrap_et_o2_optimizer_step_v1(et_o2_optimizer *optimizer,
                                       et_o2_error_v1 *error) {
  ++wrap_state.steps;
  return __real_et_o2_optimizer_step_v1(optimizer, error);
}

static wrap_counts wrap_diff(wrap_counts after, wrap_counts before) {
  return (wrap_counts){
      after.prepares - before.prepares,
      after.commits - before.commits,
      after.steps - before.steps,
  };
}

typedef struct step_record {
  int64_t global_count;
  float global_mean[PARAMS + 1];
  state_bits state;
  wrap_counts delta;
  double masked_loss_before;
  double masked_loss_after;
  double full_loss_after;
} step_record;

typedef struct reject_record {
  et_dist5_status_t status;
  wrap_counts delta;
  state_bits state_after;
} reject_record;

typedef struct rank_report {
  unsigned rank;
  double full_loss_initial;
  step_record accepted[ACCEPTED_UPDATES];
  reject_record rejected[REJECT_CASES];
  wrap_counts total_wraps;
} rank_report;

static void initial_weights(weights *model) {
  memset(model, 0, sizeof(*model));
  for (size_t p = 0; p < PARAMETERS; ++p)
    for (size_t i = 0; i < param_size(p, KV_HEADS); ++i) {
      const int seed = (int)((p * 29u + i * 11u + i / 5u) % 37u) - 18;
      model->data[p][i] = (p >= GAMMA1 ? 1.0f : 0.0f) + (float)seed * 0x1p-7f;
    }
}

static void rank_batch(unsigned rank, float *x, float *target) {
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
                               const unsigned *masks) {
  double sum = 0.0;
  unsigned count = 0;
  for (unsigned rank = 0; rank < WORLD; ++rank) {
    float x[ELEMENTS], target[ELEMENTS];
    activations a;
    rank_batch(rank, x, target);
    block_forward(runtime, KV_HEADS, model, x, &a);
    for (size_t token = 0; token < ROWS; ++token) {
      if (((masks[rank] >> token) & 1u) == 0)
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
  rank_batch(rank, x, target);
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
                            int64_t *local_count_out, float packed[PARAMS + 1]) {
  memset(packed, 0, (PARAMS + 1) * sizeof(packed[0]));
  const unsigned local_count = effective_tokens(mask);
  *local_count_out = (int64_t)local_count;
  if (local_count == 0)
    return;
  weights local;
  const double loss = masked_gradient(runtime, model, rank, mask, &local);
  packed[0] = (float)(loss * (double)ROWS / (double)local_count);
  for (size_t p = 0; p < PARAMETERS; ++p)
    for (size_t i = 0; i < param_size(p, KV_HEADS); ++i)
      packed[1 + p * WIDTH * WIDTH + i] =
          local.data[p][i] * ((float)ROWS / (float)local_count);
}

static void unpack_gradient(const float global_mean[PARAMS + 1],
                            weights *gradient) {
  memset(gradient, 0, sizeof(*gradient));
  for (size_t p = 0; p < PARAMETERS; ++p)
    for (size_t i = 0; i < param_size(p, KV_HEADS); ++i)
      gradient->data[p][i] = global_mean[1 + p * WIDTH * WIDTH + i];
}

static void check_moments(const state_bits *state) {
  for (size_t p = 0; p < PARAMETERS; ++p) {
    for (size_t kind = 0; kind < MOMENT_COUNT; ++kind) {
      uint32_t active = 0;
      for (size_t i = 0; i < param_size(p, KV_HEADS); ++i) {
        const uint32_t bits = state->moments[p][kind][i];
        CHECK((bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000));
        CHECK(kind != ET_O2_MOMENT_EXP_AVG_SQ ||
              (bits & UINT32_C(0x80000000)) == 0);
        active |= bits & UINT32_C(0x7fffffff);
      }
      CHECK(active != 0);
    }
  }
}

static void check_serial_derivative(const et_kernel_runtime *runtime,
                                    weights *model, const unsigned *masks,
                                    const float *expected_mean) {
  for (size_t p = 0; p < PARAMETERS; ++p) {
    const size_t i = param_size(p, KV_HEADS) / 2;
    float *value = &model->data[p][i];
    const float original = *value;
    const float step = 0x1p-9f;
    *value = original + step;
    const double plus = serial_objective(runtime, model, masks);
    *value = original - step;
    const double minus = serial_objective(runtime, model, masks);
    *value = original;
    check_close(expected_mean[1 + p * WIDTH * WIDTH + i],
                (plus - minus) / (2.0 * step), 2e-7, 0.004);
  }
}

static void write_all(int fd, const void *data, size_t bytes) {
  const unsigned char *p = data;
  while (bytes != 0) {
    const ssize_t n = write(fd, p, bytes);
    if (n < 0 && errno == EINTR)
      continue;
    CHECK(n > 0);
    p += n;
    bytes -= (size_t)n;
  }
}

static int read_all(int fd, void *data, size_t bytes) {
  unsigned char *p = data;
  while (bytes != 0) {
    const ssize_t n = read(fd, p, bytes);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return 0;
    p += n;
    bytes -= (size_t)n;
  }
  return 1;
}

static void verify_cross_rank_broadcast(et_dist5_comm_t *comm,
                                        const float global_mean[PARAMS + 1],
                                        const state_bits *state, uint64_t tag) {
  float mean_ref[PARAMS + 1];
  memcpy(mean_ref, global_mean, sizeof(mean_ref));
  CHECK(et_dist5_broadcast(comm, mean_ref, PARAMS + 1, ET_DIST5_F32, 0, tag,
                           TIMEOUT_MS) == ET_DIST5_OK);
  CHECK(memcmp(mean_ref, global_mean, sizeof(mean_ref)) == 0);

  uint32_t values_ref[PARAMETERS][MAX_PARAMETER_ELEMENTS];
  memcpy(values_ref, state->values, sizeof(values_ref));
  CHECK(et_dist5_broadcast(comm, values_ref, PARAMS, ET_DIST5_F32, 0, tag + 1,
                           TIMEOUT_MS) == ET_DIST5_OK);
  CHECK(memcmp(values_ref, state->values, sizeof(values_ref)) == 0);

  uint32_t moments_ref[PARAMETERS][MOMENT_COUNT][MAX_PARAMETER_ELEMENTS];
  memcpy(moments_ref, state->moments, sizeof(moments_ref));
  CHECK(et_dist5_broadcast(comm, moments_ref, PARAMS * MOMENT_COUNT,
                           ET_DIST5_F32, 0, tag + 2, TIMEOUT_MS) ==
        ET_DIST5_OK);
  CHECK(memcmp(moments_ref, state->moments, sizeof(moments_ref)) == 0);
}

static void run_pre_enrollment_rejections(et_dist5_comm_t *comm,
                                          const et_kernel_runtime *runtime,
                                          const live_model *model,
                                          unsigned rank,
                                          const state_bits *before_state,
                                          reject_record out[REJECT_CASES]) {
  weights current_w;
  memcpy(&current_w.data, before_state->values, sizeof(before_state->values));
  float valid_packed[PARAMS + 1];
  int64_t valid_count = 0;
  pack_local_mean(runtime, &current_w, rank, STEP_MASKS[REJECT_INDEX][rank],
                  &valid_count, valid_packed);

  for (unsigned c = 0; c < REJECT_CASES; ++c) {
    float shadow_params[PARAMS];
    float shadow_before[PARAMS];
    _Static_assert(sizeof(shadow_params) == sizeof(current_w),
                   "flat parameter layout");
    memcpy(shadow_params, &current_w, sizeof(shadow_params));
    memcpy(shadow_before, shadow_params, sizeof(shadow_before));

    float local_buf[PARAMS + 1];
    memcpy(local_buf, valid_packed, sizeof(local_buf));
    int64_t local_count = valid_count;
    size_t param_count = PARAMS;
    const float *input_ptr = local_count == 0 ? NULL : local_buf;
    et_dist5_status_t expected_status = ET_DIST5_ERR_INVALID_ARG;

    if (c == REJECT_NONFINITE_GRAD) {
      expected_status = ET_DIST5_ERR_NONFINITE;
      if (rank == 1) {
        local_buf[1 + WQ * WIDTH * WIDTH + 0] = NAN;
        local_buf[1 + GAMMA2 * WIDTH * WIDTH + 0] = INFINITY;
      }
    } else if (c == REJECT_ZERO_TOTAL_TOKENS) {
      expected_status = ET_DIST5_ERR_INVALID_ARG;
      local_count = 0;
      input_ptr = NULL;
    } else if (c == REJECT_NEGATIVE_LOCAL_COUNT) {
      expected_status = ET_DIST5_ERR_INVALID_ARG;
      if (rank == 2)
        local_count = -1;
    } else if (c == REJECT_ZERO_PARAM_COUNT) {
      expected_status = ET_DIST5_ERR_INVALID_ARG;
      if (rank == 2)
        param_count = 0;
    }

    float sentinel_mean[PARAMS + 1];
    const float sentinel = -19.0f - (float)c * 4.0f;
    for (size_t i = 0; i <= PARAMS; ++i)
      sentinel_mean[i] = sentinel;
    int64_t global_count = -7 - (int64_t)c;

    const wrap_counts before_wraps = wrap_state;
    const et_dist5_status_t status = et_dist5_weighted_sgd_f32(
        comm, local_count, input_ptr, param_count, SHADOW_RATE, shadow_params,
        sentinel_mean, &global_count, 500u + c, TIMEOUT_MS);
    CHECK(status == expected_status);

    /* Never enroll into O2 on collective rejection. */
    const wrap_counts delta = wrap_diff(wrap_state, before_wraps);
    CHECK(delta.prepares == 0 && delta.commits == 0 && delta.steps == 0);
    CHECK(memcmp(shadow_params, shadow_before, sizeof(shadow_params)) == 0);
    for (size_t i = 0; i <= PARAMS; ++i)
      CHECK(sentinel_mean[i] == sentinel);
    CHECK(global_count == -7 - (int64_t)c);
    CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
          0);

    const state_bits after_state = capture(model, KV_HEADS);
    check_same_state(&after_state, before_state);
    CHECK(after_state.completed == REJECT_INDEX);

    out[c].status = status;
    out[c].delta = delta;
    out[c].state_after = after_state;
  }
}

static void worker_run(unsigned rank, const int *comm_fds, size_t fd_count,
                       int report_fd) {
  alarm(20);
  wrap_state = (wrap_counts){0, 0, 0};

  et_dist5_comm_t *comm = NULL;
  CHECK(et_dist5_comm_create(ET_DIST5_ABI_MAJOR, ET_DIST5_ABI_MINOR, rank,
                             WORLD, comm_fds, fd_count, &comm) == ET_DIST5_OK);
  for (size_t i = 0; i < fd_count; ++i)
    CHECK(close(comm_fds[i]) == 0);

  et_kernel_runtime *runtime = discover_mod5();
  weights init_w;
  initial_weights(&init_w);
  state_bits initial = {0};
  memcpy(initial.values, init_w.data, sizeof(initial.values));
  const live_model model = create_model(&initial, KV_HEADS, 0, 0);

  rank_report *report = calloc(1, sizeof(*report));
  CHECK(report != NULL);
  report->rank = rank;
  report->full_loss_initial = serial_objective(runtime, &init_w, FULL_MASKS);
  double prev_full_loss = report->full_loss_initial;

  for (size_t step = 0; step < ACCEPTED_UPDATES; ++step) {
    const state_bits before_state = capture(&model, KV_HEADS);
    CHECK(before_state.completed == step);

    if (step == REJECT_INDEX) {
      run_pre_enrollment_rejections(comm, runtime, &model, rank, &before_state,
                                    report->rejected);
      const state_bits post_reject = capture(&model, KV_HEADS);
      check_same_state(&post_reject, &before_state);
    }

    weights current_w;
    memcpy(&current_w.data, before_state.values, sizeof(before_state.values));
    const double masked_before =
        serial_objective(runtime, &current_w, STEP_MASKS[step]);

    int64_t local_count = 0;
    float packed[PARAMS + 1];
    pack_local_mean(runtime, &current_w, rank, STEP_MASKS[step][rank],
                    &local_count, packed);
    CHECK(local_count == (int64_t)EXPECTED_COUNTS[step][rank]);

    float shadow_params[PARAMS];
    memcpy(shadow_params, &current_w, sizeof(shadow_params));
    float global_mean[PARAMS + 1];
    int64_t global_count = -1;

    /* Exercise non-default caller rounding modes on ranks 1 & 2 and confirm
     * DIST5 restores them while computing bit-identical binary64 sums. */
    const int custom_round =
        rank == 1 ? FE_UPWARD : (rank == 2 ? FE_DOWNWARD : FE_TONEAREST);
    CHECK(fesetround(custom_round) == 0);
    const et_dist5_status_t status = et_dist5_weighted_sgd_f32(
        comm, local_count, local_count == 0 ? NULL : packed, PARAMS,
        SHADOW_RATE, shadow_params, global_mean, &global_count,
        100u + (uint64_t)step, TIMEOUT_MS);
    CHECK(fegetround() == custom_round);
    CHECK(fesetround(FE_TONEAREST) == 0);
    CHECK(status == ET_DIST5_OK);

    int64_t expected_total = 0;
    for (unsigned r = 0; r < WORLD; ++r)
      expected_total += (int64_t)effective_tokens(STEP_MASKS[step][r]);
    CHECK(global_count == expected_total);

    weights reduced_grad;
    unpack_gradient(global_mean, &reduced_grad);

    const wrap_counts before_wraps = wrap_state;
    apply_o2_gradient(&model, KV_HEADS, &reduced_grad);
    const wrap_counts delta = wrap_diff(wrap_state, before_wraps);
    CHECK(delta.prepares == 1 && delta.commits == 1 && delta.steps == 1);
    CHECK(et_o2_optimizer_require_absent_gradients_v1(model.optimizer, NULL) ==
          0);

    const state_bits after_state = capture(&model, KV_HEADS);
    CHECK(after_state.completed == step + 1);
    CHECK(memcmp(after_state.values, before_state.values,
                 sizeof(before_state.values)) != 0);
    check_moments(&after_state);

    verify_cross_rank_broadcast(comm, global_mean, &after_state,
                                200u + (uint64_t)step * 10u);

    weights after_w;
    memcpy(&after_w.data, after_state.values, sizeof(after_state.values));
    const double masked_after =
        serial_objective(runtime, &after_w, STEP_MASKS[step]);
    const double full_after = serial_objective(runtime, &after_w, FULL_MASKS);
    CHECK(masked_after < masked_before);
    CHECK(full_after < prev_full_loss);
    prev_full_loss = full_after;

    report->accepted[step].global_count = global_count;
    memcpy(report->accepted[step].global_mean, global_mean,
           sizeof(global_mean));
    report->accepted[step].state = after_state;
    report->accepted[step].delta = delta;
    report->accepted[step].masked_loss_before = masked_before;
    report->accepted[step].masked_loss_after = masked_after;
    report->accepted[step].full_loss_after = full_after;
  }

  CHECK(wrap_state.prepares == ACCEPTED_UPDATES &&
        wrap_state.commits == ACCEPTED_UPDATES &&
        wrap_state.steps == ACCEPTED_UPDATES);
  report->total_wraps = wrap_state;

  CHECK(et_dist5_barrier(comm, 900u, TIMEOUT_MS) == ET_DIST5_OK);
  write_all(report_fd, report, sizeof(*report));
  CHECK(close(report_fd) == 0);
  free(report);
  et_kernel_runtime_destroy(runtime);
  et_dist5_comm_destroy(comm);
}

static void run_single_process_oracle(rank_report *oracle) {
  memset(oracle, 0, sizeof(*oracle));
  wrap_state = (wrap_counts){0, 0, 0};

  et_kernel_runtime *runtime = discover_mod5();
  weights init_w;
  initial_weights(&init_w);
  state_bits initial = {0};
  memcpy(initial.values, init_w.data, sizeof(initial.values));
  const live_model model = create_model(&initial, KV_HEADS, 0, 0);

  oracle->full_loss_initial = serial_objective(runtime, &init_w, FULL_MASKS);
  double prev_full_loss = oracle->full_loss_initial;
  const state_bits initial_state = capture(&model, KV_HEADS);
  CHECK(initial_state.completed == 0);
  CHECK(initial_state.schedule_factor == UINT32_C(0x3e800000)); /* 0.25 */

  for (size_t step = 0; step < ACCEPTED_UPDATES; ++step) {
    const state_bits before_state = capture(&model, KV_HEADS);
    weights current_w;
    memcpy(&current_w.data, before_state.values, sizeof(before_state.values));

    const double masked_before =
        serial_objective(runtime, &current_w, STEP_MASKS[step]);
    double numerators[PARAMS + 1];
    int64_t total = 0;
    for (unsigned r = 0; r < WORLD; ++r) {
      int64_t local_count = 0;
      float packed[PARAMS + 1];
      pack_local_mean(runtime, &current_w, r, STEP_MASKS[step][r],
                      &local_count, packed);
      CHECK(local_count == (int64_t)EXPECTED_COUNTS[step][r]);
      total += local_count;
      const double weight = (double)local_count;
      for (size_t i = 0; i <= PARAMS; ++i) {
        const double contrib = local_count == 0 ? 0.0 : (double)packed[i] * weight;
        numerators[i] = r == 0 ? contrib : numerators[i] + contrib;
      }
    }
    CHECK(total > 0);

    float global_mean[PARAMS + 1];
    const double divisor = (double)total;
    for (size_t i = 0; i <= PARAMS; ++i)
      global_mean[i] = (float)(numerators[i] / divisor);

    check_close(global_mean[0], masked_before, 1e-7, 1e-6);
    if (step == 0)
      check_serial_derivative(runtime, &current_w, STEP_MASKS[step],
                              global_mean);

    weights reduced_grad;
    unpack_gradient(global_mean, &reduced_grad);

    const wrap_counts before_wraps = wrap_state;
    apply_o2_gradient(&model, KV_HEADS, &reduced_grad);
    const wrap_counts delta = wrap_diff(wrap_state, before_wraps);
    CHECK(delta.prepares == 1 && delta.commits == 1 && delta.steps == 1);
    CHECK(et_o2_optimizer_require_absent_gradients_v1(model.optimizer, NULL) ==
          0);

    const state_bits after_state = capture(&model, KV_HEADS);
    CHECK(after_state.completed == step + 1);
    check_moments(&after_state);

    weights after_w;
    memcpy(&after_w.data, after_state.values, sizeof(after_state.values));
    const double masked_after =
        serial_objective(runtime, &after_w, STEP_MASKS[step]);
    const double full_after = serial_objective(runtime, &after_w, FULL_MASKS);
    CHECK(masked_after < masked_before);
    CHECK(full_after < prev_full_loss);
    prev_full_loss = full_after;

    oracle->accepted[step].global_count = total;
    memcpy(oracle->accepted[step].global_mean, global_mean,
           sizeof(global_mean));
    oracle->accepted[step].state = after_state;
    oracle->accepted[step].delta = delta;
    oracle->accepted[step].masked_loss_before = masked_before;
    oracle->accepted[step].masked_loss_after = masked_after;
    oracle->accepted[step].full_loss_after = full_after;
  }

  CHECK(wrap_state.prepares == ACCEPTED_UPDATES &&
        wrap_state.commits == ACCEPTED_UPDATES &&
        wrap_state.steps == ACCEPTED_UPDATES);
  oracle->total_wraps = wrap_state;
  et_kernel_runtime_destroy(runtime);
}

static uint32_t fnv1a_32(const void *data, size_t bytes) {
  const unsigned char *p = data;
  uint32_t hash = UINT32_C(2166136261);
  for (size_t i = 0; i < bytes; ++i) {
    hash ^= p[i];
    hash *= UINT32_C(16777619);
  }
  return hash;
}

int main(void) {
  int sockets[WORLD - 1][2];
  int pipes[WORLD][2];
  for (unsigned i = 0; i + 1 < WORLD; ++i)
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets[i]) == 0);
  for (unsigned r = 0; r < WORLD; ++r)
    CHECK(pipe(pipes[r]) == 0);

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
      int comm_fds[WORLD - 1];
      size_t fd_count = 0;
      for (unsigned r = 1; r < WORLD; ++r) {
        for (unsigned end = 0; end < 2; ++end) {
          const int fd = sockets[r - 1][end];
          if (rank == (end == 0 ? 0u : r))
            comm_fds[fd_count++] = fd;
          else
            CHECK(close(fd) == 0);
        }
      }
      int report_fd = -1;
      for (unsigned r = 0; r < WORLD; ++r) {
        CHECK(close(pipes[r][0]) == 0);
        if (r == rank)
          report_fd = pipes[r][1];
        else
          CHECK(close(pipes[r][1]) == 0);
      }
      worker_run(rank, comm_fds, fd_count, report_fd);
      exit(EXIT_SUCCESS);
    }
  }

  for (unsigned i = 0; i + 1 < WORLD; ++i) {
    CHECK(close(sockets[i][0]) == 0);
    CHECK(close(sockets[i][1]) == 0);
  }
  for (unsigned r = 0; r < WORLD; ++r)
    CHECK(close(pipes[r][1]) == 0);

  rank_report *oracle = calloc(1, sizeof(*oracle));
  rank_report *reports = calloc(WORLD, sizeof(*reports));
  CHECK(oracle != NULL && reports != NULL);
  run_single_process_oracle(oracle);

  int read_ok[WORLD] = {0};
  for (unsigned r = 0; r < WORLD; ++r) {
    read_ok[r] = read_all(pipes[r][0], &reports[r], sizeof(reports[r]));
    CHECK(close(pipes[r][0]) == 0);
  }

  int passed = 1;
  for (unsigned r = 0; r < WORLD; ++r) {
    int status = 0;
    pid_t waited;
    do {
      waited = waitpid(children[r], &status, 0);
    } while (waited < 0 && errno == EINTR);
    CHECK(waited == children[r]);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || !read_ok[r]) {
      fprintf(stderr, "rank %u failed (status %#x, read_ok=%d)\n", r,
              (unsigned)status, read_ok[r]);
      passed = 0;
    }
  }
  CHECK(passed);

  /* Expected linear schedule factors after updates 1..4 (warmup=4, total=6, min=0.25):
   *   after update 1 (next=2): 2/4 = 0.50  (0x3f000000)
   *   after update 2 (next=3): 3/4 = 0.75  (0x3f400000)
   *   after update 3 (next=4): 4/4 = 1.00  (0x3f800000)
   *   after update 4 (next=5): decay 0.625 (0x3f200000)
   */
  const uint32_t expected_schedule[ACCEPTED_UPDATES] = {
      UINT32_C(0x3f000000), UINT32_C(0x3f400000),
      UINT32_C(0x3f800000), UINT32_C(0x3f200000)};

  for (size_t step = 0; step < ACCEPTED_UPDATES; ++step) {
    const step_record *ref = &oracle->accepted[step];
    CHECK(ref->state.schedule_factor == expected_schedule[step]);
    CHECK(ref->state.completed == step + 1);
    for (unsigned r = 0; r < WORLD; ++r) {
      const step_record *got = &reports[r].accepted[step];
      CHECK(got->global_count == ref->global_count);
      CHECK(memcmp(got->global_mean, ref->global_mean,
                   sizeof(ref->global_mean)) == 0);
      check_same_state(&got->state, &ref->state);
      CHECK(got->delta.prepares == 1 && got->delta.commits == 1 &&
            got->delta.steps == 1);
      /* Direct cross-rank bitwise parity against rank 0. */
      CHECK(memcmp(got->global_mean, reports[0].accepted[step].global_mean,
                   sizeof(ref->global_mean)) == 0);
      check_same_state(&got->state, &reports[0].accepted[step].state);
    }
    const uint32_t grad_hash =
        fnv1a_32(ref->global_mean, sizeof(ref->global_mean));
    const uint32_t weight_hash =
        fnv1a_32(ref->state.values, sizeof(ref->state.values));
    const uint32_t moment_hash =
        fnv1a_32(ref->state.moments, sizeof(ref->state.moments));
    printf("step=%zu counts=(%u,%u,%u) total=%lld sched=0x%08x "
           "masked_loss=%.9f->%.9f full_loss=%.9f "
           "hashes=(grad=%08x,weights=%08x,moments=%08x) wraps=(1,1,1)\n",
           step + 1, effective_tokens(STEP_MASKS[step][0]),
           effective_tokens(STEP_MASKS[step][1]),
           effective_tokens(STEP_MASKS[step][2]), (long long)ref->global_count,
           ref->state.schedule_factor, ref->masked_loss_before,
           ref->masked_loss_after, ref->full_loss_after, grad_hash,
           weight_hash, moment_hash);
  }

  /* Verify all 4 pre-enrollment rejections preserved update-2 state byte-for-byte
   * with zero O2 gradient-plan/step calls on every rank. */
  const et_dist5_status_t expected_reject_status[REJECT_CASES] = {
      ET_DIST5_ERR_NONFINITE,
      ET_DIST5_ERR_INVALID_ARG,
      ET_DIST5_ERR_INVALID_ARG,
      ET_DIST5_ERR_INVALID_ARG,
  };
  const char *reject_names[REJECT_CASES] = {
      "nonfinite_grad_rank1",
      "zero_total_effective_tokens",
      "negative_local_count_rank2",
      "zero_param_count_rank2",
  };
  for (unsigned c = 0; c < REJECT_CASES; ++c) {
    for (unsigned r = 0; r < WORLD; ++r) {
      const reject_record *rec = &reports[r].rejected[c];
      CHECK(rec->status == expected_reject_status[c]);
      CHECK(rec->delta.prepares == 0 && rec->delta.commits == 0 &&
            rec->delta.steps == 0);
      check_same_state(&rec->state_after,
                       &oracle->accepted[REJECT_INDEX - 1].state);
    }
    printf("reject=%s status=%d ranks=%u wraps=(0,0,0) state_preserved=exact\n",
           reject_names[c], (int)expected_reject_status[c], WORLD);
  }

  for (unsigned r = 0; r < WORLD; ++r) {
    CHECK(reports[r].total_wraps.prepares == ACCEPTED_UPDATES &&
          reports[r].total_wraps.commits == ACCEPTED_UPDATES &&
          reports[r].total_wraps.steps == ACCEPTED_UPDATES);
  }

  printf("loss_trajectory initial=%.9f final=%.9f decrease=%.9f\n",
         oracle->full_loss_initial,
         oracle->accepted[ACCEPTED_UPDATES - 1].full_loss_after,
         oracle->full_loss_initial -
             oracle->accepted[ACCEPTED_UPDATES - 1].full_loss_after);

  free(reports);
  free(oracle);
  return EXIT_SUCCESS;
}
