#define main ac4_checkpointing_main
#include "test_ac4_checkpointing.c"
#undef main

#include "ac4_masked_head.h"
#include "eshkol_transformer/indexed_cross_entropy.h"
#include "eshkol_transformer/l3s_masked_objective_abi.h"
#include "eshkol_transformer/n3k_primitives_abi.h"

enum {
  T = ET_AC4_HEAD_TOKENS, D = ET_AC4_HEAD_WIDTH, V = ET_AC4_HEAD_VOCAB,
  X = ET_AC4_HEAD_RESIDUAL_COUNT, W = ET_AC4_HEAD_WEIGHT_COUNT
};

typedef struct kernels {
  et_kernel_runtime *linear, *ce, *masked;
} kernels;

typedef struct head_fixture {
  float residual[X], weight[W];
  int64_t targets[T];
  uint8_t mask[T];
} head_fixture;

static const char *failed_operation;

int32_t __real_et_kernel_runtime_dispatch(const et_kernel_runtime *runtime,
                                         const et_kernel_call_v1 *call,
                                         et_kernel_error *error);

int32_t __wrap_et_kernel_runtime_dispatch(const et_kernel_runtime *runtime,
                                         const et_kernel_call_v1 *call,
                                         et_kernel_error *error) {
  const int32_t status = __real_et_kernel_runtime_dispatch(runtime, call, error);
  if (status != 0)
    failed_operation = call->request->operation;
  return status;
}

static const et_kernel_provider_v1 *resolve(void *context, const char *symbol) {
  return strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0 ? context : NULL;
}

static et_kernel_runtime *discover(const et_kernel_provider_v1 *provider) {
  et_kernel_runtime *runtime = NULL;
  et_kernel_error error;
  CHECK(et_kernel_runtime_discover(resolve, (void *)provider, &runtime, &error) == 0);
  return runtime;
}

static et_ac4_masked_head_input_v1 head_input(head_fixture *fixture) {
  return (et_ac4_masked_head_input_v1){
      .residual = {fixture->residual, X}, .weight = {fixture->weight, W},
      .targets = fixture->targets, .target_count = T,
      .mask = fixture->mask, .mask_count = T};
}

static head_fixture fixture_head(void) {
  head_fixture data = {.targets = {17, 253}, .mask = {1, 1}};
  uint32_t state = 129;
  for (size_t i = 0; i < X; ++i)
    data.residual[i] = 0.4f * sample(&state);
  for (size_t i = 0; i < W; ++i)
    data.weight[i] = 0.6f * sample(&state);
  return data;
}

static et_ac4_masked_head_result_v1 evaluate_head(
    const kernels *k, const et_ac4_masked_head_input_v1 *input) {
  et_ac4_masked_head_result_v1 result;
  CHECK(et_ac4_private_masked_head_v1(k->linear, k->ce, k->masked, input,
                                     &result) == ET_KERNEL_ERROR_NONE);
  return result;
}

/* Independent binary64 value oracle for the masked numerator. */
static double reference(const et_ac4_masked_head_input_v1 *input) {
  double numerator = 0;
  for (size_t t = 0; t < T; ++t) {
    if (!input->mask[t])
      continue;
    double logits[V], maximum = -INFINITY;
    for (size_t v = 0; v < V; ++v) {
      double sum = 0;
      for (size_t d = 0; d < D; ++d)
        sum += (double)input->residual.data[t * D + d] *
               input->weight.data[v * D + d];
      logits[v] = sum;
      maximum = fmax(maximum, sum);
    }
    double denominator = 0;
    for (size_t v = 0; v < V; ++v)
      denominator += exp(logits[v] - maximum);
    numerator += log(denominator) + maximum - logits[input->targets[t]];
  }
  return numerator;
}

static void masks_and_head_derivatives(const kernels *k) {
  head_fixture data = fixture_head();
  const et_ac4_masked_head_input_v1 input = head_input(&data);
  const et_ac4_masked_head_result_v1 full = evaluate_head(k, &input);
  CHECK(full.weight == 2.0f && full.mean == full.numerator / 2.0f);
  CHECK(fabs(full.numerator - reference(&input)) < 4e-6);
  for (size_t i = 0; i < X; ++i) {
    const float original = data.residual[i];
    const float hi = original + 0x1p-9f, lo = original - 0x1p-9f;
    data.residual[i] = hi;
    const double plus = reference(&input);
    data.residual[i] = lo;
    const double minus = reference(&input);
    data.residual[i] = original;
    CHECK(fabs((plus - minus) / ((double)hi - lo) - full.d_residual[i]) < 2e-6);
  }

  data.mask[1] = 0;
  const et_ac4_masked_head_result_v1 first = evaluate_head(k, &input);
  CHECK(fabs(first.numerator - reference(&input)) < 4e-6);
  data.mask[0] = 0;
  data.mask[1] = 1;
  const et_ac4_masked_head_result_v1 second = evaluate_head(k, &input);
  CHECK(fabs(second.numerator - reference(&input)) < 4e-6);
  CHECK(first.weight == 1.0f && first.mean == first.numerator);
  CHECK(second.weight == 1.0f && second.mean == second.numerator);
  CHECK(full.numerator == first.numerator + second.numerator);
  for (size_t d = 0; d < D; ++d) {
    CHECK(first.d_residual[D + d] == 0.0f && second.d_residual[d] == 0.0f);
    CHECK(full.d_residual[d] == first.d_residual[d]);
    CHECK(full.d_residual[D + d] == second.d_residual[D + d]);
  }
  for (size_t i = 0; i < W; ++i)
    CHECK(full.d_weight[i] == first.d_weight[i] + second.d_weight[i]);
  puts("AC4 masked head: 8 direct residual derivatives, three masks, numerator additivity PASS");
}

static void run_stack_seed(run *trial, const et_ac4_masked_head_result_v1 *head) {
  et_ac4_stack_io_v1 io = stack_io(trial);
  io.d_output = (et_ac4_const_span_v1){head->d_residual, X};
  CHECK(et_ac4_stack_run_v1(&trial->config, &io, &trial->result.memory) == ET_AC4_OK);
  trial->result.loss = head->numerator;
}

static void run_primal(run *trial) {
  const et_ac4_stack_io_v1 io = stack_io(trial);
  CHECK(et_ac4_stack_run_v1(&trial->config, &io, &trial->result.memory) == ET_AC4_OK);
}

static void chain_derivatives(const kernels *k) {
  et_ac4_shape_v1 shape = shapes[0];
  shape.layers = 2;
  fixture block;
  fill_fixture(&block, shape);
  head_fixture head = fixture_head();
  run primal, retained, replay;
  et_ac4_config_v1 config = config_for(shape, ET_AC4_POLICY_NONE, 0.125f, 0);
  config.step = 5;
  init_run(&retained, config, &block);
  config.mode = ET_AC4_FORWARD_ONLY;
  init_run(&primal, config, &block);
  config.mode = ET_AC4_FORWARD_BACKWARD;
  config.policy = ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS;
  config.checkpoint_every = 2;
  init_run(&replay, config, &block);

  run_primal(&primal);
  et_ac4_masked_head_input_v1 input = head_input(&head);
  input.residual = (et_ac4_const_span_v1){primal.output, X};
  const et_ac4_masked_head_result_v1 objective = evaluate_head(k, &input);
  CHECK(fabs(objective.numerator - reference(&input)) < 4e-6);
  run_stack_seed(&retained, &objective);
  run_stack_seed(&replay, &objective);
  check_parity(&retained, &replay);
  CHECK(memcmp(primal.output, replay.output, X * sizeof(float)) == 0);

  double max_error = 0;
  const size_t stack_words = block.p + block.x;
  for (size_t i = 0; i < stack_words + W; ++i) {
    float *slot = i < block.x ? &block.input[i] :
                  i < stack_words ? &block.parameters[i - block.x] :
                  &head.weight[i - stack_words];
    const float value = *slot;
    const float hi = value + 0x1p-8f, lo = value - 0x1p-8f;
    *slot = hi;
    run_primal(&primal);
    const double plus = reference(&input);
    *slot = lo;
    run_primal(&primal);
    const double minus = reference(&input);
    *slot = value;
    const double estimate = (plus - minus) / ((double)hi - lo);
    const double gradient = i < block.x ? replay.dx[i] :
                            i < stack_words ? replay.grad[i - block.x] :
                            objective.d_weight[i - stack_words];
    const double error = fabs(estimate - gradient);
    const double allowance = i < stack_words ? 2e-5 : 2e-6;
    if (error > allowance + 0.003 * fabs(gradient))
      fprintf(stderr, "masked-head gradient %zu analytic=%.9g numeric=%.9g\n",
              i, gradient, estimate);
    CHECK(error <= allowance + 0.003 * fabs(gradient));
    max_error = fmax(max_error, error);
  }
  run_primal(&primal);
  head.mask[1] = 0;
  const et_ac4_masked_head_result_v1 padded = evaluate_head(k, &input);
  run_stack_seed(&replay, &padded);
  for (size_t d = D; d < X; ++d)
    CHECK(replay.dx[d] == 0.0f);
  close_run(&primal);
  close_run(&retained);
  close_run(&replay);
  printf("AC4 masked short-MQA chain: %zu derivatives (max error %.9g), retained/replay and causal padding PASS\n",
         stack_words + W, max_error);
}

static void expect_head_rejection(const kernels *k,
                                  const et_ac4_masked_head_input_v1 *input,
                                  et_ac4_masked_head_result_v1 *result,
                                  et_kernel_error_category want) {
  failed_operation = NULL;
  memset(result, 0xa5, sizeof(*result));
  CHECK(et_ac4_private_masked_head_v1(k->linear, k->ce, k->masked, input,
                                     result) == want);
  for (size_t i = 0; i < sizeof(*result); ++i)
    CHECK(((const unsigned char *)result)[i] == 0xa5);
}

static void failures(const kernels *k) {
  head_fixture data = fixture_head();
  const et_ac4_masked_head_input_v1 good = head_input(&data);
  et_ac4_masked_head_input_v1 input = good;
  et_ac4_masked_head_result_v1 result;
  const et_ac4_masked_head_result_v1 expected = evaluate_head(k, &good);
  const kernels absent = {k->linear, NULL, k->masked};
  expect_head_rejection(&absent, &good, &result, ET_KERNEL_ERROR_INVALID_ARGUMENT);
  const kernels wrong = {k->linear, k->ce, k->ce};
  expect_head_rejection(&wrong, &good, &result, ET_KERNEL_ERROR_UNSUPPORTED);
  --input.residual.count;
  expect_head_rejection(k, &input, &result, ET_KERNEL_ERROR_SHAPE_MISMATCH);
  input = good;
  --input.weight.count;
  expect_head_rejection(k, &input, &result, ET_KERNEL_ERROR_SHAPE_MISMATCH);
  input = good;
  --input.target_count;
  expect_head_rejection(k, &input, &result, ET_KERNEL_ERROR_SHAPE_MISMATCH);
  input = good;
  --input.mask_count;
  expect_head_rejection(k, &input, &result, ET_KERNEL_ERROR_SHAPE_MISMATCH);
  input = good;
  input.residual.data = result.d_residual;
  expect_head_rejection(k, &input, &result, ET_KERNEL_ERROR_INVALID_ARGUMENT);
  input.residual.data = data.weight;
  expect_head_rejection(k, &input, &result, ET_KERNEL_ERROR_INVALID_ARGUMENT);
  data.mask[1] = 0;
  data.targets[1] = V;
  expect_head_rejection(k, &good, &result, ET_KERNEL_ERROR_SHAPE_MISMATCH);
  data.targets[1] = 253;
  data.mask[1] = 2;
  expect_head_rejection(k, &good, &result, ET_KERNEL_ERROR_INVALID_ARGUMENT);
  data.mask[0] = data.mask[1] = 0;
  expect_head_rejection(k, &good, &result, ET_KERNEL_ERROR_INVALID_ARGUMENT);
  data.mask[0] = data.mask[1] = 1;
  const unsigned int mxcsr = _mm_getcsr();
  _mm_setcsr(mxcsr | 0x0040u);
  expect_head_rejection(k, &good, &result, ET_KERNEL_ERROR_UNSUPPORTED);
  CHECK(_mm_getcsr() == (mxcsr | 0x0040u));
  _mm_setcsr(mxcsr);

  head_fixture extreme = {.targets = {0, 0}, .mask = {1, 1}};
  const et_ac4_masked_head_input_v1 overflow = head_input(&extreme);
  extreme.weight[0] = INFINITY;
  expect_head_rejection(k, &overflow, &result, ET_KERNEL_ERROR_INVALID_ARGUMENT);
  /* Two finite token losses overflow their L3S numerator. */
  extreme.residual[0] = extreme.residual[D] = 1.0f;
  extreme.weight[0] = -2e38f;
  expect_head_rejection(k, &overflow, &result, ET_KERNEL_ERROR_INVALID_ARGUMENT);
  CHECK(failed_operation != NULL &&
        strcmp(failed_operation, "l3s.masked-objective.reduce.bool") == 0);
  /* Zero logits and a finite numerator, followed by dResidual overflow. */
  extreme.residual[0] = extreme.residual[D] = 0.0f;
  extreme.mask[1] = 0;
  extreme.weight[0] = -FLT_MAX;
  for (size_t v = 1; v < V; ++v)
    extreme.weight[v * D] = FLT_MAX;
  expect_head_rejection(k, &overflow, &result, ET_KERNEL_ERROR_INVALID_ARGUMENT);
  CHECK(failed_operation != NULL &&
        strcmp(failed_operation, "n3k.linear.backward-no-bias") == 0);
  result = evaluate_head(k, &good);
  CHECK(memcmp(&expected, &result, sizeof(result)) == 0);
  puts("AC4 masked head failure atomicity: 15 rejections and exact retry PASS");
}

int main(void) {
  const kernels k = {discover(et_n3k_kernel_provider_v1()),
                     discover(et_l2_indexed_cross_entropy_provider_v1()),
                     discover(et_l3s_kernel_provider_v1())};
  masks_and_head_derivatives(&k);
  chain_derivatives(&k);
  failures(&k);
  et_kernel_runtime_destroy(k.masked);
  et_kernel_runtime_destroy(k.ce);
  et_kernel_runtime_destroy(k.linear);
  return EXIT_SUCCESS;
}
