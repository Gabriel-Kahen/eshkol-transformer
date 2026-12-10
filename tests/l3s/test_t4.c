#include "test_common.h"
#include "reference_t4.h"
#include <float.h>

enum { TOKENS = 4, VOCAB = 256, LOGITS = TOKENS * VOCAB };
enum operation { REDUCE, NUMERATOR_SEED, MEAN_SEED };
static const char *const operations[][2] = {
  {"l3s.masked-objective.reduce.f32", "l3s.masked-objective.reduce.bool"},
  {"l3s.masked-objective.numerator-seed.f32", "l3s.masked-objective.numerator-seed.bool"},
  {"l3s.masked-objective.mean-seed.f32", "l3s.masked-objective.mean-seed.bool"}
};
static const uint64_t token_shape[] = {1, TOKENS};
static const uint64_t logit_shape[] = {1, TOKENS, VOCAB};

typedef struct {
  et_kernel_request_v1 request;
  et_kernel_call_v1 call;
  et_kernel_tensor_view_v1 inputs[2], outputs[3];
  uint64_t request_shape[2];
  float losses[TOKENS], weights[TOKENS], result[TOKENS];
  uint8_t mask[TOKENS];
} fixture;

static void setup(fixture *f, enum operation operation, int boolean) {
  memset(f, 0, sizeof(*f));
  memcpy(f->request_shape, token_shape, sizeof(token_shape));
  for (size_t i = 0; i < TOKENS; ++i) {
    f->losses[i] = 2.0f + (float)i;
    f->weights[i] = 1.0f;
    f->mask[i] = 1u;
    f->result[i] = unbits(0x4a010203u);
  }
  const size_t mask_slot = operation == REDUCE ? 1u : 0u;
  const size_t inputs = mask_slot + 1u, outputs = operation == REDUCE ? 3u : 1u;
  if (operation == REDUCE) {
    f->inputs[0] = view(f->losses, sizeof(f->losses), "f32", 2, token_shape);
    for (size_t i = 0; i < outputs; ++i)
      f->outputs[i] = view(&f->result[i], sizeof(float), "f32", 0, NULL);
  } else {
    f->outputs[0] = view(f->result, sizeof(f->result), "f32", 2, token_shape);
  }
  f->inputs[mask_slot] = view(boolean ? (void *)f->mask : (void *)f->weights,
    boolean ? sizeof(f->mask) : sizeof(f->weights), boolean ? "bool" : "f32",
    2, token_shape);
  f->request = (et_kernel_request_v1){sizeof(f->request), operations[operation][boolean],
    "f32", "cpu", 2, f->request_shape, 1, {0}};
  f->call = (et_kernel_call_v1){sizeof(f->call), "l3s.masked-objective", &f->request,
    inputs, sizeof(*f->inputs), inputs * sizeof(*f->inputs), f->inputs,
    outputs, sizeof(*f->outputs), outputs * sizeof(*f->outputs), f->outputs};
}

static void call(const et_kernel_runtime *r, const et_kernel_call_v1 *request,
                 uint32_t category, uint32_t code) {
  et_kernel_error error;
  const int32_t status = et_kernel_runtime_dispatch(r, request, &error);
  if (status != (int32_t)category ||
      (category != 0 && (error.category != category || error.code != code))) {
    fprintf(stderr, "%s: expected %u/%u, got %d (%u/%u): %s\n",
            request->request->operation, category, code, status,
            error.category, error.code, error.message);
    CHECK(0);
  }
}

static void load_mask(fixture *f, const cpu4_case *reference) {
  for (size_t i = 0; i < TOKENS; ++i) {
    f->weights[i] = unbits(reference->weights[i]);
    if (reference->boolean) f->mask[i] = f->weights[i] != 0.0f;
  }
}

static void exact_cases(const et_kernel_runtime *l3s) {
  for (size_t c = 0; c < sizeof(cpu4_cases) / sizeof(*cpu4_cases); ++c) {
    const cpu4_case *reference = &cpu4_cases[c];
    const uint32_t *words[] = {
      reference->reduction, reference->numerator_seed, reference->mean_seed};
    for (enum operation op = REDUCE; op <= MEAN_SEED; ++op) {
      fixture f, expected;
      setup(&f, op, reference->boolean);
      load_mask(&f, reference);
      for (size_t i = 0; i < TOKENS; ++i) f.losses[i] = unbits(reference->losses[i]);
      memcpy(&expected, &f, sizeof(f));
      for (size_t i = 0; i < (op == REDUCE ? 3u : TOKENS); ++i)
        expected.result[i] = unbits(words[op][i]);
      call(l3s, &f.call, 0, 0);
      /* Check exact output words, inputs, metadata and the reduction tail. */
      CHECK(memcmp(&f, &expected, sizeof(f)) == 0);
    }
  }

  fixture f;
  setup(&f, REDUCE, 0);
  for (size_t i = 0; i < TOKENS; ++i) {
    f.losses[i] = -0.0f;
    f.weights[i] = i == TOKENS - 1 ? unbits(1) : -0.0f;
  }
  call(l3s, &f.call, 0, 0);
  CHECK(bits(f.result[0]) == 0u && bits(f.result[1]) == 1u && bits(f.result[2]) == 0u);
}

static void reject(const et_kernel_runtime *l3s, fixture *f,
                   uint32_t category, uint32_t code) {
  fixture before;
  memcpy(&before, f, sizeof(before));
  const unsigned csr = _mm_getcsr();
  const int rounding = fegetround();
  call(l3s, &f->call, category, code);
  CHECK(memcmp(f, &before, sizeof(before)) == 0);
  CHECK(_mm_getcsr() == csr && fegetround() == rounding);
}

static void objective_negatives(const et_kernel_runtime *l3s) {
  const uint64_t wrong_operand_shape[] = {2, 2};
  for (enum operation op = REDUCE; op <= MEAN_SEED; ++op) {
    for (int boolean = 0; boolean < 2; ++boolean) {
      fixture f;
      for (uint64_t t = 3; t <= 5; t += 2) {
        setup(&f, op, boolean);
        f.request_shape[1] = t;
        reject(l3s, &f, ET_KERNEL_ERROR_UNSUPPORTED, ET_KERNEL_CODE_CAPABILITY_NOT_VERIFIED);
      }
      setup(&f, op, boolean);
      f.inputs[op == REDUCE ? 1 : 0].shape = wrong_operand_shape;
      reject(l3s, &f, ET_KERNEL_ERROR_SHAPE_MISMATCH, ET_KERNEL_CODE_INVALID_SHAPE);
      if (op != REDUCE) {
        setup(&f, op, boolean);
        f.outputs[0].shape = wrong_operand_shape;
        reject(l3s, &f, ET_KERNEL_ERROR_SHAPE_MISMATCH, ET_KERNEL_CODE_INVALID_SHAPE);
      }
      setup(&f, op, boolean);
      f.inputs[0].data = f.outputs[0].data;
      reject(l3s, &f, ET_KERNEL_ERROR_INVALID_ARGUMENT, ET_KERNEL_CODE_ALIASING_OUTPUT);
      setup(&f, op, boolean);
      memset(f.mask, 0, sizeof(f.mask));
      memset(f.weights, 0, sizeof(f.weights));
      reject(l3s, &f, ET_KERNEL_ERROR_INVALID_ARGUMENT, ET_KERNEL_CODE_PROVIDER_REJECTED);
      setup(&f, op, boolean);
      f.mask[3] = 2;
      f.weights[3] = NAN;
      reject(l3s, &f, ET_KERNEL_ERROR_INVALID_ARGUMENT, ET_KERNEL_CODE_PROVIDER_REJECTED);
      if (!boolean) {
        f.weights[3] = -1.0f;
        reject(l3s, &f, ET_KERNEL_ERROR_INVALID_ARGUMENT, ET_KERNEL_CODE_PROVIDER_REJECTED);
        f.weights[2] = f.weights[3] = FLT_MAX;
        reject(l3s, &f, ET_KERNEL_ERROR_INVALID_ARGUMENT, ET_KERNEL_CODE_PROVIDER_REJECTED);
      }
      if (op == REDUCE) {
        setup(&f, op, boolean);
        f.mask[3] = 0;
        f.weights[3] = 0.0f;
        f.losses[3] = NAN;
        reject(l3s, &f, ET_KERNEL_ERROR_INVALID_ARGUMENT, ET_KERNEL_CODE_PROVIDER_REJECTED);
        setup(&f, op, boolean);
        f.losses[2] = f.losses[3] = FLT_MAX;
        reject(l3s, &f, ET_KERNEL_ERROR_INVALID_ARGUMENT, ET_KERNEL_CODE_PROVIDER_REJECTED);
        if (!boolean) {
          setup(&f, op, boolean);
          f.losses[3] = FLT_MAX;
          f.weights[3] = 2.0f;
          reject(l3s, &f, ET_KERNEL_ERROR_INVALID_ARGUMENT, ET_KERNEL_CODE_PROVIDER_REJECTED);
        }
      }
      setup(&f, op, boolean);
      CHECK(fesetround(FE_UPWARD) == 0);
      reject(l3s, &f, ET_KERNEL_ERROR_UNSUPPORTED, ET_KERNEL_CODE_PROVIDER_REJECTED);
      environment();
    }
  }
}

static double reference_loss(const float row[VOCAB], int64_t target) {
  double maximum = row[0], sum = 0.0;
  for (size_t j = 1; j < VOCAB; ++j) maximum = fmax(maximum, row[j]);
  for (size_t j = 0; j < VOCAB; ++j) sum += exp((double)row[j] - maximum);
  return log(sum) + maximum - row[target];
}

static double reference_objective(const float logits[LOGITS], const int64_t targets[TOKENS],
                                  const float weights[TOKENS], double denominator) {
  double numerator = 0.0;
  for (size_t t = 0; t < TOKENS; ++t)
    numerator += weights[t] * reference_loss(&logits[t * VOCAB], targets[t]);
  return numerator / denominator;
}

static void l2_call(const et_kernel_runtime *l2, float logits[LOGITS],
                    int64_t targets[TOKENS], float *upstream, float *output,
                    uint32_t error) {
  const int backward = upstream != NULL;
  const et_kernel_request_v1 request = {sizeof(request),
    backward ? ET_L2_INDEXED_CROSS_ENTROPY_BACKWARD : ET_L2_INDEXED_CROSS_ENTROPY_FORWARD,
    "f32", "cpu", 3, logit_shape, 1, {0}};
  const et_kernel_tensor_view_v1 inputs[] = {
    view(logits, LOGITS * sizeof(float), "f32", 3, logit_shape),
    view(targets, TOKENS * sizeof(int64_t), "i64", 2, token_shape),
    view(upstream, TOKENS * sizeof(float), "f32", 2, token_shape)};
  et_kernel_tensor_view_v1 dest = view(output,
    (backward ? LOGITS : TOKENS) * sizeof(float), "f32",
    backward ? 3 : 2, backward ? logit_shape : token_shape);
  const size_t count = backward ? 3u : 2u;
  const et_kernel_call_v1 request_call = {sizeof(request_call),
    ET_L2_INDEXED_CROSS_ENTROPY_CAPABILITY, &request,
    count, sizeof(*inputs), count * sizeof(*inputs), inputs,
    1, sizeof(dest), sizeof(dest), &dest};
  call(l2, &request_call, error, error ? ET_KERNEL_CODE_PROVIDER_REJECTED : 0u);
}

static void composition(const et_kernel_runtime *l3s, const et_kernel_runtime *l2) {
  /* The final oracle row is a provider-only binary32 rounding witness. */
  for (size_t c = 0; c + 1 < sizeof(cpu4_cases) / sizeof(*cpu4_cases); ++c) {
    const cpu4_case *reference = &cpu4_cases[c];
    fixture reduce;
    setup(&reduce, REDUCE, reference->boolean);
    load_mask(&reduce, reference);
    int64_t targets[TOKENS] = {3, 197, 0, 255};
    float logits[LOGITS];
    for (size_t i = 0; i < LOGITS; ++i)
      logits[i] = (float)((int)(i % 31) - 15) * 0.0625f + (float)(i / VOCAB) * 0.03125f;
    double losses[TOKENS], weight = 0.0;
    l2_call(l2, logits, targets, NULL, reduce.losses, 0);
    for (size_t t = 0; t < TOKENS; ++t) {
      weight += reduce.weights[t];
      losses[t] = reference_loss(&logits[t * VOCAB], targets[t]);
      CHECK(fabs((double)reduce.losses[t] - losses[t]) < 2e-6);
    }
    call(l3s, &reduce.call, 0, 0);
    CHECK(fabs((double)reduce.result[0] -
          reference_objective(logits, targets, reduce.weights, 1.0)) < 2e-5);
    CHECK(fabs((double)reduce.result[2] -
          reference_objective(logits, targets, reduce.weights, weight)) < 3e-6);
    for (enum operation op = NUMERATOR_SEED; op <= MEAN_SEED; ++op) {
      fixture seed;
      setup(&seed, op, reference->boolean);
      load_mask(&seed, reference);
      call(l3s, &seed.call, 0, 0);
      float gradient[LOGITS];
      for (size_t i = 0; i < LOGITS; ++i) gradient[i] = NAN;
      l2_call(l2, logits, targets, seed.result, gradient, 0);
      const double denominator = op == MEAN_SEED ? weight : 1.0;
      for (size_t t = 0; t < TOKENS; ++t) {
        const size_t base = t * VOCAB;
        const double log_partition = losses[t] + logits[base + (size_t)targets[t]];
        for (size_t j = 0; j < VOCAB; ++j) {
          const double probability = exp(logits[base + j] - log_partition);
          const double expected = (probability - (j == (size_t)targets[t])) *
                                  reduce.weights[t] / denominator;
          CHECK(fabs((double)gradient[base + j] - expected) < 5e-7);
        }
        const size_t probes[] = {(size_t)targets[t], 0, 127, VOCAB - 1};
        for (size_t j = 0; j < sizeof(probes) / sizeof(*probes); ++j) {
          float *logit = &logits[base + probes[j]];
          const float original = *logit, step = 0.015625f;
          *logit = original + step;
          const double high = reference_objective(logits, targets, reduce.weights, denominator);
          *logit = original - step;
          const double low = reference_objective(logits, targets, reduce.weights, denominator);
          *logit = original;
          CHECK(fabs((high - low) / (2.0 * step) - gradient[base + probes[j]]) < 3e-6);
        }
      }
    }
  }
}

static void index_negatives(const et_kernel_runtime *l3s, const et_kernel_runtime *l2) {
  fixture seed;
  setup(&seed, NUMERATOR_SEED, 1);
  seed.mask[3] = 0;
  call(l3s, &seed.call, 0, 0);
  CHECK(bits(seed.result[3]) == 0u);
  float logits[LOGITS] = {0}, output[LOGITS], before[LOGITS];
  memset(output, 0x5a, sizeof(output));
  memcpy(before, output, sizeof(output));
  int64_t targets[TOKENS] = {3, 197, 0, 255};
  const int64_t invalid[] = {-1, VOCAB};
  for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i) {
    targets[3] = invalid[i];
    l2_call(l2, logits, targets, NULL, output, ET_KERNEL_ERROR_SHAPE_MISMATCH);
    CHECK(memcmp(output, before, sizeof(output)) == 0);
    l2_call(l2, logits, targets, seed.result, output, ET_KERNEL_ERROR_SHAPE_MISMATCH);
    CHECK(memcmp(output, before, sizeof(output)) == 0);
  }
}

int main(void) {
  environment();
  et_kernel_runtime *l3s = runtime(et_l3s_kernel_provider_v1());
  et_kernel_runtime *l2 = runtime(et_l2_indexed_cross_entropy_provider_v1());
  exact_cases(l3s);
  objective_negatives(l3s);
  composition(l3s, l2);
  index_negatives(l3s, l2);
  et_kernel_runtime_destroy(l2);
  et_kernel_runtime_destroy(l3s);
  printf("L3S T4 PASS: %zu exact cases, indexed CE forward/VJP, finite differences and atomic rejection\n",
         sizeof(cpu4_cases) / sizeof(*cpu4_cases));
  return 0;
}
