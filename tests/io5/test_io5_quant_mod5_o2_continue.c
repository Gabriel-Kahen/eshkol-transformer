#include "../mod5/mod5_test.h"
#include "c2_checkpoint_load_sha.inc"
#include "eshkol_transformer/io5_quant_abi.h"
#include "o2_optimizer_internal.h"

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

/* Admitted MOD5 GQA geometry where every parameter tensor (all 7 projection
 * matrices AND both RMSNorm gamma vectors) has element count divisible by
 * ET_IO5_QK8_0 = 32:
 *   rmsnorm:          [1, 16, 32]
 *   swiglu:           [1, 16, 64]
 *   variant-attention:[1, 4, 2, 16, 16, 8]
 */
enum {
  BATCHES = 1,
  TOKENS = 16,
  WIDTH = 32,
  FFN_WIDTH = 64,
  HEADS = 4,
  KV_HEADS = 2,
  HEAD_WIDTH = 8,
  KV_WIDTH = KV_HEADS * HEAD_WIDTH,
  ROWS = BATCHES * TOKENS,
  ELEMENTS = ROWS * WIDTH,
  KV_ELEMENTS = ROWS * KV_WIDTH,
  FFN_ELEMENTS = ROWS * FFN_WIDTH,
  MAX_PARAM_ELEMENTS = FFN_WIDTH * WIDTH,
  ATTENTION_WINDOW = 8,
  PREFIX_UPDATES = 2,
  CONTINUE_UPDATES = 3,
  TOTAL_UPDATES = PREFIX_UPDATES + CONTINUE_UPDATES,
  MOMENT_COUNT = 2,
  OPTION_COUNT = ET_O2_OPTION_WEIGHT_DECAY + 1
};

enum parameter {
  WQ = 0,
  WK = 1,
  WV = 2,
  WO = 3,
  WGATE = 4,
  WUP = 5,
  WDOWN = 6,
  GAMMA1 = 7,
  GAMMA2 = 8,
  PARAMETERS = 9
};

enum quant_format {
  FMT_F32 = 0,
  FMT_F16 = 1,
  FMT_BF16 = 2,
  FMT_Q8_0 = 3,
  FMT_COUNT = 4
};

enum wire_status {
  WIRE_OK = 0,
  WIRE_ERR_IO = 1,
  WIRE_ERR_TRUNCATED = 2,
  WIRE_ERR_CHECKSUM = 3,
  WIRE_ERR_HEADER_MISMATCH = 4,
  WIRE_ERR_SHAPE_MISMATCH = 5,
  WIRE_ERR_CODEC_NONFINITE = 6,
  WIRE_ERR_CODEC_OTHER = 7
};

enum {
  WIRE_VERSION = 1u,
  WIRE_HEADER_BYTES = 56u,
  WIRE_DESC_BYTES = 48u,
  WIRE_SHA256_BYTES = 32u
};

static const uint8_t WIRE_MAGIC[8] = {'E', 'T', 'I', 'O', '5', 'Q', '1', 0};

static const char *const FORMAT_NAMES[FMT_COUNT] = {"f32", "f16", "bf16",
                                                    "q8_0"};

static const char *const PARAM_NAMES[PARAMETERS] = {
    "blocks.0.attention.query.weight", "blocks.0.attention.key.weight",
    "blocks.0.attention.value.weight", "blocks.0.attention.output.weight",
    "blocks.0.ffn.gate.weight",        "blocks.0.ffn.up.weight",
    "blocks.0.ffn.down.weight",        "blocks.0.norm1.weight",
    "blocks.0.norm2.weight"};

typedef struct parameter_shape {
  size_t rank;
  uint64_t extents[2];
} parameter_shape;

typedef struct weights {
  float data[PARAMETERS][MAX_PARAM_ELEMENTS];
} weights;

typedef struct activations {
  float norm1[ELEMENTS];
  float q[ELEMENTS];
  float k[KV_ELEMENTS];
  float v[KV_ELEMENTS];
  float attention[ELEMENTS];
  float projected[ELEMENTS];
  float residual[ELEMENTS];
  float norm2[ELEMENTS];
  float gate[FFN_ELEMENTS];
  float up[FFN_ELEMENTS];
  float hidden[FFN_ELEMENTS];
  float feedforward[ELEMENTS];
  float output[ELEMENTS];
} activations;

typedef struct live_model {
  et_f32_parameter *parameters[PARAMETERS];
  et_o2_optimizer *optimizer;
} live_model;

typedef struct state_bits {
  uint32_t values[PARAMETERS][MAX_PARAM_ELEMENTS];
  uint32_t moments[PARAMETERS][MOMENT_COUNT][MAX_PARAM_ELEMENTS];
  uint32_t options[PARAMETERS][OPTION_COUNT];
  uint64_t completed;
  uint32_t schedule_factor;
} state_bits;

typedef struct control_reference {
  uint32_t magic;
  uint32_t version;
  uint32_t split_weights[PARAMETERS][MAX_PARAM_ELEMENTS];
  double prefix_losses[PREFIX_UPDATES + 1];
  double continue_losses[CONTINUE_UPDATES + 1];
  state_bits final_state;
} control_reference;

#define CONTROL_REF_MAGIC UINT32_C(0x45544352)
#define CONTROL_REF_VERSION UINT32_C(1)

/* Linker --wrap counters proving genuine native O2/I2 execution. */
static unsigned wrapped_plans = 0u;
static unsigned wrapped_updates = 0u;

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

static const uint64_t rms_shape[] = {BATCHES, TOKENS, WIDTH};
static const uint64_t gamma_shape[] = {WIDTH};
static const uint64_t ffn_shape[] = {BATCHES, TOKENS, FFN_WIDTH};

/* Dyadic binary32 AdamW options shared identically across producer/continue. */
static const uint32_t adamw_options[OPTION_COUNT] = {
    0x3c800000u, /* learning rate 0.015625 (2^-6) */
    0x3f600000u, /* beta1 0.875 */
    0x3f780000u, /* beta2 0.96875 */
    0x35800000u, /* epsilon 2^-20 */
    0x3c800000u, /* weight decay 0.015625 */
};

static parameter_shape param_shape(size_t p) {
  switch (p) {
  case WQ:
  case WO:
    return (parameter_shape){2u, {WIDTH, WIDTH}};
  case WK:
  case WV:
    return (parameter_shape){2u, {KV_WIDTH, WIDTH}};
  case WGATE:
  case WUP:
    return (parameter_shape){2u, {FFN_WIDTH, WIDTH}};
  case WDOWN:
    return (parameter_shape){2u, {WIDTH, FFN_WIDTH}};
  case GAMMA1:
  case GAMMA2:
    return (parameter_shape){1u, {WIDTH, 0u}};
  default:
    CHECK(0);
    return (parameter_shape){0u, {0u, 0u}};
  }
}

static size_t param_elements(size_t p) {
  const parameter_shape s = param_shape(p);
  return s.rank == 1u ? (size_t)s.extents[0]
                      : (size_t)(s.extents[0] * s.extents[1]);
}

static size_t total_model_elements(void) {
  size_t total = 0u;
  for (size_t p = 0u; p < PARAMETERS; ++p)
    total += param_elements(p);
  return total;
}

static uint32_t float_to_bits(float v) {
  uint32_t bits = 0u;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

static float bits_to_float(uint32_t bits) {
  float v = 0.0f;
  memcpy(&v, &bits, sizeof(v));
  return v;
}

static void store_le32(uint8_t *dst, uint32_t v) {
  dst[0] = (uint8_t)(v & 0xffu);
  dst[1] = (uint8_t)((v >> 8u) & 0xffu);
  dst[2] = (uint8_t)((v >> 16u) & 0xffu);
  dst[3] = (uint8_t)((v >> 24u) & 0xffu);
}

static uint32_t load_le32(const uint8_t *src) {
  return (uint32_t)src[0] | ((uint32_t)src[1] << 8u) |
         ((uint32_t)src[2] << 16u) | ((uint32_t)src[3] << 24u);
}

static void store_le64(uint8_t *dst, uint64_t v) {
  store_le32(dst, (uint32_t)(v & UINT64_C(0xffffffff)));
  store_le32(dst + 4u, (uint32_t)(v >> 32u));
}

static uint64_t load_le64(const uint8_t *src) {
  return (uint64_t)load_le32(src) | ((uint64_t)load_le32(src + 4u) << 32u);
}

static void sha256_bytes(const uint8_t *data, size_t len, uint8_t out[32]) {
  c2_stage_sha_state st;
  c2_stage_sha_init(&st);
  c2_stage_sha_update(&st, data, len);
  c2_stage_sha_final(&st, out);
}

static void format_sha256_hex(const uint8_t digest[32], char hex[65]) {
  static const char digits[] = "0123456789abcdef";
  for (size_t i = 0u; i < 32u; ++i) {
    hex[i * 2u] = digits[(digest[i] >> 4u) & 0xfu];
    hex[i * 2u + 1u] = digits[digest[i] & 0xfu];
  }
  hex[64] = '\0';
}

/* ---------- MOD5 GQA block forward + backward ---------- */

static void rms(const et_kernel_runtime *runtime, float *x, float *gamma,
                float *upstream, float *y, float *dgamma) {
  float epsilon = 0.125f;
  const et_kernel_request_v1 request = {sizeof(request),
                                        upstream ? "rmsnorm.backward"
                                                 : "rmsnorm.forward",
                                        "f32",
                                        "cpu",
                                        3u,
                                        rms_shape,
                                        1u,
                                        {0}};
  const et_kernel_tensor_view_v1 in[] = {
      test_view(x, "f32", 3u, rms_shape),
      test_view(gamma, "f32", 1u, gamma_shape),
      test_view(&epsilon, "f32", 0u, NULL),
      test_view(upstream, "f32", 3u, rms_shape)};
  et_kernel_tensor_view_v1 out[] = {
      test_view(y, "f32", 3u, rms_shape),
      test_view(dgamma, "f32", 1u, gamma_shape)};
  const et_kernel_call_v1 call =
      test_call("kernel.rmsnorm", &request, upstream ? 4u : 3u, in,
                upstream ? 2u : 1u, out);
  dispatch(runtime, &call);
}

static void glu(const et_kernel_runtime *runtime, float *gate, float *up,
                float *upstream, float *y, float *dup) {
  const et_kernel_request_v1 request = {sizeof(request),
                                        upstream ? "swiglu.backward"
                                                 : "swiglu.forward",
                                        "f32",
                                        "cpu",
                                        3u,
                                        ffn_shape,
                                        1u,
                                        {0}};
  const et_kernel_tensor_view_v1 in[] = {
      test_view(gate, "f32", 3u, ffn_shape),
      test_view(up, "f32", 3u, ffn_shape),
      test_view(upstream, "f32", 3u, ffn_shape)};
  et_kernel_tensor_view_v1 out[] = {test_view(y, "f32", 3u, ffn_shape),
                                    test_view(dup, "f32", 3u, ffn_shape)};
  const et_kernel_call_v1 call =
      test_call("kernel.swiglu", &request, upstream ? 3u : 2u, in,
                upstream ? 2u : 1u, out);
  dispatch(runtime, &call);
}

static void pack_heads(const float *tokens, size_t heads, float *packed) {
  for (size_t t = 0u; t < TOKENS; ++t) {
    for (size_t h = 0u; h < heads; ++h) {
      for (size_t d = 0u; d < HEAD_WIDTH; ++d) {
        packed[(h * TOKENS + t) * HEAD_WIDTH + d] =
            tokens[(t * heads + h) * HEAD_WIDTH + d];
      }
    }
  }
}

static void unpack_heads(const float *packed, size_t heads, float *tokens) {
  for (size_t t = 0u; t < TOKENS; ++t) {
    for (size_t h = 0u; h < heads; ++h) {
      for (size_t d = 0u; d < HEAD_WIDTH; ++d) {
        tokens[(t * heads + h) * HEAD_WIDTH + d] =
            packed[(h * TOKENS + t) * HEAD_WIDTH + d];
      }
    }
  }
}

static void attend(const et_kernel_runtime *runtime, activations *a,
                   activations *grad) {
  const uint64_t shape[] = {BATCHES, HEADS, KV_HEADS, TOKENS, TOKENS,
                            HEAD_WIDTH};
  const uint64_t q_shape[] = {BATCHES, HEADS, TOKENS, HEAD_WIDTH};
  const uint64_t kv_shape[] = {BATCHES, KV_HEADS, TOKENS, HEAD_WIDTH};
  const uint64_t pos_shape[] = {BATCHES, TOKENS};
  const uint64_t mask_shape[] = {BATCHES, TOKENS, TOKENS};
  const uint64_t slopes_shape[] = {HEADS};
  const int backward = grad != NULL;
  const et_kernel_request_v1 request = {sizeof(request),
                                        backward ? "variant-attention.backward"
                                                 : "variant-attention.forward",
                                        "f32",
                                        "cpu",
                                        6u,
                                        shape,
                                        1u,
                                        {0}};
  int64_t query_pos[TOKENS];
  int64_t key_pos[TOKENS];
  uint8_t keep[TOKENS * TOKENS];
  float slopes[HEADS] = {0.125f, 0.25f, 0.375f, 0.5f};
  int64_t window = ATTENTION_WINDOW;
  for (size_t t = 0u; t < TOKENS; ++t) {
    query_pos[t] = (int64_t)t;
    key_pos[t] = (int64_t)t;
  }
  memset(keep, 1, sizeof(keep));

  float q[ELEMENTS], k[KV_ELEMENTS], v[KV_ELEMENTS];
  float upstream[ELEMENTS], y[ELEMENTS], dk[KV_ELEMENTS], dv[KV_ELEMENTS];
  memset(upstream, 0, sizeof(upstream));
  pack_heads(a->q, HEADS, q);
  pack_heads(a->k, KV_HEADS, k);
  pack_heads(a->v, KV_HEADS, v);
  if (backward)
    pack_heads(grad->attention, HEADS, upstream);

  const et_kernel_tensor_view_v1 in[] = {
      test_view(q, "f32", 4u, q_shape),
      test_view(k, "f32", 4u, kv_shape),
      test_view(v, "f32", 4u, kv_shape),
      test_view(query_pos, "i64", 2u, pos_shape),
      test_view(key_pos, "i64", 2u, pos_shape),
      test_view(keep, "bool", 3u, mask_shape),
      test_view(slopes, "f32", 1u, slopes_shape),
      test_view(&window, "i64", 0u, NULL),
      test_view(upstream, "f32", 4u, q_shape)};
  et_kernel_tensor_view_v1 out[] = {test_view(y, "f32", 4u, q_shape),
                                    test_view(dk, "f32", 4u, kv_shape),
                                    test_view(dv, "f32", 4u, kv_shape)};
  const et_kernel_call_v1 call =
      test_call("kernel.variant-attention", &request, backward ? 9u : 8u, in,
                backward ? 3u : 1u, out);
  dispatch(runtime, &call);

  if (backward) {
    unpack_heads(y, HEADS, grad->q);
    unpack_heads(dk, KV_HEADS, grad->k);
    unpack_heads(dv, KV_HEADS, grad->v);
  } else {
    unpack_heads(y, HEADS, a->attention);
  }
}

static void project(const float *x, const float *w, size_t in_dim,
                    size_t out_dim, float *y) {
  for (size_t t = 0u; t < ROWS; ++t) {
    for (size_t o = 0u; o < out_dim; ++o) {
      float sum = 0.0f;
      for (size_t i = 0u; i < in_dim; ++i)
        sum += x[t * in_dim + i] * w[o * in_dim + i];
      y[t * out_dim + o] = sum;
    }
  }
}

static void project_backward(const float *x, const float *w, size_t in_dim,
                             size_t out_dim, const float *dy, float *dx,
                             float *dw) {
  for (size_t t = 0u; t < ROWS; ++t) {
    for (size_t o = 0u; o < out_dim; ++o) {
      const float up = dy[t * out_dim + o];
      for (size_t i = 0u; i < in_dim; ++i) {
        dx[t * in_dim + i] += up * w[o * in_dim + i];
        dw[o * in_dim + i] += up * x[t * in_dim + i];
      }
    }
  }
}

static void block_forward(const et_kernel_runtime *runtime, weights *w,
                          float *x, activations *a) {
  rms(runtime, x, w->data[GAMMA1], NULL, a->norm1, NULL);
  project(a->norm1, w->data[WQ], WIDTH, WIDTH, a->q);
  project(a->norm1, w->data[WK], WIDTH, KV_WIDTH, a->k);
  project(a->norm1, w->data[WV], WIDTH, KV_WIDTH, a->v);
  attend(runtime, a, NULL);
  project(a->attention, w->data[WO], WIDTH, WIDTH, a->projected);
  for (size_t i = 0u; i < ELEMENTS; ++i)
    a->residual[i] = x[i] + a->projected[i];
  rms(runtime, a->residual, w->data[GAMMA2], NULL, a->norm2, NULL);
  project(a->norm2, w->data[WGATE], WIDTH, FFN_WIDTH, a->gate);
  project(a->norm2, w->data[WUP], WIDTH, FFN_WIDTH, a->up);
  glu(runtime, a->gate, a->up, NULL, a->hidden, NULL);
  project(a->hidden, w->data[WDOWN], FFN_WIDTH, WIDTH, a->feedforward);
  for (size_t i = 0u; i < ELEMENTS; ++i)
    a->output[i] = a->residual[i] + a->feedforward[i];
}

static double block_loss(const et_kernel_runtime *runtime, weights *w, float *x,
                         const float *target, weights *dw, float *dx) {
  activations *a = (activations *)calloc(1u, sizeof(*a));
  CHECK(a != NULL);
  block_forward(runtime, w, x, a);
  double sum = 0.0;
  for (size_t i = 0u; i < ELEMENTS; ++i) {
    const double delta = (double)a->output[i] - (double)target[i];
    sum += delta * delta;
  }
  const double loss = 0.5 * sum / (double)ELEMENTS;
  if (dw == NULL) {
    free(a);
    return loss;
  }

  activations *g = (activations *)calloc(1u, sizeof(*g));
  CHECK(g != NULL);
  memset(dw, 0, sizeof(*dw));
  memset(dx, 0, ELEMENTS * sizeof(float));
  for (size_t i = 0u; i < ELEMENTS; ++i)
    g->output[i] = (a->output[i] - target[i]) / (float)ELEMENTS;
  project_backward(a->hidden, w->data[WDOWN], FFN_WIDTH, WIDTH, g->output,
                   g->hidden, dw->data[WDOWN]);
  glu(runtime, a->gate, a->up, g->hidden, g->gate, g->up);
  project_backward(a->norm2, w->data[WGATE], WIDTH, FFN_WIDTH, g->gate,
                   g->norm2, dw->data[WGATE]);
  project_backward(a->norm2, w->data[WUP], WIDTH, FFN_WIDTH, g->up, g->norm2,
                   dw->data[WUP]);
  rms(runtime, a->residual, w->data[GAMMA2], g->norm2, g->residual,
      dw->data[GAMMA2]);
  for (size_t i = 0u; i < ELEMENTS; ++i)
    g->residual[i] += g->output[i];
  project_backward(a->attention, w->data[WO], WIDTH, WIDTH, g->residual,
                   g->attention, dw->data[WO]);
  attend(runtime, a, g);
  project_backward(a->norm1, w->data[WQ], WIDTH, WIDTH, g->q, g->norm1,
                   dw->data[WQ]);
  project_backward(a->norm1, w->data[WK], WIDTH, KV_WIDTH, g->k, g->norm1,
                   dw->data[WK]);
  project_backward(a->norm1, w->data[WV], WIDTH, KV_WIDTH, g->v, g->norm1,
                   dw->data[WV]);
  rms(runtime, x, w->data[GAMMA1], g->norm1, dx, dw->data[GAMMA1]);
  for (size_t i = 0u; i < ELEMENTS; ++i)
    dx[i] += g->residual[i];

  free(g);
  free(a);
  return loss;
}

static void initialize_fixture(weights *initial, float x[ELEMENTS],
                               float target[ELEMENTS]) {
  memset(initial, 0, sizeof(*initial));
  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const size_t n = param_elements(p);
    for (size_t i = 0u; i < n; ++i) {
      const int seed = (int)((p * 29u + i * 11u + i / 5u) % 37u) - 18;
      if (p >= GAMMA1)
        initial->data[p][i] = 1.0f + (float)seed * 0x1p-7f;
      else
        initial->data[p][i] = (float)seed * 0x1p-8f;
    }
  }
  for (size_t i = 0u; i < ELEMENTS; ++i) {
    x[i] = (float)((int)((i * 7u + i / 5u) % 31u) - 15) * 0x1p-5f;
    target[i] = 0.65f * x[i] + (float)((int)((i * 3u) % 13u) - 6) * 0x1p-5f;
  }
}

static void check_finite_differences(const et_kernel_runtime *runtime,
                                     const weights *initial, const float *x,
                                     const float *target) {
  weights *w = (weights *)calloc(1u, sizeof(*w));
  weights *dw = (weights *)calloc(1u, sizeof(*dw));
  CHECK(w != NULL && dw != NULL);
  *w = *initial;
  float x_mut[ELEMENTS], dx[ELEMENTS];
  memcpy(x_mut, x, sizeof(x_mut));
  const double base = block_loss(runtime, w, x_mut, target, dw, dx);
  CHECK(isfinite(base));

  const float step = 0x1p-8f;
  /* Check 2 coordinates of x and 2 coordinates of each of the 9 parameters. */
  const size_t x_samples[] = {0u, ELEMENTS / 2u + 3u};
  for (size_t s = 0u; s < ARRAY_COUNT(x_samples); ++s) {
    const size_t idx = x_samples[s];
    const float orig = x_mut[idx];
    x_mut[idx] = orig + step;
    const double plus = block_loss(runtime, w, x_mut, target, NULL, NULL);
    x_mut[idx] = orig - step;
    const double minus = block_loss(runtime, w, x_mut, target, NULL, NULL);
    x_mut[idx] = orig;
    check_close(dx[idx], (plus - minus) / (2.0 * step), 1e-6, 5e-3);
  }
  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const size_t n = param_elements(p);
    double activity = 0.0;
    for (size_t i = 0u; i < n; ++i) {
      CHECK(isfinite(dw->data[p][i]));
      activity += fabs((double)dw->data[p][i]);
    }
    CHECK(activity > 1e-5);
    const size_t samples[] = {0u, (n * 5u) / 7u};
    for (size_t s = 0u; s < ARRAY_COUNT(samples); ++s) {
      const size_t idx = samples[s];
      const float orig = w->data[p][idx];
      w->data[p][idx] = orig + step;
      const double plus = block_loss(runtime, w, x_mut, target, NULL, NULL);
      w->data[p][idx] = orig - step;
      const double minus = block_loss(runtime, w, x_mut, target, NULL, NULL);
      w->data[p][idx] = orig;
      check_close(dw->data[p][idx], (plus - minus) / (2.0 * step), 1e-6, 5e-3);
    }
  }
  free(dw);
  free(w);
}

/* ---------- Live O2 AdamW model helpers ---------- */

static et_f32_tensor *new_tensor(parameter_shape shape, const uint32_t *bits,
                                 size_t count) {
  et_f32_tensor *tensor = NULL;
  CHECK(et_f32_tensor_create_v1(shape.rank, shape.extents, &tensor, NULL) == 0);
  CHECK(et_f32_tensor_copy_bits_from_v1(tensor, bits, count, NULL) == 0);
  return tensor;
}

static live_model create_live_model(const weights *w, uint64_t warmup_updates,
                                    uint64_t total_updates) {
  live_model model = {0};
  et_o2_optimizer_builder *builder = NULL;
  CHECK(et_o2_optimizer_builder_create_v1(
            PARAMETERS, ET_O2_CLIP_NONE, 0u, ET_O2_SCHEDULE_LINEAR,
            warmup_updates, total_updates, 0x3e800000u /* 0.25 */, &builder,
            NULL) == 0);
  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const size_t n = param_elements(p);
    uint32_t words[MAX_PARAM_ELEMENTS];
    for (size_t i = 0u; i < n; ++i)
      words[i] = float_to_bits(w->data[p][i]);
    et_f32_tensor *initial = new_tensor(param_shape(p), words, n);
    CHECK(et_f32_parameter_create_v1(initial, &model.parameters[p], NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&initial, NULL) == 0);
    CHECK(et_f32_parameter_bind_identity_v1(model.parameters[p],
                                            model.parameters[p], NULL) == 0);
    CHECK(et_o2_optimizer_builder_set_v1(
              builder, p, model.parameters[p], model.parameters[p],
              adamw_options[ET_O2_OPTION_LEARNING_RATE],
              adamw_options[ET_O2_OPTION_BETA1],
              adamw_options[ET_O2_OPTION_BETA2],
              adamw_options[ET_O2_OPTION_EPSILON],
              adamw_options[ET_O2_OPTION_WEIGHT_DECAY], NULL) == 0);
  }
  CHECK(et_o2_optimizer_builder_finish_v1(&builder, &model.optimizer, NULL) ==
        0);
  return model;
}

static void copy_model_weights(const live_model *model, weights *out) {
  memset(out, 0, sizeof(*out));
  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const size_t n = param_elements(p);
    uint32_t words[MAX_PARAM_ELEMENTS];
    et_f32_tensor *clone = NULL;
    CHECK(et_f32_parameter_value_snapshot_v1(model->parameters[p], &clone,
                                             NULL) == 0);
    CHECK(et_f32_tensor_copy_bits_to_v1(clone, words, n, NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&clone, NULL) == 0);
    for (size_t i = 0u; i < n; ++i) {
      out->data[p][i] = bits_to_float(words[i]);
      CHECK(isfinite(out->data[p][i]));
    }
  }
}

static void capture_state(const live_model *model, state_bits *out) {
  memset(out, 0, sizeof(*out));
  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const size_t n = param_elements(p);
    et_f32_tensor *clone = NULL;
    CHECK(et_f32_parameter_value_snapshot_v1(model->parameters[p], &clone,
                                             NULL) == 0);
    CHECK(et_f32_tensor_copy_bits_to_v1(clone, out->values[p], n, NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&clone, NULL) == 0);
  }
  et_o2_optimizer_state *snapshot = NULL;
  size_t entries = 0u;
  CHECK(et_o2_optimizer_state_snapshot_v1(model->optimizer, &snapshot, NULL) ==
        0);
  CHECK(et_o2_optimizer_state_entry_count_v1(snapshot, &entries, NULL) == 0);
  CHECK(entries == PARAMETERS);
  CHECK(et_o2_optimizer_state_completed_updates_v1(snapshot, &out->completed,
                                                   NULL) == 0);
  CHECK(et_o2_optimizer_schedule_factor_bits_v1(
            model->optimizer, &out->schedule_factor, NULL) == 0);
  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const size_t n = param_elements(p);
    for (uint32_t m = 0u; m < MOMENT_COUNT; ++m) {
      CHECK(et_o2_optimizer_state_copy_moment_bits_v1(
                snapshot, p, m, out->moments[p][m], n, NULL) == 0);
    }
    for (uint32_t opt = 0u; opt < OPTION_COUNT; ++opt) {
      CHECK(et_o2_optimizer_state_option_bits_v1(
                snapshot, p, opt, &out->options[p][opt], NULL) == 0);
    }
  }
  CHECK(et_o2_optimizer_state_release_v1(snapshot, NULL) == 0);
}

static void verify_finite_nonzero_moments(const state_bits *st) {
  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const size_t n = param_elements(p);
    for (size_t i = 0u; i < n; ++i) {
      CHECK((st->values[p][i] & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000));
    }
    for (size_t m = 0u; m < MOMENT_COUNT; ++m) {
      uint32_t active = 0u;
      for (size_t i = 0u; i < n; ++i) {
        const uint32_t bits = st->moments[p][m][i];
        CHECK((bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000));
        if (m == ET_O2_MOMENT_EXP_AVG_SQ)
          CHECK((bits & UINT32_C(0x80000000)) == 0u);
        active |= bits & UINT32_C(0x7fffffff);
      }
      CHECK(active != 0u);
    }
  }
}

static void apply_o2_update(const live_model *model, const weights *gradient) {
  et_f32_tensor *numerators[PARAMETERS] = {0};
  et_f32_gradient_contribution_v1 contributions[PARAMETERS];
  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const size_t n = param_elements(p);
    uint32_t words[MAX_PARAM_ELEMENTS];
    for (size_t i = 0u; i < n; ++i) {
      CHECK(isfinite(gradient->data[p][i]));
      words[i] = float_to_bits(gradient->data[p][i]);
    }
    numerators[p] = new_tensor(param_shape(p), words, n);
    contributions[p] = (et_f32_gradient_contribution_v1){
        .struct_size = sizeof(contributions[p]),
        .destination = model->parameters[p],
        .weighted_numerator = numerators[p],
        .expected_ordinal = 0u,
    };
  }
  et_f32_gradient_plan *plan = NULL;
  CHECK(et_f32_gradient_plan_prepare_v1(PARAMETERS, contributions, 0x3f800000u,
                                        &plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_commit_v1(plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_release_v1(&plan, NULL) == 0);
  for (size_t p = 0u; p < PARAMETERS; ++p)
    CHECK(et_f32_tensor_destroy_v1(&numerators[p], NULL) == 0);
  CHECK(et_o2_optimizer_step_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_zero_grad_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
        0);
}

static double train_one_step(const et_kernel_runtime *runtime,
                             const live_model *model, float x[ELEMENTS],
                             const float target[ELEMENTS]) {
  weights *current = (weights *)calloc(1u, sizeof(*current));
  weights *gradient = (weights *)calloc(1u, sizeof(*gradient));
  CHECK(current != NULL && gradient != NULL);
  float dx[ELEMENTS];
  copy_model_weights(model, current);
  const double loss = block_loss(runtime, current, x, target, gradient, dx);
  CHECK(isfinite(loss));
  for (size_t i = 0u; i < ELEMENTS; ++i)
    CHECK(isfinite(dx[i]));
  apply_o2_update(model, gradient);
  free(gradient);
  free(current);
  return loss;
}

static double eval_model_loss(const et_kernel_runtime *runtime,
                              const live_model *model, float x[ELEMENTS],
                              const float target[ELEMENTS]) {
  weights *current = (weights *)calloc(1u, sizeof(*current));
  CHECK(current != NULL);
  copy_model_weights(model, current);
  const double loss = block_loss(runtime, current, x, target, NULL, NULL);
  CHECK(isfinite(loss));
  free(current);
  return loss;
}

/* ---------- IO5 Quantized Wire Format (ETIO5Q1 + SHA-256) ---------- */

static size_t encoded_tensor_bytes(enum quant_format fmt, size_t elements) {
  switch (fmt) {
  case FMT_F32:
    return elements * 4u;
  case FMT_F16:
  case FMT_BF16:
    return elements * 2u;
  case FMT_Q8_0: {
    size_t bytes = 0u;
    CHECK(et_io5_q8_0_byte_size(elements, &bytes) == ET_IO5_QUANT_OK);
    return bytes;
  }
  default:
    CHECK(0);
    return 0u;
  }
}

static void encode_wire_buffer(enum quant_format fmt, const weights *w,
                               uint64_t completed_updates, uint8_t **out_buf,
                               size_t *out_len) {
  size_t total_payload = 0u;
  for (size_t p = 0u; p < PARAMETERS; ++p)
    total_payload += encoded_tensor_bytes(fmt, param_elements(p));

  const size_t body_len =
      WIRE_HEADER_BYTES + PARAMETERS * WIRE_DESC_BYTES + total_payload;
  const size_t full_len = body_len + WIRE_SHA256_BYTES;
  uint8_t *buf = (uint8_t *)calloc(1u, full_len);
  CHECK(buf != NULL);

  memcpy(buf, WIRE_MAGIC, sizeof(WIRE_MAGIC));
  store_le32(buf + 8u, WIRE_VERSION);
  store_le32(buf + 12u, (uint32_t)fmt);
  store_le32(buf + 16u, WIDTH);
  store_le32(buf + 20u, FFN_WIDTH);
  store_le32(buf + 24u, HEADS);
  store_le32(buf + 28u, KV_HEADS);
  store_le32(buf + 32u, HEAD_WIDTH);
  store_le32(buf + 36u, PARAMETERS);
  store_le64(buf + 40u, completed_updates);
  store_le64(buf + 48u, (uint64_t)total_payload);

  uint8_t *desc_base = buf + WIRE_HEADER_BYTES;
  uint8_t *payload_base = desc_base + PARAMETERS * WIRE_DESC_BYTES;
  size_t payload_offset = 0u;

  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const parameter_shape s = param_shape(p);
    const size_t n = param_elements(p);
    const size_t n_bytes = encoded_tensor_bytes(fmt, n);
    uint8_t *desc = desc_base + p * WIRE_DESC_BYTES;
    store_le32(desc + 0u, (uint32_t)p);
    store_le32(desc + 4u, (uint32_t)s.rank);
    store_le64(desc + 8u, s.extents[0]);
    store_le64(desc + 16u, s.rank == 2u ? s.extents[1] : 0u);
    store_le64(desc + 24u, (uint64_t)n);
    store_le64(desc + 32u, (uint64_t)payload_offset);
    store_le64(desc + 40u, (uint64_t)n_bytes);

    uint8_t f32_le[MAX_PARAM_ELEMENTS * 4u];
    for (size_t i = 0u; i < n; ++i)
      store_le32(f32_le + i * 4u, float_to_bits(w->data[p][i]));

    uint8_t *dst = payload_base + payload_offset;
    switch (fmt) {
    case FMT_F32:
      CHECK(et_io5_validate_f32_finite(f32_le, n * 4u, n) == ET_IO5_QUANT_OK);
      memcpy(dst, f32_le, n * 4u);
      break;
    case FMT_F16:
      CHECK(et_io5_encode_f16(f32_le, n * 4u, dst, n_bytes, n) ==
            ET_IO5_QUANT_OK);
      break;
    case FMT_BF16:
      CHECK(et_io5_encode_bf16(f32_le, n * 4u, dst, n_bytes, n) ==
            ET_IO5_QUANT_OK);
      break;
    case FMT_Q8_0:
      CHECK(et_io5_quantize_q8_0(f32_le, n * 4u, dst, n_bytes, n) ==
            ET_IO5_QUANT_OK);
      break;
    default:
      CHECK(0);
    }
    payload_offset += n_bytes;
  }
  CHECK(payload_offset == total_payload);
  sha256_bytes(buf, body_len, buf + body_len);

  *out_buf = buf;
  *out_len = full_len;
}

static enum wire_status decode_wire_buffer(const uint8_t *buf, size_t len,
                                           enum quant_format expected_fmt,
                                           weights *out_weights,
                                           uint64_t *out_completed) {
  const size_t min_len =
      WIRE_HEADER_BYTES + PARAMETERS * WIRE_DESC_BYTES + WIRE_SHA256_BYTES;
  if (buf == NULL || len < min_len)
    return WIRE_ERR_TRUNCATED;

  const size_t body_len = len - WIRE_SHA256_BYTES;
  const size_t prefix_len = WIRE_HEADER_BYTES + PARAMETERS * WIRE_DESC_BYTES;
  if (memcmp(buf, WIRE_MAGIC, sizeof(WIRE_MAGIC)) == 0 &&
      load_le32(buf + 8u) == WIRE_VERSION) {
    const uint64_t declared_payload = load_le64(buf + 48u);
    if (declared_payload != (uint64_t)(body_len - prefix_len))
      return WIRE_ERR_TRUNCATED;
  }

  uint8_t computed[32];
  sha256_bytes(buf, body_len, computed);
  if (memcmp(computed, buf + body_len, WIRE_SHA256_BYTES) != 0)
    return WIRE_ERR_CHECKSUM;

  if (memcmp(buf, WIRE_MAGIC, sizeof(WIRE_MAGIC)) != 0 ||
      load_le32(buf + 8u) != WIRE_VERSION ||
      load_le32(buf + 12u) != (uint32_t)expected_fmt ||
      load_le32(buf + 16u) != WIDTH || load_le32(buf + 20u) != FFN_WIDTH ||
      load_le32(buf + 24u) != HEADS || load_le32(buf + 28u) != KV_HEADS ||
      load_le32(buf + 32u) != HEAD_WIDTH ||
      load_le32(buf + 36u) != PARAMETERS) {
    return WIRE_ERR_HEADER_MISMATCH;
  }

  const uint64_t completed = load_le64(buf + 40u);
  const uint64_t total_payload = load_le64(buf + 48u);
  if (total_payload != (uint64_t)(body_len - prefix_len))
    return WIRE_ERR_TRUNCATED;

  /* Stage into a temporary weights struct; commit ONLY if all 9 tensors pass
   * shape, byte-length, and codec validation. */
  weights *staged = (weights *)calloc(1u, sizeof(*staged));
  CHECK(staged != NULL);

  const uint8_t *desc_base = buf + WIRE_HEADER_BYTES;
  const uint8_t *payload_base = buf + prefix_len;
  size_t expected_offset = 0u;

  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const parameter_shape expected_shape = param_shape(p);
    const size_t expected_elems = param_elements(p);
    const size_t expected_bytes =
        encoded_tensor_bytes(expected_fmt, expected_elems);

    const uint8_t *desc = desc_base + p * WIRE_DESC_BYTES;
    const uint32_t param_id = load_le32(desc + 0u);
    const uint32_t rank = load_le32(desc + 4u);
    const uint64_t ext0 = load_le64(desc + 8u);
    const uint64_t ext1 = load_le64(desc + 16u);
    const uint64_t elems = load_le64(desc + 24u);
    const uint64_t offset = load_le64(desc + 32u);
    const uint64_t n_bytes = load_le64(desc + 40u);

    if (param_id != (uint32_t)p || rank != (uint32_t)expected_shape.rank ||
        ext0 != expected_shape.extents[0] ||
        ext1 != (expected_shape.rank == 2u ? expected_shape.extents[1] : 0u) ||
        elems != (uint64_t)expected_elems ||
        offset != (uint64_t)expected_offset ||
        n_bytes != (uint64_t)expected_bytes ||
        offset > total_payload || n_bytes > total_payload - offset) {
      free(staged);
      return WIRE_ERR_SHAPE_MISMATCH;
    }

    const uint8_t *src = payload_base + offset;
    uint8_t decoded_le[MAX_PARAM_ELEMENTS * 4u];
    et_io5_quant_status st = ET_IO5_QUANT_OK;
    switch (expected_fmt) {
    case FMT_F32:
      st = et_io5_validate_f32_finite(src, expected_bytes, expected_elems);
      if (st == ET_IO5_QUANT_OK)
        memcpy(decoded_le, src, expected_bytes);
      break;
    case FMT_F16:
      st = et_io5_decode_f16(src, expected_bytes, decoded_le,
                             expected_elems * 4u, expected_elems);
      break;
    case FMT_BF16:
      st = et_io5_decode_bf16(src, expected_bytes, decoded_le,
                              expected_elems * 4u, expected_elems);
      break;
    case FMT_Q8_0:
      st = et_io5_dequantize_q8_0(src, expected_bytes, decoded_le,
                                  expected_elems * 4u, expected_elems);
      break;
    default:
      free(staged);
      return WIRE_ERR_HEADER_MISMATCH;
    }
    if (st != ET_IO5_QUANT_OK) {
      free(staged);
      return st == ET_IO5_QUANT_ERR_NONFINITE ? WIRE_ERR_CODEC_NONFINITE
                                              : WIRE_ERR_CODEC_OTHER;
    }
    /* Double-check decoded F32 stream finiteness via IO5 validator. */
    st = et_io5_validate_f32_finite(decoded_le, expected_elems * 4u,
                                    expected_elems);
    if (st != ET_IO5_QUANT_OK) {
      free(staged);
      return WIRE_ERR_CODEC_NONFINITE;
    }
    for (size_t i = 0u; i < expected_elems; ++i)
      staged->data[p][i] = bits_to_float(load_le32(decoded_le + i * 4u));
    expected_offset += expected_bytes;
  }

  if (expected_offset != (size_t)total_payload) {
    free(staged);
    return WIRE_ERR_TRUNCATED;
  }

  *out_weights = *staged;
  if (out_completed != NULL)
    *out_completed = completed;
  free(staged);
  return WIRE_OK;
}

static void write_file_all(const char *path, const uint8_t *data, size_t len) {
  FILE *f = fopen(path, "wb");
  CHECK(f != NULL);
  CHECK(fwrite(data, 1u, len, f) == len);
  CHECK(fclose(f) == 0);
}

static void read_file_all(const char *path, uint8_t **out_data,
                          size_t *out_len) {
  FILE *f = fopen(path, "rb");
  CHECK(f != NULL);
  CHECK(fseek(f, 0, SEEK_END) == 0);
  const long sz = ftell(f);
  CHECK(sz >= 0);
  CHECK(fseek(f, 0, SEEK_SET) == 0);
  uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
  CHECK(buf != NULL);
  if (sz > 0)
    CHECK(fread(buf, 1u, (size_t)sz, f) == (size_t)sz);
  CHECK(fclose(f) == 0);
  *out_data = buf;
  *out_len = (size_t)sz;
}

static void join_path(char *dst, size_t cap, const char *dir,
                      const char *file) {
  const int n = snprintf(dst, cap, "%s/%s", dir, file);
  CHECK(n > 0 && (size_t)n < cap);
}

static void format_wire_path(char *dst, size_t cap, const char *dir,
                             enum quant_format fmt) {
  char name[64];
  const int n =
      snprintf(name, sizeof(name), "weights_%s.etq", FORMAT_NAMES[fmt]);
  CHECK(n > 0 && (size_t)n < sizeof(name));
  join_path(dst, cap, dir, name);
}

static enum quant_format parse_format(const char *name) {
  for (size_t i = 0u; i < FMT_COUNT; ++i) {
    if (strcmp(name, FORMAT_NAMES[i]) == 0)
      return (enum quant_format)i;
  }
  CHECK(0);
  return FMT_F32;
}

static void recompute_wire_sha(uint8_t *buf, size_t len) {
  CHECK(len > WIRE_SHA256_BYTES);
  const size_t body = len - WIRE_SHA256_BYTES;
  sha256_bytes(buf, body, buf + body);
}

/* ---------- Mode 1: producer ---------- */

static void run_producer(const char *dir) {
  et_kernel_runtime *mod5 = discover_mod5();
  weights *initial = (weights *)calloc(1u, sizeof(*initial));
  weights *split_weights = (weights *)calloc(1u, sizeof(*split_weights));
  state_bits *split_state = (state_bits *)calloc(1u, sizeof(*split_state));
  control_reference *ref = (control_reference *)calloc(1u, sizeof(*ref));
  CHECK(initial != NULL && split_weights != NULL && split_state != NULL &&
        ref != NULL);

  float x[ELEMENTS], target[ELEMENTS];
  initialize_fixture(initial, x, target);
  check_finite_differences(mod5, initial, x, target);

  /* Prefix phase: 2 live O2 AdamW updates with linear schedule. */
  const live_model prefix_model =
      create_live_model(initial, 1u, TOTAL_UPDATES);
  double prefix_losses[PREFIX_UPDATES + 1];
  for (size_t step = 0u; step < PREFIX_UPDATES; ++step)
    prefix_losses[step] = train_one_step(mod5, &prefix_model, x, target);
  prefix_losses[PREFIX_UPDATES] = eval_model_loss(mod5, &prefix_model, x, target);

  CHECK(wrapped_plans == PREFIX_UPDATES && wrapped_updates == PREFIX_UPDATES);
  for (size_t step = 1u; step <= PREFIX_UPDATES; ++step)
    CHECK(isfinite(prefix_losses[step]) &&
          prefix_losses[step] < prefix_losses[step - 1u]);

  capture_state(&prefix_model, split_state);
  CHECK(split_state->completed == PREFIX_UPDATES);
  verify_finite_nonzero_moments(split_state);
  copy_model_weights(&prefix_model, split_weights);

  /* Export 4 deterministic checksummed wire artifacts: F32, F16, BF16, Q8_0. */
  size_t wire_sizes[FMT_COUNT] = {0};
  char wire_hashes[FMT_COUNT][65];
  for (size_t f = 0u; f < FMT_COUNT; ++f) {
    uint8_t *buf = NULL;
    size_t len = 0u;
    encode_wire_buffer((enum quant_format)f, split_weights, PREFIX_UPDATES,
                       &buf, &len);
    char path[512];
    format_wire_path(path, sizeof(path), dir, (enum quant_format)f);
    write_file_all(path, buf, len);
    uint8_t digest[32];
    sha256_bytes(buf, len, digest);
    format_sha256_hex(digest, wire_hashes[f]);
    wire_sizes[f] = len;
    free(buf);
  }

  /* In-memory uninterrupted 5-update control (fresh O2 reset at step 2). */
  const live_model control_model =
      create_live_model(split_weights, 1u, CONTINUE_UPDATES + 1u);
  double control_losses[CONTINUE_UPDATES + 1];
  for (size_t step = 0u; step < CONTINUE_UPDATES; ++step)
    control_losses[step] = train_one_step(mod5, &control_model, x, target);
  control_losses[CONTINUE_UPDATES] =
      eval_model_loss(mod5, &control_model, x, target);

  CHECK(wrapped_plans == TOTAL_UPDATES && wrapped_updates == TOTAL_UPDATES);
  /* Loss before update 3 must match post-update-2 loss bit-for-bit. */
  CHECK(memcmp(&control_losses[0], &prefix_losses[PREFIX_UPDATES],
               sizeof(double)) == 0);
  for (size_t step = 1u; step <= CONTINUE_UPDATES; ++step)
    CHECK(isfinite(control_losses[step]) &&
          control_losses[step] < control_losses[step - 1u]);

  ref->magic = CONTROL_REF_MAGIC;
  ref->version = CONTROL_REF_VERSION;
  memcpy(ref->split_weights, split_state->values, sizeof(ref->split_weights));
  memcpy(ref->prefix_losses, prefix_losses, sizeof(prefix_losses));
  memcpy(ref->continue_losses, control_losses, sizeof(control_losses));
  capture_state(&control_model, &ref->final_state);
  CHECK(ref->final_state.completed == CONTINUE_UPDATES);
  verify_finite_nonzero_moments(&ref->final_state);

  char ref_path[512];
  join_path(ref_path, sizeof(ref_path), dir, "control_reference.bin");
  write_file_all(ref_path, (const uint8_t *)ref, sizeof(*ref));

  printf("PRODUCER PASS: mod5-gqa[1x16x32,ffn=64,hq=4,hkv=2,dh=8] params=%zu "
         "prefix_updates=%u total_control_updates=%u wrapped_plans=%u "
         "wrapped_steps=%u loss=%.9g->%.9g->%.9g control_final=%.9g "
         "bytes[f32=%zu,f16=%zu,bf16=%zu,q8_0=%zu] "
         "sha256[f32=%.16s,f16=%.16s,bf16=%.16s,q8_0=%.16s]\n",
         total_model_elements(), (unsigned)PREFIX_UPDATES,
         (unsigned)TOTAL_UPDATES, wrapped_plans, wrapped_updates,
         prefix_losses[0], prefix_losses[1], prefix_losses[2],
         control_losses[CONTINUE_UPDATES], wire_sizes[FMT_F32],
         wire_sizes[FMT_F16], wire_sizes[FMT_BF16], wire_sizes[FMT_Q8_0],
         wire_hashes[FMT_F32], wire_hashes[FMT_F16], wire_hashes[FMT_BF16],
         wire_hashes[FMT_Q8_0]);

  free(ref);
  free(split_state);
  free(split_weights);
  free(initial);
  et_kernel_runtime_destroy(mod5);
}

/* ---------- Mode 2: corrupt-reject ---------- */

static void run_corrupt_reject(const char *dir) {
  weights *initial = (weights *)calloc(1u, sizeof(*initial));
  weights *sentinel = (weights *)calloc(1u, sizeof(*sentinel));
  weights *dst = (weights *)calloc(1u, sizeof(*dst));
  state_bits *before = (state_bits *)calloc(1u, sizeof(*before));
  state_bits *after = (state_bits *)calloc(1u, sizeof(*after));
  CHECK(initial != NULL && sentinel != NULL && dst != NULL && before != NULL &&
        after != NULL);

  float x[ELEMENTS], target[ELEMENTS];
  initialize_fixture(initial, x, target);
  const live_model live =
      create_live_model(initial, 1u, CONTINUE_UPDATES + 1u);
  capture_state(&live, before);

  memset(sentinel, 0x5a, sizeof(*sentinel));
  *dst = *sentinel;

  unsigned rejected_cases = 0u;

  /* 1. Bit-flipped wire payloads across F32, F16, BF16, Q8_0 (checksum mismatch). */
  for (size_t f = 0u; f < FMT_COUNT; ++f) {
    char path[512];
    format_wire_path(path, sizeof(path), dir, (enum quant_format)f);
    uint8_t *buf = NULL;
    size_t len = 0u;
    read_file_all(path, &buf, &len);
    const size_t payload_start =
        WIRE_HEADER_BYTES + PARAMETERS * WIRE_DESC_BYTES;
    buf[payload_start + 7u] ^= 0x01u;
    const enum wire_status st =
        decode_wire_buffer(buf, len, (enum quant_format)f, dst, NULL);
    CHECK(st == WIRE_ERR_CHECKSUM);
    CHECK(memcmp(dst, sentinel, sizeof(*sentinel)) == 0);
    free(buf);
    ++rejected_cases;
  }

  /* 2. Truncated wire buffers (1-byte truncation + short header truncation). */
  {
    char path[512];
    format_wire_path(path, sizeof(path), dir, FMT_Q8_0);
    uint8_t *buf = NULL;
    size_t len = 0u;
    read_file_all(path, &buf, &len);
    CHECK(decode_wire_buffer(buf, len - 1u, FMT_Q8_0, dst, NULL) ==
          WIRE_ERR_TRUNCATED);
    CHECK(memcmp(dst, sentinel, sizeof(*sentinel)) == 0);
    CHECK(decode_wire_buffer(buf, WIRE_HEADER_BYTES - 4u, FMT_Q8_0, dst,
                             NULL) == WIRE_ERR_TRUNCATED);
    CHECK(memcmp(dst, sentinel, sizeof(*sentinel)) == 0);
    free(buf);
    rejected_cases += 2u;
  }

  /* 3. Wrong tensor shape / header mismatch (with VALID recomputed SHA-256!). */
  {
    char path[512];
    format_wire_path(path, sizeof(path), dir, FMT_Q8_0);
    uint8_t *buf = NULL;
    size_t len = 0u;
    read_file_all(path, &buf, &len);

    /* 3a: Mutate GAMMA2 descriptor from rank=1 [32] to rank=2 [1, 32]. */
    uint8_t *shape_mut = (uint8_t *)malloc(len);
    CHECK(shape_mut != NULL);
    memcpy(shape_mut, buf, len);
    uint8_t *gamma2_desc =
        shape_mut + WIRE_HEADER_BYTES + GAMMA2 * WIRE_DESC_BYTES;
    store_le32(gamma2_desc + 4u, 2u);
    store_le64(gamma2_desc + 8u, 1u);
    store_le64(gamma2_desc + 16u, WIDTH);
    recompute_wire_sha(shape_mut, len);
    CHECK(decode_wire_buffer(shape_mut, len, FMT_Q8_0, dst, NULL) ==
          WIRE_ERR_SHAPE_MISMATCH);
    CHECK(memcmp(dst, sentinel, sizeof(*sentinel)) == 0);
    free(shape_mut);
    ++rejected_cases;

    /* 3b: Mutate header kv_heads from 2 to 1 with valid SHA-256. */
    uint8_t *hdr_mut = (uint8_t *)malloc(len);
    CHECK(hdr_mut != NULL);
    memcpy(hdr_mut, buf, len);
    store_le32(hdr_mut + 28u, 1u);
    recompute_wire_sha(hdr_mut, len);
    CHECK(decode_wire_buffer(hdr_mut, len, FMT_Q8_0, dst, NULL) ==
          WIRE_ERR_HEADER_MISMATCH);
    CHECK(memcmp(dst, sentinel, sizeof(*sentinel)) == 0);
    free(hdr_mut);
    ++rejected_cases;

    /* 3c: Wrong expected format tag with valid SHA-256. */
    CHECK(decode_wire_buffer(buf, len, FMT_F16, dst, NULL) ==
          WIRE_ERR_HEADER_MISMATCH);
    CHECK(memcmp(dst, sentinel, sizeof(*sentinel)) == 0);
    ++rejected_cases;

    free(buf);
  }

  /* 4. Nonfinite NaN and Inf payloads across F32, F16, BF16, and Q8_0 scale
   *    (each with VALID recomputed SHA-256 so the codec itself must reject!). */
  {
    const size_t payload_start =
        WIRE_HEADER_BYTES + PARAMETERS * WIRE_DESC_BYTES;
    const uint32_t f32_bad[2] = {UINT32_C(0x7fc00000), UINT32_C(0x7f800000)};
    const uint16_t f16_bad[2] = {UINT16_C(0x7e00), UINT16_C(0x7c00)};
    const uint16_t bf16_bad[2] = {UINT16_C(0x7fc0), UINT16_C(0x7f80)};

    for (size_t f = 0u; f < FMT_COUNT; ++f) {
      char path[512];
      format_wire_path(path, sizeof(path), dir, (enum quant_format)f);
      uint8_t *orig = NULL;
      size_t len = 0u;
      read_file_all(path, &orig, &len);
      for (size_t kind = 0u; kind < 2u; ++kind) {
        uint8_t *buf = (uint8_t *)malloc(len);
        CHECK(buf != NULL);
        memcpy(buf, orig, len);
        uint8_t *p = buf + payload_start;
        if (f == FMT_F32) {
          store_le32(p + 12u, f32_bad[kind]);
        } else if (f == FMT_F16) {
          p[6] = (uint8_t)(f16_bad[kind] & 0xffu);
          p[7] = (uint8_t)(f16_bad[kind] >> 8u);
        } else if (f == FMT_BF16) {
          p[6] = (uint8_t)(bf16_bad[kind] & 0xffu);
          p[7] = (uint8_t)(bf16_bad[kind] >> 8u);
        } else {
          /* Q8_0 block 1 starts at byte 34; first 2 bytes are LE f16 scale. */
          p[ET_IO5_Q8_0_BLOCK_BYTES + 0u] = (uint8_t)(f16_bad[kind] & 0xffu);
          p[ET_IO5_Q8_0_BLOCK_BYTES + 1u] = (uint8_t)(f16_bad[kind] >> 8u);
        }
        recompute_wire_sha(buf, len);
        const enum wire_status st =
            decode_wire_buffer(buf, len, (enum quant_format)f, dst, NULL);
        CHECK(st == WIRE_ERR_CODEC_NONFINITE);
        CHECK(memcmp(dst, sentinel, sizeof(*sentinel)) == 0);
        free(buf);
        ++rejected_cases;
      }
      free(orig);
    }
  }

  capture_state(&live, after);
  CHECK(memcmp(before, after, sizeof(*before)) == 0);
  CHECK(wrapped_plans == 0u && wrapped_updates == 0u);

  printf("CORRUPT-REJECT PASS: rejected=%u (bitflip=4, truncated=2, "
         "shape_header=3, nonfinite_nan_inf=8) live_state_unchanged=1 "
         "wrapped_plans=%u wrapped_steps=%u\n",
         rejected_cases, wrapped_plans, wrapped_updates);

  free(after);
  free(before);
  free(dst);
  free(sentinel);
  free(initial);
}

/* ---------- Mode 3: continue ---------- */

static void run_continue(const char *dir, enum quant_format fmt) {
  et_kernel_runtime *mod5 = discover_mod5();
  weights *initial = (weights *)calloc(1u, sizeof(*initial));
  weights *reloaded = (weights *)calloc(1u, sizeof(*reloaded));
  state_bits *final_state = (state_bits *)calloc(1u, sizeof(*final_state));
  CHECK(initial != NULL && reloaded != NULL && final_state != NULL);

  float x[ELEMENTS], target[ELEMENTS];
  initialize_fixture(initial, x, target);

  /* Load the wire artifact for `fmt`. */
  char wire_path[512];
  format_wire_path(wire_path, sizeof(wire_path), dir, fmt);
  uint8_t *wire_buf = NULL;
  size_t wire_len = 0u;
  read_file_all(wire_path, &wire_buf, &wire_len);

  uint64_t wire_completed = 0u;
  CHECK(decode_wire_buffer(wire_buf, wire_len, fmt, reloaded,
                           &wire_completed) == WIRE_OK);
  CHECK(wire_completed == PREFIX_UPDATES);
  free(wire_buf);

  /* Read control reference purely for exact verification & error reporting. */
  char ref_path[512];
  join_path(ref_path, sizeof(ref_path), dir, "control_reference.bin");
  uint8_t *ref_buf = NULL;
  size_t ref_len = 0u;
  read_file_all(ref_path, &ref_buf, &ref_len);
  CHECK(ref_len == sizeof(control_reference));
  control_reference *ref = (control_reference *)malloc(sizeof(*ref));
  CHECK(ref != NULL);
  memcpy(ref, ref_buf, sizeof(*ref));
  free(ref_buf);
  CHECK(ref->magic == CONTROL_REF_MAGIC && ref->version == CONTROL_REF_VERSION);

  /* Measure reload-boundary weight error vs exact step-2 F32 weights. */
  double max_abs_w_err = 0.0;
  double sum_sq_w_err = 0.0;
  size_t elem_count = 0u;
  int exact_weight_bits = 1;
  for (size_t p = 0u; p < PARAMETERS; ++p) {
    const size_t n = param_elements(p);
    for (size_t i = 0u; i < n; ++i) {
      const uint32_t got_bits = float_to_bits(reloaded->data[p][i]);
      const uint32_t exp_bits = ref->split_weights[p][i];
      if (got_bits != exp_bits)
        exact_weight_bits = 0;
      const double diff =
          fabs((double)reloaded->data[p][i] - (double)bits_to_float(exp_bits));
      if (diff > max_abs_w_err)
        max_abs_w_err = diff;
      sum_sq_w_err += diff * diff;
      ++elem_count;
    }
  }
  const double rmse_w_err = sqrt(sum_sq_w_err / (double)elem_count);

  if (fmt == FMT_F32) {
    CHECK(exact_weight_bits == 1 && max_abs_w_err == 0.0);
  } else if (fmt == FMT_F16) {
    CHECK(exact_weight_bits == 0 && max_abs_w_err > 0.0 &&
          max_abs_w_err <= 1e-3);
  } else if (fmt == FMT_BF16) {
    CHECK(exact_weight_bits == 0 && max_abs_w_err > 0.0 &&
          max_abs_w_err <= 1e-2);
  } else {
    CHECK(exact_weight_bits == 0 && max_abs_w_err > 0.0 &&
          max_abs_w_err <= 1e-2);
  }

  /* Create brand-new MOD5 + O2 AdamW instance from reloaded weights and run
   * 3 further live updates (updates 3..5). */
  const live_model model =
      create_live_model(reloaded, 1u, CONTINUE_UPDATES + 1u);
  double losses[CONTINUE_UPDATES + 1];
  for (size_t step = 0u; step < CONTINUE_UPDATES; ++step)
    losses[step] = train_one_step(mod5, &model, x, target);
  losses[CONTINUE_UPDATES] = eval_model_loss(mod5, &model, x, target);

  CHECK(wrapped_plans == CONTINUE_UPDATES &&
        wrapped_updates == CONTINUE_UPDATES);

  /* Strict monotonic loss reduction across continued updates 3..5. */
  for (size_t step = 1u; step <= CONTINUE_UPDATES; ++step) {
    CHECK(isfinite(losses[step]) && losses[step] < losses[step - 1u]);
  }

  capture_state(&model, final_state);
  CHECK(final_state->completed == CONTINUE_UPDATES);
  verify_finite_nonzero_moments(final_state);

  const double step3_loss_delta = fabs(losses[0] - ref->continue_losses[0]);
  const double step5_loss_delta =
      fabs(losses[CONTINUE_UPDATES] - ref->continue_losses[CONTINUE_UPDATES]);

  if (fmt == FMT_F32) {
    /* Bit-for-bit equality with uninterrupted 5-update control (fresh O2 at
     * step 2) across all losses, weights, moments, options, and schedule! */
    CHECK(memcmp(losses, ref->continue_losses, sizeof(losses)) == 0);
    CHECK(memcmp(final_state, &ref->final_state, sizeof(*final_state)) == 0);
    CHECK(step3_loss_delta == 0.0 && step5_loss_delta == 0.0);
  } else {
    CHECK(step3_loss_delta <= 1e-2 && step5_loss_delta <= 1e-2);
  }

  printf("CONTINUE[%s] PASS: wire_bytes=%zu max_w_err=%.9g rmse_w_err=%.9g "
         "step3_loss=%.9g step3_loss_delta=%.9g step4_loss=%.9g "
         "step5_loss=%.9g final_loss=%.9g final_loss_delta=%.9g "
         "exact_control_bits=%d wrapped_plans=%u wrapped_steps=%u\n",
         FORMAT_NAMES[fmt], wire_len, max_abs_w_err, rmse_w_err, losses[0],
         step3_loss_delta, losses[1], losses[2], losses[3], step5_loss_delta,
         fmt == FMT_F32 ? 1 : 0, wrapped_plans, wrapped_updates);

  free(ref);
  free(final_state);
  free(reloaded);
  free(initial);
  et_kernel_runtime_destroy(mod5);
}

int main(int argc, char **argv) {
  CHECK(et_io5_quant_abi_version() ==
        ((ET_IO5_QUANT_ABI_MAJOR << 16u) | ET_IO5_QUANT_ABI_MINOR));
  CHECK(PARAM_NAMES[0] != NULL && PARAM_NAMES[PARAMETERS - 1] != NULL);

  const char *mode = NULL;
  const char *dir = NULL;
  const char *fmt_name = NULL;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      mode = argv[++i];
    } else if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
      dir = argv[++i];
    } else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
      fmt_name = argv[++i];
    } else {
      fprintf(stderr, "unexpected argument: %s\n", argv[i]);
      return EXIT_FAILURE;
    }
  }
  CHECK(mode != NULL && dir != NULL);

  if (strcmp(mode, "producer") == 0) {
    run_producer(dir);
  } else if (strcmp(mode, "corrupt-reject") == 0) {
    run_corrupt_reject(dir);
  } else if (strcmp(mode, "continue") == 0) {
    CHECK(fmt_name != NULL);
    run_continue(dir, parse_format(fmt_name));
  } else {
    fprintf(stderr, "unknown mode: %s\n", mode);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
