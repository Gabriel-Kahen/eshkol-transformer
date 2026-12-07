#include "eshkol_transformer/mod5_primitives_abi.h"
#include "eshkol_transformer/pa4_wider_attention_abi.h"
#include "o2_optimizer_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

_Static_assert(sizeof(float) == sizeof(uint32_t),
               "IEEE binary32 float width required");

#define ARRAY_COUNT(a) (sizeof(a) / sizeof((a)[0]))
#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);          \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

/* Wider admitted shape jointly supported by PA4-Wider ([1,4,2,16,16,8]) and
 * MOD5 K1 RMSNorm ([1,16,32]) and SwiGLU ([1,16,64]). */
enum {
  LAYERS = 2,
  BATCHES = 1,
  TOKENS = 16,
  HEADS_Q = 4,
  HEADS_KV = 2,
  HEAD_DIM = 8,
  WIDTH = HEADS_Q * HEAD_DIM,      /* 32 */
  KV_WIDTH = HEADS_KV * HEAD_DIM,  /* 16 */
  FFN_WIDTH = 64,
  ROWS = BATCHES * TOKENS,         /* 16 */
  ELEMENTS = ROWS * WIDTH,         /* 512 */
  KV_ELEMENTS = ROWS * KV_WIDTH,   /* 256 */
  FFN_ELEMENTS = ROWS * FFN_WIDTH, /* 1024 */
  PARAMS_PER_LAYER = 9,
  TOTAL_PARAMS = LAYERS * PARAMS_PER_LAYER, /* 18 */
  MAX_PARAM_ELEMENTS = FFN_WIDTH * WIDTH,   /* 2048 */
  UPDATES = 4,
  MOMENT_COUNT = 2,
  OPTION_COUNT = ET_O2_OPTION_WEIGHT_DECAY + 1
};

enum layer_param {
  P_GAMMA1 = 0,
  P_WQ = 1,
  P_WK = 2,
  P_WV = 3,
  P_WO = 4,
  P_GAMMA2 = 5,
  P_WGATE = 6,
  P_WUP = 7,
  P_WDOWN = 8
};

enum fault_kind {
  FAULT_NONE = 0,
  FAULT_FWD_MASK_L1 = 1,
  FAULT_BWD_NAN_DO_L1 = 2,
  FAULT_BWD_MASK_L0 = 3
};

static const uint64_t g_ntd_shape[] = {BATCHES, TOKENS, WIDTH};
static const uint64_t g_ffn_shape[] = {BATCHES, TOKENS, FFN_WIDTH};
static const uint64_t g_gamma_shape[] = {WIDTH};
static const uint64_t g_attn_req_shape[] = {BATCHES, HEADS_Q, HEADS_KV,
                                            TOKENS,  TOKENS,  HEAD_DIM};
static const uint64_t g_q_shape[] = {BATCHES, HEADS_Q, TOKENS, HEAD_DIM};
static const uint64_t g_kv_shape[] = {BATCHES, HEADS_KV, TOKENS, HEAD_DIM};
static const uint64_t g_pos_shape[] = {BATCHES, TOKENS};
static const uint64_t g_mask_shape[] = {BATCHES, TOKENS, TOKENS};

/* Linker --wrap counters proving O2 atomicity on boundary faults. */
static unsigned g_plan_prepare_calls = 0u;
static unsigned g_optimizer_step_calls = 0u;

int32_t __real_et_f32_gradient_plan_prepare_v1(
    size_t, const et_f32_gradient_contribution_v1 *, uint32_t,
    et_f32_gradient_plan **, et_f32_tensor_error *);
int32_t __wrap_et_f32_gradient_plan_prepare_v1(
    size_t count, const et_f32_gradient_contribution_v1 *rows, uint32_t weight,
    et_f32_gradient_plan **plan, et_f32_tensor_error *error) {
  ++g_plan_prepare_calls;
  return __real_et_f32_gradient_plan_prepare_v1(count, rows, weight, plan,
                                                error);
}

int32_t __real_et_o2_optimizer_step_v1(et_o2_optimizer *, et_o2_error_v1 *);
int32_t __wrap_et_o2_optimizer_step_v1(et_o2_optimizer *optimizer,
                                       et_o2_error_v1 *error) {
  ++g_optimizer_step_calls;
  return __real_et_o2_optimizer_step_v1(optimizer, error);
}

typedef struct param_shape {
  size_t rank;
  uint64_t extents[2];
} param_shape;

static size_t param_count(size_t index) {
  switch (index % PARAMS_PER_LAYER) {
  case P_GAMMA1:
  case P_GAMMA2:
    return WIDTH;
  case P_WQ:
  case P_WO:
    return WIDTH * WIDTH;
  case P_WK:
  case P_WV:
    return KV_WIDTH * WIDTH;
  case P_WGATE:
  case P_WUP:
    return FFN_WIDTH * WIDTH;
  case P_WDOWN:
    return WIDTH * FFN_WIDTH;
  default:
    CHECK(0);
    return 0u;
  }
}

static param_shape get_param_shape(size_t index) {
  switch (index % PARAMS_PER_LAYER) {
  case P_GAMMA1:
  case P_GAMMA2:
    return (param_shape){1u, {WIDTH, 0u}};
  case P_WQ:
  case P_WO:
    return (param_shape){2u, {WIDTH, WIDTH}};
  case P_WK:
  case P_WV:
    return (param_shape){2u, {KV_WIDTH, WIDTH}};
  case P_WGATE:
  case P_WUP:
    return (param_shape){2u, {FFN_WIDTH, WIDTH}};
  case P_WDOWN:
    return (param_shape){2u, {WIDTH, FFN_WIDTH}};
  default:
    CHECK(0);
    return (param_shape){0u, {0u, 0u}};
  }
}

typedef struct model_weights {
  float data[TOTAL_PARAMS][MAX_PARAM_ELEMENTS];
} model_weights;

typedef struct layer_activations {
  float norm1[ELEMENTS];
  float q_tok[ELEMENTS];
  float k_tok[KV_ELEMENTS];
  float v_tok[KV_ELEMENTS];
  float q_packed[ELEMENTS];
  float k_packed[KV_ELEMENTS];
  float v_packed[KV_ELEMENTS];
  float attn_packed[ELEMENTS];
  float attn_tok[ELEMENTS];
  float projected[ELEMENTS];
  float residual[ELEMENTS];
  float norm2[ELEMENTS];
  float gate[FFN_ELEMENTS];
  float up[FFN_ELEMENTS];
  float hidden[FFN_ELEMENTS];
  float ffn[ELEMENTS];
  float output[ELEMENTS];
} layer_activations;

typedef struct model_activations {
  layer_activations layer[LAYERS];
} model_activations;

typedef struct attn_grads {
  float dq[LAYERS][ELEMENTS];
  float dk[LAYERS][KV_ELEMENTS];
  float dv[LAYERS][KV_ELEMENTS];
} attn_grads;

typedef struct attention_policy {
  int64_t query_pos[TOKENS];
  int64_t key_pos[TOKENS];
  uint8_t mask[TOKENS * TOKENS];
} attention_policy;

typedef struct live_model {
  et_f32_parameter *parameters[TOTAL_PARAMS];
  et_o2_optimizer *optimizer;
} live_model;

typedef struct state_bits {
  uint32_t values[TOTAL_PARAMS][MAX_PARAM_ELEMENTS];
  uint32_t moments[TOTAL_PARAMS][MOMENT_COUNT][MAX_PARAM_ELEMENTS];
  uint32_t options[TOTAL_PARAMS][OPTION_COUNT];
  uint64_t completed;
  uint32_t schedule_factor;
} state_bits;

typedef struct step_record {
  double loss_before;
  float output[ELEMENTS];
  attn_grads attn_grad;
  model_weights param_grad;
  state_bits post_state;
} step_record;

typedef struct trajectory {
  step_record steps[UPDATES];
  double final_loss;
  float final_output[ELEMENTS];
} trajectory;

typedef struct diff_metrics {
  double max_abs;
  double max_rel;
} diff_metrics;

static void update_diff(diff_metrics *m, double a, double b) {
  const double d = fabs(a - b);
  const double denom = fmax(fabs(a), fabs(b));
  const double r = denom > 0.0 ? d / denom : 0.0;
  if (d > m->max_abs)
    m->max_abs = d;
  if (r > m->max_rel)
    m->max_rel = r;
}

static const et_kernel_provider_v1 *resolve_provider(void *context,
                                                     const char *symbol) {
  const et_kernel_provider_v1 *provider = (const et_kernel_provider_v1 *)context;
  return strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0 ? provider : NULL;
}

static et_kernel_runtime *discover_provider(const et_kernel_provider_v1 *prov) {
  et_kernel_runtime *runtime = NULL;
  et_kernel_error error = {0};
  CHECK(et_kernel_runtime_discover(resolve_provider, (void *)prov, &runtime,
                                   &error) == 0);
  CHECK(runtime != NULL);
  return runtime;
}

static et_kernel_tensor_view_v1 make_view(void *data, const char *dtype,
                                          size_t rank, const uint64_t *shape) {
  size_t bytes = strcmp(dtype, "i64") == 0    ? sizeof(int64_t)
                 : strcmp(dtype, "bool") == 0 ? sizeof(uint8_t)
                                              : sizeof(float);
  for (size_t d = 0; d < rank; ++d)
    bytes *= shape[d];
  return (et_kernel_tensor_view_v1){sizeof(et_kernel_tensor_view_v1),
                                    data,
                                    bytes,
                                    dtype,
                                    "cpu",
                                    ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR,
                                    0u,
                                    rank,
                                    shape};
}

static et_kernel_call_v1 make_call(const char *cap,
                                   const et_kernel_request_v1 *request,
                                   size_t ni, const void *in, size_t no,
                                   void *out) {
  const size_t stride = sizeof(et_kernel_tensor_view_v1);
  return (et_kernel_call_v1){sizeof(et_kernel_call_v1),
                             cap,
                             request,
                             ni,
                             stride,
                             ni * stride,
                             in,
                             no,
                             stride,
                             no * stride,
                             out};
}

static void verify_capabilities(const et_kernel_runtime *mod5,
                                const et_kernel_runtime *pa4_ref,
                                const et_kernel_runtime *pa4_online) {
  const et_kernel_capability_v1 *cap = NULL;
  et_kernel_error error = {0};
  const char *const rms_ops[] = {"rmsnorm.forward", "rmsnorm.backward"};
  const char *const glu_ops[] = {"swiglu.forward", "swiglu.backward"};
  const char *const attn_ops[] = {"causal-attention.forward",
                                  "causal-attention.backward"};

  for (size_t i = 0; i < ARRAY_COUNT(rms_ops); ++i) {
    const et_kernel_request_v1 req = {sizeof(req), rms_ops[i], "f32", "cpu",
                                      3u,          g_ntd_shape, 1u,   {0}};
    cap = NULL;
    CHECK(et_kernel_runtime_capability_require(mod5, "kernel.rmsnorm", &req,
                                               &cap, &error) == 0);
    CHECK(cap != NULL && cap->status == ET_KERNEL_CAPABILITY_VERIFIED &&
          cap->deterministic == 1u &&
          strcmp(cap->implementation, "mod5.cpu-f32.serial") == 0);
  }
  for (size_t i = 0; i < ARRAY_COUNT(glu_ops); ++i) {
    const et_kernel_request_v1 req = {sizeof(req), glu_ops[i], "f32", "cpu",
                                      3u,          g_ffn_shape, 1u,   {0}};
    cap = NULL;
    CHECK(et_kernel_runtime_capability_require(mod5, "kernel.swiglu", &req,
                                               &cap, &error) == 0);
    CHECK(cap != NULL && cap->status == ET_KERNEL_CAPABILITY_VERIFIED &&
          cap->deterministic == 1u &&
          strcmp(cap->implementation, "mod5.cpu-f32.serial") == 0);
  }
  for (size_t i = 0; i < ARRAY_COUNT(attn_ops); ++i) {
    const et_kernel_request_v1 req = {sizeof(req),    attn_ops[i], "f32", "cpu",
                                      6u,             g_attn_req_shape,
                                      1u,             {0}};
    cap = NULL;
    CHECK(et_kernel_runtime_capability_require(
              pa4_ref, "kernel.causal-attention", &req, &cap, &error) == 0);
    CHECK(cap != NULL && cap->status == ET_KERNEL_CAPABILITY_VERIFIED &&
          cap->deterministic == 1u &&
          strcmp(cap->implementation, "pa4-wider.cpu-f32.reference") == 0);

    cap = NULL;
    CHECK(et_kernel_runtime_capability_require(
              pa4_online, "kernel.causal-attention", &req, &cap, &error) == 0);
    CHECK(cap != NULL && cap->status == ET_KERNEL_CAPABILITY_VERIFIED &&
          cap->deterministic == 1u &&
          strcmp(cap->implementation, "pa4-wider.cpu-f32.online") == 0);
  }
}

static int32_t dispatch_rmsnorm(const et_kernel_runtime *mod5, float *x,
                                float *gamma, float *upstream, float *y,
                                float *dgamma, et_kernel_error *error) {
  float epsilon = 0.125f;
  const int backward = upstream != NULL;
  const et_kernel_request_v1 req = {sizeof(req),
                                    backward ? "rmsnorm.backward"
                                             : "rmsnorm.forward",
                                    "f32",
                                    "cpu",
                                    3u,
                                    g_ntd_shape,
                                    1u,
                                    {0}};
  const et_kernel_tensor_view_v1 in[] = {
      make_view(x, "f32", 3u, g_ntd_shape),
      make_view(gamma, "f32", 1u, g_gamma_shape),
      make_view(&epsilon, "f32", 0u, NULL),
      make_view(upstream, "f32", 3u, g_ntd_shape)};
  et_kernel_tensor_view_v1 out[] = {
      make_view(y, "f32", 3u, g_ntd_shape),
      make_view(dgamma, "f32", 1u, g_gamma_shape)};
  const et_kernel_call_v1 call = make_call(
      "kernel.rmsnorm", &req, backward ? 4u : 3u, in, backward ? 2u : 1u, out);
  return et_kernel_runtime_dispatch(mod5, &call, error);
}

static int32_t dispatch_swiglu(const et_kernel_runtime *mod5, float *gate,
                               float *up, float *upstream, float *y, float *dup,
                               et_kernel_error *error) {
  const int backward = upstream != NULL;
  const et_kernel_request_v1 req = {sizeof(req),
                                    backward ? "swiglu.backward"
                                             : "swiglu.forward",
                                    "f32",
                                    "cpu",
                                    3u,
                                    g_ffn_shape,
                                    1u,
                                    {0}};
  const et_kernel_tensor_view_v1 in[] = {
      make_view(gate, "f32", 3u, g_ffn_shape),
      make_view(up, "f32", 3u, g_ffn_shape),
      make_view(upstream, "f32", 3u, g_ffn_shape)};
  et_kernel_tensor_view_v1 out[] = {make_view(y, "f32", 3u, g_ffn_shape),
                                    make_view(dup, "f32", 3u, g_ffn_shape)};
  const et_kernel_call_v1 call = make_call(
      "kernel.swiglu", &req, backward ? 3u : 2u, in, backward ? 2u : 1u, out);
  return et_kernel_runtime_dispatch(mod5, &call, error);
}

static int32_t dispatch_pa4_forward(const et_kernel_runtime *pa4, float *q,
                                    float *k, float *v,
                                    attention_policy *policy, float *output,
                                    et_kernel_error *error) {
  const et_kernel_request_v1 req = {sizeof(req),
                                    "causal-attention.forward",
                                    "f32",
                                    "cpu",
                                    6u,
                                    g_attn_req_shape,
                                    1u,
                                    {0}};
  const et_kernel_tensor_view_v1 in[] = {
      make_view(q, "f32", 4u, g_q_shape),
      make_view(k, "f32", 4u, g_kv_shape),
      make_view(v, "f32", 4u, g_kv_shape),
      make_view(policy->query_pos, "i64", 2u, g_pos_shape),
      make_view(policy->key_pos, "i64", 2u, g_pos_shape),
      make_view(policy->mask, "bool", 3u, g_mask_shape)};
  et_kernel_tensor_view_v1 out[] = {make_view(output, "f32", 4u, g_q_shape)};
  const et_kernel_call_v1 call =
      make_call("kernel.causal-attention", &req, 6u, in, 1u, out);
  return et_kernel_runtime_dispatch(pa4, &call, error);
}

static int32_t dispatch_pa4_backward(const et_kernel_runtime *pa4, float *q,
                                     float *k, float *v,
                                     attention_policy *policy, float *upstream,
                                     float *dq, float *dk, float *dv,
                                     et_kernel_error *error) {
  const et_kernel_request_v1 req = {sizeof(req),
                                    "causal-attention.backward",
                                    "f32",
                                    "cpu",
                                    6u,
                                    g_attn_req_shape,
                                    1u,
                                    {0}};
  const et_kernel_tensor_view_v1 in[] = {
      make_view(q, "f32", 4u, g_q_shape),
      make_view(k, "f32", 4u, g_kv_shape),
      make_view(v, "f32", 4u, g_kv_shape),
      make_view(policy->query_pos, "i64", 2u, g_pos_shape),
      make_view(policy->key_pos, "i64", 2u, g_pos_shape),
      make_view(policy->mask, "bool", 3u, g_mask_shape),
      make_view(upstream, "f32", 4u, g_q_shape)};
  et_kernel_tensor_view_v1 out[] = {make_view(dq, "f32", 4u, g_q_shape),
                                    make_view(dk, "f32", 4u, g_kv_shape),
                                    make_view(dv, "f32", 4u, g_kv_shape)};
  const et_kernel_call_v1 call =
      make_call("kernel.causal-attention", &req, 7u, in, 3u, out);
  return et_kernel_runtime_dispatch(pa4, &call, error);
}

static void pack_heads(const float *tokens, size_t heads, float *packed) {
  for (size_t t = 0; t < TOKENS; ++t) {
    for (size_t h = 0; h < heads; ++h) {
      for (size_t d = 0; d < HEAD_DIM; ++d) {
        packed[(h * TOKENS + t) * HEAD_DIM + d] =
            tokens[(t * heads + h) * HEAD_DIM + d];
      }
    }
  }
}

static void unpack_heads(const float *packed, size_t heads, float *tokens) {
  for (size_t t = 0; t < TOKENS; ++t) {
    for (size_t h = 0; h < heads; ++h) {
      for (size_t d = 0; d < HEAD_DIM; ++d) {
        tokens[(t * heads + h) * HEAD_DIM + d] =
            packed[(h * TOKENS + t) * HEAD_DIM + d];
      }
    }
  }
}

static void linear_forward(const float *x, const float *w, size_t in_dim,
                           size_t out_dim, float *y) {
  for (size_t t = 0; t < ROWS; ++t) {
    const float *xt = x + t * in_dim;
    float *yt = y + t * out_dim;
    for (size_t o = 0; o < out_dim; ++o) {
      const float *wo = w + o * in_dim;
      float sum = 0.0f;
      for (size_t i = 0; i < in_dim; ++i)
        sum += xt[i] * wo[i];
      yt[o] = sum;
    }
  }
}

static void linear_backward(const float *x, const float *w, size_t in_dim,
                            size_t out_dim, const float *dy, float *dx,
                            float *dw) {
  for (size_t t = 0; t < ROWS; ++t) {
    const float *xt = x + t * in_dim;
    const float *dyt = dy + t * out_dim;
    float *dxt = dx + t * in_dim;
    for (size_t o = 0; o < out_dim; ++o) {
      const float up = dyt[o];
      const float *wo = w + o * in_dim;
      float *dwo = dw + o * in_dim;
      for (size_t i = 0; i < in_dim; ++i) {
        dxt[i] += up * wo[i];
        dwo[i] += up * xt[i];
      }
    }
  }
}

static int32_t model_forward(const et_kernel_runtime *mod5,
                             const et_kernel_runtime *pa4, model_weights *w,
                             float *x, attention_policy *policy,
                             model_activations *act, enum fault_kind fault,
                             et_kernel_error *error) {
  for (size_t l = 0; l < LAYERS; ++l) {
    const size_t base = l * PARAMS_PER_LAYER;
    float *layer_in = l == 0u ? x : act->layer[l - 1u].output;
    layer_activations *a = &act->layer[l];
    int32_t status =
        dispatch_rmsnorm(mod5, layer_in, w->data[base + P_GAMMA1], NULL,
                         a->norm1, NULL, error);
    if (status != 0)
      return status;
    linear_forward(a->norm1, w->data[base + P_WQ], WIDTH, WIDTH, a->q_tok);
    linear_forward(a->norm1, w->data[base + P_WK], WIDTH, KV_WIDTH, a->k_tok);
    linear_forward(a->norm1, w->data[base + P_WV], WIDTH, KV_WIDTH, a->v_tok);
    pack_heads(a->q_tok, HEADS_Q, a->q_packed);
    pack_heads(a->k_tok, HEADS_KV, a->k_packed);
    pack_heads(a->v_tok, HEADS_KV, a->v_packed);

    uint8_t saved_mask = policy->mask[0];
    float canary[ELEMENTS];
    if (fault == FAULT_FWD_MASK_L1 && l == 1u) {
      policy->mask[0] = 2u;
      for (size_t i = 0; i < ELEMENTS; ++i)
        a->attn_packed[i] = 13.5f;
      memcpy(canary, a->attn_packed, sizeof(canary));
    }
    status = dispatch_pa4_forward(pa4, a->q_packed, a->k_packed, a->v_packed,
                                  policy, a->attn_packed, error);
    if (fault == FAULT_FWD_MASK_L1 && l == 1u) {
      policy->mask[0] = saved_mask;
      if (status != 0)
        CHECK(memcmp(a->attn_packed, canary, sizeof(canary)) == 0);
    }
    if (status != 0)
      return status;

    unpack_heads(a->attn_packed, HEADS_Q, a->attn_tok);
    linear_forward(a->attn_tok, w->data[base + P_WO], WIDTH, WIDTH,
                   a->projected);
    for (size_t i = 0; i < ELEMENTS; ++i)
      a->residual[i] = layer_in[i] + a->projected[i];
    status = dispatch_rmsnorm(mod5, a->residual, w->data[base + P_GAMMA2], NULL,
                              a->norm2, NULL, error);
    if (status != 0)
      return status;
    linear_forward(a->norm2, w->data[base + P_WGATE], WIDTH, FFN_WIDTH,
                   a->gate);
    linear_forward(a->norm2, w->data[base + P_WUP], WIDTH, FFN_WIDTH, a->up);
    status =
        dispatch_swiglu(mod5, a->gate, a->up, NULL, a->hidden, NULL, error);
    if (status != 0)
      return status;
    linear_forward(a->hidden, w->data[base + P_WDOWN], FFN_WIDTH, WIDTH,
                   a->ffn);
    for (size_t i = 0; i < ELEMENTS; ++i)
      a->output[i] = a->residual[i] + a->ffn[i];
  }
  return 0;
}

static double mse_loss(const float *output, const float *target) {
  double sum = 0.0;
  for (size_t i = 0; i < ELEMENTS; ++i) {
    const double d = (double)output[i] - (double)target[i];
    sum += d * d;
  }
  return 0.5 * sum / (double)ELEMENTS;
}

static int32_t model_backward_from_activations(
    const et_kernel_runtime *mod5, const et_kernel_runtime *pa4,
    model_weights *w, float *x, const float *target, attention_policy *policy,
    model_activations *act, model_weights *dw, attn_grads *ag, float *dx,
    enum fault_kind fault, et_kernel_error *error) {
  float d_out[ELEMENTS];
  float d_layer_in[ELEMENTS];
  float d_hidden[FFN_ELEMENTS];
  float d_gate[FFN_ELEMENTS];
  float d_up[FFN_ELEMENTS];
  float d_norm2[ELEMENTS];
  float d_residual[ELEMENTS];
  float d_attn_tok[ELEMENTS];
  float d_attn_packed[ELEMENTS];
  float d_q_tok[ELEMENTS];
  float d_k_tok[KV_ELEMENTS];
  float d_v_tok[KV_ELEMENTS];
  float d_norm1[ELEMENTS];

  memset(dw, 0, sizeof(*dw));
  memset(ag, 0, sizeof(*ag));
  for (size_t i = 0; i < ELEMENTS; ++i) {
    d_out[i] = (act->layer[LAYERS - 1u].output[i] - target[i]) / (float)ELEMENTS;
  }

  for (size_t rev = 0; rev < LAYERS; ++rev) {
    const size_t l = LAYERS - 1u - rev;
    const size_t base = l * PARAMS_PER_LAYER;
    float *layer_in = l == 0u ? x : act->layer[l - 1u].output;
    layer_activations *a = &act->layer[l];

    memset(d_hidden, 0, sizeof(d_hidden));
    linear_backward(a->hidden, w->data[base + P_WDOWN], FFN_WIDTH, WIDTH, d_out,
                    d_hidden, dw->data[base + P_WDOWN]);
    int32_t status = dispatch_swiglu(mod5, a->gate, a->up, d_hidden, d_gate,
                                     d_up, error);
    if (status != 0)
      return status;

    memset(d_norm2, 0, sizeof(d_norm2));
    linear_backward(a->norm2, w->data[base + P_WGATE], WIDTH, FFN_WIDTH, d_gate,
                    d_norm2, dw->data[base + P_WGATE]);
    linear_backward(a->norm2, w->data[base + P_WUP], WIDTH, FFN_WIDTH, d_up,
                    d_norm2, dw->data[base + P_WUP]);
    status = dispatch_rmsnorm(mod5, a->residual, w->data[base + P_GAMMA2],
                              d_norm2, d_residual, dw->data[base + P_GAMMA2],
                              error);
    if (status != 0)
      return status;
    for (size_t i = 0; i < ELEMENTS; ++i)
      d_residual[i] += d_out[i];

    memset(d_attn_tok, 0, sizeof(d_attn_tok));
    linear_backward(a->attn_tok, w->data[base + P_WO], WIDTH, WIDTH, d_residual,
                    d_attn_tok, dw->data[base + P_WO]);
    pack_heads(d_attn_tok, HEADS_Q, d_attn_packed);

    uint8_t saved_mask = policy->mask[0];
    float saved_do = d_attn_packed[0];
    float dq_canary[ELEMENTS], dk_canary[KV_ELEMENTS], dv_canary[KV_ELEMENTS];
    const int inject_bwd = (fault == FAULT_BWD_NAN_DO_L1 && l == 1u) ||
                           (fault == FAULT_BWD_MASK_L0 && l == 0u);
    if (inject_bwd) {
      if (fault == FAULT_BWD_NAN_DO_L1)
        d_attn_packed[0] = NAN;
      else
        policy->mask[0] = 2u;
      for (size_t i = 0; i < ELEMENTS; ++i)
        ag->dq[l][i] = -7.25f;
      for (size_t i = 0; i < KV_ELEMENTS; ++i) {
        ag->dk[l][i] = 3.75f;
        ag->dv[l][i] = -2.5f;
      }
      memcpy(dq_canary, ag->dq[l], sizeof(dq_canary));
      memcpy(dk_canary, ag->dk[l], sizeof(dk_canary));
      memcpy(dv_canary, ag->dv[l], sizeof(dv_canary));
    }
    status = dispatch_pa4_backward(pa4, a->q_packed, a->k_packed, a->v_packed,
                                   policy, d_attn_packed, ag->dq[l], ag->dk[l],
                                   ag->dv[l], error);
    if (inject_bwd) {
      policy->mask[0] = saved_mask;
      d_attn_packed[0] = saved_do;
      if (status != 0) {
        CHECK(memcmp(ag->dq[l], dq_canary, sizeof(dq_canary)) == 0);
        CHECK(memcmp(ag->dk[l], dk_canary, sizeof(dk_canary)) == 0);
        CHECK(memcmp(ag->dv[l], dv_canary, sizeof(dv_canary)) == 0);
      }
    }
    if (status != 0)
      return status;

    unpack_heads(ag->dq[l], HEADS_Q, d_q_tok);
    unpack_heads(ag->dk[l], HEADS_KV, d_k_tok);
    unpack_heads(ag->dv[l], HEADS_KV, d_v_tok);

    memset(d_norm1, 0, sizeof(d_norm1));
    linear_backward(a->norm1, w->data[base + P_WQ], WIDTH, WIDTH, d_q_tok,
                    d_norm1, dw->data[base + P_WQ]);
    linear_backward(a->norm1, w->data[base + P_WK], WIDTH, KV_WIDTH, d_k_tok,
                    d_norm1, dw->data[base + P_WK]);
    linear_backward(a->norm1, w->data[base + P_WV], WIDTH, KV_WIDTH, d_v_tok,
                    d_norm1, dw->data[base + P_WV]);

    status = dispatch_rmsnorm(mod5, layer_in, w->data[base + P_GAMMA1], d_norm1,
                              d_layer_in, dw->data[base + P_GAMMA1], error);
    if (status != 0)
      return status;
    for (size_t i = 0; i < ELEMENTS; ++i)
      d_layer_in[i] += d_residual[i];

    if (l == 0u) {
      if (dx != NULL)
        memcpy(dx, d_layer_in, sizeof(d_layer_in));
    } else {
      memcpy(d_out, d_layer_in, sizeof(d_layer_in));
    }
  }
  return 0;
}

static void init_fixture(model_weights *w, float x[ELEMENTS],
                         float target[ELEMENTS], attention_policy *policy) {
  memset(w, 0, sizeof(*w));
  for (size_t p = 0; p < TOTAL_PARAMS; ++p) {
    const size_t n = param_count(p);
    const size_t kind = p % PARAMS_PER_LAYER;
    for (size_t i = 0; i < n; ++i) {
      const int seed = (int)((p * 37u + i * 17u + (i / 7u) * 5u) % 41u) - 20;
      if (kind == P_GAMMA1 || kind == P_GAMMA2) {
        w->data[p][i] = 1.0f + (float)seed * 0x1p-7f;
      } else {
        w->data[p][i] = (float)seed * 0x1p-8f;
      }
    }
  }
  for (size_t i = 0; i < ELEMENTS; ++i) {
    const int sx = (int)((i * 11u + (i / 5u) * 3u) % 31u) - 15;
    const int st = (int)((i * 13u + (i / 3u) * 7u) % 29u) - 14;
    x[i] = (float)sx * 0x1p-5f;
    target[i] = 0.5f * x[i] + (float)st * 0x1p-5f;
  }
  for (size_t t = 0; t < TOKENS; ++t) {
    policy->query_pos[t] = (int64_t)t;
    policy->key_pos[t] = (int64_t)t;
  }
  for (size_t t = 0; t < TOKENS; ++t) {
    for (size_t k = 0; k < TOKENS; ++k) {
      /* Exercise selective masking while keeping every key admitted by early
       * queries so all KV gradients stay active. */
      policy->mask[t * TOKENS + k] = (t >= 6u && k == 1u) ? 0u : 1u;
    }
  }
}

/* Central-difference check of every parameter and input coordinate. */
static void check_central_differences(const char *label,
                                      const et_kernel_runtime *mod5,
                                      const et_kernel_runtime *pa4,
                                      model_weights *w, float x[ELEMENTS],
                                      const float target[ELEMENTS],
                                      attention_policy *policy,
                                      size_t *out_checked,
                                      double *out_max_abs,
                                      double *out_max_rel) {
  const float eps = 0x1p-10f; /* 1/1024 = 9.765625e-4, exact binary32 step */
  const double atol = 2.0e-5;
  const double rtol = 5.0e-3;
  model_activations act;
  model_weights dw;
  attn_grads ag;
  float dx[ELEMENTS];
  et_kernel_error error = {0};

  CHECK(model_forward(mod5, pa4, w, x, policy, &act, FAULT_NONE, &error) == 0);
  CHECK(model_backward_from_activations(mod5, pa4, w, x, target, policy, &act,
                                        &dw, &ag, dx, FAULT_NONE, &error) == 0);

  size_t checked = 0u;
  double max_abs = 0.0;
  double max_rel = 0.0;
  model_activations tmp_act;

  /* Check every input element x[0..511]. */
  for (size_t i = 0; i < ELEMENTS; ++i) {
    const float orig = x[i];
    const float grad = dx[i];
    CHECK(isfinite(grad));
    x[i] = orig + eps;
    CHECK(model_forward(mod5, pa4, w, x, policy, &tmp_act, FAULT_NONE,
                        &error) == 0);
    const double plus = mse_loss(tmp_act.layer[LAYERS - 1u].output, target);
    x[i] = orig - eps;
    CHECK(model_forward(mod5, pa4, w, x, policy, &tmp_act, FAULT_NONE,
                        &error) == 0);
    const double minus = mse_loss(tmp_act.layer[LAYERS - 1u].output, target);
    x[i] = orig;
    const double num = (plus - minus) / (2.0 * (double)eps);
    CHECK(isfinite(num));
    const double abs_err = fabs((double)grad - num);
    const double rel_err =
        fabs(num) >= 1.0e-4 ? abs_err / fabs(num) : 0.0;
    if (!(abs_err <= atol + rtol * fabs(num))) {
      fprintf(stderr, "%s input[%zu]: ana=%.9g num=%.9g abs=%.9g\n", label, i,
              (double)grad, num, abs_err);
      exit(EXIT_FAILURE);
    }
    if (abs_err > max_abs)
      max_abs = abs_err;
    if (rel_err > max_rel)
      max_rel = rel_err;
    ++checked;
  }

  /* Check every parameter element across all 18 tensors (18,560 scalars). */
  for (size_t p = 0; p < TOTAL_PARAMS; ++p) {
    const size_t n = param_count(p);
    double activity = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const float orig = w->data[p][i];
      const float grad = dw.data[p][i];
      CHECK(isfinite(grad));
      activity += fabs((double)grad);
      w->data[p][i] = orig + eps;
      CHECK(model_forward(mod5, pa4, w, x, policy, &tmp_act, FAULT_NONE,
                          &error) == 0);
      const double plus = mse_loss(tmp_act.layer[LAYERS - 1u].output, target);
      w->data[p][i] = orig - eps;
      CHECK(model_forward(mod5, pa4, w, x, policy, &tmp_act, FAULT_NONE,
                          &error) == 0);
      const double minus = mse_loss(tmp_act.layer[LAYERS - 1u].output, target);
      w->data[p][i] = orig;
      const double num = (plus - minus) / (2.0 * (double)eps);
      CHECK(isfinite(num));
      const double abs_err = fabs((double)grad - num);
      const double rel_err =
          fabs(num) >= 1.0e-4 ? abs_err / fabs(num) : 0.0;
      if (!(abs_err <= atol + rtol * fabs(num))) {
        fprintf(stderr, "%s param[%zu][%zu]: ana=%.9g num=%.9g abs=%.9g\n",
                label, p, i, (double)grad, num, abs_err);
        exit(EXIT_FAILURE);
      }
      if (abs_err > max_abs)
        max_abs = abs_err;
      if (rel_err > max_rel)
        max_rel = rel_err;
      ++checked;
    }
    CHECK(activity > 1.0e-4);
  }

  *out_checked = checked;
  *out_max_abs = max_abs;
  *out_max_rel = max_rel;
}

/* Step-1 online backward given reference's exact forward activations/dO must
 * match reference gradients BIT FOR BIT across attention, all 18 params, dx. */
static size_t verify_step1_online_backward_bitwise(
    const et_kernel_runtime *mod5, const et_kernel_runtime *pa4_ref,
    const et_kernel_runtime *pa4_online, model_weights *w, float x[ELEMENTS],
    const float target[ELEMENTS], attention_policy *policy) {
  model_activations act_ref;
  model_weights dw_ref, dw_online;
  attn_grads ag_ref, ag_online;
  float dx_ref[ELEMENTS], dx_online[ELEMENTS];
  et_kernel_error error = {0};

  CHECK(model_forward(mod5, pa4_ref, w, x, policy, &act_ref, FAULT_NONE,
                      &error) == 0);
  CHECK(model_backward_from_activations(mod5, pa4_ref, w, x, target, policy,
                                        &act_ref, &dw_ref, &ag_ref, dx_ref,
                                        FAULT_NONE, &error) == 0);
  CHECK(model_backward_from_activations(mod5, pa4_online, w, x, target, policy,
                                        &act_ref, &dw_online, &ag_online,
                                        dx_online, FAULT_NONE, &error) == 0);

  CHECK(memcmp(&ag_ref, &ag_online, sizeof(ag_ref)) == 0);
  CHECK(memcmp(dx_ref, dx_online, sizeof(dx_ref)) == 0);
  size_t compared_words =
      LAYERS * (ELEMENTS + 2u * KV_ELEMENTS) + ELEMENTS;
  for (size_t p = 0; p < TOTAL_PARAMS; ++p) {
    const size_t n = param_count(p);
    CHECK(memcmp(dw_ref.data[p], dw_online.data[p], n * sizeof(float)) == 0);
    compared_words += n;
  }
  return compared_words;
}

/* O2 AdamW model lifecycle helpers. */
static et_f32_tensor *create_f32_tensor(param_shape shape, const uint32_t *bits,
                                        size_t count) {
  et_f32_tensor *tensor = NULL;
  CHECK(et_f32_tensor_create_v1(shape.rank, shape.extents, &tensor, NULL) == 0);
  CHECK(et_f32_tensor_copy_bits_from_v1(tensor, bits, count, NULL) == 0);
  return tensor;
}

static live_model create_o2_model(const model_weights *initial) {
  live_model model = {0};
  et_o2_optimizer_builder *builder = NULL;
  /* Genuine linear LR schedule: 2-step warmup + linear decay over 6 total steps
   * down to min_ratio=0.25 -> distinct factors (0.5, 1.0, 0.8125, 0.625) across
   * the 4 training updates. */
  CHECK(et_o2_optimizer_builder_create_v1(
            TOTAL_PARAMS, ET_O2_CLIP_NONE, 0u, ET_O2_SCHEDULE_LINEAR, 2u, 6u,
            0x3e800000u, /* 0.25 */
            &builder, NULL) == 0);
  for (size_t p = 0; p < TOTAL_PARAMS; ++p) {
    const size_t n = param_count(p);
    const param_shape shape = get_param_shape(p);
    uint32_t words[MAX_PARAM_ELEMENTS];
    memcpy(words, initial->data[p], n * sizeof(uint32_t));
    et_f32_tensor *tensor = create_f32_tensor(shape, words, n);
    CHECK(et_f32_parameter_create_v1(tensor, &model.parameters[p], NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&tensor, NULL) == 0);
    CHECK(et_f32_parameter_bind_identity_v1(model.parameters[p],
                                            model.parameters[p], NULL) == 0);
    const size_t kind = p % PARAMS_PER_LAYER;
    const uint32_t lr_bits = 0x3b800000u;    /* 1/256 = 0.00390625 */
    const uint32_t beta1_bits = 0x3f600000u; /* 0.875 */
    const uint32_t beta2_bits = 0x3f780000u; /* 0.96875 */
    const uint32_t eps_bits = 0x35800000u;   /* 2^-20 */
    const uint32_t wd_bits =
        (kind == P_GAMMA1 || kind == P_GAMMA2) ? 0u : 0x3c000000u; /* 1/128 */
    CHECK(et_o2_optimizer_builder_set_v1(builder, p, model.parameters[p],
                                         model.parameters[p], lr_bits,
                                         beta1_bits, beta2_bits, eps_bits,
                                         wd_bits, NULL) == 0);
  }
  CHECK(et_o2_optimizer_builder_finish_v1(&builder, &model.optimizer, NULL) ==
        0);
  return model;
}

static void capture_o2_state(const live_model *model, state_bits *out) {
  memset(out, 0, sizeof(*out));
  et_o2_optimizer_state *snapshot = NULL;
  size_t entries = 0u;
  for (size_t p = 0; p < TOTAL_PARAMS; ++p) {
    et_f32_tensor *clone = NULL;
    CHECK(et_f32_parameter_value_snapshot_v1(model->parameters[p], &clone,
                                             NULL) == 0);
    CHECK(et_f32_tensor_copy_bits_to_v1(clone, out->values[p], param_count(p),
                                        NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&clone, NULL) == 0);
  }
  CHECK(et_o2_optimizer_state_snapshot_v1(model->optimizer, &snapshot, NULL) ==
        0);
  CHECK(et_o2_optimizer_state_entry_count_v1(snapshot, &entries, NULL) == 0);
  CHECK(entries == TOTAL_PARAMS);
  CHECK(et_o2_optimizer_state_completed_updates_v1(snapshot, &out->completed,
                                                   NULL) == 0);
  CHECK(et_o2_optimizer_schedule_factor_bits_v1(
            model->optimizer, &out->schedule_factor, NULL) == 0);
  for (size_t p = 0; p < TOTAL_PARAMS; ++p) {
    for (uint32_t m = 0; m < MOMENT_COUNT; ++m) {
      CHECK(et_o2_optimizer_state_copy_moment_bits_v1(
                snapshot, p, m, out->moments[p][m], param_count(p), NULL) == 0);
    }
    for (uint32_t opt = 0; opt < OPTION_COUNT; ++opt) {
      CHECK(et_o2_optimizer_state_option_bits_v1(
                snapshot, p, opt, &out->options[p][opt], NULL) == 0);
    }
  }
  CHECK(et_o2_optimizer_state_release_v1(snapshot, NULL) == 0);
}

static void load_weights_from_state(const state_bits *state,
                                    model_weights *w) {
  memset(w, 0, sizeof(*w));
  for (size_t p = 0; p < TOTAL_PARAMS; ++p) {
    memcpy(w->data[p], state->values[p], param_count(p) * sizeof(float));
  }
}

static void check_same_state(const state_bits *a, const state_bits *b) {
  CHECK(memcmp(a->values, b->values, sizeof(a->values)) == 0);
  CHECK(memcmp(a->moments, b->moments, sizeof(a->moments)) == 0);
  CHECK(memcmp(a->options, b->options, sizeof(a->options)) == 0);
  CHECK(a->completed == b->completed);
  CHECK(a->schedule_factor == b->schedule_factor);
}

static void verify_all_moments_nonzero_finite(const state_bits *state) {
  for (size_t p = 0; p < TOTAL_PARAMS; ++p) {
    for (size_t m = 0; m < MOMENT_COUNT; ++m) {
      uint32_t active = 0u;
      for (size_t i = 0; i < param_count(p); ++i) {
        const uint32_t bits = state->moments[p][m][i];
        CHECK((bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000));
        if (m == ET_O2_MOMENT_EXP_AVG_SQ)
          CHECK((bits & UINT32_C(0x80000000)) == 0u);
        active |= bits & UINT32_C(0x7fffffff);
      }
      CHECK(active != 0u);
    }
  }
}

static void apply_o2_step(const live_model *model,
                          const model_weights *gradient) {
  et_f32_tensor *numerators[TOTAL_PARAMS] = {0};
  et_f32_gradient_contribution_v1 contributions[TOTAL_PARAMS];
  for (size_t p = 0; p < TOTAL_PARAMS; ++p) {
    const size_t n = param_count(p);
    uint32_t words[MAX_PARAM_ELEMENTS];
    memcpy(words, gradient->data[p], n * sizeof(uint32_t));
    numerators[p] = create_f32_tensor(get_param_shape(p), words, n);
    contributions[p] = (et_f32_gradient_contribution_v1){
        .struct_size = sizeof(contributions[p]),
        .destination = model->parameters[p],
        .weighted_numerator = numerators[p],
        .expected_ordinal = 0u,
    };
  }
  et_f32_gradient_plan *plan = NULL;
  CHECK(et_f32_gradient_plan_prepare_v1(TOTAL_PARAMS, contributions,
                                        0x3f800000u, &plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_commit_v1(plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_release_v1(&plan, NULL) == 0);
  for (size_t p = 0; p < TOTAL_PARAMS; ++p)
    CHECK(et_f32_tensor_destroy_v1(&numerators[p], NULL) == 0);
  CHECK(et_o2_optimizer_step_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_zero_grad_v1(model->optimizer, NULL) == 0);
}

static void verify_boundary_fault(const et_kernel_runtime *mod5,
                                  const et_kernel_runtime *pa4,
                                  const live_model *model,
                                  const state_bits *before,
                                  model_weights *w, float x[ELEMENTS],
                                  const float target[ELEMENTS],
                                  attention_policy *policy,
                                  enum fault_kind fault,
                                  const char *expected_op) {
  const unsigned plans_before = g_plan_prepare_calls;
  const unsigned steps_before = g_optimizer_step_calls;
  model_activations act;
  model_weights dw;
  attn_grads ag;
  float dx[ELEMENTS];
  et_kernel_error error = {0};
  int32_t status = 0;

  if (fault == FAULT_FWD_MASK_L1) {
    status = model_forward(mod5, pa4, w, x, policy, &act, fault, &error);
  } else {
    CHECK(model_forward(mod5, pa4, w, x, policy, &act, FAULT_NONE, &error) ==
          0);
    status = model_backward_from_activations(mod5, pa4, w, x, target, policy,
                                             &act, &dw, &ag, dx, fault, &error);
  }
  CHECK(status == ET_KERNEL_ERROR_INVALID_ARGUMENT);
  CHECK(error.category == ET_KERNEL_ERROR_INVALID_ARGUMENT);
  CHECK(error.code == ET_KERNEL_CODE_INVALID_BUFFER);
  CHECK(strcmp(error.operation, expected_op) == 0);

  /* Zero O2 gradient plan / optimizer step invocations occurred. */
  CHECK(g_plan_prepare_calls == plans_before);
  CHECK(g_optimizer_step_calls == steps_before);
  CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
        0);

  /* All 18 parameters, 36 moments, options, schedule factor, and counter are
   * byte-for-byte preserved. */
  state_bits *after = (state_bits *)calloc(1u, sizeof(*after));
  CHECK(after != NULL);
  capture_o2_state(model, after);
  check_same_state(after, before);
  free(after);
}

static void run_training_arm(const et_kernel_runtime *mod5,
                             const et_kernel_runtime *pa4,
                             const model_weights *initial, float x[ELEMENTS],
                             const float target[ELEMENTS],
                             attention_policy *policy, trajectory *traj) {
  static const uint32_t expected_schedule_after[UPDATES] = {
      0x3f800000u, /* next update 2: factor 1.0 */
      0x3f500000u, /* next update 3: factor 0.8125 */
      0x3f200000u, /* next update 4: factor 0.625 */
      0x3ee00000u, /* next update 5: factor 0.4375 */
  };
  const live_model model = create_o2_model(initial);
  state_bits *before = (state_bits *)calloc(1u, sizeof(*before));
  model_weights *w = (model_weights *)calloc(1u, sizeof(*w));
  model_activations *act = (model_activations *)calloc(1u, sizeof(*act));
  CHECK(before != NULL && w != NULL && act != NULL);

  /* Initial schedule factor for next update 1 (warmup 1/2 = 0.5). */
  capture_o2_state(&model, before);
  CHECK(before->completed == 0u);
  CHECK(before->schedule_factor == 0x3f000000u);

  for (size_t u = 0; u < UPDATES; ++u) {
    capture_o2_state(&model, before);
    CHECK(before->completed == (uint64_t)u);
    load_weights_from_state(before, w);

    /* Inject forward boundary fault before update 2 (u == 1). */
    if (u == 1u) {
      verify_boundary_fault(mod5, pa4, &model, before, w, x, target, policy,
                            FAULT_FWD_MASK_L1, "causal-attention.forward");
    }
    /* Inject backward boundary faults (nonfinite dO + malformed mask) before
     * update 3 (u == 2). */
    if (u == 2u) {
      verify_boundary_fault(mod5, pa4, &model, before, w, x, target, policy,
                            FAULT_BWD_NAN_DO_L1, "causal-attention.backward");
      verify_boundary_fault(mod5, pa4, &model, before, w, x, target, policy,
                            FAULT_BWD_MASK_L0, "causal-attention.backward");
    }

    /* Clean forward + backward (and exact same-batch retry after faults). */
    et_kernel_error error = {0};
    float dx[ELEMENTS];
    CHECK(model_forward(mod5, pa4, w, x, policy, act, FAULT_NONE, &error) == 0);
    traj->steps[u].loss_before =
        mse_loss(act->layer[LAYERS - 1u].output, target);
    CHECK(isfinite(traj->steps[u].loss_before));
    memcpy(traj->steps[u].output, act->layer[LAYERS - 1u].output,
           sizeof(traj->steps[u].output));

    CHECK(model_backward_from_activations(
              mod5, pa4, w, x, target, policy, act, &traj->steps[u].param_grad,
              &traj->steps[u].attn_grad, dx, FAULT_NONE, &error) == 0);
    for (size_t i = 0; i < ELEMENTS; ++i)
      CHECK(isfinite(dx[i]));

    const unsigned plans_before = g_plan_prepare_calls;
    const unsigned steps_before = g_optimizer_step_calls;
    apply_o2_step(&model, &traj->steps[u].param_grad);
    CHECK(g_plan_prepare_calls == plans_before + 1u);
    CHECK(g_optimizer_step_calls == steps_before + 1u);
    CHECK(et_o2_optimizer_require_absent_gradients_v1(model.optimizer, NULL) ==
          0);

    capture_o2_state(&model, &traj->steps[u].post_state);
    CHECK(traj->steps[u].post_state.completed == (uint64_t)(u + 1u));
    CHECK(traj->steps[u].post_state.schedule_factor ==
          expected_schedule_after[u]);
    verify_all_moments_nonzero_finite(&traj->steps[u].post_state);
    CHECK(memcmp(traj->steps[u].post_state.values, before->values,
                 sizeof(before->values)) != 0);
  }

  /* Post-update-4 forward loss evaluation. */
  load_weights_from_state(&traj->steps[UPDATES - 1u].post_state, w);
  et_kernel_error error = {0};
  CHECK(model_forward(mod5, pa4, w, x, policy, act, FAULT_NONE, &error) == 0);
  traj->final_loss = mse_loss(act->layer[LAYERS - 1u].output, target);
  CHECK(isfinite(traj->final_loss));
  memcpy(traj->final_output, act->layer[LAYERS - 1u].output,
         sizeof(traj->final_output));

  /* Verify strict monotonic loss reduction across all 4 updates. */
  for (size_t u = 1; u < UPDATES; ++u)
    CHECK(traj->steps[u].loss_before < traj->steps[u - 1u].loss_before);
  CHECK(traj->final_loss < traj->steps[UPDATES - 1u].loss_before);

  free(act);
  free(w);
  free(before);
}

static float bits_to_f32(uint32_t bits) {
  float value = 0.0f;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

int main(void) {
  et_kernel_runtime *mod5 = discover_provider(et_mod5_kernel_provider_v1());
  et_kernel_runtime *pa4_ref =
      discover_provider(et_pa4_wider_ref_provider_v1());
  et_kernel_runtime *pa4_online =
      discover_provider(et_pa4_wider_online_provider_v1());

  verify_capabilities(mod5, pa4_ref, pa4_online);

  model_weights *initial = (model_weights *)calloc(1u, sizeof(*initial));
  trajectory *traj_ref = (trajectory *)calloc(1u, sizeof(*traj_ref));
  trajectory *traj_online = (trajectory *)calloc(1u, sizeof(*traj_online));
  CHECK(initial != NULL && traj_ref != NULL && traj_online != NULL);

  float x[ELEMENTS];
  float target[ELEMENTS];
  attention_policy policy;
  init_fixture(initial, x, target, &policy);

  /* Phase A: Analytical vs central-difference gradient verification for BOTH
   * pa4-wider.cpu-f32.reference and pa4-wider.cpu-f32.online. */
  size_t ref_checked = 0u, online_checked = 0u;
  double ref_max_abs = 0.0, ref_max_rel = 0.0;
  double online_max_abs = 0.0, online_max_rel = 0.0;
  check_central_differences("reference", mod5, pa4_ref, initial, x, target,
                            &policy, &ref_checked, &ref_max_abs, &ref_max_rel);
  check_central_differences("online", mod5, pa4_online, initial, x, target,
                            &policy, &online_checked, &online_max_abs,
                            &online_max_rel);
  CHECK(ref_checked == 19072u && online_checked == 19072u);

  /* Phase B: Step-1 online backward given reference forward activations/dO
   * matches reference gradients BIT FOR BIT. */
  const size_t bitwise_words = verify_step1_online_backward_bitwise(
      mod5, pa4_ref, pa4_online, initial, x, target, &policy);
  CHECK(bitwise_words == 21120u);

  /* Phase C: 4-update live O2 AdamW trajectory + boundary failure atomicity
   * for both reference and online. */
  run_training_arm(mod5, pa4_ref, initial, x, target, &policy, traj_ref);
  CHECK(g_plan_prepare_calls == UPDATES && g_optimizer_step_calls == UPDATES);
  run_training_arm(mod5, pa4_online, initial, x, target, &policy, traj_online);
  CHECK(g_plan_prepare_calls == 2u * UPDATES &&
        g_optimizer_step_calls == 2u * UPDATES);

  /* Measure exact max abs/rel parity between reference and online across all 4
   * updates (outputs, losses, attention grads, param grads, weights, moments). */
  diff_metrics d_out = {0}, d_loss = {0}, d_attn = {0}, d_pgrad = {0},
               d_weight = {0}, d_moment = {0};

  for (size_t u = 0; u < UPDATES; ++u) {
    update_diff(&d_loss, traj_ref->steps[u].loss_before,
                traj_online->steps[u].loss_before);
    for (size_t i = 0; i < ELEMENTS; ++i) {
      update_diff(&d_out, traj_ref->steps[u].output[i],
                  traj_online->steps[u].output[i]);
    }
    for (size_t l = 0; l < LAYERS; ++l) {
      for (size_t i = 0; i < ELEMENTS; ++i) {
        update_diff(&d_attn, traj_ref->steps[u].attn_grad.dq[l][i],
                    traj_online->steps[u].attn_grad.dq[l][i]);
      }
      for (size_t i = 0; i < KV_ELEMENTS; ++i) {
        update_diff(&d_attn, traj_ref->steps[u].attn_grad.dk[l][i],
                    traj_online->steps[u].attn_grad.dk[l][i]);
        update_diff(&d_attn, traj_ref->steps[u].attn_grad.dv[l][i],
                    traj_online->steps[u].attn_grad.dv[l][i]);
      }
    }
    for (size_t p = 0; p < TOTAL_PARAMS; ++p) {
      const size_t n = param_count(p);
      for (size_t i = 0; i < n; ++i) {
        update_diff(&d_pgrad, traj_ref->steps[u].param_grad.data[p][i],
                    traj_online->steps[u].param_grad.data[p][i]);
        update_diff(&d_weight,
                    bits_to_f32(traj_ref->steps[u].post_state.values[p][i]),
                    bits_to_f32(traj_online->steps[u].post_state.values[p][i]));
        for (size_t m = 0; m < MOMENT_COUNT; ++m) {
          update_diff(
              &d_moment,
              bits_to_f32(traj_ref->steps[u].post_state.moments[p][m][i]),
              bits_to_f32(traj_online->steps[u].post_state.moments[p][m][i]));
        }
      }
    }
  }
  update_diff(&d_loss, traj_ref->final_loss, traj_online->final_loss);
  for (size_t i = 0; i < ELEMENTS; ++i) {
    update_diff(&d_out, traj_ref->final_output[i],
                traj_online->final_output[i]);
  }

  /* Assert tight finite parity bounds across the entire 4-update trajectory. */
  CHECK(isfinite(d_out.max_abs) && d_out.max_abs <= 1.0e-5);
  CHECK(isfinite(d_loss.max_abs) && d_loss.max_abs <= 1.0e-6);
  CHECK(isfinite(d_attn.max_abs) && d_attn.max_abs <= 1.0e-5);
  CHECK(isfinite(d_pgrad.max_abs) && d_pgrad.max_abs <= 1.0e-5);
  CHECK(isfinite(d_weight.max_abs) && d_weight.max_abs <= 1.0e-4);
  CHECK(isfinite(d_moment.max_abs) && d_moment.max_abs <= 1.0e-5);

  printf("PA4-WIDER-MOD5-O2-CENTRAL-DIFF: shape=[1,4,2,16,16,8] L=2 D=32 F=64 "
         "eps=9.765625e-4 ref_checked=%zu ref_max_abs=%.9g ref_max_rel=%.9g "
         "online_checked=%zu online_max_abs=%.9g online_max_rel=%.9g\n",
         ref_checked, ref_max_abs, ref_max_rel, online_checked, online_max_abs,
         online_max_rel);
  printf("PA4-WIDER-MOD5-O2-STEP1-BWD-BITWISE: words=%zu diff_words=0\n",
         bitwise_words);
  printf("PA4-WIDER-MOD5-O2-LOSS: ref=%.9g->%.9g->%.9g->%.9g->%.9g "
         "online=%.9g->%.9g->%.9g->%.9g->%.9g\n",
         traj_ref->steps[0].loss_before, traj_ref->steps[1].loss_before,
         traj_ref->steps[2].loss_before, traj_ref->steps[3].loss_before,
         traj_ref->final_loss, traj_online->steps[0].loss_before,
         traj_online->steps[1].loss_before, traj_online->steps[2].loss_before,
         traj_online->steps[3].loss_before, traj_online->final_loss);
  printf("PA4-WIDER-MOD5-O2-PARITY: out_abs=%.9g out_rel=%.9g "
         "loss_abs=%.9g loss_rel=%.9g attn_abs=%.9g attn_rel=%.9g "
         "pgrad_abs=%.9g pgrad_rel=%.9g weight_abs=%.9g weight_rel=%.9g "
         "moment_abs=%.9g moment_rel=%.9g\n",
         d_out.max_abs, d_out.max_rel, d_loss.max_abs, d_loss.max_rel,
         d_attn.max_abs, d_attn.max_rel, d_pgrad.max_abs, d_pgrad.max_rel,
         d_weight.max_abs, d_weight.max_rel, d_moment.max_abs,
         d_moment.max_rel);
  printf("PA4-WIDER-MOD5-O2-PASS: L=2 shape=[1,4,2,16,16,8] D=32 F=64 "
         "params=18 moments=36 central_diff=%zu/%zu bitwise_bwd=%zu "
         "updates=%u/%u wraps=%u/%u faults=6/6\n",
         ref_checked, online_checked, bitwise_words, (unsigned)UPDATES,
         (unsigned)UPDATES, g_plan_prepare_calls, g_optimizer_step_calls);

  free(traj_online);
  free(traj_ref);
  free(initial);
  et_kernel_runtime_destroy(pa4_online);
  et_kernel_runtime_destroy(pa4_ref);
  et_kernel_runtime_destroy(mod5);
  return EXIT_SUCCESS;
}
