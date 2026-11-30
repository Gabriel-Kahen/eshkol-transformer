#include "eshkol_transformer/mod5_primitives_abi.h"
#include "eshkol_transformer/pa4_wider_attention_abi.h"
#include "o2_optimizer_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

enum {
  MAX_BATCH = 2,
  MAX_SEQ = 64,
  MAX_ROWS = MAX_BATCH * MAX_SEQ,
  MAX_MODEL = 32,
  MAX_FFN = 64,
  VOCAB = 8,
  MAX_PARAM_ELEMS = MAX_FFN * MAX_MODEL,
  MAX_MASK_ELEMS = MAX_BATCH * MAX_SEQ * MAX_SEQ,
  TRAIN_STEPS = 6,
  WARMUP_STEPS = 2,
  MOMENT_COUNT = 2,
  OPTION_COUNT = ET_O2_OPTION_WEIGHT_DECAY + 1
};

enum provider_kind { PROV_REF = 0, PROV_ONLINE = 1, PROV_COUNT = 2 };

enum param_id {
  P_GAMMA1 = 0,
  P_WQ,
  P_WK,
  P_WV,
  P_WO,
  P_GAMMA2,
  P_WGATE,
  P_WUP,
  P_WDOWN,
  P_WLM,
  PARAM_COUNT
};

static const char *const provider_names[PROV_COUNT] = {"reference", "online"};
static const char *const provider_impls[PROV_COUNT] = {
    "pa4-wider.cpu-f32.reference", "pa4-wider.cpu-f32.online"};

typedef struct block_config {
  const char *label;
  size_t b;
  size_t hq;
  size_t hkv;
  size_t t;
  size_t dh;
  size_t d_model;
  size_t d_ffn;
  size_t rms_tile_n;
  size_t rms_tile_t;
  size_t glu_tile_n;
  size_t glu_tile_t;
  int run_fd;
  int run_atomic;
} block_config;

static const block_config configs[] = {
    {"T4_MHA", 2, 4, 4, 4, 4, 16, 16, 1, 8, 1, 8, 1, 0},
    {"T8_GQA", 2, 4, 2, 8, 4, 16, 32, 2, 8, 2, 8, 1, 0},
    {"T16_GQA", 2, 4, 2, 16, 8, 32, 64, 1, 16, 1, 16, 1, 1},
    {"T32_MQA", 2, 4, 1, 32, 8, 32, 64, 1, 16, 1, 16, 1, 0},
    {"T64_GQA", 2, 4, 2, 64, 8, 32, 64, 1, 16, 1, 16, 0, 1},
};

enum { CONFIG_COUNT = (int)(sizeof(configs) / sizeof(configs[0])) };

typedef struct block_weights {
  float data[PARAM_COUNT][MAX_PARAM_ELEMS];
} block_weights;

typedef struct block_activations {
  float norm1[MAX_ROWS * MAX_MODEL];
  float q_tok[MAX_ROWS * MAX_MODEL];
  float k_tok[MAX_ROWS * MAX_MODEL];
  float v_tok[MAX_ROWS * MAX_MODEL];
  float q_attn[MAX_ROWS * MAX_MODEL];
  float k_attn[MAX_ROWS * MAX_MODEL];
  float v_attn[MAX_ROWS * MAX_MODEL];
  float attn_out[MAX_ROWS * MAX_MODEL];
  float attn_tok[MAX_ROWS * MAX_MODEL];
  float proj[MAX_ROWS * MAX_MODEL];
  float residual[MAX_ROWS * MAX_MODEL];
  float norm2[MAX_ROWS * MAX_MODEL];
  float gate[MAX_ROWS * MAX_FFN];
  float up[MAX_ROWS * MAX_FFN];
  float hidden[MAX_ROWS * MAX_FFN];
  float ffn[MAX_ROWS * MAX_MODEL];
  float block_out[MAX_ROWS * MAX_MODEL];
  float logits[MAX_ROWS * VOCAB];
} block_activations;

typedef struct live_model {
  et_f32_parameter *params[PARAM_COUNT];
  et_o2_optimizer *optimizer;
} live_model;

typedef struct state_bits {
  uint32_t values[PARAM_COUNT][MAX_PARAM_ELEMS];
  uint32_t moments[PARAM_COUNT][MOMENT_COUNT][MAX_PARAM_ELEMS];
  uint32_t options[PARAM_COUNT][OPTION_COUNT];
  uint64_t completed;
  uint32_t schedule_factor;
} state_bits;

typedef struct error_metrics {
  double max_abs;
  double max_rel;
  uint32_t max_ulps;
  size_t diff_words;
  size_t total_words;
} error_metrics;

typedef struct param_shape {
  size_t rank;
  uint64_t extents[2];
} param_shape;

/* Static scratch buffers keep large activations off the call stack. */
static block_activations g_act[PROV_COUNT];
static block_activations g_grad[PROV_COUNT];
static block_activations g_fd_act;
static block_activations g_fd_grad;
static block_weights g_w_tmp[PROV_COUNT];
static block_weights g_dw_tmp[PROV_COUNT];
static float g_input_buf[MAX_ROWS * MAX_MODEL];
static float g_dx_buf[PROV_COUNT][MAX_ROWS * MAX_MODEL];
static uint32_t g_targets_buf[MAX_ROWS];
static int64_t g_qp_buf[MAX_ROWS];
static int64_t g_kp_buf[MAX_ROWS];
static uint8_t g_mask_buf[MAX_MASK_ELEMS];

static void require(int condition, const char *message, int line) {
  if (!condition) {
    fprintf(stderr, "PA4-Wider scaling O2 FAIL (line %d): %s\n", line, message);
    exit(EXIT_FAILURE);
  }
}

#define CHECK(cond) require((cond), #cond, __LINE__)

static const et_kernel_provider_v1 *resolve_ctx(void *context,
                                                const char *symbol) {
  return strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0 ? context : NULL;
}

static et_kernel_runtime *discover_provider(const et_kernel_provider_v1 *desc) {
  et_kernel_runtime *rt = NULL;
  et_kernel_error err;
  const int32_t status =
      et_kernel_runtime_discover(resolve_ctx, (void *)desc, &rt, &err);
  if (status != 0)
    fprintf(stderr, "discover %s: %s\n", err.operation, err.message);
  CHECK(status == 0 && rt != NULL);
  return rt;
}

static et_kernel_tensor_view_v1 make_view(void *data, const char *dtype,
                                          size_t rank, const uint64_t *shape) {
  size_t bytes = strcmp(dtype, "i64") == 0    ? sizeof(int64_t)
                 : strcmp(dtype, "bool") == 0 ? sizeof(uint8_t)
                                              : sizeof(float);
  for (size_t d = 0; d < rank; ++d)
    bytes *= shape[d];
  return (et_kernel_tensor_view_v1){
      .struct_size = sizeof(et_kernel_tensor_view_v1),
      .data = data,
      .byte_length = bytes,
      .dtype = dtype,
      .device = "cpu",
      .layout = ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR,
      .offset_bytes = 0u,
      .rank = rank,
      .shape = shape};
}

static et_kernel_call_v1 make_call(const char *cap,
                                   const et_kernel_request_v1 *req, size_t ni,
                                   const et_kernel_tensor_view_v1 *in,
                                   size_t no, et_kernel_tensor_view_v1 *out) {
  const size_t stride = sizeof(et_kernel_tensor_view_v1);
  return (et_kernel_call_v1){.struct_size = sizeof(et_kernel_call_v1),
                             .capability = cap,
                             .request = req,
                             .input_count = ni,
                             .input_stride = stride,
                             .input_bytes = ni * stride,
                             .inputs = in,
                             .output_count = no,
                             .output_stride = stride,
                             .output_bytes = no * stride,
                             .outputs = out};
}

static void k1_dispatch_ok(const et_kernel_runtime *rt,
                           const et_kernel_call_v1 *call) {
  et_kernel_error err;
  const int32_t status = et_kernel_runtime_dispatch(rt, call, &err);
  if (status != 0)
    fprintf(stderr, "K1 dispatch failed: %s (%u/%u): %s\n", err.operation,
            err.category, err.code, err.message);
  CHECK(status == 0);
}

static uint32_t ordered_bits(float v) {
  uint32_t bits;
  memcpy(&bits, &v, sizeof(bits));
  const uint32_t mag = bits & UINT32_C(0x7fffffff);
  return (bits >> 31u) ? UINT32_C(0x80000000) - mag
                       : UINT32_C(0x80000000) + mag;
}

static void record_diff(float a, float b, error_metrics *m) {
  CHECK(isfinite(a) && isfinite(b));
  const double abs_d = fabs((double)a - (double)b);
  const double scale = fmax(fabs((double)a), fabs((double)b));
  const double rel_d = scale != 0.0 ? abs_d / scale : 0.0;
  const uint32_t oa = ordered_bits(a), ob = ordered_bits(b);
  const uint32_t ulps = oa > ob ? oa - ob : ob - oa;
  if (abs_d > m->max_abs)
    m->max_abs = abs_d;
  if (rel_d > m->max_rel)
    m->max_rel = rel_d;
  if (ulps > m->max_ulps)
    m->max_ulps = ulps;
  if (memcmp(&a, &b, sizeof(float)) != 0)
    ++m->diff_words;
  ++m->total_words;
}

static int within_tol(float a, float b, double atol, double rtol) {
  if (!isfinite(a) || !isfinite(b))
    return 0;
  const double abs_d = fabs((double)a - (double)b);
  const double scale = fmax(fabs((double)a), fabs((double)b));
  return abs_d <= atol + rtol * scale;
}

static void compare_arrays(const float *a, const float *b, size_t count,
                           double atol, double rtol, error_metrics *m,
                           const char *label) {
  for (size_t i = 0; i < count; ++i) {
    record_diff(a[i], b[i], m);
    if (!within_tol(a[i], b[i], atol, rtol)) {
      fprintf(stderr,
              "%s mismatch at %zu: ref=%.9g online=%.9g abs=%.9g tol=%.9g\n",
              label, i, (double)a[i], (double)b[i],
              fabs((double)a[i] - (double)b[i]),
              atol + rtol * fmax(fabs((double)a[i]), fabs((double)b[i])));
      CHECK(0);
    }
  }
}

static void compare_bits_arrays(const uint32_t *a_bits, const uint32_t *b_bits,
                                size_t count, double atol, double rtol,
                                error_metrics *m, const char *label) {
  for (size_t i = 0; i < count; ++i) {
    float a, b;
    memcpy(&a, &a_bits[i], sizeof(a));
    memcpy(&b, &b_bits[i], sizeof(b));
    record_diff(a, b, m);
    if (!within_tol(a, b, atol, rtol)) {
      fprintf(stderr,
              "%s bits mismatch at %zu: ref=%.9g (0x%08x) online=%.9g "
              "(0x%08x) abs=%.9g\n",
              label, i, (double)a, a_bits[i], (double)b, b_bits[i],
              fabs((double)a - (double)b));
      CHECK(0);
    }
  }
}

static param_shape get_param_shape(const block_config *cfg, size_t p) {
  const size_t d_kv = cfg->hkv * cfg->dh;
  switch (p) {
  case P_GAMMA1:
  case P_GAMMA2:
    return (param_shape){1u, {cfg->d_model, 0u}};
  case P_WQ:
  case P_WO:
    return (param_shape){2u, {cfg->d_model, cfg->d_model}};
  case P_WK:
  case P_WV:
    return (param_shape){2u, {d_kv, cfg->d_model}};
  case P_WGATE:
  case P_WUP:
    return (param_shape){2u, {cfg->d_ffn, cfg->d_model}};
  case P_WDOWN:
    return (param_shape){2u, {cfg->d_model, cfg->d_ffn}};
  case P_WLM:
    return (param_shape){2u, {VOCAB, cfg->d_model}};
  default:
    CHECK(0);
    return (param_shape){0u, {0u, 0u}};
  }
}

static size_t get_param_count(const block_config *cfg, size_t p) {
  const param_shape s = get_param_shape(cfg, p);
  return s.rank == 1u ? (size_t)s.extents[0]
                      : (size_t)(s.extents[0] * s.extents[1]);
}

static float deterministic_sample(size_t index, uint32_t seed, float scale) {
  uint32_t bits = ((uint32_t)index + 1u) * UINT32_C(0x9e3779b1) + seed;
  bits = (bits ^ (bits >> 16u)) * UINT32_C(0x85ebca6b);
  bits = (bits ^ (bits >> 13u)) * UINT32_C(0xc2b2ae35);
  const int32_t centered = (int32_t)((bits ^ (bits >> 16u)) % 257u) - 128;
  return (float)centered * scale;
}

static void init_weights(const block_config *cfg, uint32_t seed,
                         block_weights *w) {
  memset(w, 0, sizeof(*w));
  for (size_t p = 0; p < PARAM_COUNT; ++p) {
    const size_t count = get_param_count(cfg, p);
    const float base = (p == P_GAMMA1 || p == P_GAMMA2) ? 1.0f : 0.0f;
    const float scale = (p == P_GAMMA1 || p == P_GAMMA2) ? 0x1p-10f : 0x1p-9f;
    for (size_t i = 0; i < count; ++i)
      w->data[p][i] = base + deterministic_sample(i, seed + (uint32_t)p * 97u, scale);
  }
}

static void init_batch(const block_config *cfg, size_t cfg_idx, size_t step,
                       float *x, uint32_t *targets, int64_t *qp, int64_t *kp,
                       uint8_t *mask) {
  const size_t rows = cfg->b * cfg->t;
  const size_t x_elems = rows * cfg->d_model;
  const uint32_t seed =
      (uint32_t)(1009u + cfg_idx * 131u + step * 577u);
  for (size_t i = 0; i < x_elems; ++i)
    x[i] = deterministic_sample(i, seed, 0x1p-7f);
  for (size_t row = 0; row < rows; ++row)
    targets[row] = (uint32_t)((row * 5u + step * 3u + cfg_idx * 2u + 1u) % VOCAB);
  for (size_t b = 0; b < cfg->b; ++b) {
    for (size_t t = 0; t < cfg->t; ++t) {
      qp[b * cfg->t + t] = (int64_t)(128u * b + t);
      kp[b * cfg->t + t] = (int64_t)(128u * b + t);
    }
    for (size_t tq = 0; tq < cfg->t; ++tq)
      for (size_t tk = 0; tk < cfg->t; ++tk)
        mask[(b * cfg->t + tq) * cfg->t + tk] = 1u;
  }
}

/* Tiled MOD5 K1 RMSNorm across verified row shapes. */
static void rmsnorm_tiled(const et_kernel_runtime *mod5_rt,
                          const block_config *cfg, float *x, float *gamma,
                          float *upstream, float *y, float *dgamma) {
  const size_t total_rows = cfg->b * cfg->t;
  const size_t tile_rows = cfg->rms_tile_n * cfg->rms_tile_t;
  CHECK(total_rows % tile_rows == 0u);
  const size_t tiles = total_rows / tile_rows;
  const uint64_t tile_shape[] = {cfg->rms_tile_n, cfg->rms_tile_t, cfg->d_model};
  const uint64_t gamma_shape[] = {cfg->d_model};
  float epsilon = 0.125f;
  const int backward = upstream != NULL;
  if (backward)
    memset(dgamma, 0, cfg->d_model * sizeof(float));

  for (size_t tile = 0; tile < tiles; ++tile) {
    const size_t offset = tile * tile_rows * cfg->d_model;
    float tile_dgamma[MAX_MODEL] = {0.0f};
    const et_kernel_request_v1 req = {
        .struct_size = sizeof(req),
        .operation = backward ? "rmsnorm.backward" : "rmsnorm.forward",
        .dtype = "f32",
        .device = "cpu",
        .rank = 3u,
        .shape = tile_shape,
        .deterministic = 1u};
    const et_kernel_tensor_view_v1 in[] = {
        make_view(x + offset, "f32", 3u, tile_shape),
        make_view(gamma, "f32", 1u, gamma_shape),
        make_view(&epsilon, "f32", 0u, NULL),
        make_view(backward ? upstream + offset : NULL, "f32", 3u, tile_shape)};
    et_kernel_tensor_view_v1 out[] = {
        make_view(y + offset, "f32", 3u, tile_shape),
        make_view(tile_dgamma, "f32", 1u, gamma_shape)};
    const et_kernel_call_v1 call = make_call(
        "kernel.rmsnorm", &req, backward ? 4u : 3u, in, backward ? 2u : 1u, out);
    k1_dispatch_ok(mod5_rt, &call);
    if (backward) {
      for (size_t d = 0; d < cfg->d_model; ++d)
        dgamma[d] += tile_dgamma[d];
    }
  }
}

/* Tiled MOD5 K1 SwiGLU across verified row shapes. */
static void swiglu_tiled(const et_kernel_runtime *mod5_rt,
                         const block_config *cfg, float *gate, float *up,
                         float *upstream, float *y, float *dup) {
  const size_t total_rows = cfg->b * cfg->t;
  const size_t tile_rows = cfg->glu_tile_n * cfg->glu_tile_t;
  CHECK(total_rows % tile_rows == 0u);
  const size_t tiles = total_rows / tile_rows;
  const uint64_t tile_shape[] = {cfg->glu_tile_n, cfg->glu_tile_t, cfg->d_ffn};
  const int backward = upstream != NULL;

  for (size_t tile = 0; tile < tiles; ++tile) {
    const size_t offset = tile * tile_rows * cfg->d_ffn;
    const et_kernel_request_v1 req = {
        .struct_size = sizeof(req),
        .operation = backward ? "swiglu.backward" : "swiglu.forward",
        .dtype = "f32",
        .device = "cpu",
        .rank = 3u,
        .shape = tile_shape,
        .deterministic = 1u};
    const et_kernel_tensor_view_v1 in[] = {
        make_view(gate + offset, "f32", 3u, tile_shape),
        make_view(up + offset, "f32", 3u, tile_shape),
        make_view(backward ? upstream + offset : NULL, "f32", 3u, tile_shape)};
    et_kernel_tensor_view_v1 out[] = {
        make_view(y + offset, "f32", 3u, tile_shape),
        make_view(backward ? dup + offset : NULL, "f32", 3u, tile_shape)};
    const et_kernel_call_v1 call = make_call(
        "kernel.swiglu", &req, backward ? 3u : 2u, in, backward ? 2u : 1u, out);
    k1_dispatch_ok(mod5_rt, &call);
  }
}

static void linear_forward(const float *x, const float *w, size_t rows,
                           size_t in_dim, size_t out_dim, float *y) {
  for (size_t r = 0; r < rows; ++r) {
    for (size_t o = 0; o < out_dim; ++o) {
      float sum = 0.0f;
      for (size_t i = 0; i < in_dim; ++i)
        sum += x[r * in_dim + i] * w[o * in_dim + i];
      y[r * out_dim + o] = sum;
    }
  }
}

static void linear_backward(const float *x, const float *w, size_t rows,
                            size_t in_dim, size_t out_dim, const float *dy,
                            float *dx, float *dw) {
  for (size_t r = 0; r < rows; ++r) {
    for (size_t o = 0; o < out_dim; ++o) {
      const float up = dy[r * out_dim + o];
      for (size_t i = 0; i < in_dim; ++i) {
        dx[r * in_dim + i] += up * w[o * in_dim + i];
        dw[o * in_dim + i] += up * x[r * in_dim + i];
      }
    }
  }
}

static void pack_heads(const float *tokens, size_t b, size_t t, size_t heads,
                       size_t dh, float *packed) {
  for (size_t n = 0; n < b; ++n) {
    for (size_t pos = 0; pos < t; ++pos) {
      for (size_t h = 0; h < heads; ++h) {
        const size_t src = ((n * t + pos) * heads + h) * dh;
        const size_t dst = ((n * heads + h) * t + pos) * dh;
        memcpy(packed + dst, tokens + src, dh * sizeof(float));
      }
    }
  }
}

static void unpack_heads(const float *packed, size_t b, size_t t, size_t heads,
                         size_t dh, float *tokens) {
  for (size_t n = 0; n < b; ++n) {
    for (size_t pos = 0; pos < t; ++pos) {
      for (size_t h = 0; h < heads; ++h) {
        const size_t src = ((n * heads + h) * t + pos) * dh;
        const size_t dst = ((n * t + pos) * heads + h) * dh;
        memcpy(tokens + dst, packed + src, dh * sizeof(float));
      }
    }
  }
}

static int32_t dispatch_attention(const et_kernel_runtime *attn_rt,
                                  const block_config *cfg, float *q, float *k,
                                  float *v, int64_t *qp, int64_t *kp,
                                  uint8_t *mask, float *upstream, float *out0,
                                  float *dk, float *dv,
                                  et_kernel_error *error) {
  const uint64_t shape[] = {cfg->b, cfg->hq, cfg->hkv, cfg->t, cfg->t, cfg->dh};
  const uint64_t q_shape[] = {cfg->b, cfg->hq, cfg->t, cfg->dh};
  const uint64_t kv_shape[] = {cfg->b, cfg->hkv, cfg->t, cfg->dh};
  const uint64_t pos_shape[] = {cfg->b, cfg->t};
  const uint64_t mask_shape[] = {cfg->b, cfg->t, cfg->t};
  const int backward = upstream != NULL;
  const et_kernel_request_v1 req = {
      .struct_size = sizeof(req),
      .operation =
          backward ? "causal-attention.backward" : "causal-attention.forward",
      .dtype = "f32",
      .device = "cpu",
      .rank = 6u,
      .shape = shape,
      .deterministic = 1u};
  const et_kernel_tensor_view_v1 in[] = {
      make_view(q, "f32", 4u, q_shape),
      make_view(k, "f32", 4u, kv_shape),
      make_view(v, "f32", 4u, kv_shape),
      make_view(qp, "i64", 2u, pos_shape),
      make_view(kp, "i64", 2u, pos_shape),
      make_view(mask, "bool", 3u, mask_shape),
      make_view(backward ? upstream : NULL, "f32", 4u, q_shape)};
  et_kernel_tensor_view_v1 out[] = {
      make_view(out0, "f32", 4u, q_shape),
      make_view(backward ? dk : NULL, "f32", 4u, kv_shape),
      make_view(backward ? dv : NULL, "f32", 4u, kv_shape)};
  const et_kernel_call_v1 call =
      make_call("kernel.causal-attention", &req, backward ? 7u : 6u, in,
                backward ? 3u : 1u, out);
  return et_kernel_runtime_dispatch(attn_rt, &call, error);
}

/* Exact binary32 score trace matching native/pa4_wider_attention_provider.c
 * to verify both online-softmax branches (rescale and non-rescale) execute. */
static void count_online_softmax_branches(const block_config *cfg,
                                          const float *q, const float *k,
                                          const int64_t *qp, const int64_t *kp,
                                          const uint8_t *mask,
                                          size_t *rescale_hits,
                                          size_t *non_rescale_hits) {
  const float scale = 1.0f / sqrtf((float)cfg->dh);
  const size_t group = cfg->hq / cfg->hkv;
  size_t rescales = 0u;
  size_t non_rescales = 0u;
  for (size_t n = 0; n < cfg->b; ++n) {
    for (size_t hq = 0; hq < cfg->hq; ++hq) {
      const size_t hkv = hq / group;
      const float *k_head = k + (n * cfg->hkv + hkv) * cfg->t * cfg->dh;
      for (size_t tq = 0; tq < cfg->t; ++tq) {
        const float *q_row = q + ((n * cfg->hq + hq) * cfg->t + tq) * cfg->dh;
        const int64_t q_pos = qp[n * cfg->t + tq];
        const uint8_t *m_row = mask + (n * cfg->t + tq) * cfg->t;
        float maximum = -INFINITY;
        for (size_t tk = 0; tk < cfg->t; ++tk) {
          if (m_row[tk] == 0u || kp[n * cfg->t + tk] > q_pos)
            continue;
          float sum = 0.0f;
          const float *k_row = k_head + tk * cfg->dh;
          for (size_t d = 0; d < cfg->dh; ++d)
            sum += q_row[d] * k_row[d];
          const float s = sum * scale;
          if (s > maximum) {
            if (maximum != -INFINITY)
              ++rescales;
            maximum = s;
          } else {
            ++non_rescales;
          }
        }
      }
    }
  }
  *rescale_hits = rescales;
  *non_rescale_hits = non_rescales;
}

static double compute_ce_loss_and_grad(const block_config *cfg,
                                       const float *logits,
                                       const uint32_t *targets,
                                       float *dlogits) {
  const size_t rows = cfg->b * cfg->t;
  double loss_sum = 0.0;
  const float inv_rows = 1.0f / (float)rows;
  for (size_t r = 0; r < rows; ++r) {
    const float *row = logits + r * VOCAB;
    float max_l = row[0];
    for (size_t v = 1; v < VOCAB; ++v)
      if (row[v] > max_l)
        max_l = row[v];
    double sum_exp64 = 0.0;
    for (size_t v = 0; v < VOCAB; ++v)
      sum_exp64 += exp((double)row[v] - (double)max_l);
    loss_sum += ((double)max_l + log(sum_exp64)) - (double)row[targets[r]];
    if (dlogits != NULL) {
      float exps[VOCAB];
      float sum_exp32 = 0.0f;
      for (size_t v = 0; v < VOCAB; ++v) {
        exps[v] = expf(row[v] - max_l);
        sum_exp32 += exps[v];
      }
      float *drow = dlogits + r * VOCAB;
      for (size_t v = 0; v < VOCAB; ++v) {
        const float p = exps[v] / sum_exp32;
        drow[v] = (p - (v == targets[r] ? 1.0f : 0.0f)) * inv_rows;
      }
    }
  }
  return loss_sum / (double)rows;
}

static int32_t block_forward(const et_kernel_runtime *mod5_rt,
                             const et_kernel_runtime *attn_rt,
                             const block_config *cfg, block_weights *w,
                             float *x, int64_t *qp, int64_t *kp, uint8_t *mask,
                             block_activations *a, et_kernel_error *attn_err) {
  const size_t rows = cfg->b * cfg->t;
  const size_t d_kv = cfg->hkv * cfg->dh;
  const size_t model_elems = rows * cfg->d_model;
  rmsnorm_tiled(mod5_rt, cfg, x, w->data[P_GAMMA1], NULL, a->norm1, NULL);
  linear_forward(a->norm1, w->data[P_WQ], rows, cfg->d_model, cfg->d_model,
                 a->q_tok);
  linear_forward(a->norm1, w->data[P_WK], rows, cfg->d_model, d_kv, a->k_tok);
  linear_forward(a->norm1, w->data[P_WV], rows, cfg->d_model, d_kv, a->v_tok);
  pack_heads(a->q_tok, cfg->b, cfg->t, cfg->hq, cfg->dh, a->q_attn);
  pack_heads(a->k_tok, cfg->b, cfg->t, cfg->hkv, cfg->dh, a->k_attn);
  pack_heads(a->v_tok, cfg->b, cfg->t, cfg->hkv, cfg->dh, a->v_attn);
  const int32_t status =
      dispatch_attention(attn_rt, cfg, a->q_attn, a->k_attn, a->v_attn, qp, kp,
                         mask, NULL, a->attn_out, NULL, NULL, attn_err);
  if (status != 0)
    return status;
  unpack_heads(a->attn_out, cfg->b, cfg->t, cfg->hq, cfg->dh, a->attn_tok);
  linear_forward(a->attn_tok, w->data[P_WO], rows, cfg->d_model, cfg->d_model,
                 a->proj);
  for (size_t i = 0; i < model_elems; ++i)
    a->residual[i] = x[i] + a->proj[i];
  rmsnorm_tiled(mod5_rt, cfg, a->residual, w->data[P_GAMMA2], NULL, a->norm2,
                NULL);
  linear_forward(a->norm2, w->data[P_WGATE], rows, cfg->d_model, cfg->d_ffn,
                 a->gate);
  linear_forward(a->norm2, w->data[P_WUP], rows, cfg->d_model, cfg->d_ffn,
                 a->up);
  swiglu_tiled(mod5_rt, cfg, a->gate, a->up, NULL, a->hidden, NULL);
  linear_forward(a->hidden, w->data[P_WDOWN], rows, cfg->d_ffn, cfg->d_model,
                 a->ffn);
  for (size_t i = 0; i < model_elems; ++i)
    a->block_out[i] = a->residual[i] + a->ffn[i];
  linear_forward(a->block_out, w->data[P_WLM], rows, cfg->d_model, VOCAB,
                 a->logits);
  return 0;
}

static int32_t block_forward_from_qkv(const et_kernel_runtime *mod5_rt,
                                      const et_kernel_runtime *attn_rt,
                                      const block_config *cfg, block_weights *w,
                                      float *x, int64_t *qp, int64_t *kp,
                                      uint8_t *mask, block_activations *a,
                                      et_kernel_error *attn_err) {
  const size_t rows = cfg->b * cfg->t;
  const size_t model_elems = rows * cfg->d_model;
  const int32_t status =
      dispatch_attention(attn_rt, cfg, a->q_attn, a->k_attn, a->v_attn, qp, kp,
                         mask, NULL, a->attn_out, NULL, NULL, attn_err);
  if (status != 0)
    return status;
  unpack_heads(a->attn_out, cfg->b, cfg->t, cfg->hq, cfg->dh, a->attn_tok);
  linear_forward(a->attn_tok, w->data[P_WO], rows, cfg->d_model, cfg->d_model,
                 a->proj);
  for (size_t i = 0; i < model_elems; ++i)
    a->residual[i] = x[i] + a->proj[i];
  rmsnorm_tiled(mod5_rt, cfg, a->residual, w->data[P_GAMMA2], NULL, a->norm2,
                NULL);
  linear_forward(a->norm2, w->data[P_WGATE], rows, cfg->d_model, cfg->d_ffn,
                 a->gate);
  linear_forward(a->norm2, w->data[P_WUP], rows, cfg->d_model, cfg->d_ffn,
                 a->up);
  swiglu_tiled(mod5_rt, cfg, a->gate, a->up, NULL, a->hidden, NULL);
  linear_forward(a->hidden, w->data[P_WDOWN], rows, cfg->d_ffn, cfg->d_model,
                 a->ffn);
  for (size_t i = 0; i < model_elems; ++i)
    a->block_out[i] = a->residual[i] + a->ffn[i];
  linear_forward(a->block_out, w->data[P_WLM], rows, cfg->d_model, VOCAB,
                 a->logits);
  return 0;
}

static int32_t block_backward(const et_kernel_runtime *mod5_rt,
                              const et_kernel_runtime *attn_rt,
                              const block_config *cfg, block_weights *w,
                              float *x, int64_t *qp, int64_t *kp, uint8_t *mask,
                              const uint32_t *targets, block_activations *a,
                              block_activations *g, block_weights *dw,
                              float *dx, double *out_loss,
                              et_kernel_error *attn_err) {
  const size_t rows = cfg->b * cfg->t;
  const size_t d_kv = cfg->hkv * cfg->dh;
  const size_t model_elems = rows * cfg->d_model;
  memset(g, 0, sizeof(*g));
  memset(dw, 0, sizeof(*dw));
  memset(dx, 0, model_elems * sizeof(float));

  *out_loss = compute_ce_loss_and_grad(cfg, a->logits, targets, g->logits);
  linear_backward(a->block_out, w->data[P_WLM], rows, cfg->d_model, VOCAB,
                  g->logits, g->block_out, dw->data[P_WLM]);
  linear_backward(a->hidden, w->data[P_WDOWN], rows, cfg->d_ffn, cfg->d_model,
                  g->block_out, g->hidden, dw->data[P_WDOWN]);
  swiglu_tiled(mod5_rt, cfg, a->gate, a->up, g->hidden, g->gate, g->up);
  linear_backward(a->norm2, w->data[P_WGATE], rows, cfg->d_model, cfg->d_ffn,
                  g->gate, g->norm2, dw->data[P_WGATE]);
  linear_backward(a->norm2, w->data[P_WUP], rows, cfg->d_model, cfg->d_ffn,
                  g->up, g->norm2, dw->data[P_WUP]);
  rmsnorm_tiled(mod5_rt, cfg, a->residual, w->data[P_GAMMA2], g->norm2,
                g->residual, dw->data[P_GAMMA2]);
  for (size_t i = 0; i < model_elems; ++i)
    g->residual[i] += g->block_out[i];
  linear_backward(a->attn_tok, w->data[P_WO], rows, cfg->d_model, cfg->d_model,
                  g->residual, g->attn_tok, dw->data[P_WO]);
  pack_heads(g->attn_tok, cfg->b, cfg->t, cfg->hq, cfg->dh, g->attn_out);
  const int32_t status =
      dispatch_attention(attn_rt, cfg, a->q_attn, a->k_attn, a->v_attn, qp, kp,
                         mask, g->attn_out, g->q_attn, g->k_attn, g->v_attn,
                         attn_err);
  if (status != 0)
    return status;
  unpack_heads(g->q_attn, cfg->b, cfg->t, cfg->hq, cfg->dh, g->q_tok);
  unpack_heads(g->k_attn, cfg->b, cfg->t, cfg->hkv, cfg->dh, g->k_tok);
  unpack_heads(g->v_attn, cfg->b, cfg->t, cfg->hkv, cfg->dh, g->v_tok);
  linear_backward(a->norm1, w->data[P_WQ], rows, cfg->d_model, cfg->d_model,
                  g->q_tok, g->norm1, dw->data[P_WQ]);
  linear_backward(a->norm1, w->data[P_WK], rows, cfg->d_model, d_kv, g->k_tok,
                  g->norm1, dw->data[P_WK]);
  linear_backward(a->norm1, w->data[P_WV], rows, cfg->d_model, d_kv, g->v_tok,
                  g->norm1, dw->data[P_WV]);
  rmsnorm_tiled(mod5_rt, cfg, x, w->data[P_GAMMA1], g->norm1, dx,
                dw->data[P_GAMMA1]);
  for (size_t i = 0; i < model_elems; ++i)
    dx[i] += g->residual[i];
  return 0;
}

static et_f32_tensor *new_tensor_from_floats(param_shape shape,
                                             const float *values,
                                             size_t count) {
  uint32_t bits[MAX_PARAM_ELEMS];
  CHECK(count <= MAX_PARAM_ELEMS);
  memcpy(bits, values, count * sizeof(float));
  et_f32_tensor *t = NULL;
  CHECK(et_f32_tensor_create_v1(shape.rank, shape.extents, &t, NULL) == 0);
  CHECK(et_f32_tensor_copy_bits_from_v1(t, bits, count, NULL) == 0);
  return t;
}

static live_model create_o2_model(const block_config *cfg,
                                  const block_weights *initial) {
  static const uint32_t base_options[OPTION_COUNT] = {
      0x3c800000u, /* lr = 0.015625 */
      0x3f600000u, /* beta1 = 0.875 */
      0x3f780000u, /* beta2 = 0.96875 */
      0x35800000u, /* eps = 2^-20 */
      0x3c800000u, /* weight_decay = 0.015625 */
  };
  live_model m = {0};
  et_o2_optimizer_builder *builder = NULL;
  CHECK(et_o2_optimizer_builder_create_v1(
            PARAM_COUNT, ET_O2_CLIP_NONE, 0u, ET_O2_SCHEDULE_LINEAR,
            WARMUP_STEPS, TRAIN_STEPS, 0x3e800000u /* min_ratio = 0.25 */,
            &builder, NULL) == 0);
  for (size_t p = 0; p < PARAM_COUNT; ++p) {
    const param_shape s = get_param_shape(cfg, p);
    const size_t count = get_param_count(cfg, p);
    et_f32_tensor *t = new_tensor_from_floats(s, initial->data[p], count);
    CHECK(et_f32_parameter_create_v1(t, &m.params[p], NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&t, NULL) == 0);
    CHECK(et_f32_parameter_bind_identity_v1(m.params[p], m.params[p], NULL) ==
          0);
    CHECK(et_o2_optimizer_builder_set_v1(
              builder, p, m.params[p], m.params[p],
              base_options[ET_O2_OPTION_LEARNING_RATE],
              base_options[ET_O2_OPTION_BETA1],
              base_options[ET_O2_OPTION_BETA2],
              base_options[ET_O2_OPTION_EPSILON],
              base_options[ET_O2_OPTION_WEIGHT_DECAY], NULL) == 0);
  }
  CHECK(et_o2_optimizer_builder_finish_v1(&builder, &m.optimizer, NULL) == 0);
  return m;
}

static void load_model_weights(const block_config *cfg, const live_model *m,
                               block_weights *out) {
  memset(out, 0, sizeof(*out));
  for (size_t p = 0; p < PARAM_COUNT; ++p) {
    const size_t count = get_param_count(cfg, p);
    uint32_t bits[MAX_PARAM_ELEMS];
    et_f32_tensor *snap = NULL;
    CHECK(et_f32_parameter_value_snapshot_v1(m->params[p], &snap, NULL) == 0);
    CHECK(et_f32_tensor_copy_bits_to_v1(snap, bits, count, NULL) == 0);
    CHECK(et_f32_tensor_destroy_v1(&snap, NULL) == 0);
    memcpy(out->data[p], bits, count * sizeof(float));
  }
}

static void capture_state(const block_config *cfg, const live_model *m,
                          state_bits *out) {
  memset(out, 0, sizeof(*out));
  for (size_t p = 0; p < PARAM_COUNT; ++p) {
    const size_t count = get_param_count(cfg, p);
    et_f32_tensor *snap = NULL;
    CHECK(et_f32_parameter_value_snapshot_v1(m->params[p], &snap, NULL) == 0);
    CHECK(et_f32_tensor_copy_bits_to_v1(snap, out->values[p], count, NULL) ==
          0);
    CHECK(et_f32_tensor_destroy_v1(&snap, NULL) == 0);
  }
  et_o2_optimizer_state *opt_state = NULL;
  size_t entries = 0u;
  CHECK(et_o2_optimizer_state_snapshot_v1(m->optimizer, &opt_state, NULL) == 0);
  CHECK(et_o2_optimizer_state_entry_count_v1(opt_state, &entries, NULL) == 0);
  CHECK(entries == PARAM_COUNT);
  CHECK(et_o2_optimizer_state_completed_updates_v1(opt_state, &out->completed,
                                                   NULL) == 0);
  CHECK(et_o2_optimizer_schedule_factor_bits_v1(
            m->optimizer, &out->schedule_factor, NULL) == 0);
  for (size_t p = 0; p < PARAM_COUNT; ++p) {
    const size_t count = get_param_count(cfg, p);
    for (uint32_t mk = 0u; mk < MOMENT_COUNT; ++mk) {
      CHECK(et_o2_optimizer_state_copy_moment_bits_v1(
                opt_state, p, mk, out->moments[p][mk], count, NULL) == 0);
    }
    for (uint32_t ok = 0u; ok < OPTION_COUNT; ++ok) {
      CHECK(et_o2_optimizer_state_option_bits_v1(
                opt_state, p, ok, &out->options[p][ok], NULL) == 0);
    }
  }
  CHECK(et_o2_optimizer_state_release_v1(opt_state, NULL) == 0);
}

static void check_gradients_absent(const live_model *m) {
  for (size_t p = 0; p < PARAM_COUNT; ++p) {
    et_f32_gradient_metadata_v1 meta = {.struct_size = sizeof(meta)};
    CHECK(et_f32_parameter_gradient_metadata_v1(m->params[p], &meta, NULL) ==
          0);
    CHECK(meta.state == ET_F32_GRADIENT_ABSENT);
    CHECK(meta.contribution_count == 0u);
    CHECK(meta.normalization_weight_bits == 0u);
  }
}

static void apply_i2_grad_and_o2_step(const block_config *cfg,
                                      const live_model *m,
                                      const block_weights *dw) {
  et_f32_tensor *numerators[PARAM_COUNT] = {0};
  et_f32_gradient_contribution_v1 contribs[PARAM_COUNT];
  for (size_t p = 0; p < PARAM_COUNT; ++p) {
    const param_shape s = get_param_shape(cfg, p);
    const size_t count = get_param_count(cfg, p);
    numerators[p] = new_tensor_from_floats(s, dw->data[p], count);
    contribs[p] = (et_f32_gradient_contribution_v1){
        .struct_size = sizeof(contribs[p]),
        .destination = m->params[p],
        .weighted_numerator = numerators[p],
        .expected_ordinal = 0u};
  }
  et_f32_gradient_plan *plan = NULL;
  CHECK(et_f32_gradient_plan_prepare_v1(PARAM_COUNT, contribs, 0x3f800000u,
                                        &plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_commit_v1(plan, NULL) == 0);
  CHECK(et_f32_gradient_plan_release_v1(&plan, NULL) == 0);
  for (size_t p = 0; p < PARAM_COUNT; ++p)
    CHECK(et_f32_tensor_destroy_v1(&numerators[p], NULL) == 0);
  CHECK(et_o2_optimizer_step_v1(m->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_zero_grad_v1(m->optimizer, NULL) == 0);
}

/* Central finite-difference checks (Richardson-extrapolated two-step stencil)
 * on both full block parameters/input and direct attention Q/K/V boundaries. */
static void run_central_fd_checks(const et_kernel_runtime *mod5_rt,
                                  et_kernel_runtime *const attn_rts[PROV_COUNT],
                                  const block_config *cfg, size_t cfg_idx) {
  block_weights base_w;
  init_weights(cfg, (uint32_t)(7001u + cfg_idx * 43u), &base_w);
  init_batch(cfg, cfg_idx, 0u, g_input_buf, g_targets_buf, g_qp_buf, g_kp_buf,
             g_mask_buf);

  const float h_coarse = 0x1p-6f;
  const float h_fine = 0x1p-7f;

  for (int prov = PROV_REF; prov < PROV_COUNT; ++prov) {
    et_kernel_error err;
    double base_loss = 0.0;
    CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &base_w, g_input_buf,
                        g_qp_buf, g_kp_buf, g_mask_buf, &g_fd_act, &err) == 0);
    CHECK(block_backward(mod5_rt, attn_rts[prov], cfg, &base_w, g_input_buf,
                         g_qp_buf, g_kp_buf, g_mask_buf, g_targets_buf,
                         &g_fd_act, &g_fd_grad, &g_dw_tmp[prov], g_dx_buf[prov],
                         &base_loss, &err) == 0);
    CHECK(isfinite(base_loss));

    double max_param_abs = 0.0;
    double max_param_rel = 0.0;
    size_t param_checks = 0u;

    /* Check sampled coordinates across all 10 parameter tensors. */
    for (size_t p = 0; p < PARAM_COUNT; ++p) {
      const size_t count = get_param_count(cfg, p);
      const size_t samples =
          (p == P_WQ || p == P_WK || p == P_WV || p == P_WO) ? 10u : 6u;
      const size_t n_samp = count < samples ? count : samples;
      double activity = 0.0;
      for (size_t i = 0; i < count; ++i)
        activity += fabs((double)g_dw_tmp[prov].data[p][i]);
      CHECK(activity > 1e-6);

      for (size_t s = 0; s < n_samp; ++s) {
        const size_t idx =
            n_samp > 1u ? (count - 1u) * s / (n_samp - 1u) : 0u;
        const float orig = base_w.data[p][idx];
        double est[2];
        const float hs[2] = {h_coarse, h_fine};
        for (int k = 0; k < 2; ++k) {
          base_w.data[p][idx] = orig + hs[k];
          CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &base_w,
                              g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                              &g_act[prov], &err) == 0);
          const double lp = compute_ce_loss_and_grad(
              cfg, g_act[prov].logits, g_targets_buf, NULL);
          base_w.data[p][idx] = orig - hs[k];
          CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &base_w,
                              g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                              &g_act[prov], &err) == 0);
          const double lm = compute_ce_loss_and_grad(
              cfg, g_act[prov].logits, g_targets_buf, NULL);
          est[k] = (lp - lm) / (2.0 * (double)hs[k]);
        }
        base_w.data[p][idx] = orig;
        const double numeric = (4.0 * est[1] - est[0]) / 3.0;
        const double analytic = (double)g_dw_tmp[prov].data[p][idx];
        const double delta = fabs(numeric - analytic);
        const double scale = fmax(fabs(numeric), fabs(analytic));
        const double rel = scale > 1e-7 ? delta / scale : 0.0;
        if (delta > max_param_abs)
          max_param_abs = delta;
        if (rel > max_param_rel)
          max_param_rel = rel;
        if (delta > 3e-5 + 2e-3 * fabs(analytic)) {
          fprintf(stderr,
                  "FD param fail %s %s p=%zu idx=%zu num=%.12g ana=%.12g "
                  "abs=%.12g\n",
                  cfg->label, provider_names[prov], p, idx, numeric, analytic,
                  delta);
          CHECK(0);
        }
        ++param_checks;
      }
    }

    /* Check sampled input coordinates dx. */
    const size_t x_count = cfg->b * cfg->t * cfg->d_model;
    const size_t x_samples = 8u;
    for (size_t s = 0; s < x_samples; ++s) {
      const size_t idx = (x_count - 1u) * s / (x_samples - 1u);
      const float orig = g_input_buf[idx];
      double est[2];
      const float hs[2] = {h_coarse, h_fine};
      for (int k = 0; k < 2; ++k) {
        g_input_buf[idx] = orig + hs[k];
        CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &base_w, g_input_buf,
                            g_qp_buf, g_kp_buf, g_mask_buf, &g_act[prov],
                            &err) == 0);
        const double lp = compute_ce_loss_and_grad(
            cfg, g_act[prov].logits, g_targets_buf, NULL);
        g_input_buf[idx] = orig - hs[k];
        CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &base_w, g_input_buf,
                            g_qp_buf, g_kp_buf, g_mask_buf, &g_act[prov],
                            &err) == 0);
        const double lm = compute_ce_loss_and_grad(
            cfg, g_act[prov].logits, g_targets_buf, NULL);
        est[k] = (lp - lm) / (2.0 * (double)hs[k]);
      }
      g_input_buf[idx] = orig;
      const double numeric = (4.0 * est[1] - est[0]) / 3.0;
      const double analytic = (double)g_dx_buf[prov][idx];
      const double delta = fabs(numeric - analytic);
      const double scale = fmax(fabs(numeric), fabs(analytic));
      const double rel = scale > 1e-7 ? delta / scale : 0.0;
      if (delta > max_param_abs)
        max_param_abs = delta;
      if (rel > max_param_rel)
        max_param_rel = rel;
      if (delta > 3e-5 + 2e-3 * fabs(analytic)) {
        fprintf(stderr,
                "FD input fail %s %s idx=%zu num=%.12g ana=%.12g abs=%.12g\n",
                cfg->label, provider_names[prov], idx, numeric, analytic, delta);
        CHECK(0);
      }
      ++param_checks;
    }

    /* Direct attention boundary FD checks on Q, K, V inside the wider block. */
    const size_t q_count = cfg->b * cfg->hq * cfg->t * cfg->dh;
    const size_t kv_count = cfg->b * cfg->hkv * cfg->t * cfg->dh;
    float *const qkv_ptrs[3] = {g_fd_act.q_attn, g_fd_act.k_attn,
                                g_fd_act.v_attn};
    const float *const dqkv_ptrs[3] = {g_fd_grad.q_attn, g_fd_grad.k_attn,
                                       g_fd_grad.v_attn};
    const size_t qkv_counts[3] = {q_count, kv_count, kv_count};
    double max_qkv_abs = 0.0;
    double max_qkv_rel = 0.0;
    size_t qkv_checks = 0u;

    for (size_t t_idx = 0; t_idx < 3u; ++t_idx) {
      const size_t count = qkv_counts[t_idx];
      const size_t samples = 10u;
      for (size_t s = 0; s < samples; ++s) {
        const size_t idx = (count - 1u) * s / (samples - 1u);
        const float orig = qkv_ptrs[t_idx][idx];
        double est[2];
        const float hs[2] = {h_coarse, h_fine};
        for (int k = 0; k < 2; ++k) {
          qkv_ptrs[t_idx][idx] = orig + hs[k];
          CHECK(block_forward_from_qkv(mod5_rt, attn_rts[prov], cfg, &base_w,
                                       g_input_buf, g_qp_buf, g_kp_buf,
                                       g_mask_buf, &g_fd_act, &err) == 0);
          const double lp = compute_ce_loss_and_grad(
              cfg, g_fd_act.logits, g_targets_buf, NULL);
          qkv_ptrs[t_idx][idx] = orig - hs[k];
          CHECK(block_forward_from_qkv(mod5_rt, attn_rts[prov], cfg, &base_w,
                                       g_input_buf, g_qp_buf, g_kp_buf,
                                       g_mask_buf, &g_fd_act, &err) == 0);
          const double lm = compute_ce_loss_and_grad(
              cfg, g_fd_act.logits, g_targets_buf, NULL);
          est[k] = (lp - lm) / (2.0 * (double)hs[k]);
        }
        qkv_ptrs[t_idx][idx] = orig;
        const double numeric = (4.0 * est[1] - est[0]) / 3.0;
        const double analytic = (double)dqkv_ptrs[t_idx][idx];
        const double delta = fabs(numeric - analytic);
        const double scale = fmax(fabs(numeric), fabs(analytic));
        const double rel = scale > 1e-7 ? delta / scale : 0.0;
        if (delta > max_qkv_abs)
          max_qkv_abs = delta;
        if (rel > max_qkv_rel)
          max_qkv_rel = rel;
        if (delta > 3e-5 + 2e-3 * fabs(analytic)) {
          fprintf(stderr,
                  "FD QKV fail %s %s tensor=%zu idx=%zu num=%.12g ana=%.12g "
                  "abs=%.12g\n",
                  cfg->label, provider_names[prov], t_idx, idx, numeric,
                  analytic, delta);
          CHECK(0);
        }
        ++qkv_checks;
      }
    }

    printf("FD %s %s block_checks=%zu block_max_abs=%.6e block_max_rel=%.6e "
           "qkv_checks=%zu qkv_max_abs=%.6e qkv_max_rel=%.6e\n",
           cfg->label, provider_names[prov], param_checks, max_param_abs,
           max_param_rel, qkv_checks, max_qkv_abs, max_qkv_rel);
  }
}

static void check_state_bitwise_equal(const state_bits *a, const state_bits *b) {
  CHECK(memcmp(a->values, b->values, sizeof(a->values)) == 0);
  CHECK(memcmp(a->moments, b->moments, sizeof(a->moments)) == 0);
  CHECK(memcmp(a->options, b->options, sizeof(a->options)) == 0);
  CHECK(a->completed == b->completed);
  CHECK(a->schedule_factor == b->schedule_factor);
}

static void check_live_counts_equal(const et_o2_test_live_counts_v1 *o2_a,
                                    const et_o2_test_live_counts_v1 *o2_b,
                                    const et_f32_test_live_counts_v1 *i2_a,
                                    const et_f32_test_live_counts_v1 *i2_b) {
  CHECK(memcmp(o2_a, o2_b, sizeof(*o2_a)) == 0);
  CHECK(memcmp(i2_a, i2_b, sizeof(*i2_a)) == 0);
}

/* Negative boundary & failure-atomicity + clean retry qualification. */
static void run_failure_atomic_suite(
    const et_kernel_runtime *mod5_rt,
    et_kernel_runtime *const attn_rts[PROV_COUNT], const block_config *cfg,
    size_t cfg_idx) {
  block_weights initial;
  init_weights(cfg, (uint32_t)(9001u + cfg_idx * 71u), &initial);

  state_bits *before = calloc(1u, sizeof(*before));
  state_bits *after = calloc(1u, sizeof(*after));
  state_bits *ctrl_state = calloc(1u, sizeof(*ctrl_state));
  CHECK(before != NULL && after != NULL && ctrl_state != NULL);

  const size_t q_count = cfg->b * cfg->hq * cfg->t * cfg->dh;
  const size_t kv_count = cfg->b * cfg->hkv * cfg->t * cfg->dh;

  for (int prov = PROV_REF; prov < PROV_COUNT; ++prov) {
    live_model probe = create_o2_model(cfg, &initial);
    live_model ctrl = create_o2_model(cfg, &initial);

    /* Advance both twins 2 steps so moments & schedule state are active. */
    for (size_t step = 0; step < 2u; ++step) {
      init_batch(cfg, cfg_idx, step, g_input_buf, g_targets_buf, g_qp_buf,
                 g_kp_buf, g_mask_buf);
      et_kernel_error err;
      double loss_p = 0.0, loss_c = 0.0;
      load_model_weights(cfg, &probe, &g_w_tmp[0]);
      CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[0],
                          g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                          &g_act[0], &err) == 0);
      CHECK(block_backward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[0],
                           g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                           g_targets_buf, &g_act[0], &g_grad[0], &g_dw_tmp[0],
                           g_dx_buf[0], &loss_p, &err) == 0);
      apply_i2_grad_and_o2_step(cfg, &probe, &g_dw_tmp[0]);

      load_model_weights(cfg, &ctrl, &g_w_tmp[1]);
      CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[1],
                          g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                          &g_act[1], &err) == 0);
      CHECK(block_backward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[1],
                           g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                           g_targets_buf, &g_act[1], &g_grad[1], &g_dw_tmp[1],
                           g_dx_buf[1], &loss_c, &err) == 0);
      apply_i2_grad_and_o2_step(cfg, &ctrl, &g_dw_tmp[1]);
    }

    capture_state(cfg, &probe, before);
    capture_state(cfg, &ctrl, ctrl_state);
    check_state_bitwise_equal(before, ctrl_state);
    check_gradients_absent(&probe);

    et_o2_test_live_counts_v1 o2_before = {.struct_size = sizeof(o2_before)};
    et_f32_test_live_counts_v1 i2_before = {.struct_size = sizeof(i2_before)};
    et_o2_test_live_counts_snapshot_v1(&o2_before);
    et_f32_test_live_counts_snapshot_v1(&i2_before);

    /* Prepare valid step-2 batch & forward activations for backward fault tests. */
    init_batch(cfg, cfg_idx, 2u, g_input_buf, g_targets_buf, g_qp_buf, g_kp_buf,
               g_mask_buf);
    load_model_weights(cfg, &probe, &g_w_tmp[0]);
    {
      et_kernel_error err;
      CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[0],
                          g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                          &g_act[0], &err) == 0);
    }
    /* Disjoint finite upstream dO buffer for isolated backward fault tests. */
    for (size_t i = 0; i < q_count; ++i)
      g_grad[0].attn_out[i] = deterministic_sample(i, 555u, 0x1p-8f);

    /* Sentinel buffers to verify failed calls leave outputs untouched. */
    unsigned char sentinel_q[MAX_ROWS * MAX_MODEL * sizeof(float)];
    unsigned char sentinel_kv[MAX_ROWS * MAX_MODEL * sizeof(float)];
    memset(sentinel_q, 0xa5, q_count * sizeof(float));
    memset(sentinel_kv, 0xa5, kv_count * sizeof(float));

    size_t faults_verified = 0u;

    /* 1 & 2: Malformed mask byte (2u) on forward and backward. */
    {
      const size_t bad_idx = cfg->t / 2u;
      g_mask_buf[bad_idx] = 2u;
      memset(g_act[0].attn_out, 0xa5, q_count * sizeof(float));
      et_kernel_error err = {0};
      int32_t st = block_forward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[0],
                                 g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                                 &g_act[0], &err);
      CHECK(st == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
            err.category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
            err.code == ET_KERNEL_CODE_INVALID_BUFFER &&
            strcmp(err.operation, "causal-attention.forward") == 0);
      CHECK(memcmp(g_act[0].attn_out, sentinel_q, q_count * sizeof(float)) ==
            0);
      ++faults_verified;

      memset(g_grad[0].q_attn, 0xa5, q_count * sizeof(float));
      memset(g_grad[0].k_attn, 0xa5, kv_count * sizeof(float));
      memset(g_grad[0].v_attn, 0xa5, kv_count * sizeof(float));
      memset(&err, 0, sizeof(err));
      st = dispatch_attention(attn_rts[prov], cfg, g_act[0].q_attn,
                              g_act[0].k_attn, g_act[0].v_attn, g_qp_buf,
                              g_kp_buf, g_mask_buf, g_grad[0].attn_out,
                              g_grad[0].q_attn, g_grad[0].k_attn,
                              g_grad[0].v_attn, &err);
      CHECK(st == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
            err.category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
            err.code == ET_KERNEL_CODE_INVALID_BUFFER &&
            strcmp(err.operation, "causal-attention.backward") == 0);
      CHECK(memcmp(g_grad[0].q_attn, sentinel_q, q_count * sizeof(float)) == 0);
      CHECK(memcmp(g_grad[0].k_attn, sentinel_kv, kv_count * sizeof(float)) ==
            0);
      CHECK(memcmp(g_grad[0].v_attn, sentinel_kv, kv_count * sizeof(float)) ==
            0);
      g_mask_buf[bad_idx] = 1u;
      ++faults_verified;
    }

    /* 3 & 4: Out-of-bounds T = 65 > ET_PA4_WIDER_MAX_KEYS (64) fwd & bwd. */
    {
      const size_t oob_t = ET_PA4_WIDER_MAX_KEYS + 1u;
      const uint64_t oob_shape[] = {1u, 1u, 1u, oob_t, oob_t, 1u};
      const uint64_t oob_q[] = {1u, 1u, oob_t, 1u};
      const uint64_t oob_pos[] = {1u, oob_t};
      const uint64_t oob_mask_s[] = {1u, oob_t, oob_t};
      float q_oob[65] = {0}, k_oob[65] = {0}, v_oob[65] = {0}, u_oob[65] = {0};
      float o_oob[65], dk_oob[65], dv_oob[65];
      unsigned char sent65[sizeof(o_oob)];
      memset(sent65, 0xa5, sizeof(sent65));
      int64_t pos_oob[65];
      uint8_t mask_oob[65 * 65];
      for (size_t i = 0; i < oob_t; ++i)
        pos_oob[i] = (int64_t)i;
      memset(mask_oob, 1u, sizeof(mask_oob));

      for (int dir = 0; dir < 2; ++dir) {
        memset(o_oob, 0xa5, sizeof(o_oob));
        memset(dk_oob, 0xa5, sizeof(dk_oob));
        memset(dv_oob, 0xa5, sizeof(dv_oob));
        const et_kernel_request_v1 req = {
            .struct_size = sizeof(req),
            .operation =
                dir == 0 ? "causal-attention.forward" : "causal-attention.backward",
            .dtype = "f32",
            .device = "cpu",
            .rank = 6u,
            .shape = oob_shape,
            .deterministic = 1u};
        const et_kernel_tensor_view_v1 in[] = {
            make_view(q_oob, "f32", 4u, oob_q),
            make_view(k_oob, "f32", 4u, oob_q),
            make_view(v_oob, "f32", 4u, oob_q),
            make_view(pos_oob, "i64", 2u, oob_pos),
            make_view(pos_oob, "i64", 2u, oob_pos),
            make_view(mask_oob, "bool", 3u, oob_mask_s),
            make_view(u_oob, "f32", 4u, oob_q)};
        et_kernel_tensor_view_v1 out[] = {
            make_view(o_oob, "f32", 4u, oob_q),
            make_view(dk_oob, "f32", 4u, oob_q),
            make_view(dv_oob, "f32", 4u, oob_q)};
        const et_kernel_call_v1 call = make_call(
            "kernel.causal-attention", &req, dir == 0 ? 6u : 7u, in,
            dir == 0 ? 1u : 3u, out);
        et_kernel_error err = {0};
        const et_kernel_provider_v1 *desc =
            prov == PROV_REF ? et_pa4_wider_ref_provider_v1()
                             : et_pa4_wider_online_provider_v1();
        int32_t st = desc->validate_call(&call, &err);
        CHECK(st == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
              err.category == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
              err.code == ET_KERNEL_CODE_INVALID_SHAPE);
        CHECK(memcmp(o_oob, sent65, sizeof(o_oob)) == 0);
        if (dir == 1) {
          CHECK(memcmp(dk_oob, sent65, sizeof(dk_oob)) == 0);
          CHECK(memcmp(dv_oob, sent65, sizeof(dv_oob)) == 0);
        }
        memset(&err, 0, sizeof(err));
        st = et_kernel_runtime_dispatch(attn_rts[prov], &call, &err);
        CHECK(st == ET_KERNEL_ERROR_UNSUPPORTED &&
              err.category == ET_KERNEL_ERROR_UNSUPPORTED &&
              err.code == ET_KERNEL_CODE_CAPABILITY_NOT_VERIFIED);
        CHECK(memcmp(o_oob, sent65, sizeof(o_oob)) == 0);
        if (dir == 1) {
          CHECK(memcmp(dk_oob, sent65, sizeof(dk_oob)) == 0);
          CHECK(memcmp(dv_oob, sent65, sizeof(dv_oob)) == 0);
        }
        ++faults_verified;
      }
    }

    /* 5, 6 & 7: Mismatched Q, K, and V shapes vs request shape (fwd & bwd). */
    {
      const uint64_t req_shape[] = {cfg->b, cfg->hq, cfg->hkv, cfg->t, cfg->t,
                                    cfg->dh};
      const uint64_t q_shape[] = {cfg->b, cfg->hq, cfg->t, cfg->dh};
      const uint64_t kv_shape[] = {cfg->b, cfg->hkv, cfg->t, cfg->dh};
      const uint64_t bad_q_shape[] = {cfg->b, cfg->hq - 1u, cfg->t, cfg->dh};
      const uint64_t bad_k_shape[] = {cfg->b, cfg->hkv, cfg->t - 1u, cfg->dh};
      const uint64_t bad_v_shape[] = {cfg->b, cfg->hkv, cfg->t, cfg->dh - 1u};
      const uint64_t pos_shape[] = {cfg->b, cfg->t};
      const uint64_t mask_shape[] = {cfg->b, cfg->t, cfg->t};

      /* Bad Q shape on forward */
      memset(g_act[0].attn_out, 0xa5, q_count * sizeof(float));
      const et_kernel_request_v1 req_f = {
          .struct_size = sizeof(req_f),
          .operation = "causal-attention.forward",
          .dtype = "f32",
          .device = "cpu",
          .rank = 6u,
          .shape = req_shape,
          .deterministic = 1u};
      const et_kernel_tensor_view_v1 in_bad_q[] = {
          make_view(g_act[0].q_attn, "f32", 4u, bad_q_shape),
          make_view(g_act[0].k_attn, "f32", 4u, kv_shape),
          make_view(g_act[0].v_attn, "f32", 4u, kv_shape),
          make_view(g_qp_buf, "i64", 2u, pos_shape),
          make_view(g_kp_buf, "i64", 2u, pos_shape),
          make_view(g_mask_buf, "bool", 3u, mask_shape)};
      et_kernel_tensor_view_v1 out_f[] = {
          make_view(g_act[0].attn_out, "f32", 4u, q_shape)};
      const et_kernel_call_v1 call_bad_q =
          make_call("kernel.causal-attention", &req_f, 6u, in_bad_q, 1u, out_f);
      et_kernel_error err = {0};
      int32_t st =
          et_kernel_runtime_dispatch(attn_rts[prov], &call_bad_q, &err);
      CHECK(st == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
            err.category == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
            err.code == ET_KERNEL_CODE_INVALID_SHAPE);
      CHECK(memcmp(g_act[0].attn_out, sentinel_q, q_count * sizeof(float)) ==
            0);
      ++faults_verified;

      /* Bad K shape on forward */
      memset(g_act[0].attn_out, 0xa5, q_count * sizeof(float));
      const et_kernel_tensor_view_v1 in_f[] = {
          make_view(g_act[0].q_attn, "f32", 4u, q_shape),
          make_view(g_act[0].k_attn, "f32", 4u, bad_k_shape),
          make_view(g_act[0].v_attn, "f32", 4u, kv_shape),
          make_view(g_qp_buf, "i64", 2u, pos_shape),
          make_view(g_kp_buf, "i64", 2u, pos_shape),
          make_view(g_mask_buf, "bool", 3u, mask_shape)};
      const et_kernel_call_v1 call_f =
          make_call("kernel.causal-attention", &req_f, 6u, in_f, 1u, out_f);
      memset(&err, 0, sizeof(err));
      st = et_kernel_runtime_dispatch(attn_rts[prov], &call_f, &err);
      CHECK(st == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
            err.category == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
            err.code == ET_KERNEL_CODE_INVALID_SHAPE);
      CHECK(memcmp(g_act[0].attn_out, sentinel_q, q_count * sizeof(float)) ==
            0);
      ++faults_verified;

      /* Bad V shape on backward */
      memset(g_grad[0].q_attn, 0xa5, q_count * sizeof(float));
      memset(g_grad[0].k_attn, 0xa5, kv_count * sizeof(float));
      memset(g_grad[0].v_attn, 0xa5, kv_count * sizeof(float));
      const et_kernel_request_v1 req_b = {
          .struct_size = sizeof(req_b),
          .operation = "causal-attention.backward",
          .dtype = "f32",
          .device = "cpu",
          .rank = 6u,
          .shape = req_shape,
          .deterministic = 1u};
      const et_kernel_tensor_view_v1 in_b[] = {
          make_view(g_act[0].q_attn, "f32", 4u, q_shape),
          make_view(g_act[0].k_attn, "f32", 4u, kv_shape),
          make_view(g_act[0].v_attn, "f32", 4u, bad_v_shape),
          make_view(g_qp_buf, "i64", 2u, pos_shape),
          make_view(g_kp_buf, "i64", 2u, pos_shape),
          make_view(g_mask_buf, "bool", 3u, mask_shape),
          make_view(g_grad[0].attn_out, "f32", 4u, q_shape)};
      et_kernel_tensor_view_v1 out_b[] = {
          make_view(g_grad[0].q_attn, "f32", 4u, q_shape),
          make_view(g_grad[0].k_attn, "f32", 4u, kv_shape),
          make_view(g_grad[0].v_attn, "f32", 4u, kv_shape)};
      const et_kernel_call_v1 call_b =
          make_call("kernel.causal-attention", &req_b, 7u, in_b, 3u, out_b);
      memset(&err, 0, sizeof(err));
      st = et_kernel_runtime_dispatch(attn_rts[prov], &call_b, &err);
      CHECK(st == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
            err.category == ET_KERNEL_ERROR_SHAPE_MISMATCH &&
            err.code == ET_KERNEL_CODE_INVALID_SHAPE);
      CHECK(memcmp(g_grad[0].q_attn, sentinel_q, q_count * sizeof(float)) == 0);
      CHECK(memcmp(g_grad[0].k_attn, sentinel_kv, kv_count * sizeof(float)) ==
            0);
      CHECK(memcmp(g_grad[0].v_attn, sentinel_kv, kv_count * sizeof(float)) ==
            0);
      ++faults_verified;
    }

    /* 8..13: NaN, +Inf, -Inf in Q, K, V (fwd) and dO (bwd). */
    {
      const float bad_vals[3] = {NAN, INFINITY, -INFINITY};
      float *const fwd_targets[3] = {g_act[0].q_attn, g_act[0].k_attn,
                                     g_act[0].v_attn};
      for (int i = 0; i < 3; ++i) {
        const float saved = fwd_targets[i][i];
        fwd_targets[i][i] = bad_vals[i];
        memset(g_act[0].attn_out, 0xa5, q_count * sizeof(float));
        et_kernel_error err = {0};
        const int32_t st = dispatch_attention(
            attn_rts[prov], cfg, g_act[0].q_attn, g_act[0].k_attn,
            g_act[0].v_attn, g_qp_buf, g_kp_buf, g_mask_buf, NULL,
            g_act[0].attn_out, NULL, NULL, &err);
        CHECK(st == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
              err.category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
              err.code == ET_KERNEL_CODE_INVALID_BUFFER &&
              strcmp(err.operation, "causal-attention.forward") == 0);
        CHECK(memcmp(g_act[0].attn_out, sentinel_q, q_count * sizeof(float)) ==
              0);
        fwd_targets[i][i] = saved;
        ++faults_verified;
      }

      /* Inject NaN, +Inf, -Inf into disjoint upstream dO on backward. */
      for (int i = 0; i < 3; ++i) {
        const float saved = g_grad[0].attn_out[i];
        g_grad[0].attn_out[i] = bad_vals[i];
        memset(g_grad[0].q_attn, 0xa5, q_count * sizeof(float));
        memset(g_grad[0].k_attn, 0xa5, kv_count * sizeof(float));
        memset(g_grad[0].v_attn, 0xa5, kv_count * sizeof(float));
        et_kernel_error err = {0};
        const int32_t st = dispatch_attention(
            attn_rts[prov], cfg, g_act[0].q_attn, g_act[0].k_attn,
            g_act[0].v_attn, g_qp_buf, g_kp_buf, g_mask_buf, g_grad[0].attn_out,
            g_grad[0].q_attn, g_grad[0].k_attn, g_grad[0].v_attn, &err);
        CHECK(st == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
              err.category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
              err.code == ET_KERNEL_CODE_INVALID_BUFFER &&
              strcmp(err.operation, "causal-attention.backward") == 0);
        CHECK(memcmp(g_grad[0].q_attn, sentinel_q, q_count * sizeof(float)) ==
              0);
        CHECK(memcmp(g_grad[0].k_attn, sentinel_kv, kv_count * sizeof(float)) ==
              0);
        CHECK(memcmp(g_grad[0].v_attn, sentinel_kv, kv_count * sizeof(float)) ==
              0);
        g_grad[0].attn_out[i] = saved;
        ++faults_verified;
      }
    }

    CHECK(faults_verified == 13u);

    /* Confirm complete failure-atomicity: live counts, gradients, and state. */
    et_o2_test_live_counts_v1 o2_after = {.struct_size = sizeof(o2_after)};
    et_f32_test_live_counts_v1 i2_after = {.struct_size = sizeof(i2_after)};
    et_o2_test_live_counts_snapshot_v1(&o2_after);
    et_f32_test_live_counts_snapshot_v1(&i2_after);
    check_live_counts_equal(&o2_before, &o2_after, &i2_before, &i2_after);
    check_gradients_absent(&probe);
    capture_state(cfg, &probe, after);
    check_state_bitwise_equal(after, before);

    /* Clean retry on step 2 must match the uninterrupted twin bit-for-bit. */
    init_batch(cfg, cfg_idx, 2u, g_input_buf, g_targets_buf, g_qp_buf, g_kp_buf,
               g_mask_buf);
    {
      et_kernel_error err;
      double loss_p = 0.0, loss_c = 0.0;
      load_model_weights(cfg, &probe, &g_w_tmp[0]);
      CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[0],
                          g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                          &g_act[0], &err) == 0);
      CHECK(block_backward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[0],
                           g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                           g_targets_buf, &g_act[0], &g_grad[0], &g_dw_tmp[0],
                           g_dx_buf[0], &loss_p, &err) == 0);
      apply_i2_grad_and_o2_step(cfg, &probe, &g_dw_tmp[0]);

      load_model_weights(cfg, &ctrl, &g_w_tmp[1]);
      CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[1],
                          g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                          &g_act[1], &err) == 0);
      CHECK(block_backward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[1],
                           g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                           g_targets_buf, &g_act[1], &g_grad[1], &g_dw_tmp[1],
                           g_dx_buf[1], &loss_c, &err) == 0);
      apply_i2_grad_and_o2_step(cfg, &ctrl, &g_dw_tmp[1]);

      const float lf_p = (float)loss_p;
      const float lf_c = (float)loss_c;
      CHECK(memcmp(&lf_p, &lf_c, sizeof(float)) == 0);
      CHECK(memcmp(g_act[0].logits, g_act[1].logits,
                   cfg->b * cfg->t * VOCAB * sizeof(float)) == 0);
      capture_state(cfg, &probe, after);
      capture_state(cfg, &ctrl, ctrl_state);
      CHECK(after->completed == 3u);
      check_state_bitwise_equal(after, ctrl_state);
    }

    printf("ATOMIC %s %s faults=%zu pre_retry_bitwise=PASS "
           "clean_retry_twin_bitwise=PASS\n",
           cfg->label, provider_names[prov], faults_verified);
  }

  free(before);
  free(after);
  free(ctrl_state);
}

static void qualify_config(const et_kernel_runtime *mod5_rt,
                           et_kernel_runtime *const attn_rts[PROV_COUNT],
                           size_t cfg_idx) {
  const block_config *cfg = &configs[cfg_idx];
  printf("CONFIG %s shape=[%zu,%zu,%zu,%zu,%zu,%zu] d_model=%zu d_ffn=%zu "
         "vocab=%d\n",
         cfg->label, cfg->b, cfg->hq, cfg->hkv, cfg->t, cfg->t, cfg->dh,
         cfg->d_model, cfg->d_ffn, VOCAB);

  if (cfg->run_fd)
    run_central_fd_checks(mod5_rt, attn_rts, cfg, cfg_idx);

  block_weights initial;
  init_weights(cfg, (uint32_t)(3001u + cfg_idx * 53u), &initial);

  live_model models[PROV_COUNT];
  for (int prov = PROV_REF; prov < PROV_COUNT; ++prov)
    models[prov] = create_o2_model(cfg, &initial);

  state_bits *st_ref = calloc(1u, sizeof(*st_ref));
  state_bits *st_onl = calloc(1u, sizeof(*st_onl));
  CHECK(st_ref != NULL && st_onl != NULL);

  const size_t rows = cfg->b * cfg->t;
  const size_t q_count = cfg->b * cfg->hq * cfg->t * cfg->dh;
  const size_t kv_count = cfg->b * cfg->hkv * cfg->t * cfg->dh;
  const size_t logits_count = rows * VOCAB;

  error_metrics m_attn_o_s0 = {0}, m_logits_s0 = {0}, m_dqkv_s0 = {0},
                m_dw_s0 = {0}, m_loss_s0 = {0};
  error_metrics m_attn_o_all = {0}, m_logits_all = {0}, m_dqkv_all = {0},
                m_dw_all = {0}, m_w_all = {0}, m_m1_all = {0}, m_m2_all = {0},
                m_loss_all = {0};

  double losses[PROV_COUNT][TRAIN_STEPS + 1];
  size_t total_rescales = 0u, total_non_rescales = 0u;

  for (size_t step = 0; step < TRAIN_STEPS; ++step) {
    init_batch(cfg, cfg_idx, step, g_input_buf, g_targets_buf, g_qp_buf,
               g_kp_buf, g_mask_buf);

    for (int prov = PROV_REF; prov < PROV_COUNT; ++prov) {
      et_kernel_error err;
      load_model_weights(cfg, &models[prov], &g_w_tmp[prov]);
      CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[prov],
                          g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                          &g_act[prov], &err) == 0);
      CHECK(block_backward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[prov],
                           g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                           g_targets_buf, &g_act[prov], &g_grad[prov],
                           &g_dw_tmp[prov], g_dx_buf[prov],
                           &losses[prov][step], &err) == 0);
      CHECK(isfinite(losses[prov][step]));
    }

    size_t step_rescales = 0u, step_non_rescales = 0u;
    count_online_softmax_branches(cfg, g_act[PROV_ONLINE].q_attn,
                                  g_act[PROV_ONLINE].k_attn, g_qp_buf, g_kp_buf,
                                  g_mask_buf, &step_rescales,
                                  &step_non_rescales);
    CHECK(step_rescales > 0u && step_non_rescales > 0u);
    total_rescales += step_rescales;
    total_non_rescales += step_non_rescales;

    const float loss_f32_ref = (float)losses[PROV_REF][step];
    const float loss_f32_onl = (float)losses[PROV_ONLINE][step];

    if (step == 0u) {
      /* Step-0 single forward/backward strict contract: 3e-7 + 3e-6 * max(|a|,|b|). */
      const double atol_s0 = 3e-7;
      const double rtol_s0 = 3e-6;
      compare_arrays(g_act[PROV_REF].attn_out, g_act[PROV_ONLINE].attn_out,
                     q_count, atol_s0, rtol_s0, &m_attn_o_s0, "step0 attn_O");
      compare_arrays(g_act[PROV_REF].logits, g_act[PROV_ONLINE].logits,
                     logits_count, atol_s0, rtol_s0, &m_logits_s0,
                     "step0 logits");
      compare_arrays(g_grad[PROV_REF].q_attn, g_grad[PROV_ONLINE].q_attn,
                     q_count, atol_s0, rtol_s0, &m_dqkv_s0, "step0 dQ");
      compare_arrays(g_grad[PROV_REF].k_attn, g_grad[PROV_ONLINE].k_attn,
                     kv_count, atol_s0, rtol_s0, &m_dqkv_s0, "step0 dK");
      compare_arrays(g_grad[PROV_REF].v_attn, g_grad[PROV_ONLINE].v_attn,
                     kv_count, atol_s0, rtol_s0, &m_dqkv_s0, "step0 dV");
      for (size_t p = 0; p < PARAM_COUNT; ++p) {
        compare_arrays(g_dw_tmp[PROV_REF].data[p],
                       g_dw_tmp[PROV_ONLINE].data[p], get_param_count(cfg, p),
                       atol_s0, rtol_s0, &m_dw_s0, "step0 dW");
      }
      compare_arrays(&loss_f32_ref, &loss_f32_onl, 1u, atol_s0, rtol_s0,
                     &m_loss_s0, "step0 loss");

      /* Isolated backward parity: online backward with reference dO must match
       * reference dQ/dK/dV bit-for-bit. */
      float iso_dq[MAX_ROWS * MAX_MODEL];
      float iso_dk[MAX_ROWS * MAX_MODEL];
      float iso_dv[MAX_ROWS * MAX_MODEL];
      et_kernel_error err;
      CHECK(dispatch_attention(
                attn_rts[PROV_ONLINE], cfg, g_act[PROV_REF].q_attn,
                g_act[PROV_REF].k_attn, g_act[PROV_REF].v_attn, g_qp_buf,
                g_kp_buf, g_mask_buf, g_grad[PROV_REF].attn_out, iso_dq, iso_dk,
                iso_dv, &err) == 0);
      CHECK(memcmp(iso_dq, g_grad[PROV_REF].q_attn, q_count * sizeof(float)) ==
            0);
      CHECK(memcmp(iso_dk, g_grad[PROV_REF].k_attn, kv_count * sizeof(float)) ==
            0);
      CHECK(memcmp(iso_dv, g_grad[PROV_REF].v_attn, kv_count * sizeof(float)) ==
            0);
    }

    /* Multi-step drift bounds (tightly bounded over 6 AdamW steps). */
    const double atol_ms = 2e-5;
    const double rtol_ms = 2e-4;
    compare_arrays(g_act[PROV_REF].attn_out, g_act[PROV_ONLINE].attn_out,
                   q_count, atol_ms, rtol_ms, &m_attn_o_all, "multi attn_O");
    compare_arrays(g_act[PROV_REF].logits, g_act[PROV_ONLINE].logits,
                   logits_count, atol_ms, rtol_ms, &m_logits_all,
                   "multi logits");
    compare_arrays(g_grad[PROV_REF].q_attn, g_grad[PROV_ONLINE].q_attn, q_count,
                   atol_ms, rtol_ms, &m_dqkv_all, "multi dQ");
    compare_arrays(g_grad[PROV_REF].k_attn, g_grad[PROV_ONLINE].k_attn,
                   kv_count, atol_ms, rtol_ms, &m_dqkv_all, "multi dK");
    compare_arrays(g_grad[PROV_REF].v_attn, g_grad[PROV_ONLINE].v_attn,
                   kv_count, atol_ms, rtol_ms, &m_dqkv_all, "multi dV");
    for (size_t p = 0; p < PARAM_COUNT; ++p) {
      compare_arrays(g_dw_tmp[PROV_REF].data[p], g_dw_tmp[PROV_ONLINE].data[p],
                     get_param_count(cfg, p), atol_ms, rtol_ms, &m_dw_all,
                     "multi dW");
    }
    compare_arrays(&loss_f32_ref, &loss_f32_onl, 1u, atol_ms, rtol_ms,
                   &m_loss_all, "multi loss");

    for (int prov = PROV_REF; prov < PROV_COUNT; ++prov)
      apply_i2_grad_and_o2_step(cfg, &models[prov], &g_dw_tmp[prov]);

    capture_state(cfg, &models[PROV_REF], st_ref);
    capture_state(cfg, &models[PROV_ONLINE], st_onl);
    CHECK(st_ref->completed == step + 1u);
    CHECK(st_onl->completed == step + 1u);
    CHECK(st_ref->schedule_factor == st_onl->schedule_factor);
    /* Verify linear warmup (2 steps) -> linear decay to min_ratio=0.25. */
    if (step == 0u)
      CHECK(st_ref->schedule_factor == 0x3f800000u); /* next step 2: 1.0 */
    else if (step == 1u)
      CHECK(st_ref->schedule_factor == 0x3f500000u ||
            st_ref->schedule_factor < 0x3f800000u); /* decay active */
    else if (step == TRAIN_STEPS - 1u)
      CHECK(st_ref->schedule_factor == 0x3e800000u); /* clamped at 0.25 */
    for (size_t p = 0; p < PARAM_COUNT; ++p) {
      const size_t count = get_param_count(cfg, p);
      compare_bits_arrays(st_ref->values[p], st_onl->values[p], count, atol_ms,
                          rtol_ms, &m_w_all, "O2 weights");
      compare_bits_arrays(st_ref->moments[p][ET_O2_MOMENT_EXP_AVG],
                          st_onl->moments[p][ET_O2_MOMENT_EXP_AVG], count,
                          atol_ms, rtol_ms, &m_m1_all, "O2 exp_avg");
      compare_bits_arrays(st_ref->moments[p][ET_O2_MOMENT_EXP_AVG_SQ],
                          st_onl->moments[p][ET_O2_MOMENT_EXP_AVG_SQ], count,
                          atol_ms, rtol_ms, &m_m2_all, "O2 exp_avg_sq");
    }
  }

  /* Verify all 10 parameters have nonzero exp_avg & exp_avg_sq activity. */
  for (size_t p = 0; p < PARAM_COUNT; ++p) {
    const size_t count = get_param_count(cfg, p);
    for (uint32_t mk = 0u; mk < MOMENT_COUNT; ++mk) {
      uint32_t ref_nz = 0u, onl_nz = 0u;
      for (size_t i = 0; i < count; ++i) {
        ref_nz |= st_ref->moments[p][mk][i] & UINT32_C(0x7fffffff);
        onl_nz |= st_onl->moments[p][mk][i] & UINT32_C(0x7fffffff);
      }
      CHECK(ref_nz != 0u && onl_nz != 0u);
    }
  }

  /* Post-training evaluation on step-0 batch confirms real loss decrease. */
  init_batch(cfg, cfg_idx, 0u, g_input_buf, g_targets_buf, g_qp_buf, g_kp_buf,
             g_mask_buf);
  for (int prov = PROV_REF; prov < PROV_COUNT; ++prov) {
    et_kernel_error err;
    load_model_weights(cfg, &models[prov], &g_w_tmp[prov]);
    CHECK(block_forward(mod5_rt, attn_rts[prov], cfg, &g_w_tmp[prov],
                        g_input_buf, g_qp_buf, g_kp_buf, g_mask_buf,
                        &g_act[prov], &err) == 0);
    losses[prov][TRAIN_STEPS] = compute_ce_loss_and_grad(
        cfg, g_act[prov].logits, g_targets_buf, NULL);
    CHECK(isfinite(losses[prov][TRAIN_STEPS]) &&
          losses[prov][TRAIN_STEPS] < losses[prov][0]);
  }

  printf("STEP0 %s attn_O=(abs=%.3e rel=%.3e ulps=%" PRIu32 ") "
         "logits=(abs=%.3e rel=%.3e) dQKV=(abs=%.3e rel=%.3e) "
         "dW=(abs=%.3e rel=%.3e) loss=(abs=%.3e ulps=%" PRIu32 ") "
         "iso_bwd_bitwise=PASS\n",
         cfg->label, m_attn_o_s0.max_abs, m_attn_o_s0.max_rel,
         m_attn_o_s0.max_ulps, m_logits_s0.max_abs, m_logits_s0.max_rel,
         m_dqkv_s0.max_abs, m_dqkv_s0.max_rel, m_dw_s0.max_abs,
         m_dw_s0.max_rel, m_loss_s0.max_abs, m_loss_s0.max_ulps);

  printf("O2_6STEP %s branches=(rescale=%zu non_rescale=%zu) "
         "loss_ref=%.6f->%.6f loss_onl=%.6f->%.6f "
         "W=(abs=%.3e rel=%.3e) m1=(abs=%.3e rel=%.3e) m2=(abs=%.3e rel=%.3e) "
         "logits=(abs=%.3e) dQKV=(abs=%.3e) dW=(abs=%.3e) loss_diff=%.3e\n",
         cfg->label, total_rescales, total_non_rescales, losses[PROV_REF][0],
         losses[PROV_REF][TRAIN_STEPS], losses[PROV_ONLINE][0],
         losses[PROV_ONLINE][TRAIN_STEPS], m_w_all.max_abs, m_w_all.max_rel,
         m_m1_all.max_abs, m_m1_all.max_rel, m_m2_all.max_abs, m_m2_all.max_rel,
         m_logits_all.max_abs, m_dqkv_all.max_abs, m_dw_all.max_abs,
         m_loss_all.max_abs);

  free(st_ref);
  free(st_onl);

  if (cfg->run_atomic)
    run_failure_atomic_suite(mod5_rt, attn_rts, cfg, cfg_idx);
}

int main(void) {
  et_kernel_runtime *mod5_rt = discover_provider(et_mod5_kernel_provider_v1());
  et_kernel_runtime *attn_rts[PROV_COUNT] = {
      [PROV_REF] = discover_provider(et_pa4_wider_ref_provider_v1()),
      [PROV_ONLINE] = discover_provider(et_pa4_wider_online_provider_v1())};

  CHECK(et_kernel_runtime_capability_find(mod5_rt, "kernel.rmsnorm") != NULL);
  CHECK(et_kernel_runtime_capability_find(mod5_rt, "kernel.swiglu") != NULL);
  for (int prov = PROV_REF; prov < PROV_COUNT; ++prov) {
    const et_kernel_capability_v1 *cap = et_kernel_runtime_capability_find(
        attn_rts[prov], "kernel.causal-attention");
    CHECK(cap != NULL && strcmp(cap->implementation, provider_impls[prov]) == 0);
  }

  for (size_t i = 0; i < CONFIG_COUNT; ++i)
    qualify_config(mod5_rt, attn_rts, i);

  et_kernel_runtime_destroy(mod5_rt);
  for (int prov = PROV_REF; prov < PROV_COUNT; ++prov)
    et_kernel_runtime_destroy(attn_rts[prov]);

  printf("PA4-Wider wider-sequence MOD5/O2 qualification: PASS "
         "(%d configs T=4..64, MHA/GQA/MQA, 6-step linear O2 AdamW, "
         "central FD, failure-atomic boundary & retry)\n",
         CONFIG_COUNT);
  return EXIT_SUCCESS;
}
