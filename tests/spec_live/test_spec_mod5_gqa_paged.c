#include "eshkol_transformer/mod5_primitives_abi.h"
#include "eshkol_transformer/paged_kv_abi.h"
#include "eshkol_transformer/spec_paged_round_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

enum {
  VOCAB = 32,
  MAX_SEQ = 8,
  WIDTH = 16,
  Q_HEADS = 4,
  KV_HEADS = 2,
  HEAD_DIM = 4,
  GQA_GROUP = Q_HEADS / KV_HEADS,
  KV_WIDTH = KV_HEADS * HEAD_DIM,
  FFN_WIDTH = 32,
  NUM_LAYERS = 1,
  BLOCK_SIZE = 2,
  MAX_BLOCKS_PER_SEQ = MAX_SEQ / BLOCK_SIZE,
  POOL_BLOCKS = 16,
  POOL_MAX_SEQS = 8,
  HORIZON = 2,
  DRAFT = 0,
  TARGET = 1,
  MODELS = 2,
  INJECTED_ERROR = -29
};

static const float RMS_EPS = 1.0e-4f;
static const float ATTN_SCALE = 0.5f; /* exact 1.0f / sqrtf(4.0f) */
static const float LOGIT_PARITY_BOUND = 2.0e-6f;
static const float ATTN_PARITY_BOUND = 1.0e-6f;

typedef struct mod5_gqa_model {
  uint64_t id;
  float tok_emb[VOCAB][WIDTH];
  float pos_emb[MAX_SEQ][WIDTH];
  float gamma1[WIDTH];
  float w_q[WIDTH][WIDTH];
  float w_k[KV_WIDTH][WIDTH];
  float w_v[KV_WIDTH][WIDTH];
  float w_o[WIDTH][WIDTH];
  float gamma2[WIDTH];
  float w_gate[FFN_WIDTH][WIDTH];
  float w_up[FFN_WIDTH][WIDTH];
  float w_down[WIDTH][FFN_WIDTH];
  float gamma_final[WIDTH];
  float w_lm[VOCAB][WIDTH];
  float b_lm[VOCAB];
  et_paged_kv_prefix_context_v1 prefix_ctx;
} mod5_gqa_model;

typedef struct dense_replay {
  uint32_t seq_len;
  float k[MAX_SEQ][KV_WIDTH];
  float v[MAX_SEQ][KV_WIDTH];
  float attn[MAX_SEQ][WIDTH];
  float logits[MAX_SEQ][VOCAB];
} dense_replay;

typedef struct token_qkv {
  float x[WIDTH];
  float q[WIDTH];
  float k[KV_WIDTH];
  float v[KV_WIDTH];
} token_qkv;

typedef struct pool_snapshot {
  et_paged_kv_stats stats;
  uint32_t seq_len;
  uint32_t num_blocks;
  uint32_t block_table[MAX_BLOCKS_PER_SEQ];
  uint32_t refcounts[POOL_BLOCKS];
  float k[MAX_SEQ][KV_WIDTH];
  float v[MAX_SEQ][KV_WIDTH];
} pool_snapshot;

typedef struct round_callback_ctx {
  const et_kernel_runtime *runtime;
  const mod5_gqa_model *models[MODELS];
  uint32_t expected_position;
  int32_t injected_error;
  uint32_t calls;
  token_qkv tail_qkv[MODELS];
} round_callback_ctx;

typedef struct scenario_metrics {
  float max_attn_err;
  float max_logit_err;
  uint32_t verified_rows;
  uint32_t kv_tokens_checked;
} scenario_metrics;

static const et_kernel_provider_v1 *resolve_mod5(void *context,
                                                 const char *symbol) {
  (void)context;
  return strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0
             ? et_mod5_kernel_provider_v1()
             : NULL;
}

static et_kernel_runtime *discover_mod5(void) {
  et_kernel_runtime *runtime = NULL;
  et_kernel_error error;
  CHECK(et_kernel_runtime_discover(resolve_mod5, NULL, &runtime, &error) == 0);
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

static void dispatch_mod5(const et_kernel_runtime *runtime, const char *cap,
                          const et_kernel_request_v1 *request, size_t n_in,
                          const et_kernel_tensor_view_v1 *in, size_t n_out,
                          et_kernel_tensor_view_v1 *out) {
  const size_t stride = sizeof(et_kernel_tensor_view_v1);
  const et_kernel_call_v1 call = {sizeof(et_kernel_call_v1),
                                  cap,
                                  request,
                                  n_in,
                                  stride,
                                  n_in * stride,
                                  in,
                                  n_out,
                                  stride,
                                  n_out * stride,
                                  out};
  et_kernel_error error;
  if (et_kernel_runtime_dispatch(runtime, &call, &error) != 0) {
    fprintf(stderr, "MOD5 dispatch error %s (%u/%u): %s\n", error.operation,
            error.category, error.code, error.message);
    exit(EXIT_FAILURE);
  }
}

/* Dispatch MOD5 RMSNorm on exact shape [1, 8, 16]. */
static void mod5_rmsnorm_rows(const et_kernel_runtime *runtime,
                              float x[MAX_SEQ][WIDTH],
                              const float gamma[WIDTH],
                              float y[MAX_SEQ][WIDTH]) {
  static const uint64_t ntd[3] = {1u, MAX_SEQ, WIDTH};
  static const uint64_t gshape[1] = {WIDTH};
  float eps = RMS_EPS;
  float gamma_buf[WIDTH];
  memcpy(gamma_buf, gamma, sizeof(gamma_buf));
  const et_kernel_request_v1 req = {sizeof(req), "rmsnorm.forward", "f32",
                                    "cpu",       3u,                ntd,
                                    1u,          {0}};
  const et_kernel_tensor_view_v1 in[3] = {
      make_view(x, "f32", 3u, ntd), make_view(gamma_buf, "f32", 1u, gshape),
      make_view(&eps, "f32", 0u, NULL)};
  et_kernel_tensor_view_v1 out[1] = {make_view(y, "f32", 3u, ntd)};
  dispatch_mod5(runtime, "kernel.rmsnorm", &req, 3u, in, 1u, out);
}

static void mod5_rmsnorm_single(const et_kernel_runtime *runtime,
                                const float x[WIDTH], const float gamma[WIDTH],
                                float y[WIDTH]) {
  float x_rows[MAX_SEQ][WIDTH] = {{0}};
  float y_rows[MAX_SEQ][WIDTH] = {{0}};
  memcpy(x_rows[0], x, WIDTH * sizeof(float));
  mod5_rmsnorm_rows(runtime, x_rows, gamma, y_rows);
  memcpy(y, y_rows[0], WIDTH * sizeof(float));
}

/* Dispatch MOD5 SwiGLU on exact shape [1, 8, 32]. */
static void mod5_swiglu_rows(const et_kernel_runtime *runtime,
                             float gate[MAX_SEQ][FFN_WIDTH],
                             float up[MAX_SEQ][FFN_WIDTH],
                             float y[MAX_SEQ][FFN_WIDTH]) {
  static const uint64_t ntd[3] = {1u, MAX_SEQ, FFN_WIDTH};
  const et_kernel_request_v1 req = {sizeof(req), "swiglu.forward", "f32",
                                    "cpu",       3u,               ntd,
                                    1u,          {0}};
  const et_kernel_tensor_view_v1 in[2] = {make_view(gate, "f32", 3u, ntd),
                                          make_view(up, "f32", 3u, ntd)};
  et_kernel_tensor_view_v1 out[1] = {make_view(y, "f32", 3u, ntd)};
  dispatch_mod5(runtime, "kernel.swiglu", &req, 2u, in, 1u, out);
}

static void mod5_swiglu_single(const et_kernel_runtime *runtime,
                               const float gate[FFN_WIDTH],
                               const float up[FFN_WIDTH],
                               float y[FFN_WIDTH]) {
  float g_rows[MAX_SEQ][FFN_WIDTH] = {{0}};
  float u_rows[MAX_SEQ][FFN_WIDTH] = {{0}};
  float y_rows[MAX_SEQ][FFN_WIDTH] = {{0}};
  memcpy(g_rows[0], gate, FFN_WIDTH * sizeof(float));
  memcpy(u_rows[0], up, FFN_WIDTH * sizeof(float));
  mod5_swiglu_rows(runtime, g_rows, u_rows, y_rows);
  memcpy(y, y_rows[0], FFN_WIDTH * sizeof(float));
}

/* Dispatch MOD5 causal GQA variant-attention on exact shape [1, 4, 2, 8, 8, 4]. */
static void mod5_dense_gqa_attention(const et_kernel_runtime *runtime,
                                     const float q_tok[MAX_SEQ][WIDTH],
                                     const float k_tok[MAX_SEQ][KV_WIDTH],
                                     const float v_tok[MAX_SEQ][KV_WIDTH],
                                     float out_tok[MAX_SEQ][WIDTH]) {
  static const uint64_t shape[6] = {1u, Q_HEADS, KV_HEADS,
                                    MAX_SEQ, MAX_SEQ, HEAD_DIM};
  static const uint64_t q_shape[4] = {1u, Q_HEADS, MAX_SEQ, HEAD_DIM};
  static const uint64_t kv_shape[4] = {1u, KV_HEADS, MAX_SEQ, HEAD_DIM};
  static const uint64_t pos_shape[2] = {1u, MAX_SEQ};
  static const uint64_t mask_shape[3] = {1u, MAX_SEQ, MAX_SEQ};
  static const uint64_t slope_shape[1] = {Q_HEADS};

  float q[Q_HEADS * MAX_SEQ * HEAD_DIM];
  float k[KV_HEADS * MAX_SEQ * HEAD_DIM];
  float v[KV_HEADS * MAX_SEQ * HEAD_DIM];
  float y[Q_HEADS * MAX_SEQ * HEAD_DIM];
  int64_t qpos[MAX_SEQ];
  int64_t kpos[MAX_SEQ];
  uint8_t keep[MAX_SEQ * MAX_SEQ];
  float slopes[Q_HEADS] = {0.0f, 0.0f, 0.0f, 0.0f};
  int64_t window = MAX_SEQ;

  for (size_t t = 0; t < MAX_SEQ; ++t) {
    qpos[t] = (int64_t)t;
    kpos[t] = (int64_t)t;
    for (size_t kt = 0; kt < MAX_SEQ; ++kt)
      keep[t * MAX_SEQ + kt] = (uint8_t)(kt <= t);
    for (size_t h = 0; h < Q_HEADS; ++h)
      for (size_t d = 0; d < HEAD_DIM; ++d)
        q[(h * MAX_SEQ + t) * HEAD_DIM + d] = q_tok[t][h * HEAD_DIM + d];
    for (size_t h = 0; h < KV_HEADS; ++h)
      for (size_t d = 0; d < HEAD_DIM; ++d) {
        k[(h * MAX_SEQ + t) * HEAD_DIM + d] = k_tok[t][h * HEAD_DIM + d];
        v[(h * MAX_SEQ + t) * HEAD_DIM + d] = v_tok[t][h * HEAD_DIM + d];
      }
  }

  const et_kernel_request_v1 req = {sizeof(req),
                                    "variant-attention.forward",
                                    "f32",
                                    "cpu",
                                    6u,
                                    shape,
                                    1u,
                                    {0}};
  const et_kernel_tensor_view_v1 in[8] = {
      make_view(q, "f32", 4u, q_shape),
      make_view(k, "f32", 4u, kv_shape),
      make_view(v, "f32", 4u, kv_shape),
      make_view(qpos, "i64", 2u, pos_shape),
      make_view(kpos, "i64", 2u, pos_shape),
      make_view(keep, "bool", 3u, mask_shape),
      make_view(slopes, "f32", 1u, slope_shape),
      make_view(&window, "i64", 0u, NULL)};
  et_kernel_tensor_view_v1 out[1] = {make_view(y, "f32", 4u, q_shape)};
  dispatch_mod5(runtime, "kernel.variant-attention", &req, 8u, in, 1u, out);

  for (size_t t = 0; t < MAX_SEQ; ++t)
    for (size_t h = 0; h < Q_HEADS; ++h)
      for (size_t d = 0; d < HEAD_DIM; ++d)
        out_tok[t][h * HEAD_DIM + d] = y[(h * MAX_SEQ + t) * HEAD_DIM + d];
}

static void matvec(const float *x, size_t in_dim, const float *w,
                   size_t out_dim, const float *bias_or_null, float *y) {
  for (size_t o = 0; o < out_dim; ++o) {
    float acc = bias_or_null != NULL ? bias_or_null[o] : 0.0f;
    const float *row = w + o * in_dim;
    for (size_t i = 0; i < in_dim; ++i)
      acc += x[i] * row[i];
    y[o] = acc;
  }
}

static uint64_t splitmix64_next(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27u)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31u);
}

static float rand_weight(uint64_t *state, float scale) {
  const uint64_t bits = splitmix64_next(state) >> 40u; /* 24-bit integer */
  const float u = ((float)bits / (float)(1u << 23u)) - 1.0f; /* [-1, 1) */
  return u * scale;
}

static void fill_weights(uint64_t *state, float *dst, size_t count,
                         float scale) {
  for (size_t i = 0; i < count; ++i)
    dst[i] = rand_weight(state, scale);
}

static void init_prefix_context(uint64_t model_id,
                                et_paged_kv_prefix_context_v1 *ctx) {
  uint64_t s = model_id ^ UINT64_C(0x53504543354d4f44);
  for (size_t i = 0; i < ET_PAGED_KV_HASH_BYTES; ++i) {
    ctx->model[i] = (uint8_t)(splitmix64_next(&s) & 0xffu);
    ctx->tokenizer[i] = (uint8_t)((0xA0u + i) & 0xffu);
    ctx->producer_config[i] = (uint8_t)((0x50u + i * 3u) & 0xffu);
  }
}

static void init_model(mod5_gqa_model *m, uint64_t seed) {
  memset(m, 0, sizeof(*m));
  m->id = seed;
  uint64_t s = seed;
  fill_weights(&s, &m->tok_emb[0][0], VOCAB * WIDTH, 0.50f);
  fill_weights(&s, &m->pos_emb[0][0], MAX_SEQ * WIDTH, 0.30f);
  for (size_t d = 0; d < WIDTH; ++d) {
    m->gamma1[d] = 1.0f + rand_weight(&s, 0.15f);
    m->gamma2[d] = 1.0f + rand_weight(&s, 0.15f);
    m->gamma_final[d] = 1.0f + rand_weight(&s, 0.15f);
  }
  fill_weights(&s, &m->w_q[0][0], WIDTH * WIDTH, 0.35f);
  fill_weights(&s, &m->w_k[0][0], KV_WIDTH * WIDTH, 0.35f);
  fill_weights(&s, &m->w_v[0][0], KV_WIDTH * WIDTH, 0.35f);
  fill_weights(&s, &m->w_o[0][0], WIDTH * WIDTH, 0.35f);
  fill_weights(&s, &m->w_gate[0][0], FFN_WIDTH * WIDTH, 0.30f);
  fill_weights(&s, &m->w_up[0][0], FFN_WIDTH * WIDTH, 0.30f);
  fill_weights(&s, &m->w_down[0][0], WIDTH * FFN_WIDTH, 0.30f);
  fill_weights(&s, &m->w_lm[0][0], VOCAB * WIDTH, 0.55f);
  fill_weights(&s, &m->b_lm[0], VOCAB, 0.25f);
  init_prefix_context(seed, &m->prefix_ctx);
}

static void init_perturbed_model(mod5_gqa_model *dst,
                                 const mod5_gqa_model *base,
                                 uint64_t perturb_seed, float amplitude) {
  *dst = *base;
  dst->id = perturb_seed;
  uint64_t s = perturb_seed;
  for (size_t i = 0; i < KV_WIDTH * WIDTH; ++i) {
    (&dst->w_k[0][0])[i] += rand_weight(&s, amplitude);
    (&dst->w_v[0][0])[i] += rand_weight(&s, amplitude);
  }
  for (size_t i = 0; i < VOCAB * WIDTH; ++i)
    (&dst->w_lm[0][0])[i] += rand_weight(&s, amplitude);
  for (size_t i = 0; i < VOCAB; ++i)
    dst->b_lm[i] += rand_weight(&s, amplitude);
  init_prefix_context(perturb_seed, &dst->prefix_ctx);
}

static uint32_t greedy_argmax(const float logits[VOCAB]) {
  uint32_t best = 0u;
  for (uint32_t i = 0u; i < VOCAB; ++i) {
    CHECK(isfinite(logits[i]));
    if (logits[i] > logits[best])
      best = i;
  }
  return best;
}

static void model_compute_qkv(const et_kernel_runtime *runtime,
                              const mod5_gqa_model *m, uint32_t token_id,
                              uint32_t pos, token_qkv *out) {
  CHECK(token_id < VOCAB && pos < MAX_SEQ);
  float norm1[WIDTH];
  for (size_t d = 0; d < WIDTH; ++d)
    out->x[d] = m->tok_emb[token_id][d] + m->pos_emb[pos][d];
  mod5_rmsnorm_single(runtime, out->x, m->gamma1, norm1);
  matvec(norm1, WIDTH, &m->w_q[0][0], WIDTH, NULL, out->q);
  matvec(norm1, WIDTH, &m->w_k[0][0], KV_WIDTH, NULL, out->k);
  matvec(norm1, WIDTH, &m->w_v[0][0], KV_WIDTH, NULL, out->v);
}

static void model_finish_paged_token(const et_kernel_runtime *runtime,
                                     const mod5_gqa_model *m,
                                     const et_paged_kv_pool *pool,
                                     uint32_t seq_id, const token_qkv *qkv,
                                     float out_attn[WIDTH],
                                     float out_logits[VOCAB]) {
  float attn[WIDTH];
  float projected[WIDTH];
  float residual[WIDTH];
  float norm2[WIDTH];
  float gate[FFN_WIDTH];
  float up[FFN_WIDTH];
  float hidden[FFN_WIDTH];
  float ffn[WIDTH];
  float block_out[WIDTH];
  float norm_final[WIDTH];

  CHECK(et_paged_kv_decode_attention_v1(pool, seq_id, 0u, Q_HEADS, ATTN_SCALE,
                                        qkv->q, attn) == ET_PAGED_KV_OK);
  if (out_attn != NULL)
    memcpy(out_attn, attn, sizeof(attn));
  matvec(attn, WIDTH, &m->w_o[0][0], WIDTH, NULL, projected);
  for (size_t d = 0; d < WIDTH; ++d)
    residual[d] = qkv->x[d] + projected[d];
  mod5_rmsnorm_single(runtime, residual, m->gamma2, norm2);
  matvec(norm2, WIDTH, &m->w_gate[0][0], FFN_WIDTH, NULL, gate);
  matvec(norm2, WIDTH, &m->w_up[0][0], FFN_WIDTH, NULL, up);
  mod5_swiglu_single(runtime, gate, up, hidden);
  matvec(hidden, FFN_WIDTH, &m->w_down[0][0], WIDTH, NULL, ffn);
  for (size_t d = 0; d < WIDTH; ++d)
    block_out[d] = residual[d] + ffn[d];
  mod5_rmsnorm_single(runtime, block_out, m->gamma_final, norm_final);
  matvec(norm_final, WIDTH, &m->w_lm[0][0], VOCAB, m->b_lm, out_logits);
  for (size_t v = 0; v < VOCAB; ++v)
    CHECK(isfinite(out_logits[v]));
}

static void model_paged_step_append(const et_kernel_runtime *runtime,
                                    const mod5_gqa_model *m,
                                    et_paged_kv_pool *pool, uint32_t seq_id,
                                    uint32_t token_id, uint32_t pos,
                                    token_qkv *out_qkv_or_null,
                                    float out_attn_or_null[WIDTH],
                                    float out_logits[VOCAB]) {
  token_qkv qkv;
  model_compute_qkv(runtime, m, token_id, pos, &qkv);
  CHECK(et_paged_kv_append_token(pool, seq_id, qkv.k, qkv.v) == ET_PAGED_KV_OK);
  model_finish_paged_token(runtime, m, pool, seq_id, &qkv, out_attn_or_null,
                           out_logits);
  if (out_qkv_or_null != NULL)
    *out_qkv_or_null = qkv;
}

/* Independent dense full-prefix MOD5 GQA replay using kernel.variant-attention. */
static void model_dense_full_prefix_replay(const et_kernel_runtime *runtime,
                                           const mod5_gqa_model *m,
                                           const uint32_t *tokens,
                                           uint32_t seq_len,
                                           dense_replay *out) {
  CHECK(seq_len >= 1u && seq_len <= MAX_SEQ);
  memset(out, 0, sizeof(*out));
  out->seq_len = seq_len;

  float x[MAX_SEQ][WIDTH] = {{0}};
  float norm1[MAX_SEQ][WIDTH] = {{0}};
  float q[MAX_SEQ][WIDTH] = {{0}};
  float projected[MAX_SEQ][WIDTH] = {{0}};
  float residual[MAX_SEQ][WIDTH] = {{0}};
  float norm2[MAX_SEQ][WIDTH] = {{0}};
  float gate[MAX_SEQ][FFN_WIDTH] = {{0}};
  float up[MAX_SEQ][FFN_WIDTH] = {{0}};
  float hidden[MAX_SEQ][FFN_WIDTH] = {{0}};
  float ffn[MAX_SEQ][WIDTH] = {{0}};
  float block_out[MAX_SEQ][WIDTH] = {{0}};
  float norm_final[MAX_SEQ][WIDTH] = {{0}};

  for (uint32_t t = 0; t < seq_len; ++t) {
    CHECK(tokens[t] < VOCAB);
    for (size_t d = 0; d < WIDTH; ++d)
      x[t][d] = m->tok_emb[tokens[t]][d] + m->pos_emb[t][d];
  }
  mod5_rmsnorm_rows(runtime, x, m->gamma1, norm1);
  for (uint32_t t = 0; t < seq_len; ++t) {
    matvec(norm1[t], WIDTH, &m->w_q[0][0], WIDTH, NULL, q[t]);
    matvec(norm1[t], WIDTH, &m->w_k[0][0], KV_WIDTH, NULL, out->k[t]);
    matvec(norm1[t], WIDTH, &m->w_v[0][0], KV_WIDTH, NULL, out->v[t]);
  }
  mod5_dense_gqa_attention(runtime, q, out->k, out->v, out->attn);
  for (uint32_t t = 0; t < seq_len; ++t) {
    matvec(out->attn[t], WIDTH, &m->w_o[0][0], WIDTH, NULL, projected[t]);
    for (size_t d = 0; d < WIDTH; ++d)
      residual[t][d] = x[t][d] + projected[t][d];
  }
  mod5_rmsnorm_rows(runtime, residual, m->gamma2, norm2);
  for (uint32_t t = 0; t < seq_len; ++t) {
    matvec(norm2[t], WIDTH, &m->w_gate[0][0], FFN_WIDTH, NULL, gate[t]);
    matvec(norm2[t], WIDTH, &m->w_up[0][0], FFN_WIDTH, NULL, up[t]);
  }
  mod5_swiglu_rows(runtime, gate, up, hidden);
  for (uint32_t t = 0; t < seq_len; ++t) {
    matvec(hidden[t], FFN_WIDTH, &m->w_down[0][0], WIDTH, NULL, ffn[t]);
    for (size_t d = 0; d < WIDTH; ++d)
      block_out[t][d] = residual[t][d] + ffn[t][d];
  }
  mod5_rmsnorm_rows(runtime, block_out, m->gamma_final, norm_final);
  for (uint32_t t = 0; t < seq_len; ++t) {
    matvec(norm_final[t], WIDTH, &m->w_lm[0][0], VOCAB, m->b_lm,
           out->logits[t]);
    for (size_t v = 0; v < VOCAB; ++v)
      CHECK(isfinite(out->logits[t][v]));
  }
}

static et_paged_kv_pool *create_model_pool(const mod5_gqa_model *m) {
  const et_paged_kv_config cfg = {
      .num_blocks = POOL_BLOCKS,
      .num_layers = NUM_LAYERS,
      .num_kv_heads = KV_HEADS,
      .block_size = BLOCK_SIZE,
      .head_dim = HEAD_DIM,
      .max_seqs = POOL_MAX_SEQS,
      .max_blocks_per_seq = MAX_BLOCKS_PER_SEQ,
      .reserved = 0u,
  };
  et_paged_kv_pool *pool = NULL;
  CHECK(et_paged_kv_create_with_prefix_context_v1(&cfg, &m->prefix_ctx, NULL,
                                                  0u, &pool) == ET_PAGED_KV_OK);
  return pool;
}

static void capture_pool_snapshot(const et_paged_kv_pool *pool, uint32_t seq_id,
                                  pool_snapshot *snap) {
  memset(snap, 0, sizeof(*snap));
  CHECK(et_paged_kv_stats_get(pool, &snap->stats) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_len(pool, seq_id, &snap->seq_len) == ET_PAGED_KV_OK);
  CHECK(snap->seq_len <= MAX_SEQ);
  CHECK(et_paged_kv_seq_block_table(pool, seq_id, snap->block_table,
                                    MAX_BLOCKS_PER_SEQ,
                                    &snap->num_blocks) == ET_PAGED_KV_OK);
  for (uint32_t b = 0; b < POOL_BLOCKS; ++b)
    CHECK(et_paged_kv_block_refcount(pool, b, &snap->refcounts[b]) ==
          ET_PAGED_KV_OK);
  for (uint32_t pos = 0; pos < snap->seq_len; ++pos) {
    for (uint32_t h = 0; h < KV_HEADS; ++h) {
      CHECK(et_paged_kv_read_token(pool, seq_id, pos, 0u, h,
                                   &snap->k[pos][h * HEAD_DIM],
                                   &snap->v[pos][h * HEAD_DIM]) ==
            ET_PAGED_KV_OK);
    }
  }
}

static void verify_pool_kv_against_dense(const et_paged_kv_pool *pool,
                                         uint32_t seq_id,
                                         const dense_replay *dense,
                                         scenario_metrics *metrics) {
  uint32_t len = 0u;
  CHECK(et_paged_kv_seq_len(pool, seq_id, &len) == ET_PAGED_KV_OK);
  CHECK(len == dense->seq_len);
  for (uint32_t pos = 0; pos < len; ++pos) {
    for (uint32_t h = 0; h < KV_HEADS; ++h) {
      float k_read[HEAD_DIM];
      float v_read[HEAD_DIM];
      CHECK(et_paged_kv_read_token(pool, seq_id, pos, 0u, h, k_read, v_read) ==
            ET_PAGED_KV_OK);
      CHECK(memcmp(k_read, &dense->k[pos][h * HEAD_DIM], sizeof(k_read)) == 0);
      CHECK(memcmp(v_read, &dense->v[pos][h * HEAD_DIM], sizeof(v_read)) == 0);
    }
    ++metrics->kv_tokens_checked;
  }
}

static void verify_row_parity(const float paged_attn[WIDTH],
                              const float dense_attn[WIDTH],
                              const float paged_logits[VOCAB],
                              const float dense_logits[VOCAB],
                              scenario_metrics *metrics) {
  if (paged_attn != NULL && dense_attn != NULL) {
    for (size_t d = 0; d < WIDTH; ++d) {
      CHECK(isfinite(paged_attn[d]) && isfinite(dense_attn[d]));
      const float err = fabsf(paged_attn[d] - dense_attn[d]);
      CHECK(err <= ATTN_PARITY_BOUND);
      if (err > metrics->max_attn_err)
        metrics->max_attn_err = err;
    }
  }
  for (size_t v = 0; v < VOCAB; ++v) {
    CHECK(isfinite(paged_logits[v]) && isfinite(dense_logits[v]));
    const float err = fabsf(paged_logits[v] - dense_logits[v]);
    CHECK(err <= LOGIT_PARITY_BOUND);
    if (err > metrics->max_logit_err)
      metrics->max_logit_err = err;
  }
  CHECK(greedy_argmax(paged_logits) == greedy_argmax(dense_logits));
  ++metrics->verified_rows;
}

static void verify_emitted_tokens_against_dense(const uint32_t *seq_tokens,
                                                uint32_t prompt_len,
                                                const dense_replay *dense) {
  CHECK(prompt_len >= 1u && prompt_len < dense->seq_len);
  for (uint32_t pos = prompt_len; pos < dense->seq_len; ++pos)
    CHECK(seq_tokens[pos] == greedy_argmax(dense->logits[pos - 1u]));
}

static void verify_pool_teardown(et_paged_kv_pool *pool) {
  et_paged_kv_stats stats;
  CHECK(et_paged_kv_stats_get(pool, &stats) == ET_PAGED_KV_OK);
  CHECK(stats.active_seqs == 0u);
  CHECK(stats.used_blocks == 0u);
  CHECK(stats.free_blocks == POOL_BLOCKS);
  CHECK(stats.shared_blocks == 0u);
  CHECK(stats.prefix_cached_blocks == 0u);
  for (uint32_t b = 0; b < POOL_BLOCKS; ++b) {
    uint32_t refs = 999u;
    CHECK(et_paged_kv_block_refcount(pool, b, &refs) == ET_PAGED_KV_OK);
    CHECK(refs == 0u);
  }
}

static int32_t recompute_tail_callback(void *opaque, uint32_t token,
                                       uint32_t position,
                                       et_spec_paged_round_prefix_v1 draft,
                                       et_spec_paged_round_prefix_v1 target,
                                       et_spec_paged_kv_span_v1 *out_draft,
                                       et_spec_paged_kv_span_v1 *out_target) {
  round_callback_ctx *ctx = (round_callback_ctx *)opaque;
  const et_spec_paged_round_prefix_v1 views[MODELS] = {draft, target};
  et_spec_paged_kv_span_v1 *const spans[MODELS] = {out_draft, out_target};

  ++ctx->calls;
  CHECK(position == ctx->expected_position);
  CHECK(position > 0u && position < MAX_SEQ);
  CHECK(token < VOCAB);

  for (size_t i = 0; i < MODELS; ++i) {
    uint32_t len = 0u;
    uint32_t block_table[MAX_BLOCKS_PER_SEQ];
    uint32_t nblocks = 0u;
    CHECK(et_paged_kv_seq_len(views[i].pool, views[i].seq_id, &len) ==
          ET_PAGED_KV_OK);
    CHECK(len == position);
    CHECK(et_paged_kv_seq_block_table(views[i].pool, views[i].seq_id,
                                      block_table, MAX_BLOCKS_PER_SEQ,
                                      &nblocks) == ET_PAGED_KV_OK);
    CHECK(nblocks == (position + BLOCK_SIZE - 1u) / BLOCK_SIZE);

    model_compute_qkv(ctx->runtime, ctx->models[i], token, position,
                      &ctx->tail_qkv[i]);
    *spans[i] = (et_spec_paged_kv_span_v1){
        .keys = ctx->tail_qkv[i].k,
        .values = ctx->tail_qkv[i].v,
        .element_count = KV_WIDTH,
    };
  }

  if (ctx->injected_error != 0)
    return ctx->injected_error;
  return 0;
}

typedef struct round_io {
  uint32_t proposals[HORIZON];
  float target_logits[HORIZON + 1][VOCAB];
  float target_cand_attn[HORIZON][WIDTH];
  float draft_cand_k[HORIZON][KV_WIDTH];
  float draft_cand_v[HORIZON][KV_WIDTH];
  float target_cand_k[HORIZON][KV_WIDTH];
  float target_cand_v[HORIZON][KV_WIDTH];
  float draft_next_logits[VOCAB];
  float target_next_logits[VOCAB];
  float target_next_attn[WIDTH];
  float draft_next_attn[WIDTH];
  et_spec_paged_round_result_v1 result;
} round_io;

/* Stage K draft proposals and K+1 target verification logit rows using direct
 * paged GQA attention on forked temporary sequences, then release the staging
 * sequences before invoking et_spec_paged_round_greedy_v1. */
static void stage_speculative_candidates(
    const et_kernel_runtime *runtime, const mod5_gqa_model *draft_model,
    const mod5_gqa_model *target_model, et_paged_kv_pool *draft_pool,
    uint32_t draft_parent, et_paged_kv_pool *target_pool,
    uint32_t target_parent, uint32_t parent_len,
    const float draft_parent_logits[VOCAB],
    const float target_parent_logits[VOCAB], round_io *io) {
  uint32_t draft_stage = UINT32_MAX;
  uint32_t target_stage = UINT32_MAX;
  CHECK(et_paged_kv_seq_fork(draft_pool, draft_parent, &draft_stage) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_fork(target_pool, target_parent, &target_stage) ==
        ET_PAGED_KV_OK);

  float cur_draft_logits[VOCAB];
  memcpy(cur_draft_logits, draft_parent_logits, sizeof(cur_draft_logits));
  memcpy(io->target_logits[0], target_parent_logits, VOCAB * sizeof(float));

  for (uint32_t i = 0; i < HORIZON; ++i) {
    const uint32_t pos = parent_len + i;
    const uint32_t tok = greedy_argmax(cur_draft_logits);
    token_qkv d_qkv;
    token_qkv t_qkv;
    io->proposals[i] = tok;

    model_paged_step_append(runtime, draft_model, draft_pool, draft_stage, tok,
                            pos, &d_qkv, NULL, cur_draft_logits);
    memcpy(io->draft_cand_k[i], d_qkv.k, sizeof(d_qkv.k));
    memcpy(io->draft_cand_v[i], d_qkv.v, sizeof(d_qkv.v));

    model_paged_step_append(runtime, target_model, target_pool, target_stage,
                            tok, pos, &t_qkv, io->target_cand_attn[i],
                            io->target_logits[i + 1]);
    memcpy(io->target_cand_k[i], t_qkv.k, sizeof(t_qkv.k));
    memcpy(io->target_cand_v[i], t_qkv.v, sizeof(t_qkv.v));
  }

  CHECK(et_paged_kv_seq_free(draft_pool, draft_stage) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(target_pool, target_stage) == ET_PAGED_KV_OK);
}

static void execute_live_round(
    const et_kernel_runtime *runtime, const mod5_gqa_model *draft_model,
    const mod5_gqa_model *target_model, et_paged_kv_pool *draft_pool,
    uint32_t draft_parent, et_paged_kv_pool *target_pool,
    uint32_t target_parent, uint32_t parent_len, uint32_t eos_token_id,
    uint32_t expected_accepted, uint32_t expected_emitted,
    uint32_t expected_rejected, uint32_t expected_eos_hit,
    int test_callback_rollback, const float draft_parent_logits[VOCAB],
    const float target_parent_logits[VOCAB], round_io *io) {
  memset(io, 0, sizeof(*io));
  stage_speculative_candidates(runtime, draft_model, target_model, draft_pool,
                               draft_parent, target_pool, target_parent,
                               parent_len, draft_parent_logits,
                               target_parent_logits, io);

  round_callback_ctx cb = {
      .runtime = runtime,
      .models = {draft_model, target_model},
      .expected_position = parent_len + expected_accepted,
      .injected_error = 0,
      .calls = 0u,
  };

  const et_spec_paged_round_request_v1 req = {
      .draft = {draft_pool, draft_parent,
                {&io->draft_cand_k[0][0], &io->draft_cand_v[0][0],
                 HORIZON * KV_WIDTH}},
      .target = {target_pool, target_parent,
                 {&io->target_cand_k[0][0], &io->target_cand_v[0][0],
                  HORIZON * KV_WIDTH}},
      .draft_tokens = io->proposals,
      .target_logits = &io->target_logits[0][0],
      .target_logit_count = (HORIZON + 1u) * VOCAB,
      .horizon = HORIZON,
      .vocab_size = VOCAB,
      .eos_token_id = eos_token_id,
      .recompute = recompute_tail_callback,
      .context = &cb,
  };

  if (test_callback_rollback) {
    pool_snapshot before_draft;
    pool_snapshot before_target;
    pool_snapshot after_draft;
    pool_snapshot after_target;
    unsigned char sentinel[sizeof(io->result)];
    memset(sentinel, 0xA5, sizeof(sentinel));
    memcpy(&io->result, sentinel, sizeof(io->result));

    capture_pool_snapshot(draft_pool, draft_parent, &before_draft);
    capture_pool_snapshot(target_pool, target_parent, &before_target);

    cb.injected_error = INJECTED_ERROR;
    const et_spec_paged_round_status_v1 fail_status =
        et_spec_paged_round_greedy_v1(&req, &io->result);
    CHECK(fail_status.kind == ET_SPEC_PAGED_ROUND_ERR_RECOMPUTE);
    CHECK(fail_status.code == INJECTED_ERROR);
    CHECK(cb.calls == 1u);
    CHECK(memcmp(&io->result, sentinel, sizeof(io->result)) == 0);

    capture_pool_snapshot(draft_pool, draft_parent, &after_draft);
    capture_pool_snapshot(target_pool, target_parent, &after_target);

    /* Parent block tables, physical refcounts, active seqs, used/free blocks,
     * and cached KV vectors must be byte-identical after rollback. */
    CHECK(after_draft.seq_len == before_draft.seq_len);
    CHECK(after_draft.num_blocks == before_draft.num_blocks);
    CHECK(memcmp(after_draft.block_table, before_draft.block_table,
                 sizeof(after_draft.block_table)) == 0);
    CHECK(memcmp(after_draft.refcounts, before_draft.refcounts,
                 sizeof(after_draft.refcounts)) == 0);
    CHECK(memcmp(after_draft.k, before_draft.k, sizeof(after_draft.k)) == 0);
    CHECK(memcmp(after_draft.v, before_draft.v, sizeof(after_draft.v)) == 0);
    CHECK(after_draft.stats.active_seqs == before_draft.stats.active_seqs);
    CHECK(after_draft.stats.used_blocks == before_draft.stats.used_blocks);
    CHECK(after_draft.stats.free_blocks == before_draft.stats.free_blocks);
    CHECK(after_draft.stats.shared_blocks == before_draft.stats.shared_blocks);
    CHECK(after_draft.stats.prefix_cached_blocks ==
          before_draft.stats.prefix_cached_blocks);

    CHECK(after_target.seq_len == before_target.seq_len);
    CHECK(after_target.num_blocks == before_target.num_blocks);
    CHECK(memcmp(after_target.block_table, before_target.block_table,
                 sizeof(after_target.block_table)) == 0);
    CHECK(memcmp(after_target.refcounts, before_target.refcounts,
                 sizeof(after_target.refcounts)) == 0);
    CHECK(memcmp(after_target.k, before_target.k, sizeof(after_target.k)) == 0);
    CHECK(memcmp(after_target.v, before_target.v, sizeof(after_target.v)) == 0);
    CHECK(after_target.stats.active_seqs == before_target.stats.active_seqs);
    CHECK(after_target.stats.used_blocks == before_target.stats.used_blocks);
    CHECK(after_target.stats.free_blocks == before_target.stats.free_blocks);
    CHECK(after_target.stats.shared_blocks ==
          before_target.stats.shared_blocks);
    CHECK(after_target.stats.prefix_cached_blocks ==
          before_target.stats.prefix_cached_blocks);

    cb.injected_error = 0;
  }

  const et_spec_paged_round_status_v1 ok_status =
      et_spec_paged_round_greedy_v1(&req, &io->result);
  CHECK(ok_status.kind == ET_SPEC_PAGED_ROUND_OK && ok_status.code == 0);
  CHECK(io->result.verification.accepted_count == expected_accepted);
  CHECK(io->result.verification.emitted_count == expected_emitted);
  CHECK(io->result.verification.rejected == expected_rejected);
  CHECK(io->result.verification.eos_hit == expected_eos_hit);
  CHECK(io->result.verification.rng_draws == 0u);
  CHECK(io->result.verification.next_rng.seed == 0u &&
        io->result.verification.next_rng.counter == 0u);
  CHECK(cb.calls == (uint32_t)(test_callback_rollback ? 2u : 1u));

  /* Complete the appended correction/bonus token via direct paged causal GQA
   * attention on the newly returned child sequences. */
  model_finish_paged_token(runtime, draft_model, draft_pool,
                           io->result.draft_seq_id, &cb.tail_qkv[DRAFT],
                           io->draft_next_attn, io->draft_next_logits);
  model_finish_paged_token(runtime, target_model, target_pool,
                           io->result.target_seq_id, &cb.tail_qkv[TARGET],
                           io->target_next_attn, io->target_next_logits);
}

/* Verify that GQA query heads within each KV group produce distinct outputs
 * on multi-token attention, proving non-degenerate 4Q / 2KV GQA behavior. */
static void verify_gqa_head_distinctness(const dense_replay *replay) {
  CHECK(replay->seq_len >= 2u);
  for (size_t kvh = 0; kvh < KV_HEADS; ++kvh) {
    int distinct = 0;
    for (uint32_t t = 1u; t < replay->seq_len; ++t) {
      const float *h0 = &replay->attn[t][(kvh * GQA_GROUP + 0u) * HEAD_DIM];
      const float *h1 = &replay->attn[t][(kvh * GQA_GROUP + 1u) * HEAD_DIM];
      for (size_t d = 0; d < HEAD_DIM; ++d)
        if (fabsf(h0[d] - h1[d]) > 1.0e-5f)
          distinct = 1;
    }
    CHECK(distinct);
  }
}

/* Verify prefix-context isolation: own-context registration succeeds while
 * opposite-model context fails closed with ET_PAGED_KV_ERR_CONTEXT. */
static void verify_prefix_context_isolation(et_paged_kv_pool *target_pool,
                                            uint32_t target_seq,
                                            const mod5_gqa_model *target_model,
                                            const mod5_gqa_model *draft_model,
                                            const uint32_t block0_tokens[2]) {
  et_paged_kv_prefix_key_v1 target_key;
  et_paged_kv_prefix_key_v1 draft_key;
  CHECK(et_paged_kv_hash_token_block_with_context_v1(
            &target_model->prefix_ctx, NULL, block0_tokens, BLOCK_SIZE,
            &target_key) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_hash_token_block_with_context_v1(
            &draft_model->prefix_ctx, NULL, block0_tokens, BLOCK_SIZE,
            &draft_key) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_prefix_cache_register_with_context_v1(
            target_pool, target_seq, 0u, &target_key) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_prefix_cache_register_with_context_v1(
            target_pool, target_seq, 0u, &draft_key) == ET_PAGED_KV_ERR_CONTEXT);
}

/* Scenario 1: Full acceptance + bonus across two rounds (len 1 -> 4 -> 7). */
static void run_scenario_full_accept_bonus(const et_kernel_runtime *runtime,
                                           const mod5_gqa_model *target_model,
                                           const mod5_gqa_model *draft_model,
                                           uint32_t prompt_tok,
                                           scenario_metrics *metrics) {
  et_paged_kv_pool *draft_pool = create_model_pool(draft_model);
  et_paged_kv_pool *target_pool = create_model_pool(target_model);

  uint32_t draft_seq0 = UINT32_MAX;
  uint32_t target_seq0 = UINT32_MAX;
  CHECK(et_paged_kv_seq_alloc(draft_pool, &draft_seq0) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_alloc(target_pool, &target_seq0) == ET_PAGED_KV_OK);

  uint32_t seq_tokens[MAX_SEQ] = {0};
  seq_tokens[0] = prompt_tok;

  float draft_logits0[VOCAB];
  float target_logits0[VOCAB];
  float target_attn0[WIDTH];
  model_paged_step_append(runtime, draft_model, draft_pool, draft_seq0,
                          prompt_tok, 0u, NULL, NULL, draft_logits0);
  model_paged_step_append(runtime, target_model, target_pool, target_seq0,
                          prompt_tok, 0u, NULL, target_attn0, target_logits0);

  pool_snapshot parent0_draft_snap;
  pool_snapshot parent0_target_snap;
  capture_pool_snapshot(draft_pool, draft_seq0, &parent0_draft_snap);
  capture_pool_snapshot(target_pool, target_seq0, &parent0_target_snap);

  /* Round 1: len 1 -> 4 (proposed=2, accepted=2, emitted=3). */
  round_io r1;
  execute_live_round(runtime, draft_model, target_model, draft_pool, draft_seq0,
                     target_pool, target_seq0, 1u, ET_SPEC_NO_EOS, 2u, 3u, 0u,
                     0u, 0, draft_logits0, target_logits0, &r1);
  for (uint32_t i = 0; i < 3u; ++i)
    seq_tokens[1u + i] = r1.result.tokens[i];
  CHECK(r1.result.tokens[0] == r1.proposals[0]);
  CHECK(r1.result.tokens[1] == r1.proposals[1]);

  /* Verify prefix-context isolation on full block 0 after Round 1 (len=4). */
  verify_prefix_context_isolation(target_pool, r1.result.target_seq_id,
                                  target_model, draft_model, seq_tokens);

  /* Round 1 parent at len=1 must still have untouched block/KV via CoW. */
  pool_snapshot parent0_target_after;
  capture_pool_snapshot(target_pool, target_seq0, &parent0_target_after);
  CHECK(memcmp(parent0_target_after.k[0], parent0_target_snap.k[0],
               KV_WIDTH * sizeof(float)) == 0);
  CHECK(memcmp(parent0_target_after.v[0], parent0_target_snap.v[0],
               KV_WIDTH * sizeof(float)) == 0);
  CHECK(parent0_target_after.block_table[0] ==
        parent0_target_snap.block_table[0]);

  /* Free prompt-only seq0 before Round 2 so Round 2 measures exact sharing
   * between Round 1 (len=4, 2 full pages) and Round 2 (len=7, 4 pages). */
  CHECK(et_paged_kv_seq_free(draft_pool, draft_seq0) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(target_pool, target_seq0) == ET_PAGED_KV_OK);

  et_paged_kv_stats r1_target_stats;
  CHECK(et_paged_kv_stats_get(target_pool, &r1_target_stats) == ET_PAGED_KV_OK);
  const uint64_t cow_before_r2 = r1_target_stats.cow_copies;

  /* Round 2: len 4 -> 7 (proposed=2, accepted=2, emitted=3). */
  round_io r2;
  execute_live_round(runtime, draft_model, target_model, draft_pool,
                     r1.result.draft_seq_id, target_pool,
                     r1.result.target_seq_id, 4u, ET_SPEC_NO_EOS, 2u, 3u, 0u,
                     0u, 0, r1.draft_next_logits, r1.target_next_logits, &r2);
  for (uint32_t i = 0; i < 3u; ++i)
    seq_tokens[4u + i] = r2.result.tokens[i];
  CHECK(r2.result.tokens[0] == r2.proposals[0]);
  CHECK(r2.result.tokens[1] == r2.proposals[1]);

  /* Because Round 1 ended on an exact page boundary (len=4 -> 2 full pages),
   * Round 2 must share both full pages with Round 1 with ZERO CoW copies! */
  et_paged_kv_stats r2_target_stats;
  CHECK(et_paged_kv_stats_get(target_pool, &r2_target_stats) == ET_PAGED_KV_OK);
  CHECK(r2_target_stats.active_seqs == 2u);
  CHECK(r2_target_stats.shared_blocks == 2u);
  CHECK(r2_target_stats.used_blocks == 4u);
  CHECK(r2_target_stats.cow_copies == cow_before_r2);

  /* Independent dense full-prefix MOD5 GQA replay parity for all 7 tokens. */
  dense_replay target_dense;
  dense_replay draft_dense;
  model_dense_full_prefix_replay(runtime, target_model, seq_tokens, 7u,
                                 &target_dense);
  model_dense_full_prefix_replay(runtime, draft_model, seq_tokens, 7u,
                                 &draft_dense);
  verify_gqa_head_distinctness(&target_dense);
  verify_emitted_tokens_against_dense(seq_tokens, 1u, &target_dense);

  /* Confirm draft and target are genuinely distinct models (different K/V). */
  CHECK(memcmp(target_dense.k[0], draft_dense.k[0], KV_WIDTH * sizeof(float)) !=
        0);

  verify_pool_kv_against_dense(target_pool, r2.result.target_seq_id,
                               &target_dense, metrics);
  verify_pool_kv_against_dense(draft_pool, r2.result.draft_seq_id, &draft_dense,
                               metrics);

  /* Check every target logit & attention row across prompt + Round 1 + Round 2. */
  verify_row_parity(target_attn0, target_dense.attn[0], target_logits0,
                    target_dense.logits[0], metrics);
  verify_row_parity(r1.target_cand_attn[0], target_dense.attn[1],
                    r1.target_logits[1], target_dense.logits[1], metrics);
  verify_row_parity(r1.target_cand_attn[1], target_dense.attn[2],
                    r1.target_logits[2], target_dense.logits[2], metrics);
  verify_row_parity(r1.target_next_attn, target_dense.attn[3],
                    r1.target_next_logits, target_dense.logits[3], metrics);
  verify_row_parity(r2.target_cand_attn[0], target_dense.attn[4],
                    r2.target_logits[1], target_dense.logits[4], metrics);
  verify_row_parity(r2.target_cand_attn[1], target_dense.attn[5],
                    r2.target_logits[2], target_dense.logits[5], metrics);
  verify_row_parity(r2.target_next_attn, target_dense.attn[6],
                    r2.target_next_logits, target_dense.logits[6], metrics);
  /* Also verify draft's post-round continuation logits against dense replay. */
  verify_row_parity(r1.draft_next_attn, draft_dense.attn[3],
                    r1.draft_next_logits, draft_dense.logits[3], metrics);
  verify_row_parity(r2.draft_next_attn, draft_dense.attn[6],
                    r2.draft_next_logits, draft_dense.logits[6], metrics);

  /* Teardown and check zero leaked blocks / refcounts. */
  CHECK(et_paged_kv_seq_free(draft_pool, r2.result.draft_seq_id) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(draft_pool, r1.result.draft_seq_id) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(target_pool, r2.result.target_seq_id) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(target_pool, r1.result.target_seq_id) ==
        ET_PAGED_KV_OK);
  verify_pool_teardown(draft_pool);
  verify_pool_teardown(target_pool);
  et_paged_kv_destroy(draft_pool);
  et_paged_kv_destroy(target_pool);

  printf("SPEC5-MOD5-GQA scenario 1 (full-accept+bonus x2): "
         "r1=(proposed=2,accepted=2,emitted=3) "
         "r2=(proposed=2,accepted=2,emitted=3) final_len=7\n");
}

/* Run Scenario 2 body once (either with callback rollback+retry or as clean
 * uninterrupted control), returning final token sequence, snapshots, and logits. */
typedef struct scenario2_outcome {
  uint32_t seq_tokens[MAX_SEQ];
  uint32_t final_len;
  uint32_t r2_accepted;
  uint32_t r2_emitted;
  float r1_next_target_logits[VOCAB];
  float r2_next_target_logits[VOCAB];
  float final_target_k[MAX_SEQ][KV_WIDTH];
  float final_target_v[MAX_SEQ][KV_WIDTH];
  float final_draft_k[MAX_SEQ][KV_WIDTH];
  float final_draft_v[MAX_SEQ][KV_WIDTH];
} scenario2_outcome;

static void run_scenario_mid_reject_once(
    const et_kernel_runtime *runtime, const mod5_gqa_model *target_model,
    const mod5_gqa_model *draft_model, uint32_t prompt_tok,
    uint32_t expected_r2_accepted, uint32_t expected_r2_emitted,
    uint32_t expected_r2_rejected, int inject_rollback,
    scenario_metrics *metrics, scenario2_outcome *out) {
  memset(out, 0, sizeof(*out));
  et_paged_kv_pool *draft_pool = create_model_pool(draft_model);
  et_paged_kv_pool *target_pool = create_model_pool(target_model);

  uint32_t draft_seq0 = UINT32_MAX;
  uint32_t target_seq0 = UINT32_MAX;
  CHECK(et_paged_kv_seq_alloc(draft_pool, &draft_seq0) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_alloc(target_pool, &target_seq0) == ET_PAGED_KV_OK);

  out->seq_tokens[0] = prompt_tok;
  float draft_logits0[VOCAB];
  float target_logits0[VOCAB];
  float target_attn0[WIDTH];
  model_paged_step_append(runtime, draft_model, draft_pool, draft_seq0,
                          prompt_tok, 0u, NULL, NULL, draft_logits0);
  model_paged_step_append(runtime, target_model, target_pool, target_seq0,
                          prompt_tok, 0u, NULL, target_attn0, target_logits0);

  pool_snapshot parent0_draft_snap;
  pool_snapshot parent0_target_snap;
  capture_pool_snapshot(draft_pool, draft_seq0, &parent0_draft_snap);
  capture_pool_snapshot(target_pool, target_seq0, &parent0_target_snap);

  /* Round 1: K=2, token 0 accepted, token 1 rejected -> truncate to len 2,
   * append correction at pos 2 -> len=3. */
  round_io r1;
  execute_live_round(runtime, draft_model, target_model, draft_pool, draft_seq0,
                     target_pool, target_seq0, 1u, ET_SPEC_NO_EOS, 1u, 2u, 1u,
                     0u, inject_rollback, draft_logits0, target_logits0, &r1);
  CHECK(r1.result.tokens[0] == r1.proposals[0]);
  CHECK(r1.result.tokens[1] != r1.proposals[1]);
  out->seq_tokens[1] = r1.result.tokens[0];
  out->seq_tokens[2] = r1.result.tokens[1];
  memcpy(out->r1_next_target_logits, r1.target_next_logits,
         sizeof(out->r1_next_target_logits));

  /* Round 2: continuation from len=3 (partial page 1 -> CoW on pos 3, new page
   * 2 on pos 4!). */
  round_io r2;
  execute_live_round(runtime, draft_model, target_model, draft_pool,
                     r1.result.draft_seq_id, target_pool,
                     r1.result.target_seq_id, 3u, ET_SPEC_NO_EOS,
                     expected_r2_accepted, expected_r2_emitted,
                     expected_r2_rejected, 0u, 0, r1.draft_next_logits,
                     r1.target_next_logits, &r2);
  for (uint32_t i = 0; i < expected_r2_emitted; ++i)
    out->seq_tokens[3u + i] = r2.result.tokens[i];
  out->final_len = 3u + expected_r2_emitted;
  out->r2_accepted = expected_r2_accepted;
  out->r2_emitted = expected_r2_emitted;
  memcpy(out->r2_next_target_logits, r2.target_next_logits,
         sizeof(out->r2_next_target_logits));

  /* Verify original prompt parent0 survived BOTH rounds untouched via CoW. */
  pool_snapshot parent0_draft_end;
  pool_snapshot parent0_target_end;
  capture_pool_snapshot(draft_pool, draft_seq0, &parent0_draft_end);
  capture_pool_snapshot(target_pool, target_seq0, &parent0_target_end);
  CHECK(parent0_draft_end.seq_len == 1u &&
        parent0_draft_end.block_table[0] == parent0_draft_snap.block_table[0]);
  CHECK(memcmp(parent0_draft_end.k[0], parent0_draft_snap.k[0],
               KV_WIDTH * sizeof(float)) == 0);
  CHECK(memcmp(parent0_draft_end.v[0], parent0_draft_snap.v[0],
               KV_WIDTH * sizeof(float)) == 0);
  CHECK(parent0_target_end.seq_len == 1u &&
        parent0_target_end.block_table[0] ==
            parent0_target_snap.block_table[0]);
  CHECK(memcmp(parent0_target_end.k[0], parent0_target_snap.k[0],
               KV_WIDTH * sizeof(float)) == 0);
  CHECK(memcmp(parent0_target_end.v[0], parent0_target_snap.v[0],
               KV_WIDTH * sizeof(float)) == 0);

  /* Capture final KV vectors for rollback-vs-control bitwise equality check. */
  pool_snapshot final_target_snap;
  pool_snapshot final_draft_snap;
  capture_pool_snapshot(target_pool, r2.result.target_seq_id,
                        &final_target_snap);
  capture_pool_snapshot(draft_pool, r2.result.draft_seq_id, &final_draft_snap);
  memcpy(out->final_target_k, final_target_snap.k, sizeof(out->final_target_k));
  memcpy(out->final_target_v, final_target_snap.v, sizeof(out->final_target_v));
  memcpy(out->final_draft_k, final_draft_snap.k, sizeof(out->final_draft_k));
  memcpy(out->final_draft_v, final_draft_snap.v, sizeof(out->final_draft_v));

  if (metrics != NULL) {
    dense_replay target_dense;
    dense_replay draft_dense;
    model_dense_full_prefix_replay(runtime, target_model, out->seq_tokens,
                                   out->final_len, &target_dense);
    model_dense_full_prefix_replay(runtime, draft_model, out->seq_tokens,
                                   out->final_len, &draft_dense);
    verify_gqa_head_distinctness(&target_dense);
    verify_emitted_tokens_against_dense(out->seq_tokens, 1u, &target_dense);

    verify_pool_kv_against_dense(target_pool, r2.result.target_seq_id,
                                 &target_dense, metrics);
    verify_pool_kv_against_dense(draft_pool, r2.result.draft_seq_id,
                                 &draft_dense, metrics);

    /* Verify every target logit & attention row across prompt + Round 1 + Round 2. */
    verify_row_parity(target_attn0, target_dense.attn[0], target_logits0,
                      target_dense.logits[0], metrics);
    verify_row_parity(r1.target_cand_attn[0], target_dense.attn[1],
                      r1.target_logits[1], target_dense.logits[1], metrics);
    verify_row_parity(r1.target_next_attn, target_dense.attn[2],
                      r1.target_next_logits, target_dense.logits[2], metrics);
    for (uint32_t i = 0; i < expected_r2_accepted; ++i)
      verify_row_parity(r2.target_cand_attn[i], target_dense.attn[3u + i],
                        r2.target_logits[1u + i], target_dense.logits[3u + i],
                        metrics);
    verify_row_parity(r2.target_next_attn, target_dense.attn[out->final_len - 1u],
                      r2.target_next_logits,
                      target_dense.logits[out->final_len - 1u], metrics);
    verify_row_parity(r1.draft_next_attn, draft_dense.attn[2],
                      r1.draft_next_logits, draft_dense.logits[2], metrics);
    verify_row_parity(r2.draft_next_attn, draft_dense.attn[out->final_len - 1u],
                      r2.draft_next_logits,
                      draft_dense.logits[out->final_len - 1u], metrics);
  }

  /* Teardown all 3 live sequences in each pool. */
  CHECK(et_paged_kv_seq_free(draft_pool, r2.result.draft_seq_id) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(draft_pool, r1.result.draft_seq_id) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(draft_pool, draft_seq0) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(target_pool, r2.result.target_seq_id) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(target_pool, r1.result.target_seq_id) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(target_pool, target_seq0) == ET_PAGED_KV_OK);
  verify_pool_teardown(draft_pool);
  verify_pool_teardown(target_pool);
  et_paged_kv_destroy(draft_pool);
  et_paged_kv_destroy(target_pool);
}

static void run_scenario_mid_reject_and_rollback(
    const et_kernel_runtime *runtime, const mod5_gqa_model *target_model,
    const mod5_gqa_model *draft_model, uint32_t prompt_tok,
    uint32_t expected_r2_accepted, uint32_t expected_r2_emitted,
    uint32_t expected_r2_rejected, scenario_metrics *metrics) {
  scenario2_outcome with_rollback;
  scenario2_outcome uninterrupted_control;

  run_scenario_mid_reject_once(runtime, target_model, draft_model, prompt_tok,
                               expected_r2_accepted, expected_r2_emitted,
                               expected_r2_rejected, 1, metrics,
                               &with_rollback);
  run_scenario_mid_reject_once(runtime, target_model, draft_model, prompt_tok,
                               expected_r2_accepted, expected_r2_emitted,
                               expected_r2_rejected, 0, NULL,
                               &uninterrupted_control);

  /* Retry after callback failure must be bitwise identical to uninterrupted
   * control across emitted tokens, continuation logits, and cached K/V. */
  CHECK(memcmp(&with_rollback, &uninterrupted_control, sizeof(with_rollback)) ==
        0);

  printf("SPEC5-MOD5-GQA scenario 2 (mid-reject+truncate+retry+cont): "
         "r1=(proposed=2,accepted=1,emitted=2) "
         "r2=(proposed=2,accepted=%u,emitted=%u) final_len=%u "
         "rollback_retry=PASS\n",
         with_rollback.r2_accepted, with_rollback.r2_emitted,
         with_rollback.final_len);
}

/* Scenario 3: Immediate rejection at token 0 + EOS termination (len 2 -> 3). */
static void run_scenario_immediate_reject_eos(
    const et_kernel_runtime *runtime, const mod5_gqa_model *target_model,
    const mod5_gqa_model *draft_model, const uint32_t prompt[2],
    uint32_t eos_token_id, scenario_metrics *metrics) {
  et_paged_kv_pool *draft_pool = create_model_pool(draft_model);
  et_paged_kv_pool *target_pool = create_model_pool(target_model);

  uint32_t draft_seq0 = UINT32_MAX;
  uint32_t target_seq0 = UINT32_MAX;
  CHECK(et_paged_kv_seq_alloc(draft_pool, &draft_seq0) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_alloc(target_pool, &target_seq0) == ET_PAGED_KV_OK);

  uint32_t seq_tokens[MAX_SEQ] = {0};
  seq_tokens[0] = prompt[0];
  seq_tokens[1] = prompt[1];

  float draft_logits[2][VOCAB];
  float target_logits[2][VOCAB];
  float target_attn[2][WIDTH];
  for (uint32_t t = 0; t < 2u; ++t) {
    model_paged_step_append(runtime, draft_model, draft_pool, draft_seq0,
                            prompt[t], t, NULL, NULL, draft_logits[t]);
    model_paged_step_append(runtime, target_model, target_pool, target_seq0,
                            prompt[t], t, NULL, target_attn[t],
                            target_logits[t]);
  }
  CHECK(greedy_argmax(target_logits[1]) == eos_token_id);
  CHECK(greedy_argmax(draft_logits[1]) != eos_token_id);

  et_paged_kv_stats pre_stats;
  CHECK(et_paged_kv_stats_get(target_pool, &pre_stats) == ET_PAGED_KV_OK);
  const uint64_t cow_before = pre_stats.cow_copies;

  /* Round 1: K=2 candidates staged into page 1 (len 2->4), immediate reject at
   * token 0 truncates child back to len 2 (freeing page 1), recompute appends
   * EOS correction at pos 2 -> len=3, eos_hit=1, no over-emission! */
  round_io r1;
  execute_live_round(runtime, draft_model, target_model, draft_pool, draft_seq0,
                     target_pool, target_seq0, 2u, eos_token_id, 0u, 1u, 1u, 1u,
                     0, draft_logits[1], target_logits[1], &r1);
  CHECK(r1.proposals[0] != eos_token_id);
  CHECK(r1.result.tokens[0] == eos_token_id);
  seq_tokens[2] = r1.result.tokens[0];

  /* Full page 0 (len=2) must stay shared between parent and child with zero
   * CoW copies, and child must occupy exactly 2 blocks (page 0 shared + page 1). */
  et_paged_kv_stats post_stats;
  CHECK(et_paged_kv_stats_get(target_pool, &post_stats) == ET_PAGED_KV_OK);
  CHECK(post_stats.active_seqs == 2u);
  CHECK(post_stats.shared_blocks == 1u);
  CHECK(post_stats.used_blocks == 2u);
  CHECK(post_stats.cow_copies == cow_before);

  uint32_t child_len = 0u;
  CHECK(et_paged_kv_seq_len(target_pool, r1.result.target_seq_id, &child_len) ==
        ET_PAGED_KV_OK);
  CHECK(child_len == 3u);
  CHECK(et_paged_kv_seq_len(draft_pool, r1.result.draft_seq_id, &child_len) ==
        ET_PAGED_KV_OK);
  CHECK(child_len == 3u);

  /* Independent dense full-prefix MOD5 GQA replay parity for all 3 tokens. */
  dense_replay target_dense;
  dense_replay draft_dense;
  model_dense_full_prefix_replay(runtime, target_model, seq_tokens, 3u,
                                 &target_dense);
  model_dense_full_prefix_replay(runtime, draft_model, seq_tokens, 3u,
                                 &draft_dense);
  verify_gqa_head_distinctness(&target_dense);
  verify_emitted_tokens_against_dense(seq_tokens, 2u, &target_dense);

  verify_pool_kv_against_dense(target_pool, r1.result.target_seq_id,
                               &target_dense, metrics);
  verify_pool_kv_against_dense(draft_pool, r1.result.draft_seq_id, &draft_dense,
                               metrics);

  verify_row_parity(target_attn[0], target_dense.attn[0], target_logits[0],
                    target_dense.logits[0], metrics);
  verify_row_parity(target_attn[1], target_dense.attn[1], target_logits[1],
                    target_dense.logits[1], metrics);
  verify_row_parity(r1.target_next_attn, target_dense.attn[2],
                    r1.target_next_logits, target_dense.logits[2], metrics);
  verify_row_parity(r1.draft_next_attn, draft_dense.attn[2],
                    r1.draft_next_logits, draft_dense.logits[2], metrics);

  CHECK(et_paged_kv_seq_free(draft_pool, r1.result.draft_seq_id) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(draft_pool, draft_seq0) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(target_pool, r1.result.target_seq_id) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_free(target_pool, target_seq0) == ET_PAGED_KV_OK);
  verify_pool_teardown(draft_pool);
  verify_pool_teardown(target_pool);
  et_paged_kv_destroy(draft_pool);
  et_paged_kv_destroy(target_pool);

  printf("SPEC5-MOD5-GQA scenario 3 (immediate-reject+EOS): "
         "r1=(proposed=2,accepted=0,emitted=1,eos_hit=1,eos_id=%u) "
         "final_len=3\n",
         eos_token_id);
}

int main(void) {
  et_kernel_runtime *runtime = discover_mod5();
  mod5_gqa_model target_model;
  mod5_gqa_model draft_aligned;
  mod5_gqa_model draft_divergent;
  init_model(&target_model, 1729u);
  init_perturbed_model(&draft_aligned, &target_model, 172901u, 0.002f);
  init_model(&draft_divergent, 26u);

  scenario_metrics metrics = {0};
  run_scenario_full_accept_bonus(runtime, &target_model, &draft_aligned, 1u,
                                 &metrics);
  run_scenario_mid_reject_and_rollback(runtime, &target_model, &draft_divergent,
                                       12u, 1u, 2u, 1u, &metrics);
  const uint32_t s3_prompt[2] = {0u, 0u};
  run_scenario_immediate_reject_eos(runtime, &target_model, &draft_divergent,
                                    s3_prompt, 28u, &metrics);

  printf("SPEC5-MOD5-GQA-PAGED parity: rows=%u kv_tokens=%u "
         "max_attn_err=%.9g max_logit_err=%.9g\n",
         metrics.verified_rows, metrics.kv_tokens_checked,
         (double)metrics.max_attn_err, (double)metrics.max_logit_err);
  et_kernel_runtime_destroy(runtime);
  return EXIT_SUCCESS;
}
