#define _POSIX_C_SOURCE 200809L

#include "eshkol_transformer/eval5_benchmark_abi.h"
#include "eshkol_transformer/io5_quant_abi.h"
#include "eshkol_transformer/kernel_abi.h"
#include "eshkol_transformer/mod5_primitives_abi.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))
#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__,         \
              #condition);                                                     \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

/* =========================================================================
 * Exact admitted MOD5 GQA geometry + Q8_0 32-element multiple alignment
 *
 * MOD5 capability rows exercised:
 *   - kernel.rmsnorm:           [1, 16, 32]
 *   - kernel.variant-attention: [1, 4, 2, 16, 16, 8] (GQA: Hq=4, Hkv=2, Dh=8)
 *   - kernel.swiglu:            [1, 16, 64]
 *
 * Every model parameter tensor has element_count % 32 == 0, enabling exact
 * IO5 F16, BF16, and GGML Q8_0 round-trip across the entire model.
 * ========================================================================= */
enum {
  MOD5_BATCH = 1,
  MOD5_SEQ = 16,
  MOD5_DIM = 32,
  MOD5_FFN = 64,
  MOD5_HQ = 4,
  MOD5_HKV = 2,
  MOD5_DH = 8,
  MOD5_KV_DIM = MOD5_HKV * MOD5_DH,
  MOD5_VOCAB = 256,

  TENSOR_COUNT = 12,
  TOTAL_PARAMS =
      MOD5_VOCAB * MOD5_DIM + /* embed       [256, 32] = 8192 */
      MOD5_DIM +              /* gamma1      [32]      =   32 */
      MOD5_DIM * MOD5_DIM +   /* wq          [32, 32]  = 1024 */
      MOD5_KV_DIM * MOD5_DIM +/* wk          [16, 32]  =  512 */
      MOD5_KV_DIM * MOD5_DIM +/* wv          [16, 32]  =  512 */
      MOD5_DIM * MOD5_DIM +   /* wo          [32, 32]  = 1024 */
      MOD5_DIM +              /* gamma2      [32]      =   32 */
      MOD5_FFN * MOD5_DIM +   /* wgate       [64, 32]  = 2048 */
      MOD5_FFN * MOD5_DIM +   /* wup         [64, 32]  = 2048 */
      MOD5_DIM * MOD5_FFN +   /* wdown       [32, 64]  = 2048 */
      MOD5_DIM +              /* gamma_final [32]      =   32 */
      MOD5_VOCAB * MOD5_DIM,  /* lm_head     [256, 32] = 8192 */

  EVAL_DOC_COUNT = 4,
  TRAIN_DOC_COUNT = 4,
  LM_TARGETS_PER_DOC = MOD5_SEQ - 1,
  LM_TOTAL_TOKENS = EVAL_DOC_COUNT * LM_TARGETS_PER_DOC,
  MC_ITEM_COUNT = 4,
  MC_CHOICES_PER_ITEM = 2,
  MC_PROMPT_LEN = 12
};

_Static_assert(TOTAL_PARAMS == 25696, "expected exact model parameter count");
_Static_assert((TOTAL_PARAMS % ET_IO5_QK8_0) == 0u,
               "total parameters must be a multiple of Q8_0 block size");

typedef struct {
  float embed[MOD5_VOCAB * MOD5_DIM];
  float gamma1[MOD5_DIM];
  float wq[MOD5_DIM * MOD5_DIM];
  float wk[MOD5_KV_DIM * MOD5_DIM];
  float wv[MOD5_KV_DIM * MOD5_DIM];
  float wo[MOD5_DIM * MOD5_DIM];
  float gamma2[MOD5_DIM];
  float wgate[MOD5_FFN * MOD5_DIM];
  float wup[MOD5_FFN * MOD5_DIM];
  float wdown[MOD5_DIM * MOD5_FFN];
  float gamma_final[MOD5_DIM];
  float lm_head[MOD5_VOCAB * MOD5_DIM];
} mod5_gqa_model;

_Static_assert(sizeof(mod5_gqa_model) == TOTAL_PARAMS * sizeof(float),
               "mod5_gqa_model must be densely packed");

typedef struct {
  const char *name;
  size_t offset_floats;
  size_t rank;
  uint64_t shape[2];
  size_t elements;
} tensor_desc;

static const tensor_desc k_model_tensors[TENSOR_COUNT] = {
    {"tok_embeddings.weight",
     offsetof(mod5_gqa_model, embed) / sizeof(float), 2u,
     {MOD5_VOCAB, MOD5_DIM}, MOD5_VOCAB * MOD5_DIM},
    {"layers.0.attention_norm.weight",
     offsetof(mod5_gqa_model, gamma1) / sizeof(float), 1u, {MOD5_DIM, 0u},
     MOD5_DIM},
    {"layers.0.attention.wq.weight",
     offsetof(mod5_gqa_model, wq) / sizeof(float), 2u, {MOD5_DIM, MOD5_DIM},
     MOD5_DIM * MOD5_DIM},
    {"layers.0.attention.wk.weight",
     offsetof(mod5_gqa_model, wk) / sizeof(float), 2u, {MOD5_KV_DIM, MOD5_DIM},
     MOD5_KV_DIM * MOD5_DIM},
    {"layers.0.attention.wv.weight",
     offsetof(mod5_gqa_model, wv) / sizeof(float), 2u, {MOD5_KV_DIM, MOD5_DIM},
     MOD5_KV_DIM * MOD5_DIM},
    {"layers.0.attention.wo.weight",
     offsetof(mod5_gqa_model, wo) / sizeof(float), 2u, {MOD5_DIM, MOD5_DIM},
     MOD5_DIM * MOD5_DIM},
    {"layers.0.ffn_norm.weight",
     offsetof(mod5_gqa_model, gamma2) / sizeof(float), 1u, {MOD5_DIM, 0u},
     MOD5_DIM},
    {"layers.0.feed_forward.w1.weight",
     offsetof(mod5_gqa_model, wgate) / sizeof(float), 2u, {MOD5_FFN, MOD5_DIM},
     MOD5_FFN * MOD5_DIM},
    {"layers.0.feed_forward.w3.weight",
     offsetof(mod5_gqa_model, wup) / sizeof(float), 2u, {MOD5_FFN, MOD5_DIM},
     MOD5_FFN * MOD5_DIM},
    {"layers.0.feed_forward.w2.weight",
     offsetof(mod5_gqa_model, wdown) / sizeof(float), 2u, {MOD5_DIM, MOD5_FFN},
     MOD5_DIM * MOD5_FFN},
    {"norm.weight",
     offsetof(mod5_gqa_model, gamma_final) / sizeof(float), 1u, {MOD5_DIM, 0u},
     MOD5_DIM},
    {"output.weight",
     offsetof(mod5_gqa_model, lm_head) / sizeof(float), 2u,
     {MOD5_VOCAB, MOD5_DIM}, MOD5_VOCAB * MOD5_DIM},
};

static float *model_tensor_ptr(mod5_gqa_model *model, size_t idx) {
  return ((float *)model) + k_model_tensors[idx].offset_floats;
}

static const float *model_tensor_cptr(const mod5_gqa_model *model, size_t idx) {
  return ((const float *)model) + k_model_tensors[idx].offset_floats;
}

/* =========================================================================
 * Standalone FIPS 180-4 SHA-256 (for dataset and quantized wire digests)
 * ========================================================================= */
typedef struct {
  uint32_t h[8];
  uint64_t length;
  uint8_t block[64];
  size_t used;
} sha256_ctx;

static uint32_t rotr32(uint32_t x, unsigned int n) {
  return (x >> n) | (x << (32u - n));
}

static void sha256_compress(sha256_ctx *ctx, const uint8_t block[64]) {
  static const uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
      0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
      0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
      0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
      0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
      0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
      0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
      0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  uint32_t w[64];
  for (size_t i = 0u; i < 16u; ++i) {
    const size_t j = i * 4u;
    w[i] = ((uint32_t)block[j] << 24u) | ((uint32_t)block[j + 1u] << 16u) |
           ((uint32_t)block[j + 2u] << 8u) | (uint32_t)block[j + 3u];
  }
  for (size_t i = 16u; i < 64u; ++i) {
    const uint32_t s0 =
        rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
    const uint32_t s1 =
        rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
    w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
  }
  uint32_t a = ctx->h[0], b = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
  uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
  for (size_t i = 0u; i < 64u; ++i) {
    const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t t1 = h + s1 + ch + k[i] + w[i];
    const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t t2 = s0 + maj;
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  ctx->h[0] += a;
  ctx->h[1] += b;
  ctx->h[2] += c;
  ctx->h[3] += d;
  ctx->h[4] += e;
  ctx->h[5] += f;
  ctx->h[6] += g;
  ctx->h[7] += h;
}

static void sha256_init(sha256_ctx *ctx) {
  static const uint32_t iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                 0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                 0x1f83d9abu, 0x5be0cd19u};
  memcpy(ctx->h, iv, sizeof(iv));
  ctx->length = 0u;
  ctx->used = 0u;
}

static void sha256_update(sha256_ctx *ctx, const void *data, size_t len) {
  const uint8_t *bytes = (const uint8_t *)data;
  ctx->length += (uint64_t)len;
  while (len != 0u) {
    size_t take = 64u - ctx->used;
    if (take > len)
      take = len;
    memcpy(ctx->block + ctx->used, bytes, take);
    ctx->used += take;
    bytes += take;
    len -= take;
    if (ctx->used == 64u) {
      sha256_compress(ctx, ctx->block);
      ctx->used = 0u;
    }
  }
}

static void sha256_final(sha256_ctx *ctx, uint8_t digest[32]) {
  const uint64_t bits = ctx->length * UINT64_C(8);
  ctx->block[ctx->used++] = 0x80u;
  if (ctx->used > 56u) {
    memset(ctx->block + ctx->used, 0, 64u - ctx->used);
    sha256_compress(ctx, ctx->block);
    ctx->used = 0u;
  }
  memset(ctx->block + ctx->used, 0, 56u - ctx->used);
  for (size_t i = 0u; i < 8u; ++i)
    ctx->block[63u - i] = (uint8_t)(bits >> (8u * i));
  sha256_compress(ctx, ctx->block);
  for (size_t i = 0u; i < 8u; ++i) {
    digest[i * 4u] = (uint8_t)(ctx->h[i] >> 24u);
    digest[i * 4u + 1u] = (uint8_t)(ctx->h[i] >> 16u);
    digest[i * 4u + 2u] = (uint8_t)(ctx->h[i] >> 8u);
    digest[i * 4u + 3u] = (uint8_t)ctx->h[i];
  }
}

static void sha256_bytes(const void *data, size_t len, uint8_t digest[32]) {
  sha256_ctx ctx;
  sha256_init(&ctx);
  sha256_update(&ctx, data, len);
  sha256_final(&ctx, digest);
}

static void sha256_docs(const et_eval5_document *docs, size_t count,
                        uint8_t digest[32]) {
  sha256_ctx ctx;
  sha256_init(&ctx);
  for (size_t i = 0u; i < count; ++i) {
    const uint64_t n = (uint64_t)docs[i].byte_count;
    uint8_t le[8];
    for (size_t b = 0u; b < 8u; ++b)
      le[b] = (uint8_t)(n >> (8u * b));
    sha256_update(&ctx, le, sizeof(le));
    sha256_update(&ctx, docs[i].bytes, docs[i].byte_count);
  }
  sha256_final(&ctx, digest);
}

/* =========================================================================
 * Deterministic MOD5 GQA model initialization and K1 dispatch forward pass
 * ========================================================================= */
static uint64_t splitmix64_next(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27u)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31u);
}

static float splitmix64_uniform(uint64_t *state, float lo, float hi) {
  const uint64_t r = splitmix64_next(state) >> 11u;
  const double u = (double)r * (1.0 / 9007199254740992.0);
  return (float)((double)lo + u * ((double)hi - (double)lo));
}

static void init_mod5_model(mod5_gqa_model *model) {
  uint64_t rng = UINT64_C(0x57415645354d4f44);
  for (size_t i = 0u; i < COUNT(model->embed); ++i)
    model->embed[i] = splitmix64_uniform(&rng, -0.45f, 0.45f);
  for (size_t i = 0u; i < COUNT(model->gamma1); ++i)
    model->gamma1[i] = splitmix64_uniform(&rng, 0.85f, 1.15f);
  for (size_t i = 0u; i < COUNT(model->wq); ++i)
    model->wq[i] = splitmix64_uniform(&rng, -0.35f, 0.35f);
  for (size_t i = 0u; i < COUNT(model->wk); ++i)
    model->wk[i] = splitmix64_uniform(&rng, -0.35f, 0.35f);
  for (size_t i = 0u; i < COUNT(model->wv); ++i)
    model->wv[i] = splitmix64_uniform(&rng, -0.35f, 0.35f);
  for (size_t i = 0u; i < COUNT(model->wo); ++i)
    model->wo[i] = splitmix64_uniform(&rng, -0.35f, 0.35f);
  for (size_t i = 0u; i < COUNT(model->gamma2); ++i)
    model->gamma2[i] = splitmix64_uniform(&rng, 0.85f, 1.15f);
  for (size_t i = 0u; i < COUNT(model->wgate); ++i)
    model->wgate[i] = splitmix64_uniform(&rng, -0.35f, 0.35f);
  for (size_t i = 0u; i < COUNT(model->wup); ++i)
    model->wup[i] = splitmix64_uniform(&rng, -0.35f, 0.35f);
  for (size_t i = 0u; i < COUNT(model->wdown); ++i)
    model->wdown[i] = splitmix64_uniform(&rng, -0.35f, 0.35f);
  for (size_t i = 0u; i < COUNT(model->gamma_final); ++i)
    model->gamma_final[i] = splitmix64_uniform(&rng, 0.85f, 1.15f);
  for (size_t i = 0u; i < COUNT(model->lm_head); ++i)
    model->lm_head[i] = splitmix64_uniform(&rng, -0.60f, 0.60f);

  CHECK(et_io5_validate_f32_finite(model, sizeof(*model), TOTAL_PARAMS) ==
        ET_IO5_QUANT_OK);
}

static const et_kernel_provider_v1 *resolve_mod5_provider(void *context,
                                                          const char *symbol) {
  (void)context;
  return strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0
             ? et_mod5_kernel_provider_v1()
             : NULL;
}

static et_kernel_runtime *create_mod5_runtime(void) {
  et_kernel_runtime *runtime = NULL;
  et_kernel_error error;
  CHECK(et_kernel_runtime_discover(resolve_mod5_provider, NULL, &runtime,
                                   &error) == 0);
  CHECK(runtime != NULL);
  return runtime;
}

static et_kernel_tensor_view_v1 make_view(void *data, const char *dtype,
                                          size_t rank, const uint64_t *shape) {
  size_t bytes = strcmp(dtype, "i64") == 0    ? sizeof(int64_t)
                 : strcmp(dtype, "bool") == 0 ? sizeof(uint8_t)
                                              : sizeof(float);
  for (size_t d = 0u; d < rank; ++d)
    bytes *= (size_t)shape[d];
  return (et_kernel_tensor_view_v1){
      sizeof(et_kernel_tensor_view_v1), data, bytes, dtype, "cpu",
      ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR, 0u,   rank,  shape};
}

static void mod5_dispatch(const et_kernel_runtime *runtime,
                          const et_kernel_call_v1 *call) {
  et_kernel_error error;
  if (et_kernel_runtime_dispatch(runtime, call, &error) != 0) {
    fprintf(stderr, "MOD5 dispatch failed: %s (%u/%u): %s\n", error.operation,
            error.category, error.code, error.message);
    exit(EXIT_FAILURE);
  }
}

static void mod5_rmsnorm(const et_kernel_runtime *runtime, const float *x,
                         const float *gamma, float *y) {
  static const uint64_t ntd[3] = {MOD5_BATCH, MOD5_SEQ, MOD5_DIM};
  static const uint64_t gshape[1] = {MOD5_DIM};
  float eps = 1e-5f;
  const et_kernel_request_v1 req = {sizeof(req), "rmsnorm.forward", "f32",
                                    "cpu",       3u,                ntd,
                                    1u,          {0}};
  et_kernel_tensor_view_v1 in[3] = {
      make_view((void *)x, "f32", 3u, ntd),
      make_view((void *)gamma, "f32", 1u, gshape),
      make_view(&eps, "f32", 0u, NULL),
  };
  et_kernel_tensor_view_v1 out[1] = {make_view(y, "f32", 3u, ntd)};
  const et_kernel_call_v1 call = {sizeof(call),
                                  "kernel.rmsnorm",
                                  &req,
                                  3u,
                                  sizeof(in[0]),
                                  sizeof(in),
                                  in,
                                  1u,
                                  sizeof(out[0]),
                                  sizeof(out),
                                  out};
  mod5_dispatch(runtime, &call);
}

static void mod5_swiglu(const et_kernel_runtime *runtime, const float *gate,
                        const float *up, float *y) {
  static const uint64_t ntf[3] = {MOD5_BATCH, MOD5_SEQ, MOD5_FFN};
  const et_kernel_request_v1 req = {sizeof(req), "swiglu.forward", "f32",
                                    "cpu",       3u,               ntf,
                                    1u,          {0}};
  et_kernel_tensor_view_v1 in[2] = {make_view((void *)gate, "f32", 3u, ntf),
                                    make_view((void *)up, "f32", 3u, ntf)};
  et_kernel_tensor_view_v1 out[1] = {make_view(y, "f32", 3u, ntf)};
  const et_kernel_call_v1 call = {sizeof(call),
                                  "kernel.swiglu",
                                  &req,
                                  2u,
                                  sizeof(in[0]),
                                  sizeof(in),
                                  in,
                                  1u,
                                  sizeof(out[0]),
                                  sizeof(out),
                                  out};
  mod5_dispatch(runtime, &call);
}

static void pack_heads(const float *tokens, size_t heads, float *packed) {
  for (size_t t = 0u; t < MOD5_SEQ; ++t) {
    for (size_t h = 0u; h < heads; ++h) {
      for (size_t d = 0u; d < MOD5_DH; ++d) {
        packed[(h * MOD5_SEQ + t) * MOD5_DH + d] =
            tokens[(t * heads + h) * MOD5_DH + d];
      }
    }
  }
}

static void unpack_heads(const float *packed, size_t heads, float *tokens) {
  for (size_t t = 0u; t < MOD5_SEQ; ++t) {
    for (size_t h = 0u; h < heads; ++h) {
      for (size_t d = 0u; d < MOD5_DH; ++d) {
        tokens[(t * heads + h) * MOD5_DH + d] =
            packed[(h * MOD5_SEQ + t) * MOD5_DH + d];
      }
    }
  }
}

static void mod5_gqa_attention(const et_kernel_runtime *runtime,
                               const float *q_tok, const float *k_tok,
                               const float *v_tok, float *out_tok) {
  static const uint64_t req_shape[6] = {MOD5_BATCH, MOD5_HQ,  MOD5_HKV,
                                        MOD5_SEQ,   MOD5_SEQ, MOD5_DH};
  static const uint64_t q_shape[4] = {MOD5_BATCH, MOD5_HQ, MOD5_SEQ, MOD5_DH};
  static const uint64_t kv_shape[4] = {MOD5_BATCH, MOD5_HKV, MOD5_SEQ, MOD5_DH};
  static const uint64_t pos_shape[2] = {MOD5_BATCH, MOD5_SEQ};
  static const uint64_t mask_shape[3] = {MOD5_BATCH, MOD5_SEQ, MOD5_SEQ};
  static const uint64_t slope_shape[1] = {MOD5_HQ};

  float q_packed[MOD5_SEQ * MOD5_DIM];
  float k_packed[MOD5_SEQ * MOD5_KV_DIM];
  float v_packed[MOD5_SEQ * MOD5_KV_DIM];
  float y_packed[MOD5_SEQ * MOD5_DIM];
  int64_t qpos[MOD5_SEQ];
  int64_t kpos[MOD5_SEQ];
  uint8_t keep[MOD5_SEQ * MOD5_SEQ];
  float slopes[MOD5_HQ] = {0.125f, 0.25f, 0.375f, 0.5f};
  int64_t window = MOD5_SEQ;

  pack_heads(q_tok, MOD5_HQ, q_packed);
  pack_heads(k_tok, MOD5_HKV, k_packed);
  pack_heads(v_tok, MOD5_HKV, v_packed);

  for (size_t t = 0u; t < MOD5_SEQ; ++t) {
    qpos[t] = (int64_t)t;
    kpos[t] = (int64_t)t;
    for (size_t k = 0u; k < MOD5_SEQ; ++k)
      keep[t * MOD5_SEQ + k] = (uint8_t)(k <= t ? 1u : 0u);
  }

  const et_kernel_request_v1 req = {sizeof(req),
                                    "variant-attention.forward",
                                    "f32",
                                    "cpu",
                                    6u,
                                    req_shape,
                                    1u,
                                    {0}};
  et_kernel_tensor_view_v1 in[8] = {
      make_view(q_packed, "f32", 4u, q_shape),
      make_view(k_packed, "f32", 4u, kv_shape),
      make_view(v_packed, "f32", 4u, kv_shape),
      make_view(qpos, "i64", 2u, pos_shape),
      make_view(kpos, "i64", 2u, pos_shape),
      make_view(keep, "bool", 3u, mask_shape),
      make_view(slopes, "f32", 1u, slope_shape),
      make_view(&window, "i64", 0u, NULL),
  };
  et_kernel_tensor_view_v1 out[1] = {make_view(y_packed, "f32", 4u, q_shape)};
  const et_kernel_call_v1 call = {sizeof(call),
                                  "kernel.variant-attention",
                                  &req,
                                  8u,
                                  sizeof(in[0]),
                                  sizeof(in),
                                  in,
                                  1u,
                                  sizeof(out[0]),
                                  sizeof(out),
                                  out};
  mod5_dispatch(runtime, &call);
  unpack_heads(y_packed, MOD5_HQ, out_tok);
}

static void matmul_nt(const float *x, const float *w, size_t rows, size_t in_d,
                      size_t out_d, float *y) {
  for (size_t r = 0u; r < rows; ++r) {
    const float *xr = x + r * in_d;
    float *yr = y + r * out_d;
    for (size_t o = 0u; o < out_d; ++o) {
      const float *wo = w + o * in_d;
      float acc = 0.0f;
      for (size_t i = 0u; i < in_d; ++i)
        acc += xr[i] * wo[i];
      yr[o] = acc;
    }
  }
}

static void mod5_forward_logits(const et_kernel_runtime *runtime,
                                const mod5_gqa_model *model,
                                const uint32_t tokens[MOD5_SEQ],
                                float logits[MOD5_SEQ * MOD5_VOCAB]) {
  float x[MOD5_SEQ * MOD5_DIM];
  float norm1[MOD5_SEQ * MOD5_DIM];
  float q[MOD5_SEQ * MOD5_DIM];
  float k[MOD5_SEQ * MOD5_KV_DIM];
  float v[MOD5_SEQ * MOD5_KV_DIM];
  float attn[MOD5_SEQ * MOD5_DIM];
  float proj[MOD5_SEQ * MOD5_DIM];
  float resid[MOD5_SEQ * MOD5_DIM];
  float norm2[MOD5_SEQ * MOD5_DIM];
  float gate[MOD5_SEQ * MOD5_FFN];
  float up[MOD5_SEQ * MOD5_FFN];
  float swiglu_out[MOD5_SEQ * MOD5_FFN];
  float ffn_out[MOD5_SEQ * MOD5_DIM];
  float block_out[MOD5_SEQ * MOD5_DIM];
  float final_norm[MOD5_SEQ * MOD5_DIM];

  for (size_t t = 0u; t < MOD5_SEQ; ++t) {
    CHECK(tokens[t] < MOD5_VOCAB);
    memcpy(x + t * MOD5_DIM, model->embed + (size_t)tokens[t] * MOD5_DIM,
           MOD5_DIM * sizeof(float));
  }

  mod5_rmsnorm(runtime, x, model->gamma1, norm1);
  matmul_nt(norm1, model->wq, MOD5_SEQ, MOD5_DIM, MOD5_DIM, q);
  matmul_nt(norm1, model->wk, MOD5_SEQ, MOD5_DIM, MOD5_KV_DIM, k);
  matmul_nt(norm1, model->wv, MOD5_SEQ, MOD5_DIM, MOD5_KV_DIM, v);
  mod5_gqa_attention(runtime, q, k, v, attn);
  matmul_nt(attn, model->wo, MOD5_SEQ, MOD5_DIM, MOD5_DIM, proj);
  for (size_t i = 0u; i < COUNT(resid); ++i)
    resid[i] = x[i] + proj[i];

  mod5_rmsnorm(runtime, resid, model->gamma2, norm2);
  matmul_nt(norm2, model->wgate, MOD5_SEQ, MOD5_DIM, MOD5_FFN, gate);
  matmul_nt(norm2, model->wup, MOD5_SEQ, MOD5_DIM, MOD5_FFN, up);
  mod5_swiglu(runtime, gate, up, swiglu_out);
  matmul_nt(swiglu_out, model->wdown, MOD5_SEQ, MOD5_FFN, MOD5_DIM, ffn_out);
  for (size_t i = 0u; i < COUNT(block_out); ++i)
    block_out[i] = resid[i] + ffn_out[i];

  mod5_rmsnorm(runtime, block_out, model->gamma_final, final_norm);
  matmul_nt(final_norm, model->lm_head, MOD5_SEQ, MOD5_DIM, MOD5_VOCAB, logits);

  for (size_t i = 0u; i < MOD5_SEQ * MOD5_VOCAB; ++i)
    CHECK(isfinite(logits[i]));
}

/* =========================================================================
 * IO5 Quantized Wire Envelopes:
 *   - Safetensors binary wire format (F16 and BF16) via et_io5_encode/decode_*
 *   - GGUF v3 binary wire format (Q8_0) via et_io5_quantize/dequantize_q8_0
 *   - SHA-256 checksum verification and staged commit (zero mutation on error)
 * ========================================================================= */
typedef enum {
  WIRE_OK = 0,
  WIRE_ERR_CHECKSUM = -1,
  WIRE_ERR_TRUNCATED = -2,
  WIRE_ERR_FORMAT = -3,
  WIRE_ERR_CODEC = -4
} wire_status;

typedef enum {
  QUANT_FMT_F16 = 0,
  QUANT_FMT_BF16 = 1,
  QUANT_FMT_Q8_0 = 2
} quant_format;

typedef struct {
  uint8_t *bytes;
  size_t size;
  size_t payload_offset;
  uint8_t sha256[32];
} wire_envelope;

static void put_le32(uint8_t *dst, uint32_t v) {
  dst[0] = (uint8_t)(v & 0xffu);
  dst[1] = (uint8_t)((v >> 8u) & 0xffu);
  dst[2] = (uint8_t)((v >> 16u) & 0xffu);
  dst[3] = (uint8_t)((v >> 24u) & 0xffu);
}

static void put_le64(uint8_t *dst, uint64_t v) {
  for (size_t i = 0u; i < 8u; ++i)
    dst[i] = (uint8_t)((v >> (8u * i)) & 0xffu);
}

static uint32_t get_le32(const uint8_t *src) {
  return (uint32_t)src[0] | ((uint32_t)src[1] << 8u) |
         ((uint32_t)src[2] << 16u) | ((uint32_t)src[3] << 24u);
}

static uint64_t get_le64(const uint8_t *src) {
  uint64_t v = 0u;
  for (size_t i = 0u; i < 8u; ++i)
    v |= ((uint64_t)src[i]) << (8u * i);
  return v;
}

static size_t format_safetensors_header(quant_format fmt, char *buf,
                                        size_t cap) {
  const char *dtype_str = (fmt == QUANT_FMT_F16) ? "F16" : "BF16";
  size_t pos = 0u;
  size_t offset = 0u;
  int n = snprintf(buf + pos, cap - pos, "{");
  CHECK(n > 0 && (size_t)n < cap - pos);
  pos += (size_t)n;
  for (size_t i = 0u; i < TENSOR_COUNT; ++i) {
    const tensor_desc *td = &k_model_tensors[i];
    const size_t bytes = td->elements * 2u;
    if (td->rank == 1u) {
      n = snprintf(
          buf + pos, cap - pos,
          "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%" PRIu64
          "],\"data_offsets\":[%zu,%zu]}",
          i == 0u ? "" : ",", td->name, dtype_str, td->shape[0], offset,
          offset + bytes);
    } else {
      n = snprintf(
          buf + pos, cap - pos,
          "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%" PRIu64 ",%" PRIu64
          "],\"data_offsets\":[%zu,%zu]}",
          i == 0u ? "" : ",", td->name, dtype_str, td->shape[0], td->shape[1],
          offset, offset + bytes);
    }
    CHECK(n > 0 && (size_t)n < cap - pos);
    pos += (size_t)n;
    offset += bytes;
  }
  n = snprintf(buf + pos, cap - pos, "}");
  CHECK(n > 0 && (size_t)n < cap - pos);
  pos += (size_t)n;
  return pos;
}

static wire_envelope serialize_safetensors(const mod5_gqa_model *model,
                                           quant_format fmt) {
  CHECK(fmt == QUANT_FMT_F16 || fmt == QUANT_FMT_BF16);
  char header[4096];
  const size_t header_len = format_safetensors_header(fmt, header, sizeof(header));
  const size_t payload_len = (size_t)TOTAL_PARAMS * 2u;
  const size_t total = 8u + header_len + payload_len;
  uint8_t *buf = (uint8_t *)malloc(total);
  CHECK(buf != NULL);

  put_le64(buf, (uint64_t)header_len);
  memcpy(buf + 8u, header, header_len);

  size_t off = 8u + header_len;
  for (size_t i = 0u; i < TENSOR_COUNT; ++i) {
    const tensor_desc *td = &k_model_tensors[i];
    const float *src = model_tensor_cptr(model, i);
    const size_t src_bytes = td->elements * sizeof(float);
    const size_t dst_bytes = td->elements * 2u;
    const et_io5_quant_status st =
        (fmt == QUANT_FMT_F16)
            ? et_io5_encode_f16(src, src_bytes, buf + off, dst_bytes,
                                td->elements)
            : et_io5_encode_bf16(src, src_bytes, buf + off, dst_bytes,
                                 td->elements);
    CHECK(st == ET_IO5_QUANT_OK);
    off += dst_bytes;
  }
  CHECK(off == total);

  wire_envelope env = {buf, total, 8u + header_len, {0}};
  sha256_bytes(buf, total, env.sha256);
  return env;
}

static wire_status deserialize_safetensors(const uint8_t *wire, size_t size,
                                           const uint8_t expected_sha256[32],
                                           quant_format fmt,
                                           mod5_gqa_model *dst_model) {
  if (wire == NULL || dst_model == NULL || size < 8u)
    return WIRE_ERR_TRUNCATED;

  uint8_t actual_sha[32];
  sha256_bytes(wire, size, actual_sha);
  if (memcmp(actual_sha, expected_sha256, 32u) != 0)
    return WIRE_ERR_CHECKSUM;

  const uint64_t header_len = get_le64(wire);
  if (header_len < 2u || header_len > size - 8u)
    return WIRE_ERR_TRUNCATED;

  char expected_header[4096];
  const size_t expected_hdr_len =
      format_safetensors_header(fmt, expected_header, sizeof(expected_header));
  if (header_len != (uint64_t)expected_hdr_len ||
      memcmp(wire + 8u, expected_header, expected_hdr_len) != 0)
    return WIRE_ERR_FORMAT;

  const size_t payload_off = 8u + expected_hdr_len;
  const size_t payload_len = (size_t)TOTAL_PARAMS * 2u;
  if (size != payload_off + payload_len)
    return WIRE_ERR_TRUNCATED;

  mod5_gqa_model staging;
  memset(&staging, 0, sizeof(staging));
  size_t off = payload_off;
  for (size_t i = 0u; i < TENSOR_COUNT; ++i) {
    const tensor_desc *td = &k_model_tensors[i];
    const size_t src_bytes = td->elements * 2u;
    const size_t dst_bytes = td->elements * sizeof(float);
    float *dst = model_tensor_ptr(&staging, i);
    const et_io5_quant_status st =
        (fmt == QUANT_FMT_F16)
            ? et_io5_decode_f16(wire + off, src_bytes, dst, dst_bytes,
                                td->elements)
            : et_io5_decode_bf16(wire + off, src_bytes, dst, dst_bytes,
                                 td->elements);
    if (st != ET_IO5_QUANT_OK)
      return WIRE_ERR_CODEC;
    if (et_io5_validate_f32_finite(dst, dst_bytes, td->elements) !=
        ET_IO5_QUANT_OK)
      return WIRE_ERR_CODEC;
    off += src_bytes;
  }

  *dst_model = staging;
  return WIRE_OK;
}

static size_t align_up(size_t value, size_t alignment) {
  return (value + alignment - 1u) & ~(alignment - 1u);
}

static void append_bytes(uint8_t *buf, size_t *pos, size_t cap,
                         const void *src, size_t len) {
  CHECK(*pos + len <= cap);
  memcpy(buf + *pos, src, len);
  *pos += len;
}

static void append_u32(uint8_t *buf, size_t *pos, size_t cap, uint32_t v) {
  uint8_t tmp[4];
  put_le32(tmp, v);
  append_bytes(buf, pos, cap, tmp, 4u);
}

static void append_u64(uint8_t *buf, size_t *pos, size_t cap, uint64_t v) {
  uint8_t tmp[8];
  put_le64(tmp, v);
  append_bytes(buf, pos, cap, tmp, 8u);
}

static void append_gguf_str(uint8_t *buf, size_t *pos, size_t cap,
                            const char *s) {
  const size_t len = strlen(s);
  append_u64(buf, pos, cap, (uint64_t)len);
  append_bytes(buf, pos, cap, s, len);
}

enum {
  GGUF_VERSION_3 = 3u,
  GGUF_ALIGN = 32u,
  GGUF_TYPE_UINT32 = 4u,
  GGUF_TYPE_STRING = 8u,
  GGML_TYPE_Q8_0 = 8u
};

static wire_envelope serialize_gguf_q8_0(const mod5_gqa_model *model) {
  const size_t header_cap = 4096u;
  uint8_t hdr[4096];
  size_t hpos = 0u;

  append_bytes(hdr, &hpos, header_cap, "GGUF", 4u);
  append_u32(hdr, &hpos, header_cap, GGUF_VERSION_3);
  append_u64(hdr, &hpos, header_cap, TENSOR_COUNT);
  append_u64(hdr, &hpos, header_cap, 2u); /* 2 metadata KV entries */

  append_gguf_str(hdr, &hpos, header_cap, "general.architecture");
  append_u32(hdr, &hpos, header_cap, GGUF_TYPE_STRING);
  append_gguf_str(hdr, &hpos, header_cap, "mod5-gqa");

  append_gguf_str(hdr, &hpos, header_cap, "general.alignment");
  append_u32(hdr, &hpos, header_cap, GGUF_TYPE_UINT32);
  append_u32(hdr, &hpos, header_cap, GGUF_ALIGN);

  size_t data_offsets[TENSOR_COUNT];
  size_t data_sizes[TENSOR_COUNT];
  size_t rel_off = 0u;
  for (size_t i = 0u; i < TENSOR_COUNT; ++i) {
    const tensor_desc *td = &k_model_tensors[i];
    size_t qbytes = 0u;
    CHECK(et_io5_q8_0_byte_size(td->elements, &qbytes) == ET_IO5_QUANT_OK);
    data_offsets[i] = rel_off;
    data_sizes[i] = qbytes;

    append_gguf_str(hdr, &hpos, header_cap, td->name);
    append_u32(hdr, &hpos, header_cap, (uint32_t)td->rank);
    if (td->rank == 1u) {
      append_u64(hdr, &hpos, header_cap, td->shape[0]);
    } else {
      /* GGML inner-dimension-first order: ne[0] = cols, ne[1] = rows. */
      append_u64(hdr, &hpos, header_cap, td->shape[1]);
      append_u64(hdr, &hpos, header_cap, td->shape[0]);
    }
    append_u32(hdr, &hpos, header_cap, GGML_TYPE_Q8_0);
    append_u64(hdr, &hpos, header_cap, (uint64_t)rel_off);
    rel_off = align_up(rel_off + qbytes, GGUF_ALIGN);
  }

  const size_t data_base = align_up(hpos, GGUF_ALIGN);
  const size_t total = data_base + rel_off;
  uint8_t *buf = (uint8_t *)calloc(1u, total);
  CHECK(buf != NULL);
  memcpy(buf, hdr, hpos);

  for (size_t i = 0u; i < TENSOR_COUNT; ++i) {
    const tensor_desc *td = &k_model_tensors[i];
    const float *src = model_tensor_cptr(model, i);
    const et_io5_quant_status st = et_io5_quantize_q8_0(
        src, td->elements * sizeof(float), buf + data_base + data_offsets[i],
        data_sizes[i], td->elements);
    CHECK(st == ET_IO5_QUANT_OK);
  }

  wire_envelope env = {buf, total, data_base, {0}};
  sha256_bytes(buf, total, env.sha256);
  return env;
}

static int read_u32(const uint8_t *wire, size_t size, size_t *pos,
                    uint32_t *out) {
  if (*pos + 4u > size)
    return 0;
  *out = get_le32(wire + *pos);
  *pos += 4u;
  return 1;
}

static int read_u64(const uint8_t *wire, size_t size, size_t *pos,
                    uint64_t *out) {
  if (*pos + 8u > size)
    return 0;
  *out = get_le64(wire + *pos);
  *pos += 8u;
  return 1;
}

static int read_expect_gguf_str(const uint8_t *wire, size_t size, size_t *pos,
                                const char *expected) {
  uint64_t len = 0u;
  if (!read_u64(wire, size, pos, &len))
    return 0;
  const size_t exp_len = strlen(expected);
  if (len != (uint64_t)exp_len || *pos + exp_len > size)
    return 0;
  if (memcmp(wire + *pos, expected, exp_len) != 0)
    return 0;
  *pos += exp_len;
  return 1;
}

static wire_status deserialize_gguf_q8_0(const uint8_t *wire, size_t size,
                                         const uint8_t expected_sha256[32],
                                         mod5_gqa_model *dst_model) {
  if (wire == NULL || dst_model == NULL || size < 24u)
    return WIRE_ERR_TRUNCATED;

  uint8_t actual_sha[32];
  sha256_bytes(wire, size, actual_sha);
  if (memcmp(actual_sha, expected_sha256, 32u) != 0)
    return WIRE_ERR_CHECKSUM;

  if (memcmp(wire, "GGUF", 4u) != 0)
    return WIRE_ERR_FORMAT;

  size_t pos = 4u;
  uint32_t version = 0u;
  uint64_t n_tensors = 0u, n_kv = 0u;
  if (!read_u32(wire, size, &pos, &version) ||
      !read_u64(wire, size, &pos, &n_tensors) ||
      !read_u64(wire, size, &pos, &n_kv))
    return WIRE_ERR_TRUNCATED;
  if (version != GGUF_VERSION_3 || n_tensors != TENSOR_COUNT || n_kv != 2u)
    return WIRE_ERR_FORMAT;

  uint32_t kv_type = 0u, align_val = 0u;
  if (!read_expect_gguf_str(wire, size, &pos, "general.architecture") ||
      !read_u32(wire, size, &pos, &kv_type) || kv_type != GGUF_TYPE_STRING ||
      !read_expect_gguf_str(wire, size, &pos, "mod5-gqa"))
    return WIRE_ERR_FORMAT;
  if (!read_expect_gguf_str(wire, size, &pos, "general.alignment") ||
      !read_u32(wire, size, &pos, &kv_type) || kv_type != GGUF_TYPE_UINT32 ||
      !read_u32(wire, size, &pos, &align_val) || align_val != GGUF_ALIGN)
    return WIRE_ERR_FORMAT;

  size_t data_offsets[TENSOR_COUNT];
  size_t data_sizes[TENSOR_COUNT];
  size_t expected_rel = 0u;
  for (size_t i = 0u; i < TENSOR_COUNT; ++i) {
    const tensor_desc *td = &k_model_tensors[i];
    uint32_t ndims = 0u, ttype = 0u;
    uint64_t ne0 = 0u, ne1 = 0u, off = 0u;
    if (!read_expect_gguf_str(wire, size, &pos, td->name) ||
        !read_u32(wire, size, &pos, &ndims) || ndims != (uint32_t)td->rank)
      return WIRE_ERR_FORMAT;
    if (td->rank == 1u) {
      if (!read_u64(wire, size, &pos, &ne0) || ne0 != td->shape[0])
        return WIRE_ERR_FORMAT;
    } else {
      if (!read_u64(wire, size, &pos, &ne0) ||
          !read_u64(wire, size, &pos, &ne1) || ne0 != td->shape[1] ||
          ne1 != td->shape[0])
        return WIRE_ERR_FORMAT;
    }
    if (!read_u32(wire, size, &pos, &ttype) || ttype != GGML_TYPE_Q8_0 ||
        !read_u64(wire, size, &pos, &off) || off != (uint64_t)expected_rel)
      return WIRE_ERR_FORMAT;

    size_t qbytes = 0u;
    if (et_io5_q8_0_byte_size(td->elements, &qbytes) != ET_IO5_QUANT_OK)
      return WIRE_ERR_CODEC;
    data_offsets[i] = expected_rel;
    data_sizes[i] = qbytes;
    expected_rel = align_up(expected_rel + qbytes, GGUF_ALIGN);
  }

  const size_t data_base = align_up(pos, GGUF_ALIGN);
  if (size != data_base + expected_rel)
    return WIRE_ERR_TRUNCATED;

  mod5_gqa_model staging;
  memset(&staging, 0, sizeof(staging));
  for (size_t i = 0u; i < TENSOR_COUNT; ++i) {
    const tensor_desc *td = &k_model_tensors[i];
    float *dst = model_tensor_ptr(&staging, i);
    const size_t dst_bytes = td->elements * sizeof(float);
    const et_io5_quant_status st = et_io5_dequantize_q8_0(
        wire + data_base + data_offsets[i], data_sizes[i], dst, dst_bytes,
        td->elements);
    if (st != ET_IO5_QUANT_OK)
      return WIRE_ERR_CODEC;
    if (et_io5_validate_f32_finite(dst, dst_bytes, td->elements) !=
        ET_IO5_QUANT_OK)
      return WIRE_ERR_CODEC;
  }

  *dst_model = staging;
  return WIRE_OK;
}

/* =========================================================================
 * Corpus, tokenization (T1 canonical byte identity), and MC benchmark items
 * ========================================================================= */
static const uint8_t k_t1_fingerprint[] =
    "sha256:eshkol-byte-tokenizer-v1:"
    "aabb31f49216963582383a00fd2e85d7c20b658d5bef0e7945344ed6bfe50704";

/* Disjoint train & eval 16-byte documents (zero exact match & zero 4-gram overlap) */
static const char k_train_texts[TRAIN_DOC_COUNT][MOD5_SEQ + 1] = {
    "TRAIN-DOC-00:ALP", "TRAIN-DOC-01:BRA", "TRAIN-DOC-02:CHA",
    "TRAIN-DOC-03:DEL"};

static const char k_eval_texts[EVAL_DOC_COUNT][MOD5_SEQ + 1] = {
    "eval_win_a:q=one", "eval_win_b:q=two", "eval_win_c:q=six",
    "eval_win_d:q=ten"};

/* Multiple-choice 16-byte windows: each item has 2 candidate completions
 * sharing a 12-byte prompt prefix. Item 0 has length 1 vs length 3 so raw and
 * length-normalized scoring exercise distinct length regimes. */
typedef struct {
  char choice_text[MC_CHOICES_PER_ITEM][MOD5_SEQ + 1];
  size_t choice_len[MC_CHOICES_PER_ITEM];
  size_t correct_index;
} mc_spec;

static const mc_spec k_mc_specs[MC_ITEM_COUNT] = {
    {{"mc0:prompt=>x...", "mc0:prompt=>yz!."}, {1u, 3u}, 0u},
    {{"mc1:prompt=>ab..", "mc1:prompt=>cd.."}, {2u, 2u}, 1u},
    {{"mc2:prompt=>ef..", "mc2:prompt=>gh.."}, {2u, 2u}, 0u},
    {{"mc3:prompt=>k...", "mc3:prompt=>mn.."}, {1u, 2u}, 1u},
};

typedef struct {
  uint32_t tokens[MOD5_SEQ];
} token_window;

static void tokenize_t1_byte(const char text[MOD5_SEQ + 1],
                             uint32_t out[MOD5_SEQ]) {
  CHECK(strlen(text) == MOD5_SEQ);
  for (size_t i = 0u; i < MOD5_SEQ; ++i)
    out[i] = (uint32_t)(uint8_t)text[i];
}

typedef struct {
  float lm_logits[LM_TOTAL_TOKENS * MOD5_VOCAB];
  uint32_t lm_targets[LM_TOTAL_TOKENS];
  et_eval5_sequence lm_seq;

  float mc_logits[MC_ITEM_COUNT][MC_CHOICES_PER_ITEM][MOD5_SEQ * MOD5_VOCAB];
  uint32_t mc_tokens[MC_ITEM_COUNT][MC_CHOICES_PER_ITEM][MOD5_SEQ];
  et_eval5_sequence mc_seqs[MC_ITEM_COUNT][MC_CHOICES_PER_ITEM];
  et_eval5_choice_item mc_items[MC_ITEM_COUNT];
} scored_model_outputs;

typedef struct {
  const et_kernel_runtime *runtime;
  const mod5_gqa_model *model;
  const token_window *eval_windows;
  scored_model_outputs *outputs;
} scoring_context;

static void score_mod5_model_callback(void *ctx_ptr, uint64_t *scoring_calls) {
  scoring_context *ctx = (scoring_context *)ctx_ptr;
  ++(*scoring_calls);

  /* 1. LM scoring across all 4 eval windows (15 next-token predictions each). */
  for (size_t d = 0u; d < EVAL_DOC_COUNT; ++d) {
    float window_logits[MOD5_SEQ * MOD5_VOCAB];
    mod5_forward_logits(ctx->runtime, ctx->model, ctx->eval_windows[d].tokens,
                        window_logits);
    for (size_t t = 0u; t < LM_TARGETS_PER_DOC; ++t) {
      const size_t row = d * LM_TARGETS_PER_DOC + t;
      memcpy(ctx->outputs->lm_logits + row * MOD5_VOCAB,
             window_logits + t * MOD5_VOCAB, MOD5_VOCAB * sizeof(float));
      ctx->outputs->lm_targets[row] = ctx->eval_windows[d].tokens[t + 1u];
    }
  }
  ctx->outputs->lm_seq = (et_eval5_sequence){
      .logits = ctx->outputs->lm_logits,
      .target_ids = ctx->outputs->lm_targets,
      .token_count = LM_TOTAL_TOKENS,
      .vocab_size = MOD5_VOCAB,
      .logit_count = LM_TOTAL_TOKENS * MOD5_VOCAB,
  };

  /* 2. MC scoring across all 4 items x 2 choices. */
  for (size_t i = 0u; i < MC_ITEM_COUNT; ++i) {
    for (size_t c = 0u; c < MC_CHOICES_PER_ITEM; ++c) {
      tokenize_t1_byte(k_mc_specs[i].choice_text[c],
                       ctx->outputs->mc_tokens[i][c]);
      mod5_forward_logits(ctx->runtime, ctx->model,
                          ctx->outputs->mc_tokens[i][c],
                          ctx->outputs->mc_logits[i][c]);
      const size_t clen = k_mc_specs[i].choice_len[c];
      ctx->outputs->mc_seqs[i][c] = (et_eval5_sequence){
          .logits = ctx->outputs->mc_logits[i][c] +
                    (MC_PROMPT_LEN - 1u) * MOD5_VOCAB,
          .target_ids = ctx->outputs->mc_tokens[i][c] + MC_PROMPT_LEN,
          .token_count = clen,
          .vocab_size = MOD5_VOCAB,
          .logit_count = clen * MOD5_VOCAB,
      };
    }
    /* Causal invariance: identical 12-token prefix yields identical prefix
     * logits across choices, while diverging continuation changes suffix rows. */
    CHECK(memcmp(ctx->outputs->mc_logits[i][0], ctx->outputs->mc_logits[i][1],
                 MC_PROMPT_LEN * MOD5_VOCAB * sizeof(float)) == 0);
    CHECK(memcmp(ctx->outputs->mc_logits[i][0] + MC_PROMPT_LEN * MOD5_VOCAB,
                 ctx->outputs->mc_logits[i][1] + MC_PROMPT_LEN * MOD5_VOCAB,
                 MOD5_VOCAB * sizeof(float)) != 0);

    ctx->outputs->mc_items[i] = (et_eval5_choice_item){
        .choices = ctx->outputs->mc_seqs[i],
        .choice_count = MC_CHOICES_PER_ITEM,
        .correct_index = k_mc_specs[i].correct_index,
    };
  }
}

static size_t probe_mc_winner(const et_eval5_choice_item *item,
                              uint32_t normalize_by_length) {
  size_t found = MC_CHOICES_PER_ITEM;
  for (size_t label = 0u; label < item->choice_count; ++label) {
    et_eval5_choice_item probe = *item;
    probe.correct_index = label;
    et_eval5_mc_metrics m;
    CHECK(et_eval5_score_mc(&probe, 1u, normalize_by_length, &m) ==
          ET_EVAL5_OK);
    if (m.correct_count == 1u) {
      CHECK(found == MC_CHOICES_PER_ITEM);
      found = label;
    }
  }
  CHECK(found < item->choice_count);
  return found;
}

/* =========================================================================
 * Audited Benchmark Pipeline:
 *   1. Binds tokenizer identity against both train and eval corpora.
 *   2. Runs EVAL5 contamination audit.
 *   3. Rejects BEFORE invoking score_cb (scoring_calls stays 0), leaves result
 *      untouched, and publishes no manifest on disk.
 *   4. On clean audit, invokes score_cb, runs et_eval5_run_benchmark, writes
 *      manifest atomically, and re-reads/verifies checksum.
 * ========================================================================= */
static et_eval5_status run_audited_mod5_benchmark(
    const et_eval5_benchmark_request *template_req, scoring_context *score_ctx,
    uint64_t *scoring_calls, const char *manifest_path,
    et_eval5_benchmark_result *out_result) {
  uint8_t bound_sha[ET_EVAL5_SHA256_BYTES];
  et_eval5_status st = et_eval5_bind_tokenizer_identity(
      template_req->tokenizer.fingerprint,
      template_req->tokenizer.fingerprint_length,
      template_req->tokenizer.vocab_size,
      template_req->train.tokenizer.fingerprint,
      template_req->train.tokenizer.fingerprint_length,
      template_req->train.tokenizer.vocab_size, bound_sha);
  if (st != ET_EVAL5_OK)
    return st;

  st = et_eval5_bind_tokenizer_identity(
      template_req->tokenizer.fingerprint,
      template_req->tokenizer.fingerprint_length,
      template_req->tokenizer.vocab_size,
      template_req->eval.tokenizer.fingerprint,
      template_req->eval.tokenizer.fingerprint_length,
      template_req->eval.tokenizer.vocab_size, bound_sha);
  if (st != ET_EVAL5_OK)
    return st;

  uint64_t bad_indices[EVAL_DOC_COUNT];
  et_eval5_contamination_summary pre_audit;
  st = et_eval5_audit_contamination(
      template_req->train.documents, template_req->train.document_count,
      template_req->eval.documents, template_req->eval.document_count,
      &template_req->contamination, bad_indices, COUNT(bad_indices),
      &pre_audit);
  if (st != ET_EVAL5_OK)
    return st;

  /* Only score live MOD5 GQA model after identity + contamination gates pass. */
  score_mod5_model_callback(score_ctx, scoring_calls);

  et_eval5_benchmark_request req = *template_req;
  req.lm_sequence = &score_ctx->outputs->lm_seq;
  req.lm_byte_count = LM_TOTAL_TOKENS;
  req.lm_sample_count = EVAL_DOC_COUNT;
  req.mc_items = score_ctx->outputs->mc_items;
  req.mc_item_count = MC_ITEM_COUNT;

  st = et_eval5_run_benchmark(&req, out_result);
  if (st != ET_EVAL5_OK)
    return st;

  st = et_eval5_manifest_write_atomic(manifest_path, &out_result->manifest);
  if (st != ET_EVAL5_OK)
    return st;

  et_eval5_manifest reloaded;
  st = et_eval5_manifest_read_file(manifest_path, &reloaded);
  if (st != ET_EVAL5_OK)
    return st;
  CHECK(memcmp(reloaded.manifest_sha256, out_result->manifest.manifest_sha256,
               ET_EVAL5_SHA256_BYTES) == 0);
  CHECK(memcmp(reloaded.checkpoint_sha256, req.checkpoint_sha256,
               ET_EVAL5_SHA256_BYTES) == 0);
  return ET_EVAL5_OK;
}

static void assert_file_not_exists(const char *path) {
  errno = 0;
  FILE *f = fopen(path, "rb");
  CHECK(f == NULL && errno == ENOENT);
}

/* =========================================================================
 * Negative Wire & IO5 Codec Verification (Zero Live Weight Mutation)
 * ========================================================================= */
static void verify_wire_and_codec_fail_closed(const mod5_gqa_model *baseline,
                                              const wire_envelope *f16_wire,
                                              const wire_envelope *bf16_wire,
                                              const wire_envelope *q8_wire) {
  mod5_gqa_model live = *baseline;
  mod5_gqa_model snapshot = *baseline;

  /* 1. Bad checksum (1-bit flip in payload with original digest). */
  const wire_envelope *envs[3] = {f16_wire, bf16_wire, q8_wire};
  const quant_format fmts[3] = {QUANT_FMT_F16, QUANT_FMT_BF16, QUANT_FMT_Q8_0};
  for (size_t e = 0u; e < 3u; ++e) {
    uint8_t *corrupted = (uint8_t *)malloc(envs[e]->size);
    CHECK(corrupted != NULL);
    memcpy(corrupted, envs[e]->bytes, envs[e]->size);
    corrupted[envs[e]->payload_offset + 7u] ^= 0x01u;

    wire_status st = (fmts[e] == QUANT_FMT_Q8_0)
                         ? deserialize_gguf_q8_0(corrupted, envs[e]->size,
                                                 envs[e]->sha256, &live)
                         : deserialize_safetensors(corrupted, envs[e]->size,
                                                   envs[e]->sha256, fmts[e],
                                                   &live);
    CHECK(st == WIRE_ERR_CHECKSUM);
    CHECK(memcmp(&live, &snapshot, sizeof(live)) == 0);

    /* 2. Truncated buffers (exact-1, half, tiny). */
    const size_t trunc_sizes[3] = {envs[e]->size - 1u, envs[e]->size / 2u, 4u};
    for (size_t t = 0u; t < 3u; ++t) {
      uint8_t trunc_sha[32];
      sha256_bytes(envs[e]->bytes, trunc_sizes[t], trunc_sha);
      st = (fmts[e] == QUANT_FMT_Q8_0)
               ? deserialize_gguf_q8_0(envs[e]->bytes, trunc_sizes[t],
                                       trunc_sha, &live)
               : deserialize_safetensors(envs[e]->bytes, trunc_sizes[t],
                                         trunc_sha, fmts[e], &live);
      CHECK(st == WIRE_ERR_TRUNCATED);
      CHECK(memcmp(&live, &snapshot, sizeof(live)) == 0);
    }

    /* 3. Non-finite wire payload with recomputed valid SHA-256 (proves IO5
     * codec itself rejects non-finite bits even past envelope checksum). */
    memcpy(corrupted, envs[e]->bytes, envs[e]->size);
    if (fmts[e] == QUANT_FMT_F16) {
      /* Inject F16 NaN (0x7e00) into late element of last tensor. */
      corrupted[envs[e]->size - 2u] = 0x00u;
      corrupted[envs[e]->size - 1u] = 0x7eu;
    } else if (fmts[e] == QUANT_FMT_BF16) {
      /* Inject BF16 +Inf (0x7f80) into late element of last tensor. */
      corrupted[envs[e]->size - 2u] = 0x80u;
      corrupted[envs[e]->size - 1u] = 0x7fu;
    } else {
      /* Inject F16 NaN (0x7e00) as block scale of the final Q8_0 block. */
      const size_t last_blk = envs[e]->size - ET_IO5_Q8_0_BLOCK_BYTES;
      corrupted[last_blk] = 0x00u;
      corrupted[last_blk + 1u] = 0x7eu;
    }
    uint8_t nan_sha[32];
    sha256_bytes(corrupted, envs[e]->size, nan_sha);
    st = (fmts[e] == QUANT_FMT_Q8_0)
             ? deserialize_gguf_q8_0(corrupted, envs[e]->size, nan_sha, &live)
             : deserialize_safetensors(corrupted, envs[e]->size, nan_sha,
                                       fmts[e], &live);
    CHECK(st == WIRE_ERR_CODEC);
    CHECK(memcmp(&live, &snapshot, sizeof(live)) == 0);
    free(corrupted);
  }

  /* 4. Corrupted format headers (recomputed SHA-256 -> parser rejects). */
  {
    /* Safetensors dtype tamper ("F16" -> "F32") via bounded header byte scan. */
    uint8_t *bad_st = (uint8_t *)malloc(f16_wire->size);
    CHECK(bad_st != NULL);
    memcpy(bad_st, f16_wire->bytes, f16_wire->size);
    CHECK(f16_wire->payload_offset > 8u &&
          f16_wire->payload_offset <= f16_wire->size);
    const size_t hdr_len = f16_wire->payload_offset - 8u;
    size_t match_off = hdr_len;
    for (size_t off = 0u; off + 3u <= hdr_len; ++off) {
      if (memcmp(bad_st + 8u + off, "F16", 3u) == 0) {
        match_off = off;
        break;
      }
    }
    CHECK(match_off < hdr_len);
    memcpy(bad_st + 8u + match_off, "F32", 3u);
    uint8_t bad_sha[32];
    sha256_bytes(bad_st, f16_wire->size, bad_sha);
    CHECK(deserialize_safetensors(bad_st, f16_wire->size, bad_sha,
                                  QUANT_FMT_F16, &live) == WIRE_ERR_FORMAT);
    CHECK(memcmp(&live, &snapshot, sizeof(live)) == 0);
    free(bad_st);

    /* GGUF magic tamper ("GGUF" -> "XGUF"). */
    uint8_t *bad_gguf = (uint8_t *)malloc(q8_wire->size);
    CHECK(bad_gguf != NULL);
    memcpy(bad_gguf, q8_wire->bytes, q8_wire->size);
    bad_gguf[0] = (uint8_t)'X';
    sha256_bytes(bad_gguf, q8_wire->size, bad_sha);
    CHECK(deserialize_gguf_q8_0(bad_gguf, q8_wire->size, bad_sha, &live) ==
          WIRE_ERR_FORMAT);
    CHECK(memcmp(&live, &snapshot, sizeof(live)) == 0);

    /* GGUF version tamper (3 -> 2). */
    memcpy(bad_gguf, q8_wire->bytes, q8_wire->size);
    put_le32(bad_gguf + 4u, 2u);
    sha256_bytes(bad_gguf, q8_wire->size, bad_sha);
    CHECK(deserialize_gguf_q8_0(bad_gguf, q8_wire->size, bad_sha, &live) ==
          WIRE_ERR_FORMAT);
    CHECK(memcmp(&live, &snapshot, sizeof(live)) == 0);
    free(bad_gguf);
  }

  /* 5. Direct IO5 codec sentinel failure atomicity (non-finite, length, alias). */
  {
    uint8_t dst_sentinel[32u * 4u];
    uint8_t dst_before[32u * 4u];
    memset(dst_sentinel, 0xa5, sizeof(dst_sentinel));
    memcpy(dst_before, dst_sentinel, sizeof(dst_before));

    uint8_t bad_f16[32u * 2u];
    memset(bad_f16, 0, sizeof(bad_f16));
    bad_f16[62u] = 0x00u;
    bad_f16[63u] = 0x7cu; /* +Inf in last element */
    CHECK(et_io5_decode_f16(bad_f16, sizeof(bad_f16), dst_sentinel,
                            sizeof(dst_sentinel), 32u) ==
          ET_IO5_QUANT_ERR_NONFINITE);
    CHECK(memcmp(dst_sentinel, dst_before, sizeof(dst_sentinel)) == 0);

    uint8_t bad_bf16[32u * 2u];
    memset(bad_bf16, 0, sizeof(bad_bf16));
    bad_bf16[62u] = 0xc0u;
    bad_bf16[63u] = 0x7fu; /* NaN in last element */
    CHECK(et_io5_decode_bf16(bad_bf16, sizeof(bad_bf16), dst_sentinel,
                             sizeof(dst_sentinel), 32u) ==
          ET_IO5_QUANT_ERR_NONFINITE);
    CHECK(memcmp(dst_sentinel, dst_before, sizeof(dst_sentinel)) == 0);

    uint8_t bad_q8[ET_IO5_Q8_0_BLOCK_BYTES];
    memset(bad_q8, 0, sizeof(bad_q8));
    bad_q8[0] = 0x00u;
    bad_q8[1] = 0x7cu; /* +Inf scale */
    CHECK(et_io5_dequantize_q8_0(bad_q8, sizeof(bad_q8), dst_sentinel,
                                 sizeof(dst_sentinel), 32u) ==
          ET_IO5_QUANT_ERR_NONFINITE);
    CHECK(memcmp(dst_sentinel, dst_before, sizeof(dst_sentinel)) == 0);

    CHECK(et_io5_dequantize_q8_0(bad_q8, sizeof(bad_q8) - 1u, dst_sentinel,
                                 sizeof(dst_sentinel), 32u) ==
          ET_IO5_QUANT_ERR_INVALID_LENGTH);
    CHECK(memcmp(dst_sentinel, dst_before, sizeof(dst_sentinel)) == 0);

    size_t dummy_bytes = 0u;
    CHECK(et_io5_q8_0_byte_size(33u, &dummy_bytes) ==
          ET_IO5_QUANT_ERR_INVALID_LENGTH);
    CHECK(et_io5_decode_f16(dst_sentinel, 64u, dst_sentinel, 128u, 32u) ==
          ET_IO5_QUANT_ERR_ALIAS);
    CHECK(memcmp(dst_sentinel, dst_before, sizeof(dst_sentinel)) == 0);
  }
}

/* =========================================================================
 * Negative EVAL5 Contamination & Tokenizer Identity Checks
 * ========================================================================= */
static void verify_eval5_fail_closed(
    const et_eval5_benchmark_request *clean_template,
    scoring_context *score_ctx, const char *out_dir) {
  char path[1024];

  /* Helper sentinel check on et_eval5_benchmark_result */
  et_eval5_benchmark_result res;
  unsigned char res_before[sizeof(res)];

  /* 1. Exact-document contamination (eval[2] == train[1]). */
  {
    et_eval5_document bad_eval[EVAL_DOC_COUNT];
    memcpy(bad_eval, clean_template->eval.documents, sizeof(bad_eval));
    bad_eval[2] = clean_template->train.documents[1];

    et_eval5_benchmark_request req = *clean_template;
    req.eval.documents = bad_eval;
    sha256_docs(bad_eval, EVAL_DOC_COUNT, req.eval.dataset_sha256);

    uint64_t bad_idx[EVAL_DOC_COUNT] = {99u, 99u, 99u, 99u};
    et_eval5_contamination_summary sum;
    CHECK(et_eval5_audit_contamination(
              req.train.documents, req.train.document_count, req.eval.documents,
              req.eval.document_count, &req.contamination, bad_idx,
              COUNT(bad_idx), &sum) == ET_EVAL5_ERR_CONTAMINATED);
    CHECK(sum.exact_doc_matches == 1u && sum.contaminated_documents == 1u &&
          bad_idx[0] == 2u);

    int n = snprintf(path, sizeof(path), "%s/blocked_exact.manifest", out_dir);
    CHECK(n > 0 && (size_t)n < sizeof(path));
    memset(&res, 0xa5, sizeof(res));
    memcpy(res_before, &res, sizeof(res));
    uint64_t calls = 0u;
    CHECK(run_audited_mod5_benchmark(&req, score_ctx, &calls, path, &res) ==
          ET_EVAL5_ERR_CONTAMINATED);
    CHECK(calls == 0u);
    CHECK(memcmp(&res, res_before, sizeof(res)) == 0);
    assert_file_not_exists(path);

    /* Direct et_eval5_run_benchmark with NULL metrics must STILL return
     * ET_EVAL5_ERR_CONTAMINATED before inspecting metrics. */
    et_eval5_benchmark_request poisoned = req;
    poisoned.lm_sequence = NULL;
    poisoned.mc_items = NULL;
    CHECK(et_eval5_run_benchmark(&poisoned, &res) == ET_EVAL5_ERR_CONTAMINATED);
    CHECK(memcmp(&res, res_before, sizeof(res)) == 0);
  }

  /* 2. N-gram-only contamination (eval[1] shares "RAIN-DOC-00": 11 tokens /
   *    8 matching 4-grams with train[0], not an exact doc match). */
  {
    static const char ngram_text[MOD5_SEQ + 1] = "zz_RAIN-DOC-00_w";
    uint32_t ngram_tokens[MOD5_SEQ];
    tokenize_t1_byte(ngram_text, ngram_tokens);
    et_eval5_document bad_eval[EVAL_DOC_COUNT];
    memcpy(bad_eval, clean_template->eval.documents, sizeof(bad_eval));
    bad_eval[1] = (et_eval5_document){(const uint8_t *)ngram_text, MOD5_SEQ,
                                      ngram_tokens, MOD5_SEQ};

    et_eval5_benchmark_request req = *clean_template;
    req.eval.documents = bad_eval;
    sha256_docs(bad_eval, EVAL_DOC_COUNT, req.eval.dataset_sha256);

    uint64_t bad_idx[EVAL_DOC_COUNT] = {99u, 99u, 99u, 99u};
    et_eval5_contamination_summary sum;
    CHECK(et_eval5_audit_contamination(
              req.train.documents, req.train.document_count, req.eval.documents,
              req.eval.document_count, &req.contamination, bad_idx,
              COUNT(bad_idx), &sum) == ET_EVAL5_ERR_CONTAMINATED);
    CHECK(sum.exact_doc_matches == 0u && sum.ngram_contaminated_docs == 1u &&
          sum.matched_eval_ngrams == 8u && sum.contaminated_documents == 1u &&
          bad_idx[0] == 1u);

    int n = snprintf(path, sizeof(path), "%s/blocked_ngram.manifest", out_dir);
    CHECK(n > 0 && (size_t)n < sizeof(path));
    memset(&res, 0xa5, sizeof(res));
    memcpy(res_before, &res, sizeof(res));
    uint64_t calls = 0u;
    CHECK(run_audited_mod5_benchmark(&req, score_ctx, &calls, path, &res) ==
          ET_EVAL5_ERR_CONTAMINATED);
    CHECK(calls == 0u);
    CHECK(memcmp(&res, res_before, sizeof(res)) == 0);
    assert_file_not_exists(path);

    et_eval5_benchmark_request poisoned = req;
    poisoned.lm_sequence = NULL;
    poisoned.mc_items = NULL;
    CHECK(et_eval5_run_benchmark(&poisoned, &res) == ET_EVAL5_ERR_CONTAMINATED);
    CHECK(memcmp(&res, res_before, sizeof(res)) == 0);
  }

  /* 3. Combined exact-doc + n-gram contamination (eval[0] exact, eval[3] n-gram). */
  {
    static const char ngram_text2[MOD5_SEQ + 1] = "yy_RAIN-DOC-02_v";
    uint32_t ngram_tokens2[MOD5_SEQ];
    tokenize_t1_byte(ngram_text2, ngram_tokens2);
    et_eval5_document bad_eval[EVAL_DOC_COUNT];
    memcpy(bad_eval, clean_template->eval.documents, sizeof(bad_eval));
    bad_eval[0] = clean_template->train.documents[0];
    bad_eval[3] = (et_eval5_document){(const uint8_t *)ngram_text2, MOD5_SEQ,
                                      ngram_tokens2, MOD5_SEQ};

    et_eval5_benchmark_request req = *clean_template;
    req.eval.documents = bad_eval;
    sha256_docs(bad_eval, EVAL_DOC_COUNT, req.eval.dataset_sha256);

    uint64_t bad_idx[EVAL_DOC_COUNT] = {99u, 99u, 99u, 99u};
    et_eval5_contamination_summary sum;
    CHECK(et_eval5_audit_contamination(
              req.train.documents, req.train.document_count, req.eval.documents,
              req.eval.document_count, &req.contamination, bad_idx,
              COUNT(bad_idx), &sum) == ET_EVAL5_ERR_CONTAMINATED);
    CHECK(sum.exact_doc_matches == 1u && sum.ngram_contaminated_docs == 2u &&
          sum.contaminated_documents == 2u && bad_idx[0] == 0u &&
          bad_idx[1] == 3u);

    int n = snprintf(path, sizeof(path), "%s/blocked_both.manifest", out_dir);
    CHECK(n > 0 && (size_t)n < sizeof(path));
    memset(&res, 0xa5, sizeof(res));
    memcpy(res_before, &res, sizeof(res));
    uint64_t calls = 0u;
    CHECK(run_audited_mod5_benchmark(&req, score_ctx, &calls, path, &res) ==
          ET_EVAL5_ERR_CONTAMINATED);
    CHECK(calls == 0u);
    CHECK(memcmp(&res, res_before, sizeof(res)) == 0);
    assert_file_not_exists(path);

    et_eval5_benchmark_request poisoned = req;
    poisoned.lm_sequence = NULL;
    poisoned.mc_items = NULL;
    CHECK(et_eval5_run_benchmark(&poisoned, &res) == ET_EVAL5_ERR_CONTAMINATED);
    CHECK(memcmp(&res, res_before, sizeof(res)) == 0);
  }

  /* 4. Tokenizer fingerprint mismatch (eval corpus digest differs). */
  {
    uint8_t mismatched_fp[sizeof(k_t1_fingerprint)];
    memcpy(mismatched_fp, k_t1_fingerprint, sizeof(mismatched_fp));
    mismatched_fp[sizeof(k_t1_fingerprint) - 2u] = (uint8_t)'5';

    et_eval5_benchmark_request req = *clean_template;
    req.eval.tokenizer.fingerprint = mismatched_fp;

    int n =
        snprintf(path, sizeof(path), "%s/blocked_tokenizer.manifest", out_dir);
    CHECK(n > 0 && (size_t)n < sizeof(path));
    memset(&res, 0xa5, sizeof(res));
    memcpy(res_before, &res, sizeof(res));
    uint64_t calls = 0u;
    CHECK(run_audited_mod5_benchmark(&req, score_ctx, &calls, path, &res) ==
          ET_EVAL5_ERR_IDENTITY);
    CHECK(calls == 0u);
    CHECK(memcmp(&res, res_before, sizeof(res)) == 0);
    assert_file_not_exists(path);

    et_eval5_benchmark_request poisoned = req;
    poisoned.lm_sequence = NULL;
    poisoned.mc_items = NULL;
    CHECK(et_eval5_run_benchmark(&poisoned, &res) == ET_EVAL5_ERR_IDENTITY);
    CHECK(memcmp(&res, res_before, sizeof(res)) == 0);
  }

  /* 5. Tokenizer vocab_size mismatch on train corpus. */
  {
    et_eval5_benchmark_request req = *clean_template;
    req.train.tokenizer.vocab_size = MOD5_VOCAB + 1u;

    int n = snprintf(path, sizeof(path), "%s/blocked_vocab.manifest", out_dir);
    CHECK(n > 0 && (size_t)n < sizeof(path));
    memset(&res, 0xa5, sizeof(res));
    memcpy(res_before, &res, sizeof(res));
    uint64_t calls = 0u;
    CHECK(run_audited_mod5_benchmark(&req, score_ctx, &calls, path, &res) ==
          ET_EVAL5_ERR_IDENTITY);
    CHECK(calls == 0u);
    CHECK(memcmp(&res, res_before, sizeof(res)) == 0);
    assert_file_not_exists(path);

    et_eval5_benchmark_request poisoned = req;
    poisoned.lm_sequence = NULL;
    poisoned.mc_items = NULL;
    CHECK(et_eval5_run_benchmark(&poisoned, &res) == ET_EVAL5_ERR_IDENTITY);
    CHECK(memcmp(&res, res_before, sizeof(res)) == 0);
  }
}

static void verify_manifest_tamper_rejected(const char *manifest_path,
                                            const char *out_dir) {
  FILE *src = fopen(manifest_path, "rb");
  CHECK(src != NULL);
  char buf[ET_EVAL5_MANIFEST_MAX_BYTES + 1u];
  const size_t n = fread(buf, 1u, sizeof(buf), src);
  CHECK(n > 64u && n <= ET_EVAL5_MANIFEST_MAX_BYTES && feof(src) &&
        !ferror(src));
  buf[n] = '\0';
  CHECK(fclose(src) == 0);

  /* Flip a character in the suite name while leaving checksum untouched. */
  char *pos = strstr(buf, "wave5-eval5-io5-mod5");
  CHECK(pos != NULL);
  pos[0] = 'X';

  char bad_path[1024];
  int pn =
      snprintf(bad_path, sizeof(bad_path), "%s/tampered.manifest", out_dir);
  CHECK(pn > 0 && (size_t)pn < sizeof(bad_path));
  FILE *dst = fopen(bad_path, "wb");
  CHECK(dst != NULL && fwrite(buf, 1u, n, dst) == n && fclose(dst) == 0);

  et_eval5_manifest parsed;
  unsigned char before[sizeof(parsed)];
  memset(&parsed, 0x5a, sizeof(parsed));
  memcpy(before, &parsed, sizeof(parsed));
  CHECK(et_eval5_manifest_read_file(bad_path, &parsed) ==
        ET_EVAL5_ERR_CHECKSUM);
  CHECK(memcmp(&parsed, before, sizeof(parsed)) == 0);
}

/* =========================================================================
 * Comparison metrics between F32 baseline and quantized model
 * ========================================================================= */
typedef struct {
  double max_weight_err;
  double max_logit_err;
  double lm_nll_delta;
  double lm_ppl_delta;
  size_t raw_mc_agree;
  size_t norm_mc_agree;
} quant_comparison;

static double compute_max_abs_diff(const float *a, const float *b, size_t n) {
  double best = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    const double d = fabs((double)a[i] - (double)b[i]);
    if (d > best)
      best = d;
  }
  return best;
}

static void format_hex8(const uint8_t digest[32], char out[17]) {
  static const char hex[] = "0123456789abcdef";
  for (size_t i = 0u; i < 8u; ++i) {
    out[2u * i] = hex[(digest[i] >> 4u) & 0xfu];
    out[2u * i + 1u] = hex[digest[i] & 0xfu];
  }
  out[16] = '\0';
}

int main(int argc, char **argv) {
  CHECK(argc == 2);
  const char *out_dir = argv[1];

  CHECK(et_io5_quant_abi_version() ==
        ((ET_IO5_QUANT_ABI_MAJOR << 16u) | ET_IO5_QUANT_ABI_MINOR));

  et_kernel_runtime *runtime = create_mod5_runtime();

  /* 1. Initialize deterministic F32 MOD5 GQA model. */
  mod5_gqa_model model_f32;
  init_mod5_model(&model_f32);
  uint8_t f32_sha256[32];
  sha256_bytes(&model_f32, sizeof(model_f32), f32_sha256);

  /* 2. Serialize & round-trip through ALL IO5 quantized representations:
   *    - F16 safetensors (et_io5_encode_f16 / et_io5_decode_f16)
   *    - BF16 safetensors (et_io5_encode_bf16 / et_io5_decode_bf16)
   *    - Q8_0 GGUF v3 (et_io5_quantize_q8_0 / et_io5_dequantize_q8_0) */
  wire_envelope f16_wire = serialize_safetensors(&model_f32, QUANT_FMT_F16);
  wire_envelope bf16_wire = serialize_safetensors(&model_f32, QUANT_FMT_BF16);
  wire_envelope q8_wire = serialize_gguf_q8_0(&model_f32);

  mod5_gqa_model model_f16, model_bf16, model_q8;
  CHECK(deserialize_safetensors(f16_wire.bytes, f16_wire.size, f16_wire.sha256,
                                QUANT_FMT_F16, &model_f16) == WIRE_OK);
  CHECK(deserialize_safetensors(bf16_wire.bytes, bf16_wire.size,
                                bf16_wire.sha256, QUANT_FMT_BF16,
                                &model_bf16) == WIRE_OK);
  CHECK(deserialize_gguf_q8_0(q8_wire.bytes, q8_wire.size, q8_wire.sha256,
                              &model_q8) == WIRE_OK);

  /* 3. Verify explicit fail-closed rejection on corrupted/truncated wire &
   *    non-finite/malformed codec payloads with zero live weight mutation. */
  verify_wire_and_codec_fail_closed(&model_f32, &f16_wire, &bf16_wire,
                                    &q8_wire);

  /* 4. Prepare T1 byte-tokenized clean train & eval corpora. */
  token_window train_windows[TRAIN_DOC_COUNT];
  token_window eval_windows[EVAL_DOC_COUNT];
  et_eval5_document train_docs[TRAIN_DOC_COUNT];
  et_eval5_document eval_docs[EVAL_DOC_COUNT];

  for (size_t i = 0u; i < TRAIN_DOC_COUNT; ++i) {
    tokenize_t1_byte(k_train_texts[i], train_windows[i].tokens);
    train_docs[i] = (et_eval5_document){(const uint8_t *)k_train_texts[i],
                                        MOD5_SEQ, train_windows[i].tokens,
                                        MOD5_SEQ};
  }
  for (size_t i = 0u; i < EVAL_DOC_COUNT; ++i) {
    tokenize_t1_byte(k_eval_texts[i], eval_windows[i].tokens);
    eval_docs[i] = (et_eval5_document){(const uint8_t *)k_eval_texts[i],
                                       MOD5_SEQ, eval_windows[i].tokens,
                                       MOD5_SEQ};
  }

  const et_eval5_tokenizer_identity t1_id = {
      .fingerprint = k_t1_fingerprint,
      .fingerprint_length = sizeof(k_t1_fingerprint) - 1u,
      .vocab_size = MOD5_VOCAB,
  };

  et_eval5_benchmark_request base_req = {
      .suite = "wave5-eval5-io5-mod5",
      .task = "gqa-lm-mc-quant",
      .split = "validation.v1",
      .context_length = MOD5_SEQ,
      .max_samples = EVAL_DOC_COUNT,
      .contamination =
          {
              .ngram_mode = ET_EVAL5_NGRAM_TOKENS,
              .ngram_order = 4u,
              .forbid_exact_match = 1u,
              .min_ngram_overlap = 0.25,
              .max_allowed_rate = 0.0,
          },
      .tokenizer = t1_id,
      .train = {train_docs, TRAIN_DOC_COUNT, t1_id, {0}},
      .eval = {eval_docs, EVAL_DOC_COUNT, t1_id, {0}},
      .checkpoint_sha256 = {0},
      .metric_mask = ET_EVAL5_METRIC_LM | ET_EVAL5_METRIC_MC,
      .mc_normalize_by_length = 0u,
  };
  sha256_docs(train_docs, TRAIN_DOC_COUNT, base_req.train.dataset_sha256);
  sha256_docs(eval_docs, EVAL_DOC_COUNT, base_req.eval.dataset_sha256);

  /* 5. Run clean contamination-audited benchmarks across F32, F16, BF16, Q8_0
   *    in BOTH raw MC (normalize=0) and length-normalized MC (normalize=1). */
  const char *variant_names[4] = {"F32", "F16", "BF16", "Q8_0"};
  const mod5_gqa_model *models[4] = {&model_f32, &model_f16, &model_bf16,
                                     &model_q8};
  const uint8_t *ckpt_digests[4] = {f32_sha256, f16_wire.sha256,
                                    bf16_wire.sha256, q8_wire.sha256};

  scored_model_outputs *outputs =
      (scored_model_outputs *)calloc(4u, sizeof(scored_model_outputs));
  CHECK(outputs != NULL);
  et_eval5_benchmark_result raw_results[4];
  et_eval5_benchmark_result norm_results[4];
  size_t raw_winners[4][MC_ITEM_COUNT];
  size_t norm_winners[4][MC_ITEM_COUNT];

  for (size_t v = 0u; v < 4u; ++v) {
    scoring_context sctx = {runtime, models[v], eval_windows, &outputs[v]};
    et_eval5_benchmark_request req = base_req;
    memcpy(req.checkpoint_sha256, ckpt_digests[v], 32u);

    char raw_path[1024], norm_path[1024];
    int rn = snprintf(raw_path, sizeof(raw_path), "%s/mod5_%s_raw.manifest",
                      out_dir, variant_names[v]);
    int nn = snprintf(norm_path, sizeof(norm_path), "%s/mod5_%s_norm.manifest",
                      out_dir, variant_names[v]);
    CHECK(rn > 0 && (size_t)rn < sizeof(raw_path));
    CHECK(nn > 0 && (size_t)nn < sizeof(norm_path));

    req.mc_normalize_by_length = 0u;
    uint64_t calls = 0u;
    CHECK(run_audited_mod5_benchmark(&req, &sctx, &calls, raw_path,
                                     &raw_results[v]) == ET_EVAL5_OK);
    CHECK(calls == 1u);
    CHECK(raw_results[v].manifest.audit.contaminated_documents == 0u);
    CHECK(raw_results[v].manifest.audit.exact_doc_matches == 0u);
    CHECK(raw_results[v].manifest.audit.ngram_contaminated_docs == 0u);
    CHECK(raw_results[v].manifest.lm.token_count == LM_TOTAL_TOKENS);
    CHECK(raw_results[v].manifest.mc.total_count == MC_ITEM_COUNT);

    req.mc_normalize_by_length = 1u;
    CHECK(run_audited_mod5_benchmark(&req, &sctx, &calls, norm_path,
                                     &norm_results[v]) == ET_EVAL5_OK);
    CHECK(calls == 2u);
    CHECK(norm_results[v].manifest.lm.total_nll ==
          raw_results[v].manifest.lm.total_nll);
    CHECK(norm_results[v].manifest.lm.perplexity ==
          raw_results[v].manifest.lm.perplexity);
    CHECK(memcmp(raw_results[v].manifest.manifest_sha256,
                 norm_results[v].manifest.manifest_sha256,
                 ET_EVAL5_SHA256_BYTES) != 0);

    for (size_t i = 0u; i < MC_ITEM_COUNT; ++i) {
      raw_winners[v][i] = probe_mc_winner(&outputs[v].mc_items[i], 0u);
      norm_winners[v][i] = probe_mc_winner(&outputs[v].mc_items[i], 1u);
    }

    if (v == 0u) {
      verify_manifest_tamper_rejected(raw_path, out_dir);
    }
  }

  /* Verify raw vs length-normalized MC scoring differs on at least one item
   * (proving both MC modes are live and non-degenerate). */
  int mode_distinction = 0;
  for (size_t i = 0u; i < MC_ITEM_COUNT; ++i) {
    if (raw_winners[0][i] != norm_winners[0][i])
      mode_distinction = 1;
  }
  CHECK(mode_distinction == 1);

  /* 6. Compare F16, BF16, and Q8_0 against F32 baseline with strict bounds. */
  const double max_w_bounds[4] = {0.0, 1e-3, 6e-3, 8e-3};
  const double max_l_bounds[4] = {0.0, 2e-2, 1.5e-1, 2.5e-1};
  const double max_nll_bounds[4] = {0.0, 5e-3, 5e-2, 5e-2};
  quant_comparison cmp[4];
  memset(cmp, 0, sizeof(cmp));

  for (size_t v = 1u; v < 4u; ++v) {
    cmp[v].max_weight_err = compute_max_abs_diff(
        (const float *)models[0], (const float *)models[v], TOTAL_PARAMS);
    cmp[v].max_logit_err = compute_max_abs_diff(
        outputs[0].lm_logits, outputs[v].lm_logits,
        LM_TOTAL_TOKENS * MOD5_VOCAB);
    cmp[v].lm_nll_delta = fabs(raw_results[v].manifest.lm.mean_nll -
                               raw_results[0].manifest.lm.mean_nll);
    cmp[v].lm_ppl_delta = fabs(raw_results[v].manifest.lm.perplexity -
                               raw_results[0].manifest.lm.perplexity);

    for (size_t i = 0u; i < MC_ITEM_COUNT; ++i) {
      if (raw_winners[v][i] == raw_winners[0][i])
        ++cmp[v].raw_mc_agree;
      if (norm_winners[v][i] == norm_winners[0][i])
        ++cmp[v].norm_mc_agree;
    }

    if (!(cmp[v].max_weight_err > 0.0 &&
          cmp[v].max_weight_err <= max_w_bounds[v]) ||
        !(cmp[v].max_logit_err > 0.0 &&
          cmp[v].max_logit_err <= max_l_bounds[v]) ||
        !(cmp[v].lm_nll_delta <= max_nll_bounds[v]) ||
        cmp[v].raw_mc_agree != MC_ITEM_COUNT ||
        cmp[v].norm_mc_agree != MC_ITEM_COUNT) {
      fprintf(stderr,
              "DIAG %s: w_err=%.6e (bound %.6e) logit_err=%.6e (bound %.6e) "
              "nll_delta=%.6e (bound %.6e) mc_raw=%zu/%d mc_norm=%zu/%d\n",
              variant_names[v], cmp[v].max_weight_err, max_w_bounds[v],
              cmp[v].max_logit_err, max_l_bounds[v], cmp[v].lm_nll_delta,
              max_nll_bounds[v], cmp[v].raw_mc_agree, MC_ITEM_COUNT,
              cmp[v].norm_mc_agree, MC_ITEM_COUNT);
      exit(EXIT_FAILURE);
    }
  }
  /* F16 (10-bit mantissa) must have strictly smaller weight error than BF16 (7-bit). */
  CHECK(cmp[1].max_weight_err < cmp[2].max_weight_err);

  /* 7. Negative EVAL5 contamination & tokenizer mismatch checks (fail-closed
   *    before scoring, scoring_calls == 0, result untouched, no manifest). */
  {
    scoring_context neg_ctx = {runtime, &model_f32, eval_windows, &outputs[0]};
    et_eval5_benchmark_request neg_template = base_req;
    memcpy(neg_template.checkpoint_sha256, f32_sha256, 32u);
    verify_eval5_fail_closed(&neg_template, &neg_ctx, out_dir);
  }

  /* 8. Emit deterministic structured witness summary. */
  char mhex[4][17];
  for (size_t v = 0u; v < 4u; ++v)
    format_hex8(raw_results[v].manifest.manifest_sha256, mhex[v]);

  printf("MOD5-GQA baseline F32: params=%d lm_mean_nll=%.9f lm_ppl=%.9f "
         "mc_raw=%" PRIu64 "/%" PRIu64 " mc_norm=%" PRIu64 "/%" PRIu64
         " manifest=%s\n",
         TOTAL_PARAMS, raw_results[0].manifest.lm.mean_nll,
         raw_results[0].manifest.lm.perplexity,
         raw_results[0].manifest.mc.correct_count,
         raw_results[0].manifest.mc.total_count,
         norm_results[0].manifest.mc.correct_count,
         norm_results[0].manifest.mc.total_count, mhex[0]);

  for (size_t v = 1u; v < 4u; ++v) {
    printf("IO5-%s wire=%zuB max_w_err=%.6e max_logit_err=%.6e "
           "nll_delta=%.6e ppl_delta=%.6e mc_agree_raw=%zu/%d "
           "mc_agree_norm=%zu/%d manifest=%s\n",
           variant_names[v],
           v == 1u ? f16_wire.size : (v == 2u ? bf16_wire.size : q8_wire.size),
           cmp[v].max_weight_err, cmp[v].max_logit_err, cmp[v].lm_nll_delta,
           cmp[v].lm_ppl_delta, cmp[v].raw_mc_agree, MC_ITEM_COUNT,
           cmp[v].norm_mc_agree, MC_ITEM_COUNT, mhex[v]);
  }

  printf("EVAL5-NEGATIVES: exact_doc_blocked=1 ngram_blocked=1 "
         "combined_blocked=1 tokenizer_fp_blocked=1 vocab_mismatch_blocked=1 "
         "scoring_calls=0 manifest_tamper_blocked=1 wire_corrupt_zero_mut=1\n");

  printf("EVAL5-IO5-QUANT-MOD5-PASS: formats=F32,F16,BF16,Q8_0 "
         "params=%d lm_tokens=%d mc_items=%d "
         "w_err=%.6e/%.6e/%.6e logit_err=%.6e/%.6e/%.6e "
         "nll_delta=%.6e/%.6e/%.6e mc_agree=4/4\n",
         TOTAL_PARAMS, LM_TOTAL_TOKENS, MC_ITEM_COUNT, cmp[1].max_weight_err,
         cmp[2].max_weight_err, cmp[3].max_weight_err, cmp[1].max_logit_err,
         cmp[2].max_logit_err, cmp[3].max_logit_err, cmp[1].lm_nll_delta,
         cmp[2].lm_nll_delta, cmp[3].lm_nll_delta);

  free(outputs);
  free(f16_wire.bytes);
  free(bf16_wire.bytes);
  free(q8_wire.bytes);
  et_kernel_runtime_destroy(runtime);
  return EXIT_SUCCESS;
}
