#include "eshkol_transformer/constrained_beam_abi.h"
#include "eshkol_transformer/mod5_primitives_abi.h"
#include "eshkol_transformer/paged_kv_abi.h"
#include "eshkol_transformer/t2_bpe_trainer_abi.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#define ARRAY_COUNT(a) (sizeof(a) / sizeof((a)[0]))
#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

enum {
  MAX_SEQ = 8,
  WIDTH = 16,
  Q_HEADS = 4,
  KV_HEADS = 2,
  HEAD_DIM = 4,
  KV_WIDTH = KV_HEADS * HEAD_DIM,
  GQA_GROUP = Q_HEADS / KV_HEADS,
  BLOCK_SIZE = 2,
  MAX_BLOCKS_PER_SEQ = MAX_SEQ / BLOCK_SIZE,
  POOL_BLOCKS = 12,
  POOL_MAX_SEQS = 12,
  POOL_FLOATS = POOL_BLOCKS * 1 * 2 * KV_HEADS * BLOCK_SIZE * HEAD_DIM,
  TIGHT_BLOCKS = 2,
  TIGHT_FLOATS = TIGHT_BLOCKS * 1 * 2 * KV_HEADS * BLOCK_SIZE * HEAD_DIM,
  VOCAB = 260,
  NUM_BEAMS = 3,
  PROMPT_LEN = 3,
  MAX_NEW_TOKENS = 5,
  MOD5_ELEMENTS = MAX_SEQ * WIDTH,
  MOD5_KV_ELEMENTS = MAX_SEQ * KV_WIDTH
};

typedef struct mod5_lm {
  float embedding[VOCAB][WIDTH];
  float wq[WIDTH * WIDTH];
  float wk[KV_WIDTH * WIDTH];
  float wv[KV_WIDTH * WIDTH];
  float wo[WIDTH * WIDTH];
  float wgate[WIDTH * WIDTH];
  float wup[WIDTH * WIDTH];
  float wdown[WIDTH * WIDTH];
  float gamma1[WIDTH];
  float gamma2[WIDTH];
  float lm_head[VOCAB][WIDTH];
  float lm_bias[VOCAB];
} mod5_lm;

typedef struct beam_prefix {
  uint32_t tokens[MAX_SEQ];
  size_t len;
  double log_prob;
} beam_prefix;

typedef struct pool_snapshot {
  et_paged_kv_stats stats;
  uint32_t active_count;
  uint32_t seq_ids[NUM_BEAMS];
  uint32_t seq_lens[NUM_BEAMS];
  uint32_t num_blocks[NUM_BEAMS];
  uint32_t block_tables[NUM_BEAMS][MAX_BLOCKS_PER_SEQ];
  uint32_t refcounts[POOL_BLOCKS];
  float storage[POOL_FLOATS];
} pool_snapshot;

/* ---- MOD5 K1 runtime helpers ---- */

static const et_kernel_provider_v1 *resolve_mod5(void *ctx,
                                                 const char *symbol) {
  (void)ctx;
  return strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0
             ? et_mod5_kernel_provider_v1()
             : NULL;
}

static et_kernel_runtime *discover_mod5(void) {
  et_kernel_runtime *runtime = NULL;
  et_kernel_error err;
  CHECK(et_kernel_runtime_discover(resolve_mod5, NULL, &runtime, &err) == 0);
  CHECK(runtime != NULL);
  return runtime;
}

static et_kernel_tensor_view_v1
make_view(void *data, const char *dtype, size_t rank, const uint64_t *shape) {
  size_t bytes = strcmp(dtype, "i64") == 0    ? sizeof(int64_t)
                 : strcmp(dtype, "bool") == 0 ? sizeof(uint8_t)
                                              : sizeof(float);
  for (size_t d = 0; d < rank; ++d)
    bytes *= shape[d];
  return (et_kernel_tensor_view_v1){
      sizeof(et_kernel_tensor_view_v1), data, bytes, dtype, "cpu",
      ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR, 0u,   rank,  shape};
}

static void dispatch_mod5(const et_kernel_runtime *runtime, const char *cap,
                          const et_kernel_request_v1 *req, size_t ni,
                          const void *in, size_t no, void *out) {
  const size_t stride = sizeof(et_kernel_tensor_view_v1);
  const et_kernel_call_v1 call = {sizeof(call), cap,         req, ni, stride,
                                  ni * stride,  in,          no,  stride,
                                  no * stride,  out};
  et_kernel_error err;
  if (et_kernel_runtime_dispatch(runtime, &call, &err) != 0) {
    fprintf(stderr, "MOD5 dispatch failed (%s %u/%u): %s\n", err.operation,
            err.category, err.code, err.message);
    exit(EXIT_FAILURE);
  }
}

static void mod5_rmsnorm(const et_kernel_runtime *runtime, float *x,
                         float *gamma, float *y) {
  static const uint64_t shape[3] = {1u, MAX_SEQ, WIDTH};
  static const uint64_t gshape[1] = {WIDTH};
  float eps = 0.125f;
  const et_kernel_request_v1 req = {
      sizeof(req), "rmsnorm.forward", "f32", "cpu", 3u, shape, 1u, {0}};
  const et_kernel_tensor_view_v1 in[3] = {
      make_view(x, "f32", 3u, shape),
      make_view(gamma, "f32", 1u, gshape),
      make_view(&eps, "f32", 0u, NULL),
  };
  et_kernel_tensor_view_v1 out[1] = {make_view(y, "f32", 3u, shape)};
  dispatch_mod5(runtime, "kernel.rmsnorm", &req, 3u, in, 1u, out);
}

static void mod5_swiglu(const et_kernel_runtime *runtime, float *gate,
                        float *up, float *y) {
  static const uint64_t shape[3] = {1u, MAX_SEQ, WIDTH};
  const et_kernel_request_v1 req = {
      sizeof(req), "swiglu.forward", "f32", "cpu", 3u, shape, 1u, {0}};
  const et_kernel_tensor_view_v1 in[2] = {
      make_view(gate, "f32", 3u, shape),
      make_view(up, "f32", 3u, shape),
  };
  et_kernel_tensor_view_v1 out[1] = {make_view(y, "f32", 3u, shape)};
  dispatch_mod5(runtime, "kernel.swiglu", &req, 2u, in, 1u, out);
}

static void mod5_dense_gqa_attention(const et_kernel_runtime *runtime,
                                     const float q_tok[MOD5_ELEMENTS],
                                     const float k_tok[MOD5_KV_ELEMENTS],
                                     const float v_tok[MOD5_KV_ELEMENTS],
                                     float attn_out[MOD5_ELEMENTS]) {
  static const uint64_t shape[6] = {1u,      Q_HEADS, KV_HEADS,
                                    MAX_SEQ, MAX_SEQ, HEAD_DIM};
  static const uint64_t q_shape[4] = {1u, Q_HEADS, MAX_SEQ, HEAD_DIM};
  static const uint64_t kv_shape[4] = {1u, KV_HEADS, MAX_SEQ, HEAD_DIM};
  static const uint64_t pos_shape[2] = {1u, MAX_SEQ};
  static const uint64_t mask_shape[3] = {1u, MAX_SEQ, MAX_SEQ};
  static const uint64_t slopes_shape[1] = {Q_HEADS};

  float q_packed[MOD5_ELEMENTS];
  float k_packed[MOD5_KV_ELEMENTS];
  float v_packed[MOD5_KV_ELEMENTS];
  float y_packed[MOD5_ELEMENTS];
  int64_t q_pos[MAX_SEQ];
  int64_t k_pos[MAX_SEQ];
  uint8_t mask[MAX_SEQ * MAX_SEQ];
  float slopes[Q_HEADS] = {0.0f, 0.0f, 0.0f, 0.0f};
  int64_t window = MAX_SEQ;

  for (size_t t = 0; t < MAX_SEQ; ++t) {
    q_pos[t] = (int64_t)t;
    k_pos[t] = (int64_t)t;
    for (size_t k = 0; k < MAX_SEQ; ++k)
      mask[t * MAX_SEQ + k] = (uint8_t)(k <= t ? 1u : 0u);
    for (size_t h = 0; h < Q_HEADS; ++h) {
      for (size_t d = 0; d < HEAD_DIM; ++d)
        q_packed[(h * MAX_SEQ + t) * HEAD_DIM + d] =
            q_tok[(t * Q_HEADS + h) * HEAD_DIM + d];
    }
    for (size_t h = 0; h < KV_HEADS; ++h) {
      for (size_t d = 0; d < HEAD_DIM; ++d) {
        k_packed[(h * MAX_SEQ + t) * HEAD_DIM + d] =
            k_tok[(t * KV_HEADS + h) * HEAD_DIM + d];
        v_packed[(h * MAX_SEQ + t) * HEAD_DIM + d] =
            v_tok[(t * KV_HEADS + h) * HEAD_DIM + d];
      }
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
      make_view(q_packed, "f32", 4u, q_shape),
      make_view(k_packed, "f32", 4u, kv_shape),
      make_view(v_packed, "f32", 4u, kv_shape),
      make_view(q_pos, "i64", 2u, pos_shape),
      make_view(k_pos, "i64", 2u, pos_shape),
      make_view(mask, "bool", 3u, mask_shape),
      make_view(slopes, "f32", 1u, slopes_shape),
      make_view(&window, "i64", 0u, NULL),
  };
  et_kernel_tensor_view_v1 out[1] = {make_view(y_packed, "f32", 4u, q_shape)};
  dispatch_mod5(runtime, "kernel.variant-attention", &req, 8u, in, 1u, out);

  for (size_t t = 0; t < MAX_SEQ; ++t) {
    for (size_t h = 0; h < Q_HEADS; ++h) {
      for (size_t d = 0; d < HEAD_DIM; ++d)
        attn_out[(t * Q_HEADS + h) * HEAD_DIM + d] =
            y_packed[(h * MAX_SEQ + t) * HEAD_DIM + d];
    }
  }
}

static void linear_rows(const float *x, size_t rows, const float *w,
                        size_t out_dim, float *y) {
  for (size_t r = 0; r < rows; ++r) {
    for (size_t o = 0; o < out_dim; ++o) {
      float sum = 0.0f;
      for (size_t i = 0; i < WIDTH; ++i)
        sum += x[r * WIDTH + i] * w[o * WIDTH + i];
      y[r * out_dim + o] = sum;
    }
  }
}

static void project_lm_head(const mod5_lm *m, const float hidden[WIDTH],
                            float logits[VOCAB]) {
  for (size_t v = 0; v < VOCAB; ++v) {
    float s = m->lm_bias[v];
    for (size_t d = 0; d < WIDTH; ++d)
      s += hidden[d] * m->lm_head[v][d];
    CHECK(isfinite(s));
    logits[v] = s;
  }
}

static void init_model(mod5_lm *m, uint32_t merged_ab, uint32_t eos_id) {
  memset(m, 0, sizeof(*m));
  for (uint32_t tok = 0; tok < VOCAB; ++tok) {
    for (size_t d = 0; d < WIDTH; ++d) {
      const int e = (int)((tok * (d + 5u) + d * 11u + tok / 7u) % 29u) - 14;
      const int h = (int)((tok * (d + 3u) + d * 7u + tok / 5u) % 23u) - 11;
      m->embedding[tok][d] = (float)e * 0x1p-4f;
      m->lm_head[tok][d] = (float)h * 0x1p-5f;
    }
  }
  for (size_t i = 0; i < WIDTH * WIDTH; ++i) {
    m->wq[i] = (float)((int)((i * 13u + 3u) % 31u) - 15) * 0x1p-5f;
    m->wo[i] = (float)((int)((i * 17u + 5u) % 29u) - 14) * 0x1p-6f;
    m->wgate[i] = (float)((int)((i * 19u + 7u) % 27u) - 13) * 0x1p-6f;
    m->wup[i] = (float)((int)((i * 23u + 11u) % 25u) - 12) * 0x1p-6f;
    m->wdown[i] = (float)((int)((i * 29u + 13u) % 23u) - 11) * 0x1p-6f;
  }
  for (size_t i = 0; i < KV_WIDTH * WIDTH; ++i) {
    m->wk[i] = (float)((int)((i * 31u + 1u) % 31u) - 15) * 0x1p-5f;
    m->wv[i] = (float)((int)((i * 37u + 9u) % 29u) - 14) * 0x1p-5f;
  }
  for (size_t d = 0; d < WIDTH; ++d) {
    m->gamma1[d] = 1.0f + (float)((int)(d % 5u) - 2) * 0x1p-4f;
    m->gamma2[d] = 1.0f + (float)((int)((d + 2u) % 5u) - 2) * 0x1p-4f;
  }

  /* Make forbidden prompt byte 'x' and premature EOS dominate raw logits so
   * CD5 byte-DFA masking actively enforces grammar admissibility on every step.
   * Keep clear margins among grammar tokens so dense and paged paths cannot
   * diverge on tie boundaries while still driving real branching, pruning,
   * merged-token completion, and split-token CoW divergence. */
  m->lm_bias['x'] = 14.0f;
  m->lm_bias[eos_id] = 10.0f;
  m->lm_bias[merged_ab] = 2.4f;
  m->lm_bias['a'] = 2.0f;
  m->lm_bias['d'] = -1.6f;
  m->lm_bias['b'] = 1.8f;
  m->lm_bias['c'] = -0.2f;
  m->lm_bias['1'] = 1.4f;
  m->lm_bias['2'] = 0.8f;
}

/* Full-prefix dense MOD5 GQA forward for one beam prefix (recomputes every
 * prefix position from scratch without any KV cache). */
static void dense_forward_prefix(const et_kernel_runtime *runtime, mod5_lm *m,
                                 const uint32_t *tokens, size_t len,
                                 float logits[VOCAB],
                                 float last_attn_out[WIDTH]) {
  CHECK(len >= 1u && len <= MAX_SEQ);
  float x[MOD5_ELEMENTS] = {0};
  float norm1[MOD5_ELEMENTS] = {0};
  float q[MOD5_ELEMENTS] = {0};
  float k[MOD5_KV_ELEMENTS] = {0};
  float v[MOD5_KV_ELEMENTS] = {0};
  float attn[MOD5_ELEMENTS] = {0};
  float proj[MOD5_ELEMENTS] = {0};
  float res[MOD5_ELEMENTS] = {0};
  float norm2[MOD5_ELEMENTS] = {0};
  float gate[MOD5_ELEMENTS] = {0};
  float up[MOD5_ELEMENTS] = {0};
  float glu[MOD5_ELEMENTS] = {0};
  float ff[MOD5_ELEMENTS] = {0};
  float out[MOD5_ELEMENTS] = {0};

  for (size_t t = 0; t < len; ++t) {
    CHECK(tokens[t] < VOCAB);
    memcpy(x + t * WIDTH, m->embedding[tokens[t]], WIDTH * sizeof(float));
  }

  mod5_rmsnorm(runtime, x, m->gamma1, norm1);
  linear_rows(norm1, MAX_SEQ, m->wq, WIDTH, q);
  linear_rows(norm1, MAX_SEQ, m->wk, KV_WIDTH, k);
  linear_rows(norm1, MAX_SEQ, m->wv, KV_WIDTH, v);
  mod5_dense_gqa_attention(runtime, q, k, v, attn);
  linear_rows(attn, MAX_SEQ, m->wo, WIDTH, proj);
  for (size_t i = 0; i < MOD5_ELEMENTS; ++i)
    res[i] = x[i] + proj[i];
  mod5_rmsnorm(runtime, res, m->gamma2, norm2);
  linear_rows(norm2, MAX_SEQ, m->wgate, WIDTH, gate);
  linear_rows(norm2, MAX_SEQ, m->wup, WIDTH, up);
  mod5_swiglu(runtime, gate, up, glu);
  linear_rows(glu, MAX_SEQ, m->wdown, WIDTH, ff);
  for (size_t i = 0; i < MOD5_ELEMENTS; ++i)
    out[i] = res[i] + ff[i];

  const size_t last = len - 1u;
  if (last_attn_out != NULL)
    memcpy(last_attn_out, attn + last * WIDTH, WIDTH * sizeof(float));
  project_lm_head(m, out + last * WIDTH, logits);
}

/* Single-token incremental MOD5 GQA forward routed through PKV5 paged causal
 * attention. Returns ET_PAGED_KV_OK on success or propagates PKV5 errors
 * (such as ET_PAGED_KV_ERR_OOM_BLOCKS) without touching caller logits. */
static et_paged_kv_status
paged_forward_token(const et_kernel_runtime *runtime, mod5_lm *m,
                    et_paged_kv_pool *pool, uint32_t seq_id, uint32_t token_id,
                    float logits_or_null[VOCAB],
                    float attn_out_or_null[WIDTH]) {
  CHECK(token_id < VOCAB);
  float x_pad[MOD5_ELEMENTS] = {0};
  float norm1_pad[MOD5_ELEMENTS] = {0};
  float q_tok[WIDTH];
  float k_tok[KV_WIDTH];
  float v_tok[KV_WIDTH];
  float attn_tok[WIDTH];

  memcpy(x_pad, m->embedding[token_id], WIDTH * sizeof(float));
  mod5_rmsnorm(runtime, x_pad, m->gamma1, norm1_pad);
  linear_rows(norm1_pad, 1u, m->wq, WIDTH, q_tok);
  linear_rows(norm1_pad, 1u, m->wk, KV_WIDTH, k_tok);
  linear_rows(norm1_pad, 1u, m->wv, KV_WIDTH, v_tok);

  const et_paged_kv_status app =
      et_paged_kv_append_token(pool, seq_id, k_tok, v_tok);
  if (app != ET_PAGED_KV_OK)
    return app;

  const float scale = 1.0f / sqrtf((float)HEAD_DIM);
  const et_paged_kv_status att = et_paged_kv_decode_attention_v1(
      pool, seq_id, 0u, Q_HEADS, scale, q_tok, attn_tok);
  if (att != ET_PAGED_KV_OK)
    return att;

  if (attn_out_or_null != NULL)
    memcpy(attn_out_or_null, attn_tok, sizeof(attn_tok));
  if (logits_or_null == NULL)
    return ET_PAGED_KV_OK;

  float proj_tok[WIDTH];
  float res_pad[MOD5_ELEMENTS] = {0};
  float norm2_pad[MOD5_ELEMENTS] = {0};
  float gate_pad[MOD5_ELEMENTS] = {0};
  float up_pad[MOD5_ELEMENTS] = {0};
  float glu_pad[MOD5_ELEMENTS] = {0};
  float ff_tok[WIDTH];
  float out_tok[WIDTH];

  linear_rows(attn_tok, 1u, m->wo, WIDTH, proj_tok);
  for (size_t d = 0; d < WIDTH; ++d)
    res_pad[d] = x_pad[d] + proj_tok[d];
  mod5_rmsnorm(runtime, res_pad, m->gamma2, norm2_pad);
  linear_rows(norm2_pad, 1u, m->wgate, WIDTH, gate_pad);
  linear_rows(norm2_pad, 1u, m->wup, WIDTH, up_pad);
  mod5_swiglu(runtime, gate_pad, up_pad, glu_pad);
  linear_rows(glu_pad, 1u, m->wdown, WIDTH, ff_tok);
  for (size_t d = 0; d < WIDTH; ++d)
    out_tok[d] = res_pad[d] + ff_tok[d];

  project_lm_head(m, out_tok, logits_or_null);
  return ET_PAGED_KV_OK;
}

/* ---- Snapshot & invariant checkers ---- */

static void capture_pool_snapshot(const et_paged_kv_pool *pool,
                                  const uint32_t *seq_ids,
                                  uint32_t active_count,
                                  const float storage[POOL_FLOATS],
                                  pool_snapshot *snap) {
  memset(snap, 0, sizeof(*snap));
  snap->active_count = active_count;
  CHECK(active_count <= NUM_BEAMS);
  CHECK(et_paged_kv_stats_get(pool, &snap->stats) == ET_PAGED_KV_OK);
  for (uint32_t i = 0; i < active_count; ++i) {
    snap->seq_ids[i] = seq_ids[i];
    CHECK(et_paged_kv_seq_len(pool, seq_ids[i], &snap->seq_lens[i]) ==
          ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_block_table(pool, seq_ids[i], snap->block_tables[i],
                                      MAX_BLOCKS_PER_SEQ,
                                      &snap->num_blocks[i]) == ET_PAGED_KV_OK);
  }
  for (uint32_t b = 0; b < POOL_BLOCKS; ++b)
    CHECK(et_paged_kv_block_refcount(pool, b, &snap->refcounts[b]) ==
          ET_PAGED_KV_OK);
  memcpy(snap->storage, storage, sizeof(snap->storage));
}

static void verify_pool_accounting(const et_paged_kv_pool *pool,
                                   const uint32_t *seq_ids,
                                   uint32_t active_count,
                                   uint32_t expected_seq_len) {
  et_paged_kv_stats stats;
  CHECK(et_paged_kv_stats_get(pool, &stats) == ET_PAGED_KV_OK);
  CHECK(stats.total_blocks == POOL_BLOCKS);
  CHECK(stats.active_seqs == active_count);
  CHECK(stats.used_blocks + stats.free_blocks == stats.total_blocks);

  uint32_t expected_refs[POOL_BLOCKS] = {0};
  for (uint32_t i = 0; i < active_count; ++i) {
    uint32_t len = 0u;
    uint32_t blocks[MAX_BLOCKS_PER_SEQ] = {0};
    uint32_t nblocks = 0u;
    CHECK(et_paged_kv_seq_len(pool, seq_ids[i], &len) == ET_PAGED_KV_OK);
    CHECK(len == expected_seq_len);
    CHECK(et_paged_kv_seq_block_table(pool, seq_ids[i], blocks,
                                      MAX_BLOCKS_PER_SEQ,
                                      &nblocks) == ET_PAGED_KV_OK);
    CHECK(nblocks == (len + BLOCK_SIZE - 1u) / BLOCK_SIZE);
    for (uint32_t lb = 0; lb < nblocks; ++lb) {
      CHECK(blocks[lb] < POOL_BLOCKS);
      expected_refs[blocks[lb]] += 1u;
    }
  }

  uint32_t used = 0u;
  uint32_t shared = 0u;
  for (uint32_t b = 0; b < POOL_BLOCKS; ++b) {
    uint32_t rc = 0u;
    CHECK(et_paged_kv_block_refcount(pool, b, &rc) == ET_PAGED_KV_OK);
    CHECK(rc == expected_refs[b]);
    if (rc > 0u)
      used += 1u;
    if (rc > 1u)
      shared += 1u;
  }
  CHECK(stats.used_blocks == used);
  CHECK(stats.shared_blocks == shared);
  CHECK(stats.free_blocks == POOL_BLOCKS - used);
}

static void read_active_beams(const et_beam_state_v1 *beam,
                              beam_prefix out[NUM_BEAMS], uint32_t *out_count) {
  const uint32_t count = et_beam_active_count_v1(beam);
  CHECK(count <= NUM_BEAMS);
  *out_count = count;
  for (uint32_t i = 0; i < count; ++i) {
    memset(&out[i], 0, sizeof(out[i]));
    CHECK(et_beam_get_active_beam_v1(beam, i, out[i].tokens, MAX_SEQ,
                                     &out[i].len, &out[i].log_prob) ==
          ET_BEAM_OK);
  }
}

static uint16_t replay_dfa_trace(const et_cd_vocab_index *index,
                                 uint16_t start_state, const uint32_t *tokens,
                                 size_t total_len, size_t prompt_len,
                                 bool expect_finished,
                                 uint16_t out_states[MAX_NEW_TOKENS + 1u]) {
  uint16_t state = start_state;
  size_t k = 0u;
  out_states[k++] = state;
  for (size_t t = prompt_len; t < total_len; ++t) {
    uint16_t next = ET_CD_DEAD_STATE;
    uint32_t finished = 0u;
    CHECK(et_cd_advance_token_v1(index, state, tokens[t], &next, &finished) ==
          ET_CD_OK);
    const bool is_last = (t + 1u == total_len);
    CHECK(finished == (uint32_t)(expect_finished && is_last ? 1u : 0u));
    state = next;
    out_states[k++] = state;
  }
  return state;
}

static uint32_t find_parent_index(const beam_prefix *old_beams,
                                  uint32_t old_count,
                                  const beam_prefix *child) {
  for (uint32_t p = 0; p < old_count; ++p) {
    if (child->len == old_beams[p].len + 1u &&
        memcmp(child->tokens, old_beams[p].tokens,
               old_beams[p].len * sizeof(uint32_t)) == 0) {
      return p;
    }
  }
  fprintf(stderr, "failed to match child beam to parent prefix\n");
  exit(EXIT_FAILURE);
}

static et_cd_vocab_index *build_vocab_index(const et_cd_dfa *dfa,
                                            const et_t2_bpe_model *tok,
                                            uint32_t eos_id) {
  uint8_t storage[VOCAB][ET_T2_BPE_MAX_TOKEN_BYTES];
  const uint8_t *spellings[VOCAB];
  size_t lengths[VOCAB];
  for (uint32_t id = 0; id < VOCAB; ++id) {
    CHECK(et_t2_bpe_token_bytes(tok, id, storage[id], sizeof(storage[id]),
                                &lengths[id]) == ET_T2_BPE_OK);
    spellings[id] = storage[id];
  }
  et_cd_vocab_index *index = NULL;
  CHECK(et_cd_vocab_index_build(dfa, spellings, lengths, VOCAB, eos_id,
                                &index) == ET_CD_OK);
  return index;
}

static bool vectors_differ(const float *a, const float *b, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (fabsf(a[i] - b[i]) > 1e-5f)
      return true;
  }
  return false;
}

/* Dedicated tight-pool CoW OOM test: 2 physical blocks, 3-token prompt fills
 * block 0 + partial block 1 (free_blocks == 0), fork s0 -> s1, append into
 * shared partial block 1 -> ET_PAGED_KV_ERR_OOM_BLOCKS with zero mutation of
 * pool storage/refcounts/block tables/companion beam state, then release s0
 * and retry append cleanly in place. */
static void run_tight_cow_oom_test(const et_kernel_runtime *runtime, mod5_lm *m,
                                   const uint32_t prompt[PROMPT_LEN],
                                   const et_paged_kv_prefix_context_v1 *ctx,
                                   const et_beam_config_v1 *beam_cfg) {
  const et_paged_kv_config tight_cfg = {.num_blocks = TIGHT_BLOCKS,
                                        .num_layers = 1u,
                                        .num_kv_heads = KV_HEADS,
                                        .block_size = BLOCK_SIZE,
                                        .head_dim = HEAD_DIM,
                                        .max_seqs = 4u,
                                        .max_blocks_per_seq = TIGHT_BLOCKS,
                                        .reserved = 0u};
  float tight_storage[TIGHT_FLOATS] = {0};
  size_t needed = 0u;
  CHECK(et_paged_kv_pool_float_count(&tight_cfg, &needed) == ET_PAGED_KV_OK &&
        needed == TIGHT_FLOATS);
  et_paged_kv_pool *pool = NULL;
  CHECK(et_paged_kv_create_with_prefix_context_v1(
            &tight_cfg, ctx, tight_storage, needed, &pool) == ET_PAGED_KV_OK);

  uint32_t s0 = 0u, s1 = 0u;
  CHECK(et_paged_kv_seq_alloc(pool, &s0) == ET_PAGED_KV_OK);
  for (size_t t = 0; t < PROMPT_LEN; ++t) {
    CHECK(paged_forward_token(runtime, m, pool, s0, prompt[t], NULL, NULL) ==
          ET_PAGED_KV_OK);
  }
  CHECK(et_paged_kv_seq_fork(pool, s0, &s1) == ET_PAGED_KV_OK);

  et_paged_kv_stats before_stats;
  CHECK(et_paged_kv_stats_get(pool, &before_stats) == ET_PAGED_KV_OK);
  CHECK(before_stats.used_blocks == TIGHT_BLOCKS &&
        before_stats.free_blocks == 0u && before_stats.shared_blocks == 2u &&
        before_stats.cow_copies == 0u);

  uint32_t s0_tbl_before[TIGHT_BLOCKS], s1_tbl_before[TIGHT_BLOCKS];
  uint32_t s0_nb = 0u, s1_nb = 0u;
  uint32_t rc_before[TIGHT_BLOCKS];
  CHECK(et_paged_kv_seq_block_table(pool, s0, s0_tbl_before, TIGHT_BLOCKS,
                                    &s0_nb) == ET_PAGED_KV_OK &&
        s0_nb == 2u);
  CHECK(et_paged_kv_seq_block_table(pool, s1, s1_tbl_before, TIGHT_BLOCKS,
                                    &s1_nb) == ET_PAGED_KV_OK &&
        s1_nb == 2u);
  for (uint32_t b = 0; b < TIGHT_BLOCKS; ++b) {
    CHECK(et_paged_kv_block_refcount(pool, b, &rc_before[b]) ==
          ET_PAGED_KV_OK);
    CHECK(rc_before[b] == 2u);
  }
  float storage_before[TIGHT_FLOATS];
  memcpy(storage_before, tight_storage, sizeof(storage_before));

  et_beam_state_v1 *companion =
      (et_beam_state_v1 *)calloc(1u, sizeof(et_beam_state_v1));
  et_beam_state_v1 *companion_saved =
      (et_beam_state_v1 *)calloc(1u, sizeof(et_beam_state_v1));
  CHECK(companion != NULL && companion_saved != NULL);
  CHECK(et_beam_init_v1(companion, beam_cfg, prompt, PROMPT_LEN) == ET_BEAM_OK);
  memcpy(companion_saved, companion, sizeof(*companion));

  float unused_logits[VOCAB];
  memset(unused_logits, 0x5A, sizeof(unused_logits));
  float logits_guard[VOCAB];
  memcpy(logits_guard, unused_logits, sizeof(logits_guard));

  /* Appending to s1 requires CoW on shared partial block 1, but free_blocks ==
   * 0. Must fail atomically with ET_PAGED_KV_ERR_OOM_BLOCKS. */
  CHECK(paged_forward_token(runtime, m, pool, s1, 'a', unused_logits, NULL) ==
        ET_PAGED_KV_ERR_OOM_BLOCKS);
  CHECK(memcmp(unused_logits, logits_guard, sizeof(unused_logits)) == 0);
  CHECK(memcmp(companion, companion_saved, sizeof(*companion)) == 0);

  et_paged_kv_stats after_stats;
  uint32_t s0_tbl_after[TIGHT_BLOCKS], s1_tbl_after[TIGHT_BLOCKS];
  uint32_t s0_len = 0u, s1_len = 0u;
  uint32_t rc_after[TIGHT_BLOCKS];
  CHECK(et_paged_kv_stats_get(pool, &after_stats) == ET_PAGED_KV_OK);
  CHECK(memcmp(&before_stats, &after_stats, sizeof(before_stats)) == 0);
  CHECK(et_paged_kv_seq_len(pool, s0, &s0_len) == ET_PAGED_KV_OK &&
        s0_len == PROMPT_LEN);
  CHECK(et_paged_kv_seq_len(pool, s1, &s1_len) == ET_PAGED_KV_OK &&
        s1_len == PROMPT_LEN);
  CHECK(et_paged_kv_seq_block_table(pool, s0, s0_tbl_after, TIGHT_BLOCKS,
                                    &s0_nb) == ET_PAGED_KV_OK &&
        memcmp(s0_tbl_before, s0_tbl_after, sizeof(s0_tbl_before)) == 0);
  CHECK(et_paged_kv_seq_block_table(pool, s1, s1_tbl_after, TIGHT_BLOCKS,
                                    &s1_nb) == ET_PAGED_KV_OK &&
        memcmp(s1_tbl_before, s1_tbl_after, sizeof(s1_tbl_before)) == 0);
  for (uint32_t b = 0; b < TIGHT_BLOCKS; ++b) {
    CHECK(et_paged_kv_block_refcount(pool, b, &rc_after[b]) == ET_PAGED_KV_OK);
    CHECK(rc_after[b] == rc_before[b]);
  }
  CHECK(memcmp(tight_storage, storage_before, sizeof(storage_before)) == 0);

  /* Recovery: release sibling s0 so s1 owns partial block 1 exclusively, then
   * retry append cleanly without needing an extra physical block. */
  CHECK(et_paged_kv_seq_free(pool, s0) == ET_PAGED_KV_OK);
  uint32_t rc_post_free = 0u;
  CHECK(et_paged_kv_block_refcount(pool, s1_tbl_before[1], &rc_post_free) ==
            ET_PAGED_KV_OK &&
        rc_post_free == 1u);
  CHECK(paged_forward_token(runtime, m, pool, s1, 'a', unused_logits, NULL) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_len(pool, s1, &s1_len) == ET_PAGED_KV_OK &&
        s1_len == PROMPT_LEN + 1u);
  CHECK(et_paged_kv_seq_free(pool, s1) == ET_PAGED_KV_OK);

  CHECK(et_paged_kv_stats_get(pool, &after_stats) == ET_PAGED_KV_OK);
  CHECK(after_stats.active_seqs == 0u && after_stats.used_blocks == 0u &&
        after_stats.free_blocks == TIGHT_BLOCKS &&
        after_stats.shared_blocks == 0u && after_stats.cow_copies == 0u);
  for (uint32_t b = 0; b < TIGHT_BLOCKS; ++b) {
    uint32_t rc = 99u;
    CHECK(et_paged_kv_block_refcount(pool, b, &rc) == ET_PAGED_KV_OK &&
          rc == 0u);
  }

  free(companion);
  free(companion_saved);
  et_paged_kv_destroy(pool);
}

int main(void) {
  et_kernel_runtime *runtime = discover_mod5();

  /* 1. Train native T2 BPE vocabulary (260 IDs: 256 bytes + "ab" + BOS/EOS/PAD). */
  const uint8_t corpus[] = {'a', 'b', 'a', 'b', 'a', 'b'};
  const et_t2_bpe_document doc = {corpus, sizeof(corpus)};
  const et_t2_bpe_train_config train_cfg = {
      VOCAB, 2u,
      ET_T2_BPE_SPECIAL_BOS | ET_T2_BPE_SPECIAL_EOS | ET_T2_BPE_SPECIAL_PAD};
  et_t2_bpe_model *tokenizer = NULL;
  et_t2_bpe_info tok_info;
  CHECK(et_t2_bpe_train(&doc, 1u, &train_cfg, &tokenizer) == ET_T2_BPE_OK);
  CHECK(et_t2_bpe_get_info(tokenizer, &tok_info) == ET_T2_BPE_OK);
  CHECK(tok_info.vocab_size == VOCAB && tok_info.merge_count == 1u);

  const uint8_t ab_bytes[2] = {'a', 'b'};
  uint32_t merged_ab = 0u;
  size_t encoded = 0u;
  CHECK(et_t2_bpe_encode(tokenizer, ab_bytes, sizeof(ab_bytes), &merged_ab, 1u,
                         &encoded) == ET_T2_BPE_OK &&
        encoded == 1u);
  CHECK(merged_ab >= ET_T2_BPE_BASE_VOCAB_SIZE && merged_ab < tok_info.bos_id);

  const uint8_t prompt_bytes[PROMPT_LEN] = {'x', 'y', 'z'};
  uint32_t prompt[PROMPT_LEN];
  CHECK(et_t2_bpe_encode(tokenizer, prompt_bytes, sizeof(prompt_bytes), prompt,
                         PROMPT_LEN, &encoded) == ET_T2_BPE_OK &&
        encoded == PROMPT_LEN);

  /* 2. Compile deterministic multi-byte choice DFA and bind to 260-ID T2 vocab. */
  const uint8_t c_ab1[] = {'a', 'b', '1'};
  const uint8_t c_ab2[] = {'a', 'b', '2'};
  const uint8_t c_ac1d[] = {'a', 'c', '1', 'd'};
  const uint8_t c_da1[] = {'d', 'a', '1'};
  const uint8_t *choices[] = {c_ab1, c_ab2, c_ac1d, c_da1};
  const size_t choice_lens[] = {sizeof(c_ab1), sizeof(c_ab2), sizeof(c_ac1d),
                                sizeof(c_da1)};
  et_cd_dfa *dfa = NULL;
  CHECK(et_cd_dfa_compile_literal_choices(choices, choice_lens,
                                          ARRAY_COUNT(choices), &dfa) ==
        ET_CD_OK);
  et_cd_vocab_index *index = build_vocab_index(dfa, tokenizer, tok_info.eos_id);
  et_cd_vocab_index_info idx_info;
  CHECK(et_cd_vocab_index_info_get(index, &idx_info) == ET_CD_OK);
  CHECK(idx_info.vocab_size == VOCAB &&
        idx_info.eos_token_id == tok_info.eos_id);

  /* 3. Initialize deterministic MOD5 GQA model (4Q / 2KV, width 16, head_dim 4). */
  mod5_lm *model = (mod5_lm *)calloc(1u, sizeof(mod5_lm));
  CHECK(model != NULL);
  init_model(model, merged_ab, tok_info.eos_id);

  /* 4. Create single-producer PKV5 pool (block_size = 2) with explicit context. */
  et_paged_kv_prefix_context_v1 prefix_ctx;
  for (uint32_t i = 0; i < ET_PAGED_KV_HASH_BYTES; ++i) {
    prefix_ctx.model[i] = (uint8_t)(0x10u + i);
    prefix_ctx.tokenizer[i] = (uint8_t)(0x40u + i);
    prefix_ctx.producer_config[i] = (uint8_t)(0x80u + i);
  }
  const et_paged_kv_config pool_cfg = {.num_blocks = POOL_BLOCKS,
                                       .num_layers = 1u,
                                       .num_kv_heads = KV_HEADS,
                                       .block_size = BLOCK_SIZE,
                                       .head_dim = HEAD_DIM,
                                       .max_seqs = POOL_MAX_SEQS,
                                       .max_blocks_per_seq = MAX_BLOCKS_PER_SEQ,
                                       .reserved = 0u};
  size_t pool_floats = 0u;
  CHECK(et_paged_kv_pool_float_count(&pool_cfg, &pool_floats) ==
            ET_PAGED_KV_OK &&
        pool_floats == POOL_FLOATS);
  float *pool_storage = (float *)calloc(POOL_FLOATS, sizeof(float));
  CHECK(pool_storage != NULL);
  et_paged_kv_pool *pool = NULL;
  CHECK(et_paged_kv_create_with_prefix_context_v1(
            &pool_cfg, &prefix_ctx, pool_storage, pool_floats, &pool) ==
        ET_PAGED_KV_OK);

  /* 5. Initialize paged and independent dense constrained beam states. */
  const et_beam_config_v1 beam_cfg = {.struct_size = sizeof(beam_cfg),
                                      .num_beams = NUM_BEAMS,
                                      .vocab_size = VOCAB,
                                      .eos_token_id = tok_info.eos_id,
                                      .max_new_tokens = MAX_NEW_TOKENS,
                                      .min_new_tokens = 0u,
                                      .no_repeat_ngram_size = 0u,
                                      .early_stopping = 1u,
                                      .reserved = 0u,
                                      .length_penalty = 0.0,
                                      .repetition_penalty = 1.0};
  et_beam_state_v1 *paged_beam =
      (et_beam_state_v1 *)calloc(1u, sizeof(et_beam_state_v1));
  et_beam_state_v1 *dense_beam =
      (et_beam_state_v1 *)calloc(1u, sizeof(et_beam_state_v1));
  CHECK(paged_beam != NULL && dense_beam != NULL);
  CHECK(et_beam_init_v1(paged_beam, &beam_cfg, prompt, PROMPT_LEN) ==
        ET_BEAM_OK);
  CHECK(et_beam_init_v1(dense_beam, &beam_cfg, prompt, PROMPT_LEN) ==
        ET_BEAM_OK);

  /* 6. Prefill shared 3-token prompt (1 full block B0 + 1 partial tail B1). */
  uint32_t active_seqs[NUM_BEAMS] = {0};
  CHECK(et_paged_kv_seq_alloc(pool, &active_seqs[0]) == ET_PAGED_KV_OK);
  float paged_logits[NUM_BEAMS * VOCAB] = {0};
  float dense_logits[NUM_BEAMS * VOCAB] = {0};
  float paged_attn[WIDTH] = {0};
  float dense_attn[WIDTH] = {0};
  for (size_t t = 0; t < PROMPT_LEN; ++t) {
    const bool last = (t + 1u == PROMPT_LEN);
    CHECK(paged_forward_token(runtime, model, pool, active_seqs[0], prompt[t],
                              last ? paged_logits : NULL,
                              last ? paged_attn : NULL) == ET_PAGED_KV_OK);
  }

  /* Register full prompt prefix block 0 in the single-producer prefix cache. */
  et_paged_kv_prefix_key_v1 prefix_key_b0;
  CHECK(et_paged_kv_hash_token_block_with_context_v1(
            &prefix_ctx, NULL, prompt, BLOCK_SIZE, &prefix_key_b0) ==
        ET_PAGED_KV_OK);
  /* Legacy untagged registration must be rejected on a context-bound pool. */
  CHECK(et_paged_kv_prefix_cache_register(pool, active_seqs[0], 0u,
                                          prefix_key_b0.digest) ==
        ET_PAGED_KV_ERR_STATE);
  CHECK(et_paged_kv_prefix_cache_register_with_context_v1(
            pool, active_seqs[0], 0u, &prefix_key_b0) == ET_PAGED_KV_OK);

  uint32_t prompt_blocks[MAX_BLOCKS_PER_SEQ] = {0};
  uint32_t prompt_nblocks = 0u;
  CHECK(et_paged_kv_seq_block_table(pool, active_seqs[0], prompt_blocks,
                                    MAX_BLOCKS_PER_SEQ, &prompt_nblocks) ==
            ET_PAGED_KV_OK &&
        prompt_nblocks == 2u);
  const uint32_t phys_prefix_b0 = prompt_blocks[0];
  const uint32_t phys_prompt_tail_b1 = prompt_blocks[1];
  verify_pool_accounting(pool, active_seqs, 1u, PROMPT_LEN);

  /* Confirm raw model prefers forbidden 'x' and premature EOS over grammar IDs,
   * and confirm CD5 start state permits only {'a', 'd', merged_ab}. */
  for (uint32_t tok = 0; tok < VOCAB; ++tok) {
    if (tok != prompt[0])
      CHECK(paged_logits[prompt[0]] > paged_logits[tok]);
    if (tok != prompt[0] && tok != tok_info.eos_id)
      CHECK(paged_logits[tok_info.eos_id] > paged_logits[tok]);
    const uint32_t want =
        (tok == 'a' || tok == 'd' || tok == merged_ab) ? 1u : 0u;
    CHECK(et_cd_vocab_index_is_token_allowed(index, idx_info.start_state,
                                             tok) == want);
  }

  /* Compute independent dense full-prefix prompt logits and check GQA group
   * non-degeneracy (both query heads inside each KV head group differ). */
  dense_forward_prefix(runtime, model, prompt, PROMPT_LEN, dense_logits,
                       dense_attn);
  for (size_t kv_h = 0; kv_h < KV_HEADS; ++kv_h) {
    const float *qh0 = paged_attn + (kv_h * GQA_GROUP) * HEAD_DIM;
    const float *qh1 = paged_attn + (kv_h * GQA_GROUP + 1u) * HEAD_DIM;
    CHECK(vectors_differ(qh0, qh1, HEAD_DIM));
  }

  double max_abs_logit_err = 0.0;
  double max_abs_score_err = 0.0;
  uint32_t page_boundary_crossings = 1u; /* prompt pos 2 crossed block 0->1 */
  uint32_t pruned_beam_releases = 0u;
  uint32_t finished_beam_releases = 0u;
  uint32_t decode_steps = 0u;
  uint32_t nonfinite_rejects = 0u;
  uint32_t eos_suppressed_rejects = 0u;
  uint32_t dfa_dead_rejects = 0u;
  uint32_t live_oom_rollbacks = 0u;

  /* 7. Main multi-step constrained beam decode loop (4 steps across pages). */
  while (!et_beam_is_done_v1(paged_beam)) {
    beam_prefix paged_cur[NUM_BEAMS];
    beam_prefix dense_cur[NUM_BEAMS];
    uint32_t cur_count = 0u, dense_count = 0u;
    read_active_beams(paged_beam, paged_cur, &cur_count);
    read_active_beams(dense_beam, dense_cur, &dense_count);
    CHECK(cur_count == dense_count && cur_count >= 1u);

    /* Compare paged vs dense logits across all active rows and all 260 tokens. */
    for (uint32_t row = 0; row < cur_count; ++row) {
      for (uint32_t v = 0; v < VOCAB; ++v) {
        const float p = paged_logits[row * VOCAB + v];
        const float d = dense_logits[row * VOCAB + v];
        CHECK(isfinite(p) && isfinite(d));
        const double err = fabs((double)p - (double)d);
        CHECK(err <= 2e-6);
        if (err > max_abs_logit_err)
          max_abs_logit_err = err;
      }
    }

    /* Step 2 (steps_done == 1): failure-atomicity checks (nonfinite logit row +
     * live PKV5 pool exhaustion rollback) followed by clean same-step retry. */
    if (et_beam_steps_done_v1(paged_beam) == 1u) {
      CHECK(cur_count == NUM_BEAMS);
      et_beam_state_v1 *saved_beam =
          (et_beam_state_v1 *)calloc(1u, sizeof(et_beam_state_v1));
      pool_snapshot *snap_before =
          (pool_snapshot *)calloc(1u, sizeof(pool_snapshot));
      pool_snapshot *snap_after =
          (pool_snapshot *)calloc(1u, sizeof(pool_snapshot));
      CHECK(saved_beam != NULL && snap_before != NULL && snap_after != NULL);
      memcpy(saved_beam, paged_beam, sizeof(*saved_beam));
      capture_pool_snapshot(pool, active_seqs, cur_count, pool_storage,
                            snap_before);

      /* (a) Inject NaN on row 1, forbidden column 'x': must fail atomically. */
      const size_t bad_idx = 1u * VOCAB + prompt[0];
      const float clean_val = paged_logits[bad_idx];
      paged_logits[bad_idx] = NAN;
      CHECK(et_constrained_beam_step_v1(paged_beam, index, paged_logits,
                                        cur_count, VOCAB) ==
            ET_BEAM_ERR_NONFINITE);
      paged_logits[bad_idx] = clean_val;
      CHECK(memcmp(paged_beam, saved_beam, sizeof(*paged_beam)) == 0);
      capture_pool_snapshot(pool, active_seqs, cur_count, pool_storage,
                            snap_after);
      CHECK(memcmp(snap_before, snap_after, sizeof(*snap_before)) == 0);
      nonfinite_rejects += 1u;

      /* (b) Inject live PKV5 pool exhaustion (ET_PAGED_KV_ERR_OOM_BLOCKS)
       * during Step 2 page-boundary beam expansion, roll back atomically,
       * verify exact byte preservation, then release pressure and retry. */
      uint32_t pressure_seqs[4] = {0};
      uint32_t pressure_count = 0u;
      et_paged_kv_stats pstats;
      CHECK(et_paged_kv_stats_get(pool, &pstats) == ET_PAGED_KV_OK);
      const float zero_k[KV_WIDTH] = {0};
      const float zero_v[KV_WIDTH] = {0};
      while (pstats.free_blocks > 0u) {
        uint32_t ps = 0u;
        CHECK(pressure_count < ARRAY_COUNT(pressure_seqs));
        CHECK(et_paged_kv_seq_alloc(pool, &ps) == ET_PAGED_KV_OK);
        pressure_seqs[pressure_count++] = ps;
        uint32_t pushed = 0u;
        while (pstats.free_blocks > 0u && pushed < MAX_SEQ) {
          CHECK(et_paged_kv_append_token(pool, ps, zero_k, zero_v) ==
                ET_PAGED_KV_OK);
          pushed += 1u;
          CHECK(et_paged_kv_stats_get(pool, &pstats) == ET_PAGED_KV_OK);
        }
      }
      CHECK(pstats.free_blocks == 0u);

      /* Transactional attempt against exhausted pool. */
      et_beam_state_v1 *staged =
          (et_beam_state_v1 *)calloc(1u, sizeof(et_beam_state_v1));
      CHECK(staged != NULL);
      memcpy(staged, paged_beam, sizeof(*staged));
      CHECK(et_constrained_beam_step_v1(staged, index, paged_logits, cur_count,
                                        VOCAB) == ET_BEAM_OK);
      beam_prefix staged_next[NUM_BEAMS];
      uint32_t staged_count = 0u;
      read_active_beams(staged, staged_next, &staged_count);
      CHECK(staged_count == NUM_BEAMS);
      uint32_t forked[NUM_BEAMS] = {0};
      for (uint32_t j = 0; j < staged_count; ++j) {
        const uint32_t p_idx =
            find_parent_index(paged_cur, cur_count, &staged_next[j]);
        CHECK(et_paged_kv_seq_fork(pool, active_seqs[p_idx], &forked[j]) ==
              ET_PAGED_KV_OK);
      }
      float scratch_row[VOCAB];
      const et_paged_kv_status oom_st = paged_forward_token(
          runtime, model, pool, forked[0],
          staged_next[0].tokens[staged_next[0].len - 1u], scratch_row, NULL);
      CHECK(oom_st == ET_PAGED_KV_ERR_OOM_BLOCKS);
      uint32_t failed_len = 0u;
      CHECK(et_paged_kv_seq_len(pool, forked[0], &failed_len) ==
                ET_PAGED_KV_OK &&
            failed_len == (uint32_t)paged_cur[0].len);
      CHECK(et_paged_kv_stats_get(pool, &pstats) == ET_PAGED_KV_OK &&
            pstats.cow_copies == snap_before->stats.cow_copies &&
            pstats.free_blocks == 0u);

      /* Roll back staged forks and discard staged beam; free pressure seqs. */
      for (uint32_t j = 0; j < staged_count; ++j)
        CHECK(et_paged_kv_seq_free(pool, forked[j]) == ET_PAGED_KV_OK);
      free(staged);
      for (uint32_t k = 0; k < pressure_count; ++k)
        CHECK(et_paged_kv_seq_free(pool, pressure_seqs[k]) == ET_PAGED_KV_OK);

      /* Verify committed beam, active block tables, refcounts, stats, and
       * active KV contents are 100% preserved after OOM rollback. */
      CHECK(memcmp(paged_beam, saved_beam, sizeof(*paged_beam)) == 0);
      capture_pool_snapshot(pool, active_seqs, cur_count, pool_storage,
                            snap_after);
      CHECK(memcmp(&snap_before->stats, &snap_after->stats,
                   sizeof(snap_before->stats)) == 0);
      CHECK(memcmp(snap_before->seq_lens, snap_after->seq_lens,
                   sizeof(snap_before->seq_lens)) == 0);
      CHECK(memcmp(snap_before->num_blocks, snap_after->num_blocks,
                   sizeof(snap_before->num_blocks)) == 0);
      CHECK(memcmp(snap_before->block_tables, snap_after->block_tables,
                   sizeof(snap_before->block_tables)) == 0);
      CHECK(memcmp(snap_before->refcounts, snap_after->refcounts,
                   sizeof(snap_before->refcounts)) == 0);
      for (uint32_t i = 0; i < cur_count; ++i) {
        for (uint32_t pos = 0; pos < snap_before->seq_lens[i]; ++pos) {
          for (uint32_t h = 0; h < KV_HEADS; ++h) {
            float k_now[HEAD_DIM], v_now[HEAD_DIM];
            CHECK(et_paged_kv_read_token(pool, active_seqs[i], pos, 0u, h,
                                         k_now, v_now) == ET_PAGED_KV_OK);
            const uint32_t phys = snap_before->block_tables[i][pos / BLOCK_SIZE];
            const size_t base =
                ((size_t)phys * 2u * KV_HEADS * BLOCK_SIZE * HEAD_DIM);
            const size_t k_off =
                base + ((size_t)h * BLOCK_SIZE + (pos % BLOCK_SIZE)) * HEAD_DIM;
            const size_t v_off =
                base + ((size_t)KV_HEADS * BLOCK_SIZE * HEAD_DIM) +
                ((size_t)h * BLOCK_SIZE + (pos % BLOCK_SIZE)) * HEAD_DIM;
            CHECK(memcmp(k_now, snap_before->storage + k_off, sizeof(k_now)) ==
                  0);
            CHECK(memcmp(v_now, snap_before->storage + v_off, sizeof(v_now)) ==
                  0);
          }
        }
      }
      live_oom_rollbacks += 1u;

      free(saved_beam);
      free(snap_before);
      free(snap_after);
    }

    /* Step 3 (steps_done == 2): verify atomic rejection on EOS-suppressed
     * accepting rows (ET_BEAM_ERR_NO_VALID_TOKENS) and DFA-dead illegal history
     * (ET_BEAM_ERR_STATE) with zero state mutation before clean step retry. */
    if (et_beam_steps_done_v1(paged_beam) == 2u) {
      pool_snapshot *snap_s3_before =
          (pool_snapshot *)calloc(1u, sizeof(pool_snapshot));
      pool_snapshot *snap_s3_after =
          (pool_snapshot *)calloc(1u, sizeof(pool_snapshot));
      et_beam_state_v1 *shadow =
          (et_beam_state_v1 *)calloc(1u, sizeof(et_beam_state_v1));
      et_beam_state_v1 *shadow_saved =
          (et_beam_state_v1 *)calloc(1u, sizeof(et_beam_state_v1));
      CHECK(snap_s3_before != NULL && snap_s3_after != NULL && shadow != NULL &&
            shadow_saved != NULL);
      capture_pool_snapshot(pool, active_seqs, cur_count, pool_storage,
                            snap_s3_before);

      /* (a) EOS-suppressed constraint row on accepting EOS-only beams. */
      memcpy(shadow, paged_beam, sizeof(*shadow));
      shadow->config.min_new_tokens = 4u;
      memcpy(shadow_saved, shadow, sizeof(*shadow));
      CHECK(et_constrained_beam_step_v1(shadow, index, paged_logits, cur_count,
                                        VOCAB) == ET_BEAM_ERR_NO_VALID_TOKENS);
      CHECK(memcmp(shadow, shadow_saved, sizeof(*shadow)) == 0);
      eos_suppressed_rejects += 1u;

      /* (b) DFA-dead / illegal generated history row. */
      memcpy(shadow, paged_beam, sizeof(*shadow));
      shadow->active_tokens[1][shadow->active_lens[1] - 1u] = prompt[0];
      memcpy(shadow_saved, shadow, sizeof(*shadow));
      CHECK(et_constrained_beam_step_v1(shadow, index, paged_logits, cur_count,
                                        VOCAB) == ET_BEAM_ERR_STATE);
      CHECK(memcmp(shadow, shadow_saved, sizeof(*shadow)) == 0);
      dfa_dead_rejects += 1u;

      capture_pool_snapshot(pool, active_seqs, cur_count, pool_storage,
                            snap_s3_after);
      CHECK(memcmp(snap_s3_before, snap_s3_after, sizeof(*snap_s3_before)) ==
            0);

      free(snap_s3_before);
      free(snap_s3_after);
      free(shadow);
      free(shadow_saved);
    }

    /* Advance both paged and dense constrained beam searches synchronously. */
    CHECK(et_constrained_beam_step_v1(paged_beam, index, paged_logits,
                                      cur_count, VOCAB) == ET_BEAM_OK);
    CHECK(et_constrained_beam_step_v1(dense_beam, index, dense_logits,
                                      dense_count, VOCAB) == ET_BEAM_OK);
    decode_steps += 1u;

    CHECK(et_beam_active_count_v1(paged_beam) ==
          et_beam_active_count_v1(dense_beam));
    CHECK(et_beam_finished_count_v1(paged_beam) ==
          et_beam_finished_count_v1(dense_beam));
    CHECK(et_beam_steps_done_v1(paged_beam) ==
          et_beam_steps_done_v1(dense_beam));
    CHECK(et_beam_is_done_v1(paged_beam) == et_beam_is_done_v1(dense_beam));

    beam_prefix paged_next[NUM_BEAMS];
    beam_prefix dense_next[NUM_BEAMS];
    uint32_t next_count = 0u, dense_next_count = 0u;
    read_active_beams(paged_beam, paged_next, &next_count);
    read_active_beams(dense_beam, dense_next, &dense_next_count);
    CHECK(next_count == dense_next_count);

    /* Verify exact token & DFA-state transition parity on every active beam. */
    for (uint32_t j = 0; j < next_count; ++j) {
      CHECK(paged_next[j].len == dense_next[j].len);
      CHECK(memcmp(paged_next[j].tokens, dense_next[j].tokens,
                   paged_next[j].len * sizeof(uint32_t)) == 0);
      const double score_err =
          fabs(paged_next[j].log_prob - dense_next[j].log_prob);
      CHECK(score_err <= 1e-6);
      if (score_err > max_abs_score_err)
        max_abs_score_err = score_err;

      uint16_t p_states[MAX_NEW_TOKENS + 1u] = {0};
      uint16_t d_states[MAX_NEW_TOKENS + 1u] = {0};
      const uint16_t ps = replay_dfa_trace(
          index, idx_info.start_state, paged_next[j].tokens, paged_next[j].len,
          PROMPT_LEN, false, p_states);
      const uint16_t ds = replay_dfa_trace(
          index, idx_info.start_state, dense_next[j].tokens, dense_next[j].len,
          PROMPT_LEN, false, d_states);
      CHECK(ps == ds && memcmp(p_states, d_states, sizeof(p_states)) == 0);
    }

    /* Synchronize PKV5 sequences via CoW fork + immediate release of old/pruned
     * and finished parent sequences. */
    et_paged_kv_stats pre_fork_stats;
    CHECK(et_paged_kv_stats_get(pool, &pre_fork_stats) == ET_PAGED_KV_OK);

    uint32_t parent_child_counts[NUM_BEAMS] = {0};
    uint32_t new_seqs[NUM_BEAMS] = {0};
    for (uint32_t j = 0; j < next_count; ++j) {
      const uint32_t p_idx =
          find_parent_index(paged_cur, cur_count, &paged_next[j]);
      parent_child_counts[p_idx] += 1u;
      CHECK(et_paged_kv_seq_fork(pool, active_seqs[p_idx], &new_seqs[j]) ==
            ET_PAGED_KV_OK);
    }

    /* Zero CoW copies may occur during cloning/forking. */
    et_paged_kv_stats post_fork_stats;
    CHECK(et_paged_kv_stats_get(pool, &post_fork_stats) == ET_PAGED_KV_OK);
    CHECK(post_fork_stats.cow_copies == pre_fork_stats.cow_copies);

    /* Free all old parent sequences: pruned or EOS-finished parents drop their
     * exclusive blocks immediately, while surviving children hold refcounts. */
    for (uint32_t p = 0; p < cur_count; ++p) {
      CHECK(et_paged_kv_seq_free(pool, active_seqs[p]) == ET_PAGED_KV_OK);
      if (parent_child_counts[p] == 0u) {
        /* Distinguish finished parent (emitting EOS) vs pruned active branch. */
        bool was_finished = false;
        for (uint32_t f = 0; f < paged_beam->finished_count; ++f) {
          const et_beam_hypothesis_v1 *hyp = &paged_beam->finished_pool[f];
          if (hyp->seq_len == paged_cur[p].len + 1u &&
              hyp->tokens[paged_cur[p].len] == tok_info.eos_id &&
              memcmp(hyp->tokens, paged_cur[p].tokens,
                     paged_cur[p].len * sizeof(uint32_t)) == 0) {
            was_finished = true;
            break;
          }
        }
        if (was_finished)
          finished_beam_releases += 1u;
        else
          pruned_beam_releases += 1u;
      }
    }

    for (uint32_t j = 0; j < next_count; ++j)
      active_seqs[j] = new_seqs[j];

    if (next_count == 0u) {
      verify_pool_accounting(pool, active_seqs, 0u, 0u);
      break;
    }

    const uint32_t old_len = (uint32_t)paged_cur[0].len;
    verify_pool_accounting(pool, active_seqs, next_count, old_len);

    /* Shared full prefix block B0 must have refcount == active_beams and zero
     * copies at every active step. */
    uint32_t b0_rc = 0u;
    CHECK(et_paged_kv_block_refcount(pool, phys_prefix_b0, &b0_rc) ==
              ET_PAGED_KV_OK &&
          b0_rc == next_count);

    if (decode_steps == 1u) {
      /* Prompt cloning: all 3 beams share full block B0 AND partial tail B1
       * with cow_copies == 0 before diverging writes. */
      uint32_t b1_rc = 0u;
      CHECK(next_count == NUM_BEAMS);
      CHECK(et_paged_kv_block_refcount(pool, phys_prompt_tail_b1, &b1_rc) ==
                ET_PAGED_KV_OK &&
            b1_rc == NUM_BEAMS);
      et_paged_kv_stats clone_stats;
      CHECK(et_paged_kv_stats_get(pool, &clone_stats) == ET_PAGED_KV_OK);
      CHECK(clone_stats.cow_copies == 0u && clone_stats.used_blocks == 2u &&
            clone_stats.shared_blocks == 2u);
    }

    if ((old_len % BLOCK_SIZE) == 0u)
      page_boundary_crossings += 1u;

    /* Run incremental paged MOD5 GQA decode and independent dense full-prefix
     * MOD5 GQA replay to produce the next step's logits for every active beam. */
    et_paged_kv_stats pre_append_stats;
    CHECK(et_paged_kv_stats_get(pool, &pre_append_stats) == ET_PAGED_KV_OK);
    for (uint32_t j = 0; j < next_count; ++j) {
      const uint32_t new_tok = paged_next[j].tokens[old_len];
      CHECK(paged_forward_token(runtime, model, pool, active_seqs[j], new_tok,
                                paged_logits + j * VOCAB, NULL) ==
            ET_PAGED_KV_OK);
      dense_forward_prefix(runtime, model, dense_next[j].tokens,
                           dense_next[j].len, dense_logits + j * VOCAB, NULL);
    }

    verify_pool_accounting(pool, active_seqs, next_count, old_len + 1u);

    /* Confirm B0 remained zero-copy shared across all active beams. */
    CHECK(et_paged_kv_block_refcount(pool, phys_prefix_b0, &b0_rc) ==
              ET_PAGED_KV_OK &&
          b0_rc == next_count);
    for (uint32_t j = 0; j < next_count; ++j) {
      uint32_t tbl[MAX_BLOCKS_PER_SEQ] = {0};
      uint32_t nb = 0u;
      CHECK(et_paged_kv_seq_block_table(pool, active_seqs[j], tbl,
                                        MAX_BLOCKS_PER_SEQ, &nb) ==
            ET_PAGED_KV_OK);
      CHECK(tbl[0] == phys_prefix_b0);
    }

    et_paged_kv_stats post_append_stats;
    CHECK(et_paged_kv_stats_get(pool, &post_append_stats) == ET_PAGED_KV_OK);
    if (decode_steps == 1u) {
      /* 3 beams diverging on shared partial tail B1 must trigger exactly 2 CoW
       * copies (beams 0 & 1 copy B1; beam 2 reuses now-exclusive B1), and each
       * diverged prefix must produce distinct MOD5 GQA logit rows. */
      CHECK(post_append_stats.cow_copies == pre_append_stats.cow_copies + 2u);
      CHECK(post_append_stats.used_blocks == 4u &&
            post_append_stats.shared_blocks == 1u);
      CHECK(memcmp(paged_logits, paged_logits + VOCAB,
                   VOCAB * sizeof(float)) != 0);
      CHECK(memcmp(paged_logits, paged_logits + 2u * VOCAB,
                   VOCAB * sizeof(float)) != 0);
      CHECK(memcmp(paged_logits + VOCAB, paged_logits + 2u * VOCAB,
                   VOCAB * sizeof(float)) != 0);
    } else if (decode_steps == 2u) {
      /* Step 2 crossed page boundary (pos 4 -> block 2, slot 0) and pruned the
       * low-scoring 'd' branch cleanly. */
      CHECK(pruned_beam_releases >= 1u);
      CHECK(post_append_stats.cow_copies == pre_append_stats.cow_copies);
    } else if (decode_steps == 3u) {
      /* Step 3: merged beams finished via EOS and released blocks; surviving
       * split 'a','b' branch forked into 2 children on shared partial block 2
       * and triggered 1 more CoW copy! */
      CHECK(finished_beam_releases == 2u);
      CHECK(next_count == 2u);
      CHECK(post_append_stats.cow_copies == pre_append_stats.cow_copies + 1u);
    }
  }

  /* 8. Verify full teardown accounting (zero live blocks, zero refcounts). */
  et_paged_kv_stats final_stats;
  CHECK(et_paged_kv_stats_get(pool, &final_stats) == ET_PAGED_KV_OK);
  CHECK(final_stats.active_seqs == 0u && final_stats.used_blocks == 0u &&
        final_stats.free_blocks == POOL_BLOCKS &&
        final_stats.shared_blocks == 0u &&
        final_stats.prefix_cached_blocks == 0u &&
        final_stats.cow_copies == 3u);
  for (uint32_t b = 0; b < POOL_BLOCKS; ++b) {
    uint32_t rc = 99u;
    CHECK(et_paged_kv_block_refcount(pool, b, &rc) == ET_PAGED_KV_OK &&
          rc == 0u);
  }

  /* 9. Finalize and verify paged vs dense ranked hypotheses, EOS termination,
   * both merged & split multi-byte token paths, and T2 decoding / DFA accept. */
  CHECK(decode_steps == 4u);
  CHECK(page_boundary_crossings >= 2u);
  CHECK(pruned_beam_releases >= 1u && finished_beam_releases == 4u);
  CHECK(nonfinite_rejects == 1u && eos_suppressed_rejects == 1u &&
        dfa_dead_rejects == 1u && live_oom_rollbacks == 1u);

  et_beam_hypothesis_v1 paged_hyps[NUM_BEAMS];
  et_beam_hypothesis_v1 dense_hyps[NUM_BEAMS];
  size_t paged_hyp_count = 0u, dense_hyp_count = 0u;
  CHECK(et_beam_finalize_v1(paged_beam, paged_hyps, NUM_BEAMS,
                            &paged_hyp_count) == ET_BEAM_OK);
  CHECK(et_beam_finalize_v1(dense_beam, dense_hyps, NUM_BEAMS,
                            &dense_hyp_count) == ET_BEAM_OK);
  CHECK(paged_hyp_count == NUM_BEAMS && dense_hyp_count == NUM_BEAMS);

  bool saw_merged_path = false;
  bool saw_split_path = false;
  for (size_t i = 0; i < paged_hyp_count; ++i) {
    const et_beam_hypothesis_v1 *ph = &paged_hyps[i];
    const et_beam_hypothesis_v1 *dh = &dense_hyps[i];
    CHECK(ph->finished == 1u && dh->finished == 1u);
    CHECK(ph->seq_len == dh->seq_len && ph->generated_len == dh->generated_len);
    CHECK(ph->seq_len == PROMPT_LEN + ph->generated_len);
    CHECK(memcmp(ph->tokens, prompt, PROMPT_LEN * sizeof(uint32_t)) == 0);
    CHECK(ph->tokens[ph->seq_len - 1u] == tok_info.eos_id);
    CHECK(memcmp(ph->tokens, dh->tokens, ph->seq_len * sizeof(uint32_t)) == 0);

    const double err = fabs(ph->score - dh->score);
    CHECK(err <= 1e-6);
    if (err > max_abs_score_err)
      max_abs_score_err = err;

    uint16_t p_states[MAX_NEW_TOKENS + 1u] = {0};
    uint16_t d_states[MAX_NEW_TOKENS + 1u] = {0};
    const uint16_t ps =
        replay_dfa_trace(index, idx_info.start_state, ph->tokens, ph->seq_len,
                         PROMPT_LEN, true, p_states);
    const uint16_t ds =
        replay_dfa_trace(index, idx_info.start_state, dh->tokens, dh->seq_len,
                         PROMPT_LEN, true, d_states);
    CHECK(ps == ET_CD_DEAD_STATE && ds == ET_CD_DEAD_STATE);
    CHECK(memcmp(p_states, d_states, sizeof(p_states)) == 0);

    uint8_t decoded[MAX_SEQ];
    size_t decoded_len = 0u;
    CHECK(et_t2_bpe_decode(tokenizer, ph->tokens + PROMPT_LEN,
                           ph->generated_len, decoded, sizeof(decoded),
                           &decoded_len) == ET_T2_BPE_OK);
    uint32_t accepted = 0u;
    CHECK(et_cd_dfa_accepts_bytes(dfa, decoded, decoded_len, &accepted) ==
              ET_CD_OK &&
          accepted == 1u);

    if (ph->tokens[PROMPT_LEN] == merged_ab && ph->generated_len == 3u)
      saw_merged_path = true;
    if (ph->tokens[PROMPT_LEN] == 'a' && ph->tokens[PROMPT_LEN + 1u] == 'b' &&
        ph->generated_len == 4u)
      saw_split_path = true;
  }
  CHECK(saw_merged_path && saw_split_path);

  /* 10. Dedicated tight-pool CoW OOM + recovery verification. */
  run_tight_cow_oom_test(runtime, model, prompt, &prefix_ctx, &beam_cfg);

  /* Cleanup everything cleanly for LSan. */
  et_paged_kv_destroy(pool);
  free(pool_storage);
  free(paged_beam);
  free(dense_beam);
  free(model);
  et_cd_vocab_index_destroy(index);
  et_cd_dfa_destroy(dfa);
  et_t2_bpe_destroy(tokenizer);
  et_kernel_runtime_destroy(runtime);

  printf("PAGED-KV-CONSTRAINED-BEAM-PASS: beams=%u steps=%u vocab=%u "
         "gqa=%uQ/%uKV block_size=%u page_crossings=%u cow_copies=%llu "
         "pruned_releases=%u finished_releases=%u teardown_used=%u "
         "max_logit_err=%.9g max_score_err=%.9g "
         "atomic_checks=nonfinite+eos_suppressed+dfa_dead+live_oom+cow_oom\n",
         (unsigned)NUM_BEAMS, (unsigned)decode_steps, (unsigned)VOCAB,
         (unsigned)Q_HEADS, (unsigned)KV_HEADS, (unsigned)BLOCK_SIZE,
         (unsigned)page_boundary_crossings,
         (unsigned long long)final_stats.cow_copies,
         (unsigned)pruned_beam_releases, (unsigned)finished_beam_releases,
         (unsigned)final_stats.used_blocks, max_abs_logit_err,
         max_abs_score_err);
  return EXIT_SUCCESS;
}
