#include "../mod5/mod5_test.h"
#include "eshkol_transformer/data4_pipeline_abi.h"
#include "eshkol_transformer/paged_kv_abi.h"

#pragma STDC FP_CONTRACT OFF

enum {
  TOKENS = 8,
  PREFIX_TOKENS = 5,
  WIDTH = 16,
  HEADS = 4,
  KV_HEADS = 2,
  GROUP = HEADS / KV_HEADS,
  HEAD_WIDTH = WIDTH / HEADS,
  KV_WIDTH = KV_HEADS * HEAD_WIDTH,
  VOCAB = 256,
  BLOCK_SIZE = 2,
  SEQ_BLOCKS = TOKENS / BLOCK_SIZE,
  POOL_BLOCKS = 8, /* 2 shared prefix blocks + 3 * 2 private suffix blocks */
  MAX_SEQS = 4,
  ELEMENTS = TOKENS * WIDTH,
  KV_ELEMENTS = TOKENS * KV_WIDTH,
  LOGIT_ELEMENTS = TOKENS * VOCAB,
  POOL_WORDS = POOL_BLOCKS * 1 * 2 * KV_HEADS * BLOCK_SIZE * HEAD_WIDTH,
  MODEL_FLOATS = VOCAB * WIDTH + WIDTH * WIDTH + 2 * KV_WIDTH * WIDTH +
                 4 * WIDTH * WIDTH + 3 * WIDTH,
  MODEL_BYTES = MODEL_FLOATS * 4
};

static const float RMS_EPSILON = 0.125f;
static const uint32_t RMS_EPSILON_BITS = UINT32_C(0x3e000000); /* 0.125f */

static const et_paged_kv_config pool_config = {
    .num_blocks = POOL_BLOCKS,
    .num_layers = 1u,
    .num_kv_heads = KV_HEADS,
    .block_size = BLOCK_SIZE,
    .head_dim = HEAD_WIDTH,
    .max_seqs = MAX_SEQS,
    .max_blocks_per_seq = SEQ_BLOCKS,
    .reserved = 0u,
};

typedef struct mod5_gqa_model {
  float embed[VOCAB * WIDTH];
  float wq[WIDTH * WIDTH];
  float wk[KV_WIDTH * WIDTH];
  float wv[KV_WIDTH * WIDTH];
  float wo[WIDTH * WIDTH];
  float wgate[WIDTH * WIDTH];
  float wup[WIDTH * WIDTH];
  float wdown[WIDTH * WIDTH];
  float gamma1[WIDTH];
  float gamma2[WIDTH];
  float gamma_final[WIDTH];
} mod5_gqa_model;

typedef struct forward_outputs {
  float x[ELEMENTS];
  float norm1[ELEMENTS];
  float q[ELEMENTS];
  float k[KV_ELEMENTS];
  float v[KV_ELEMENTS];
  float attention[ELEMENTS];
  float projected[ELEMENTS];
  float residual[ELEMENTS];
  float norm2[ELEMENTS];
  float gate[ELEMENTS];
  float up[ELEMENTS];
  float hidden[ELEMENTS];
  float feedforward[ELEMENTS];
  float block_out[ELEMENTS];
  float final_norm[ELEMENTS];
  float logits[LOGIT_ELEMENTS];
} forward_outputs;

typedef struct pool_snapshot {
  et_paged_kv_stats stats;
  uint8_t alive[MAX_SEQS];
  uint32_t lengths[MAX_SEQS];
  uint32_t counts[MAX_SEQS];
  uint32_t tables[MAX_SEQS][SEQ_BLOCKS];
  uint32_t refs[POOL_BLOCKS];
  float storage[POOL_WORDS];
} pool_snapshot;

static const uint64_t ntd_shape[] = {1u, TOKENS, WIDTH};
static const uint64_t gamma_shape[] = {WIDTH};

static void write_u32_le(uint8_t *out, uint32_t value) {
  out[0] = (uint8_t)(value & 0xffu);
  out[1] = (uint8_t)((value >> 8u) & 0xffu);
  out[2] = (uint8_t)((value >> 16u) & 0xffu);
  out[3] = (uint8_t)((value >> 24u) & 0xffu);
}

static void sha256_bytes(const void *data, size_t size,
                         uint8_t digest[ET_PAGED_KV_HASH_BYTES]) {
  CHECK(et_data4_sha256(data, size, digest) == ET_DATA4_OK);
}

static void init_model(mod5_gqa_model *m) {
  memset(m, 0, sizeof(*m));
  for (size_t v = 0; v < VOCAB; ++v) {
    for (size_t d = 0; d < WIDTH; ++d) {
      const int s = (int)(((v * 17u + d * 13u + (v ^ d) * 5u) % 31u) - 15);
      m->embed[v * WIDTH + d] = (float)s * 0x1p-5f;
    }
  }
  const struct {
    float *buf;
    size_t count;
    uint32_t tag;
    float bias;
  } specs[] = {
      {m->wq, ARRAY_COUNT(m->wq), 1u, 0.0f},
      {m->wk, ARRAY_COUNT(m->wk), 2u, 0.0f},
      {m->wv, ARRAY_COUNT(m->wv), 3u, 0.0f},
      {m->wo, ARRAY_COUNT(m->wo), 4u, 0.0f},
      {m->wgate, ARRAY_COUNT(m->wgate), 5u, 0.0f},
      {m->wup, ARRAY_COUNT(m->wup), 6u, 0.0f},
      {m->wdown, ARRAY_COUNT(m->wdown), 7u, 0.0f},
      {m->gamma1, ARRAY_COUNT(m->gamma1), 8u, 1.0f},
      {m->gamma2, ARRAY_COUNT(m->gamma2), 9u, 1.0f},
      {m->gamma_final, ARRAY_COUNT(m->gamma_final), 10u, 1.0f},
  };
  for (size_t s = 0; s < ARRAY_COUNT(specs); ++s) {
    for (size_t i = 0; i < specs[s].count; ++i) {
      const int v =
          (int)(((specs[s].tag * 29u + i * 11u + i / 5u) % 37u) - 18);
      specs[s].buf[i] = specs[s].bias + (float)v * 0x1p-7f;
    }
  }
}

static void serialize_model_bits(const mod5_gqa_model *m,
                                 uint8_t image[MODEL_BYTES]) {
  const struct {
    const float *buf;
    size_t count;
  } parts[] = {
      {m->embed, ARRAY_COUNT(m->embed)},
      {m->wq, ARRAY_COUNT(m->wq)},
      {m->wk, ARRAY_COUNT(m->wk)},
      {m->wv, ARRAY_COUNT(m->wv)},
      {m->wo, ARRAY_COUNT(m->wo)},
      {m->wgate, ARRAY_COUNT(m->wgate)},
      {m->wup, ARRAY_COUNT(m->wup)},
      {m->wdown, ARRAY_COUNT(m->wdown)},
      {m->gamma1, ARRAY_COUNT(m->gamma1)},
      {m->gamma2, ARRAY_COUNT(m->gamma2)},
      {m->gamma_final, ARRAY_COUNT(m->gamma_final)},
  };
  size_t offset = 0u;
  for (size_t p = 0; p < ARRAY_COUNT(parts); ++p) {
    for (size_t i = 0; i < parts[p].count; ++i) {
      uint32_t bits = 0u;
      memcpy(&bits, &parts[p].buf[i], sizeof(bits));
      CHECK(offset + sizeof(bits) <= MODEL_BYTES);
      write_u32_le(image + offset, bits);
      offset += sizeof(bits);
    }
  }
  CHECK(offset == MODEL_BYTES);
}

static void compute_producer_config_fp(uint32_t num_layers,
                                       uint32_t num_q_heads,
                                       uint32_t num_kv_heads, uint32_t head_dim,
                                       uint32_t block_size,
                                       uint32_t position_base,
                                       uint8_t out_fp[ET_PAGED_KV_HASH_BYTES]) {
  static const uint8_t tag[] = "mod5-gqa-cpu-f32-causal-rmsnorm-swiglu-v1";
  const uint32_t fields[] = {
      num_layers,  num_q_heads, num_kv_heads,     head_dim,
      block_size,  WIDTH,       VOCAB,            TOKENS,
      position_base, RMS_EPSILON_BITS,
  };
  uint8_t buf[sizeof(tag) + sizeof(fields)];
  memcpy(buf, tag, sizeof(tag));
  for (size_t i = 0; i < ARRAY_COUNT(fields); ++i)
    write_u32_le(buf + sizeof(tag) + i * sizeof(uint32_t), fields[i]);
  sha256_bytes(buf, sizeof(buf), out_fp);
}

static void mod5_rmsnorm(const et_kernel_runtime *runtime, float *x,
                         float *gamma, float *y) {
  float epsilon = RMS_EPSILON;
  uint32_t eps_bits = 0u;
  memcpy(&eps_bits, &epsilon, sizeof(eps_bits));
  CHECK(eps_bits == RMS_EPSILON_BITS);
  const et_kernel_request_v1 request = {sizeof(request),
                                        "rmsnorm.forward",
                                        "f32",
                                        "cpu",
                                        3u,
                                        ntd_shape,
                                        1u,
                                        {0}};
  const et_kernel_tensor_view_v1 in[] = {
      test_view(x, "f32", 3u, ntd_shape),
      test_view(gamma, "f32", 1u, gamma_shape),
      test_view(&epsilon, "f32", 0u, NULL),
  };
  et_kernel_tensor_view_v1 out[] = {test_view(y, "f32", 3u, ntd_shape)};
  const et_kernel_call_v1 call =
      test_call("kernel.rmsnorm", &request, 3u, in, 1u, out);
  dispatch(runtime, &call);
}

static void mod5_swiglu(const et_kernel_runtime *runtime, float *gate,
                        float *up, float *y) {
  const et_kernel_request_v1 request = {sizeof(request),
                                        "swiglu.forward",
                                        "f32",
                                        "cpu",
                                        3u,
                                        ntd_shape,
                                        1u,
                                        {0}};
  const et_kernel_tensor_view_v1 in[] = {
      test_view(gate, "f32", 3u, ntd_shape),
      test_view(up, "f32", 3u, ntd_shape),
  };
  et_kernel_tensor_view_v1 out[] = {test_view(y, "f32", 3u, ntd_shape)};
  const et_kernel_call_v1 call =
      test_call("kernel.swiglu", &request, 2u, in, 1u, out);
  dispatch(runtime, &call);
}

static void project_rows(const float *x, const float *w, size_t rows,
                         size_t in_dim, size_t out_dim, float *y) {
  for (size_t t = 0; t < rows; ++t) {
    for (size_t o = 0; o < out_dim; ++o) {
      float sum = 0.0f;
      for (size_t i = 0; i < in_dim; ++i)
        sum += x[t * in_dim + i] * w[o * in_dim + i];
      y[t * out_dim + o] = sum;
    }
  }
}

static void pack_heads(const float *tokens, size_t heads, float *packed) {
  for (size_t t = 0; t < TOKENS; ++t) {
    for (size_t h = 0; h < heads; ++h) {
      for (size_t d = 0; d < HEAD_WIDTH; ++d)
        packed[(h * TOKENS + t) * HEAD_WIDTH + d] =
            tokens[(t * heads + h) * HEAD_WIDTH + d];
    }
  }
}

static void unpack_heads(const float *packed, size_t heads, float *tokens) {
  for (size_t t = 0; t < TOKENS; ++t) {
    for (size_t h = 0; h < heads; ++h) {
      for (size_t d = 0; d < HEAD_WIDTH; ++d)
        tokens[(t * heads + h) * HEAD_WIDTH + d] =
            packed[(h * TOKENS + t) * HEAD_WIDTH + d];
    }
  }
}

static void prepare_qkv(const et_kernel_runtime *runtime,
                        const mod5_gqa_model *m,
                        const uint32_t token_ids[TOKENS],
                        forward_outputs *out) {
  memset(out, 0, sizeof(*out));
  for (size_t t = 0; t < TOKENS; ++t) {
    CHECK(token_ids[t] < VOCAB);
    memcpy(out->x + t * WIDTH, m->embed + (size_t)token_ids[t] * WIDTH,
           WIDTH * sizeof(float));
  }
  mod5_rmsnorm(runtime, out->x, (float *)m->gamma1, out->norm1);
  project_rows(out->norm1, m->wq, TOKENS, WIDTH, WIDTH, out->q);
  project_rows(out->norm1, m->wk, TOKENS, WIDTH, KV_WIDTH, out->k);
  project_rows(out->norm1, m->wv, TOKENS, WIDTH, KV_WIDTH, out->v);
}

static void finish_block_and_logits(const et_kernel_runtime *runtime,
                                    const mod5_gqa_model *m,
                                    forward_outputs *out) {
  project_rows(out->attention, m->wo, TOKENS, WIDTH, WIDTH, out->projected);
  for (size_t i = 0; i < ELEMENTS; ++i)
    out->residual[i] = out->x[i] + out->projected[i];
  mod5_rmsnorm(runtime, out->residual, (float *)m->gamma2, out->norm2);
  project_rows(out->norm2, m->wgate, TOKENS, WIDTH, WIDTH, out->gate);
  project_rows(out->norm2, m->wup, TOKENS, WIDTH, WIDTH, out->up);
  mod5_swiglu(runtime, out->gate, out->up, out->hidden);
  project_rows(out->hidden, m->wdown, TOKENS, WIDTH, WIDTH, out->feedforward);
  for (size_t i = 0; i < ELEMENTS; ++i)
    out->block_out[i] = out->residual[i] + out->feedforward[i];
  mod5_rmsnorm(runtime, out->block_out, (float *)m->gamma_final,
               out->final_norm);
  project_rows(out->final_norm, m->embed, TOKENS, WIDTH, VOCAB, out->logits);
}

static void forward_dense_mod5(const et_kernel_runtime *runtime,
                               const mod5_gqa_model *m,
                               const uint32_t token_ids[TOKENS],
                               forward_outputs *out) {
  prepare_qkv(runtime, m, token_ids, out);
  float q_packed[ELEMENTS], k_packed[KV_ELEMENTS], v_packed[KV_ELEMENTS];
  float y_packed[ELEMENTS];
  pack_heads(out->q, HEADS, q_packed);
  pack_heads(out->k, KV_HEADS, k_packed);
  pack_heads(out->v, KV_HEADS, v_packed);

  int64_t query_pos[TOKENS], key_pos[TOKENS];
  uint8_t keep[TOKENS * TOKENS];
  float slopes[HEADS] = {0.0f};
  int64_t window = TOKENS;
  for (size_t t = 0; t < TOKENS; ++t) {
    query_pos[t] = (int64_t)t;
    key_pos[t] = (int64_t)t;
    for (size_t k = 0; k < TOKENS; ++k)
      keep[t * TOKENS + k] = (uint8_t)(k <= t);
  }
  const uint64_t shape[] = {1u, HEADS, KV_HEADS, TOKENS, TOKENS, HEAD_WIDTH};
  const uint64_t q_shape[] = {1u, HEADS, TOKENS, HEAD_WIDTH};
  const uint64_t kv_shape[] = {1u, KV_HEADS, TOKENS, HEAD_WIDTH};
  const uint64_t pos_shape[] = {1u, TOKENS};
  const uint64_t mask_shape[] = {1u, TOKENS, TOKENS};
  const uint64_t slopes_shape[] = {HEADS};
  const et_kernel_request_v1 request = {sizeof(request),
                                        "variant-attention.forward",
                                        "f32",
                                        "cpu",
                                        6u,
                                        shape,
                                        1u,
                                        {0}};
  const et_kernel_tensor_view_v1 in[] = {
      test_view(q_packed, "f32", 4u, q_shape),
      test_view(k_packed, "f32", 4u, kv_shape),
      test_view(v_packed, "f32", 4u, kv_shape),
      test_view(query_pos, "i64", 2u, pos_shape),
      test_view(key_pos, "i64", 2u, pos_shape),
      test_view(keep, "bool", 3u, mask_shape),
      test_view(slopes, "f32", 1u, slopes_shape),
      test_view(&window, "i64", 0u, NULL),
  };
  et_kernel_tensor_view_v1 out_views[] = {
      test_view(y_packed, "f32", 4u, q_shape)};
  const et_kernel_call_v1 call =
      test_call("kernel.variant-attention", &request, 8u, in, 1u, out_views);
  dispatch(runtime, &call);
  unpack_heads(y_packed, HEADS, out->attention);
  finish_block_and_logits(runtime, m, out);
}

static void forward_dense_f64_ref(const et_kernel_runtime *runtime,
                                  const mod5_gqa_model *m,
                                  const uint32_t token_ids[TOKENS],
                                  forward_outputs *out) {
  prepare_qkv(runtime, m, token_ids, out);
  const double scale = (double)(1.0f / sqrtf((float)HEAD_WIDTH));
  for (size_t t = 0; t < TOKENS; ++t) {
    for (size_t qh = 0; qh < HEADS; ++qh) {
      const size_t kvh = qh / GROUP;
      const float *q_vec = out->q + t * WIDTH + qh * HEAD_WIDTH;
      double scores[TOKENS];
      double max_s = -INFINITY;
      for (size_t k = 0; k <= t; ++k) {
        const float *k_vec = out->k + k * KV_WIDTH + kvh * HEAD_WIDTH;
        double dot = 0.0;
        for (size_t d = 0; d < HEAD_WIDTH; ++d)
          dot += (double)q_vec[d] * (double)k_vec[d];
        scores[k] = dot * scale;
        if (scores[k] > max_s)
          max_s = scores[k];
      }
      double denom = 0.0;
      double acc[HEAD_WIDTH] = {0.0};
      for (size_t k = 0; k <= t; ++k) {
        const double w = exp(scores[k] - max_s);
        denom += w;
        const float *v_vec = out->v + k * KV_WIDTH + kvh * HEAD_WIDTH;
        for (size_t d = 0; d < HEAD_WIDTH; ++d)
          acc[d] += w * (double)v_vec[d];
      }
      float *dst = out->attention + t * WIDTH + qh * HEAD_WIDTH;
      for (size_t d = 0; d < HEAD_WIDTH; ++d)
        dst[d] = (float)(acc[d] / denom);
    }
  }
  finish_block_and_logits(runtime, m, out);
}

static void forward_paged_fresh(const et_kernel_runtime *runtime,
                                const mod5_gqa_model *m,
                                const uint32_t token_ids[TOKENS],
                                forward_outputs *out) {
  prepare_qkv(runtime, m, token_ids, out);
  const et_paged_kv_config fresh_cfg = {
      .num_blocks = SEQ_BLOCKS,
      .num_layers = 1u,
      .num_kv_heads = KV_HEADS,
      .block_size = BLOCK_SIZE,
      .head_dim = HEAD_WIDTH,
      .max_seqs = 1u,
      .max_blocks_per_seq = SEQ_BLOCKS,
      .reserved = 0u,
  };
  et_paged_kv_pool *pool = NULL;
  uint32_t seq = 0u;
  CHECK(et_paged_kv_create(&fresh_cfg, NULL, 0u, &pool) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_alloc(pool, &seq) == ET_PAGED_KV_OK);
  const float scale = 1.0f / sqrtf((float)HEAD_WIDTH);
  for (uint32_t t = 0; t < TOKENS; ++t) {
    CHECK(et_paged_kv_append_token(pool, seq, out->k + t * KV_WIDTH,
                                   out->v + t * KV_WIDTH) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_decode_attention_v1(pool, seq, 0u, HEADS, scale,
                                          out->q + t * WIDTH,
                                          out->attention + t * WIDTH) ==
          ET_PAGED_KV_OK);
  }
  et_paged_kv_stats st;
  CHECK(et_paged_kv_seq_free(pool, seq) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_stats_get(pool, &st) == ET_PAGED_KV_OK);
  CHECK(st.active_seqs == 0u && st.used_blocks == 0u &&
        st.free_blocks == SEQ_BLOCKS);
  et_paged_kv_destroy(pool);
  finish_block_and_logits(runtime, m, out);
}

static void capture_pool(const et_paged_kv_pool *pool,
                         const float storage[POOL_WORDS], pool_snapshot *out) {
  memset(out, 0, sizeof(*out));
  CHECK(et_paged_kv_stats_get(pool, &out->stats) == ET_PAGED_KV_OK);
  for (uint32_t s = 0; s < MAX_SEQS; ++s) {
    uint32_t len = 0u;
    const et_paged_kv_status st = et_paged_kv_seq_len(pool, s, &len);
    if (st == ET_PAGED_KV_OK) {
      out->alive[s] = 1u;
      out->lengths[s] = len;
      CHECK(et_paged_kv_seq_block_table(pool, s, out->tables[s], SEQ_BLOCKS,
                                        &out->counts[s]) == ET_PAGED_KV_OK);
      CHECK(out->counts[s] <= SEQ_BLOCKS);
      for (uint32_t b = 0; b < out->counts[s]; ++b)
        CHECK(out->tables[s][b] < POOL_BLOCKS);
    } else {
      CHECK(st == ET_PAGED_KV_ERR_INVALID_SEQ);
    }
  }
  for (uint32_t b = 0; b < POOL_BLOCKS; ++b)
    CHECK(et_paged_kv_block_refcount(pool, b, &out->refs[b]) == ET_PAGED_KV_OK);
  memcpy(out->storage, storage, sizeof(out->storage));
}

static void check_cached_kv_bitwise(const et_paged_kv_pool *pool, uint32_t seq,
                                    uint32_t len, const forward_outputs *ref) {
  for (uint32_t t = 0; t < len; ++t) {
    for (uint32_t h = 0; h < KV_HEADS; ++h) {
      float k[HEAD_WIDTH], v[HEAD_WIDTH];
      const size_t off = t * KV_WIDTH + h * HEAD_WIDTH;
      CHECK(et_paged_kv_read_token(pool, seq, t, 0u, h, k, v) ==
            ET_PAGED_KV_OK);
      CHECK(memcmp(k, ref->k + off, sizeof(k)) == 0);
      CHECK(memcmp(v, ref->v + off, sizeof(v)) == 0);
    }
  }
}

static float max_abs_diff(const float *a, const float *b, size_t n,
                          float bound) {
  float m = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    CHECK(isfinite(a[i]) && isfinite(b[i]));
    const float err = fabsf(a[i] - b[i]);
    CHECK(err <= bound);
    if (err > m)
      m = err;
  }
  return m;
}

static int differs_beyond(const float *a, const float *b, size_t n,
                          float threshold) {
  for (size_t i = 0; i < n; ++i) {
    if (fabsf(a[i] - b[i]) > threshold)
      return 1;
  }
  return 0;
}

static et_paged_kv_prefix_key_v1 make_block_key(
    const et_paged_kv_prefix_context_v1 *ctx,
    const et_paged_kv_prefix_key_v1 *prev, const uint32_t *tokens,
    uint32_t block_size) {
  et_paged_kv_prefix_key_v1 key;
  CHECK(et_paged_kv_hash_token_block_with_context_v1(
            ctx, prev, tokens, block_size, &key) == ET_PAGED_KV_OK);
  return key;
}

static void assert_rejected_key(et_paged_kv_pool *pool,
                                const float storage[POOL_WORDS],
                                uint32_t donor_seq, uint32_t recipient_seq,
                                const et_paged_kv_prefix_key_v1 *key,
                                et_paged_kv_status expected_status,
                                const pool_snapshot *before) {
  const et_paged_kv_prefix_key_v1 saved = *key;
  pool_snapshot after;
  uint32_t hit = 91u;
  CHECK(et_paged_kv_prefix_cache_attach_with_context_v1(
            pool, recipient_seq, key, &hit) == expected_status);
  CHECK(hit == 91u && memcmp(key, &saved, sizeof(saved)) == 0);
  capture_pool(pool, storage, &after);
  CHECK(memcmp(before, &after, sizeof(after)) == 0);

  /* Also reject registering on donor's full unindexed logical block 3. */
  CHECK(et_paged_kv_prefix_cache_register_with_context_v1(
            pool, donor_seq, 3u, key) == expected_status);
  CHECK(memcmp(key, &saved, sizeof(saved)) == 0);
  capture_pool(pool, storage, &after);
  CHECK(memcmp(before, &after, sizeof(after)) == 0);
}

static void write_trace(const char *path, const forward_outputs *a,
                        const forward_outputs *b, const forward_outputs *c) {
  FILE *f = fopen(path, "wb");
  CHECK(f != NULL);
  const forward_outputs *seqs[] = {a, b, c};
  for (size_t i = 0; i < ARRAY_COUNT(seqs); ++i) {
    CHECK(fwrite(seqs[i]->q, sizeof(float), ELEMENTS, f) == ELEMENTS);
    CHECK(fwrite(seqs[i]->k, sizeof(float), KV_ELEMENTS, f) == KV_ELEMENTS);
    CHECK(fwrite(seqs[i]->v, sizeof(float), KV_ELEMENTS, f) == KV_ELEMENTS);
    CHECK(fwrite(seqs[i]->attention, sizeof(float), ELEMENTS, f) == ELEMENTS);
    CHECK(fwrite(seqs[i]->block_out, sizeof(float), ELEMENTS, f) == ELEMENTS);
    CHECK(fwrite(seqs[i]->logits, sizeof(float), LOGIT_ELEMENTS, f) ==
          LOGIT_ELEMENTS);
  }
  CHECK(fclose(f) == 0);
}

int main(int argc, char **argv) {
  CHECK(argc == 2);
  et_kernel_runtime *runtime = discover_mod5();

  mod5_gqa_model model;
  init_model(&model);
  const mod5_gqa_model initial_model = model;

  /* Raw V256 byte-to-token-ID mapping (identical to T1 baseline identity). */
  uint8_t vocab_map[VOCAB];
  for (size_t i = 0; i < VOCAB; ++i)
    vocab_map[i] = (uint8_t)i;

  uint8_t model_image[MODEL_BYTES];
  serialize_model_bits(&model, model_image);

  et_paged_kv_prefix_context_v1 ctx;
  sha256_bytes(model_image, sizeof(model_image), ctx.model);
  sha256_bytes(vocab_map, sizeof(vocab_map), ctx.tokenizer);
  compute_producer_config_fp(1u, HEADS, KV_HEADS, HEAD_WIDTH, BLOCK_SIZE, 0u,
                             ctx.producer_config);

  /* Three 8-token prompts sharing a 5-token prefix (2 full blocks + 1 partial
   * tail slot) and diverging at tokens 5, 6, 7. */
  const uint32_t tokens_a[TOKENS] = {17u, 99u, 41u, 13u, 55u, 61u, 72u, 83u};
  const uint32_t tokens_b[TOKENS] = {17u, 99u, 41u, 13u, 55u, 62u, 91u, 104u};
  const uint32_t tokens_c[TOKENS] = {17u, 99u, 41u, 13u, 55u, 63u, 115u, 126u};

  /* Independent reference forwards for all three sequences. */
  forward_outputs dense_a, dense_b, dense_c;
  forward_outputs ref64_a, ref64_b, ref64_c;
  forward_outputs fresh_a, fresh_b, fresh_c;
  forward_dense_mod5(runtime, &model, tokens_a, &dense_a);
  forward_dense_mod5(runtime, &model, tokens_b, &dense_b);
  forward_dense_mod5(runtime, &model, tokens_c, &dense_c);
  forward_dense_f64_ref(runtime, &model, tokens_a, &ref64_a);
  forward_dense_f64_ref(runtime, &model, tokens_b, &ref64_b);
  forward_dense_f64_ref(runtime, &model, tokens_c, &ref64_c);
  forward_paged_fresh(runtime, &model, tokens_a, &fresh_a);
  forward_paged_fresh(runtime, &model, tokens_b, &fresh_b);
  forward_paged_fresh(runtime, &model, tokens_c, &fresh_c);

  /* Create context-bound PKV5 pool backed by caller-owned storage. */
  size_t required_floats = 0u;
  CHECK(et_paged_kv_pool_float_count(&pool_config, &required_floats) ==
            ET_PAGED_KV_OK &&
        required_floats == POOL_WORDS);
  float storage[POOL_WORDS] = {0.0f};
  et_paged_kv_pool *pool = NULL;
  CHECK(et_paged_kv_create_with_prefix_context_v1(
            &pool_config, &ctx, storage, POOL_WORDS, &pool) == ET_PAGED_KV_OK);

  const float scale = 1.0f / sqrtf((float)HEAD_WIDTH);
  pool_snapshot before, after;

  /* ---- Phase 1: Sequence A prefill + multi-block prefix registration ---- */
  uint32_t seq_a = 99u;
  CHECK(et_paged_kv_seq_alloc(pool, &seq_a) == ET_PAGED_KV_OK);
  forward_outputs paged_a, paged_b, paged_c;
  prepare_qkv(runtime, &model, tokens_a, &paged_a);
  for (uint32_t t = 0; t < TOKENS; ++t) {
    CHECK(et_paged_kv_append_token(pool, seq_a, paged_a.k + t * KV_WIDTH,
                                   paged_a.v + t * KV_WIDTH) == ET_PAGED_KV_OK);
    capture_pool(pool, storage, &before);
    CHECK(et_paged_kv_decode_attention_v1(pool, seq_a, 0u, HEADS, scale,
                                          paged_a.q + t * WIDTH,
                                          paged_a.attention + t * WIDTH) ==
          ET_PAGED_KV_OK);
    capture_pool(pool, storage, &after);
    CHECK(memcmp(&before, &after, sizeof(before)) == 0);
    if (t == 0u) {
      /* At t=0, verify distinct KV heads and exact Q->KV group mapping. */
      CHECK(memcmp(paged_a.v, paged_a.v + HEAD_WIDTH,
                   HEAD_WIDTH * sizeof(float)) != 0);
      for (size_t qh = 0; qh < HEADS; ++qh) {
        CHECK(memcmp(paged_a.attention + qh * HEAD_WIDTH,
                     paged_a.v + (qh / GROUP) * HEAD_WIDTH,
                     HEAD_WIDTH * sizeof(float)) == 0);
      }
    }
  }
  finish_block_and_logits(runtime, &model, &paged_a);
  check_cached_kv_bitwise(pool, seq_a, TOKENS, &dense_a);

  /* Register chained context-bound prefix keys for blocks 0, 1, and 2 of A. */
  const et_paged_kv_prefix_key_v1 key0 =
      make_block_key(&ctx, NULL, tokens_a + 0, BLOCK_SIZE);
  const et_paged_kv_prefix_key_v1 key1 =
      make_block_key(&ctx, &key0, tokens_a + 2, BLOCK_SIZE);
  const et_paged_kv_prefix_key_v1 key2_a =
      make_block_key(&ctx, &key1, tokens_a + 4, BLOCK_SIZE);
  CHECK(et_paged_kv_prefix_cache_register_with_context_v1(
            pool, seq_a, 0u, &key0) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_prefix_cache_register_with_context_v1(
            pool, seq_a, 1u, &key1) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_prefix_cache_register_with_context_v1(
            pool, seq_a, 2u, &key2_a) == ET_PAGED_KV_OK);

  /* Allocate sequences B and C before running negative tests on B. */
  uint32_t seq_b = 99u, seq_c = 99u;
  CHECK(et_paged_kv_seq_alloc(pool, &seq_b) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_alloc(pool, &seq_c) == ET_PAGED_KV_OK);
  CHECK(seq_a != seq_b && seq_a != seq_c && seq_b != seq_c);

  /* ---- Phase 2: Exhaustive negative tests ---- */
  capture_pool(pool, storage, &before);
  CHECK(before.stats.active_seqs == 3u && before.stats.used_blocks == 4u &&
        before.stats.free_blocks == 4u && before.stats.shared_blocks == 0u &&
        before.stats.prefix_cached_blocks == 3u &&
        before.stats.cow_copies == 0u && before.stats.prefix_cache_hits == 0u);

  /* 6 distinct context-fingerprint mismatches:
   *   [0] wrong model_fp
   *   [1] wrong tokenizer_fp
   *   [2] wrong kv_config_fp (Hkv=1 vs 2)
   *   [3] wrong kv_config_fp (Dh=2 vs 4)
   *   [4] wrong kv_config_fp (num_layers=2 vs 1)
   *   [5] wrong kv_config_fp (block_size=4 vs 2 in producer_config_fp) */
  et_paged_kv_prefix_context_v1 foreign[6];
  for (size_t i = 0; i < 6u; ++i)
    foreign[i] = ctx;

  uint8_t bad_model_image[MODEL_BYTES];
  memcpy(bad_model_image, model_image, sizeof(bad_model_image));
  bad_model_image[0] ^= 1u;
  sha256_bytes(bad_model_image, sizeof(bad_model_image), foreign[0].model);

  uint8_t bad_vocab_map[VOCAB];
  memcpy(bad_vocab_map, vocab_map, sizeof(bad_vocab_map));
  bad_vocab_map[VOCAB - 1] = vocab_map[VOCAB - 2];
  bad_vocab_map[VOCAB - 2] = vocab_map[VOCAB - 1];
  sha256_bytes(bad_vocab_map, sizeof(bad_vocab_map), foreign[1].tokenizer);

  compute_producer_config_fp(1u, HEADS, 1u, HEAD_WIDTH, BLOCK_SIZE, 0u,
                             foreign[2].producer_config);
  compute_producer_config_fp(1u, HEADS, KV_HEADS, 2u, BLOCK_SIZE, 0u,
                             foreign[3].producer_config);
  compute_producer_config_fp(2u, HEADS, KV_HEADS, HEAD_WIDTH, BLOCK_SIZE, 0u,
                             foreign[4].producer_config);
  compute_producer_config_fp(1u, HEADS, KV_HEADS, HEAD_WIDTH, 4u, 0u,
                             foreign[5].producer_config);

  for (size_t i = 0; i < 6u; ++i) {
    const et_paged_kv_prefix_key_v1 fk =
        make_block_key(&foreign[i], NULL, tokens_b, BLOCK_SIZE);
    assert_rejected_key(pool, storage, seq_a, seq_b, &fk,
                        ET_PAGED_KV_ERR_CONTEXT, &before);
    /* Chaining a foreign context onto a valid predecessor must fail too. */
    et_paged_kv_prefix_key_v1 sentinel_key;
    memset(&sentinel_key, 0x5a, sizeof(sentinel_key));
    const et_paged_kv_prefix_key_v1 saved_sentinel = sentinel_key;
    CHECK(et_paged_kv_hash_token_block_with_context_v1(
              &foreign[i], &key0, tokens_b + 2, BLOCK_SIZE, &sentinel_key) ==
          ET_PAGED_KV_ERR_CONTEXT);
    CHECK(memcmp(&sentinel_key, &saved_sentinel, sizeof(saved_sentinel)) == 0);
  }

  /* Structural key.block_size mismatch (matching context, block_size=4 != 2). */
  const et_paged_kv_prefix_key_v1 bad_bs_key =
      make_block_key(&ctx, NULL, tokens_b, 4u);
  assert_rejected_key(pool, storage, seq_a, seq_b, &bad_bs_key,
                      ET_PAGED_KV_ERR_SHAPE, &before);

  /* Legacy prefix API rejected on context-bound pool. */
  uint8_t legacy_hash[ET_PAGED_KV_HASH_BYTES];
  uint32_t hit = 77u;
  CHECK(et_paged_kv_hash_token_block(NULL, tokens_b, BLOCK_SIZE, legacy_hash) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_prefix_cache_attach(pool, seq_b, legacy_hash, &hit) ==
        ET_PAGED_KV_ERR_STATE);
  CHECK(hit == 77u);
  CHECK(et_paged_kv_prefix_cache_register(pool, seq_a, 3u, legacy_hash) ==
        ET_PAGED_KV_ERR_STATE);
  capture_pool(pool, storage, &after);
  CHECK(memcmp(&before, &after, sizeof(before)) == 0);

  /* Prefix-token mismatches must miss cleanly (hit == 0, zero state change):
   *   1) wrong root block token [17, 98]
   *   2) wrong chained block-1 token [41, 14]
   *   3) unchained block-1 tokens [41, 13] with NULL predecessor */
  const uint32_t bad_blk0_tokens[BLOCK_SIZE] = {17u, 98u};
  const uint32_t bad_blk1_tokens[BLOCK_SIZE] = {41u, 14u};
  const et_paged_kv_prefix_key_v1 miss_keys[3] = {
      make_block_key(&ctx, NULL, bad_blk0_tokens, BLOCK_SIZE),
      make_block_key(&ctx, &key0, bad_blk1_tokens, BLOCK_SIZE),
      make_block_key(&ctx, NULL, tokens_b + 2, BLOCK_SIZE),
  };
  for (size_t i = 0; i < ARRAY_COUNT(miss_keys); ++i) {
    hit = 55u;
    CHECK(et_paged_kv_prefix_cache_attach_with_context_v1(
              pool, seq_b, &miss_keys[i], &hit) == ET_PAGED_KV_OK);
    CHECK(hit == 0u);
    capture_pool(pool, storage, &after);
    CHECK(memcmp(&before, &after, sizeof(before)) == 0);
  }

  /* Non-divisible query-head count rejected cleanly without touching out/pool. */
  float bad_attn[WIDTH];
  for (size_t i = 0; i < WIDTH; ++i)
    bad_attn[i] = -3.25f + (float)i;
  float saved_bad_attn[WIDTH];
  memcpy(saved_bad_attn, bad_attn, sizeof(saved_bad_attn));
  CHECK(et_paged_kv_decode_attention_v1(pool, seq_a, 0u, HEADS - 1u, scale,
                                        paged_a.q, bad_attn) ==
        ET_PAGED_KV_ERR_SHAPE);
  CHECK(memcmp(bad_attn, saved_bad_attn, sizeof(saved_bad_attn)) == 0);
  capture_pool(pool, storage, &after);
  CHECK(memcmp(&before, &after, sizeof(before)) == 0);

  /* ---- Phase 3: Sequences B & C hit registered prefix with ZERO copies ---- */
  prepare_qkv(runtime, &model, tokens_b, &paged_b);
  prepare_qkv(runtime, &model, tokens_c, &paged_c);

  /* Shared prefix Q/K/V projections must match A bitwise on positions 0..4. */
  CHECK(memcmp(paged_b.q, paged_a.q, PREFIX_TOKENS * WIDTH * sizeof(float)) ==
        0);
  CHECK(memcmp(paged_c.q, paged_a.q, PREFIX_TOKENS * WIDTH * sizeof(float)) ==
        0);
  CHECK(memcmp(paged_b.k, paged_a.k,
               PREFIX_TOKENS * KV_WIDTH * sizeof(float)) == 0);
  CHECK(memcmp(paged_c.k, paged_a.k,
               PREFIX_TOKENS * KV_WIDTH * sizeof(float)) == 0);
  CHECK(memcmp(paged_b.v, paged_a.v,
               PREFIX_TOKENS * KV_WIDTH * sizeof(float)) == 0);
  CHECK(memcmp(paged_c.v, paged_a.v,
               PREFIX_TOKENS * KV_WIDTH * sizeof(float)) == 0);

  /* Compute prefix keys independently from B's and C's own token arrays. */
  const et_paged_kv_prefix_key_v1 b_k0 =
      make_block_key(&ctx, NULL, tokens_b + 0, BLOCK_SIZE);
  const et_paged_kv_prefix_key_v1 b_k1 =
      make_block_key(&ctx, &b_k0, tokens_b + 2, BLOCK_SIZE);
  const et_paged_kv_prefix_key_v1 c_k0 =
      make_block_key(&ctx, NULL, tokens_c + 0, BLOCK_SIZE);
  const et_paged_kv_prefix_key_v1 c_k1 =
      make_block_key(&ctx, &c_k0, tokens_c + 2, BLOCK_SIZE);

  /* Attach blocks 0, 1, 2 for B; verify zero physical copies and exact KV
   * storage invariance. Also decode live GQA attention at block boundaries. */
  float storage_before_hits[POOL_WORDS];
  memcpy(storage_before_hits, storage, sizeof(storage_before_hits));

  /* Reuse donor prefix rows 0..3 after verifying Q/K/V bitwise parity, and also
   * run live paged decode attention directly against the shared blocks at
   * t=1 (len 2), t=3 (len 4), and t=4 (len 5)! */
  memcpy(paged_b.attention, paged_a.attention, 4u * WIDTH * sizeof(float));
  memcpy(paged_c.attention, paged_a.attention, 4u * WIDTH * sizeof(float));

  hit = 0u;
  CHECK(et_paged_kv_prefix_cache_attach_with_context_v1(pool, seq_b, &b_k0,
                                                        &hit) ==
            ET_PAGED_KV_OK &&
        hit == 1u);
  {
    float check_row[WIDTH];
    CHECK(et_paged_kv_decode_attention_v1(pool, seq_b, 0u, HEADS, scale,
                                          paged_b.q + 1u * WIDTH,
                                          check_row) == ET_PAGED_KV_OK);
    CHECK(memcmp(check_row, paged_a.attention + 1u * WIDTH,
                 sizeof(check_row)) == 0);
  }
  hit = 0u;
  CHECK(et_paged_kv_prefix_cache_attach_with_context_v1(pool, seq_b, &b_k1,
                                                        &hit) ==
            ET_PAGED_KV_OK &&
        hit == 1u);
  {
    float check_row[WIDTH];
    CHECK(et_paged_kv_decode_attention_v1(pool, seq_b, 0u, HEADS, scale,
                                          paged_b.q + 3u * WIDTH,
                                          check_row) == ET_PAGED_KV_OK);
    CHECK(memcmp(check_row, paged_a.attention + 3u * WIDTH,
                 sizeof(check_row)) == 0);
  }
  hit = 0u;
  CHECK(et_paged_kv_prefix_cache_attach_with_context_v1(pool, seq_b, &key2_a,
                                                        &hit) ==
            ET_PAGED_KV_OK &&
        hit == 1u);

  /* Attach blocks 0, 1, 2 for C with zero physical copies. */
  hit = 0u;
  CHECK(et_paged_kv_prefix_cache_attach_with_context_v1(pool, seq_c, &c_k0,
                                                        &hit) ==
            ET_PAGED_KV_OK &&
        hit == 1u);
  {
    float check_row[WIDTH];
    CHECK(et_paged_kv_decode_attention_v1(pool, seq_c, 0u, HEADS, scale,
                                          paged_c.q + 1u * WIDTH,
                                          check_row) == ET_PAGED_KV_OK);
    CHECK(memcmp(check_row, paged_a.attention + 1u * WIDTH,
                 sizeof(check_row)) == 0);
  }
  hit = 0u;
  CHECK(et_paged_kv_prefix_cache_attach_with_context_v1(pool, seq_c, &c_k1,
                                                        &hit) ==
            ET_PAGED_KV_OK &&
        hit == 1u);
  {
    float check_row[WIDTH];
    CHECK(et_paged_kv_decode_attention_v1(pool, seq_c, 0u, HEADS, scale,
                                          paged_c.q + 3u * WIDTH,
                                          check_row) == ET_PAGED_KV_OK);
    CHECK(memcmp(check_row, paged_a.attention + 3u * WIDTH,
                 sizeof(check_row)) == 0);
  }
  hit = 0u;
  CHECK(et_paged_kv_prefix_cache_attach_with_context_v1(pool, seq_c, &key2_a,
                                                        &hit) ==
            ET_PAGED_KV_OK &&
        hit == 1u);

  /* Verify zero physical copies, exact refcounts (3,3,3,1), and byte-identical
   * physical KV pool after all 6 context-bound prefix hits! */
  capture_pool(pool, storage, &after);
  CHECK(memcmp(storage_before_hits, after.storage,
               sizeof(storage_before_hits)) == 0);
  CHECK(after.stats.used_blocks == 4u && after.stats.free_blocks == 4u &&
        after.stats.shared_blocks == 3u &&
        after.stats.prefix_cached_blocks == 3u &&
        after.stats.cow_copies == 0u && after.stats.prefix_cache_hits == 6u);
  CHECK(after.tables[seq_b][0] == after.tables[seq_a][0] &&
        after.tables[seq_b][1] == after.tables[seq_a][1] &&
        after.tables[seq_b][2] == after.tables[seq_a][2]);
  CHECK(after.tables[seq_c][0] == after.tables[seq_a][0] &&
        after.tables[seq_c][1] == after.tables[seq_a][1] &&
        after.tables[seq_c][2] == after.tables[seq_a][2]);
  const uint32_t phys_blk0 = after.tables[seq_a][0];
  const uint32_t phys_blk1 = after.tables[seq_a][1];
  const uint32_t phys_blk2 = after.tables[seq_a][2];
  const uint32_t phys_blk3_a = after.tables[seq_a][3];
  CHECK(after.refs[phys_blk0] == 3u && after.refs[phys_blk1] == 3u &&
        after.refs[phys_blk2] == 3u && after.refs[phys_blk3_a] == 1u);

  /* Truncate B and C to the 5-token shared prefix: block 2 is now a shared
   * partially-filled tail block (slot 0 filled, slot 1 free, refcount == 3). */
  CHECK(et_paged_kv_seq_truncate(pool, seq_b, PREFIX_TOKENS) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_truncate(pool, seq_c, PREFIX_TOKENS) == ET_PAGED_KV_OK);

  /* Live GQA decode attention at t=4 (len 5) on shared partial tail block. */
  CHECK(et_paged_kv_decode_attention_v1(pool, seq_b, 0u, HEADS, scale,
                                        paged_b.q + 4u * WIDTH,
                                        paged_b.attention + 4u * WIDTH) ==
        ET_PAGED_KV_OK);
  CHECK(et_paged_kv_decode_attention_v1(pool, seq_c, 0u, HEADS, scale,
                                        paged_c.q + 4u * WIDTH,
                                        paged_c.attention + 4u * WIDTH) ==
        ET_PAGED_KV_OK);
  CHECK(memcmp(paged_b.attention + 4u * WIDTH, paged_a.attention + 4u * WIDTH,
               WIDTH * sizeof(float)) == 0);
  CHECK(memcmp(paged_c.attention + 4u * WIDTH, paged_a.attention + 4u * WIDTH,
               WIDTH * sizeof(float)) == 0);

  /* ---- Phase 4: Divergent suffixes trigger CoW ONLY on partial tail ---- */
  /* Sequence B: t=5 triggers CoW on phys_blk2; t=6,7 allocate fresh block 3. */
  CHECK(et_paged_kv_append_token(pool, seq_b, paged_b.k + 5u * KV_WIDTH,
                                 paged_b.v + 5u * KV_WIDTH) == ET_PAGED_KV_OK);
  capture_pool(pool, storage, &after);
  CHECK(after.stats.cow_copies == 1u && after.stats.used_blocks == 5u &&
        after.stats.shared_blocks == 3u && after.stats.prefix_cache_hits == 6u);
  CHECK(after.tables[seq_b][0] == phys_blk0 &&
        after.tables[seq_b][1] == phys_blk1 &&
        after.tables[seq_b][2] != phys_blk2);
  CHECK(after.refs[phys_blk0] == 3u && after.refs[phys_blk1] == 3u &&
        after.refs[phys_blk2] == 2u && after.refs[after.tables[seq_b][2]] == 1u);
  check_cached_kv_bitwise(pool, seq_a, TOKENS, &dense_a);
  check_cached_kv_bitwise(pool, seq_b, 6u, &dense_b);
  check_cached_kv_bitwise(pool, seq_c, PREFIX_TOKENS, &dense_c);
  CHECK(et_paged_kv_decode_attention_v1(pool, seq_b, 0u, HEADS, scale,
                                        paged_b.q + 5u * WIDTH,
                                        paged_b.attention + 5u * WIDTH) ==
        ET_PAGED_KV_OK);
  for (uint32_t t = 6u; t < TOKENS; ++t) {
    CHECK(et_paged_kv_append_token(pool, seq_b, paged_b.k + t * KV_WIDTH,
                                   paged_b.v + t * KV_WIDTH) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_decode_attention_v1(pool, seq_b, 0u, HEADS, scale,
                                          paged_b.q + t * WIDTH,
                                          paged_b.attention + t * WIDTH) ==
          ET_PAGED_KV_OK);
  }
  finish_block_and_logits(runtime, &model, &paged_b);
  capture_pool(pool, storage, &after);
  CHECK(after.stats.cow_copies == 1u && after.stats.used_blocks == 6u &&
        after.stats.free_blocks == 2u);

  /* Sequence C: t=5 triggers CoW on phys_blk2; t=6,7 allocate fresh block 3. */
  CHECK(et_paged_kv_append_token(pool, seq_c, paged_c.k + 5u * KV_WIDTH,
                                 paged_c.v + 5u * KV_WIDTH) == ET_PAGED_KV_OK);
  capture_pool(pool, storage, &after);
  CHECK(after.stats.cow_copies == 2u && after.stats.used_blocks == 7u &&
        after.stats.shared_blocks == 2u && after.stats.prefix_cache_hits == 6u);
  CHECK(after.tables[seq_c][0] == phys_blk0 &&
        after.tables[seq_c][1] == phys_blk1 &&
        after.tables[seq_c][2] != phys_blk2 &&
        after.tables[seq_c][2] != after.tables[seq_b][2]);
  CHECK(after.refs[phys_blk0] == 3u && after.refs[phys_blk1] == 3u &&
        after.refs[phys_blk2] == 1u && after.refs[after.tables[seq_c][2]] == 1u);
  CHECK(et_paged_kv_decode_attention_v1(pool, seq_c, 0u, HEADS, scale,
                                        paged_c.q + 5u * WIDTH,
                                        paged_c.attention + 5u * WIDTH) ==
        ET_PAGED_KV_OK);
  for (uint32_t t = 6u; t < TOKENS; ++t) {
    CHECK(et_paged_kv_append_token(pool, seq_c, paged_c.k + t * KV_WIDTH,
                                   paged_c.v + t * KV_WIDTH) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_decode_attention_v1(pool, seq_c, 0u, HEADS, scale,
                                          paged_c.q + t * WIDTH,
                                          paged_c.attention + t * WIDTH) ==
          ET_PAGED_KV_OK);
  }
  finish_block_and_logits(runtime, &model, &paged_c);

  /* Verify final active pool state (100% utilized: 8/8 blocks, 2 shared full
   * prefix blocks across A/B/C, 6 prefix hits, exactly 2 tail-block CoWs). */
  capture_pool(pool, storage, &after);
  CHECK(after.stats.active_seqs == 3u && after.stats.used_blocks == 8u &&
        after.stats.free_blocks == 0u && after.stats.shared_blocks == 2u &&
        after.stats.prefix_cached_blocks == 3u &&
        after.stats.cow_copies == 2u && after.stats.prefix_cache_hits == 6u);
  CHECK(after.refs[phys_blk0] == 3u && after.refs[phys_blk1] == 3u);
  check_cached_kv_bitwise(pool, seq_a, TOKENS, &dense_a);
  check_cached_kv_bitwise(pool, seq_b, TOKENS, &dense_b);
  check_cached_kv_bitwise(pool, seq_c, TOKENS, &dense_c);

  /* ---- Phase 5: Bitwise & exact parity assertions across A, B, C ---- */
  CHECK(memcmp(&model, &initial_model, sizeof(model)) == 0);

  /* 5a. Bitwise parity: prefix-shared+CoW paged vs fresh isolated paged. */
  const forward_outputs *shared_list[3] = {&paged_a, &paged_b, &paged_c};
  const forward_outputs *fresh_list[3] = {&fresh_a, &fresh_b, &fresh_c};
  const forward_outputs *dense_list[3] = {&dense_a, &dense_b, &dense_c};
  const forward_outputs *ref64_list[3] = {&ref64_a, &ref64_b, &ref64_c};

  float max_dense_attn_err = 0.0f;
  float max_dense_block_err = 0.0f;
  float max_dense_logit_err = 0.0f;
  float max_f64_attn_err = 0.0f;
  float max_f64_logit_err = 0.0f;

  for (size_t s = 0; s < 3u; ++s) {
    CHECK(memcmp(shared_list[s]->attention, fresh_list[s]->attention,
                 sizeof(shared_list[s]->attention)) == 0);
    CHECK(memcmp(shared_list[s]->block_out, fresh_list[s]->block_out,
                 sizeof(shared_list[s]->block_out)) == 0);
    CHECK(memcmp(shared_list[s]->logits, fresh_list[s]->logits,
                 sizeof(shared_list[s]->logits)) == 0);
    /* Bitwise parity against independent binary64 dense GQA full-prefix ref. */
    CHECK(memcmp(shared_list[s]->attention, ref64_list[s]->attention,
                 sizeof(shared_list[s]->attention)) == 0);
    CHECK(memcmp(shared_list[s]->block_out, ref64_list[s]->block_out,
                 sizeof(shared_list[s]->block_out)) == 0);
    CHECK(memcmp(shared_list[s]->logits, ref64_list[s]->logits,
                 sizeof(shared_list[s]->logits)) == 0);

    const float ae = max_abs_diff(shared_list[s]->attention,
                                  dense_list[s]->attention, ELEMENTS, 1e-6f);
    const float be = max_abs_diff(shared_list[s]->block_out,
                                  dense_list[s]->block_out, ELEMENTS, 2e-6f);
    const float le = max_abs_diff(shared_list[s]->logits, dense_list[s]->logits,
                                  LOGIT_ELEMENTS, 2e-6f);
    const float ae64 = max_abs_diff(shared_list[s]->attention,
                                    ref64_list[s]->attention, ELEMENTS, 1e-6f);
    const float le64 = max_abs_diff(
        shared_list[s]->logits, ref64_list[s]->logits, LOGIT_ELEMENTS, 2e-6f);
    if (ae > max_dense_attn_err)
      max_dense_attn_err = ae;
    if (be > max_dense_block_err)
      max_dense_block_err = be;
    if (le > max_dense_logit_err)
      max_dense_logit_err = le;
    if (ae64 > max_f64_attn_err)
      max_f64_attn_err = ae64;
    if (le64 > max_f64_logit_err)
      max_f64_logit_err = le64;

    /* Verify GQA non-degeneracy: both query heads in each KV group differ. */
    for (size_t kvh = 0; kvh < KV_HEADS; ++kvh) {
      int distinct = 0;
      for (size_t t = 1; t < TOKENS; ++t) {
        const float *h0 =
            shared_list[s]->attention + t * WIDTH + kvh * GROUP * HEAD_WIDTH;
        distinct |= differs_beyond(h0, h0 + HEAD_WIDTH, HEAD_WIDTH, 1e-6f);
      }
      CHECK(distinct);
    }
  }

  /* 5b. Bitwise prefix invariance across A, B, C on tokens 0..4, and strict
   * pairwise divergence on suffix tokens 5..7. */
  const size_t prefix_attn_bytes = PREFIX_TOKENS * WIDTH * sizeof(float);
  const size_t prefix_logit_bytes = PREFIX_TOKENS * VOCAB * sizeof(float);
  CHECK(memcmp(paged_a.attention, paged_b.attention, prefix_attn_bytes) == 0);
  CHECK(memcmp(paged_a.attention, paged_c.attention, prefix_attn_bytes) == 0);
  CHECK(memcmp(paged_a.block_out, paged_b.block_out, prefix_attn_bytes) == 0);
  CHECK(memcmp(paged_a.block_out, paged_c.block_out, prefix_attn_bytes) == 0);
  CHECK(memcmp(paged_a.logits, paged_b.logits, prefix_logit_bytes) == 0);
  CHECK(memcmp(paged_a.logits, paged_c.logits, prefix_logit_bytes) == 0);

  for (size_t t = PREFIX_TOKENS; t < TOKENS; ++t) {
    CHECK(differs_beyond(paged_a.attention + t * WIDTH,
                         paged_b.attention + t * WIDTH, WIDTH, 1e-6f));
    CHECK(differs_beyond(paged_a.attention + t * WIDTH,
                         paged_c.attention + t * WIDTH, WIDTH, 1e-6f));
    CHECK(differs_beyond(paged_b.attention + t * WIDTH,
                         paged_c.attention + t * WIDTH, WIDTH, 1e-6f));
    CHECK(differs_beyond(paged_a.logits + t * VOCAB, paged_b.logits + t * VOCAB,
                         VOCAB, 1e-6f));
    CHECK(differs_beyond(paged_a.logits + t * VOCAB, paged_c.logits + t * VOCAB,
                         VOCAB, 1e-6f));
    CHECK(differs_beyond(paged_b.logits + t * VOCAB, paged_c.logits + t * VOCAB,
                         VOCAB, 1e-6f));
  }

  /* ---- Phase 6: Pool exhaustion (OOM) during CoW fork/append rollback ---- */
  /* Pool is at 8/8 blocks (free_blocks == 0). Zero-copy fork still succeeds. */
  uint32_t seq_d = 99u;
  CHECK(et_paged_kv_seq_fork(pool, seq_a, &seq_d) == ET_PAGED_KV_OK);
  capture_pool(pool, storage, &before);
  CHECK(before.stats.active_seqs == 4u && before.stats.used_blocks == 8u &&
        before.stats.free_blocks == 0u && before.stats.cow_copies == 2u &&
        before.refs[phys_blk0] == 4u && before.refs[phys_blk1] == 4u &&
        before.refs[phys_blk2] == 2u && before.refs[phys_blk3_a] == 2u);

  /* OOM on seq table exhaustion during fork (active_seqs == MAX_SEQS). */
  uint32_t bad_seq = 123u;
  CHECK(et_paged_kv_seq_fork(pool, seq_a, &bad_seq) == ET_PAGED_KV_ERR_OOM_SEQS);
  CHECK(bad_seq == 123u);
  capture_pool(pool, storage, &after);
  CHECK(memcmp(&before, &after, sizeof(before)) == 0);

  /* Truncate seq_d to length 7 (shared partial tail block phys_blk3_a with
   * refcount == 2 and free_blocks == 0). Single-token CoW append must fail
   * with ET_PAGED_KV_ERR_OOM_BLOCKS and leave all state/refcounts/parent KV
   * bitwise unchanged. */
  CHECK(et_paged_kv_seq_truncate(pool, seq_d, 7u) == ET_PAGED_KV_OK);
  capture_pool(pool, storage, &before);
  CHECK(before.lengths[seq_d] == 7u && before.refs[phys_blk3_a] == 2u &&
        before.stats.free_blocks == 0u);
  CHECK(et_paged_kv_append_token(pool, seq_d, paged_b.k + 7u * KV_WIDTH,
                                 paged_b.v + 7u * KV_WIDTH) ==
        ET_PAGED_KV_ERR_OOM_BLOCKS);
  capture_pool(pool, storage, &after);
  CHECK(memcmp(&before, &after, sizeof(before)) == 0);

  /* Truncate seq_d to length 5 (shared partial block phys_blk2, refcount == 2,
   * free_blocks == 0). Multi-token CoW + new-block append must also roll back
   * atomically with ET_PAGED_KV_ERR_OOM_BLOCKS. */
  CHECK(et_paged_kv_seq_truncate(pool, seq_d, 5u) == ET_PAGED_KV_OK);
  capture_pool(pool, storage, &before);
  CHECK(before.lengths[seq_d] == 5u && before.refs[phys_blk2] == 2u &&
        before.refs[phys_blk3_a] == 1u && before.stats.free_blocks == 0u);
  CHECK(et_paged_kv_append_tokens(pool, seq_d, 2u, paged_c.k + 5u * KV_WIDTH,
                                  paged_c.v + 5u * KV_WIDTH) ==
        ET_PAGED_KV_ERR_OOM_BLOCKS);
  capture_pool(pool, storage, &after);
  CHECK(memcmp(&before, &after, sizeof(before)) == 0);

  /* Verify parent A's K/V and decode attention remain bitwise intact. */
  check_cached_kv_bitwise(pool, seq_a, TOKENS, &dense_a);
  {
    float check_row[WIDTH];
    CHECK(et_paged_kv_decode_attention_v1(pool, seq_a, 0u, HEADS, scale,
                                          paged_a.q + 7u * WIDTH,
                                          check_row) == ET_PAGED_KV_OK);
    CHECK(memcmp(check_row, paged_a.attention + 7u * WIDTH,
                 sizeof(check_row)) == 0);
  }

  /* ---- Phase 7: Staged release & zero-leak cleanup ---- */
  CHECK(et_paged_kv_seq_free(pool, seq_d) == ET_PAGED_KV_OK);
  /* Free donor seq_a first; verify key2_a evicted, while blk0 & blk1 remain
   * shared by B and C with refcount == 2 and intact K/V + decode attention. */
  CHECK(et_paged_kv_seq_free(pool, seq_a) == ET_PAGED_KV_OK);
  capture_pool(pool, storage, &after);
  CHECK(after.stats.active_seqs == 2u && after.stats.used_blocks == 6u &&
        after.stats.free_blocks == 2u && after.stats.shared_blocks == 2u &&
        after.stats.prefix_cached_blocks == 2u &&
        after.refs[phys_blk0] == 2u && after.refs[phys_blk1] == 2u &&
        after.refs[phys_blk2] == 0u && after.refs[phys_blk3_a] == 0u);
  /* Confirm key2_a was evicted when donor seq_a released phys_blk2. */
  {
    uint32_t mid_probe = 99u;
    CHECK(et_paged_kv_seq_alloc(pool, &mid_probe) == ET_PAGED_KV_OK);
    hit = 88u;
    CHECK(et_paged_kv_prefix_cache_attach_with_context_v1(
              pool, mid_probe, &key2_a, &hit) == ET_PAGED_KV_OK &&
          hit == 0u);
    CHECK(et_paged_kv_seq_free(pool, mid_probe) == ET_PAGED_KV_OK);
  }
  check_cached_kv_bitwise(pool, seq_b, TOKENS, &dense_b);
  check_cached_kv_bitwise(pool, seq_c, TOKENS, &dense_c);
  {
    float check_b[WIDTH], check_c[WIDTH];
    CHECK(et_paged_kv_decode_attention_v1(pool, seq_b, 0u, HEADS, scale,
                                          paged_b.q + 7u * WIDTH,
                                          check_b) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_decode_attention_v1(pool, seq_c, 0u, HEADS, scale,
                                          paged_c.q + 7u * WIDTH,
                                          check_c) == ET_PAGED_KV_OK);
    CHECK(memcmp(check_b, paged_b.attention + 7u * WIDTH, sizeof(check_b)) == 0);
    CHECK(memcmp(check_c, paged_c.attention + 7u * WIDTH, sizeof(check_c)) == 0);
  }

  /* Free seq_b, verify seq_c still intact. */
  CHECK(et_paged_kv_seq_free(pool, seq_b) == ET_PAGED_KV_OK);
  capture_pool(pool, storage, &after);
  CHECK(after.stats.active_seqs == 1u && after.stats.used_blocks == 4u &&
        after.stats.free_blocks == 4u && after.stats.shared_blocks == 0u &&
        after.stats.prefix_cached_blocks == 2u &&
        after.refs[phys_blk0] == 1u && after.refs[phys_blk1] == 1u);
  check_cached_kv_bitwise(pool, seq_c, TOKENS, &dense_c);

  /* Free final sequence seq_c -> zero leaked blocks, zero refcounts, empty
   * prefix registry! */
  CHECK(et_paged_kv_seq_free(pool, seq_c) == ET_PAGED_KV_OK);
  capture_pool(pool, storage, &after);
  CHECK(after.stats.active_seqs == 0u && after.stats.used_blocks == 0u &&
        after.stats.free_blocks == POOL_BLOCKS &&
        after.stats.shared_blocks == 0u &&
        after.stats.prefix_cached_blocks == 0u &&
        after.stats.cow_copies == 2u && after.stats.prefix_cache_hits == 6u);
  for (uint32_t b = 0; b < POOL_BLOCKS; ++b)
    CHECK(after.refs[b] == 0u);

  /* Confirm all 3 previously registered keys miss after full release. */
  uint32_t probe = 99u;
  CHECK(et_paged_kv_seq_alloc(pool, &probe) == ET_PAGED_KV_OK);
  const et_paged_kv_prefix_key_v1 all_keys[3] = {key0, key1, key2_a};
  for (size_t i = 0; i < ARRAY_COUNT(all_keys); ++i) {
    hit = 88u;
    CHECK(et_paged_kv_prefix_cache_attach_with_context_v1(
              pool, probe, &all_keys[i], &hit) == ET_PAGED_KV_OK &&
          hit == 0u);
  }
  CHECK(et_paged_kv_seq_free(pool, probe) == ET_PAGED_KV_OK);
  capture_pool(pool, storage, &after);
  CHECK(after.stats.active_seqs == 0u && after.stats.used_blocks == 0u &&
        after.stats.free_blocks == POOL_BLOCKS &&
        after.stats.prefix_cached_blocks == 0u);

  et_paged_kv_destroy(pool);
  write_trace(argv[1], &paged_a, &paged_b, &paged_c);
  et_kernel_runtime_destroy(runtime);

  printf("PKV5/MOD5 GQA prefix reuse PASS: Hq=%u Hkv=%u Dh=%u seqs=3 "
         "tokens=%u prefix=%u hits=6 cow_copies=2 context_rejects=12 "
         "shape_rejects=2 token_misses=3 oom_rollbacks=3 "
         "dense_err=(%.9g,%.9g,%.9g) f64_err=(%.9g,%.9g) leaked_blocks=0\n",
         (unsigned)HEADS, (unsigned)KV_HEADS, (unsigned)HEAD_WIDTH,
         (unsigned)TOKENS, (unsigned)PREFIX_TOKENS, (double)max_dense_attn_err,
         (double)max_dense_block_err, (double)max_dense_logit_err,
         (double)max_f64_attn_err, (double)max_f64_logit_err);
  return EXIT_SUCCESS;
}
