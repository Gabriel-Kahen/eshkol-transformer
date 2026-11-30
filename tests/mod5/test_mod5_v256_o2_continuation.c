#include "mod5_test.h"
#include "mod5_v256_c2_transfer.h"
#include "o2_optimizer_internal.h"

#include <float.h>
#include <inttypes.h>

#pragma STDC FP_CONTRACT OFF

enum {
  TOKENS = 8,
  WIDTH = 16,
  FFN_WIDTH = 32,
  HEADS = 4,
  KV_HEADS = 2,
  HEAD_WIDTH = 4,
  KV_WIDTH = KV_HEADS * HEAD_WIDTH,
  VOCAB = 256,
  LOGIT_COUNT = TOKENS * VOCAB,
  UNTIED_PARAMS = 12,
  TIED_PARAMS = 11,
  UPDATE_COUNT = 6,
  SPLIT_UPDATE = 2,
  MOMENT_COUNT = 2,
  OPTION_COUNT = ET_O2_OPTION_WEIGHT_DECAY + 1,
  TOTAL_TIED_WORDS = 6448,
  TOTAL_UNTIED_WORDS = 10544
};

enum slot_id {
  SLOT_WK = 0,
  SLOT_WO = 1,
  SLOT_WQ = 2,
  SLOT_WV = 3,
  SLOT_WDOWN = 4,
  SLOT_WGATE = 5,
  SLOT_WUP = 6,
  SLOT_GAMMA1 = 7,
  SLOT_GAMMA2 = 8,
  SLOT_WHEAD = 9,
  SLOT_GAMMA_FINAL = 10,
  SLOT_WEMB = 11
};

typedef struct slot_spec {
  size_t rank;
  uint64_t extents[2];
  size_t count;
  size_t offset;
} slot_spec;

static const slot_spec ROSTER[UNTIED_PARAMS] = {
    {2u, {8u, 16u}, 128u, 0u},
    {2u, {16u, 16u}, 256u, 128u},
    {2u, {16u, 16u}, 256u, 384u},
    {2u, {8u, 16u}, 128u, 640u},
    {2u, {16u, 32u}, 512u, 768u},
    {2u, {32u, 16u}, 512u, 1280u},
    {2u, {32u, 16u}, 512u, 1792u},
    {1u, {16u, 0u}, 16u, 2304u},
    {1u, {16u, 0u}, 16u, 2320u},
    {2u, {256u, 16u}, 4096u, 2336u},
    {1u, {16u, 0u}, 16u, 6432u},
    {2u, {256u, 16u}, 4096u, 6448u},
};

/* Exact six documents from tests/mod5/mod5_v256_c2_fixture.py. Each document
 * has 8 input tokens (doc[0..7]) and 8 next-token targets (doc[1..8]), with
 * repeated input tokens exercising embedding gradient accumulation. */
static const uint8_t DOCUMENTS[UPDATE_COUNT][TOKENS + 1] = {
    {0u, 34u, 34u, 197u, 4u, 7u, 219u, 12u, 255u},
    {163u, 5u, 13u, 230u, 17u, 5u, 111u, 27u, 31u},
    {127u, 140u, 253u, 23u, 129u, 94u, 23u, 89u, 41u},
    {54u, 67u, 92u, 54u, 203u, 109u, 126u, 9u, 190u},
    {200u, 240u, 120u, 16u, 120u, 72u, 36u, 18u, 1u},
    {85u, 186u, 3u, 222u, 245u, 56u, 245u, 251u, 2u},
};

/* Global-L2 clip max 0.5f actively clips the initial V256 decoder gradients
 * while keeping updates well-conditioned across linear warmup and decay. */
static const uint32_t CLIP_MAX_BITS = UINT32_C(0x3f000000); /* 0.5f */

static const uint32_t RUN_OPTIONS[OPTION_COUNT] = {
    UINT32_C(0x3c800000), /* learning_rate = 0.015625f */
    UINT32_C(0x3f600000), /* beta1 = 0.875f */
    UINT32_C(0x3f780000), /* beta2 = 0.96875f */
    UINT32_C(0x35800000), /* epsilon = 2^-20 */
    UINT32_C(0x3c800000), /* weight_decay = 0.015625f */
};

static const uint32_t FRESH_OPTIONS[OPTION_COUNT] = {
    UINT32_C(0x00000000), /* learning_rate = 0.0f */
    UINT32_C(0x3f000000), /* beta1 = 0.5f */
    UINT32_C(0x3f400000), /* beta2 = 0.75f */
    UINT32_C(0x37800000), /* epsilon = 2^-16 */
    UINT32_C(0x00000000), /* weight_decay = 0.0f */
};

typedef struct live_model {
  int tied;
  size_t param_count;
  size_t total_words;
  et_f32_parameter *parameters[UNTIED_PARAMS];
  et_o2_optimizer *optimizer;
} live_model;

typedef struct state_bits {
  int tied;
  size_t param_count;
  size_t total_words;
  uint32_t values[TOTAL_UNTIED_WORDS];
  uint32_t moments[MOMENT_COUNT][TOTAL_UNTIED_WORDS];
  uint32_t options[UNTIED_PARAMS][OPTION_COUNT];
  uint64_t completed;
  uint32_t schedule_factor;
  uint32_t eval_logits[LOGIT_COUNT];
  uint64_t eval_loss_bits;
} state_bits;

typedef struct decoder_activations {
  float x[TOKENS * WIDTH];
  float norm1[TOKENS * WIDTH];
  float q[TOKENS * WIDTH];
  float k[TOKENS * KV_WIDTH];
  float v[TOKENS * KV_WIDTH];
  float attn[TOKENS * WIDTH];
  float proj[TOKENS * WIDTH];
  float res1[TOKENS * WIDTH];
  float norm2[TOKENS * WIDTH];
  float gate[TOKENS * FFN_WIDTH];
  float up[TOKENS * FFN_WIDTH];
  float hidden[TOKENS * FFN_WIDTH];
  float down[TOKENS * WIDTH];
  float res2[TOKENS * WIDTH];
  float norm_final[TOKENS * WIDTH];
  float logits[LOGIT_COUNT];
} decoder_activations;

static uint32_t f32_to_bits(float value) {
  uint32_t bits = 0u;
  memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static uint64_t f64_to_bits(double value) {
  uint64_t bits = 0u;
  memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static size_t variant_param_count(int tied) {
  return tied ? (size_t)TIED_PARAMS : (size_t)UNTIED_PARAMS;
}

static size_t variant_total_words(int tied) {
  return tied ? (size_t)TOTAL_TIED_WORDS : (size_t)TOTAL_UNTIED_WORDS;
}

static et_o2_state_reconstruct_config_v1 make_run_config(int tied,
                                                         uint64_t completed) {
  return (et_o2_state_reconstruct_config_v1){
      .struct_size = sizeof(et_o2_state_reconstruct_config_v1),
      .clip_kind = ET_O2_CLIP_GLOBAL_L2,
      .clip_max_bits = CLIP_MAX_BITS,
      .schedule_kind = ET_O2_SCHEDULE_LINEAR,
      .minimum_ratio_bits = UINT32_C(0x3e800000), /* 0.25f */
      .warmup_updates = 4u,
      .total_updates = UPDATE_COUNT,
      .completed_updates = completed,
      .parameter_count = variant_param_count(tied),
  };
}

/* Exact deterministic V256 weight initializer matching mod5_v256_fixture.py
 * and tied_model() in mod5_v256_gradient.py. */
static void fill_initial_weights(uint32_t *values, int tied) {
  memset(values, 0, TOTAL_UNTIED_WORDS * sizeof(*values));
  const size_t count = variant_param_count(tied);
  for (size_t slot = 0u; slot < count; ++slot) {
    const size_t source_slot =
        (tied && slot == SLOT_WHEAD) ? (size_t)SLOT_WEMB : slot;
    const float base = ROSTER[source_slot].rank == 1u ? 1.0f : 0.0f;
    for (size_t i = 0u; i < ROSTER[slot].count; ++i) {
      const int seed =
          (int)((29u * source_slot + 11u * i + i / 5u) % 37u) - 18;
      const float value = base + (float)seed * 0x1p-7f;
      values[ROSTER[slot].offset + i] = f32_to_bits(value);
    }
  }
}

static void rms_dispatch(const et_kernel_runtime *runtime, float *x,
                         float *gamma, float *upstream, float *y,
                         float *dgamma) {
  const uint64_t shape[] = {1u, TOKENS, WIDTH};
  const uint64_t gamma_shape[] = {WIDTH};
  float epsilon = 0.125f;
  const et_kernel_request_v1 request = {sizeof(request),
                                        upstream ? "rmsnorm.backward"
                                                 : "rmsnorm.forward",
                                        "f32",
                                        "cpu",
                                        3u,
                                        shape,
                                        1u,
                                        {0}};
  const et_kernel_tensor_view_v1 in[] = {
      test_view(x, "f32", 3u, shape),
      test_view(gamma, "f32", 1u, gamma_shape),
      test_view(&epsilon, "f32", 0u, NULL),
      test_view(upstream, "f32", 3u, shape),
  };
  et_kernel_tensor_view_v1 out[] = {
      test_view(y, "f32", 3u, shape),
      test_view(dgamma, "f32", 1u, gamma_shape),
  };
  const et_kernel_call_v1 call =
      test_call("kernel.rmsnorm", &request, upstream ? 4u : 3u, in,
                upstream ? 2u : 1u, out);
  dispatch(runtime, &call);
}

static void swiglu_dispatch(const et_kernel_runtime *runtime, float *gate,
                            float *up, float *upstream, float *y, float *dup) {
  const uint64_t shape[] = {1u, TOKENS, FFN_WIDTH};
  const et_kernel_request_v1 request = {sizeof(request),
                                        upstream ? "swiglu.backward"
                                                 : "swiglu.forward",
                                        "f32",
                                        "cpu",
                                        3u,
                                        shape,
                                        1u,
                                        {0}};
  const et_kernel_tensor_view_v1 in[] = {
      test_view(gate, "f32", 3u, shape),
      test_view(up, "f32", 3u, shape),
      test_view(upstream, "f32", 3u, shape),
  };
  et_kernel_tensor_view_v1 out[] = {
      test_view(y, "f32", 3u, shape),
      test_view(dup, "f32", 3u, shape),
  };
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

static void attention_dispatch(const et_kernel_runtime *runtime, const float *q,
                               const float *k, const float *v,
                               const float *d_attn, float *out_or_dq, float *dk,
                               float *dv) {
  const uint64_t shape[] = {1u, HEADS, KV_HEADS, TOKENS, TOKENS, HEAD_WIDTH};
  const uint64_t q_shape[] = {1u, HEADS, TOKENS, HEAD_WIDTH};
  const uint64_t kv_shape[] = {1u, KV_HEADS, TOKENS, HEAD_WIDTH};
  const uint64_t pos_shape[] = {1u, TOKENS};
  const uint64_t mask_shape[] = {1u, TOKENS, TOKENS};
  const uint64_t slopes_shape[] = {HEADS};
  int64_t qpos[TOKENS] = {0, 1, 2, 3, 4, 5, 6, 7};
  int64_t kpos[TOKENS] = {0, 1, 2, 3, 4, 5, 6, 7};
  uint8_t keep[TOKENS * TOKENS];
  float slopes[HEADS] = {0.0f, 0.0f, 0.0f, 0.0f};
  int64_t window = TOKENS;
  memset(keep, 1, sizeof(keep));

  float q_packed[TOKENS * WIDTH];
  float k_packed[TOKENS * KV_WIDTH];
  float v_packed[TOKENS * KV_WIDTH];
  float up_packed[TOKENS * WIDTH];
  float y_packed[TOKENS * WIDTH];
  float dk_packed[TOKENS * KV_WIDTH];
  float dv_packed[TOKENS * KV_WIDTH];
  pack_heads(q, HEADS, q_packed);
  pack_heads(k, KV_HEADS, k_packed);
  pack_heads(v, KV_HEADS, v_packed);
  const int backward = d_attn != NULL;
  if (backward)
    pack_heads(d_attn, HEADS, up_packed);

  const et_kernel_request_v1 request = {sizeof(request),
                                        backward ? "variant-attention.backward"
                                                 : "variant-attention.forward",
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
      test_view(qpos, "i64", 2u, pos_shape),
      test_view(kpos, "i64", 2u, pos_shape),
      test_view(keep, "bool", 3u, mask_shape),
      test_view(slopes, "f32", 1u, slopes_shape),
      test_view(&window, "i64", 0u, NULL),
      test_view(up_packed, "f32", 4u, q_shape),
  };
  et_kernel_tensor_view_v1 out[] = {
      test_view(y_packed, "f32", 4u, q_shape),
      test_view(dk_packed, "f32", 4u, kv_shape),
      test_view(dv_packed, "f32", 4u, kv_shape),
  };
  const et_kernel_call_v1 call =
      test_call("kernel.variant-attention", &request, backward ? 9u : 8u, in,
                backward ? 3u : 1u, out);
  dispatch(runtime, &call);
  if (backward) {
    unpack_heads(y_packed, HEADS, out_or_dq);
    unpack_heads(dk_packed, KV_HEADS, dk);
    unpack_heads(dv_packed, KV_HEADS, dv);
  } else {
    unpack_heads(y_packed, HEADS, out_or_dq);
  }
}

static void linear_forward(const float *x, const float *w, size_t out_dim,
                           size_t in_dim, float *y) {
  for (size_t t = 0u; t < TOKENS; ++t) {
    for (size_t o = 0u; o < out_dim; ++o) {
      float sum = 0.0f;
      for (size_t i = 0u; i < in_dim; ++i)
        sum += x[t * in_dim + i] * w[o * in_dim + i];
      y[t * out_dim + o] = sum;
    }
  }
}

static void linear_backward_accum(const float *x, const float *w,
                                  size_t out_dim, size_t in_dim,
                                  const float *dy, float *dx, float *dw) {
  for (size_t t = 0u; t < TOKENS; ++t) {
    for (size_t o = 0u; o < out_dim; ++o) {
      const float up = dy[t * out_dim + o];
      for (size_t i = 0u; i < in_dim; ++i) {
        dx[t * in_dim + i] += up * w[o * in_dim + i];
        dw[o * in_dim + i] += up * x[t * in_dim + i];
      }
    }
  }
}

/* Full V=256 width-16 MOD5 decoder forward and optional backward pass.
 * When tied != 0, slot 9 (head.weight) is shared as token_embedding.weight
 * and receives the summed head + embedding gradients. If split_emb_grad is
 * non-NULL in tied mode, the isolated embedding gradient [256,16] is also
 * recorded separately so tests can verify both contributions explicitly. */
static double decoder_run(const et_kernel_runtime *runtime, int tied,
                          const uint32_t *param_words,
                          const uint8_t doc[TOKENS + 1],
                          uint32_t *out_logits_bits, uint32_t *out_grad_words,
                          float *split_head_grad, float *split_emb_grad) {
  float w[TOTAL_UNTIED_WORDS];
  const size_t total_words = variant_total_words(tied);
  memcpy(w, param_words, total_words * sizeof(float));

  float *wk = w + ROSTER[SLOT_WK].offset;
  float *wo = w + ROSTER[SLOT_WO].offset;
  float *wq = w + ROSTER[SLOT_WQ].offset;
  float *wv = w + ROSTER[SLOT_WV].offset;
  float *wdown = w + ROSTER[SLOT_WDOWN].offset;
  float *wgate = w + ROSTER[SLOT_WGATE].offset;
  float *wup = w + ROSTER[SLOT_WUP].offset;
  float *gamma1 = w + ROSTER[SLOT_GAMMA1].offset;
  float *gamma2 = w + ROSTER[SLOT_GAMMA2].offset;
  float *whead = w + ROSTER[SLOT_WHEAD].offset;
  float *gamma_final = w + ROSTER[SLOT_GAMMA_FINAL].offset;
  float *wemb = tied ? whead : (w + ROSTER[SLOT_WEMB].offset);

  decoder_activations *act = calloc(1u, sizeof(*act));
  CHECK(act != NULL);

  for (size_t t = 0u; t < TOKENS; ++t) {
    const size_t token = doc[t];
    memcpy(act->x + t * WIDTH, wemb + token * WIDTH, WIDTH * sizeof(float));
  }
  rms_dispatch(runtime, act->x, gamma1, NULL, act->norm1, NULL);
  linear_forward(act->norm1, wq, WIDTH, WIDTH, act->q);
  linear_forward(act->norm1, wk, KV_WIDTH, WIDTH, act->k);
  linear_forward(act->norm1, wv, KV_WIDTH, WIDTH, act->v);
  attention_dispatch(runtime, act->q, act->k, act->v, NULL, act->attn, NULL,
                     NULL);
  linear_forward(act->attn, wo, WIDTH, WIDTH, act->proj);
  for (size_t i = 0u; i < TOKENS * WIDTH; ++i)
    act->res1[i] = act->x[i] + act->proj[i];

  rms_dispatch(runtime, act->res1, gamma2, NULL, act->norm2, NULL);
  linear_forward(act->norm2, wgate, FFN_WIDTH, WIDTH, act->gate);
  linear_forward(act->norm2, wup, FFN_WIDTH, WIDTH, act->up);
  swiglu_dispatch(runtime, act->gate, act->up, NULL, act->hidden, NULL);
  linear_forward(act->hidden, wdown, WIDTH, FFN_WIDTH, act->down);
  for (size_t i = 0u; i < TOKENS * WIDTH; ++i)
    act->res2[i] = act->res1[i] + act->down[i];

  rms_dispatch(runtime, act->res2, gamma_final, NULL, act->norm_final, NULL);
  linear_forward(act->norm_final, whead, VOCAB, WIDTH, act->logits);

  if (out_logits_bits != NULL)
    memcpy(out_logits_bits, act->logits, LOGIT_COUNT * sizeof(uint32_t));

  double total_loss = 0.0;
  float d_logits[LOGIT_COUNT];
  for (size_t t = 0u; t < TOKENS; ++t) {
    const float *row = act->logits + t * VOCAB;
    float peak = row[0];
    for (size_t v = 1u; v < VOCAB; ++v) {
      if (row[v] > peak)
        peak = row[v];
    }
    double sum_exp = 0.0;
    double exps[VOCAB];
    for (size_t v = 0u; v < VOCAB; ++v) {
      exps[v] = exp((double)row[v] - (double)peak);
      sum_exp += exps[v];
    }
    const size_t target = doc[t + 1u];
    total_loss += ((double)peak - (double)row[target]) + log(sum_exp);
    if (out_grad_words != NULL) {
      for (size_t v = 0u; v < VOCAB; ++v) {
        const double prob = exps[v] / sum_exp;
        const double diff = prob - (v == target ? 1.0 : 0.0);
        d_logits[t * VOCAB + v] = (float)(diff / (double)TOKENS);
      }
    }
  }
  const double mean_loss = total_loss / (double)TOKENS;
  CHECK(isfinite(mean_loss));

  if (out_grad_words != NULL) {
    float g[TOTAL_UNTIED_WORDS];
    memset(g, 0, sizeof(g));
    float d_norm_final[TOKENS * WIDTH] = {0};
    float d_res2[TOKENS * WIDTH] = {0};
    float d_hidden[TOKENS * FFN_WIDTH] = {0};
    float d_gate[TOKENS * FFN_WIDTH] = {0};
    float d_up[TOKENS * FFN_WIDTH] = {0};
    float d_norm2[TOKENS * WIDTH] = {0};
    float d_res1[TOKENS * WIDTH] = {0};
    float d_res1_norm2[TOKENS * WIDTH] = {0};
    float d_attn[TOKENS * WIDTH] = {0};
    float d_q[TOKENS * WIDTH] = {0};
    float d_k[TOKENS * KV_WIDTH] = {0};
    float d_v[TOKENS * KV_WIDTH] = {0};
    float d_norm1[TOKENS * WIDTH] = {0};
    float d_x[TOKENS * WIDTH] = {0};
    float d_x_norm1[TOKENS * WIDTH] = {0};

    linear_backward_accum(act->norm_final, whead, VOCAB, WIDTH, d_logits,
                          d_norm_final, g + ROSTER[SLOT_WHEAD].offset);
    if (split_head_grad != NULL) {
      memcpy(split_head_grad, g + ROSTER[SLOT_WHEAD].offset,
             ROSTER[SLOT_WHEAD].count * sizeof(float));
    }
    rms_dispatch(runtime, act->res2, gamma_final, d_norm_final, d_res2,
                 g + ROSTER[SLOT_GAMMA_FINAL].offset);

    memcpy(d_res1, d_res2, sizeof(d_res1));
    linear_backward_accum(act->hidden, wdown, WIDTH, FFN_WIDTH, d_res2,
                          d_hidden, g + ROSTER[SLOT_WDOWN].offset);
    swiglu_dispatch(runtime, act->gate, act->up, d_hidden, d_gate, d_up);
    linear_backward_accum(act->norm2, wgate, FFN_WIDTH, WIDTH, d_gate, d_norm2,
                          g + ROSTER[SLOT_WGATE].offset);
    linear_backward_accum(act->norm2, wup, FFN_WIDTH, WIDTH, d_up, d_norm2,
                          g + ROSTER[SLOT_WUP].offset);
    rms_dispatch(runtime, act->res1, gamma2, d_norm2, d_res1_norm2,
                 g + ROSTER[SLOT_GAMMA2].offset);
    for (size_t i = 0u; i < TOKENS * WIDTH; ++i)
      d_res1[i] += d_res1_norm2[i];

    memcpy(d_x, d_res1, sizeof(d_x));
    linear_backward_accum(act->attn, wo, WIDTH, WIDTH, d_res1, d_attn,
                          g + ROSTER[SLOT_WO].offset);
    attention_dispatch(runtime, act->q, act->k, act->v, d_attn, d_q, d_k, d_v);
    linear_backward_accum(act->norm1, wq, WIDTH, WIDTH, d_q, d_norm1,
                          g + ROSTER[SLOT_WQ].offset);
    linear_backward_accum(act->norm1, wk, KV_WIDTH, WIDTH, d_k, d_norm1,
                          g + ROSTER[SLOT_WK].offset);
    linear_backward_accum(act->norm1, wv, KV_WIDTH, WIDTH, d_v, d_norm1,
                          g + ROSTER[SLOT_WV].offset);
    rms_dispatch(runtime, act->x, gamma1, d_norm1, d_x_norm1,
                 g + ROSTER[SLOT_GAMMA1].offset);
    for (size_t i = 0u; i < TOKENS * WIDTH; ++i)
      d_x[i] += d_x_norm1[i];

    float emb_grad[VOCAB * WIDTH];
    memset(emb_grad, 0, sizeof(emb_grad));
    for (size_t t = 0u; t < TOKENS; ++t) {
      const size_t token = doc[t];
      for (size_t d = 0u; d < WIDTH; ++d)
        emb_grad[token * WIDTH + d] += d_x[t * WIDTH + d];
    }
    if (split_emb_grad != NULL)
      memcpy(split_emb_grad, emb_grad, sizeof(emb_grad));

    if (tied) {
      float *combined = g + ROSTER[SLOT_WHEAD].offset;
      for (size_t i = 0u; i < ROSTER[SLOT_WHEAD].count; ++i)
        combined[i] += emb_grad[i];
    } else {
      memcpy(g + ROSTER[SLOT_WEMB].offset, emb_grad, sizeof(emb_grad));
    }

    memcpy(out_grad_words, g, total_words * sizeof(uint32_t));
  }

  free(act);
  return mean_loss;
}

/* Numerical central finite-difference gradient checks across all 12 untied
 * slots and all 11 tied slots, including explicit [256,16] tied head+embedding
 * gradient decomposition on repeated token 34 in DOCUMENTS[0]. */
static void check_numerical_gradients(const et_kernel_runtime *runtime,
                                      int tied) {
  const size_t param_count = variant_param_count(tied);
  const size_t total_words = variant_total_words(tied);
  const float step = 0x1p-9f; /* 1 / 512, exact binary32 power of two */

  uint32_t base_words[TOTAL_UNTIED_WORDS];
  uint32_t grad_words[TOTAL_UNTIED_WORDS];
  float split_head[VOCAB * WIDTH];
  float split_emb[VOCAB * WIDTH];
  fill_initial_weights(base_words, tied);

  const double base_loss =
      decoder_run(runtime, tied, base_words, DOCUMENTS[0], NULL, grad_words,
                  split_head, split_emb);
  CHECK(isfinite(base_loss));

  float analytic[TOTAL_UNTIED_WORDS];
  memcpy(analytic, grad_words, total_words * sizeof(float));

  /* Probe the strongest coordinate in every parameter slot. */
  for (size_t slot = 0u; slot < param_count; ++slot) {
    const size_t base = ROSTER[slot].offset;
    size_t best = 0u;
    float best_abs = -1.0f;
    for (size_t i = 0u; i < ROSTER[slot].count; ++i) {
      const float mag = fabsf(analytic[base + i]);
      if (mag > best_abs) {
        best_abs = mag;
        best = i;
      }
    }
    CHECK(best_abs > 5e-5f);

    uint32_t perturbed[TOTAL_UNTIED_WORDS];
    memcpy(perturbed, base_words, total_words * sizeof(uint32_t));
    float orig = 0.0f;
    memcpy(&orig, &base_words[base + best], sizeof(orig));

    perturbed[base + best] = f32_to_bits(orig + step);
    const double loss_plus =
        decoder_run(runtime, tied, perturbed, DOCUMENTS[0], NULL, NULL, NULL,
                    NULL);
    perturbed[base + best] = f32_to_bits(orig - step);
    const double loss_minus =
        decoder_run(runtime, tied, perturbed, DOCUMENTS[0], NULL, NULL, NULL,
                    NULL);
    const double fd = (loss_plus - loss_minus) / (2.0 * (double)step);
    check_close((double)analytic[base + best], fd, 1e-5, 5e-3);
  }

  /* Explicitly check repeated token 34 (appears twice as input and once as
   * target in DOCUMENTS[0]) in [256,16] embedding/head weights. */
  const size_t repeated_token = 34u;
  if (!tied) {
    for (int check_emb = 0; check_emb <= 1; ++check_emb) {
      const size_t slot = check_emb ? (size_t)SLOT_WEMB : (size_t)SLOT_WHEAD;
      const size_t row_base = ROSTER[slot].offset + repeated_token * WIDTH;
      size_t best_col = 0u;
      float best_abs = -1.0f;
      for (size_t d = 0u; d < WIDTH; ++d) {
        const float mag = fabsf(analytic[row_base + d]);
        if (mag > best_abs) {
          best_abs = mag;
          best_col = d;
        }
      }
      CHECK(best_abs > 5e-4f);
      uint32_t perturbed[TOTAL_UNTIED_WORDS];
      memcpy(perturbed, base_words, total_words * sizeof(uint32_t));
      float orig = 0.0f;
      memcpy(&orig, &base_words[row_base + best_col], sizeof(orig));
      perturbed[row_base + best_col] = f32_to_bits(orig + step);
      const double lp = decoder_run(runtime, 0, perturbed, DOCUMENTS[0], NULL,
                                    NULL, NULL, NULL);
      perturbed[row_base + best_col] = f32_to_bits(orig - step);
      const double lm = decoder_run(runtime, 0, perturbed, DOCUMENTS[0], NULL,
                                    NULL, NULL, NULL);
      const double fd = (lp - lm) / (2.0 * (double)step);
      check_close((double)analytic[row_base + best_col], fd, 5e-5, 5e-3);
    }
  } else {
    /* Verify both isolated head and embedding contributions are nonzero on
     * repeated token 34, and that their sum matches the combined tied FD. */
    size_t best_col = 0u;
    float best_min = -1.0f;
    for (size_t d = 0u; d < WIDTH; ++d) {
      const size_t idx = repeated_token * WIDTH + d;
      const float ah = fabsf(split_head[idx]);
      const float ae = fabsf(split_emb[idx]);
      const float m = ah < ae ? ah : ae;
      if (m > best_min) {
        best_min = m;
        best_col = d;
      }
    }
    CHECK(best_min > 5e-4f);

    const size_t idx = repeated_token * WIDTH + best_col;
    const size_t tied_pos = ROSTER[SLOT_WHEAD].offset + idx;
    const float g_combined = analytic[tied_pos];
    const float g_head = split_head[idx];
    const float g_emb = split_emb[idx];
    CHECK(f32_to_bits(g_head + g_emb) == f32_to_bits(g_combined));

    /* Build an untied copy whose head and embedding both start at the tied
     * payload so we can perturb head-only, emb-only, and both together. */
    uint32_t untied_equiv[TOTAL_UNTIED_WORDS];
    memcpy(untied_equiv, base_words, TOTAL_TIED_WORDS * sizeof(uint32_t));
    memcpy(untied_equiv + ROSTER[SLOT_WEMB].offset,
           base_words + ROSTER[SLOT_WHEAD].offset,
           ROSTER[SLOT_WHEAD].count * sizeof(uint32_t));
    float orig = 0.0f;
    memcpy(&orig, &base_words[tied_pos], sizeof(orig));

    /* Head-only FD */
    untied_equiv[ROSTER[SLOT_WHEAD].offset + idx] = f32_to_bits(orig + step);
    const double lp_h = decoder_run(runtime, 0, untied_equiv, DOCUMENTS[0],
                                    NULL, NULL, NULL, NULL);
    untied_equiv[ROSTER[SLOT_WHEAD].offset + idx] = f32_to_bits(orig - step);
    const double lm_h = decoder_run(runtime, 0, untied_equiv, DOCUMENTS[0],
                                    NULL, NULL, NULL, NULL);
    untied_equiv[ROSTER[SLOT_WHEAD].offset + idx] = f32_to_bits(orig);
    const double fd_head = (lp_h - lm_h) / (2.0 * (double)step);
    check_close((double)g_head, fd_head, 5e-5, 5e-3);

    /* Embedding-only FD */
    untied_equiv[ROSTER[SLOT_WEMB].offset + idx] = f32_to_bits(orig + step);
    const double lp_e = decoder_run(runtime, 0, untied_equiv, DOCUMENTS[0],
                                    NULL, NULL, NULL, NULL);
    untied_equiv[ROSTER[SLOT_WEMB].offset + idx] = f32_to_bits(orig - step);
    const double lm_e = decoder_run(runtime, 0, untied_equiv, DOCUMENTS[0],
                                    NULL, NULL, NULL, NULL);
    const double fd_emb = (lp_e - lm_e) / (2.0 * (double)step);
    check_close((double)g_emb, fd_emb, 5e-5, 5e-3);

    /* Combined tied FD */
    uint32_t tied_perturbed[TOTAL_UNTIED_WORDS];
    memcpy(tied_perturbed, base_words, TOTAL_TIED_WORDS * sizeof(uint32_t));
    tied_perturbed[tied_pos] = f32_to_bits(orig + step);
    const double lp_c = decoder_run(runtime, 1, tied_perturbed, DOCUMENTS[0],
                                    NULL, NULL, NULL, NULL);
    tied_perturbed[tied_pos] = f32_to_bits(orig - step);
    const double lm_c = decoder_run(runtime, 1, tied_perturbed, DOCUMENTS[0],
                                    NULL, NULL, NULL, NULL);
    const double fd_combined = (lp_c - lm_c) / (2.0 * (double)step);
    check_close((double)g_combined, fd_combined, 5e-5, 5e-3);
    check_close(fd_combined, fd_head + fd_emb, 5e-5, 5e-3);

    /* Also check target-only token 255 (never an input in DOCUMENTS[0], so
     * isolated embedding gradient is exactly zero) against tied central FD. */
    const size_t target_only_tok = 255u;
    size_t best_t_col = 0u;
    float best_t_abs = -1.0f;
    for (size_t d = 0u; d < WIDTH; ++d) {
      const size_t tidx = target_only_tok * WIDTH + d;
      CHECK(split_emb[tidx] == 0.0f);
      const float mag = fabsf(split_head[tidx]);
      if (mag > best_t_abs) {
        best_t_abs = mag;
        best_t_col = d;
      }
    }
    CHECK(best_t_abs > 5e-4f);
    const size_t t_pos =
        ROSTER[SLOT_WHEAD].offset + target_only_tok * WIDTH + best_t_col;
    float t_orig = 0.0f;
    memcpy(&t_orig, &base_words[t_pos], sizeof(t_orig));
    memcpy(tied_perturbed, base_words, TOTAL_TIED_WORDS * sizeof(uint32_t));
    tied_perturbed[t_pos] = f32_to_bits(t_orig + step);
    const double lp_t = decoder_run(runtime, 1, tied_perturbed, DOCUMENTS[0],
                                    NULL, NULL, NULL, NULL);
    tied_perturbed[t_pos] = f32_to_bits(t_orig - step);
    const double lm_t = decoder_run(runtime, 1, tied_perturbed, DOCUMENTS[0],
                                    NULL, NULL, NULL, NULL);
    const double fd_t = (lp_t - lm_t) / (2.0 * (double)step);
    check_close((double)analytic[t_pos], fd_t, 5e-5, 5e-3);
  }
}

enum shape_override {
  SHAPE_NORMAL = 0,
  SHAPE_TRANSPOSED_16X256 = 1,
  SHAPE_FLAT_4096 = 2
};

static et_f32_parameter *make_wrong_4096_parameter(const uint32_t *words,
                                                   int mode) {
  const uint64_t transposed_shape[] = {16u, 256u};
  const uint64_t flat_shape[] = {4096u};
  const size_t rank = (mode == SHAPE_FLAT_4096) ? 1u : 2u;
  const uint64_t *dims =
      (mode == SHAPE_FLAT_4096) ? flat_shape : transposed_shape;
  et_f32_tensor *tensor = NULL;
  et_f32_parameter *parameter = NULL;
  CHECK(et_f32_tensor_create_v1(rank, dims, &tensor, NULL) == 0);
  CHECK(et_f32_tensor_copy_bits_from_v1(tensor, words, 4096u, NULL) == 0);
  CHECK(et_f32_parameter_create_v1(tensor, &parameter, NULL) == 0);
  CHECK(et_f32_tensor_destroy_v1(&tensor, NULL) == 0);
  return parameter;
}

static live_model create_live_model(const uint32_t *initial_values, int tied,
                                    int fresh_optimizer, int override_slot,
                                    int override_mode) {
  live_model model = {0};
  model.tied = tied;
  model.param_count = variant_param_count(tied);
  model.total_words = variant_total_words(tied);

  const et_o2_state_reconstruct_config_v1 cfg = make_run_config(tied, 0u);
  et_o2_optimizer_builder *builder = NULL;
  CHECK(et_o2_optimizer_builder_create_v1(
            model.param_count,
            fresh_optimizer ? ET_O2_CLIP_NONE : cfg.clip_kind,
            fresh_optimizer ? 0u : cfg.clip_max_bits,
            fresh_optimizer ? ET_O2_SCHEDULE_CONSTANT : cfg.schedule_kind,
            fresh_optimizer ? 0u : cfg.warmup_updates,
            fresh_optimizer ? 0u : cfg.total_updates,
            fresh_optimizer ? UINT32_C(0x3f800000) : cfg.minimum_ratio_bits,
            &builder, NULL) == 0);

  for (size_t slot = 0u; slot < model.param_count; ++slot) {
    const uint32_t *slot_words = initial_values + ROSTER[slot].offset;
    if (override_slot >= 0 && slot == (size_t)override_slot &&
        override_mode != SHAPE_NORMAL) {
      model.parameters[slot] =
          make_wrong_4096_parameter(slot_words, override_mode);
    } else {
      model.parameters[slot] = et_mod5_v256_test_parameter_v1(
          (int64_t)slot, slot_words, (int64_t)ROSTER[slot].count);
    }
    CHECK(model.parameters[slot] != NULL);
    CHECK(et_f32_parameter_bind_identity_v1(model.parameters[slot],
                                            model.parameters[slot], NULL) == 0);
    uint32_t opts[OPTION_COUNT];
    for (size_t k = 0u; k < OPTION_COUNT; ++k) {
      opts[k] = fresh_optimizer
                    ? FRESH_OPTIONS[k]
                    : RUN_OPTIONS[k] + (uint32_t)slot * UINT32_C(0x4000);
    }
    CHECK(et_o2_optimizer_builder_set_v1(
              builder, slot, model.parameters[slot], model.parameters[slot],
              opts[ET_O2_OPTION_LEARNING_RATE], opts[ET_O2_OPTION_BETA1],
              opts[ET_O2_OPTION_BETA2], opts[ET_O2_OPTION_EPSILON],
              opts[ET_O2_OPTION_WEIGHT_DECAY], NULL) == 0);
  }
  CHECK(et_o2_optimizer_builder_finish_v1(&builder, &model.optimizer, NULL) ==
        0);
  return model;
}

static void copy_parameter_words(const live_model *model, uint32_t *out_words,
                                 int transposed_slot) {
  memset(out_words, 0, TOTAL_UNTIED_WORDS * sizeof(*out_words));
  for (size_t slot = 0u; slot < model->param_count; ++slot) {
    uint32_t *dest = out_words + ROSTER[slot].offset;
    if (transposed_slot >= 0 && slot == (size_t)transposed_slot) {
      et_f32_tensor *snap = NULL;
      CHECK(et_f32_parameter_value_snapshot_v1(model->parameters[slot], &snap,
                                               NULL) == 0);
      CHECK(et_f32_tensor_copy_bits_to_v1(snap, dest, ROSTER[slot].count,
                                          NULL) == 0);
      CHECK(et_f32_tensor_destroy_v1(&snap, NULL) == 0);
    } else {
      CHECK(et_mod5_v256_test_parameter_bits_v1(
                (int64_t)slot, model->parameters[slot], dest,
                (int64_t)ROSTER[slot].count) == 0);
    }
  }
}

static void capture_state(const et_kernel_runtime *runtime,
                          const live_model *model, const uint8_t *eval_doc,
                          int transposed_slot, state_bits *out) {
  memset(out, 0, sizeof(*out));
  out->tied = model->tied;
  out->param_count = model->param_count;
  out->total_words = model->total_words;
  copy_parameter_words(model, out->values, transposed_slot);

  et_o2_optimizer_state *snapshot = NULL;
  size_t entries = 0u;
  CHECK(et_o2_optimizer_state_snapshot_v1(model->optimizer, &snapshot, NULL) ==
        0);
  CHECK(et_o2_optimizer_state_entry_count_v1(snapshot, &entries, NULL) == 0);
  CHECK(entries == model->param_count);
  CHECK(et_o2_optimizer_state_completed_updates_v1(snapshot, &out->completed,
                                                   NULL) == 0);
  uint64_t live_completed = UINT64_MAX;
  CHECK(et_o2_optimizer_completed_updates_v1(model->optimizer, &live_completed,
                                             NULL) == 0);
  CHECK(live_completed == out->completed);
  CHECK(et_o2_optimizer_schedule_factor_bits_v1(
            model->optimizer, &out->schedule_factor, NULL) == 0);

  for (size_t slot = 0u; slot < model->param_count; ++slot) {
    for (uint32_t m = 0u; m < MOMENT_COUNT; ++m) {
      CHECK(et_o2_optimizer_state_copy_moment_bits_v1(
                snapshot, slot, m, out->moments[m] + ROSTER[slot].offset,
                ROSTER[slot].count, NULL) == 0);
    }
    for (uint32_t k = 0u; k < OPTION_COUNT; ++k) {
      CHECK(et_o2_optimizer_state_option_bits_v1(
                snapshot, slot, k, &out->options[slot][k], NULL) == 0);
    }
  }
  CHECK(et_o2_optimizer_state_release_v1(snapshot, NULL) == 0);

  if (eval_doc != NULL && transposed_slot < 0) {
    const double loss = decoder_run(runtime, model->tied, out->values, eval_doc,
                                    out->eval_logits, NULL, NULL, NULL);
    out->eval_loss_bits = f64_to_bits(loss);
  }
}

static void check_same_state(const state_bits *actual,
                             const state_bits *expected, int check_eval) {
  CHECK(actual->tied == expected->tied);
  CHECK(actual->param_count == expected->param_count);
  CHECK(actual->total_words == expected->total_words);
  CHECK(memcmp(actual->values, expected->values,
               expected->total_words * sizeof(uint32_t)) == 0);
  for (size_t m = 0u; m < MOMENT_COUNT; ++m) {
    CHECK(memcmp(actual->moments[m], expected->moments[m],
                 expected->total_words * sizeof(uint32_t)) == 0);
  }
  CHECK(memcmp(actual->options, expected->options,
               expected->param_count * OPTION_COUNT * sizeof(uint32_t)) == 0);
  CHECK(actual->completed == expected->completed);
  CHECK(actual->schedule_factor == expected->schedule_factor);
  if (check_eval) {
    CHECK(memcmp(actual->eval_logits, expected->eval_logits,
                 sizeof(actual->eval_logits)) == 0);
    CHECK(actual->eval_loss_bits == expected->eval_loss_bits);
  }
}

static void check_same_live_counts(const et_o2_test_live_counts_v1 *a,
                                   const et_o2_test_live_counts_v1 *b) {
  CHECK(a->builders == b->builders);
  CHECK(a->optimizers == b->optimizers);
  CHECK(a->live_states == b->live_states);
  CHECK(a->live_state_handles == b->live_state_handles);
  CHECK(a->state_borrows == b->state_borrows);
  CHECK(a->owned_state_clones == b->owned_state_clones);
  CHECK(a->reconstruct_builders == b->reconstruct_builders);
}

static int32_t reconstruct_state(const state_bits *bits,
                                 const et_o2_state_reconstruct_config_v1 *cfg,
                                 int bad_count_slot,
                                 et_o2_optimizer_state **state) {
  et_o2_state_reconstruct_builder *builder = NULL;
  int32_t status =
      et_o2_optimizer_state_reconstruct_create_v1(cfg, &builder, NULL);
  if (status != ET_O2_STATUS_OK) {
    CHECK(builder == NULL);
    return status;
  }
  for (size_t slot = 0u; slot < bits->param_count && status == ET_O2_STATUS_OK;
       ++slot) {
    const uint32_t *opts = bits->options[slot];
    const size_t elem_count =
        (bad_count_slot >= 0 && slot == (size_t)bad_count_slot)
            ? ROSTER[slot].count - 1u
            : ROSTER[slot].count;
    const et_o2_state_reconstruct_entry_v1 entry = {
        .struct_size = sizeof(entry),
        .rank = ROSTER[slot].rank,
        .shape = ROSTER[slot].extents,
        .exp_avg_bits = bits->moments[ET_O2_MOMENT_EXP_AVG] + ROSTER[slot].offset,
        .exp_avg_sq_bits =
            bits->moments[ET_O2_MOMENT_EXP_AVG_SQ] + ROSTER[slot].offset,
        .element_count = elem_count,
        .learning_rate_bits = opts[ET_O2_OPTION_LEARNING_RATE],
        .beta1_bits = opts[ET_O2_OPTION_BETA1],
        .beta2_bits = opts[ET_O2_OPTION_BETA2],
        .epsilon_bits = opts[ET_O2_OPTION_EPSILON],
        .weight_decay_bits = opts[ET_O2_OPTION_WEIGHT_DECAY],
    };
    status = et_o2_optimizer_state_reconstruct_set_v1(builder, slot, &entry,
                                                      NULL);
  }
  if (status == ET_O2_STATUS_OK) {
    CHECK(et_o2_optimizer_state_reconstruct_prepare_v1(builder, NULL) == 0);
    status = et_o2_optimizer_state_reconstruct_commit_v1(&builder, state, NULL);
  }
  CHECK(et_o2_optimizer_state_reconstruct_abort_v1(&builder, NULL) == 0);
  return status;
}

static double global_l2_norm_f64(const uint32_t *grad_words, size_t count) {
  double sumsq = 0.0;
  for (size_t i = 0u; i < count; ++i) {
    float v = 0.0f;
    memcpy(&v, &grad_words[i], sizeof(v));
    sumsq += (double)v * (double)v;
  }
  return sqrt(sumsq);
}

static double train_one_update(const et_kernel_runtime *runtime,
                               const live_model *model, size_t step,
                               double *out_grad_norm) {
  uint32_t values[TOTAL_UNTIED_WORDS];
  uint32_t grad_words[TOTAL_UNTIED_WORDS];
  copy_parameter_words(model, values, -1);
  const double pre_loss =
      decoder_run(runtime, model->tied, values, DOCUMENTS[step], NULL,
                  grad_words, NULL, NULL);
  if (out_grad_norm != NULL)
    *out_grad_norm = global_l2_norm_f64(grad_words, model->total_words);
  CHECK(et_mod5_v256_test_gradient_transfer_v1(
            model->parameters, (int64_t)model->param_count, grad_words,
            (int64_t)model->total_words, model->tied) == 0);
  CHECK(et_o2_optimizer_step_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_zero_grad_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
        0);
  return pre_loss;
}

static void check_negative_reconstruction_and_reload(
    const et_kernel_runtime *runtime, const state_bits *split,
    et_o2_optimizer_state *valid_restored) {
  const int tied = split->tied;
  const et_o2_state_reconstruct_config_v1 cfg =
      make_run_config(tied, split->completed);

  et_o2_test_live_counts_v1 before_counts = {.struct_size =
                                                 sizeof(before_counts)};
  et_o2_test_live_counts_v1 after_counts = {.struct_size =
                                                sizeof(after_counts)};
  et_o2_test_live_counts_snapshot_v1(&before_counts);

  state_bits *tampered = calloc(1u, sizeof(*tampered));
  CHECK(tampered != NULL);
  et_o2_optimizer_state *unpublished = NULL;

  /* 1. Non-finite exp_avg_sq on [256,16] head.weight -> CORRUPT_DATA. */
  *tampered = *split;
  tampered->moments[ET_O2_MOMENT_EXP_AVG_SQ][ROSTER[SLOT_WHEAD].offset + 4095u] =
      UINT32_C(0x7fc00000);
  CHECK(reconstruct_state(tampered, &cfg, -1, &unpublished) ==
        ET_O2_STATUS_CORRUPT_DATA);
  CHECK(unpublished == NULL);

  /* 2. Negative exp_avg_sq on [256,16] head.weight -> CORRUPT_DATA. */
  *tampered = *split;
  tampered->moments[ET_O2_MOMENT_EXP_AVG_SQ][ROSTER[SLOT_WHEAD].offset + 17u] =
      UINT32_C(0xbf800000);
  CHECK(reconstruct_state(tampered, &cfg, -1, &unpublished) ==
        ET_O2_STATUS_CORRUPT_DATA);
  CHECK(unpublished == NULL);

  /* 3. +Inf exp_avg on last slot -> CORRUPT_DATA. */
  *tampered = *split;
  tampered->moments[ET_O2_MOMENT_EXP_AVG][split->total_words - 1u] =
      UINT32_C(0x7f800000);
  CHECK(reconstruct_state(tampered, &cfg, -1, &unpublished) ==
        ET_O2_STATUS_CORRUPT_DATA);
  CHECK(unpublished == NULL);

  /* 4. Tampered O2 options: beta1 == 1.0f and negative lr -> INVALID_ARGUMENT. */
  *tampered = *split;
  tampered->options[SLOT_WHEAD][ET_O2_OPTION_BETA1] = UINT32_C(0x3f800000);
  CHECK(reconstruct_state(tampered, &cfg, -1, &unpublished) ==
        ET_O2_STATUS_INVALID_ARGUMENT);
  CHECK(unpublished == NULL);

  *tampered = *split;
  tampered->options[SLOT_WHEAD][ET_O2_OPTION_LEARNING_RATE] =
      UINT32_C(0xbe000000);
  CHECK(reconstruct_state(tampered, &cfg, -1, &unpublished) ==
        ET_O2_STATUS_INVALID_ARGUMENT);
  CHECK(unpublished == NULL);

  /* 5. Invalid clip_max == 0 with GLOBAL_L2 -> INVALID_ARGUMENT. */
  et_o2_state_reconstruct_config_v1 bad_cfg = cfg;
  bad_cfg.clip_max_bits = 0u;
  CHECK(reconstruct_state(split, &bad_cfg, -1, &unpublished) ==
        ET_O2_STATUS_INVALID_ARGUMENT);
  CHECK(unpublished == NULL);

  /* 6. Wrong element_count for [256,16] head.weight -> SHAPE_MISMATCH. */
  CHECK(reconstruct_state(split, &cfg, SLOT_WHEAD, &unpublished) ==
        ET_O2_STATUS_SHAPE_MISMATCH);
  CHECK(unpublished == NULL);

  /* 7. Pre-commit reconstruction failpoint -> INTERNAL + clean rollback. */
  et_o2_test_fail_reconstruct_commit_v1(1);
  CHECK(reconstruct_state(split, &cfg, -1, &unpublished) ==
        ET_O2_STATUS_INTERNAL);
  et_o2_test_fail_reconstruct_commit_v1(0);
  CHECK(unpublished == NULL);

  et_o2_test_live_counts_snapshot_v1(&after_counts);
  check_same_live_counts(&after_counts, &before_counts);

  state_bits *before_model = calloc(1u, sizeof(*before_model));
  state_bits *after_model = calloc(1u, sizeof(*after_model));
  CHECK(before_model != NULL && after_model != NULL);

  /* 8. Tied vs untied roster mismatch on reload: opposite-variant live model
   * rejects valid_restored with SHAPE_MISMATCH and stays bit-exact intact. */
  uint32_t opposite_init[TOTAL_UNTIED_WORDS];
  fill_initial_weights(opposite_init, !tied);
  const live_model opposite =
      create_live_model(opposite_init, !tied, 1, -1, SHAPE_NORMAL);
  capture_state(runtime, &opposite, DOCUMENTS[0], -1, before_model);
  CHECK(et_o2_optimizer_load_state_v1(opposite.optimizer, valid_restored,
                                      NULL) == ET_O2_STATUS_SHAPE_MISMATCH);
  capture_state(runtime, &opposite, DOCUMENTS[0], -1, after_model);
  check_same_state(after_model, before_model, 1);

  /* 9. Wrong [256,16] shape/stride (transposed [16,256] and rank-1 [4096] at
   * head.weight; and additionally at token_embedding.weight for untied). */
  const int bad_slots[2] = {SLOT_WHEAD, SLOT_WEMB};
  const int bad_modes[2] = {SHAPE_TRANSPOSED_16X256, SHAPE_FLAT_4096};
  const size_t bad_slot_count = tied ? 1u : 2u;
  for (size_t s = 0u; s < bad_slot_count; ++s) {
    const int bad_slot = bad_slots[s];
    for (size_t m = 0u; m < 2u; ++m) {
      const live_model wrong_shape =
          create_live_model(split->values, tied, 1, bad_slot, bad_modes[m]);
      capture_state(runtime, &wrong_shape, NULL, bad_slot, before_model);
      CHECK(et_o2_optimizer_load_state_v1(wrong_shape.optimizer, valid_restored,
                                          NULL) == ET_O2_STATUS_SHAPE_MISMATCH);
      capture_state(runtime, &wrong_shape, NULL, bad_slot, after_model);
      check_same_state(after_model, before_model, 0);

      /* Transfer bridge must also reject wrong [256,16] shape atomically. */
      uint32_t dummy_grad[TOTAL_UNTIED_WORDS];
      memset(dummy_grad, 0, sizeof(dummy_grad));
      CHECK(et_mod5_v256_test_gradient_transfer_v1(
                wrong_shape.parameters, (int64_t)wrong_shape.param_count,
                dummy_grad, (int64_t)wrong_shape.total_words, tied) != 0);
      CHECK(et_o2_optimizer_require_absent_gradients_v1(wrong_shape.optimizer,
                                                        NULL) == 0);
    }
  }

  /* 10. Tampered option on an already-constructed detached state -> load_state
   * rejects with CORRUPT_DATA and leaves recipient state intact. */
  et_o2_optimizer_state *tampered_state = NULL;
  CHECK(reconstruct_state(split, &cfg, -1, &tampered_state) == 0);
  CHECK(et_o2_test_state_set_option_bits_v1(
            tampered_state, SLOT_WHEAD, ET_O2_OPTION_WEIGHT_DECAY,
            UINT32_C(0x7fc00000)) == 0);
  const live_model guard =
      create_live_model(split->values, tied, 1, -1, SHAPE_NORMAL);
  capture_state(runtime, &guard, DOCUMENTS[0], -1, before_model);
  CHECK(et_o2_optimizer_load_state_v1(guard.optimizer, tampered_state, NULL) ==
        ET_O2_STATUS_CORRUPT_DATA);
  capture_state(runtime, &guard, DOCUMENTS[0], -1, after_model);
  check_same_state(after_model, before_model, 1);
  CHECK(et_o2_optimizer_state_release_v1(tampered_state, NULL) == 0);

  free(tampered);
  free(before_model);
  free(after_model);
}

/* Inject non-finite gradients (I2 NaN/Inf rejection AND O2 norm-overflow
 * rejection) into the live resumed model before update 3, proving weights,
 * moments, options, step counters, schedule factor, and live counts remain
 * bit-exact untouched prior to a clean retry. */
static void check_nonfinite_gradient_atomicity(const et_kernel_runtime *runtime,
                                               const live_model *model,
                                               size_t step) {
  state_bits *before = calloc(1u, sizeof(*before));
  state_bits *after = calloc(1u, sizeof(*after));
  CHECK(before != NULL && after != NULL);
  capture_state(runtime, model, DOCUMENTS[step], -1, before);

  et_o2_test_live_counts_v1 counts_before = {.struct_size =
                                                 sizeof(counts_before)};
  et_o2_test_live_counts_v1 counts_after = {.struct_size =
                                                sizeof(counts_after)};
  et_o2_test_live_counts_snapshot_v1(&counts_before);

  uint32_t grad_words[TOTAL_UNTIED_WORDS];
  (void)decoder_run(runtime, model->tied, before->values, DOCUMENTS[step], NULL,
                    grad_words, NULL, NULL);

  /* Case A: NaN in [256,16] head.weight rejected atomically at I2 transfer. */
  const uint32_t saved_head = grad_words[ROSTER[SLOT_WHEAD].offset + 123u];
  grad_words[ROSTER[SLOT_WHEAD].offset + 123u] = UINT32_C(0x7fc00000);
  CHECK(et_mod5_v256_test_gradient_transfer_v1(
            model->parameters, (int64_t)model->param_count, grad_words,
            (int64_t)model->total_words, model->tied) != 0);
  grad_words[ROSTER[SLOT_WHEAD].offset + 123u] = saved_head;
  CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
        0);
  capture_state(runtime, model, DOCUMENTS[step], -1, after);
  check_same_state(after, before, 1);
  et_o2_test_live_counts_snapshot_v1(&counts_after);
  check_same_live_counts(&counts_after, &counts_before);

  /* Case B: +Inf in final slot rejected atomically at I2 transfer. */
  const uint32_t saved_last = grad_words[model->total_words - 1u];
  grad_words[model->total_words - 1u] = UINT32_C(0x7f800000);
  CHECK(et_mod5_v256_test_gradient_transfer_v1(
            model->parameters, (int64_t)model->param_count, grad_words,
            (int64_t)model->total_words, model->tied) != 0);
  grad_words[model->total_words - 1u] = saved_last;
  CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
        0);
  capture_state(runtime, model, DOCUMENTS[step], -1, after);
  check_same_state(after, before, 1);
  et_o2_test_live_counts_snapshot_v1(&counts_after);
  check_same_live_counts(&counts_after, &counts_before);

  /* Case C: Finite gradients whose global L2 norm overflows binary32 to +Inf
   * inside O2 step -> ET_O2_STATUS_INVALID_STATE / ET_O2_CODE_NONFINITE,
   * leaving live weights, moments, step count, schedule, and live counts
   * untouched; then zero_grad clears the poisoned gradients cleanly. */
  const uint32_t saved_h0 = grad_words[ROSTER[SLOT_WHEAD].offset + 0u];
  const uint32_t saved_h1 = grad_words[ROSTER[SLOT_WHEAD].offset + 1u];
  grad_words[ROSTER[SLOT_WHEAD].offset + 0u] = UINT32_C(0x7f7fffff); /* FLT_MAX */
  grad_words[ROSTER[SLOT_WHEAD].offset + 1u] = UINT32_C(0x7f7fffff); /* FLT_MAX */
  CHECK(et_mod5_v256_test_gradient_transfer_v1(
            model->parameters, (int64_t)model->param_count, grad_words,
            (int64_t)model->total_words, model->tied) == 0);
  grad_words[ROSTER[SLOT_WHEAD].offset + 0u] = saved_h0;
  grad_words[ROSTER[SLOT_WHEAD].offset + 1u] = saved_h1;

  et_o2_error_v1 err = {0};
  CHECK(et_o2_optimizer_step_v1(model->optimizer, &err) ==
        ET_O2_STATUS_INVALID_STATE);
  CHECK(err.code == ET_O2_CODE_NONFINITE);

  /* Immediately verify live weights, live moments, counters, schedule factor,
   * and live counts remained untouched even while poisoned gradients are still
   * attached (and before zero_grad). */
  uint32_t live_values[TOTAL_UNTIED_WORDS];
  copy_parameter_words(model, live_values, -1);
  CHECK(memcmp(live_values, before->values,
               model->total_words * sizeof(uint32_t)) == 0);
  uint64_t live_completed = UINT64_MAX;
  uint32_t live_factor = 0u;
  CHECK(et_o2_optimizer_completed_updates_v1(model->optimizer, &live_completed,
                                             NULL) == 0);
  CHECK(live_completed == before->completed);
  CHECK(et_o2_optimizer_schedule_factor_bits_v1(model->optimizer, &live_factor,
                                                NULL) == 0);
  CHECK(live_factor == before->schedule_factor);
  uint32_t moment_buf[4096];
  for (size_t slot = 0u; slot < model->param_count; ++slot) {
    for (uint32_t m = 0u; m < MOMENT_COUNT; ++m) {
      CHECK(et_o2_test_optimizer_moment_bits_v1(
                model->optimizer, slot, m, moment_buf, ROSTER[slot].count,
                NULL) == 0);
      CHECK(memcmp(moment_buf, before->moments[m] + ROSTER[slot].offset,
                   ROSTER[slot].count * sizeof(uint32_t)) == 0);
    }
  }
  et_o2_test_live_counts_snapshot_v1(&counts_after);
  check_same_live_counts(&counts_after, &counts_before);

  CHECK(et_o2_optimizer_zero_grad_v1(model->optimizer, NULL) == 0);
  CHECK(et_o2_optimizer_require_absent_gradients_v1(model->optimizer, NULL) ==
        0);
  capture_state(runtime, model, DOCUMENTS[step], -1, after);
  check_same_state(after, before, 1);
  et_o2_test_live_counts_snapshot_v1(&counts_after);
  check_same_live_counts(&counts_after, &counts_before);

  free(before);
  free(after);
}

static void check_variant_continuation(const et_kernel_runtime *runtime,
                                       int tied) {
  const char *label = tied ? "tied" : "untied";
  check_numerical_gradients(runtime, tied);

  uint32_t initial_values[TOTAL_UNTIED_WORDS];
  fill_initial_weights(initial_values, tied);
  const double initial_eval_loss =
      decoder_run(runtime, tied, initial_values, DOCUMENTS[0], NULL, NULL, NULL,
                  NULL);

  const live_model uninterrupted =
      create_live_model(initial_values, tied, 0, -1, SHAPE_NORMAL);

  /* Expected linear schedule factors for warmup=4, total=6, min_ratio=0.25:
   * before update 1..6: 0.25, 0.50, 0.75, 1.00, 0.625, 0.25. */
  static const uint32_t EXPECTED_SCHEDULE[UPDATE_COUNT + 1] = {
      UINT32_C(0x3e800000), /* 0.25f before update 1 */
      UINT32_C(0x3f000000), /* 0.50f before update 2 */
      UINT32_C(0x3f400000), /* 0.75f before update 3 (split) */
      UINT32_C(0x3f800000), /* 1.00f before update 4 */
      UINT32_C(0x3f200000), /* 0.625f before update 5 */
      UINT32_C(0x3e800000), /* 0.25f before update 6 */
      UINT32_C(0x3e800000), /* 0.25f after update 6 */
  };

  size_t clipped_steps = 0u;
  for (size_t step = 0u; step < SPLIT_UPDATE; ++step) {
    uint32_t factor = 0u;
    CHECK(et_o2_optimizer_schedule_factor_bits_v1(uninterrupted.optimizer,
                                                  &factor, NULL) == 0);
    CHECK(factor == EXPECTED_SCHEDULE[step]);
    double grad_norm = 0.0;
    (void)train_one_update(runtime, &uninterrupted, step, &grad_norm);
    if (grad_norm > 0.5)
      clipped_steps++;
  }

  state_bits *split = calloc(1u, sizeof(*split));
  state_bits *loaded = calloc(1u, sizeof(*loaded));
  state_bits *expected = calloc(1u, sizeof(*expected));
  state_bits *actual = calloc(1u, sizeof(*actual));
  CHECK(split != NULL && loaded != NULL && expected != NULL && actual != NULL);

  capture_state(runtime, &uninterrupted, DOCUMENTS[0], -1, split);
  CHECK(split->completed == SPLIT_UPDATE);
  CHECK(split->schedule_factor == EXPECTED_SCHEDULE[SPLIT_UPDATE]);
  CHECK(memcmp(split->values, initial_values,
               split->total_words * sizeof(uint32_t)) != 0);

  /* Every parameter must have nonzero exp_avg and exp_avg_sq at the split. */
  for (size_t slot = 0u; slot < split->param_count; ++slot) {
    for (size_t m = 0u; m < MOMENT_COUNT; ++m) {
      uint32_t activity = 0u;
      for (size_t i = 0u; i < ROSTER[slot].count; ++i)
        activity |=
            split->moments[m][ROSTER[slot].offset + i] & UINT32_C(0x7fffffff);
      CHECK(activity != 0u);
    }
  }

  const et_o2_state_reconstruct_config_v1 cfg =
      make_run_config(tied, split->completed);
  et_o2_optimizer_state *restored = NULL;
  CHECK(reconstruct_state(split, &cfg, -1, &restored) == 0);
  CHECK(restored != NULL);

  check_negative_reconstruction_and_reload(runtime, split, restored);

  /* Create fresh recipient with distinct parameter handles and distinct
   * constant/unclipped optimizer configuration, then restore detached state. */
  const live_model resumed =
      create_live_model(split->values, tied, 1, -1, SHAPE_NORMAL);
  for (size_t slot = 0u; slot < resumed.param_count; ++slot)
    CHECK(resumed.parameters[slot] != uninterrupted.parameters[slot]);

  CHECK(et_o2_optimizer_load_state_v1(resumed.optimizer, restored, NULL) == 0);
  CHECK(et_o2_optimizer_state_release_v1(restored, NULL) == 0);
  /* Released detached state must be rejected without mutating resumed. */
  CHECK(et_o2_optimizer_load_state_v1(resumed.optimizer, restored, NULL) ==
        ET_O2_STATUS_INVALID_STATE);

  capture_state(runtime, &resumed, DOCUMENTS[0], -1, loaded);
  check_same_state(loaded, split, 1);

  /* Verify injected non-finite gradients leave resumed live state untouched
   * right before update 3, then clean continuation matches uninterrupted. */
  check_nonfinite_gradient_atomicity(runtime, &resumed, SPLIT_UPDATE);

  for (size_t step = SPLIT_UPDATE; step < UPDATE_COUNT; ++step) {
    double grad_norm_u = 0.0;
    double grad_norm_r = 0.0;
    const double pre_u =
        train_one_update(runtime, &uninterrupted, step, &grad_norm_u);
    const double pre_r =
        train_one_update(runtime, &resumed, step, &grad_norm_r);
    CHECK(f64_to_bits(pre_u) == f64_to_bits(pre_r));
    if (grad_norm_u > 0.5)
      clipped_steps++;

    capture_state(runtime, &uninterrupted, DOCUMENTS[step], -1, expected);
    capture_state(runtime, &resumed, DOCUMENTS[step], -1, actual);
    CHECK(actual->completed == step + 1u);
    CHECK(actual->schedule_factor == EXPECTED_SCHEDULE[step + 1u]);
    check_same_state(actual, expected, 1);
  }

  /* Verify global-L2 clipping was actively exercised and doc-0 loss improved. */
  CHECK(clipped_steps >= 1u);
  capture_state(runtime, &uninterrupted, DOCUMENTS[0], -1, expected);
  capture_state(runtime, &resumed, DOCUMENTS[0], -1, actual);
  check_same_state(actual, expected, 1);
  double final_doc0_loss = 0.0;
  memcpy(&final_doc0_loss, &actual->eval_loss_bits, sizeof(final_doc0_loss));
  CHECK(final_doc0_loss < initial_eval_loss);

  printf("MOD5 V256 %s (%zu params, %zu words): PASS "
         "(2+4 updates bit-exact, clipped=%zu/%d, "
         "doc0_loss=%.9f->%.9f, final_loss_bits=0x%016" PRIx64 ")\n",
         label, actual->param_count, actual->total_words, clipped_steps,
         UPDATE_COUNT, initial_eval_loss, final_doc0_loss,
         actual->eval_loss_bits);

  free(split);
  free(loaded);
  free(expected);
  free(actual);
}

int main(void) {
  et_kernel_runtime *runtime = discover_mod5();
  check_variant_continuation(runtime, 0);
  check_variant_continuation(runtime, 1);
  et_kernel_runtime_destroy(runtime);
  puts("MOD5 V256 O2 continuation witness PASS");
  return EXIT_SUCCESS;
}
