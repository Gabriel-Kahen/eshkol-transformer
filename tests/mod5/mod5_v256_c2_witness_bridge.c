/* Test-only native MOD5 V256 decoder bridge for the Eshkol C2 witness. */
#include "mod5_v256_c2_witness_bridge.h"

#include "eshkol_transformer/mod5_primitives_abi.h"
#include "mod5_v256_c2_transfer.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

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
  LOGIT_BYTES = LOGIT_COUNT * 4,
  UNTIED_PARAMS = 12,
  TIED_PARAMS = 11,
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
  size_t count;
  size_t offset;
} slot_spec;

static const slot_spec ROSTER[UNTIED_PARAMS] = {
    {2u, 128u, 0u},      {2u, 256u, 128u},    {2u, 256u, 384u},
    {2u, 128u, 640u},    {2u, 512u, 768u},    {2u, 512u, 1280u},
    {2u, 512u, 1792u},   {1u, 16u, 2304u},    {1u, 16u, 2320u},
    {2u, 4096u, 2336u},  {1u, 16u, 6432u},    {2u, 4096u, 6448u},
};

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

static unsigned char *bytevector_payload(void *header, int64_t expected_bytes) {
  int64_t actual = -1;
  if (header == NULL || expected_bytes < 0)
    return NULL;
  memcpy(&actual, header, sizeof(actual));
  if (actual != expected_bytes)
    return NULL;
  return (unsigned char *)header + sizeof(actual);
}

static uint32_t load_u32_le(const unsigned char *bytes) {
  return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8u) |
         ((uint32_t)bytes[2] << 16u) | ((uint32_t)bytes[3] << 24u);
}

static void store_u32_le(unsigned char *bytes, uint32_t value) {
  bytes[0] = (unsigned char)(value & 0xffu);
  bytes[1] = (unsigned char)((value >> 8u) & 0xffu);
  bytes[2] = (unsigned char)((value >> 16u) & 0xffu);
  bytes[3] = (unsigned char)((value >> 24u) & 0xffu);
}

static void store_u64_le(unsigned char *bytes, uint64_t value) {
  for (size_t i = 0u; i < 8u; ++i)
    bytes[i] = (unsigned char)((value >> (8u * i)) & 0xffu);
}

static uint32_t f32_to_bits(float value) {
  uint32_t bits = 0u;
  memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static const et_kernel_provider_v1 *resolve_mod5(void *context,
                                                 const char *symbol) {
  (void)context;
  return strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0
             ? et_mod5_kernel_provider_v1()
             : NULL;
}

static et_kernel_tensor_view_v1 make_view(void *data, const char *dtype,
                                          size_t element_bytes, size_t rank,
                                          const uint64_t *shape) {
  size_t bytes = element_bytes;
  for (size_t i = 0u; i < rank; ++i)
    bytes *= (size_t)shape[i];
  return (et_kernel_tensor_view_v1){
      .struct_size = ET_KERNEL_TENSOR_VIEW_V1_0_SIZE,
      .data = data,
      .byte_length = bytes,
      .dtype = dtype,
      .device = "cpu",
      .layout = ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR,
      .offset_bytes = 0u,
      .rank = rank,
      .shape = shape,
  };
}

static int dispatch_mod5(const et_kernel_runtime *runtime, const char *cap,
                         const et_kernel_request_v1 *request, size_t ni,
                         const et_kernel_tensor_view_v1 *in, size_t no,
                         et_kernel_tensor_view_v1 *out) {
  const et_kernel_call_v1 call = {
      .struct_size = ET_KERNEL_CALL_V1_0_SIZE,
      .capability = cap,
      .request = request,
      .input_count = ni,
      .input_stride = sizeof(*in),
      .input_bytes = ni * sizeof(*in),
      .inputs = in,
      .output_count = no,
      .output_stride = sizeof(*out),
      .output_bytes = no * sizeof(*out),
      .outputs = out,
  };
  et_kernel_error error;
  return et_kernel_runtime_dispatch(runtime, &call, &error) == 0;
}

static int rms_dispatch(const et_kernel_runtime *runtime, float *x,
                        float *gamma, float *upstream, float *y,
                        float *dgamma) {
  const uint64_t shape[] = {1u, TOKENS, WIDTH};
  const uint64_t gamma_shape[] = {WIDTH};
  float epsilon = 0.125f;
  const et_kernel_request_v1 request = {
      sizeof(request),
      upstream != NULL ? "rmsnorm.backward" : "rmsnorm.forward",
      "f32",
      "cpu",
      3u,
      shape,
      1u,
      {0},
  };
  const et_kernel_tensor_view_v1 in[] = {
      make_view(x, "f32", sizeof(float), 3u, shape),
      make_view(gamma, "f32", sizeof(float), 1u, gamma_shape),
      make_view(&epsilon, "f32", sizeof(float), 0u, NULL),
      make_view(upstream, "f32", sizeof(float), 3u, shape),
  };
  et_kernel_tensor_view_v1 out[] = {
      make_view(y, "f32", sizeof(float), 3u, shape),
      make_view(dgamma, "f32", sizeof(float), 1u, gamma_shape),
  };
  return dispatch_mod5(runtime, "kernel.rmsnorm", &request,
                       upstream != NULL ? 4u : 3u, in,
                       upstream != NULL ? 2u : 1u, out);
}

static int swiglu_dispatch(const et_kernel_runtime *runtime, float *gate,
                           float *up, float *upstream, float *y, float *dup) {
  const uint64_t shape[] = {1u, TOKENS, FFN_WIDTH};
  const et_kernel_request_v1 request = {
      sizeof(request),
      upstream != NULL ? "swiglu.backward" : "swiglu.forward",
      "f32",
      "cpu",
      3u,
      shape,
      1u,
      {0},
  };
  const et_kernel_tensor_view_v1 in[] = {
      make_view(gate, "f32", sizeof(float), 3u, shape),
      make_view(up, "f32", sizeof(float), 3u, shape),
      make_view(upstream, "f32", sizeof(float), 3u, shape),
  };
  et_kernel_tensor_view_v1 out[] = {
      make_view(y, "f32", sizeof(float), 3u, shape),
      make_view(dup, "f32", sizeof(float), 3u, shape),
  };
  return dispatch_mod5(runtime, "kernel.swiglu", &request,
                       upstream != NULL ? 3u : 2u, in,
                       upstream != NULL ? 2u : 1u, out);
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

static int attention_dispatch(const et_kernel_runtime *runtime, const float *q,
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

  const et_kernel_request_v1 request = {
      sizeof(request),
      backward ? "variant-attention.backward" : "variant-attention.forward",
      "f32",
      "cpu",
      6u,
      shape,
      1u,
      {0},
  };
  const et_kernel_tensor_view_v1 in[] = {
      make_view(q_packed, "f32", sizeof(float), 4u, q_shape),
      make_view(k_packed, "f32", sizeof(float), 4u, kv_shape),
      make_view(v_packed, "f32", sizeof(float), 4u, kv_shape),
      make_view(qpos, "i64", sizeof(int64_t), 2u, pos_shape),
      make_view(kpos, "i64", sizeof(int64_t), 2u, pos_shape),
      make_view(keep, "bool", sizeof(uint8_t), 3u, mask_shape),
      make_view(slopes, "f32", sizeof(float), 1u, slopes_shape),
      make_view(&window, "i64", sizeof(int64_t), 0u, NULL),
      make_view(up_packed, "f32", sizeof(float), 4u, q_shape),
  };
  et_kernel_tensor_view_v1 out[] = {
      make_view(y_packed, "f32", sizeof(float), 4u, q_shape),
      make_view(dk_packed, "f32", sizeof(float), 4u, kv_shape),
      make_view(dv_packed, "f32", sizeof(float), 4u, kv_shape),
  };
  if (!dispatch_mod5(runtime, "kernel.variant-attention", &request,
                     backward ? 9u : 8u, in, backward ? 3u : 1u, out))
    return 0;
  unpack_heads(y_packed, HEADS, out_or_dq);
  if (backward) {
    unpack_heads(dk_packed, KV_HEADS, dk);
    unpack_heads(dv_packed, KV_HEADS, dv);
  }
  return 1;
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

static int has_plane(const et_kernel_tensor_view_v1 *view, const char *dtype,
                     size_t bytes) {
  return view != NULL && view->struct_size == ET_KERNEL_TENSOR_VIEW_V1_0_SIZE &&
         view->data != NULL && view->shape != NULL && view->rank == 2u &&
         view->shape[0] == 1u && view->shape[1] == TOKENS &&
         view->byte_length == bytes && view->offset_bytes == 0u &&
         view->layout == ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR &&
         view->dtype != NULL && strcmp(view->dtype, dtype) == 0 &&
         view->device != NULL && strcmp(view->device, "cpu") == 0;
}

et_f32_parameter *et_mod5_v256_c2_test_parameter_v1(
    int64_t slot, int64_t tied, void *bytes_header, int64_t byte_length) {
  if ((tied != 0 && tied != 1) || slot < 0 || slot >= UNTIED_PARAMS ||
      (tied == 1 && slot == SLOT_WEMB) || byte_length < 0)
    return NULL;
  const size_t index = (size_t)slot;
  const size_t count = ROSTER[index].count;
  const int64_t expected_bytes = (int64_t)(count * sizeof(uint32_t));
  const unsigned char *payload = bytevector_payload(bytes_header, byte_length);
  if (payload == NULL || (byte_length != 0 && byte_length != expected_bytes))
    return NULL;

  uint32_t words[VOCAB * WIDTH];
  if (byte_length == 0) {
    /* Exact deterministic V256 initializer matching mod5_v256_fixture.py and
     * tied_model() in mod5_v256_gradient.py. */
    const size_t source_slot =
        (tied == 1 && index == SLOT_WHEAD) ? (size_t)SLOT_WEMB : index;
    const float base = ROSTER[source_slot].rank == 1u ? 1.0f : 0.0f;
    for (size_t i = 0u; i < count; ++i) {
      const int seed =
          (int)((29u * source_slot + 11u * i + i / 5u) % 37u) - 18;
      words[i] = f32_to_bits(base + (float)seed * 0x1p-7f);
    }
  } else {
    for (size_t i = 0u; i < count; ++i)
      words[i] = load_u32_le(payload + i * 4u);
  }
  return et_mod5_v256_test_parameter_v1(slot, words, (int64_t)count);
}

int64_t et_mod5_v256_c2_test_copy_tokens_v1(
    const et_kernel_tensor_view_v1 *view, void *out_bytes_header) {
  unsigned char *payload = bytevector_payload(out_bytes_header, TOKENS);
  if (payload == NULL || !has_plane(view, "i64", TOKENS * sizeof(int64_t)))
    return -1;
  const unsigned char *src = (const unsigned char *)view->data;
  unsigned char tokens[TOKENS];
  for (size_t i = 0u; i < TOKENS; ++i) {
    int64_t token = 0;
    memcpy(&token, src + i * sizeof(token), sizeof(token));
    if (token < 0 || token >= VOCAB)
      return -1;
    tokens[i] = (unsigned char)token;
  }
  memcpy(payload, tokens, TOKENS);
  return 0;
}

int64_t et_mod5_v256_c2_test_full_mask_v1(
    const et_kernel_tensor_view_v1 *view) {
  static const unsigned char expected[TOKENS] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u};
  return (has_plane(view, "bool", sizeof(expected)) &&
          memcmp(view->data, expected, sizeof(expected)) == 0)
             ? 1
             : 0;
}

int64_t et_mod5_v256_c2_test_run_v1(
    int64_t mode, void *inputs_header, void *targets_header, void *loss_header,
    void *logits_header, et_f32_parameter *p0, et_f32_parameter *p1,
    et_f32_parameter *p2, et_f32_parameter *p3, et_f32_parameter *p4,
    et_f32_parameter *p5, et_f32_parameter *p6, et_f32_parameter *p7,
    et_f32_parameter *p8, et_f32_parameter *p9, et_f32_parameter *p10,
    et_f32_parameter *p11) {
  if (mode < 0 || mode > 3)
    return -1;
  const int tied = (mode == 1 || mode == 3) ? 1 : 0;
  const int backward = (mode == 0 || mode == 1) ? 1 : 0;
  const size_t param_count = tied ? (size_t)TIED_PARAMS : (size_t)UNTIED_PARAMS;
  const size_t total_words =
      tied ? (size_t)TOTAL_TIED_WORDS : (size_t)TOTAL_UNTIED_WORDS;

  et_f32_parameter *const parameters[UNTIED_PARAMS] = {
      p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11,
  };
  if (tied) {
    if (p11 != p9)
      return -1;
  } else {
    if (p11 == NULL || p11 == p9)
      return -1;
  }
  for (size_t i = 0u; i < param_count; ++i) {
    if (parameters[i] == NULL)
      return -1;
    for (size_t j = i + 1u; j < param_count; ++j) {
      if (parameters[i] == parameters[j])
        return -1;
    }
  }

  const unsigned char *inputs = bytevector_payload(inputs_header, TOKENS);
  const unsigned char *targets = bytevector_payload(targets_header, TOKENS);
  unsigned char *loss_out = bytevector_payload(loss_header, 8);
  unsigned char *logits_out = bytevector_payload(logits_header, LOGIT_BYTES);
  if (inputs == NULL || targets == NULL || loss_out == NULL ||
      logits_out == NULL)
    return -1;

  uint32_t param_words[TOTAL_UNTIED_WORDS];
  memset(param_words, 0, sizeof(param_words));
  for (size_t slot = 0u; slot < param_count; ++slot) {
    if (et_mod5_v256_test_parameter_bits_v1(
            (int64_t)slot, parameters[slot], param_words + ROSTER[slot].offset,
            (int64_t)ROSTER[slot].count) != 0)
      return -1;
  }

  float w[TOTAL_UNTIED_WORDS];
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

  et_kernel_runtime *runtime = NULL;
  et_kernel_error error;
  if (et_kernel_runtime_discover(resolve_mod5, NULL, &runtime, &error) != 0)
    return -1;

  decoder_activations *act = calloc(1u, sizeof(*act));
  int64_t status = -1;
  if (act == NULL)
    goto cleanup;

  for (size_t t = 0u; t < TOKENS; ++t) {
    const size_t token = inputs[t];
    memcpy(act->x + t * WIDTH, wemb + token * WIDTH, WIDTH * sizeof(float));
  }
  if (!rms_dispatch(runtime, act->x, gamma1, NULL, act->norm1, NULL))
    goto cleanup;
  linear_forward(act->norm1, wq, WIDTH, WIDTH, act->q);
  linear_forward(act->norm1, wk, KV_WIDTH, WIDTH, act->k);
  linear_forward(act->norm1, wv, KV_WIDTH, WIDTH, act->v);
  if (!attention_dispatch(runtime, act->q, act->k, act->v, NULL, act->attn,
                          NULL, NULL))
    goto cleanup;
  linear_forward(act->attn, wo, WIDTH, WIDTH, act->proj);
  for (size_t i = 0u; i < TOKENS * WIDTH; ++i)
    act->res1[i] = act->x[i] + act->proj[i];

  if (!rms_dispatch(runtime, act->res1, gamma2, NULL, act->norm2, NULL))
    goto cleanup;
  linear_forward(act->norm2, wgate, FFN_WIDTH, WIDTH, act->gate);
  linear_forward(act->norm2, wup, FFN_WIDTH, WIDTH, act->up);
  if (!swiglu_dispatch(runtime, act->gate, act->up, NULL, act->hidden, NULL))
    goto cleanup;
  linear_forward(act->hidden, wdown, WIDTH, FFN_WIDTH, act->down);
  for (size_t i = 0u; i < TOKENS * WIDTH; ++i)
    act->res2[i] = act->res1[i] + act->down[i];

  if (!rms_dispatch(runtime, act->res2, gamma_final, NULL, act->norm_final,
                    NULL))
    goto cleanup;
  linear_forward(act->norm_final, whead, VOCAB, WIDTH, act->logits);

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
    const size_t target = targets[t];
    total_loss += ((double)peak - (double)row[target]) + log(sum_exp);
    if (backward) {
      for (size_t v = 0u; v < VOCAB; ++v) {
        const double prob = exps[v] / sum_exp;
        const double diff = prob - (v == target ? 1.0 : 0.0);
        d_logits[t * VOCAB + v] = (float)(diff / (double)TOKENS);
      }
    }
  }
  const double mean_loss = total_loss / (double)TOKENS;
  if (!isfinite(mean_loss) || mean_loss <= 0.0)
    goto cleanup;

  if (backward) {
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
    if (!rms_dispatch(runtime, act->res2, gamma_final, d_norm_final, d_res2,
                      g + ROSTER[SLOT_GAMMA_FINAL].offset))
      goto cleanup;

    memcpy(d_res1, d_res2, sizeof(d_res1));
    linear_backward_accum(act->hidden, wdown, WIDTH, FFN_WIDTH, d_res2,
                          d_hidden, g + ROSTER[SLOT_WDOWN].offset);
    if (!swiglu_dispatch(runtime, act->gate, act->up, d_hidden, d_gate, d_up))
      goto cleanup;
    linear_backward_accum(act->norm2, wgate, FFN_WIDTH, WIDTH, d_gate, d_norm2,
                          g + ROSTER[SLOT_WGATE].offset);
    linear_backward_accum(act->norm2, wup, FFN_WIDTH, WIDTH, d_up, d_norm2,
                          g + ROSTER[SLOT_WUP].offset);
    if (!rms_dispatch(runtime, act->res1, gamma2, d_norm2, d_res1_norm2,
                      g + ROSTER[SLOT_GAMMA2].offset))
      goto cleanup;
    for (size_t i = 0u; i < TOKENS * WIDTH; ++i)
      d_res1[i] += d_res1_norm2[i];

    memcpy(d_x, d_res1, sizeof(d_x));
    linear_backward_accum(act->attn, wo, WIDTH, WIDTH, d_res1, d_attn,
                          g + ROSTER[SLOT_WO].offset);
    if (!attention_dispatch(runtime, act->q, act->k, act->v, d_attn, d_q, d_k,
                            d_v))
      goto cleanup;
    linear_backward_accum(act->norm1, wq, WIDTH, WIDTH, d_q, d_norm1,
                          g + ROSTER[SLOT_WQ].offset);
    linear_backward_accum(act->norm1, wk, KV_WIDTH, WIDTH, d_k, d_norm1,
                          g + ROSTER[SLOT_WK].offset);
    linear_backward_accum(act->norm1, wv, KV_WIDTH, WIDTH, d_v, d_norm1,
                          g + ROSTER[SLOT_WV].offset);
    if (!rms_dispatch(runtime, act->x, gamma1, d_norm1, d_x_norm1,
                      g + ROSTER[SLOT_GAMMA1].offset))
      goto cleanup;
    for (size_t i = 0u; i < TOKENS * WIDTH; ++i)
      d_x[i] += d_x_norm1[i];

    float emb_grad[VOCAB * WIDTH];
    memset(emb_grad, 0, sizeof(emb_grad));
    for (size_t t = 0u; t < TOKENS; ++t) {
      const size_t token = inputs[t];
      for (size_t d = 0u; d < WIDTH; ++d)
        emb_grad[token * WIDTH + d] += d_x[t * WIDTH + d];
    }
    if (tied) {
      float *combined = g + ROSTER[SLOT_WHEAD].offset;
      for (size_t i = 0u; i < ROSTER[SLOT_WHEAD].count; ++i)
        combined[i] += emb_grad[i];
    } else {
      memcpy(g + ROSTER[SLOT_WEMB].offset, emb_grad, sizeof(emb_grad));
    }

    uint32_t grad_words[TOTAL_UNTIED_WORDS];
    memcpy(grad_words, g, total_words * sizeof(uint32_t));
    if (et_mod5_v256_test_gradient_transfer_v1(
            parameters, (int64_t)param_count, grad_words, (int64_t)total_words,
            tied) != 0)
      goto cleanup;
  }

  uint64_t loss_bits = 0u;
  memcpy(&loss_bits, &mean_loss, sizeof(loss_bits));
  store_u64_le(loss_out, loss_bits);
  for (size_t i = 0u; i < LOGIT_COUNT; ++i)
    store_u32_le(logits_out + i * 4u, f32_to_bits(act->logits[i]));
  status = 0;

cleanup:
  free(act);
  et_kernel_runtime_destroy(runtime);
  return status;
}
