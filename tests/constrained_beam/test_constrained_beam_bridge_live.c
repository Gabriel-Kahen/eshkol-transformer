#include "beam_search_eshkol_bridge.h"
#include "constrained_beam_eshkol_bridge.h"
#include "eshkol_transformer/ac4_checkpointing_abi.h"
#include "eshkol_transformer/t2_bpe_trainer_abi.h"

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ET_CB_WRAP_ALLOC
void *__real_malloc(size_t size);
void *__real_calloc(size_t nmemb, size_t size);
void *__real_realloc(void *ptr, size_t size);
void __real_free(void *ptr);

static int g_forbid_alloc = 0;

void *__wrap_malloc(size_t size) {
  if (g_forbid_alloc) {
    fprintf(stderr, "unexpected malloc(%zu) during live bridge step\n", size);
    abort();
  }
  return __real_malloc(size);
}

void *__wrap_calloc(size_t nmemb, size_t size) {
  if (g_forbid_alloc) {
    fprintf(stderr, "unexpected calloc(%zu, %zu) during live bridge step\n",
            nmemb, size);
    abort();
  }
  return __real_calloc(nmemb, size);
}

void *__wrap_realloc(void *ptr, size_t size) {
  if (g_forbid_alloc) {
    fprintf(stderr, "unexpected realloc(%zu) during live bridge step\n", size);
    abort();
  }
  return __real_realloc(ptr, size);
}

void __wrap_free(void *ptr) {
  if (g_forbid_alloc) {
    fprintf(stderr, "unexpected free() during live bridge step\n");
    abort();
  }
  __real_free(ptr);
}
#else
static int g_forbid_alloc = 0;
#endif

enum {
  LAYERS = 2,
  ROWS = 2,
  CONTEXT = 3,
  Q_HEADS = 4,
  KV_HEADS = 2,
  HEAD_DIM = 2,
  HIDDEN = Q_HEADS * HEAD_DIM,
  KV_WIDTH = KV_HEADS * HEAD_DIM,
  VOCAB = 261, /* 256 bytes + 2 BPE merges ("ab", "de") + BOS/EOS/PAD */
  STREAM = ROWS * CONTEXT * HIDDEN,
  PARAMS_PER_LAYER =
      2 * HIDDEN + 5 * HIDDEN * HIDDEN + 2 * KV_WIDTH * HIDDEN,
  PARAMETERS = LAYERS * PARAMS_PER_LAYER
};

typedef struct {
  uint32_t tokens[CONTEXT];
  size_t length;
} prefix_row;

typedef struct {
  float embedding[VOCAB][HIDDEN];
  float head[VOCAB][HIDDEN];
  float bias[VOCAB];
  float parameters[PARAMETERS];
  float *workspace;
  size_t workspace_bytes;
} cpu_live_model;

typedef struct {
  size_t count;
  et_beam_hypothesis_v1 hypotheses[ROWS];
} generation_out;

static const et_ac4_config_v1 k_model_config = {
    .shape = {LAYERS, ROWS, CONTEXT, Q_HEADS, KV_HEADS, HEAD_DIM},
    .mode = ET_AC4_FORWARD_ONLY,
    .policy = ET_AC4_POLICY_NONE,
    .epsilon = 0x1p-12f};

static void model_init(cpu_live_model *m, uint32_t eos_id, uint32_t tok_de) {
  memset(m, 0, sizeof(*m));
  et_ac4_memory_v1 plan;
  assert(et_ac4_plan_v1(&k_model_config, &plan) == ET_AC4_OK);
  assert(plan.activation_floats == STREAM);
  assert(plan.parameter_floats_per_layer == PARAMS_PER_LAYER);
  assert(plan.parameter_floats == PARAMETERS);
  assert(plan.workspace_bytes > 0u);
  m->workspace = (float *)calloc(1u, plan.workspace_bytes);
  assert(m->workspace != NULL);
  m->workspace_bytes = plan.workspace_bytes;

  for (uint32_t t = 0u; t < VOCAB; ++t) {
    for (size_t h = 0u; h < HIDDEN; ++h) {
      m->embedding[t][h] =
          (float)((int)((t * (h + 3u) + h * 7u) % 23u) - 11) * 0x1p-4f;
      m->head[t][h] =
          (float)((int)((t * (h + 5u) + h * 11u) % 19u) - 9) * 0x1p-4f;
    }
  }
  for (size_t p = 0u; p < PARAMETERS; ++p)
    m->parameters[p] = (float)((int)((p * 13u + 5u) % 17u) - 8) * 0x1p-6f;
  for (size_t layer = 0u; layer < LAYERS; ++layer) {
    const size_t base = layer * PARAMS_PER_LAYER;
    const size_t gamma2_off =
        HIDDEN + 2u * HIDDEN * HIDDEN + 2u * KV_WIDTH * HIDDEN;
    for (size_t h = 0u; h < HIDDEN; ++h) {
      m->parameters[base + h] = 1.0f;
      m->parameters[base + gamma2_off + h] = 1.0f;
    }
  }
  /* Force forbidden byte 'x' and premature EOS to dominate raw logits on step
   * 1, proving DFA masking overrides raw top tokens. Keep 'd' below {'b','c',
   * "de"} so both active beams reach accepting states within max_new_tokens=3,
   * exercising both split-byte and multi-byte merge completions to EOS. */
  m->bias['x'] = 16.0f;
  m->bias[eos_id] = 8.0f;
  m->bias['d'] = -4.0f;
  m->bias[tok_de] = 0.75f;
}

static void model_destroy(cpu_live_model *m) {
  free(m->workspace);
  m->workspace = NULL;
  m->workspace_bytes = 0u;
}

/* Live 2-layer GQA AC4/MOD5 CPU-f32 forward pass on [2, 3, 8] -> logits. */
static void model_forward_logits(const cpu_live_model *m,
                                 const prefix_row rows[ROWS], size_t count,
                                 float *logits_out) {
  assert(count > 0u && count <= ROWS);
  float input[STREAM];
  float target[STREAM];
  float hidden[STREAM];
  memset(input, 0, sizeof(input));
  memset(target, 0, sizeof(target));

  for (size_t r = 0u; r < count; ++r) {
    assert(rows[r].length > 0u && rows[r].length <= CONTEXT);
    for (size_t pos = 0u; pos < rows[r].length; ++pos) {
      const uint32_t tok = rows[r].tokens[pos];
      assert(tok < VOCAB);
      memcpy(input + (r * CONTEXT + pos) * HIDDEN, m->embedding[tok],
             HIDDEN * sizeof(float));
    }
  }

  const et_ac4_io_v1 io = {.input = {input, STREAM},
                           .target = {target, STREAM},
                           .parameters = {m->parameters, PARAMETERS},
                           .output = {hidden, STREAM},
                           .workspace = m->workspace,
                           .workspace_bytes = m->workspace_bytes};
  et_ac4_result_v1 ac4_res;
  assert(et_ac4_run_v1(&k_model_config, &io, &ac4_res) == ET_AC4_OK);

  for (size_t r = 0u; r < count; ++r) {
    const float *last = hidden + (r * CONTEXT + rows[r].length - 1u) * HIDDEN;
    for (size_t t = 0u; t < VOCAB; ++t) {
      float v = m->bias[t];
      for (size_t h = 0u; h < HIDDEN; ++h)
        v += last[h] * m->head[t][h];
      assert(isfinite(v));
      assert(et_cb_aot_store_f32(logits_out,
                                 (int64_t)(ROWS * VOCAB * sizeof(float)),
                                 (int64_t)(r * VOCAB + t), (double)v) ==
             ET_BEAM_OK);
    }
  }
}

/* Independent binary64 log-softmax over a strictly ascending set of allowed
 * token IDs (no BEAM5 or CD5 code shared). */
static void ref_allowed_log_softmax(const float *row_logits,
                                    const uint32_t *allowed_ids, size_t n,
                                    double *out_log_probs) {
  assert(n > 0u);
  double max_v = (double)row_logits[allowed_ids[0]];
  for (size_t i = 1u; i < n; ++i) {
    assert(allowed_ids[i] > allowed_ids[i - 1u]);
    const double x = (double)row_logits[allowed_ids[i]];
    if (x > max_v)
      max_v = x;
  }
  double sum_exp = 0.0;
  for (size_t i = 0u; i < n; ++i)
    sum_exp += exp((double)row_logits[allowed_ids[i]] - max_v);
  const double lse = log(sum_exp);
  for (size_t i = 0u; i < n; ++i)
    out_log_probs[i] = ((double)row_logits[allowed_ids[i]] - max_v) - lse;
}

static double ref_wu_score(double sum_lp, uint32_t gen_len,
                           double length_penalty) {
  if (length_penalty == 0.0)
    return sum_lp;
  if (length_penalty == 1.0)
    return sum_lp / ((5.0 + (double)gen_len) / 6.0);
  return sum_lp / pow((5.0 + (double)gen_len) / 6.0, length_penalty);
}

/* Manual CD5 + BEAM5 composition control step (mirrors et_constrained_beam_step_v1). */
static et_beam_status manual_cd_beam_step(et_beam_state_v1 *beam,
                                          const et_cd_vocab_index *raw_idx,
                                          uint16_t start_state,
                                          const prefix_row rows[ROWS],
                                          const float *logits, size_t count) {
  double masked[ROWS * VOCAB];
  for (size_t r = 0u; r < count; ++r) {
    uint16_t st = start_state;
    for (size_t p = 1u; p < rows[r].length; ++p) {
      uint16_t next = ET_CD_DEAD_STATE;
      uint32_t fin = 0u;
      assert(et_cd_advance_token_v1(raw_idx, st, rows[r].tokens[p], &next,
                                    &fin) == ET_CD_OK);
      assert(fin == 0u);
      st = next;
    }
    float row_masked[VOCAB];
    const et_cd_status mst =
        et_cd_apply_logit_mask_v1(raw_idx, st, logits + r * VOCAB, row_masked);
    if (mst == ET_CD_ERR_NONFINITE)
      return ET_BEAM_ERR_NONFINITE;
    if (mst == ET_CD_ERR_NO_VALID_TOKENS)
      return ET_BEAM_ERR_NO_VALID_TOKENS;
    assert(mst == ET_CD_OK);
    for (size_t t = 0u; t < VOCAB; ++t)
      masked[r * VOCAB + t] = (double)row_masked[t];
  }
  return et_beam_step_v1(beam, masked, count);
}

static void read_active_rows_via_aot(const et_beam_state_v1 *beam,
                                     prefix_row rows[ROWS], size_t *out_count) {
  const int64_t n = et_beam_aot_active_count(beam);
  assert(n > 0 && n <= ROWS);
  *out_count = (size_t)n;
  for (int64_t r = 0; r < n; ++r) {
    const int64_t len = et_beam_aot_active_len(beam, r);
    assert(len > 0 && len <= CONTEXT);
    rows[r].length = (size_t)len;
    for (int64_t p = 0; p < len; ++p) {
      const int64_t tok = et_beam_aot_active_token(beam, r, p);
      assert(tok >= 0 && tok < VOCAB);
      rows[r].tokens[p] = (uint32_t)tok;
    }
  }
}

typedef enum {
  INJECT_NONE = 0,
  INJECT_FORBIDDEN_NAN,
  INJECT_FORBIDDEN_POS_INF,
  INJECT_FORBIDDEN_NEG_INF,
  INJECT_ALLOWED_NAN,
  INJECT_ALLOWED_POS_INF,
  INJECT_ALLOWED_NEG_INF
} fault_mode;

static float fault_value(fault_mode mode) {
  switch (mode) {
  case INJECT_FORBIDDEN_NAN:
  case INJECT_ALLOWED_NAN:
    return NAN;
  case INJECT_FORBIDDEN_POS_INF:
  case INJECT_ALLOWED_POS_INF:
    return INFINITY;
  case INJECT_FORBIDDEN_NEG_INF:
  case INJECT_ALLOWED_NEG_INF:
    return -INFINITY;
  default:
    return 0.0f;
  }
}

/*
 * Run live AOT-bridge constrained beam generation with:
 *   - zero-allocation enforcement around every live forward + et_cb_aot_step
 *   - simultaneous lockstep verification against artifact-loaded AOT index
 *   - simultaneous lockstep verification against manual CD5 + BEAM5 composition
 *   - optional fault injection on step 2 (2 active rows) with byte-exact state
 *     preservation checks and optional clean retry to completion!
 */
static et_beam_status run_live_bridge_generation(
    const cpu_live_model *model, const et_cb_aot_index *idx_literal,
    const et_cb_aot_index *idx_artifact, const et_cd_vocab_index *raw_idx,
    uint32_t prompt_tok, uint32_t eos_id, uint32_t max_new_tokens,
    uint32_t min_new_tokens, double length_penalty, fault_mode fault,
    bool test_aliasing_and_retry, generation_out *out_gen,
    int64_t step_lp_bits[CONTEXT][ROWS], int64_t *out_finished_count) {
  et_cd_vocab_index_info info;
  assert(et_cd_vocab_index_info_get(raw_idx, &info) == ET_CD_OK);
  assert(et_cb_aot_index_vocab_size(idx_literal) == VOCAB);
  assert(et_cb_aot_index_eos_token_id(idx_literal) == (int64_t)eos_id);
  assert(et_cb_aot_index_vocab_size(idx_artifact) == VOCAB);
  assert(et_cb_aot_index_eos_token_id(idx_artifact) == (int64_t)eos_id);

  assert(et_beam_aot_config_bytes() == (int64_t)sizeof(et_beam_config_v1));
  assert(et_beam_aot_state_bytes() == (int64_t)sizeof(et_beam_state_v1));
  assert(et_beam_aot_hyp_bytes() == (int64_t)sizeof(et_beam_hypothesis_v1));

  et_beam_config_v1 cfg;
  assert(et_beam_aot_set_config(&cfg, ROWS, VOCAB, eos_id, max_new_tokens,
                                min_new_tokens, 0, 0, length_penalty, 1.0) ==
         ET_BEAM_OK);

  et_beam_state_v1 beam_lit;
  et_beam_state_v1 beam_art;
  et_beam_state_v1 beam_man;
  et_beam_state_v1 snap;
  assert(et_beam_aot_init(&beam_lit, &cfg, &prompt_tok, 1) == ET_BEAM_OK);
  assert(et_cb_aot_copy_bytes(&beam_art, &beam_lit,
                              (int64_t)sizeof(beam_lit)) == ET_BEAM_OK);
  assert(et_cb_aot_copy_bytes(&beam_man, &beam_lit,
                              (int64_t)sizeof(beam_lit)) == ET_BEAM_OK);

  float last_valid_logits[ROWS * VOCAB];
  memset(last_valid_logits, 0, sizeof(last_valid_logits));
  size_t step_idx = 0u;
  while (et_beam_aot_is_done(&beam_lit) == 0) {
    assert(step_idx < CONTEXT);
    prefix_row rows[ROWS];
    size_t count = 0u;
    float logits[ROWS * VOCAB];

    /* Enforce ZERO heap allocations across live model forward and bridge step. */
    g_forbid_alloc = 1;
    read_active_rows_via_aot(&beam_lit, rows, &count);
    model_forward_logits(model, rows, count, logits);
    assert(et_cb_aot_copy_bytes(last_valid_logits, logits,
                                (int64_t)sizeof(logits)) == ET_BEAM_OK);

    assert(et_cb_aot_copy_bytes(&snap, &beam_lit, (int64_t)sizeof(beam_lit)) ==
           ET_BEAM_OK);

    /* On step 2 (2 active beams), optionally test aliasing + geometry negatives. */
    if (count == ROWS && test_aliasing_and_retry) {
      /* Close 81bfa78c review note: logits/index_handle and state/index_handle aliasing. */
      assert(et_cb_aot_step(&beam_lit, idx_literal, idx_literal, (int64_t)count,
                            VOCAB) == ET_BEAM_ERR_ALIASING);
      assert(et_cb_aot_step(&beam_lit, idx_literal,
                            (const unsigned char *)idx_literal + 4,
                            (int64_t)count, VOCAB) == ET_BEAM_ERR_ALIASING);
      assert(et_cb_aot_step(&beam_art, idx_artifact, idx_artifact,
                            (int64_t)count, VOCAB) == ET_BEAM_ERR_ALIASING);
      assert(et_cb_aot_step(&beam_art, idx_artifact,
                            (const unsigned char *)idx_artifact + 4,
                            (int64_t)count, VOCAB) == ET_BEAM_ERR_ALIASING);
      assert(et_cb_aot_step((void *)(uintptr_t)idx_literal, idx_literal, logits,
                            (int64_t)count, VOCAB) == ET_BEAM_ERR_ALIASING);
      assert(et_cb_aot_step(&beam_lit, idx_literal, &beam_lit, (int64_t)count,
                            VOCAB) == ET_BEAM_ERR_ALIASING);
      /* Mismatched row/vocab geometry must fail closed without state mutation. */
      assert(et_cb_aot_step(&beam_lit, idx_literal, logits, 1, VOCAB) ==
             ET_BEAM_ERR_INVALID_ARG);
      assert(et_cb_aot_step(&beam_lit, idx_literal, logits, (int64_t)count,
                            VOCAB - 1) == ET_BEAM_ERR_INVALID_ARG);
      assert(et_cb_aot_bytes_equal(&beam_lit, &snap,
                                   (int64_t)sizeof(beam_lit)) == 1);
      assert(et_cb_aot_bytes_equal(&beam_art, &snap,
                                   (int64_t)sizeof(beam_art)) == 1);
    }

    if (count == ROWS && fault != INJECT_NONE) {
      float bad_logits[ROWS * VOCAB];
      assert(et_cb_aot_copy_bytes(bad_logits, logits,
                                  (int64_t)sizeof(bad_logits)) == ET_BEAM_OK);
      /* Compute row 1's exact live DFA state to assert column admissibility. */
      uint16_t row1_state = info.start_state;
      for (size_t p = 1u; p < rows[1].length; ++p) {
        uint16_t next_s = ET_CD_DEAD_STATE;
        uint32_t fin = 0u;
        assert(et_cd_advance_token_v1(raw_idx, row1_state, rows[1].tokens[p],
                                      &next_s, &fin) == ET_CD_OK);
        assert(fin == 0u);
        row1_state = next_s;
      }
      const bool expect_allowed = (fault == INJECT_ALLOWED_NAN ||
                                   fault == INJECT_ALLOWED_POS_INF ||
                                   fault == INJECT_ALLOWED_NEG_INF);
      uint32_t target_col = prompt_tok; /* 'x' is always forbidden */
      if (expect_allowed) {
        bool found_allowed = false;
        for (uint32_t t = 0u; t < VOCAB; ++t) {
          if (et_cd_vocab_index_is_token_allowed(raw_idx, row1_state, t) ==
              1u) {
            target_col = t;
            found_allowed = true;
            break;
          }
        }
        assert(found_allowed);
      }
      assert(et_cd_vocab_index_is_token_allowed(raw_idx, row1_state,
                                                target_col) ==
             (expect_allowed ? 1u : 0u));
      bad_logits[VOCAB + target_col] = fault_value(fault);

      const int32_t st_lit =
          et_cb_aot_step(&beam_lit, idx_literal, bad_logits, (int64_t)count,
                         VOCAB);
      const int32_t st_art =
          et_cb_aot_step(&beam_art, idx_artifact, bad_logits, (int64_t)count,
                         VOCAB);
      assert(st_lit == ET_BEAM_ERR_NONFINITE);
      assert(st_art == ET_BEAM_ERR_NONFINITE);
      assert(et_cb_aot_bytes_equal(&beam_lit, &snap,
                                   (int64_t)sizeof(beam_lit)) == 1);
      assert(et_cb_aot_bytes_equal(&beam_art, &snap,
                                   (int64_t)sizeof(beam_art)) == 1);

      const et_beam_status st_man = manual_cd_beam_step(
          &beam_man, raw_idx, info.start_state, rows, bad_logits, count);
      assert(st_man == ET_BEAM_ERR_NONFINITE);
      assert(et_cb_aot_bytes_equal(&beam_man, &snap,
                                   (int64_t)sizeof(beam_man)) == 1);
      if (!test_aliasing_and_retry) {
        g_forbid_alloc = 0;
        return st_lit;
      }
      /* When test_aliasing_and_retry is set, proceed with clean valid logits
       * on the preserved beam state to prove rollback-safe retry! */
    }

    const int32_t st_lit =
        et_cb_aot_step(&beam_lit, idx_literal, logits, (int64_t)count, VOCAB);
    const int32_t st_art =
        et_cb_aot_step(&beam_art, idx_artifact, logits, (int64_t)count, VOCAB);
    assert(st_lit == st_art);
    if (st_lit != ET_BEAM_OK) {
      assert(et_cb_aot_bytes_equal(&beam_lit, &snap,
                                   (int64_t)sizeof(beam_lit)) == 1);
      assert(et_cb_aot_bytes_equal(&beam_art, &snap,
                                   (int64_t)sizeof(beam_art)) == 1);
      const et_beam_status st_man = manual_cd_beam_step(
          &beam_man, raw_idx, info.start_state, rows, logits, count);
      assert(st_man == st_lit);
      g_forbid_alloc = 0;
      return st_lit;
    }

    assert(et_cb_aot_bytes_equal(&beam_lit, &beam_art,
                                 (int64_t)sizeof(beam_lit)) == 1);
    assert(manual_cd_beam_step(&beam_man, raw_idx, info.start_state, rows,
                               logits, count) == ET_BEAM_OK);
    assert(et_cb_aot_bytes_equal(&beam_lit, &beam_man,
                                 (int64_t)sizeof(beam_lit)) == 1);

    if (step_lp_bits != NULL) {
      const int64_t active_after = et_beam_aot_active_count(&beam_lit);
      for (int64_t r = 0; r < ROWS; ++r) {
        step_lp_bits[step_idx][r] =
            (r < active_after)
                ? et_cb_aot_f64_bits(et_beam_aot_active_log_prob(&beam_lit, r))
                : 0;
      }
    }
    g_forbid_alloc = 0;
    step_idx += 1u;
  }

  et_beam_hypothesis_v1 ranked[ROWS];
  int64_t ranked_count = 0;
  g_forbid_alloc = 1;
  /* Stepping a completed beam must fail closed with ET_BEAM_ERR_STATE and
   * preserve the full beam state byte for byte. */
  assert(et_cb_aot_copy_bytes(&snap, &beam_lit, (int64_t)sizeof(beam_lit)) ==
         ET_BEAM_OK);
  assert(et_cb_aot_step(&beam_lit, idx_literal, last_valid_logits, 1, VOCAB) ==
         ET_BEAM_ERR_STATE);
  assert(et_cb_aot_bytes_equal(&beam_lit, &snap, (int64_t)sizeof(beam_lit)) ==
         1);

  if (out_finished_count != NULL)
    *out_finished_count = et_beam_aot_finished_count(&beam_lit);

  assert(et_beam_aot_finalize(&beam_lit, ranked, ROWS, &ranked_count) ==
         ET_BEAM_OK);
  assert(ranked_count > 0 && ranked_count <= ROWS);

  generation_out local;
  memset(&local, 0, sizeof(local));
  for (int64_t i = 0; i < ranked_count; ++i) {
    if (et_beam_aot_hyp_finished(ranked, i) == 1) {
      local.hypotheses[local.count++] = ranked[i];
    }
  }
  g_forbid_alloc = 0;

  if (local.count == 0u)
    return ET_BEAM_ERR_NO_VALID_TOKENS;

  *out_gen = local;
  return ET_BEAM_OK;
}

static void verify_decoded_and_accepted(const et_t2_bpe_model *tok,
                                        const et_cd_dfa *dfa,
                                        const et_beam_hypothesis_v1 *hyp,
                                        uint32_t prompt_tok, uint32_t eos_id,
                                        const char *expected_str) {
  assert(hyp->finished == 1u);
  assert(hyp->seq_len == hyp->generated_len + 1u);
  assert(hyp->tokens[0] == prompt_tok);
  assert(hyp->tokens[hyp->seq_len - 1u] == eos_id);

  uint8_t decoded[16];
  size_t decoded_len = 0u;
  assert(et_t2_bpe_decode(tok, hyp->tokens + 1u, hyp->generated_len, decoded,
                          sizeof(decoded), &decoded_len) == ET_T2_BPE_OK);
  const size_t exp_len = strlen(expected_str);
  assert(decoded_len == exp_len);
  assert(memcmp(decoded, expected_str, exp_len) == 0);

  uint32_t accepted = 0u;
  assert(et_cd_dfa_accepts_bytes(dfa, decoded, decoded_len, &accepted) ==
         ET_CD_OK);
  assert(accepted == 1u);
}

int main(void) {
  /* 1. Train native T2 BPE vocabulary (256 bytes + "ab" + "de" + BOS/EOS/PAD). */
  const uint8_t doc0[] = {'a', 'b', 'a', 'b', 'a', 'b'};
  const uint8_t doc1[] = {'d', 'e', 'd', 'e', 'd', 'e'};
  const et_t2_bpe_document docs[2] = {{doc0, sizeof(doc0)},
                                      {doc1, sizeof(doc1)}};
  const et_t2_bpe_train_config train_cfg = {
      VOCAB, 2u,
      ET_T2_BPE_SPECIAL_BOS | ET_T2_BPE_SPECIAL_EOS | ET_T2_BPE_SPECIAL_PAD};

  et_t2_bpe_model *tokenizer = NULL;
  assert(et_t2_bpe_train(docs, 2u, &train_cfg, &tokenizer) == ET_T2_BPE_OK);

  et_t2_bpe_info tinfo;
  assert(et_t2_bpe_get_info(tokenizer, &tinfo) == ET_T2_BPE_OK);
  assert(tinfo.vocab_size == VOCAB);
  assert(tinfo.merge_count == 2u);
  assert(tinfo.eos_id < VOCAB);

  uint32_t tok_ab = 0u;
  uint32_t tok_de = 0u;
  uint32_t tok_prompt = 0u;
  size_t enc_n = 0u;
  assert(et_t2_bpe_encode(tokenizer, (const uint8_t *)"ab", 2u, &tok_ab, 1u,
                          &enc_n) == ET_T2_BPE_OK &&
         enc_n == 1u);
  assert(et_t2_bpe_encode(tokenizer, (const uint8_t *)"de", 2u, &tok_de, 1u,
                          &enc_n) == ET_T2_BPE_OK &&
         enc_n == 1u);
  assert(et_t2_bpe_encode(tokenizer, (const uint8_t *)"x", 1u, &tok_prompt, 1u,
                          &enc_n) == ET_T2_BPE_OK &&
         enc_n == 1u);
  assert(tok_ab == 256u && tok_de == 257u && tok_prompt == (uint32_t)'x');

  /* Pack T2 vocabulary bytes + offset/length tables for AOT bridge creation. */
  uint8_t vocab_bytes[VOCAB * ET_T2_BPE_MAX_TOKEN_BYTES];
  uint32_t token_offsets[VOCAB];
  uint32_t token_lens[VOCAB];
  const uint8_t *raw_token_ptrs[VOCAB];
  size_t raw_token_lens[VOCAB];
  size_t vocab_cursor = 0u;
  for (uint32_t t = 0u; t < VOCAB; ++t) {
    size_t len = 0u;
    assert(et_t2_bpe_token_bytes(tokenizer, t, vocab_bytes + vocab_cursor,
                                 sizeof(vocab_bytes) - vocab_cursor,
                                 &len) == ET_T2_BPE_OK);
    token_offsets[t] = (uint32_t)vocab_cursor;
    token_lens[t] = (uint32_t)len;
    raw_token_ptrs[t] = (len > 0u) ? (vocab_bytes + vocab_cursor) : NULL;
    raw_token_lens[t] = len;
    vocab_cursor += len;
  }

  /* 2. Build DFA indexes via BOTH literal_choices AND ETCD1000 artifact. */
  const uint8_t choices_bytes[] = {'a', 'b', 'a', 'c', 'a', 'd', 'e'};
  const uint32_t choice_offsets[3] = {0u, 2u, 4u};
  const uint32_t choice_lens[3] = {2u, 2u, 3u};

  et_cb_aot_index *idx_literal = NULL;
  assert(et_cb_aot_index_create_literal_choices(
             &idx_literal, choices_bytes, (int64_t)sizeof(choices_bytes),
             choice_offsets, choice_lens, 3, vocab_bytes, (int64_t)vocab_cursor,
             token_offsets, token_lens, VOCAB, (int64_t)tinfo.eos_id) ==
         ET_CD_OK);
  assert(idx_literal != NULL);

  const uint8_t *raw_choices[3] = {choices_bytes, choices_bytes + 2u,
                                   choices_bytes + 4u};
  const size_t raw_clens[3] = {2u, 2u, 3u};
  et_cd_dfa *dfa = NULL;
  assert(et_cd_dfa_compile_literal_choices(raw_choices, raw_clens, 3u, &dfa) ==
         ET_CD_OK);

  size_t artifact_need = 0u;
  assert(et_cd_dfa_artifact_size(dfa, &artifact_need) == ET_CD_OK);
  uint8_t *artifact = (uint8_t *)malloc(artifact_need);
  assert(artifact != NULL);
  size_t artifact_written = 0u;
  assert(et_cd_dfa_serialize(dfa, artifact, artifact_need, &artifact_written) ==
         ET_CD_OK);
  assert(artifact_written == artifact_need);
  assert(memcmp(artifact, ET_CD_ARTIFACT_MAGIC, ET_CD_ARTIFACT_MAGIC_BYTES) ==
         0);

  et_cb_aot_index *idx_artifact = NULL;
  assert(et_cb_aot_index_create_from_artifact(
             &idx_artifact, artifact, (int64_t)artifact_written, vocab_bytes,
             (int64_t)vocab_cursor, token_offsets, token_lens, VOCAB,
             (int64_t)tinfo.eos_id) == ET_CD_OK);
  assert(idx_artifact != NULL);

  assert(et_cb_aot_index_vocab_size(idx_literal) ==
         et_cb_aot_index_vocab_size(idx_artifact));
  assert(et_cb_aot_index_eos_token_id(idx_literal) ==
         et_cb_aot_index_eos_token_id(idx_artifact));
  assert(et_cb_aot_index_num_states(idx_literal) ==
         et_cb_aot_index_num_states(idx_artifact));
  assert(et_cb_aot_index_live_states(idx_literal) ==
         et_cb_aot_index_live_states(idx_artifact));
  assert(et_cb_aot_index_start_state(idx_literal) ==
         et_cb_aot_index_start_state(idx_artifact));

  /* Negative: tampered payload, tampered SHA-256 trailer, truncated ETCD1000. */
  et_cb_aot_index *const sentinel = (et_cb_aot_index *)(uintptr_t)0xBEEFu;
  et_cb_aot_index *bad_out = sentinel;
  artifact[ET_CD_ARTIFACT_HEADER_BYTES] ^= 0x01u;
  assert(et_cb_aot_index_create_from_artifact(
             &bad_out, artifact, (int64_t)artifact_written, vocab_bytes,
             (int64_t)vocab_cursor, token_offsets, token_lens, VOCAB,
             (int64_t)tinfo.eos_id) == ET_CD_ERR_CHECKSUM);
  assert(bad_out == sentinel);
  artifact[ET_CD_ARTIFACT_HEADER_BYTES] ^= 0x01u;

  artifact[artifact_written - 1u] ^= 0x80u;
  assert(et_cb_aot_index_create_from_artifact(
             &bad_out, artifact, (int64_t)artifact_written, vocab_bytes,
             (int64_t)vocab_cursor, token_offsets, token_lens, VOCAB,
             (int64_t)tinfo.eos_id) == ET_CD_ERR_CHECKSUM);
  assert(bad_out == sentinel);
  artifact[artifact_written - 1u] ^= 0x80u;

  assert(et_cb_aot_index_create_from_artifact(
             &bad_out, artifact, 12, vocab_bytes, (int64_t)vocab_cursor,
             token_offsets, token_lens, VOCAB,
             (int64_t)tinfo.eos_id) == ET_CD_ERR_TRUNCATED);
  assert(bad_out == sentinel);
  free(artifact);

  et_cd_vocab_index *raw_idx = NULL;
  assert(et_cd_vocab_index_build(dfa, raw_token_ptrs, raw_token_lens, VOCAB,
                                 tinfo.eos_id, &raw_idx) == ET_CD_OK);

  /* 3. Initialize live 2-layer GQA AC4/MOD5 CPU-f32 model and verify batch
   *    independence + raw dominance of forbidden 'x' and premature EOS. */
  cpu_live_model model;
  model_init(&model, tinfo.eos_id, tok_de);

  const prefix_row step1_rows[ROWS] = {{{tok_prompt}, 1u}};
  float first_logits[ROWS * VOCAB];
  model_forward_logits(&model, step1_rows, 1u, first_logits);
  for (uint32_t t = 0u; t < VOCAB; ++t) {
    assert(t == tok_prompt || first_logits[tok_prompt] > first_logits[t]);
    assert(t == tok_prompt || t == tinfo.eos_id ||
           first_logits[tinfo.eos_id] > first_logits[t]);
    const uint32_t exp_allowed = (t == (uint32_t)'a' || t == tok_ab) ? 1u : 0u;
    assert(et_cd_vocab_index_is_token_allowed(
               raw_idx, (uint16_t)et_cb_aot_index_start_state(idx_literal),
               t) == exp_allowed);
  }

  const prefix_row step2_ab_a[ROWS] = {{{tok_prompt, tok_ab}, 2u},
                                       {{tok_prompt, (uint32_t)'a'}, 2u}};
  const prefix_row step2_a_ab[ROWS] = {step2_ab_a[1], step2_ab_a[0]};
  float logits_ab_a[ROWS * VOCAB];
  float logits_a_ab[ROWS * VOCAB];
  model_forward_logits(&model, step2_ab_a, ROWS, logits_ab_a);
  model_forward_logits(&model, step2_a_ab, ROWS, logits_a_ab);
  assert(memcmp(logits_ab_a, logits_ab_a + VOCAB, VOCAB * sizeof(float)) != 0);
  assert(memcmp(logits_ab_a, logits_a_ab + VOCAB, VOCAB * sizeof(float)) == 0);
  assert(memcmp(logits_ab_a + VOCAB, logits_a_ab, VOCAB * sizeof(float)) == 0);

  /* 4. Independent binary64 reference oracle over the exact live model logits. */
  const uint32_t s1_allowed[2] = {(uint32_t)'a', tok_ab};
  double s1_lps[2];
  ref_allowed_log_softmax(first_logits, s1_allowed, 2u, s1_lps);
  const double lp_a = s1_lps[0];
  const double lp_ab = s1_lps[1];
  assert(lp_a != lp_ab);

  /* Row for [prompt, 'a']: allowed tokens in ascending ID order are 'b','c','d',tok_de. */
  const float *row_after_a = logits_ab_a + VOCAB;
  const uint32_t s2_allowed[4] = {(uint32_t)'b', (uint32_t)'c', (uint32_t)'d',
                                  tok_de};
  double s2_lps[4];
  ref_allowed_log_softmax(row_after_a, s2_allowed, 4u, s2_lps);
  /* Verify 'd' is strictly below all three accepting continuations {'b','c',tok_de}. */
  assert(s2_lps[2] < s2_lps[0] && s2_lps[2] < s2_lps[1] &&
         s2_lps[2] < s2_lps[3]);

  /* Enumerate all 3 completions that reach EOS within max_new_tokens=3:
   *   - merged: [prompt, tok_ab, EOS]        (gen_len=2, decoded="ab")
   *   - top2 from 'a' among {'b','c',tok_de} (gen_len=3, decoded in {"ab","ac","ade"})
   * Because each accepting state allows ONLY EOS, the final EOS step adds
   * exact log_prob = 0.0 (log(exp(0)) = 0.0). */
  typedef struct {
    uint32_t gen_len;
    uint32_t tok1;
    uint32_t tok2;
    double sum_lp;
    const char *text;
  } ref_hyp;

  /* Pick the top 2 non-EOS continuations from 'a' (these become the 2 active beams
   * after step 2, while [prompt, tok_ab, EOS] enters finished_pool on step 2). */
  const uint32_t a_cont_toks[3] = {(uint32_t)'b', (uint32_t)'c', tok_de};
  const double a_cont_lps[3] = {s2_lps[0], s2_lps[1], s2_lps[3]};
  const char *a_cont_texts[3] = {"ab", "ac", "ade"};
  size_t ord[3] = {0u, 1u, 2u};
  for (size_t i = 0u; i < 3u; ++i) {
    for (size_t j = i + 1u; j < 3u; ++j) {
      if (a_cont_lps[ord[j]] > a_cont_lps[ord[i]]) {
        const size_t tmp = ord[i];
        ord[i] = ord[j];
        ord[j] = tmp;
      }
    }
  }
  assert(a_cont_lps[ord[0]] > a_cont_lps[ord[1]] &&
         a_cont_lps[ord[1]] > a_cont_lps[ord[2]]);
  /* Ensure step-2 active continuations from 'a' span BOTH a multi-byte BPE
   * merge (tok_de) AND a single-byte split token ('b' or 'c'). */
  assert((a_cont_toks[ord[0]] == tok_de && a_cont_toks[ord[1]] < 256u) ||
         (a_cont_toks[ord[1]] == tok_de && a_cont_toks[ord[0]] < 256u));

  const double expected_s1_hi = (lp_ab > lp_a) ? lp_ab : lp_a;
  const double expected_s1_lo = (lp_ab > lp_a) ? lp_a : lp_ab;
  const double expected_s2_hi = lp_a + a_cont_lps[ord[0]];
  const double expected_s2_lo = lp_a + a_cont_lps[ord[1]];

  const ref_hyp all_fin[3] = {
      {2u, tok_ab, tinfo.eos_id, lp_ab + 0.0, "ab"},
      {3u, (uint32_t)'a', a_cont_toks[ord[0]], expected_s2_hi + 0.0,
       a_cont_texts[ord[0]]},
      {3u, (uint32_t)'a', a_cont_toks[ord[1]], expected_s2_lo + 0.0,
       a_cont_texts[ord[1]]}};

  /* 5. Run live generation for BOTH length_penalty=0.0 AND length_penalty=1.0
   *    and verify bit-exact IEEE-754 binary64 parity at every step + finalize. */
  const double lps_to_test[2] = {0.0, 1.0};
  generation_out saved_gen;
  memset(&saved_gen, 0, sizeof(saved_gen));

  for (size_t lp_case = 0u; lp_case < 2u; ++lp_case) {
    const double lp_alpha = lps_to_test[lp_case];
    generation_out gen;
    int64_t step_bits[CONTEXT][ROWS];
    int64_t fin_count = -1;
    memset(step_bits, 0, sizeof(step_bits));

    assert(run_live_bridge_generation(&model, idx_literal, idx_artifact,
                                      raw_idx, tok_prompt, tinfo.eos_id,
                                      CONTEXT, 0u, lp_alpha, INJECT_NONE, false,
                                      &gen, step_bits, &fin_count) ==
           ET_BEAM_OK);
    assert(fin_count == 3);
    assert(gen.count == ROWS);

    /* Bit-exact per-step active beam log_prob parity against independent oracle. */
    assert(step_bits[0][0] == et_cb_aot_f64_bits(expected_s1_hi));
    assert(step_bits[0][1] == et_cb_aot_f64_bits(expected_s1_lo));
    assert(step_bits[1][0] == et_cb_aot_f64_bits(expected_s2_hi));
    assert(step_bits[1][1] == et_cb_aot_f64_bits(expected_s2_lo));

    /* Rank the 3 independent completions by Wu score and verify top-2 bit parity. */
    double ref_scores[3];
    size_t rank_ord[3] = {0u, 1u, 2u};
    for (size_t i = 0u; i < 3u; ++i)
      ref_scores[i] = ref_wu_score(all_fin[i].sum_lp, all_fin[i].gen_len, lp_alpha);
    for (size_t i = 0u; i < 3u; ++i) {
      for (size_t j = i + 1u; j < 3u; ++j) {
        if (ref_scores[rank_ord[j]] > ref_scores[rank_ord[i]]) {
          const size_t tmp = rank_ord[i];
          rank_ord[i] = rank_ord[j];
          rank_ord[j] = tmp;
        }
      }
    }
    assert(ref_scores[rank_ord[0]] != ref_scores[rank_ord[1]]);
    assert(ref_scores[rank_ord[1]] != ref_scores[rank_ord[2]]);

    for (size_t r = 0u; r < ROWS; ++r) {
      const ref_hyp *exp = &all_fin[rank_ord[r]];
      const et_beam_hypothesis_v1 *got = &gen.hypotheses[r];
      assert(got->generated_len == exp->gen_len);
      assert(got->tokens[1] == exp->tok1);
      assert(got->tokens[2] == exp->tok2);
      assert(et_cb_aot_f64_bits(got->sum_log_prob) ==
             et_cb_aot_f64_bits(exp->sum_lp));
      assert(et_cb_aot_f64_bits(got->score) ==
             et_cb_aot_f64_bits(ref_scores[rank_ord[r]]));
      verify_decoded_and_accepted(tokenizer, dfa, got, tok_prompt, tinfo.eos_id,
                                  exp->text);
    }

    printf("LIVE_BRIDGE alpha=%.1f fin=%" PRId64 " s1=(%" PRId64 ",%" PRId64
           ") s2=(%" PRId64 ",%" PRId64 ") h0=%s(sum=%" PRId64 ",score=%" PRId64
           ") h1=%s(sum=%" PRId64 ",score=%" PRId64 ")\n",
           lp_alpha, fin_count, step_bits[0][0], step_bits[0][1],
           step_bits[1][0], step_bits[1][1], all_fin[rank_ord[0]].text,
           et_cb_aot_f64_bits(gen.hypotheses[0].sum_log_prob),
           et_cb_aot_f64_bits(gen.hypotheses[0].score),
           all_fin[rank_ord[1]].text,
           et_cb_aot_f64_bits(gen.hypotheses[1].sum_log_prob),
           et_cb_aot_f64_bits(gen.hypotheses[1].score));

    if (lp_case == 1u)
      saved_gen = gen;
  }

  /* 6. Rollback-safe negative tests + clean state preservation + retry! */
  const fault_mode all_faults[6] = {
      INJECT_FORBIDDEN_NAN,     INJECT_FORBIDDEN_POS_INF,
      INJECT_FORBIDDEN_NEG_INF, INJECT_ALLOWED_NAN,
      INJECT_ALLOWED_POS_INF,   INJECT_ALLOWED_NEG_INF};

  for (size_t f = 0u; f < 6u; ++f) {
    /* 6a. Hard fail: must return ET_BEAM_ERR_NONFINITE and leave output untouched. */
    generation_out preserved = saved_gen;
    assert(run_live_bridge_generation(&model, idx_literal, idx_artifact,
                                      raw_idx, tok_prompt, tinfo.eos_id,
                                      CONTEXT, 0u, 1.0, all_faults[f], false,
                                      &preserved, NULL, NULL) ==
           ET_BEAM_ERR_NONFINITE);
    assert(et_cb_aot_bytes_equal(&preserved, &saved_gen,
                                 (int64_t)sizeof(saved_gen)) == 1);

    /* 6b. Aliasing + geometry + non-finite fault + clean retry on the SAME
     *     preserved beam state: must complete with bit-exact parity! */
    generation_out retried;
    int64_t retry_fin = -1;
    memset(&retried, 0, sizeof(retried));
    assert(run_live_bridge_generation(&model, idx_literal, idx_artifact,
                                      raw_idx, tok_prompt, tinfo.eos_id,
                                      CONTEXT, 0u, 1.0, all_faults[f], true,
                                      &retried, NULL, &retry_fin) ==
           ET_BEAM_OK);
    assert(retry_fin == 3);
    assert(et_cb_aot_bytes_equal(&retried, &saved_gen,
                                 (int64_t)sizeof(saved_gen)) == 1);
  }

  /* 7. EOS suppression rejection (min_new_tokens=2 empties EOS-only merged row). */
  {
    generation_out preserved = saved_gen;
    assert(run_live_bridge_generation(&model, idx_literal, idx_artifact,
                                      raw_idx, tok_prompt, tinfo.eos_id,
                                      CONTEXT, 2u, 1.0, INJECT_NONE, false,
                                      &preserved, NULL, NULL) ==
           ET_BEAM_ERR_NO_VALID_TOKENS);
    assert(et_cb_aot_bytes_equal(&preserved, &saved_gen,
                                 (int64_t)sizeof(saved_gen)) == 1);
  }

  /* 8. Exhausted beam budget publishing no completed generation (max_new_tokens=1). */
  {
    generation_out preserved = saved_gen;
    int64_t zero_fin = -1;
    assert(run_live_bridge_generation(&model, idx_literal, idx_artifact,
                                      raw_idx, tok_prompt, tinfo.eos_id, 1u, 0u,
                                      1.0, INJECT_NONE, false, &preserved,
                                      NULL, &zero_fin) ==
           ET_BEAM_ERR_NO_VALID_TOKENS);
    assert(zero_fin == 0);
    assert(et_cb_aot_bytes_equal(&preserved, &saved_gen,
                                 (int64_t)sizeof(saved_gen)) == 1);
  }

  /* 9. Partial budget (max_new_tokens=2) publishes only the merged "ab" completion. */
  {
    generation_out partial;
    int64_t partial_fin = -1;
    memset(&partial, 0, sizeof(partial));
    assert(run_live_bridge_generation(&model, idx_literal, idx_artifact,
                                      raw_idx, tok_prompt, tinfo.eos_id, 2u, 0u,
                                      1.0, INJECT_NONE, false, &partial,
                                      NULL, &partial_fin) == ET_BEAM_OK);
    assert(partial_fin == 1);
    assert(partial.count == 1u);
    assert(partial.hypotheses[0].generated_len == 2u);
    assert(partial.hypotheses[0].tokens[1] == tok_ab);
    assert(et_cb_aot_f64_bits(partial.hypotheses[0].sum_log_prob) ==
           et_cb_aot_f64_bits(lp_ab));
    assert(et_cb_aot_f64_bits(partial.hypotheses[0].score) ==
           et_cb_aot_f64_bits(ref_wu_score(lp_ab, 2u, 1.0)));
    verify_decoded_and_accepted(tokenizer, dfa, &partial.hypotheses[0],
                                tok_prompt, tinfo.eos_id, "ab");
  }

  model_destroy(&model);
  et_cd_vocab_index_destroy(raw_idx);
  et_cd_dfa_destroy(dfa);
  et_cb_aot_index_destroy(idx_artifact);
  et_cb_aot_index_destroy(idx_literal);
  et_t2_bpe_destroy(tokenizer);

  puts("LIVE_BRIDGE_NEGATIVES PASS (forbidden+allowed NaN/+Inf/-Inf, "
       "ETCD1000 tamper/truncate, logits/index_handle aliasing, EOS "
       "suppression, budget exhaustion, rollback+retry)");
  puts("CONSTRAINED_BEAM_BRIDGE_LIVE: PASS");
  return 0;
}
