#define ET_G3C4_NATIVE_OWNER_PRIVATE 1
#define ET_G3C4_NATIVE_PINS_PRIVATE 1
#define ET_G3C4_CONTEXT_PRIVATE 1
#define ET_G3C4_ACTIVE_CALL_PRIVATE 1
#define ET_G3C4_GENERATOR_PRIVATE 1
#define ET_G3C4_PROVIDER_ROUTES_PRIVATE 1
#define ET_G3C4_FULL_PREFIX_FORWARD_PRIVATE 1
#define ET_G3C4_SAMPLER_TRANSPORT_PRIVATE 1
#define ET_G3C4_TOKEN_FRAME_PRIVATE 1
#define ET_G3C4_TOKEN_FORWARD_PRIVATE 1

#include "../../src/eshkol_transformer/m3_call_f32_integration.c"
#include "../../src/eshkol_transformer/g3c4_model_owner.c"

#include "eshkol_transformer/spec_paged_round_abi.h"

#include <float.h>
#include <math.h>
#include <stdio.h>

#define CHECK(condition)                                                        \
  do {                                                                          \
    if (!(condition)) {                                                         \
      fprintf(stderr,                                                           \
              "FAIL %s:%d: %s [G3 domain=%lld category=%lld code=%lld]\n",      \
              __FILE__, __LINE__, #condition,                                   \
              (long long)et_g3c4_private_last_error_domain_v1(),                \
              (long long)et_g3c4_private_last_error_category_v1(),              \
              (long long)et_g3c4_private_last_error_code_v1());                 \
      exit(1);                                                                  \
    }                                                                           \
  } while (0)
#define OK(call) CHECK((call) == 0)

enum {
  VOCAB = 256,
  CAPACITY = 4,
  HEADS = 2,
  WIDTH = 2,
  DEFAULT_BLOCKS = 4,
  MAX_BLOCKS = 8,
  BLOCK_SIZE = 2,
  MAX_HORIZON = 2,
  TOKEN_FLOATS = HEADS * WIDTH,
  INJECTED_ERROR = -17
};
enum { DRAFT, TARGET, MODELS };

typedef float logit_row[VOCAB];

typedef struct {
  float key[TOKEN_FLOATS];
  float value[TOKEN_FLOATS];
} token_kv;

typedef struct {
  uint32_t length;
  token_kv tokens[CAPACITY];
} cache_prefix;

typedef struct {
  et_g3c4_model_owner_internal *owner;
  et_g3c4_context_internal *control;
  et_paged_kv_pool *pool;
  uint32_t anchor;
  uint32_t branch;
  uint32_t num_blocks;
} model;

typedef struct {
  float key[MAX_HORIZON * TOKEN_FLOATS];
  float value[MAX_HORIZON * TOKEN_FLOATS];
} candidate_kv;

typedef struct {
  et_g3c4_context_internal *generators[MODELS];
  uint32_t parent_len;
  uint32_t horizon;
  uint32_t expected_tail_pos;
  uint32_t expected_tail_token;
  uint32_t active_seqs_before;
  int32_t injected_status;
  uint32_t calls;
  cache_prefix prefixes[MODELS];
  token_kv kv[MODELS];
  logit_row logits[MODELS];
} round_scratch;

static et_g3c4_model_owner_internal *new_owner(int64_t seed, char ids[14]) {
  et_g3c4_model_owner_internal *owner =
      et_g3c4_private_model_owner_create_seeded_v1(seed);
  CHECK(owner != NULL);
  for (int64_t i = 0; i < 14; ++i)
    OK(et_g3c4_private_model_owner_bind_v1(owner, i, &ids[i]));
  for (int64_t i = 0; i < 14; ++i)
    OK(et_g3c4_private_model_owner_initialize_v1(owner, i));
  OK(et_g3c4_private_model_owner_prepare_seal_v1(owner));
  OK(et_g3c4_private_model_owner_commit_seal_v1(owner));
  return owner;
}

static et_g3c4_context_internal *new_generator(
    et_g3c4_model_owner_internal *owner) {
  et_g3c4_context_internal *context = et_g3c4_private_generator_seed_v1(
      owner, 7, 0, INT64_C(0x3f800000), VOCAB, INT64_C(0x3f800000), 1, -1);
  CHECK(context != NULL);
  return context;
}

static void forward_token(et_g3c4_context_internal *context, uint32_t token,
                          logit_row output) {
  float carrier[CAPACITY * VOCAB] = {0};
  float *last = carrier + (CAPACITY - 1) * VOCAB;
  int64_t initial_rng[4], selected = -1, published = -1;
  CHECK(token < VOCAB);
  /* Use a one-hot carrier for the greedy private frame selector so G3-C4
     forwards any SPEC5-sampled token without mutating G3-C4 RNG words. */
  last[token] = 1.0f;
  memcpy(initial_rng, context->generator_rng_words, sizeof(initial_rng));
  OK(et_g3c4_private_call_acquire_v1(context, 2, 1));
  OK(et_g3c4_private_token_frame_begin_v1(context, carrier, &selected));
  CHECK(selected == (int64_t)token);
  OK(et_g3c4_private_token_forward_v1(context, selected, output));
  OK(et_g3c4_private_call_prepare_end_v1(context));
  OK(et_g3c4_private_token_frame_publish_v1(context, &published));
  CHECK(published == selected);
  OK(et_g3c4_private_call_finish_v1(context));
  CHECK(memcmp(initial_rng, context->generator_rng_words, sizeof(initial_rng)) ==
        0);
}

static cache_prefix read_a2(et_g3c4_context_internal *context) {
  et_a2_kv_cache_read_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *key = NULL, *value = NULL;
  const et_kernel_tensor_view_v1 *length = NULL, *keep = NULL;
  et_kernel_error error;
  cache_prefix prefix = {0};
  OK(et_a2_kv_cache_read_borrow_begin_v1(context->cache, &borrow, &error));
  OK(et_a2_kv_cache_read_borrow_layer_v1(borrow, 0, &key, &value, &length,
                                         &keep, &error));
  const int64_t n = *(const int64_t *)length->data;
  CHECK(n >= 0 && n <= CAPACITY);
  prefix.length = (uint32_t)n;
  for (uint32_t pos = 0; pos < CAPACITY; ++pos) {
    CHECK(((const uint8_t *)keep->data)[pos] == (pos < prefix.length));
    if (pos >= prefix.length) continue;
    for (uint32_t h = 0; h < HEADS; ++h) {
      const size_t offset = (h * CAPACITY + pos) * WIDTH;
      memcpy(&prefix.tokens[pos].key[h * WIDTH],
             (const float *)key->data + offset, WIDTH * sizeof(float));
      memcpy(&prefix.tokens[pos].value[h * WIDTH],
             (const float *)value->data + offset, WIDTH * sizeof(float));
    }
  }
  OK(et_a2_kv_cache_read_borrow_end_v1(&borrow, &error));
  return prefix;
}

static cache_prefix read_paged(const et_paged_kv_pool *pool, uint32_t seq) {
  cache_prefix prefix = {0};
  OK(et_paged_kv_seq_len(pool, seq, &prefix.length));
  CHECK(prefix.length <= CAPACITY);
  for (uint32_t pos = 0; pos < prefix.length; ++pos)
    for (uint32_t h = 0; h < HEADS; ++h)
      OK(et_paged_kv_read_token(pool, seq, pos, 0, h,
                                &prefix.tokens[pos].key[h * WIDTH],
                                &prefix.tokens[pos].value[h * WIDTH]));
  return prefix;
}

static void restore_a2(et_g3c4_context_internal *context,
                       const cache_prefix *prefix) {
  int64_t n = prefix->length;
  const uint64_t count_shape[] = {1};
  const uint64_t kv_shape[] = {1, HEADS, (uint64_t)n, WIDTH};
  float key[HEADS * CAPACITY * WIDTH], value[HEADS * CAPACITY * WIDTH];
  et_a2_kv_cache_transaction *transaction = NULL;
  et_kernel_error error;
  CHECK(n > 0 && n < CAPACITY);
  for (size_t h = 0; h < HEADS; ++h)
    for (size_t pos = 0; pos < (size_t)n; ++pos) {
      const size_t offset = (h * (size_t)n + pos) * WIDTH;
      memcpy(key + offset, &prefix->tokens[pos].key[h * WIDTH],
             WIDTH * sizeof(float));
      memcpy(value + offset, &prefix->tokens[pos].value[h * WIDTH],
             WIDTH * sizeof(float));
    }
  const size_t bytes = HEADS * (size_t)n * WIDTH * sizeof(float);
  et_kernel_tensor_view_v1 counts =
      et_g3c4_view(&n, sizeof(n), "i64", 1, count_shape);
  et_kernel_tensor_view_v1 keys =
      et_g3c4_view(key, bytes, "f32", 4, kv_shape);
  et_kernel_tensor_view_v1 values =
      et_g3c4_view(value, bytes, "f32", 4, kv_shape);
  OK(et_a2_kv_cache_transaction_begin_v1(context->cache, (uint64_t)n, &counts,
                                         &transaction, &error));
  OK(et_a2_kv_cache_transaction_stage_layer_v1(transaction, 0, &keys, &values,
                                               &error));
  OK(et_a2_kv_cache_transaction_commit_v1(&transaction, &error));
}

static void check_prefix(const cache_prefix *actual,
                         const cache_prefix *expected) {
  CHECK(actual->length == expected->length);
  for (uint32_t pos = 0; pos < actual->length; ++pos) {
    CHECK(memcmp(actual->tokens[pos].key, expected->tokens[pos].key,
                 sizeof(actual->tokens[pos].key)) == 0);
    CHECK(memcmp(actual->tokens[pos].value, expected->tokens[pos].value,
                 sizeof(actual->tokens[pos].value)) == 0);
  }
}

static void check_pool_refs(const et_paged_kv_pool *pool, const uint32_t *ids,
                            uint32_t count) {
  et_paged_kv_stats stats;
  uint32_t refs[MAX_BLOCKS] = {0};
  uint32_t used = 0, shared = 0;
  OK(et_paged_kv_stats_get(pool, &stats));
  CHECK(stats.active_seqs == count);
  CHECK(stats.total_blocks <= MAX_BLOCKS);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t table[MAX_BLOCKS], blocks = 0;
    OK(et_paged_kv_seq_block_table(pool, ids[i], table, MAX_BLOCKS, &blocks));
    for (uint32_t j = 0; j < blocks; ++j) {
      CHECK(table[j] < stats.total_blocks);
      ++refs[table[j]];
    }
  }
  for (uint32_t b = 0; b < stats.total_blocks; ++b) {
    uint32_t actual = 0;
    OK(et_paged_kv_block_refcount(pool, b, &actual));
    CHECK(actual == refs[b]);
    used += actual != 0u;
    shared += actual > 1u;
  }
  CHECK(stats.used_blocks == used &&
        stats.free_blocks == stats.total_blocks - used);
  CHECK(stats.shared_blocks == shared);
}

static token_kv forward_from_prefix(et_g3c4_context_internal *context,
                                    const cache_prefix *prefix, uint32_t token,
                                    logit_row output) {
  restore_a2(context, prefix);
  forward_token(context, token, output);
  cache_prefix committed = read_a2(context);
  CHECK(committed.length == prefix->length + 1);
  committed.length = prefix->length;
  check_prefix(&committed, prefix);
  return committed.tokens[prefix->length];
}

static int32_t recompute_stochastic(void *opaque, uint32_t token,
                                    uint32_t position,
                                    et_spec_paged_round_prefix_v1 draft,
                                    et_spec_paged_round_prefix_v1 target,
                                    et_spec_paged_kv_span_v1 *out_draft,
                                    et_spec_paged_kv_span_v1 *out_target) {
  round_scratch *scratch = opaque;
  const et_spec_paged_round_prefix_v1 views[MODELS] = {draft, target};
  et_spec_paged_kv_span_v1 *const out[MODELS] = {out_draft, out_target};
  CHECK(position >= scratch->parent_len &&
        position <= scratch->parent_len + scratch->horizon &&
        position < CAPACITY);
  CHECK(position == scratch->expected_tail_pos);
  CHECK(token == scratch->expected_tail_token);
  ++scratch->calls;
  for (size_t i = 0; i < MODELS; ++i) {
    const et_spec_paged_round_prefix_v1 view = views[i];
    scratch->prefixes[i] = read_paged(view.pool, view.seq_id);
    CHECK(scratch->prefixes[i].length == position);

    et_paged_kv_stats stats;
    OK(et_paged_kv_stats_get(view.pool, &stats));
    CHECK(stats.active_seqs == scratch->active_seqs_before + 1u);
    if (scratch->active_seqs_before == 1u && scratch->parent_len == 1u) {
      CHECK(stats.shared_blocks == 0u &&
            stats.used_blocks ==
                1u + (position + BLOCK_SIZE - 1u) / BLOCK_SIZE);
    }

    token_kv *kv = &scratch->kv[i];
    *kv = forward_from_prefix(scratch->generators[i], &scratch->prefixes[i],
                              token, scratch->logits[i]);
    *out[i] = (et_spec_paged_kv_span_v1){kv->key, kv->value, TOKEN_FLOATS};
  }
  return scratch->injected_status;
}

static et_spec_paged_round_status_v1 run_stochastic_round(
    const model models[MODELS],
    const et_spec_paged_round_stochastic_request_v1 *request,
    et_spec_paged_round_result_v1 *result) {
  round_scratch *scratch = request->context;
  for (size_t i = 0; i < MODELS; ++i)
    scratch->generators[i] = new_generator(models[i].owner);

  const et_g3c4_transport_header_internal *const registry_head =
      et_g3c4_transport_registry;
  const et_spec_paged_round_status_v1 status =
      et_spec_paged_round_stochastic_v1(request, result);
  CHECK(et_g3c4_transport_registry == registry_head);

  for (size_t i = 0; i < MODELS; ++i) {
    OK(et_g3c4_private_generator_close_v1(scratch->generators[i]));
    scratch->generators[i] = NULL;
  }
  return status;
}

static void continue_paged(const model *m, uint32_t token, logit_row output) {
  const cache_prefix prefix = read_paged(m->pool, m->branch);
  et_g3c4_context_internal *context = new_generator(m->owner);
  const token_kv kv = forward_from_prefix(context, &prefix, token, output);
  OK(et_g3c4_private_generator_close_v1(context));
  OK(et_paged_kv_append_token(m->pool, m->branch, kv.key, kv.value));
}

static void start_model_cfg(model *m, et_g3c4_model_owner_internal *owner,
                            uint32_t prompt, uint32_t num_blocks,
                            uint32_t max_seqs, logit_row logits) {
  const et_paged_kv_config cfg = {
      .num_blocks = num_blocks,
      .block_size = BLOCK_SIZE,
      .num_layers = 1,
      .num_kv_heads = HEADS,
      .head_dim = WIDTH,
      .max_seqs = max_seqs,
      .max_blocks_per_seq = 2,
  };
  m->owner = owner;
  m->num_blocks = num_blocks;
  m->control = new_generator(owner);
  forward_token(m->control, prompt, logits);
  const cache_prefix prefix = read_a2(m->control);
  CHECK(prefix.length == 1);
  OK(et_paged_kv_create(&cfg, NULL, 0, &m->pool));
  OK(et_paged_kv_seq_alloc(m->pool, &m->anchor));
  OK(et_paged_kv_append_token(m->pool, m->anchor, prefix.tokens[0].key,
                              prefix.tokens[0].value));
  m->branch = UINT32_MAX;
}

static void check_full_prefix_dense(et_g3c4_model_owner_internal *owner,
                                    const uint32_t *tokens,
                                    uint32_t committed_len,
                                    const logit_row expected_rows[CAPACITY]) {
  int64_t ids[CAPACITY] = {0};
  float batch[CAPACITY * VOCAB];
  CHECK(committed_len > 0 && committed_len <= CAPACITY);
  for (uint32_t i = 0; i < committed_len; ++i) ids[i] = tokens[i];
  et_g3c4_context_internal *reference = new_generator(owner);
  OK(et_g3c4_private_call_acquire_v1(reference, 0, 0));
  OK(et_g3c4_private_full_prefix_forward_v1(reference, ids, batch));
  OK(et_g3c4_private_call_finish_v1(reference));
  /* Causal attention guarantees the first committed_len rows match bit-for-bit
     even when EOS halts before CAPACITY. */
  for (uint32_t i = 0; i < committed_len; ++i)
    CHECK(memcmp(batch + i * VOCAB, expected_rows[i], sizeof(logit_row)) == 0);
  OK(et_g3c4_private_generator_close_v1(reference));
}

/* Produce real live G3-C4 draft proposals (via et_spec_sample_token_v1),
   candidate K/V spans, draft_logits [horizon, V], and target_logits
   [horizon + 1, V] starting from the given parent sequences and their
   preceding live logits. */
static void produce_live_candidates(
    const model models[MODELS], const uint32_t parents[MODELS],
    const logit_row draft_row0, const logit_row target_row0, uint32_t horizon,
    const et_spec_sampling_params_v1 *proposal_sampling,
    et_spec_rng_state_v1 *draft_rng, uint32_t proposals[MAX_HORIZON],
    float draft_logits[MAX_HORIZON * VOCAB],
    float target_logits[(MAX_HORIZON + 1) * VOCAB],
    candidate_kv candidates[MODELS]) {
  et_g3c4_context_internal *producers[MODELS];
  uint32_t parent_len = 0;
  OK(et_paged_kv_seq_len(models[DRAFT].pool, parents[DRAFT], &parent_len));
  CHECK(parent_len > 0 && parent_len + horizon < CAPACITY);

  memcpy(draft_logits, draft_row0, sizeof(logit_row));
  memcpy(target_logits, target_row0, sizeof(logit_row));

  for (size_t i = 0; i < MODELS; ++i) {
    producers[i] = new_generator(models[i].owner);
    const cache_prefix prefix = read_paged(models[i].pool, parents[i]);
    CHECK(prefix.length == parent_len);
    restore_a2(producers[i], &prefix);
  }

  et_spec_rng_state_v1 rng = *draft_rng;
  for (uint32_t j = 0; j < horizon; ++j) {
    et_spec_rng_state_v1 next_rng = {0};
    OK(et_spec_sample_token_v1(draft_logits + j * VOCAB, VOCAB,
                               proposal_sampling, &rng, &proposals[j],
                               &next_rng));
    rng = next_rng;
    logit_row next_draft = {0};
    forward_token(producers[DRAFT], proposals[j], next_draft);
    if (j + 1u < horizon)
      memcpy(draft_logits + (j + 1u) * VOCAB, next_draft, sizeof(logit_row));
    forward_token(producers[TARGET], proposals[j],
                  target_logits + (j + 1u) * VOCAB);
  }
  *draft_rng = rng;

  for (size_t i = 0; i < MODELS; ++i) {
    const cache_prefix prefix = read_a2(producers[i]);
    CHECK(prefix.length == parent_len + horizon);
    for (uint32_t j = 0; j < horizon; ++j) {
      const token_kv *kv = &prefix.tokens[parent_len + j];
      memcpy(candidates[i].key + j * TOKEN_FLOATS, kv->key, sizeof(kv->key));
      memcpy(candidates[i].value + j * TOKEN_FLOATS, kv->value,
             sizeof(kv->value));
    }
    OK(et_g3c4_private_generator_close_v1(producers[i]));
  }
}

typedef struct {
  const char *label;
  et_g3c4_model_owner_internal *target_owner;
  et_g3c4_model_owner_internal *draft_owner;
  uint32_t prompt;
  uint32_t horizon;
  et_spec_sampling_params_v1 sampling;
  et_spec_rng_state_v1 draft_rng;
  et_spec_rng_state_v1 verify_rng;
  int omit_recompute;
  int run_continuation;
} live_round_case;

static et_spec_verify_result_v1 execute_single_round_case(
    const live_round_case *cfg) {
  model models[MODELS];
  logit_row draft_row0, target_row0;
  logit_row target_control_rows[CAPACITY], draft_control_rows[CAPACITY];
  uint32_t proposals[MAX_HORIZON] = {0};
  float draft_logits[MAX_HORIZON * VOCAB] = {0};
  float target_logits[(MAX_HORIZON + 1) * VOCAB] = {0};
  candidate_kv candidates[MODELS];
  uint32_t committed[CAPACITY] = {cfg->prompt, 0, 0, 0};

  start_model_cfg(&models[DRAFT], cfg->draft_owner, cfg->prompt, DEFAULT_BLOCKS,
                  2, draft_row0);
  start_model_cfg(&models[TARGET], cfg->target_owner, cfg->prompt,
                  DEFAULT_BLOCKS, 2, target_row0);
  memcpy(draft_control_rows[0], draft_row0, sizeof(logit_row));
  memcpy(target_control_rows[0], target_row0, sizeof(logit_row));

  const uint32_t parents[MODELS] = {models[DRAFT].anchor,
                                    models[TARGET].anchor};
  et_spec_sampling_params_v1 prop_sampling = cfg->sampling;
  prop_sampling.eos_token_id = ET_SPEC_NO_EOS;
  et_spec_rng_state_v1 draft_rng = cfg->draft_rng;
  produce_live_candidates(models, parents, draft_row0, target_row0,
                          cfg->horizon, &prop_sampling, &draft_rng, proposals,
                          draft_logits, target_logits, candidates);

  /* Standalone SPEC5 reference verification on exact live logits. */
  uint32_t ref_tokens[ET_SPEC_MAX_HORIZON + 1u] = {0};
  et_spec_verify_result_v1 ref_verify = {0};
  OK(et_spec_verify_sample_v1(proposals, draft_logits, target_logits,
                              cfg->horizon, VOCAB, &cfg->sampling,
                              &cfg->verify_rng, ref_tokens,
                              ET_SPEC_MAX_HORIZON + 1u, &ref_verify));

  round_scratch scratch = {
      .parent_len = 1u,
      .horizon = cfg->horizon,
      .expected_tail_pos = 1u + ref_verify.accepted_count,
      .expected_tail_token =
          (ref_verify.emitted_count > ref_verify.accepted_count)
              ? ref_tokens[ref_verify.accepted_count]
              : 0u,
      .active_seqs_before = 1u,
  };
  const et_spec_paged_round_stochastic_request_v1 request = {
      .draft = {models[DRAFT].pool,
                models[DRAFT].anchor,
                {candidates[DRAFT].key, candidates[DRAFT].value,
                 cfg->horizon * TOKEN_FLOATS}},
      .target = {models[TARGET].pool,
                 models[TARGET].anchor,
                 {candidates[TARGET].key, candidates[TARGET].value,
                  cfg->horizon * TOKEN_FLOATS}},
      .draft_tokens = proposals,
      .draft_logits = draft_logits,
      .draft_logit_count = (size_t)cfg->horizon * VOCAB,
      .target_logits = target_logits,
      .target_logit_count = ((size_t)cfg->horizon + 1u) * VOCAB,
      .horizon = cfg->horizon,
      .vocab_size = VOCAB,
      .sampling = cfg->sampling,
      .rng = cfg->verify_rng,
      .recompute = cfg->omit_recompute ? NULL : recompute_stochastic,
      .context = &scratch,
  };

  et_spec_paged_round_result_v1 result;
  memset(&result, 0x5A, sizeof(result));
  const et_spec_rng_state_v1 caller_rng_before = request.rng;
  const et_spec_paged_round_status_v1 status =
      run_stochastic_round(models, &request, &result);
  CHECK(status.kind == ET_SPEC_PAGED_ROUND_OK && status.code == 0);
  CHECK(memcmp(&request.rng, &caller_rng_before, sizeof(caller_rng_before)) ==
        0);
  CHECK(memcmp(&result.verification, &ref_verify, sizeof(ref_verify)) == 0);
  CHECK(memcmp(result.tokens, ref_tokens,
               ref_verify.emitted_count * sizeof(uint32_t)) == 0);
  for (uint32_t k = ref_verify.emitted_count; k <= ET_SPEC_MAX_HORIZON; ++k)
    CHECK(result.tokens[k] == 0u);
  const uint32_t needs_tail =
      (ref_verify.emitted_count > ref_verify.accepted_count) ? 1u : 0u;
  CHECK(scratch.calls == needs_tail);

  models[DRAFT].branch = result.draft_seq_id;
  models[TARGET].branch = result.target_seq_id;

  /* Advance uninterrupted A2 controls through the emitted tokens and check
     callback prefix + post-round K/V & logits bit-for-bit. */
  uint32_t committed_len = 1u;
  for (uint32_t i = 0; i < ref_verify.emitted_count; ++i) {
    const uint32_t tok = result.tokens[i];
    if (i < ref_verify.accepted_count) CHECK(tok == proposals[i]);
    if (needs_tail && i == ref_verify.accepted_count) {
      for (size_t m = 0; m < MODELS; ++m) {
        const cache_prefix ctrl_prefix = read_a2(models[m].control);
        check_prefix(&scratch.prefixes[m], &ctrl_prefix);
      }
      CHECK(memcmp(target_logits + i * VOCAB, target_control_rows[i],
                   sizeof(logit_row)) == 0);
      if (i < cfg->horizon)
        CHECK(memcmp(draft_logits + i * VOCAB, draft_control_rows[i],
                     sizeof(logit_row)) == 0);
    }
    committed[committed_len] = tok;
    forward_token(models[TARGET].control, tok,
                  target_control_rows[committed_len]);
    forward_token(models[DRAFT].control, tok,
                  draft_control_rows[committed_len]);
    ++committed_len;
  }

  for (size_t m = 0; m < MODELS; ++m) {
    const cache_prefix paged = read_paged(models[m].pool, models[m].branch);
    const cache_prefix uninterrupted = read_a2(models[m].control);
    check_prefix(&paged, &uninterrupted);
    if (needs_tail) {
      const logit_row *expected_row = (m == TARGET)
                                          ? &target_control_rows[committed_len - 1u]
                                          : &draft_control_rows[committed_len - 1u];
      CHECK(memcmp(scratch.logits[m], *expected_row, sizeof(logit_row)) == 0);
    }
  }

  /* Optional live stochastic continuation chained from next_rng until CAPACITY. */
  uint32_t cont_steps = 0u;
  if (cfg->run_continuation && !ref_verify.eos_hit && needs_tail) {
    et_spec_rng_state_v1 cont_rng = result.verification.next_rng;
    while (committed_len < CAPACITY) {
      uint32_t next_tok = 0u;
      et_spec_rng_state_v1 next_rng = {0};
      OK(et_spec_sample_token_v1(scratch.logits[TARGET], VOCAB, &cfg->sampling,
                                 &cont_rng, &next_tok, &next_rng));
      cont_rng = next_rng;
      continue_paged(&models[TARGET], next_tok, scratch.logits[TARGET]);
      continue_paged(&models[DRAFT], next_tok, scratch.logits[DRAFT]);
      committed[committed_len] = next_tok;
      forward_token(models[TARGET].control, next_tok,
                    target_control_rows[committed_len]);
      forward_token(models[DRAFT].control, next_tok,
                    draft_control_rows[committed_len]);
      ++committed_len;
      ++cont_steps;
      for (size_t m = 0; m < MODELS; ++m) {
        const cache_prefix paged = read_paged(models[m].pool, models[m].branch);
        const cache_prefix uninterrupted = read_a2(models[m].control);
        check_prefix(&paged, &uninterrupted);
        const logit_row *expected_row =
            (m == TARGET) ? &target_control_rows[committed_len - 1u]
                          : &draft_control_rows[committed_len - 1u];
        CHECK(memcmp(scratch.logits[m], *expected_row, sizeof(logit_row)) == 0);
      }
      if (next_tok == cfg->sampling.eos_token_id) break;
    }
  }

  /* Dense full-prefix G3-C4 forward parity for BOTH target and draft. */
  for (size_t m = 0; m < MODELS; ++m) {
    const cache_prefix committed_kv =
        read_paged(models[m].pool, models[m].branch);
    CHECK(committed_kv.length == committed_len);
    check_full_prefix_dense(
        models[m].owner, committed, committed_len,
        (m == TARGET) ? target_control_rows : draft_control_rows);
  }

  /* Verify prompt anchor retained untouched K/V, exact refcounts, and cleanup. */
  for (size_t m = 0; m < MODELS; ++m) {
    const uint32_t live[2] = {models[m].anchor, models[m].branch};
    check_pool_refs(models[m].pool, live, 2u);
    const cache_prefix anchor_kv = read_paged(models[m].pool, models[m].anchor);
    cache_prefix expected_anchor = read_a2(models[m].control);
    expected_anchor.length = 1u;
    check_prefix(&anchor_kv, &expected_anchor);

    OK(et_paged_kv_seq_free(models[m].pool, models[m].branch));
    OK(et_paged_kv_seq_free(models[m].pool, models[m].anchor));
    check_pool_refs(models[m].pool, NULL, 0u);
    et_paged_kv_destroy(models[m].pool);
    OK(et_g3c4_private_generator_close_v1(models[m].control));
  }

  printf("SPEC5 live stochastic %s: proposed=%u accepted=%u emitted=%u "
         "rejected=%u eos=%u draws=%llu continuation=%u\n",
         cfg->label, cfg->horizon, ref_verify.accepted_count,
         ref_verify.emitted_count, ref_verify.rejected, ref_verify.eos_hit,
         (unsigned long long)ref_verify.rng_draws, cont_steps);
  return ref_verify;
}

typedef struct {
  et_spec_rng_state_v1 draft_rng;
  et_spec_rng_state_v1 verify_rng;
  uint32_t proposals[MAX_HORIZON];
  uint32_t tokens[ET_SPEC_MAX_HORIZON + 1u];
  et_spec_verify_result_v1 verify;
} live_rng_pair;

static int tokens_all_distinct(const uint32_t *tokens, uint32_t count) {
  for (uint32_t i = 0; i < count; ++i)
    for (uint32_t j = i + 1u; j < count; ++j)
      if (tokens[i] == tokens[j]) return 0;
  return 1;
}

/* Deterministically probe live G3-C4 logits with standalone SPEC5 to locate
   real (draft_rng, verify_rng) counters hitting the requested outcome. */
static live_rng_pair find_live_rng_pair(
    et_g3c4_model_owner_internal *target_owner,
    et_g3c4_model_owner_internal *draft_owner, uint32_t prompt,
    uint32_t horizon, const et_spec_sampling_params_v1 *sampling,
    uint64_t draft_seed, uint64_t verify_seed, uint32_t want_accepted,
    uint32_t want_rejected, int require_distinct_emitted) {
  model models[MODELS];
  logit_row draft_row0, target_row0;
  live_rng_pair found = {0};
  int ok_found = 0;

  start_model_cfg(&models[DRAFT], draft_owner, prompt, DEFAULT_BLOCKS, 2,
                  draft_row0);
  start_model_cfg(&models[TARGET], target_owner, prompt, DEFAULT_BLOCKS, 2,
                  target_row0);
  const uint32_t parents[MODELS] = {models[DRAFT].anchor,
                                    models[TARGET].anchor};
  et_spec_sampling_params_v1 prop_sampling = *sampling;
  prop_sampling.eos_token_id = ET_SPEC_NO_EOS;

  for (uint64_t dc = 0; dc < 128u && !ok_found; ++dc) {
    uint32_t proposals[MAX_HORIZON] = {0};
    float draft_logits[MAX_HORIZON * VOCAB] = {0};
    float target_logits[(MAX_HORIZON + 1) * VOCAB] = {0};
    candidate_kv candidates[MODELS];
    et_spec_rng_state_v1 dr = {draft_seed, dc * 4u};
    produce_live_candidates(models, parents, draft_row0, target_row0, horizon,
                            &prop_sampling, &dr, proposals, draft_logits,
                            target_logits, candidates);
    for (uint64_t vc = 0; vc < 256u; ++vc) {
      const et_spec_rng_state_v1 vr = {verify_seed, vc * 4u};
      uint32_t toks[ET_SPEC_MAX_HORIZON + 1u] = {0};
      et_spec_verify_result_v1 v = {0};
      OK(et_spec_verify_sample_v1(proposals, draft_logits, target_logits,
                                  horizon, VOCAB, sampling, &vr, toks,
                                  ET_SPEC_MAX_HORIZON + 1u, &v));
      if (v.accepted_count == want_accepted && v.rejected == want_rejected &&
          (!require_distinct_emitted ||
           tokens_all_distinct(toks, v.emitted_count))) {
        found.draft_rng = (et_spec_rng_state_v1){draft_seed, dc * 4u};
        found.verify_rng = vr;
        memcpy(found.proposals, proposals, horizon * sizeof(uint32_t));
        memcpy(found.tokens, toks, (horizon + 1u) * sizeof(uint32_t));
        found.verify = v;
        ok_found = 1;
        break;
      }
    }
  }
  for (size_t m = 0; m < MODELS; ++m) {
    OK(et_paged_kv_seq_free(models[m].pool, models[m].anchor));
    et_paged_kv_destroy(models[m].pool);
    OK(et_g3c4_private_generator_close_v1(models[m].control));
  }
  CHECK(ok_found);
  return found;
}

static void run_chained_multi_round_case(
    et_g3c4_model_owner_internal *target_owner,
    et_g3c4_model_owner_internal *draft_owner,
    et_g3c4_model_owner_internal *matching_owner) {
  /* Round 1 (distinct draft vs target, K=1, first-token rejection -> len=2),
     then Round 2 (chained parent_seq_id + chained next_rng, K=1 -> len=3 or 4),
     verifying CoW on Round 1 and zero-CoW block sharing on Round 2! */
  const uint32_t prompt = 71u;
  const et_spec_sampling_params_v1 s1 = {0.85, 0.90, 64u, ET_SPEC_NO_EOS};
  const uint64_t draft_seed1 = UINT64_C(0x1020304050607080);
  const uint64_t verify_seed = UINT64_C(0xCAFEBABE01234567);

  /* Find a deterministic RNG pair where Round 1 (K=1) rejects so total length
     becomes 2 (exact full block boundary BLOCK_SIZE=2). */
  const live_rng_pair r1_pair = find_live_rng_pair(
      target_owner, draft_owner, prompt, 1u, &s1, draft_seed1, verify_seed, 0u,
      1u, 0);
  const et_spec_rng_state_v1 draft_rng1 = r1_pair.draft_rng;
  const uint64_t c1 = r1_pair.verify_rng.counter;

  model models[MODELS];
  logit_row draft_row0, target_row0;
  logit_row target_control_rows[CAPACITY], draft_control_rows[CAPACITY];
  uint32_t committed[CAPACITY] = {prompt, 0, 0, 0};

  start_model_cfg(&models[DRAFT], draft_owner, prompt, 6u, 3u, draft_row0);
  start_model_cfg(&models[TARGET], target_owner, prompt, 6u, 3u, target_row0);
  memcpy(draft_control_rows[0], draft_row0, sizeof(logit_row));
  memcpy(target_control_rows[0], target_row0, sizeof(logit_row));

  /* --- Round 1 --- */
  uint32_t prop1[MAX_HORIZON] = {0};
  float dlog1[MAX_HORIZON * VOCAB] = {0};
  float tlog1[(MAX_HORIZON + 1) * VOCAB] = {0};
  candidate_kv cand1[MODELS];
  const uint32_t p1[MODELS] = {models[DRAFT].anchor, models[TARGET].anchor};
  et_spec_rng_state_v1 dr1 = draft_rng1;
  produce_live_candidates(models, p1, draft_row0, target_row0, 1u, &s1, &dr1,
                          prop1, dlog1, tlog1, cand1);

  const et_spec_rng_state_v1 rng1 = {verify_seed, c1};
  uint32_t ref_tok1[ET_SPEC_MAX_HORIZON + 1u] = {0};
  et_spec_verify_result_v1 ref_v1 = {0};
  OK(et_spec_verify_sample_v1(prop1, dlog1, tlog1, 1u, VOCAB, &s1, &rng1,
                              ref_tok1, ET_SPEC_MAX_HORIZON + 1u, &ref_v1));
  CHECK(ref_v1.accepted_count == 0u && ref_v1.emitted_count == 1u &&
        ref_v1.rejected == 1u && ref_v1.eos_hit == 0u);

  round_scratch sc1 = {
      .parent_len = 1u,
      .horizon = 1u,
      .expected_tail_pos = 1u,
      .expected_tail_token = ref_tok1[0],
      .active_seqs_before = 1u,
  };
  const et_spec_paged_round_stochastic_request_v1 req1 = {
      .draft = {models[DRAFT].pool,
                models[DRAFT].anchor,
                {cand1[DRAFT].key, cand1[DRAFT].value, TOKEN_FLOATS}},
      .target = {models[TARGET].pool,
                 models[TARGET].anchor,
                 {cand1[TARGET].key, cand1[TARGET].value, TOKEN_FLOATS}},
      .draft_tokens = prop1,
      .draft_logits = dlog1,
      .draft_logit_count = VOCAB,
      .target_logits = tlog1,
      .target_logit_count = 2u * VOCAB,
      .horizon = 1u,
      .vocab_size = VOCAB,
      .sampling = s1,
      .rng = rng1,
      .recompute = recompute_stochastic,
      .context = &sc1,
  };
  et_spec_paged_round_result_v1 res1;
  memset(&res1, 0x5A, sizeof(res1));
  const et_spec_paged_round_status_v1 st1 =
      run_stochastic_round(models, &req1, &res1);
  CHECK(st1.kind == ET_SPEC_PAGED_ROUND_OK && st1.code == 0);
  CHECK(memcmp(&res1.verification, &ref_v1, sizeof(ref_v1)) == 0);
  CHECK(res1.tokens[0] == ref_tok1[0]);
  CHECK(sc1.calls == 1u);

  const uint32_t r1_children[MODELS] = {res1.draft_seq_id, res1.target_seq_id};
  committed[1] = res1.tokens[0];
  forward_token(models[TARGET].control, committed[1], target_control_rows[1]);
  forward_token(models[DRAFT].control, committed[1], draft_control_rows[1]);
  for (size_t m = 0; m < MODELS; ++m) {
    const cache_prefix paged = read_paged(models[m].pool, r1_children[m]);
    const cache_prefix ctrl = read_a2(models[m].control);
    CHECK(paged.length == 2u);
    check_prefix(&paged, &ctrl);
    CHECK(memcmp(sc1.logits[m],
                 (m == TARGET) ? target_control_rows[1] : draft_control_rows[1],
                 sizeof(logit_row)) == 0);
  }

  /* --- Round 2: chained from Round 1 children (len=2) & res1.verification.next_rng --- */
  const et_spec_sampling_params_v1 s2 = {0.70, 0.92, 24u, ET_SPEC_NO_EOS};
  uint32_t prop2[MAX_HORIZON] = {0};
  float dlog2[MAX_HORIZON * VOCAB] = {0};
  float tlog2[(MAX_HORIZON + 1) * VOCAB] = {0};
  candidate_kv cand2[MODELS];
  produce_live_candidates(models, r1_children, sc1.logits[DRAFT],
                          sc1.logits[TARGET], 1u, &s2, &dr1, prop2, dlog2,
                          tlog2, cand2);

  const et_spec_rng_state_v1 rng2 = res1.verification.next_rng;
  uint32_t ref_tok2[ET_SPEC_MAX_HORIZON + 1u] = {0};
  et_spec_verify_result_v1 ref_v2 = {0};
  OK(et_spec_verify_sample_v1(prop2, dlog2, tlog2, 1u, VOCAB, &s2, &rng2,
                              ref_tok2, ET_SPEC_MAX_HORIZON + 1u, &ref_v2));

  round_scratch sc2 = {
      .parent_len = 2u,
      .horizon = 1u,
      .expected_tail_pos = 2u + ref_v2.accepted_count,
      .expected_tail_token = ref_tok2[ref_v2.accepted_count],
      .active_seqs_before = 2u,
  };
  const et_spec_paged_round_stochastic_request_v1 req2 = {
      .draft = {models[DRAFT].pool,
                r1_children[DRAFT],
                {cand2[DRAFT].key, cand2[DRAFT].value, TOKEN_FLOATS}},
      .target = {models[TARGET].pool,
                 r1_children[TARGET],
                 {cand2[TARGET].key, cand2[TARGET].value, TOKEN_FLOATS}},
      .draft_tokens = prop2,
      .draft_logits = dlog2,
      .draft_logit_count = VOCAB,
      .target_logits = tlog2,
      .target_logit_count = 2u * VOCAB,
      .horizon = 1u,
      .vocab_size = VOCAB,
      .sampling = s2,
      .rng = rng2,
      .recompute = recompute_stochastic,
      .context = &sc2,
  };
  et_spec_paged_round_result_v1 res2;
  memset(&res2, 0x5A, sizeof(res2));
  const et_spec_paged_round_status_v1 st2 =
      run_stochastic_round(models, &req2, &res2);
  CHECK(st2.kind == ET_SPEC_PAGED_ROUND_OK && st2.code == 0);
  CHECK(memcmp(&res2.verification, &ref_v2, sizeof(ref_v2)) == 0);
  CHECK(memcmp(res2.tokens, ref_tok2,
               ref_v2.emitted_count * sizeof(uint32_t)) == 0);
  CHECK(res2.verification.next_rng.seed == verify_seed);
  CHECK(res2.verification.next_rng.counter ==
        c1 + res1.verification.rng_draws + res2.verification.rng_draws);
  CHECK(sc2.calls == 1u);

  const uint32_t r2_children[MODELS] = {res2.draft_seq_id, res2.target_seq_id};
  uint32_t committed_len = 2u;
  for (uint32_t i = 0; i < ref_v2.emitted_count; ++i) {
    committed[committed_len] = res2.tokens[i];
    forward_token(models[TARGET].control, committed[committed_len],
                  target_control_rows[committed_len]);
    forward_token(models[DRAFT].control, committed[committed_len],
                  draft_control_rows[committed_len]);
    ++committed_len;
  }

  /* Verify Round 2 children share full block 0 with Round 1 children (zero extra CoW!),
     anchor retains len=1 untouched, and dense full-prefix G3-C4 matches bit-for-bit. */
  for (size_t m = 0; m < MODELS; ++m) {
    const uint32_t live[3] = {models[m].anchor, r1_children[m], r2_children[m]};
    check_pool_refs(models[m].pool, live, 3u);
    uint32_t t1[2], t2[2], b1 = 0, b2 = 0;
    OK(et_paged_kv_seq_block_table(models[m].pool, r1_children[m], t1, 2u, &b1));
    OK(et_paged_kv_seq_block_table(models[m].pool, r2_children[m], t2, 2u, &b2));
    CHECK(b1 == 1u && b2 == 2u && t2[0] == t1[0]);
    et_paged_kv_stats stats;
    OK(et_paged_kv_stats_get(models[m].pool, &stats));
    CHECK(stats.shared_blocks == 1u && stats.cow_copies == 1u);

    const cache_prefix r2_kv = read_paged(models[m].pool, r2_children[m]);
    const cache_prefix ctrl_kv = read_a2(models[m].control);
    check_prefix(&r2_kv, &ctrl_kv);
    CHECK(memcmp(sc2.logits[m],
                 (m == TARGET) ? target_control_rows[committed_len - 1u]
                               : draft_control_rows[committed_len - 1u],
                 sizeof(logit_row)) == 0);
    check_full_prefix_dense(
        models[m].owner, committed, committed_len,
        (m == TARGET) ? target_control_rows : draft_control_rows);

    OK(et_paged_kv_seq_free(models[m].pool, r2_children[m]));
    OK(et_paged_kv_seq_free(models[m].pool, r1_children[m]));
    OK(et_paged_kv_seq_free(models[m].pool, models[m].anchor));
    check_pool_refs(models[m].pool, NULL, 0u);
    et_paged_kv_destroy(models[m].pool);
    OK(et_g3c4_private_generator_close_v1(models[m].control));
  }

  /* Second chained 2-round check (matching weights reaching CAPACITY=4):
     Round 1 (K=1) accepts + emits bonus (len=3), Round 2 (K=1, chained
     next_rng, NULL recompute) accepts draft EOS (len=4). */
  {
    const et_spec_sampling_params_v1 sm1 = {0.80, 0.90, 32u, ET_SPEC_NO_EOS};
    const et_spec_rng_state_v1 m_rng1 = {UINT64_C(0xFACEB00C12345678), 20u};
    et_spec_rng_state_v1 m_dr = {UINT64_C(0x13572468ACE0BDF1), 2u};
    model mm[MODELS];
    logit_row md0, mt0, mt_ctrl[CAPACITY], md_ctrl[CAPACITY];
    uint32_t mcomm[CAPACITY] = {prompt, 0, 0, 0};

    start_model_cfg(&mm[DRAFT], matching_owner, prompt, 8u, 3u, md0);
    start_model_cfg(&mm[TARGET], target_owner, prompt, 8u, 3u, mt0);
    memcpy(md_ctrl[0], md0, sizeof(logit_row));
    memcpy(mt_ctrl[0], mt0, sizeof(logit_row));

    uint32_t mp1[MAX_HORIZON] = {0};
    float mdlog1[MAX_HORIZON * VOCAB] = {0};
    float mtlog1[(MAX_HORIZON + 1) * VOCAB] = {0};
    candidate_kv mcand1[MODELS];
    const uint32_t mp_ids[MODELS] = {mm[DRAFT].anchor, mm[TARGET].anchor};
    produce_live_candidates(mm, mp_ids, md0, mt0, 1u, &sm1, &m_dr, mp1, mdlog1,
                            mtlog1, mcand1);

    uint32_t mref_t1[ET_SPEC_MAX_HORIZON + 1u] = {0};
    et_spec_verify_result_v1 mref_v1 = {0};
    OK(et_spec_verify_sample_v1(mp1, mdlog1, mtlog1, 1u, VOCAB, &sm1, &m_rng1,
                                mref_t1, ET_SPEC_MAX_HORIZON + 1u, &mref_v1));
    CHECK(mref_v1.accepted_count == 1u && mref_v1.emitted_count == 2u &&
          mref_v1.rejected == 0u && mref_v1.eos_hit == 0u &&
          mref_v1.rng_draws == 2u);

    round_scratch msc1 = {
        .parent_len = 1u,
        .horizon = 1u,
        .expected_tail_pos = 2u,
        .expected_tail_token = mref_t1[1],
        .active_seqs_before = 1u,
    };
    const et_spec_paged_round_stochastic_request_v1 mreq1 = {
        .draft = {mm[DRAFT].pool,
                  mm[DRAFT].anchor,
                  {mcand1[DRAFT].key, mcand1[DRAFT].value, TOKEN_FLOATS}},
        .target = {mm[TARGET].pool,
                   mm[TARGET].anchor,
                   {mcand1[TARGET].key, mcand1[TARGET].value, TOKEN_FLOATS}},
        .draft_tokens = mp1,
        .draft_logits = mdlog1,
        .draft_logit_count = VOCAB,
        .target_logits = mtlog1,
        .target_logit_count = 2u * VOCAB,
        .horizon = 1u,
        .vocab_size = VOCAB,
        .sampling = sm1,
        .rng = m_rng1,
        .recompute = recompute_stochastic,
        .context = &msc1,
    };
    et_spec_paged_round_result_v1 mres1;
    const et_spec_paged_round_status_v1 mst1 =
        run_stochastic_round(mm, &mreq1, &mres1);
    CHECK(mst1.kind == ET_SPEC_PAGED_ROUND_OK && mst1.code == 0);
    CHECK(memcmp(&mres1.verification, &mref_v1, sizeof(mref_v1)) == 0);

    const uint32_t mr1_ch[MODELS] = {mres1.draft_seq_id, mres1.target_seq_id};
    for (uint32_t i = 0; i < 2u; ++i) {
      mcomm[1u + i] = mres1.tokens[i];
      forward_token(mm[TARGET].control, mcomm[1u + i], mt_ctrl[1u + i]);
      forward_token(mm[DRAFT].control, mcomm[1u + i], md_ctrl[1u + i]);
    }

    /* Round 2: parent_len=3, K=1, draft EOS accepted with NULL recompute! */
    uint32_t mp2[MAX_HORIZON] = {0};
    float mdlog2[MAX_HORIZON * VOCAB] = {0};
    float mtlog2[(MAX_HORIZON + 1) * VOCAB] = {0};
    candidate_kv mcand2[MODELS];
    et_spec_sampling_params_v1 sm2_prop = {0.65, 0.95, 24u, ET_SPEC_NO_EOS};
    /* Parent len is 3; produce 1 candidate manually at position 3 (CAPACITY-1). */
    memcpy(mdlog2, msc1.logits[DRAFT], sizeof(logit_row));
    memcpy(mtlog2, msc1.logits[TARGET], sizeof(logit_row));
    {
      et_spec_rng_state_v1 next_dr = {0};
      OK(et_spec_sample_token_v1(mdlog2, VOCAB, &sm2_prop, &m_dr, &mp2[0],
                                 &next_dr));
      m_dr = next_dr;
      for (size_t m = 0; m < MODELS; ++m) {
        et_g3c4_context_internal *prod = new_generator(mm[m].owner);
        const cache_prefix pre = read_paged(mm[m].pool, mr1_ch[m]);
        CHECK(pre.length == 3u);
        logit_row out_row = {0};
        const token_kv kv = forward_from_prefix(prod, &pre, mp2[0], out_row);
        OK(et_g3c4_private_generator_close_v1(prod));
        memcpy(mcand2[m].key, kv.key, sizeof(kv.key));
        memcpy(mcand2[m].value, kv.value, sizeof(kv.value));
        if (m == TARGET) memcpy(mtlog2 + VOCAB, out_row, sizeof(logit_row));
      }
    }
    et_spec_sampling_params_v1 sm2 = sm2_prop;
    sm2.eos_token_id = mp2[0];
    const et_spec_rng_state_v1 m_rng2 = mres1.verification.next_rng;
    uint32_t mref_t2[ET_SPEC_MAX_HORIZON + 1u] = {0};
    et_spec_verify_result_v1 mref_v2 = {0};
    OK(et_spec_verify_sample_v1(mp2, mdlog2, mtlog2, 1u, VOCAB, &sm2, &m_rng2,
                                mref_t2, ET_SPEC_MAX_HORIZON + 1u, &mref_v2));
    CHECK(mref_v2.accepted_count == 1u && mref_v2.emitted_count == 1u &&
          mref_v2.rejected == 0u && mref_v2.eos_hit == 1u &&
          mref_v2.rng_draws == 1u);

    round_scratch msc2 = {.parent_len = 3u, .horizon = 1u};
    const et_spec_paged_round_stochastic_request_v1 mreq2 = {
        .draft = {mm[DRAFT].pool,
                  mr1_ch[DRAFT],
                  {mcand2[DRAFT].key, mcand2[DRAFT].value, TOKEN_FLOATS}},
        .target = {mm[TARGET].pool,
                   mr1_ch[TARGET],
                   {mcand2[TARGET].key, mcand2[TARGET].value, TOKEN_FLOATS}},
        .draft_tokens = mp2,
        .draft_logits = mdlog2,
        .draft_logit_count = VOCAB,
        .target_logits = mtlog2,
        .target_logit_count = 2u * VOCAB,
        .horizon = 1u,
        .vocab_size = VOCAB,
        .sampling = sm2,
        .rng = m_rng2,
        .recompute = NULL,
        .context = &msc2,
    };
    et_spec_paged_round_result_v1 mres2;
    const et_spec_paged_round_status_v1 mst2 =
        run_stochastic_round(mm, &mreq2, &mres2);
    CHECK(mst2.kind == ET_SPEC_PAGED_ROUND_OK && mst2.code == 0);
    CHECK(memcmp(&mres2.verification, &mref_v2, sizeof(mref_v2)) == 0);
    CHECK(mres2.tokens[0] == mp2[0] && msc2.calls == 0u);
    CHECK(mres2.verification.next_rng.counter ==
          m_rng1.counter + mres1.verification.rng_draws +
              mres2.verification.rng_draws);

    const uint32_t mr2_ch[MODELS] = {mres2.draft_seq_id, mres2.target_seq_id};
    mcomm[3] = mres2.tokens[0];
    forward_token(mm[TARGET].control, mcomm[3], mt_ctrl[3]);
    forward_token(mm[DRAFT].control, mcomm[3], md_ctrl[3]);
    for (size_t m = 0; m < MODELS; ++m) {
      const uint32_t live[3] = {mm[m].anchor, mr1_ch[m], mr2_ch[m]};
      check_pool_refs(mm[m].pool, live, 3u);
      const cache_prefix r2_kv = read_paged(mm[m].pool, mr2_ch[m]);
      const cache_prefix ctrl_kv = read_a2(mm[m].control);
      CHECK(r2_kv.length == CAPACITY);
      check_prefix(&r2_kv, &ctrl_kv);
      check_full_prefix_dense(mm[m].owner, mcomm, CAPACITY,
                              (m == TARGET) ? mt_ctrl : md_ctrl);
      OK(et_paged_kv_seq_free(mm[m].pool, mr2_ch[m]));
      OK(et_paged_kv_seq_free(mm[m].pool, mr1_ch[m]));
      OK(et_paged_kv_seq_free(mm[m].pool, mm[m].anchor));
      check_pool_refs(mm[m].pool, NULL, 0u);
      et_paged_kv_destroy(mm[m].pool);
      OK(et_g3c4_private_generator_close_v1(mm[m].control));
    }
    printf("SPEC5 live stochastic chained 2-round (full capacity + EOS): "
           "r1_emitted=%u r2_emitted=%u total_len=%u total_draws=%llu\n",
           mres1.verification.emitted_count, mres2.verification.emitted_count,
           (unsigned)CAPACITY,
           (unsigned long long)(mres1.verification.rng_draws +
                                mres2.verification.rng_draws));
  }
  printf("SPEC5 live stochastic chained 2-round: r1_emitted=%u r2_emitted=%u "
         "total_len=%u total_draws=%llu\n",
         res1.verification.emitted_count, res2.verification.emitted_count,
         committed_len,
         (unsigned long long)(res1.verification.rng_draws +
                              res2.verification.rng_draws));
}

static void check_failed_live_round(
    const model models[MODELS],
    const et_spec_paged_round_stochastic_request_v1 *request,
    int32_t expected_kind, int32_t expected_code, uint32_t expected_calls_delta,
    const uint32_t *extra_target_seqs, uint32_t extra_target_count,
    const uint32_t orig_anchor_blocks[MODELS]) {
  round_scratch *scratch = request->context;
  const uint32_t calls_before = scratch->calls;
  const et_spec_rng_state_v1 rng_before = request->rng;
  et_spec_paged_round_result_v1 result;
  unsigned char sentinel[sizeof(result)];
  memset(sentinel, 0xA5, sizeof(sentinel));
  memcpy(&result, sentinel, sizeof(result));

  const et_spec_paged_round_status_v1 status =
      run_stochastic_round(models, request, &result);
  CHECK(status.kind == expected_kind && status.code == expected_code);
  CHECK(memcmp(&result, sentinel, sizeof(result)) == 0);
  CHECK(memcmp(&request->rng, &rng_before, sizeof(rng_before)) == 0);
  CHECK(scratch->calls == calls_before + expected_calls_delta);

  for (size_t m = 0; m < MODELS; ++m) {
    uint32_t blk = UINT32_MAX, cnt = 0;
    OK(et_paged_kv_seq_block_table(models[m].pool, models[m].anchor, &blk, 1u,
                                   &cnt));
    CHECK(cnt == 1u && blk == orig_anchor_blocks[m]);
    const cache_prefix actual = read_paged(models[m].pool, models[m].anchor);
    const cache_prefix expected = read_a2(models[m].control);
    check_prefix(&actual, &expected);
  }
  check_pool_refs(models[DRAFT].pool, &models[DRAFT].anchor, 1u);
  uint32_t target_live[4] = {models[TARGET].anchor};
  CHECK(extra_target_count <= 3u);
  for (uint32_t i = 0; i < extra_target_count; ++i)
    target_live[1u + i] = extra_target_seqs[i];
  check_pool_refs(models[TARGET].pool, target_live, 1u + extra_target_count);
}

static void run_negative_rollback_and_retry(
    et_g3c4_model_owner_internal *target_owner,
    et_g3c4_model_owner_internal *draft_owner) {
  const uint32_t prompt = 71u;
  const uint32_t horizon = 2u;
  const et_spec_sampling_params_v1 valid_sampling = {0.85, 0.90, 64u,
                                                     ET_SPEC_NO_EOS};
  const uint64_t draft_seed = UINT64_C(0xABCD0123456789EF);
  const uint64_t verify_seed = UINT64_C(0xDEAD1234BEEF5678);
  const live_rng_pair mid_pair = find_live_rng_pair(
      target_owner, draft_owner, prompt, horizon, &valid_sampling, draft_seed,
      verify_seed, 1u, 1u, 0);
  const et_spec_rng_state_v1 draft_rng_init = mid_pair.draft_rng;
  const uint64_t mid_counter = mid_pair.verify_rng.counter;
  const uint32_t *want_proposals = mid_pair.proposals;
  const et_spec_verify_result_v1 ref_verify = mid_pair.verify;
  const uint32_t *ref_tokens = mid_pair.tokens;

  /* Pool with 3 blocks and max_seqs=3 on target so 1 extra 1-token blocker
     exhausts blocks mid-staging (needs 1 parent + 1 blocker + 2 child = 4 > 3),
     and 2 empty blockers exhaust sequence slots! */
  model models[MODELS];
  logit_row draft_row0, target_row0;
  logit_row target_control_rows[CAPACITY], draft_control_rows[CAPACITY];
  uint32_t proposals[MAX_HORIZON] = {0};
  float draft_logits[MAX_HORIZON * VOCAB] = {0};
  float target_logits[(MAX_HORIZON + 1) * VOCAB] = {0};
  candidate_kv candidates[MODELS];

  start_model_cfg(&models[DRAFT], draft_owner, prompt, 4u, 3u, draft_row0);
  start_model_cfg(&models[TARGET], target_owner, prompt, 3u, 3u, target_row0);
  memcpy(draft_control_rows[0], draft_row0, sizeof(logit_row));
  memcpy(target_control_rows[0], target_row0, sizeof(logit_row));

  const uint32_t parents[MODELS] = {models[DRAFT].anchor,
                                    models[TARGET].anchor};
  uint32_t orig_blocks[MODELS] = {0};
  for (size_t m = 0; m < MODELS; ++m) {
    uint32_t cnt = 0;
    OK(et_paged_kv_seq_block_table(models[m].pool, models[m].anchor,
                                   &orig_blocks[m], 1u, &cnt));
    CHECK(cnt == 1u);
  }

  et_spec_rng_state_v1 dr = draft_rng_init;
  produce_live_candidates(models, parents, draft_row0, target_row0, horizon,
                          &valid_sampling, &dr, proposals, draft_logits,
                          target_logits, candidates);
  CHECK(memcmp(proposals, want_proposals, horizon * sizeof(uint32_t)) == 0);

  round_scratch scratch = {
      .parent_len = 1u,
      .horizon = horizon,
      .expected_tail_pos = 1u + ref_verify.accepted_count,
      .expected_tail_token = ref_tokens[ref_verify.accepted_count],
      .active_seqs_before = 1u,
  };
  et_spec_paged_round_stochastic_request_v1 request = {
      .draft = {models[DRAFT].pool,
                models[DRAFT].anchor,
                {candidates[DRAFT].key, candidates[DRAFT].value,
                 horizon * TOKEN_FLOATS}},
      .target = {models[TARGET].pool,
                 models[TARGET].anchor,
                 {candidates[TARGET].key, candidates[TARGET].value,
                  horizon * TOKEN_FLOATS}},
      .draft_tokens = proposals,
      .draft_logits = draft_logits,
      .draft_logit_count = (size_t)horizon * VOCAB,
      .target_logits = target_logits,
      .target_logit_count = ((size_t)horizon + 1u) * VOCAB,
      .horizon = horizon,
      .vocab_size = VOCAB,
      .sampling = valid_sampling,
      .rng = {verify_seed, mid_counter},
      .recompute = recompute_stochastic,
      .context = &scratch,
  };

  /* 1. Invalid sampling parameters & RNG counter overflow. */
  request.sampling.temperature = -0.5;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_PARAM, 0u, NULL, 0u, orig_blocks);
  request.sampling.temperature = copysign(0.0, -1.0);
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_PARAM, 0u, NULL, 0u, orig_blocks);
  request.sampling.temperature = (double)NAN;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_NONFINITE, 0u, NULL, 0u, orig_blocks);
  request.sampling.temperature = (double)INFINITY;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_NONFINITE, 0u, NULL, 0u, orig_blocks);
  request.sampling.temperature = -(double)INFINITY;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_NONFINITE, 0u, NULL, 0u, orig_blocks);
  request.sampling.temperature = DBL_TRUE_MIN;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_NONFINITE, 0u, NULL, 0u, orig_blocks);

  request.sampling = valid_sampling;
  request.sampling.top_p = 0.0;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_PARAM, 0u, NULL, 0u, orig_blocks);
  request.sampling.top_p = copysign(0.0, -1.0);
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_PARAM, 0u, NULL, 0u, orig_blocks);
  request.sampling.top_p = -0.25;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_PARAM, 0u, NULL, 0u, orig_blocks);
  request.sampling.top_p = 1.01;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_PARAM, 0u, NULL, 0u, orig_blocks);
  request.sampling.top_p = (double)NAN;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_NONFINITE, 0u, NULL, 0u, orig_blocks);
  request.sampling.top_p = (double)INFINITY;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_NONFINITE, 0u, NULL, 0u, orig_blocks);

  request.sampling = valid_sampling;
  request.sampling.top_k = 0u;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_PARAM, 0u, NULL, 0u, orig_blocks);
  request.sampling.top_k = VOCAB + 1u;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_PARAM, 0u, NULL, 0u, orig_blocks);
  request.sampling = valid_sampling;
  request.sampling.eos_token_id = VOCAB;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_TOKEN_RANGE, 0u, NULL, 0u, orig_blocks);
  request.sampling = valid_sampling;

  const et_spec_rng_state_v1 saved_rng = request.rng;
  request.rng.counter = UINT64_MAX - horizon;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                          ET_SPEC_ERR_BOUNDS, 0u, NULL, 0u, orig_blocks);
  request.rng = saved_rng;

  /* 2. Injected non-finite draft and target logits. */
  const float bad_vals[3] = {NAN, INFINITY, -INFINITY};
  const size_t draft_idx[2] = {0u, (size_t)horizon * VOCAB - 1u};
  const size_t target_idx[2] = {0u, ((size_t)horizon + 1u) * VOCAB - 1u};
  for (size_t b = 0; b < 3u; ++b) {
    for (size_t k = 0; k < 2u; ++k) {
      const float orig_d = draft_logits[draft_idx[k]];
      draft_logits[draft_idx[k]] = bad_vals[b];
      check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                              ET_SPEC_ERR_NONFINITE, 0u, NULL, 0u, orig_blocks);
      draft_logits[draft_idx[k]] = orig_d;

      const float orig_t = target_logits[target_idx[k]];
      target_logits[target_idx[k]] = bad_vals[b];
      check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_VERIFY,
                              ET_SPEC_ERR_NONFINITE, 0u, NULL, 0u, orig_blocks);
      target_logits[target_idx[k]] = orig_t;
    }
  }

  /* 3a. Target sequence-slot exhaustion (2 blockers occupy slots 1 & 2). */
  uint32_t slot_blockers[2];
  OK(et_paged_kv_seq_alloc(models[TARGET].pool, &slot_blockers[0]));
  OK(et_paged_kv_seq_alloc(models[TARGET].pool, &slot_blockers[1]));
  check_failed_live_round(models, &request,
                          ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE,
                          ET_PAGED_KV_ERR_OOM_SEQS, 0u, slot_blockers, 2u,
                          orig_blocks);
  OK(et_paged_kv_seq_free(models[TARGET].pool, slot_blockers[1]));
  OK(et_paged_kv_seq_free(models[TARGET].pool, slot_blockers[0]));

  /* 3b. Target block exhaustion mid-staging (1 blocker holds 1 block; pool has
     3 blocks total; parent=1, blocker=1, CoW=1 -> 2nd candidate block fails). */
  uint32_t blk_blocker = UINT32_MAX;
  OK(et_paged_kv_seq_alloc(models[TARGET].pool, &blk_blocker));
  OK(et_paged_kv_append_token(models[TARGET].pool, blk_blocker,
                              candidates[TARGET].key,
                              candidates[TARGET].value));
  check_failed_live_round(models, &request,
                          ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE,
                          ET_PAGED_KV_ERR_OOM_BLOCKS, 0u, &blk_blocker, 1u,
                          orig_blocks);
  OK(et_paged_kv_seq_free(models[TARGET].pool, blk_blocker));

  /* 4. Recompute-callback failure after live G3-C4 forwards. */
  scratch.injected_status = INJECTED_ERROR;
  check_failed_live_round(models, &request, ET_SPEC_PAGED_ROUND_ERR_RECOMPUTE,
                          INJECTED_ERROR, 1u, NULL, 0u, orig_blocks);
  scratch.injected_status = 0;

  /* 5. Clean retry of the exact same live request must succeed with full parity! */
  et_spec_paged_round_result_v1 result;
  memset(&result, 0x5A, sizeof(result));
  const et_spec_paged_round_status_v1 ok =
      run_stochastic_round(models, &request, &result);
  CHECK(ok.kind == ET_SPEC_PAGED_ROUND_OK && ok.code == 0);
  CHECK(scratch.calls == 2u);
  CHECK(memcmp(&result.verification, &ref_verify, sizeof(ref_verify)) == 0);
  CHECK(memcmp(result.tokens, ref_tokens,
               ref_verify.emitted_count * sizeof(uint32_t)) == 0);

  uint32_t committed[CAPACITY] = {prompt, 0, 0, 0};
  uint32_t committed_len = 1u;
  for (uint32_t i = 0; i < ref_verify.emitted_count; ++i) {
    committed[committed_len] = result.tokens[i];
    forward_token(models[TARGET].control, committed[committed_len],
                  target_control_rows[committed_len]);
    forward_token(models[DRAFT].control, committed[committed_len],
                  draft_control_rows[committed_len]);
    ++committed_len;
  }

  models[DRAFT].branch = result.draft_seq_id;
  models[TARGET].branch = result.target_seq_id;
  for (size_t m = 0; m < MODELS; ++m) {
    const uint32_t live[2] = {models[m].anchor, models[m].branch};
    check_pool_refs(models[m].pool, live, 2u);
    const cache_prefix paged = read_paged(models[m].pool, models[m].branch);
    const cache_prefix uninterrupted = read_a2(models[m].control);
    check_prefix(&paged, &uninterrupted);
    CHECK(memcmp(scratch.logits[m],
                 (m == TARGET) ? target_control_rows[committed_len - 1u]
                               : draft_control_rows[committed_len - 1u],
                 sizeof(logit_row)) == 0);
    check_full_prefix_dense(
        models[m].owner, committed, committed_len,
        (m == TARGET) ? target_control_rows : draft_control_rows);
    OK(et_paged_kv_seq_free(models[m].pool, models[m].branch));
    OK(et_paged_kv_seq_free(models[m].pool, models[m].anchor));
    check_pool_refs(models[m].pool, NULL, 0u);
    et_paged_kv_destroy(models[m].pool);
    OK(et_g3c4_private_generator_close_v1(models[m].control));
  }
  puts("SPEC5 live stochastic rollback (params/nonfinite/pool/callback) and "
       "clean retry: PASS");
}

int main(void) {
  static char target_ids[14], draft_ids[14], matching_ids[14];
  et_g3c4_model_owner_internal *target = new_owner(1729, target_ids);
  et_g3c4_model_owner_internal *draft = new_owner(38, draft_ids);
  et_g3c4_model_owner_internal *matching = new_owner(1729, matching_ids);

  /* 1. Matching weights (q == p): guaranteed full accept + bonus (K=2). */
  {
    const live_round_case c = {
        .label = "matching full accept + bonus",
        .target_owner = target,
        .draft_owner = matching,
        .prompt = 71u,
        .horizon = 2u,
        .sampling = {0.80, 0.90, 32u, ET_SPEC_NO_EOS},
        .draft_rng = {UINT64_C(0x1111222233334444), 0u},
        .verify_rng = {UINT64_C(0x5555666677778888), 12u},
        .omit_recompute = 0,
        .run_continuation = 0,
    };
    const et_spec_verify_result_v1 v = execute_single_round_case(&c);
    CHECK(v.accepted_count == 2u && v.emitted_count == 3u && v.rejected == 0u &&
          v.eos_hit == 0u && v.rng_draws == 3u && v.next_rng.counter == 15u);
  }

  /* 2. Distinct weights (q != p) across varied (temp, top_k, top_p) and
     SplitMix64 counter seeds: full accept + bonus, mid-draft reject +
     correction, and first-token reject + correction (with continuation). */
  {
    const et_spec_sampling_params_v1 s_full = {0.75, 0.90, 64u, ET_SPEC_NO_EOS};
    const live_rng_pair full_pair = find_live_rng_pair(
        target, draft, 71u, 2u, &s_full, UINT64_C(0x2222333344445555),
        UINT64_C(0xA1A2A3A4A5A6A7A8), 2u, 0u, 1);
    const live_round_case c_full = {
        .label = "distinct full accept + bonus",
        .target_owner = target,
        .draft_owner = draft,
        .prompt = 71u,
        .horizon = 2u,
        .sampling = s_full,
        .draft_rng = full_pair.draft_rng,
        .verify_rng = full_pair.verify_rng,
        .omit_recompute = 0,
        .run_continuation = 0,
    };
    const et_spec_verify_result_v1 v_full = execute_single_round_case(&c_full);
    CHECK(v_full.accepted_count == 2u && v_full.emitted_count == 3u &&
          v_full.rejected == 0u && v_full.eos_hit == 0u);

    /* EOS Path 3: EOS emitted as bonus token (recompute IS invoked). */
    CHECK(full_pair.tokens[2] != full_pair.proposals[0] &&
          full_pair.tokens[2] != full_pair.proposals[1]);
    live_round_case c_eos_bonus = c_full;
    c_eos_bonus.label = "eos bonus token";
    c_eos_bonus.sampling.eos_token_id = full_pair.tokens[2];
    const et_spec_verify_result_v1 v_eos_bonus =
        execute_single_round_case(&c_eos_bonus);
    CHECK(v_eos_bonus.accepted_count == 2u && v_eos_bonus.emitted_count == 3u &&
          v_eos_bonus.rejected == 0u && v_eos_bonus.eos_hit == 1u);

    /* EOS Path 1a: Early draft EOS accepted at pos 0 (recompute == NULL,
       truncates candidate 1). */
    live_round_case c_eos_draft0 = c_full;
    c_eos_draft0.label = "eos early draft (NULL recompute)";
    c_eos_draft0.sampling.eos_token_id = full_pair.proposals[0];
    c_eos_draft0.omit_recompute = 1;
    const et_spec_verify_result_v1 v_eos_draft0 =
        execute_single_round_case(&c_eos_draft0);
    CHECK(v_eos_draft0.accepted_count == 1u &&
          v_eos_draft0.emitted_count == 1u && v_eos_draft0.rejected == 0u &&
          v_eos_draft0.eos_hit == 1u && v_eos_draft0.rng_draws == 1u);

    /* EOS Path 1b: Final draft EOS accepted at pos 1 (recompute == NULL,
       skips bonus draw). */
    CHECK(full_pair.proposals[1] != full_pair.proposals[0]);
    live_round_case c_eos_draft1 = c_full;
    c_eos_draft1.label = "eos final draft (NULL recompute)";
    c_eos_draft1.sampling.eos_token_id = full_pair.proposals[1];
    c_eos_draft1.omit_recompute = 1;
    const et_spec_verify_result_v1 v_eos_draft1 =
        execute_single_round_case(&c_eos_draft1);
    CHECK(v_eos_draft1.accepted_count == 2u &&
          v_eos_draft1.emitted_count == 2u && v_eos_draft1.rejected == 0u &&
          v_eos_draft1.eos_hit == 1u && v_eos_draft1.rng_draws == 2u);
  }

  /* Mid-draft rejection + correction + continuation, and EOS-as-correction. */
  {
    const et_spec_sampling_params_v1 s_mid = {1.15, 0.85, 48u, ET_SPEC_NO_EOS};
    const live_rng_pair mid_pair = find_live_rng_pair(
        target, draft, 71u, 2u, &s_mid, UINT64_C(0x3333444455556666),
        UINT64_C(0xB1B2B3B4B5B6B7B8), 1u, 1u, 1);
    const live_round_case c_mid = {
        .label = "mid-draft rejection + correction",
        .target_owner = target,
        .draft_owner = draft,
        .prompt = 71u,
        .horizon = 2u,
        .sampling = s_mid,
        .draft_rng = mid_pair.draft_rng,
        .verify_rng = mid_pair.verify_rng,
        .omit_recompute = 0,
        .run_continuation = 1,
    };
    const et_spec_verify_result_v1 v_mid = execute_single_round_case(&c_mid);
    CHECK(v_mid.accepted_count == 1u && v_mid.emitted_count == 2u &&
          v_mid.rejected == 1u && v_mid.eos_hit == 0u);

    /* EOS Path 2: EOS emitted as rejection correction token (recompute invoked). */
    CHECK(mid_pair.tokens[1] != mid_pair.proposals[0]);
    live_round_case c_eos_corr = c_mid;
    c_eos_corr.label = "eos rejection correction";
    c_eos_corr.sampling.eos_token_id = mid_pair.tokens[1];
    c_eos_corr.run_continuation = 0;
    const et_spec_verify_result_v1 v_eos_corr =
        execute_single_round_case(&c_eos_corr);
    CHECK(v_eos_corr.accepted_count == 1u && v_eos_corr.emitted_count == 2u &&
          v_eos_corr.rejected == 1u && v_eos_corr.eos_hit == 1u);
  }

  /* First-token rejection + correction + 2-step stochastic continuation. */
  {
    const et_spec_sampling_params_v1 s_first = {0.50, 0.95, 16u, ET_SPEC_NO_EOS};
    const live_rng_pair first_pair = find_live_rng_pair(
        target, draft, 71u, 2u, &s_first, UINT64_C(0x4444555566667777),
        UINT64_C(0xC1C2C3C4C5C6C7C8), 0u, 1u, 0);
    const live_round_case c_first = {
        .label = "first-token rejection + correction",
        .target_owner = target,
        .draft_owner = draft,
        .prompt = 71u,
        .horizon = 2u,
        .sampling = s_first,
        .draft_rng = first_pair.draft_rng,
        .verify_rng = first_pair.verify_rng,
        .omit_recompute = 0,
        .run_continuation = 1,
    };
    const et_spec_verify_result_v1 v_first =
        execute_single_round_case(&c_first);
    CHECK(v_first.accepted_count == 0u && v_first.emitted_count == 1u &&
          v_first.rejected == 1u && v_first.eos_hit == 0u);
  }

  /* 3. Greedy limit (temperature == +0.0) through stochastic endpoint. */
  {
    const live_round_case c_greedy = {
        .label = "temp +0.0 greedy limit",
        .target_owner = target,
        .draft_owner = draft,
        .prompt = 71u,
        .horizon = 2u,
        .sampling = {0.0, 1.0, VOCAB, ET_SPEC_NO_EOS},
        .draft_rng = {UINT64_C(0x777788889999AAAA), 0u},
        .verify_rng = {UINT64_C(0x9999AAAABBBBCCCC), 300u},
        .omit_recompute = 0,
        .run_continuation = 1,
    };
    const et_spec_verify_result_v1 v_greedy =
        execute_single_round_case(&c_greedy);
    CHECK(v_greedy.accepted_count == 1u && v_greedy.emitted_count == 2u &&
          v_greedy.rejected == 1u && v_greedy.eos_hit == 0u);
  }

  /* 4. Chained multi-round live stochastic decoding (Round 1 -> Round 2). */
  run_chained_multi_round_case(target, draft, matching);

  /* 5. Negative tests, transactional rollback, and clean retry on live state. */
  run_negative_rollback_and_retry(target, draft);

  return 0;
}
