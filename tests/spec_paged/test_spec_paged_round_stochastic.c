#include "eshkol_transformer/spec_paged_round_abi.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                                       \
  do {                                                                                 \
    if (!(x)) {                                                                        \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);                          \
      return 1;                                                                        \
    }                                                                                  \
  } while (0)

enum {
  DRAFT,
  TARGET,
  MODELS,
  BLOCKS = 10,
  BLOCK_SIZE = 2,
  PREFIX = 3,
  HORIZON = 3,
  VOCAB = 16,
  DRAFT_WIDTH = 2,
  MAX_WIDTH = 4,
  MAX_TOKENS = PREFIX + 2 * (HORIZON + 1),
  DRAFT_BLOCK_FLOATS = 2 * BLOCK_SIZE * DRAFT_WIDTH
};

static const uint32_t prefix_tokens[PREFIX] = {1u, 2u, 3u};
static const uint32_t default_draft_tokens[HORIZON] = {4u, 5u, 6u};

typedef struct fixture {
  et_spec_paged_round_stochastic_request_v1 request;
  et_paged_kv_pool *pool[MODELS];
  et_paged_kv_pool *ref_pool[MODELS];
  uint32_t parent[MODELS];
  uint32_t ref_parent[MODELS];
  uint32_t parent_table[MODELS][2];
  size_t width[MODELS];
  float draft_storage[BLOCKS * DRAFT_BLOCK_FLOATS];
  float candidate_k[MODELS][HORIZON * MAX_WIDTH];
  float candidate_v[MODELS][HORIZON * MAX_WIDTH];
  uint32_t draft_tokens[HORIZON];
  float draft_logits[HORIZON * VOCAB];
  float target_logits[(HORIZON + 1) * VOCAB];
  float tail_k[MODELS][MAX_WIDTH];
  float tail_v[MODELS][MAX_WIDTH];
  uint32_t expected_prefix[MAX_TOKENS];
  uint32_t parent_len;
  uint32_t expected_tail_pos;
  uint32_t expected_tail_token;
  uint32_t callback_calls;
  int32_t callback_status;
  int bad_tail_shape;
  int nan_tail_kv;
} fixture;

static void produce_kv(size_t model, uint32_t token, uint32_t pos, size_t width,
                       float *keys, float *values) {
  for (size_t i = 0; i < width; ++i) {
    keys[i] = (float)(model * 4096u + token * 64u + pos * 4u + i) * 0.25f + 0.125f;
    values[i] = -keys[i] - 0.0625f;
  }
}

static int check_sequence_kv(const et_paged_kv_pool *pool, uint32_t seq, size_t model,
                             const uint32_t *tokens, uint32_t count) {
  et_paged_kv_config cfg;
  uint32_t len;
  CHECK(et_paged_kv_config_get(pool, &cfg) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_len(pool, seq, &len) == ET_PAGED_KV_OK);
  CHECK(len == count);
  for (uint32_t pos = 0; pos < count; ++pos) {
    float expected_k[MAX_WIDTH], expected_v[MAX_WIDTH];
    produce_kv(model, tokens[pos], pos,
               (size_t)cfg.num_layers * cfg.num_kv_heads * cfg.head_dim, expected_k,
               expected_v);
    for (uint32_t layer = 0; layer < cfg.num_layers; ++layer) {
      for (uint32_t head = 0; head < cfg.num_kv_heads; ++head) {
        float keys[MAX_WIDTH], values[MAX_WIDTH];
        const size_t offset = (layer * cfg.num_kv_heads + head) * cfg.head_dim;
        CHECK(et_paged_kv_read_token(pool, seq, pos, layer, head, keys, values) ==
              ET_PAGED_KV_OK);
        CHECK(memcmp(keys, expected_k + offset, cfg.head_dim * sizeof(float)) == 0);
        CHECK(memcmp(values, expected_v + offset, cfg.head_dim * sizeof(float)) == 0);
      }
    }
  }
  return 0;
}

static int check_sequences_bitwise_equal(const et_paged_kv_pool *a_pool, uint32_t a_seq,
                                         const et_paged_kv_pool *b_pool,
                                         uint32_t b_seq) {
  et_paged_kv_config cfg_a, cfg_b;
  uint32_t len_a, len_b;
  CHECK(et_paged_kv_config_get(a_pool, &cfg_a) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_config_get(b_pool, &cfg_b) == ET_PAGED_KV_OK);
  CHECK(cfg_a.num_layers == cfg_b.num_layers &&
        cfg_a.num_kv_heads == cfg_b.num_kv_heads && cfg_a.head_dim == cfg_b.head_dim);
  CHECK(et_paged_kv_seq_len(a_pool, a_seq, &len_a) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_len(b_pool, b_seq, &len_b) == ET_PAGED_KV_OK);
  CHECK(len_a == len_b);
  for (uint32_t pos = 0; pos < len_a; ++pos) {
    for (uint32_t layer = 0; layer < cfg_a.num_layers; ++layer) {
      for (uint32_t head = 0; head < cfg_a.num_kv_heads; ++head) {
        float ka[MAX_WIDTH], va[MAX_WIDTH], kb[MAX_WIDTH], vb[MAX_WIDTH];
        CHECK(et_paged_kv_read_token(a_pool, a_seq, pos, layer, head, ka, va) ==
              ET_PAGED_KV_OK);
        CHECK(et_paged_kv_read_token(b_pool, b_seq, pos, layer, head, kb, vb) ==
              ET_PAGED_KV_OK);
        CHECK(memcmp(ka, kb, cfg_a.head_dim * sizeof(float)) == 0);
        CHECK(memcmp(va, vb, cfg_a.head_dim * sizeof(float)) == 0);
      }
    }
  }
  return 0;
}

static int32_t recompute(void *context, uint32_t token, uint32_t position,
                         et_spec_paged_round_prefix_v1 draft,
                         et_spec_paged_round_prefix_v1 target,
                         et_spec_paged_kv_span_v1 *out_draft,
                         et_spec_paged_kv_span_v1 *out_target) {
  fixture *f = context;
  const et_spec_paged_round_prefix_v1 views[MODELS] = {draft, target};
  ++f->callback_calls;
  CHECK(position == f->expected_tail_pos && position < MAX_TOKENS);
  CHECK(token == f->expected_tail_token);
  for (size_t i = 0; i < MODELS; ++i) {
    CHECK(views[i].pool == f->pool[i] && views[i].seq_id != f->parent[i]);
    CHECK(check_sequence_kv(views[i].pool, views[i].seq_id, i, f->expected_prefix,
                            position) == 0);
    produce_kv(i, token, position, f->width[i], f->tail_k[i], f->tail_v[i]);
  }
  if (f->nan_tail_kv)
    f->tail_v[TARGET][f->width[TARGET] - 1u] = NAN;
  *out_draft =
      (et_spec_paged_kv_span_v1){f->tail_k[DRAFT], f->tail_v[DRAFT], f->width[DRAFT]};
  *out_target = (et_spec_paged_kv_span_v1){f->tail_k[TARGET], f->tail_v[TARGET],
                                           f->width[TARGET] - (f->bad_tail_shape != 0)};
  return f->callback_status;
}

static void refresh_candidate_kv(fixture *f) {
  for (size_t i = 0; i < MODELS; ++i) {
    for (uint32_t j = 0; j < HORIZON; ++j) {
      const size_t offset = j * f->width[i];
      produce_kv(i, f->draft_tokens[j], f->parent_len + j, f->width[i],
                 f->candidate_k[i] + offset, f->candidate_v[i] + offset);
    }
  }
}

static int init_fixture(fixture *f, uint32_t target_blocks) {
  const et_paged_kv_config cfg[MODELS] = {
      {BLOCKS, 1u, 1u, BLOCK_SIZE, DRAFT_WIDTH, 4u, BLOCKS, 0u},
      {target_blocks, 2u, 2u, BLOCK_SIZE, 1u, 3u, target_blocks, 0u}};
  const et_paged_kv_config ref_cfg[MODELS] = {
      {BLOCKS, 1u, 1u, BLOCK_SIZE, DRAFT_WIDTH, 4u, BLOCKS, 0u},
      {BLOCKS, 2u, 2u, BLOCK_SIZE, 1u, 4u, BLOCKS, 0u}};
  et_spec_paged_round_model_v1 *models[MODELS] = {&f->request.draft,
                                                  &f->request.target};
  uint8_t prefix_hash[ET_PAGED_KV_HASH_BYTES];
  CHECK(et_paged_kv_hash_token_block(NULL, prefix_tokens, BLOCK_SIZE, prefix_hash) ==
        ET_PAGED_KV_OK);

  f->parent_len = PREFIX;
  memcpy(f->draft_tokens, default_draft_tokens, sizeof default_draft_tokens);
  memcpy(f->expected_prefix, prefix_tokens, sizeof prefix_tokens);

  for (size_t i = 0; i < MODELS; ++i) {
    f->width[i] = (size_t)cfg[i].num_layers * cfg[i].num_kv_heads * cfg[i].head_dim;
    float *storage = i == DRAFT ? f->draft_storage : NULL;
    const size_t storage_count = i == DRAFT ? BLOCKS * DRAFT_BLOCK_FLOATS : 0u;
    CHECK(et_paged_kv_create(&cfg[i], storage, storage_count, &f->pool[i]) ==
          ET_PAGED_KV_OK);
    CHECK(et_paged_kv_create(&ref_cfg[i], NULL, 0u, &f->ref_pool[i]) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_alloc(f->pool[i], &f->parent[i]) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_alloc(f->ref_pool[i], &f->ref_parent[i]) == ET_PAGED_KV_OK);
    for (uint32_t pos = 0; pos < PREFIX; ++pos) {
      float keys[MAX_WIDTH], values[MAX_WIDTH];
      produce_kv(i, prefix_tokens[pos], pos, f->width[i], keys, values);
      CHECK(et_paged_kv_append_token(f->pool[i], f->parent[i], keys, values) ==
            ET_PAGED_KV_OK);
      CHECK(et_paged_kv_append_token(f->ref_pool[i], f->ref_parent[i], keys, values) ==
            ET_PAGED_KV_OK);
    }
    uint32_t blocks;
    CHECK(et_paged_kv_seq_block_table(f->pool[i], f->parent[i], f->parent_table[i], 2u,
                                      &blocks) == ET_PAGED_KV_OK &&
          blocks == 2u);
    CHECK(et_paged_kv_prefix_cache_register(f->pool[i], f->parent[i], 0u,
                                            prefix_hash) == ET_PAGED_KV_OK);
    *models[i] = (et_spec_paged_round_model_v1){
        f->pool[i],
        f->parent[i],
        {f->candidate_k[i], f->candidate_v[i], HORIZON * f->width[i]}};
  }
  refresh_candidate_kv(f);
  f->request.draft_tokens = f->draft_tokens;
  f->request.draft_logits = f->draft_logits;
  f->request.draft_logit_count = (size_t)HORIZON * VOCAB;
  f->request.target_logits = f->target_logits;
  f->request.target_logit_count = ((size_t)HORIZON + 1u) * VOCAB;
  f->request.horizon = HORIZON;
  f->request.vocab_size = VOCAB;
  f->request.sampling =
      (et_spec_sampling_params_v1){0.85, 0.9, 8u, ET_SPEC_NO_EOS};
  f->request.rng = (et_spec_rng_state_v1){UINT64_C(0x5eed123456789abc), 10u};
  f->request.recompute = recompute;
  f->request.context = f;
  return 0;
}

static void fill_peaked_row(float *row, uint32_t peak, float hi, float lo) {
  for (uint32_t v = 0; v < VOCAB; ++v)
    row[v] = (v == peak) ? hi : lo;
}

static void fill_stochastic_logits(fixture *f) {
  /* Multi-modal non-degenerate draft & target distributions where
   * p(x_i) < q(x_i) on draft tokens so SplitMix64 drives both accept and
   * reject paths depending on seed/counter, with distinct residual support. */
  for (uint32_t r = 0; r < HORIZON; ++r) {
    float *q = f->draft_logits + (size_t)r * VOCAB;
    float *p = f->target_logits + (size_t)r * VOCAB;
    for (uint32_t v = 0; v < VOCAB; ++v) {
      q[v] = -3.0f + 0.1f * (float)((v + r) % 5u);
      p[v] = -3.0f + 0.1f * (float)((v + 2u * r + 1u) % 5u);
    }
    const uint32_t dt = f->draft_tokens[r];
    q[dt] = 2.4f;
    q[(dt + 1u) % VOCAB] = 1.2f;
    q[(dt + 2u) % VOCAB] = 0.5f;
    p[dt] = 1.6f;
    p[(dt + 3u) % VOCAB] = 1.9f;
    p[(dt + 4u) % VOCAB] = 1.4f;
    p[(dt + 5u) % VOCAB] = 0.9f;
  }
  float *bonus = f->target_logits + (size_t)HORIZON * VOCAB;
  for (uint32_t v = 0; v < VOCAB; ++v)
    bonus[v] = -2.5f + 0.15f * (float)(v % 7u);
  bonus[7u] = 2.1f;
  bonus[11u] = 1.8f;
  bonus[13u] = 1.3f;
}

static int check_refs(const et_paged_kv_pool *pool, const uint32_t *ids, uint32_t count,
                      uint32_t registered) {
  et_paged_kv_stats stats;
  uint32_t refs[BLOCKS] = {0};
  uint32_t used = 0, shared = 0;
  CHECK(et_paged_kv_stats_get(pool, &stats) == ET_PAGED_KV_OK);
  CHECK(stats.active_seqs == count && stats.prefix_cached_blocks == registered);
  CHECK(stats.total_blocks <= BLOCKS);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t table[BLOCKS], blocks;
    CHECK(et_paged_kv_seq_block_table(pool, ids[i], table, BLOCKS, &blocks) ==
          ET_PAGED_KV_OK);
    for (uint32_t j = 0; j < blocks; ++j) {
      CHECK(table[j] < stats.total_blocks);
      ++refs[table[j]];
    }
  }
  for (uint32_t i = 0; i < stats.total_blocks; ++i) {
    uint32_t actual;
    CHECK(et_paged_kv_block_refcount(pool, i, &actual) == ET_PAGED_KV_OK);
    CHECK(actual == refs[i]);
    used += actual != 0u;
    shared += actual > 1u;
  }
  CHECK(stats.used_blocks == used && stats.free_blocks == stats.total_blocks - used);
  CHECK(stats.shared_blocks == shared);
  return 0;
}

static int check_parent(const fixture *f, size_t model) {
  uint32_t actual[2], blocks;
  CHECK(et_paged_kv_seq_block_table(f->pool[model], f->parent[model], actual, 2u,
                                    &blocks) == ET_PAGED_KV_OK &&
        blocks == 2u);
  CHECK(memcmp(actual, f->parent_table[model], sizeof actual) == 0);
  CHECK(check_sequence_kv(f->pool[model], f->parent[model], model, prefix_tokens,
                          PREFIX) == 0);
  return 0;
}

static int cleanup(fixture *f) {
  for (size_t i = 0; i < MODELS; ++i) {
    CHECK(et_paged_kv_seq_free(f->pool[i], f->parent[i]) == ET_PAGED_KV_OK);
    CHECK(check_refs(f->pool[i], NULL, 0u, 0u) == 0);
    et_paged_kv_destroy(f->pool[i]);
    CHECK(et_paged_kv_seq_free(f->ref_pool[i], f->ref_parent[i]) == ET_PAGED_KV_OK);
    et_paged_kv_destroy(f->ref_pool[i]);
  }
  return 0;
}

/* Run standalone SPEC5 + PKV5 reference replay and assert bitwise parity with
 * et_spec_paged_round_stochastic_v1 across tokens, verification metadata
 * (rng_draws, next_rng), and both models' child K/V pages. */
static int run_and_verify_parity(fixture *f, et_spec_verify_result_v1 *out_verify) {
  uint32_t ref_tokens[ET_SPEC_MAX_HORIZON + 1u] = {0};
  et_spec_verify_result_v1 ref_verify = {0};
  CHECK(et_spec_verify_sample_v1(
            f->request.draft_tokens, f->request.draft_logits, f->request.target_logits,
            f->request.horizon, f->request.vocab_size, &f->request.sampling,
            &f->request.rng, ref_tokens, ET_SPEC_MAX_HORIZON + 1u,
            &ref_verify) == ET_SPEC_OK);

  /* Prepare expected prefix + tail for callback inspection. */
  memcpy(f->expected_prefix + f->parent_len, f->draft_tokens,
         ref_verify.accepted_count * sizeof(uint32_t));
  f->expected_tail_pos = f->parent_len + ref_verify.accepted_count;
  if (ref_verify.emitted_count > ref_verify.accepted_count)
    f->expected_tail_token = ref_tokens[ref_verify.accepted_count];

  /* Standalone PKV5 reference replay. */
  uint32_t ref_children[MODELS];
  for (size_t i = 0; i < MODELS; ++i) {
    CHECK(et_paged_kv_seq_fork(f->ref_pool[i], f->ref_parent[i], &ref_children[i]) ==
          ET_PAGED_KV_OK);
    CHECK(et_paged_kv_append_tokens(f->ref_pool[i], ref_children[i], HORIZON,
                                    f->candidate_k[i], f->candidate_v[i]) ==
          ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_truncate(f->ref_pool[i], ref_children[i],
                                   f->parent_len + ref_verify.accepted_count) ==
          ET_PAGED_KV_OK);
    if (ref_verify.emitted_count > ref_verify.accepted_count) {
      float tk[MAX_WIDTH], tv[MAX_WIDTH];
      produce_kv(i, ref_tokens[ref_verify.accepted_count],
                 f->parent_len + ref_verify.accepted_count, f->width[i], tk, tv);
      CHECK(et_paged_kv_append_token(f->ref_pool[i], ref_children[i], tk, tv) ==
            ET_PAGED_KV_OK);
    }
  }

  const uint32_t calls_before = f->callback_calls;
  const et_spec_rng_state_v1 rng_before = f->request.rng;
  et_spec_paged_round_result_v1 result;
  memset(&result, 0x5a, sizeof result);
  et_spec_paged_round_status_v1 status =
      et_spec_paged_round_stochastic_v1(&f->request, &result);
  CHECK(status.kind == ET_SPEC_PAGED_ROUND_OK && status.code == 0);
  CHECK(memcmp(&f->request.rng, &rng_before, sizeof rng_before) == 0);
  CHECK(memcmp(&result.verification, &ref_verify, sizeof ref_verify) == 0);
  CHECK(memcmp(result.tokens, ref_tokens,
               ref_verify.emitted_count * sizeof(uint32_t)) == 0);
  for (uint32_t k = ref_verify.emitted_count; k <= ET_SPEC_MAX_HORIZON; ++k)
    CHECK(result.tokens[k] == 0u);
  CHECK(f->callback_calls ==
        calls_before + (ref_verify.emitted_count > ref_verify.accepted_count));

  const uint32_t children[MODELS] = {result.draft_seq_id, result.target_seq_id};
  for (size_t i = 0; i < MODELS; ++i) {
    const uint32_t ids[2] = {f->parent[i], children[i]};
    CHECK(ids[0] != ids[1]);
    CHECK(check_parent(f, i) == 0);
    CHECK(check_sequences_bitwise_equal(f->pool[i], children[i], f->ref_pool[i],
                                        ref_children[i]) == 0);
    uint32_t child_table[BLOCKS], blocks;
    CHECK(et_paged_kv_seq_block_table(f->pool[i], children[i], child_table, BLOCKS,
                                      &blocks) == ET_PAGED_KV_OK &&
          blocks >= 2u);
    CHECK(child_table[0] == f->parent_table[i][0]);
    CHECK(child_table[1] != f->parent_table[i][1]);
    CHECK(check_refs(f->pool[i], ids, 2u, 1u) == 0);
    CHECK(et_paged_kv_seq_free(f->pool[i], children[i]) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_free(f->ref_pool[i], ref_children[i]) == ET_PAGED_KV_OK);
    CHECK(check_parent(f, i) == 0);
    CHECK(check_refs(f->pool[i], &f->parent[i], 1u, 1u) == 0);
  }
  if (out_verify != NULL)
    *out_verify = result.verification;
  return 0;
}

static int check_failure(fixture *f, int32_t kind, int32_t code,
                         uint32_t callback_calls, const uint32_t *extra_target,
                         uint32_t extra_count) {
  et_spec_paged_round_result_v1 result;
  unsigned char initial[sizeof result];
  memset(&result, 0xa5, sizeof result);
  memcpy(initial, &result, sizeof initial);
  const et_spec_rng_state_v1 caller_rng = f->request.rng;
  const uint32_t calls_before = f->callback_calls;

  et_spec_paged_round_status_v1 status =
      et_spec_paged_round_stochastic_v1(&f->request, &result);
  CHECK(status.kind == kind && status.code == code);
  CHECK(memcmp(&result, initial, sizeof initial) == 0);
  CHECK(memcmp(&f->request.rng, &caller_rng, sizeof caller_rng) == 0);
  CHECK(f->callback_calls == calls_before + callback_calls);
  for (size_t i = 0; i < MODELS; ++i)
    CHECK(check_parent(f, i) == 0);
  CHECK(check_refs(f->pool[DRAFT], &f->parent[DRAFT], 1u, 1u) == 0);
  uint32_t target_ids[4] = {f->parent[TARGET]};
  for (uint32_t i = 0; i < extra_count; ++i)
    target_ids[i + 1u] = extra_target[i];
  CHECK(check_refs(f->pool[TARGET], target_ids, 1u + extra_count, 1u) == 0);
  return 0;
}

static int test_reference_parity_and_paths(void) {
  fixture f = {0};
  CHECK(init_fixture(&f, BLOCKS) == 0);

  /* 1. Identical distributions (q == p): guaranteed full accept + bonus. */
  fill_stochastic_logits(&f);
  memcpy(f.target_logits, f.draft_logits, (size_t)HORIZON * VOCAB * sizeof(float));
  f.request.sampling =
      (et_spec_sampling_params_v1){0.8, 0.9, 8u, ET_SPEC_NO_EOS};
  f.request.rng = (et_spec_rng_state_v1){UINT64_C(0x1111222233334444), 0u};
  et_spec_verify_result_v1 v = {0};
  CHECK(run_and_verify_parity(&f, &v) == 0);
  CHECK(v.accepted_count == HORIZON && v.emitted_count == HORIZON + 1u &&
        v.rejected == 0u && v.eos_hit == 0u && v.rng_draws == HORIZON + 1u &&
        v.next_rng.seed == f.request.rng.seed &&
        v.next_rng.counter == HORIZON + 1u);

  /* 2. Stochastic q != p: find and test first-position reject, mid-horizon
   * reject, and full accept + bonus paths with non-trivial temp/top_k/top_p. */
  fill_stochastic_logits(&f);
  f.request.sampling =
      (et_spec_sampling_params_v1){0.9, 0.85, 6u, ET_SPEC_NO_EOS};
  int saw_first_reject = 0, saw_mid_reject = 0, saw_full_bonus = 0;
  for (uint64_t c = 0; c < 256u && !(saw_first_reject && saw_mid_reject && saw_full_bonus);
       ++c) {
    f.request.rng = (et_spec_rng_state_v1){UINT64_C(0x9abcdef012345678), c * 8u};
    CHECK(run_and_verify_parity(&f, &v) == 0);
    if (v.rejected && v.accepted_count == 0u)
      saw_first_reject = 1;
    else if (v.rejected && v.accepted_count > 0u && v.accepted_count < HORIZON)
      saw_mid_reject = 1;
    else if (!v.rejected && v.accepted_count == HORIZON &&
             v.emitted_count == HORIZON + 1u)
      saw_full_bonus = 1;
  }
  CHECK(saw_first_reject && saw_mid_reject && saw_full_bonus);

  /* 3. Draft EOS accepted: recompute omitted (NULL) and never invoked. */
  fill_stochastic_logits(&f);
  memcpy(f.target_logits, f.draft_logits, (size_t)HORIZON * VOCAB * sizeof(float));
  f.request.sampling =
      (et_spec_sampling_params_v1){0.75, 0.95, 10u, f.draft_tokens[1]};
  f.request.rng = (et_spec_rng_state_v1){UINT64_C(0x42424242), 5u};
  f.request.recompute = NULL;
  CHECK(run_and_verify_parity(&f, &v) == 0);
  CHECK(v.accepted_count == 2u && v.emitted_count == 2u && v.rejected == 0u &&
        v.eos_hit == 1u && v.rng_draws == 2u && v.next_rng.counter == 7u);
  f.request.recompute = recompute;

  /* 4. EOS emitted as rejection correction (disjoint support p(x_0) == 0). */
  for (uint32_t r = 0; r < HORIZON; ++r) {
    fill_peaked_row(f.draft_logits + (size_t)r * VOCAB, f.draft_tokens[r], 10.0f,
                    -10.0f);
    fill_peaked_row(f.target_logits + (size_t)r * VOCAB, 9u, 10.0f, -10.0f);
  }
  fill_peaked_row(f.target_logits + (size_t)HORIZON * VOCAB, 7u, 10.0f, -10.0f);
  f.request.sampling = (et_spec_sampling_params_v1){1.0, 1.0, 1u, 9u};
  f.request.rng = (et_spec_rng_state_v1){UINT64_C(0x7777), 100u};
  CHECK(run_and_verify_parity(&f, &v) == 0);
  CHECK(v.accepted_count == 0u && v.emitted_count == 1u && v.rejected == 1u &&
        v.eos_hit == 1u && v.rng_draws == 2u && v.next_rng.counter == 102u);

  /* 5. EOS emitted as bonus token. */
  for (uint32_t r = 0; r < HORIZON; ++r) {
    fill_peaked_row(f.draft_logits + (size_t)r * VOCAB, f.draft_tokens[r], 10.0f,
                    -10.0f);
    fill_peaked_row(f.target_logits + (size_t)r * VOCAB, f.draft_tokens[r], 10.0f,
                    -10.0f);
  }
  fill_peaked_row(f.target_logits + (size_t)HORIZON * VOCAB, 7u, 10.0f, -10.0f);
  f.request.sampling = (et_spec_sampling_params_v1){1.0, 1.0, 1u, 7u};
  f.request.rng = (et_spec_rng_state_v1){UINT64_C(0x8888), 200u};
  CHECK(run_and_verify_parity(&f, &v) == 0);
  CHECK(v.accepted_count == HORIZON && v.emitted_count == HORIZON + 1u &&
        v.rejected == 0u && v.eos_hit == 1u && v.rng_draws == HORIZON + 1u &&
        v.next_rng.counter == 200u + HORIZON + 1u);

  /* 6. Greedy limit temperature == +0.0 through stochastic endpoint. */
  f.request.sampling =
      (et_spec_sampling_params_v1){0.0, 1.0, VOCAB, ET_SPEC_NO_EOS};
  f.request.rng = (et_spec_rng_state_v1){UINT64_C(0x9999), 300u};
  CHECK(run_and_verify_parity(&f, &v) == 0);
  CHECK(v.accepted_count == HORIZON && v.emitted_count == HORIZON + 1u &&
        v.rejected == 0u && v.eos_hit == 0u && v.rng_draws == HORIZON + 1u);

  CHECK(cleanup(&f) == 0);
  return 0;
}

static int test_chained_multi_round_parity(void) {
  fixture f = {0};
  CHECK(init_fixture(&f, BLOCKS) == 0);
  fill_stochastic_logits(&f);
  f.request.sampling =
      (et_spec_sampling_params_v1){0.85, 0.9, 6u, ET_SPEC_NO_EOS};
  f.request.rng = (et_spec_rng_state_v1){UINT64_C(0xcafe0123456789ab), 17u};

  const uint32_t initial_parent[MODELS] = {f.parent[DRAFT], f.parent[TARGET]};

  /* Round 1: execute both SUT and standalone reference without freeing child. */
  uint32_t ref_tok1[ET_SPEC_MAX_HORIZON + 1u] = {0};
  et_spec_verify_result_v1 ref_v1 = {0};
  CHECK(et_spec_verify_sample_v1(
            f.request.draft_tokens, f.request.draft_logits, f.request.target_logits,
            HORIZON, VOCAB, &f.request.sampling, &f.request.rng, ref_tok1,
            ET_SPEC_MAX_HORIZON + 1u, &ref_v1) == ET_SPEC_OK);
  CHECK(ref_v1.emitted_count > ref_v1.accepted_count);
  memcpy(f.expected_prefix + f.parent_len, f.draft_tokens,
         ref_v1.accepted_count * sizeof(uint32_t));
  f.expected_tail_pos = f.parent_len + ref_v1.accepted_count;
  f.expected_tail_token = ref_tok1[ref_v1.accepted_count];

  et_spec_paged_round_result_v1 r1;
  et_spec_paged_round_status_v1 s1 =
      et_spec_paged_round_stochastic_v1(&f.request, &r1);
  CHECK(s1.kind == ET_SPEC_PAGED_ROUND_OK && s1.code == 0);
  CHECK(memcmp(&r1.verification, &ref_v1, sizeof ref_v1) == 0);
  CHECK(memcmp(r1.tokens, ref_tok1, ref_v1.emitted_count * sizeof(uint32_t)) == 0);

  uint32_t ref_child1[MODELS];
  for (size_t i = 0; i < MODELS; ++i) {
    CHECK(et_paged_kv_seq_fork(f.ref_pool[i], f.ref_parent[i], &ref_child1[i]) ==
          ET_PAGED_KV_OK);
    CHECK(et_paged_kv_append_tokens(f.ref_pool[i], ref_child1[i], HORIZON,
                                    f.candidate_k[i], f.candidate_v[i]) ==
          ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_truncate(f.ref_pool[i], ref_child1[i],
                                   f.parent_len + ref_v1.accepted_count) ==
          ET_PAGED_KV_OK);
    if (ref_v1.emitted_count > ref_v1.accepted_count) {
      float tk[MAX_WIDTH], tv[MAX_WIDTH];
      produce_kv(i, ref_tok1[ref_v1.accepted_count],
                 f.parent_len + ref_v1.accepted_count, f.width[i], tk, tv);
      CHECK(et_paged_kv_append_token(f.ref_pool[i], ref_child1[i], tk, tv) ==
            ET_PAGED_KV_OK);
    }
  }

  /* Advance parent to Round 1 children and chain next_rng into Round 2. */
  memcpy(f.expected_prefix + f.parent_len, r1.tokens,
         r1.verification.emitted_count * sizeof(uint32_t));
  f.parent_len += r1.verification.emitted_count;
  f.parent[DRAFT] = r1.draft_seq_id;
  f.parent[TARGET] = r1.target_seq_id;
  f.request.draft.parent_seq_id = r1.draft_seq_id;
  f.request.target.parent_seq_id = r1.target_seq_id;
  f.request.rng = r1.verification.next_rng;
  f.draft_tokens[0] = 8u;
  f.draft_tokens[1] = 10u;
  f.draft_tokens[2] = 12u;
  refresh_candidate_kv(&f);
  fill_stochastic_logits(&f);

  uint32_t ref_tok2[ET_SPEC_MAX_HORIZON + 1u] = {0};
  et_spec_verify_result_v1 ref_v2 = {0};
  CHECK(et_spec_verify_sample_v1(
            f.request.draft_tokens, f.request.draft_logits, f.request.target_logits,
            HORIZON, VOCAB, &f.request.sampling, &f.request.rng, ref_tok2,
            ET_SPEC_MAX_HORIZON + 1u, &ref_v2) == ET_SPEC_OK);
  CHECK(ref_v2.emitted_count > ref_v2.accepted_count);
  memcpy(f.expected_prefix + f.parent_len, f.draft_tokens,
         ref_v2.accepted_count * sizeof(uint32_t));
  f.expected_tail_pos = f.parent_len + ref_v2.accepted_count;
  f.expected_tail_token = ref_tok2[ref_v2.accepted_count];

  et_spec_paged_round_result_v1 r2;
  et_spec_paged_round_status_v1 s2 =
      et_spec_paged_round_stochastic_v1(&f.request, &r2);
  CHECK(s2.kind == ET_SPEC_PAGED_ROUND_OK && s2.code == 0);
  CHECK(memcmp(&r2.verification, &ref_v2, sizeof ref_v2) == 0);
  CHECK(r2.verification.next_rng.counter ==
        17u + r1.verification.rng_draws + r2.verification.rng_draws);
  CHECK(memcmp(r2.tokens, ref_tok2, ref_v2.emitted_count * sizeof(uint32_t)) == 0);

  uint32_t ref_child2[MODELS];
  const uint32_t sut_child2[MODELS] = {r2.draft_seq_id, r2.target_seq_id};
  for (size_t i = 0; i < MODELS; ++i) {
    CHECK(et_paged_kv_seq_fork(f.ref_pool[i], ref_child1[i], &ref_child2[i]) ==
          ET_PAGED_KV_OK);
    CHECK(et_paged_kv_append_tokens(f.ref_pool[i], ref_child2[i], HORIZON,
                                    f.candidate_k[i], f.candidate_v[i]) ==
          ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_truncate(f.ref_pool[i], ref_child2[i],
                                   f.parent_len + ref_v2.accepted_count) ==
          ET_PAGED_KV_OK);
    if (ref_v2.emitted_count > ref_v2.accepted_count) {
      float tk[MAX_WIDTH], tv[MAX_WIDTH];
      produce_kv(i, ref_tok2[ref_v2.accepted_count],
                 f.parent_len + ref_v2.accepted_count, f.width[i], tk, tv);
      CHECK(et_paged_kv_append_token(f.ref_pool[i], ref_child2[i], tk, tv) ==
            ET_PAGED_KV_OK);
    }
    CHECK(check_sequences_bitwise_equal(f.pool[i], sut_child2[i], f.ref_pool[i],
                                        ref_child2[i]) == 0);
    /* Free Round 2 child, Round 1 child, and initial parent cleanly. */
    CHECK(et_paged_kv_seq_free(f.pool[i], sut_child2[i]) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_free(f.pool[i], f.parent[i]) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_free(f.pool[i], initial_parent[i]) == ET_PAGED_KV_OK);
    CHECK(check_refs(f.pool[i], NULL, 0u, 0u) == 0);
    et_paged_kv_destroy(f.pool[i]);

    CHECK(et_paged_kv_seq_free(f.ref_pool[i], ref_child2[i]) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_free(f.ref_pool[i], ref_child1[i]) == ET_PAGED_KV_OK);
    CHECK(et_paged_kv_seq_free(f.ref_pool[i], f.ref_parent[i]) == ET_PAGED_KV_OK);
    et_paged_kv_destroy(f.ref_pool[i]);
  }
  return 0;
}

static int test_invalid_sampling_and_logits_rollback(void) {
  fixture f = {0};
  CHECK(init_fixture(&f, BLOCKS) == 0);
  fill_stochastic_logits(&f);

  /* Null request / out. */
  et_spec_paged_round_result_v1 sentinel;
  unsigned char initial[sizeof sentinel];
  memset(&sentinel, 0xa5, sizeof sentinel);
  memcpy(initial, &sentinel, sizeof initial);
  et_spec_paged_round_status_v1 st =
      et_spec_paged_round_stochastic_v1(NULL, &sentinel);
  CHECK(st.kind == ET_SPEC_PAGED_ROUND_ERR_ARGUMENT && st.code == 0);
  CHECK(memcmp(&sentinel, initial, sizeof initial) == 0);
  st = et_spec_paged_round_stochastic_v1(&f.request, NULL);
  CHECK(st.kind == ET_SPEC_PAGED_ROUND_ERR_ARGUMENT && st.code == 0);

  /* Pool argument & prefix length checks. */
  f.request.draft.pool = NULL;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_ARGUMENT, 0, 0u, NULL, 0u) == 0);
  f.request.draft.pool = f.pool[DRAFT];
  f.request.target.pool = f.pool[DRAFT];
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_ARGUMENT, 0, 0u, NULL, 0u) == 0);
  f.request.target.pool = f.pool[TARGET];

  uint32_t empty;
  CHECK(et_paged_kv_seq_alloc(f.pool[TARGET], &empty) == ET_PAGED_KV_OK);
  f.request.target.parent_seq_id = empty;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_PREFIX_LENGTH, 0, 0u, &empty, 1u) ==
        0);
  f.request.target.parent_seq_id = f.parent[TARGET];
  CHECK(et_paged_kv_seq_free(f.pool[TARGET], empty) == ET_PAGED_KV_OK);

  /* Horizon, vocab, logit count, and RNG counter overflow bounds. */
  f.request.horizon = 0u;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_BOUNDS, 0u, NULL,
                      0u) == 0);
  f.request.horizon = ET_SPEC_MAX_HORIZON + 1u;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_BOUNDS, 0u, NULL,
                      0u) == 0);
  f.request.horizon = HORIZON;

  f.request.vocab_size = 1u;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_BOUNDS, 0u, NULL,
                      0u) == 0);
  f.request.vocab_size = ET_SPEC_MAX_VOCAB + 1u;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_BOUNDS, 0u, NULL,
                      0u) == 0);
  f.request.vocab_size = VOCAB;

  --f.request.draft_logit_count;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_BOUNDS, 0u, NULL,
                      0u) == 0);
  ++f.request.draft_logit_count;
  --f.request.target_logit_count;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_BOUNDS, 0u, NULL,
                      0u) == 0);
  ++f.request.target_logit_count;

  const et_spec_rng_state_v1 saved_rng = f.request.rng;
  f.request.rng.counter = UINT64_MAX - HORIZON;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_BOUNDS, 0u, NULL,
                      0u) == 0);
  f.request.rng = saved_rng;

  /* Null pointers, aliasing, and out-of-range tokens. */
  f.request.draft_logits = NULL;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NULL, 0u, NULL,
                      0u) == 0);
  f.request.draft_logits = f.target_logits; /* alias with target_logits */
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_ALIAS, 0u, NULL,
                      0u) == 0);
  f.request.draft_logits = f.draft_logits;
  f.request.target_logits = NULL;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NULL, 0u, NULL,
                      0u) == 0);
  f.request.target_logits = f.target_logits;
  f.request.draft_tokens = NULL;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NULL, 0u, NULL,
                      0u) == 0);
  f.request.draft_tokens = f.draft_tokens;

  const uint32_t saved_tok = f.draft_tokens[HORIZON - 1u];
  f.draft_tokens[HORIZON - 1u] = VOCAB;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_TOKEN_RANGE, 0u,
                      NULL, 0u) == 0);
  f.draft_tokens[HORIZON - 1u] = saved_tok;

  const et_spec_sampling_params_v1 saved_params = f.request.sampling;
  f.request.sampling.eos_token_id = VOCAB;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_TOKEN_RANGE, 0u,
                      NULL, 0u) == 0);

  /* Invalid sampling parameters: temp < 0, -0.0, NaN/Inf; top_p <= 0, -0.0, > 1,
   * NaN/Inf; top_k == 0, top_k > vocab. */
  f.request.sampling = saved_params;
  f.request.sampling.temperature = -0.5;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_PARAM, 0u, NULL,
                      0u) == 0);
  f.request.sampling.temperature = copysign(0.0, -1.0);
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_PARAM, 0u, NULL,
                      0u) == 0);
  f.request.sampling.temperature = (double)NAN;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NONFINITE, 0u,
                      NULL, 0u) == 0);
  f.request.sampling.temperature = (double)INFINITY;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NONFINITE, 0u,
                      NULL, 0u) == 0);
  f.request.sampling.temperature = -(double)INFINITY;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NONFINITE, 0u,
                      NULL, 0u) == 0);
  f.request.sampling.temperature = DBL_MIN; /* scaled (z - max) / DBL_MIN -> -Inf */
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NONFINITE, 0u,
                      NULL, 0u) == 0);

  f.request.sampling = saved_params;
  f.request.sampling.top_p = 0.0;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_PARAM, 0u, NULL,
                      0u) == 0);
  f.request.sampling.top_p = copysign(0.0, -1.0);
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_PARAM, 0u, NULL,
                      0u) == 0);
  f.request.sampling.top_p = -0.25;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_PARAM, 0u, NULL,
                      0u) == 0);
  f.request.sampling.top_p = 1.0001;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_PARAM, 0u, NULL,
                      0u) == 0);
  f.request.sampling.top_p = (double)NAN;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NONFINITE, 0u,
                      NULL, 0u) == 0);
  f.request.sampling.top_p = (double)INFINITY;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NONFINITE, 0u,
                      NULL, 0u) == 0);

  f.request.sampling = saved_params;
  f.request.sampling.top_k = 0u;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_PARAM, 0u, NULL,
                      0u) == 0);
  f.request.sampling.top_k = VOCAB + 1u;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_PARAM, 0u, NULL,
                      0u) == 0);
  f.request.sampling = saved_params;

  /* Non-finite draft and target logits (including last/bonus rows). */
  const float bad_vals[3] = {NAN, INFINITY, -INFINITY};
  const size_t last_draft = (size_t)HORIZON * VOCAB - 1u;
  const size_t last_target = ((size_t)HORIZON + 1u) * VOCAB - 1u;
  for (size_t b = 0; b < 3u; ++b) {
    float orig = f.draft_logits[last_draft];
    f.draft_logits[last_draft] = bad_vals[b];
    CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NONFINITE, 0u,
                        NULL, 0u) == 0);
    f.draft_logits[last_draft] = orig;

    orig = f.target_logits[last_target];
    f.target_logits[last_target] = bad_vals[b];
    CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_VERIFY, ET_SPEC_ERR_NONFINITE, 0u,
                        NULL, 0u) == 0);
    f.target_logits[last_target] = orig;
  }

  /* Invalid parent sequence IDs and candidate K/V shapes. */
  f.request.draft.parent_seq_id = UINT32_MAX;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_DRAFT_CACHE,
                      ET_PAGED_KV_ERR_INVALID_SEQ, 0u, NULL, 0u) == 0);
  f.request.draft.parent_seq_id = f.parent[DRAFT];
  f.request.target.parent_seq_id = UINT32_MAX;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE,
                      ET_PAGED_KV_ERR_INVALID_SEQ, 0u, NULL, 0u) == 0);
  f.request.target.parent_seq_id = f.parent[TARGET];

  --f.request.draft.candidate_kv.element_count;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_DRAFT_CACHE, ET_PAGED_KV_ERR_SHAPE,
                      0u, NULL, 0u) == 0);
  ++f.request.draft.candidate_kv.element_count;
  --f.request.target.candidate_kv.element_count;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE, ET_PAGED_KV_ERR_SHAPE,
                      0u, NULL, 0u) == 0);
  ++f.request.target.candidate_kv.element_count;

  /* Non-finite candidate K/V on draft and target. */
  const size_t last_draft_kv = HORIZON * f.width[DRAFT] - 1u;
  float orig_kv = f.candidate_k[DRAFT][last_draft_kv];
  f.candidate_k[DRAFT][last_draft_kv] = NAN;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_DRAFT_CACHE,
                      ET_PAGED_KV_ERR_NONFINITE, 0u, NULL, 0u) == 0);
  f.candidate_k[DRAFT][last_draft_kv] = orig_kv;

  const size_t last_target_kv = HORIZON * f.width[TARGET] - 1u;
  orig_kv = f.candidate_v[TARGET][last_target_kv];
  f.candidate_v[TARGET][last_target_kv] = INFINITY;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE,
                      ET_PAGED_KV_ERR_NONFINITE, 0u, NULL, 0u) == 0);
  f.candidate_v[TARGET][last_target_kv] = orig_kv;

  /* Missing callback, callback error, bad tail shape, non-finite tail KV ->
   * prepare expected tail metadata so callback assertions pass cleanly. */
  uint32_t ref_tokens[ET_SPEC_MAX_HORIZON + 1u] = {0};
  et_spec_verify_result_v1 ref_v = {0};
  CHECK(et_spec_verify_sample_v1(
            f.request.draft_tokens, f.request.draft_logits, f.request.target_logits,
            HORIZON, VOCAB, &f.request.sampling, &f.request.rng, ref_tokens,
            ET_SPEC_MAX_HORIZON + 1u, &ref_v) == ET_SPEC_OK);
  CHECK(ref_v.emitted_count > ref_v.accepted_count);
  memcpy(f.expected_prefix + PREFIX, f.draft_tokens,
         ref_v.accepted_count * sizeof(uint32_t));
  f.expected_tail_pos = PREFIX + ref_v.accepted_count;
  f.expected_tail_token = ref_tokens[ref_v.accepted_count];

  f.request.recompute = NULL;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_ARGUMENT, 0, 0u, NULL, 0u) == 0);
  f.request.recompute = recompute;

  f.callback_status = -74;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_RECOMPUTE, -74, 1u, NULL, 0u) == 0);
  f.callback_status = 0;

  f.bad_tail_shape = 1;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE, ET_PAGED_KV_ERR_SHAPE,
                      1u, NULL, 0u) == 0);
  f.bad_tail_shape = 0;

  f.nan_tail_kv = 1;
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE,
                      ET_PAGED_KV_ERR_NONFINITE, 1u, NULL, 0u) == 0);
  f.nan_tail_kv = 0;

  /* Clean retry with untouched caller RNG and pools must match reference. */
  CHECK(run_and_verify_parity(&f, NULL) == 0);
  CHECK(cleanup(&f) == 0);
  return 0;
}

static int test_pool_exhaustion_rollback_and_retry(void) {
  fixture f = {0};
  uint32_t extra[2];
  CHECK(init_fixture(&f, 5u) == 0);
  /* Identical q == p forces full accept (3) + bonus (4th emitted token) so
   * staging consumes 2 blocks (CoW + new) and the bonus token requires 1 more
   * block on TARGET. */
  fill_stochastic_logits(&f);
  memcpy(f.target_logits, f.draft_logits, (size_t)HORIZON * VOCAB * sizeof(float));
  f.request.sampling =
      (et_spec_sampling_params_v1){0.8, 0.9, 8u, ET_SPEC_NO_EOS};
  f.request.rng = (et_spec_rng_state_v1){UINT64_C(0xdeadbeef12345678), 42u};

  uint32_t ref_tokens[ET_SPEC_MAX_HORIZON + 1u] = {0};
  et_spec_verify_result_v1 ref_v = {0};
  CHECK(et_spec_verify_sample_v1(
            f.request.draft_tokens, f.request.draft_logits, f.request.target_logits,
            HORIZON, VOCAB, &f.request.sampling, &f.request.rng, ref_tokens,
            ET_SPEC_MAX_HORIZON + 1u, &ref_v) == ET_SPEC_OK);
  CHECK(ref_v.accepted_count == HORIZON && ref_v.emitted_count == HORIZON + 1u);
  memcpy(f.expected_prefix + PREFIX, f.draft_tokens, HORIZON * sizeof(uint32_t));
  f.expected_tail_pos = PREFIX + HORIZON;
  f.expected_tail_token = ref_tokens[HORIZON];

  /* 1. Target sequence slot exhaustion (max_seqs = 3). */
  CHECK(et_paged_kv_seq_alloc(f.pool[TARGET], &extra[0]) == ET_PAGED_KV_OK);
  CHECK(et_paged_kv_seq_alloc(f.pool[TARGET], &extra[1]) == ET_PAGED_KV_OK);
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE,
                      ET_PAGED_KV_ERR_OOM_SEQS, 0u, extra, 2u) == 0);
  CHECK(et_paged_kv_seq_free(f.pool[TARGET], extra[1]) == ET_PAGED_KV_OK);

  /* 2. Late target block exhaustion on bonus append after draft tail append
   * already succeeded. */
  float keys[MAX_WIDTH], values[MAX_WIDTH];
  produce_kv(TARGET, 12u, 0u, f.width[TARGET], keys, values);
  CHECK(et_paged_kv_append_token(f.pool[TARGET], extra[0], keys, values) ==
        ET_PAGED_KV_OK);
  CHECK(check_failure(&f, ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE,
                      ET_PAGED_KV_ERR_OOM_BLOCKS, 1u, extra, 1u) == 0);

  uint32_t discarded_bonus_blocks = 0u;
  for (uint32_t b = 0; b < BLOCKS; ++b) {
    const float *block = f.draft_storage + b * DRAFT_BLOCK_FLOATS;
    if (memcmp(block, f.tail_k[DRAFT], DRAFT_WIDTH * sizeof(float)) == 0 &&
        memcmp(block + BLOCK_SIZE * DRAFT_WIDTH, f.tail_v[DRAFT],
               DRAFT_WIDTH * sizeof(float)) == 0) {
      uint32_t refs;
      CHECK(et_paged_kv_block_refcount(f.pool[DRAFT], b, &refs) == ET_PAGED_KV_OK);
      CHECK(refs == 0u);
      ++discarded_bonus_blocks;
    }
  }
  CHECK(discarded_bonus_blocks == 1u);
  uint32_t extra_token = 12u;
  CHECK(check_sequence_kv(f.pool[TARGET], extra[0], TARGET, &extra_token, 1u) == 0);
  CHECK(et_paged_kv_seq_free(f.pool[TARGET], extra[0]) == ET_PAGED_KV_OK);

  /* Retry with untouched RNG and freed block succeeds with exact parity. */
  CHECK(run_and_verify_parity(&f, NULL) == 0);
  CHECK(cleanup(&f) == 0);

  /* 3. Early target staging block exhaustion (3 blocks total, parent uses 2). */
  fixture short_pool = {0};
  CHECK(init_fixture(&short_pool, 3u) == 0);
  fill_stochastic_logits(&short_pool);
  CHECK(check_failure(&short_pool, ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE,
                      ET_PAGED_KV_ERR_OOM_BLOCKS, 0u, NULL, 0u) == 0);
  CHECK(cleanup(&short_pool) == 0);
  return 0;
}

int main(void) {
  CHECK(test_reference_parity_and_paths() == 0);
  CHECK(test_chained_multi_round_parity() == 0);
  CHECK(test_invalid_sampling_and_logits_rollback() == 0);
  CHECK(test_pool_exhaustion_rollback_and_retry() == 0);
  puts("SPEC_PAGED_ROUND stochastic parity, EOS, negative validation, rollback and retry: PASS");
  return 0;
}
