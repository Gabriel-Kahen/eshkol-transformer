#include "beam_search_eshkol_bridge.h"
#include "constrained_beam_eshkol_bridge.h"

#include <assert.h>
#include <fenv.h>
#include <inttypes.h>
#include <math.h>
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
    fprintf(stderr, "unexpected malloc(%zu) during constrained beam step\n",
            size);
    abort();
  }
  return __real_malloc(size);
}

void *__wrap_calloc(size_t nmemb, size_t size) {
  if (g_forbid_alloc) {
    fprintf(stderr,
            "unexpected calloc(%zu, %zu) during constrained beam step\n", nmemb,
            size);
    abort();
  }
  return __real_calloc(nmemb, size);
}

void *__wrap_realloc(void *ptr, size_t size) {
  if (g_forbid_alloc) {
    fprintf(stderr, "unexpected realloc(%zu) during constrained beam step\n",
            size);
    abort();
  }
  return __real_realloc(ptr, size);
}

void __wrap_free(void *ptr) {
  if (g_forbid_alloc) {
    fprintf(stderr, "unexpected free() during constrained beam step\n");
    abort();
  }
  __real_free(ptr);
}
#else
static int g_forbid_alloc = 0;
#endif

enum { EOS, A, B, C, X, AB, AC, V };

static const uint8_t k_vocab_bytes[] = {'a', 'b', 'c', 'x', 'a', 'b', 'a', 'c'};
static const uint32_t k_token_offsets[V] = {0, 0, 1, 2, 3, 4, 6};
static const uint32_t k_token_lens[V] = {0, 1, 1, 1, 1, 2, 2};
static const uint8_t k_choices_bytes[] = {'a', 'b', 'a', 'c'};
static const uint32_t k_choice_offsets[2] = {0, 2};
static const uint32_t k_choice_lens[2] = {2, 2};

static int64_t f64_bits(double v) {
  int64_t bits = 0;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

static et_beam_config_v1 make_cfg(uint32_t beams, uint32_t max_steps,
                                  double rep_penalty) {
  et_beam_config_v1 cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size = sizeof(cfg);
  cfg.num_beams = beams;
  cfg.vocab_size = V;
  cfg.eos_token_id = EOS;
  cfg.max_new_tokens = max_steps;
  cfg.length_penalty = 1.0;
  cfg.repetition_penalty = rep_penalty;
  return cfg;
}

static void emit_c_oracle(void) {
  /* Native C oracle for CROSS_ROW using et_constrained_beam_step_v1 directly. */
  const uint8_t *choices[] = {(const uint8_t *)"ab", (const uint8_t *)"ac"};
  const size_t clens[] = {2u, 2u};
  const uint8_t *tokens[] = {NULL,
                             (const uint8_t *)"a",
                             (const uint8_t *)"b",
                             (const uint8_t *)"c",
                             (const uint8_t *)"x",
                             (const uint8_t *)"ab",
                             (const uint8_t *)"ac"};
  const size_t tlens[] = {0u, 1u, 1u, 1u, 1u, 2u, 2u};

  et_cd_dfa *dfa = NULL;
  et_cd_vocab_index *idx = NULL;
  assert(et_cd_dfa_compile_literal_choices(choices, clens, 2u, &dfa) ==
         ET_CD_OK);
  assert(et_cd_vocab_index_build(dfa, tokens, tlens, V, EOS, &idx) == ET_CD_OK);
  et_cd_dfa_destroy(dfa);

  const uint32_t prompt[] = {X, EOS};
  const et_beam_config_v1 cfg = make_cfg(2u, 3u, 1.0);
  et_beam_state_v1 beam;
  assert(et_beam_init_v1(&beam, &cfg, prompt, 2u) == ET_BEAM_OK);

  const float first[V] = {100.0f, 3.0f, 0.0f, 0.0f, 90.0f, 4.0f, 0.0f};
  assert(et_constrained_beam_step_v1(&beam, idx, first, 1u, V) == ET_BEAM_OK);
  const int64_t s1_lp0 = f64_bits(beam.active_log_probs[0]);
  const int64_t s1_lp1 = f64_bits(beam.active_log_probs[1]);

  const float second[2 * V] = {5.0f,   0.0f, 0.0f, 0.0f, 90.0f, 0.0f, 0.0f,
                               100.0f, 0.0f, 1.0f, 4.0f, 90.0f, 0.0f, 0.0f};
  assert(et_constrained_beam_step_v1(&beam, idx, second, 2u, V) == ET_BEAM_OK);
  const int64_t s2_lp0 = f64_bits(beam.active_log_probs[0]);
  const int64_t s2_lp1 = f64_bits(beam.active_log_probs[1]);

  const float last[2 * V] = {-100.0f, 0.0f, 0.0f, 0.0f, 99.0f, 0.0f, 0.0f,
                             5.0f,    0.0f, 0.0f, 0.0f, 90.0f, 0.0f, 0.0f};
  assert(et_constrained_beam_step_v1(&beam, idx, last, 2u, V) == ET_BEAM_OK);

  et_beam_hypothesis_v1 out[2];
  size_t count = 0u;
  assert(et_beam_finalize_v1(&beam, out, 2u, &count) == ET_BEAM_OK);
  assert(count == 2u);
  assert(out[0].seq_len == 4u && out[1].seq_len == 5u);

  printf("CROSS_ROW s1_lp0=%" PRId64 " s1_lp1=%" PRId64 " s2_lp0=%" PRId64
         " s2_lp1=%" PRId64 " h0_toks=%" PRIu32 ",%" PRIu32 ",%" PRIu32
         ",%" PRIu32 " h0_sum=%" PRId64 " h0_score=%" PRId64
         " h1_toks=%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
         " h1_sum=%" PRId64 " h1_score=%" PRId64 "\n",
         s1_lp0, s1_lp1, s2_lp0, s2_lp1, out[0].tokens[0], out[0].tokens[1],
         out[0].tokens[2], out[0].tokens[3], f64_bits(out[0].sum_log_prob),
         f64_bits(out[0].score), out[1].tokens[0], out[1].tokens[1],
         out[1].tokens[2], out[1].tokens[3], out[1].tokens[4],
         f64_bits(out[1].sum_log_prob), f64_bits(out[1].score));
  et_cd_vocab_index_destroy(idx);

  /* Native C oracle for PROMPT_REP (single choice "ab"). */
  dfa = NULL;
  idx = NULL;
  assert(et_cd_dfa_compile_literal_choices(choices, clens, 1u, &dfa) ==
         ET_CD_OK);
  assert(et_cd_vocab_index_build(dfa, tokens, tlens, V, EOS, &idx) == ET_CD_OK);
  et_cd_dfa_destroy(dfa);

  const uint32_t prompt_rep[] = {A};
  const et_beam_config_v1 cfg_rep = make_cfg(2u, 2u, 2.0);
  assert(et_beam_init_v1(&beam, &cfg_rep, prompt_rep, 1u) == ET_BEAM_OK);
  const float rep_logits[V] = {100.0f, 4.0f, 0.0f, 0.0f, 90.0f, 3.0f, 0.0f};
  assert(et_constrained_beam_step_v1(&beam, idx, rep_logits, 1u, V) ==
         ET_BEAM_OK);
  printf("PROMPT_REP b0_tok=%" PRIu32 " b1_tok=%" PRIu32 " lp0=%" PRId64
         " lp1=%" PRId64 "\n",
         beam.active_tokens[0][1], beam.active_tokens[1][1],
         f64_bits(beam.active_log_probs[0]),
         f64_bits(beam.active_log_probs[1]));
  et_cd_vocab_index_destroy(idx);
}

static void test_bridge_lifecycle_and_zero_alloc_step(void) {
  et_cb_aot_index *idx = (et_cb_aot_index *)(uintptr_t)0x1234u;
  assert(et_cb_aot_index_create_literal_choices(
             &idx, k_choices_bytes, (int64_t)sizeof(k_choices_bytes),
             k_choice_offsets, k_choice_lens, 2, k_vocab_bytes,
             (int64_t)sizeof(k_vocab_bytes), k_token_offsets, k_token_lens, V,
             EOS) == ET_CD_OK);
  assert(idx != NULL);
  assert(et_cb_aot_index_vocab_size(idx) == V);
  assert(et_cb_aot_index_eos_token_id(idx) == EOS);
  assert(et_cb_aot_index_num_states(idx) > 0);
  assert(et_cb_aot_index_live_states(idx) > 0);
  assert(et_cb_aot_index_start_state(idx) >= 0);

  et_beam_state_v1 beam;
  et_beam_state_v1 snap;
  const uint32_t prompt[] = {X, EOS};
  const et_beam_config_v1 cfg = make_cfg(2u, 3u, 1.0);
  assert(et_beam_init_v1(&beam, &cfg, prompt, 2u) == ET_BEAM_OK);

  float logits[2 * V];
  const double row0[V] = {100.0, 3.0, 0.0, 0.0, 90.0, 4.0, 0.0};
  for (int i = 0; i < V; ++i) {
    assert(et_cb_aot_store_f32(logits, (int64_t)sizeof(logits), i, row0[i]) ==
           ET_BEAM_OK);
    assert(et_cb_aot_load_f32(logits, (int64_t)sizeof(logits), i) == row0[i]);
  }

  /* Verify ZERO heap allocations inside et_cb_aot_step. */
  g_forbid_alloc = 1;
  assert(et_cb_aot_step(&beam, idx, logits, 1, V) == ET_BEAM_OK);

  /* Snapshot and test failure-atomic rejections with zero allocations. */
  assert(et_cb_aot_copy_bytes(&snap, &beam, (int64_t)sizeof(beam)) ==
         ET_BEAM_OK);
  assert(et_cb_aot_bytes_equal(&beam, &snap, (int64_t)sizeof(beam)) == 1);

  /* Misaligned state, misaligned logits, bad handle, aliasing, FP env. */
  assert(et_cb_aot_step((unsigned char *)&beam + 1, idx, logits, 2, V) ==
         ET_BEAM_ERR_INVALID_ARG);
  assert(et_cb_aot_step(&beam, idx, (const unsigned char *)logits + 1, 2, V) ==
         ET_BEAM_ERR_INVALID_ARG);
  assert(et_cb_aot_step(&beam, (const unsigned char *)idx + 1, logits, 2, V) ==
         ET_BEAM_ERR_INVALID_ARG);
  assert(et_cb_aot_step(&beam, &snap, logits, 2, V) == ET_BEAM_ERR_INVALID_ARG);
  assert(et_cb_aot_step(&beam, idx, &beam, 2, V) == ET_BEAM_ERR_ALIASING);
  assert(et_cb_aot_step(&beam, idx, logits, -1, V) == ET_BEAM_ERR_INVALID_ARG);
  assert(et_cb_aot_step(&beam, idx, logits, 2, -1) == ET_BEAM_ERR_INVALID_ARG);
  assert(fesetround(FE_DOWNWARD) == 0);
  assert(et_cb_aot_step(&beam, idx, logits, 2, V) == ET_BEAM_ERR_FP_ENV);
  assert(fesetround(FE_TONEAREST) == 0);
  assert(et_cb_aot_bytes_equal(&beam, &snap, (int64_t)sizeof(beam)) == 1);
  g_forbid_alloc = 0;

  et_cb_aot_index_destroy(idx);
  /* Safe no-op on NULL and misaligned/invalid handles. */
  et_cb_aot_index_destroy(NULL);
  et_cb_aot_index_destroy((unsigned char *)&snap + 1);
  et_cb_aot_index_destroy(&snap);
  assert(et_cb_aot_index_vocab_size(NULL) == -1);
  assert(et_cb_aot_index_vocab_size(&snap) == -1);
  assert(et_cb_aot_index_eos_token_id(&snap) == -1);
  assert(et_cb_aot_index_num_states(&snap) == -1);
  assert(et_cb_aot_index_live_states(&snap) == -1);
  assert(et_cb_aot_index_start_state(&snap) == -1);
}

static void test_bridge_artifact_and_negative_creation(void) {
  const uint8_t *choices[] = {(const uint8_t *)"ab", (const uint8_t *)"ac"};
  const size_t clens[] = {2u, 2u};
  et_cd_dfa *dfa = NULL;
  assert(et_cd_dfa_compile_literal_choices(choices, clens, 2u, &dfa) ==
         ET_CD_OK);

  size_t need = 0u;
  assert(et_cd_dfa_artifact_size(dfa, &need) == ET_CD_OK);
  uint8_t *artifact = (uint8_t *)malloc(need);
  assert(artifact != NULL);
  size_t written = 0u;
  assert(et_cd_dfa_serialize(dfa, artifact, need, &written) == ET_CD_OK);
  assert(written == need);
  et_cd_dfa_destroy(dfa);

  et_cb_aot_index *idx = NULL;
  assert(et_cb_aot_index_create_from_artifact(
             &idx, artifact, (int64_t)written, k_vocab_bytes,
             (int64_t)sizeof(k_vocab_bytes), k_token_offsets, k_token_lens, V,
             EOS) == ET_CD_OK);
  assert(idx != NULL);
  assert(et_cb_aot_index_vocab_size(idx) == V);

  /* Run a quick step with the artifact-loaded index. */
  et_beam_state_v1 beam;
  const uint32_t prompt[] = {X, EOS};
  const et_beam_config_v1 cfg = make_cfg(2u, 3u, 1.0);
  assert(et_beam_init_v1(&beam, &cfg, prompt, 2u) == ET_BEAM_OK);
  const float first[V] = {100.0f, 3.0f, 0.0f, 0.0f, 90.0f, 4.0f, 0.0f};
  assert(et_cb_aot_step(&beam, idx, first, 1, V) == ET_BEAM_OK);
  assert(beam.active_tokens[0][2] == AB && beam.active_tokens[1][2] == A);
  et_cb_aot_index_destroy(idx);

  /* Tampered artifact -> ET_CD_ERR_CHECKSUM, out cell untouched. */
  et_cb_aot_index *const sentinel = (et_cb_aot_index *)(uintptr_t)0xDEADu;
  et_cb_aot_index *out = sentinel;
  artifact[ET_CD_ARTIFACT_HEADER_BYTES] ^= 0x01u;
  assert(et_cb_aot_index_create_from_artifact(
             &out, artifact, (int64_t)written, k_vocab_bytes,
             (int64_t)sizeof(k_vocab_bytes), k_token_offsets, k_token_lens, V,
             EOS) == ET_CD_ERR_CHECKSUM);
  assert(out == sentinel);

  /* Truncated artifact -> ET_CD_ERR_TRUNCATED, out cell untouched. */
  assert(et_cb_aot_index_create_from_artifact(
             &out, artifact, 4, k_vocab_bytes, (int64_t)sizeof(k_vocab_bytes),
             k_token_offsets, k_token_lens, V, EOS) == ET_CD_ERR_TRUNCATED);
  assert(out == sentinel);

  /* Invalid arguments / limits / aliasing on create_literal_choices. */
  assert(et_cb_aot_index_create_literal_choices(
             &out, k_choices_bytes, (int64_t)sizeof(k_choices_bytes),
             k_choice_offsets, k_choice_lens, 0, k_vocab_bytes,
             (int64_t)sizeof(k_vocab_bytes), k_token_offsets, k_token_lens, V,
             EOS) == ET_CD_ERR_ARGUMENT);
  assert(et_cb_aot_index_create_literal_choices(
             &out, k_choices_bytes, (int64_t)sizeof(k_choices_bytes),
             k_choice_offsets, k_choice_lens, (int64_t)ET_CD_MAX_CHOICES + 1,
             k_vocab_bytes, (int64_t)sizeof(k_vocab_bytes), k_token_offsets,
             k_token_lens, V, EOS) == ET_CD_ERR_LIMIT);
  assert(et_cb_aot_index_create_literal_choices(
             &out, k_choices_bytes, (int64_t)sizeof(k_choices_bytes),
             k_choice_offsets, k_choice_lens, 2, k_vocab_bytes,
             (int64_t)sizeof(k_vocab_bytes), k_token_offsets, k_token_lens,
             (int64_t)ET_BEAM_MAX_VOCAB + 1, EOS) == ET_CD_ERR_LIMIT);
  assert(et_cb_aot_index_create_literal_choices(
             &out, k_choices_bytes, (int64_t)sizeof(k_choices_bytes),
             k_choice_offsets, k_choice_lens, 2, k_vocab_bytes,
             (int64_t)sizeof(k_vocab_bytes), k_token_offsets, k_token_lens, 1,
             0) == ET_CD_ERR_ARGUMENT);
  assert(et_cb_aot_index_create_literal_choices(
             &out, k_choices_bytes, (int64_t)sizeof(k_choices_bytes),
             k_choice_offsets, k_choice_lens, 2, k_vocab_bytes,
             (int64_t)sizeof(k_vocab_bytes), k_token_offsets, k_token_lens, V,
             V) == ET_CD_ERR_ARGUMENT);
  assert(out == sentinel);

  /* Aliasing out_index_cell with an input buffer -> ET_CD_ERR_ALIASING. */
  uint32_t aliased_offs[V];
  memcpy(aliased_offs, k_token_offsets, sizeof(aliased_offs));
  assert(et_cb_aot_index_create_literal_choices(
             aliased_offs, k_choices_bytes, (int64_t)sizeof(k_choices_bytes),
             k_choice_offsets, k_choice_lens, 2, k_vocab_bytes,
             (int64_t)sizeof(k_vocab_bytes), aliased_offs, k_token_lens, V,
             EOS) == ET_CD_ERR_ALIASING);
  assert(memcmp(aliased_offs, k_token_offsets, sizeof(aliased_offs)) == 0);

  /* Checked buffer helper negative tests. */
  uint8_t bytes[8] = {0};
  assert(et_cb_aot_store_u8(bytes, 8, 0, 255) == ET_BEAM_OK);
  assert(et_cb_aot_load_u8(bytes, 8, 0) == 255);
  assert(et_cb_aot_store_u8(bytes, 8, 0, 256) == ET_BEAM_ERR_INVALID_ARG);
  assert(et_cb_aot_store_u8(bytes, 8, -1, 1) == ET_BEAM_ERR_INVALID_ARG);
  assert(et_cb_aot_store_u8(bytes, 8, 8, 1) == ET_BEAM_ERR_INVALID_ARG);
  assert(et_cb_aot_load_u8(bytes, 8, 8) == -1);
  assert(et_cb_aot_copy_bytes(bytes, bytes + 2, 4) == ET_BEAM_ERR_ALIASING);
  assert(et_cb_aot_bytes_equal(bytes, NULL, 4) == -1);
  assert(isnan(et_cb_aot_load_f32(bytes, 8, 2)));
  assert(et_cb_aot_store_f32(bytes + 1, 7, 0, 1.0) == ET_BEAM_ERR_INVALID_ARG);
  assert(et_cb_aot_f64_bits(-0.0) == (int64_t)UINT64_C(0x8000000000000000));

  free(artifact);
}

int main(void) {
  test_bridge_lifecycle_and_zero_alloc_step();
  test_bridge_artifact_and_negative_creation();
  emit_c_oracle();
  puts("CONSTRAINED_BEAM_BRIDGE: PASS");
  return 0;
}
