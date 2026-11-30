/* Native C11 proof gate for the opt-in P2/G2 multi-token (1..2 + EOS)
 * generation result facade composition over terminal close, 72-byte snapshot,
 * detached logical I1 clone, canonical raw V256 byte parity, strict terminal
 * output release, and rollback atomicity with all three call-bound lease
 * aggregates enabled. */
#define ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE 1
#define ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE 1
#define ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE 1
#define ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE 1
#define ET_G3C4_P2_G1_PUBLICATION_PRIVATE 1
#define ET_G3C4_P2_G1_COPYOUT_PRIVATE 1
#define ET_G3C4_P2_G2_TERMINAL_TEST_MAIN facade_predecessor_main
#include "test_p2_g2_native_terminal.c"
#undef ET_G3C4_P2_G2_TERMINAL_TEST_MAIN

typedef enum facade_stop_reason {
  FACADE_STOP_EOS = 1,
  FACADE_STOP_MAX_NEW_TOKENS = 2
} facade_stop_reason;

typedef struct facade_result {
  void *clone;
  int64_t token_count;
  facade_stop_reason stop_reason;
  unsigned char decoded_text[2];
  int64_t cache_length;
  int64_t rng_words[4];
} facade_result;

typedef struct facade_clone_buffer {
  int64_t length;
  unsigned char payload[16];
  unsigned char guard[8];
} facade_clone_buffer;

static int64_t facade_read_le_i64(const unsigned char *bytes) {
  uint64_t value = 0u;
  for (size_t i = 0u; i < 8u; i++)
    value |= (uint64_t)bytes[i] << (i * 8u);
  return (int64_t)value;
}

static size_t facade_live_output_count(void) {
  size_t count = 0u;
  const et_g3c4_transport_header_internal *header;
  for (header = et_g3c4_transport_registry; header != NULL;
       header = header->registry_next)
    if (header->kind == ET_G3C4_OUTPUT_KIND &&
        header->state != ET_G3C4_CONTEXT_DEAD)
      count++;
  return count;
}

static size_t facade_live_clone_count(void) {
  size_t count = 0u;
  const et_g3c4_transport_header_internal *header;
  for (header = et_g3c4_transport_registry; header != NULL;
       header = header->registry_next)
    if (header->kind == ET_G3C4_TERMINAL_IDS_KIND &&
        header->state == ET_G3C4_CONTEXT_LIVE)
      count++;
  return count;
}

static int64_t facade_cache_length(et_g3c4_context_internal *context) {
  et_a2_kv_cache_read_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *keys = NULL, *values = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL, *keep = NULL;
  et_kernel_error error;
  int64_t length = -1;
  if (context == NULL || context->cache == NULL) return -1;
  OK(et_a2_kv_cache_read_borrow_begin_v1(context->cache, &borrow, &error));
  OK(et_a2_kv_cache_read_borrow_layer_v1(
      borrow, 0u, &keys, &values, &lengths, &keep, &error));
  CHECK(lengths != NULL && lengths->data != NULL &&
        lengths->byte_length == sizeof(int64_t));
  length = *(const int64_t *)lengths->data;
  OK(et_a2_kv_cache_read_borrow_end_v1(&borrow, &error));
  return length;
}

static void facade_verify_clone_readback(
    void *clone, int64_t expected_count,
    int64_t expected_id0, int64_t expected_id1) {
  facade_clone_buffer buf;
  memset(&buf, 0xa5, sizeof(buf));
  buf.length = expected_count * 8;
  OK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone, expected_count, &buf, 8 + expected_count * 8));
  CHECK(facade_read_le_i64(buf.payload) == expected_id0);
  if (expected_count == 2) {
    CHECK(facade_read_le_i64(buf.payload + 8) == expected_id1);
  } else {
    for (size_t i = 8u; i < 16u; i++) CHECK(buf.payload[i] == 0xa5u);
  }
  for (size_t i = 0u; i < sizeof(buf.guard); i++)
    CHECK(buf.guard[i] == 0xa5u);
}

/* Executes the full native P2/G2 facade composition on an idle generator and
 * owned P2 input, strictly releasing the private terminal output before
 * returning a detached facade_result. */
static void facade_generate(
    et_g3c4_context_internal *context,
    et_g3c4_input_internal *input,
    facade_result *out) {
  int64_t policy_eos = context->generator_policy[5];
  size_t outputs_before = facade_live_output_count();
  size_t clones_before = facade_live_clone_count();

  OK(et_g3c4_private_prompt_prefill_preflight_v1(context, input, 2));
  OK(et_g3c4_private_call_acquire_v1(context, 2, 2));
  et_g3c4_output_internal *output =
      (et_g3c4_output_internal *)et_g3c4_private_output_reserve_v1(context, 2);
  CHECK(output != NULL);

  bridge_carrier c1 = new_carrier();
  OK(et_g3c4_private_p2g2_eos_first_frame_carrier_v1(context, input, &c1, 16));
  int64_t id0 = facade_read_le_i64(c1.bytes);
  CHECK(id0 >= 0 && id0 <= 255);
  terminal_raw r0 = raw_id(id0);

  int first_eos = (policy_eos >= 0 && id0 == policy_eos);
  int64_t id1 = 0;
  if (first_eos) {
    OK(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &r0, 9, NULL, 0));
  } else {
    OK(et_g3c4_private_p2g2_prefix_commit_v1(context, output, &r0));
    bridge_carrier c2 = new_carrier();
    OK(et_g3c4_private_p2g2_second_frame_carrier_v1(
        context, output, &c2, 16));
    id1 = facade_read_le_i64(c2.bytes);
    CHECK(id1 >= 0 && id1 <= 255);
    terminal_raw r1 = raw_id(id1);
    OK(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &r0, 9, &r1, 9));
  }

  /* 72-byte detached snapshot. */
  terminal_snapshot snap;
  memset(&snap, 0xcc, sizeof(snap));
  snap.length = 64;
  OK(et_g3c4_private_p2g2_terminal_snapshot_v1(output, &snap, 72));
  int64_t count = word(&snap, 2);
  int64_t cache_len = word(&snap, 3);
  CHECK(word(&snap, 0) == id0);
  CHECK(word(&snap, 1) == (count == 1 ? 0 : id1));
  CHECK(count == (first_eos ? 1 : 2));
  CHECK(cache_len == (first_eos ? 3 : 4));

  /* Detached logical I1 clone. */
  void *clone = et_g3c4_private_p2g2_terminal_ids_clone_v1(output);
  CHECK(clone != NULL);
  CHECK(facade_live_clone_count() == clones_before + 1u);
  facade_verify_clone_readback(clone, count, id0, id1);

  /* Strict release of private terminal output before returning. */
  OK(et_g3c4_private_output_release_v1(output));
  CHECK(output->transport.state == ET_G3C4_CONTEXT_DEAD);
  CHECK(facade_live_output_count() == outputs_before);
  CHECK(facade_live_clone_count() == clones_before + 1u);

  /* Populate detached facade result. */
  memset(out, 0, sizeof(*out));
  out->clone = clone;
  out->token_count = count;
  if (first_eos || (policy_eos >= 0 && id1 == policy_eos))
    out->stop_reason = FACADE_STOP_EOS;
  else
    out->stop_reason = FACADE_STOP_MAX_NEW_TOKENS;
  out->decoded_text[0] = (unsigned char)id0;
  if (count == 2) out->decoded_text[1] = (unsigned char)id1;
  out->cache_length = cache_len;
  for (size_t i = 0u; i < 4u; i++) out->rng_words[i] = word(&snap, 4u + i);
}

static size_t second_eos_hits = 0u;

static void run_facade_case(
    et_g3c4_model_owner_internal *owner, const frozen_parameters *frozen,
    const int64_t prompt[2], int categorical, int target_mode) {
  /* target_mode: 0=first-EOS (count 1, cache 3, 'eos),
   *              1=budget-2 non-EOS (count 2, cache 4, 'max-new-tokens),
   *              2=second-EOS (count 2, cache 4, 'eos). */
  int64_t seed = categorical ? 1729 : 7;
  int64_t target_eos = -1;
  int expect_second_eos = 0;
  if (target_mode == 0 || target_mode == 2) {
    et_g3c4_context_internal *probe = NULL;
    et_g3c4_input_internal *probe_in = NULL;
    et_g3c4_output_internal *probe_out = NULL;
    bridge_carrier c1 = new_carrier(), c2 = new_carrier();
    active_pair(owner, categorical, prompt, &probe, &probe_in, &probe_out, NULL);
    OK(et_g3c4_private_p2g2_first_frame_carrier_v1(probe, probe_in, &c1, 16));
    int64_t tok0 = probe->token_frame_candidate;
    if (target_mode == 0) {
      target_eos = tok0;
    } else {
      terminal_raw r0 = raw_id(tok0);
      OK(et_g3c4_private_p2g2_prefix_commit_v1(probe, probe_out, &r0));
      OK(et_g3c4_private_p2g2_second_frame_carrier_v1(
          probe, probe_out, &c2, 16));
      int64_t tok1 = probe->token_frame_candidate;
      if (tok1 != tok0) {
        target_eos = tok1;
        expect_second_eos = 1;
      } else {
        target_eos = (tok0 + 1) & 255;
        expect_second_eos = 0;
      }
    }
    close_pair(probe, probe_in, probe_out);
  }

  et_g3c4_input_internal *input = create_prompt(prompt, 2);
  CHECK(input != NULL);
  et_g3c4_context_internal *context =
      (et_g3c4_context_internal *)et_g3c4_private_generator_seed_v1(
          owner, seed, categorical, 0x3f800000, categorical ? 17 : 256,
          categorical ? 0x3f000000 : 0x3f800000, 2, target_eos);
  CHECK(context != NULL);

  int64_t start_ctr = context->generator_rng_words[2];
  facade_result res;
  facade_generate(context, input, &res);

  int64_t expected_count = (target_mode == 0) ? 1 : 2;
  int64_t expected_cache = (target_mode == 0) ? 3 : 4;
  facade_stop_reason expected_reason =
      (target_mode == 0 || (target_mode == 2 && expect_second_eos))
          ? FACADE_STOP_EOS
          : FACADE_STOP_MAX_NEW_TOKENS;
  int64_t expected_draws = categorical ? expected_count : 0;

  CHECK(res.token_count == expected_count);
  CHECK(res.stop_reason == expected_reason);
  if (target_mode == 2 && expect_second_eos) second_eos_hits++;
  CHECK(res.cache_length == expected_cache);
  CHECK(facade_cache_length(context) == expected_cache);
  CHECK(res.rng_words[0] == 1);
  CHECK(res.rng_words[1] == seed);
  CHECK(res.rng_words[2] == start_ctr + expected_draws);
  CHECK(res.rng_words[3] == 0);
  for (size_t i = 0u; i < 4u; i++)
    CHECK(context->generator_rng_words[i] == res.rng_words[i]);

  /* Detached clone survives generator close & input release. */
  OK(et_g3c4_private_generator_close_v1(context));
  OK(et_g3c4_private_tensor_release_v1(input));

  et_g3c4_terminal_ids_clone_internal *rec =
      (et_g3c4_terminal_ids_clone_internal *)res.clone;
  et_i64_tensor_error i1_err;
  uint64_t dim0 = 0u;
  OK(et_i64_tensor_shape_at_v1(rec->ids, 0u, &dim0, &i1_err));
  CHECK(dim0 == (uint64_t)expected_count);
  facade_verify_clone_readback(
      res.clone, expected_count,
      res.decoded_text[0],
      expected_count == 2 ? res.decoded_text[1] : 0);

  /* Held genuine I1 borrow blocks clone release recoverably, then succeeds. */
  et_i64_tensor_borrow *borrow = NULL;
  OK(et_i64_tensor_borrow_begin_v1(rec->ids, &borrow, &i1_err));
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(res.clone) ==
        ET_I64_TENSOR_ERROR_INVALID_STATE);
  CHECK(rec->transport.state == ET_G3C4_CONTEXT_LIVE);
  OK(et_i64_tensor_borrow_end_v1(&borrow, &i1_err));

  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(res.clone));
  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(res.clone));
  CHECK(facade_live_output_count() == 0u);
  CHECK(facade_live_clone_count() == 0u);
  check_frozen_parameters(owner, frozen);
}

static void run_negative_and_rollback_tests(
    et_g3c4_model_owner_internal *owner, const frozen_parameters *frozen) {
  const int64_t prompt_a[2] = {0, 255};
  const int64_t prompt_b[2] = {7, 11};

  /* 1. Invalid budget & config rejections leave zero live generators/outputs. */
  CHECK(et_g3c4_private_generator_seed_v1(
            owner, 5, 0, 0x3f800000, 256, 0x3f800000, 3, -1) == NULL);
  CHECK(et_g3c4_private_generator_seed_v1(
            owner, 5, 0, 0x3f800000, 256, 0x3f800000, -1, -1) == NULL);
  CHECK(et_g3c4_private_generator_seed_v1(
            owner, 5, 0, 0x3f800000, 256, 0x3f800000, 2, 256) == NULL);
  CHECK(et_g3c4_private_generator_seed_v1(
            owner, 5, 0, 0x3f800000, 256, 0x3f800000, 2, -2) == NULL);
  CHECK(et_g3c4_private_generator_seed_v1(
            owner, 5, 0, 0x3f800000, 17, 0x3f800000, 2, -1) == NULL);
  CHECK(facade_live_output_count() == 0u);
  CHECK(facade_live_clone_count() == 0u);

  /* 2. Budget-1 generator rejected by P2/G2 preflight before mutation. */
  et_g3c4_context_internal *g1 =
      (et_g3c4_context_internal *)et_g3c4_private_generator_seed_v1(
          owner, 9, 0, 0x3f800000, 256, 0x3f800000, 1, -1);
  et_g3c4_input_internal *in_a = create_prompt(prompt_a, 2);
  et_g3c4_input_internal *in_b = create_prompt(prompt_b, 2);
  et_g3c4_input_internal *in_p1 = create_prompt(prompt_a, 1);
  CHECK(g1 != NULL && in_a != NULL && in_b != NULL && in_p1 != NULL);
  CHECK(et_g3c4_private_prompt_prefill_preflight_v1(g1, in_a, 2) != 0);
  CHECK(et_g3c4_private_last_error_category_v1() == ET_G3C4_INVALID_ARGUMENT);
  OK(et_g3c4_private_generator_close_v1(g1));

  /* 3. Valid categorical P2/G2 generator: establish baseline state via a clean
   *    first generation, then verify negative preflight & mid-call rollback
   *    preserve cache and RNG exactly for clean retry! */
  et_g3c4_context_internal *gen =
      (et_g3c4_context_internal *)et_g3c4_private_generator_seed_v1(
          owner, 29, 1, 0x3f800000, 17, 0x3f000000, 2, -1);
  CHECK(gen != NULL);

  facade_result first;
  facade_generate(gen, in_a, &first);
  CHECK(first.token_count == 2);
  CHECK(first.stop_reason == FACADE_STOP_MAX_NEW_TOKENS);
  CHECK(first.cache_length == 4);
  CHECK(first.rng_words[2] == 2);
  CHECK(facade_live_output_count() == 0u);

  int64_t saved_rng[4];
  for (size_t i = 0u; i < 4u; i++) saved_rng[i] = gen->generator_rng_words[i];
  CHECK(facade_cache_length(gen) == 4);

  /* Foreign, NULL, P1, and wrong-kind handles rejected with cache/RNG intact. */
  CHECK(et_g3c4_private_prompt_prefill_preflight_v1(NULL, in_b, 2) != 0);
  CHECK(et_g3c4_private_prompt_prefill_preflight_v1(owner, in_b, 2) != 0);
  CHECK(et_g3c4_private_prompt_prefill_preflight_v1(in_b, in_b, 2) != 0);
  CHECK(et_g3c4_private_prompt_prefill_preflight_v1(gen, NULL, 2) != 0);
  CHECK(et_g3c4_private_prompt_prefill_preflight_v1(gen, gen, 2) != 0);
  CHECK(et_g3c4_private_prompt_prefill_preflight_v1(gen, first.clone, 2) != 0);
  CHECK(et_g3c4_private_prompt_prefill_preflight_v1(gen, in_p1, 2) != 0);
  CHECK(et_g3c4_private_last_error_category_v1() == ET_G3C4_SHAPE_MISMATCH);
  CHECK(facade_cache_length(gen) == 4);
  for (size_t i = 0u; i < 4u; i++)
    CHECK(gen->generator_rng_words[i] == saved_rng[i]);

  /* 4. Mid-call pre-prefix rollback with held call-bound I1 & staged-A2 leases:
   *    leases block abort recoverably; ending leases allows clean abort that
   *    leaves zero live outputs/leases and preserves P2 cache & original RNG! */
  OK(et_g3c4_private_call_acquire_v1(gen, 2, 2));
  et_g3c4_output_internal *pending =
      (et_g3c4_output_internal *)et_g3c4_private_output_reserve_v1(gen, 2);
  CHECK(pending != NULL);
  bridge_carrier c1 = new_carrier();
  OK(et_g3c4_private_p2g2_eos_first_frame_carrier_v1(gen, in_b, &c1, 16));
  OK(et_g3c4_p2g2_call_i1_lease_begin(gen, pending));
  OK(et_g3c4_p2g2_a2_staged_begin(gen, pending));
  CHECK(et_g3c4_private_call_abort_v1(gen) != 0);
  OK(et_g3c4_p2g2_a2_staged_end(gen, pending));
  CHECK(et_g3c4_private_call_abort_v1(gen) != 0);
  OK(et_g3c4_p2g2_call_i1_lease_end(gen, pending));
  OK(et_g3c4_private_call_abort_v1(gen));
  /* Prefill replaced cache with prompt_b (length 2), RNG stayed at saved_rng! */
  CHECK(facade_cache_length(gen) == 2);
  for (size_t i = 0u; i < 4u; i++)
    CHECK(gen->generator_rng_words[i] == saved_rng[i]);
  CHECK(facade_live_output_count() == 0u);

  /* 5. Clean retry after rollback succeeds completely, advancing RNG +2 and
   *    leaving zero live terminal outputs. */
  facade_result retry;
  facade_generate(gen, in_b, &retry);
  CHECK(retry.token_count == 2);
  CHECK(retry.stop_reason == FACADE_STOP_MAX_NEW_TOKENS);
  CHECK(retry.cache_length == 4);
  CHECK(retry.rng_words[2] == saved_rng[2] + 2);
  CHECK(facade_cache_length(gen) == 4);
  CHECK(facade_live_output_count() == 0u);
  CHECK(facade_live_clone_count() == 2u);

  /* 6. Released generator and released input fail closed. */
  OK(et_g3c4_private_generator_close_v1(gen));
  OK(et_g3c4_private_tensor_release_v1(in_a));
  OK(et_g3c4_private_tensor_release_v1(in_b));
  OK(et_g3c4_private_tensor_release_v1(in_p1));
  CHECK(et_g3c4_private_prompt_prefill_preflight_v1(gen, in_a, 2) != 0);
  CHECK(et_g3c4_private_last_error_category_v1() == ET_G3C4_INVALID_STATE);

  /* Both detached results still survive and release cleanly with zero leaks. */
  facade_verify_clone_readback(
      first.clone, 2, first.decoded_text[0], first.decoded_text[1]);
  facade_verify_clone_readback(
      retry.clone, 2, retry.decoded_text[0], retry.decoded_text[1]);
  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(first.clone));
  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(retry.clone));
  CHECK(facade_live_output_count() == 0u);
  CHECK(facade_live_clone_count() == 0u);
  check_frozen_parameters(owner, frozen);
}

int main(void) {
  et_g3c4_model_owner_internal *owner = create_owner();
  frozen_parameters frozen;
  freeze_parameters(owner, &frozen);

  const int64_t prompts[2][2] = {{0, 255}, {7, 11}};
  for (int p = 0; p < 2; p++) {
    for (int categorical = 0; categorical < 2; categorical++) {
      for (int target_mode = 0; target_mode < 3; target_mode++) {
        run_facade_case(owner, &frozen, prompts[p], categorical, target_mode);
      }
    }
  }
  CHECK(second_eos_hits >= 1u);
  run_negative_and_rollback_tests(owner, &frozen);
  check_frozen_parameters(owner, &frozen);
  printf("G3-C4 P2/G2 native generation facade PASS: checks=%zu\n", checks);
  return 0;
}
