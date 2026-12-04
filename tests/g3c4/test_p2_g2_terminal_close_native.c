#define ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE 1
#define ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE 1
#define ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE 1
#define ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE 1
#define ET_G3C4_P2_G2_TERMINAL_TEST_MAIN terminal_predecessor
#include "test_p2_g2_native_terminal.c"
#undef ET_G3C4_P2_G2_TERMINAL_TEST_MAIN

typedef struct clone_copy_buffer {
  int64_t length;
  unsigned char bytes[16];
} clone_copy_buffer;

static int64_t read_le64(const unsigned char *bytes) {
  uint64_t value = 0;
  for (size_t i = 0u; i < 8u; i++)
    value |= (uint64_t)bytes[i] << (i * 8u);
  return (int64_t)value;
}

static void check_c4_error(int64_t category, int64_t expected_cat,
                           int64_t expected_code) {
  CHECK(category == expected_cat);
  CHECK(et_g3c4_private_last_error_domain_v1() == ET_G3C4_DOMAIN_C4);
  CHECK(et_g3c4_private_last_error_code_v1() == expected_code);
}

static void check_a2_rejected(int64_t category) {
  CHECK(category == ET_KERNEL_ERROR_INVALID_ARGUMENT);
  CHECK(et_g3c4_private_last_error_domain_v1() == ET_G3C4_DOMAIN_K1);
  CHECK(et_g3c4_private_last_error_code_v1() == ET_KERNEL_CODE_PROVIDER_REJECTED);
}

static void check_i1_borrowed(int64_t category) {
  CHECK(category == ET_I64_TENSOR_ERROR_INVALID_STATE);
  CHECK(et_g3c4_private_last_error_domain_v1() == ET_G3C4_DOMAIN_I1);
  CHECK(et_g3c4_private_last_error_code_v1() == ET_I64_TENSOR_CODE_ACTIVE_BORROW);
}

static void check_all_leases_cleared(const et_g3c4_context_internal *context) {
  CHECK(ET_G3C4_CONTEXT_BUSY(context) == ET_G3C4_CALL_IDLE);
  CHECK(context->p2g2_i1_lease.output == NULL);
  CHECK(context->p2g2_i1_lease.ids == NULL);
  CHECK(context->p2g2_i1_lease.borrow == NULL);
  CHECK(context->p2g2_i1_lease.used == 0u);
  CHECK(context->p2g2_a2_read.output == NULL);
  CHECK(context->p2g2_a2_read.borrow == NULL);
  CHECK(context->p2g2_a2_read.used == 0u);
  CHECK(context->p2g2_a2_read.cache == context->cache);
  CHECK(context->p2g2_a2_staged.output == NULL);
  CHECK(context->p2g2_a2_staged.transaction == NULL);
  CHECK(context->p2g2_a2_staged.view == NULL);
  CHECK(context->p2g2_a2_staged.used == 0u);
  CHECK(context->p2g2_a2_staged.cache == context->cache);
}

static void check_all_leases_bound(const et_g3c4_context_internal *context,
                                   const et_g3c4_output_internal *output) {
  CHECK(context->p2g2_i1_lease.output == output);
  CHECK(context->p2g2_i1_lease.ids == output->ids);
  CHECK(context->p2g2_a2_read.output == output);
  CHECK(context->p2g2_a2_read.cache == context->cache);
  CHECK(context->p2g2_a2_staged.output == output);
  CHECK(context->p2g2_a2_staged.cache == context->cache);
}

static void verify_detached_snapshot_and_clone(
    et_g3c4_output_internal *output, int64_t expected_id0,
    int64_t expected_id1, int64_t expected_count,
    int64_t expected_cache_len, const int64_t expected_rng[4]) {
  terminal_snapshot snap;
  memset(&snap, 0xcc, sizeof(snap));
  snap.length = 64;
  OK(et_g3c4_private_p2g2_terminal_snapshot_v1(output, &snap, 72));
  CHECK(word(&snap, 0) == expected_id0);
  CHECK(word(&snap, 1) == (expected_count == 1 ? 0 : expected_id1));
  CHECK(word(&snap, 2) == expected_count);
  CHECK(word(&snap, 3) == expected_cache_len);
  for (size_t i = 0u; i < 4u; i++)
    CHECK(word(&snap, 4u + i) == expected_rng[i]);

  /* Detached logical I1 clone survives source output release. */
  void *clone = et_g3c4_private_p2g2_terminal_ids_clone_v1(output);
  CHECK(clone != NULL);
  clone_copy_buffer copy;
  memset(&copy, 0xdd, sizeof(copy));
  copy.length = expected_count * 8;
  OK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone, expected_count, &copy, 8 + expected_count * 8));
  CHECK(read_le64(copy.bytes) == expected_id0);
  if (expected_count == 2)
    CHECK(read_le64(copy.bytes + 8) == expected_id1);

  /* Held genuine I1 borrow on terminal output blocks release recoverably. */
  et_i64_tensor_borrow *held = NULL;
  et_i64_tensor_error i1_err;
  OK(et_i64_tensor_borrow_begin_v1(output->ids, &held, &i1_err));
  check_i1_borrowed(et_g3c4_private_output_release_v1(output));
  CHECK(output->transport.state == ET_G3C4_OUTPUT_TERMINAL);
  OK(et_i64_tensor_borrow_end_v1(&held, &i1_err));

  /* Source release succeeds and is idempotent; clone stays readable. */
  OK(et_g3c4_private_output_release_v1(output));
  CHECK(output->transport.state == ET_G3C4_CONTEXT_DEAD);
  OK(et_g3c4_private_output_release_v1(output));
  CHECK(et_g3c4_private_p2g2_terminal_snapshot_v1(output, &snap, 72) != 0);

  memset(&copy, 0xee, sizeof(copy));
  copy.length = expected_count * 8;
  OK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone, expected_count, &copy, 8 + expected_count * 8));
  CHECK(read_le64(copy.bytes) == expected_id0);
  if (expected_count == 2)
    CHECK(read_le64(copy.bytes + 8) == expected_id1);
  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone));
  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone));
}

static void run_clean_terminal_close_matrix(
    et_g3c4_model_owner_internal *owner, const frozen_parameters *frozen) {
  const int64_t prompts[2][2] = {{0, 255}, {7, 11}};
  for (int p = 0; p < 2; p++) {
    for (int mode = 0; mode < 4; mode++) {
      /* mode 0: greedy first-EOS
       * mode 1: greedy second-non-EOS
       * mode 2: categorical second-non-EOS
       * mode 3: categorical second-EOS (emitted, no extra draw) */
      int categorical = mode >= 2 ? 1 : 0;
      et_g3c4_context_internal *probe = NULL;
      et_g3c4_input_internal *probe_in = NULL;
      et_g3c4_output_internal *probe_out = NULL;
      bridge_carrier c1 = new_carrier(), c2 = new_carrier();
      int64_t target_eos = -1;
      if (mode == 0 || mode == 3) {
        active_pair(owner, categorical, prompts[p], &probe, &probe_in,
                    &probe_out, NULL);
        OK(et_g3c4_private_p2g2_first_frame_carrier_v1(
            probe, probe_in, &c1, 16));
        int64_t tok0 = probe->token_frame_candidate;
        if (mode == 0) {
          target_eos = tok0;
        } else {
          terminal_raw r0 = raw_id(tok0);
          OK(et_g3c4_private_p2g2_prefix_commit_v1(probe, probe_out, &r0));
          OK(et_g3c4_private_p2g2_second_frame_carrier_v1(
              probe, probe_out, &c2, 16));
          target_eos = probe->token_frame_candidate;
          if (target_eos == tok0) target_eos = (tok0 + 1) & 255;
        }
        close_pair(probe, probe_in, probe_out);
      }

      et_g3c4_context_internal *context = NULL;
      et_g3c4_input_internal *input = create_prompt(prompts[p], 2);
      CHECK(input != NULL);
      if (target_eos >= 0) {
        context = (et_g3c4_context_internal *)et_g3c4_private_generator_seed_v1(
            owner, 7, categorical, 0x3f800000, categorical ? 17 : 256,
            categorical ? 0x3f000000 : 0x3f800000, 2, target_eos);
      } else {
        context = p2g2_generator(owner, categorical);
      }
      CHECK(context != NULL);
      /* Repeat two consecutive terminal close calls on the same generator. */
      for (int round = 0; round < 2; round++) {
        OK(et_g3c4_private_prompt_prefill_preflight_v1(context, input, 2));
        check_all_leases_cleared(context);
        OK(et_g3c4_private_call_acquire_v1(context, 2, 2));
        et_g3c4_output_internal *output =
            (et_g3c4_output_internal *)et_g3c4_private_output_reserve_v1(
                context, 2);
        CHECK(output != NULL);
        check_all_leases_bound(context, output);

        c1 = new_carrier();
        OK(et_g3c4_private_p2g2_eos_first_frame_carrier_v1(
            context, input, &c1, 16));
        int64_t id0 = read_le64(c1.bytes);
        CHECK(id0 >= 0 && id0 <= 255);
        CHECK(id0 == context->token_frame_candidate);
        terminal_raw r0 = raw_id(id0);

        int first_eos = (target_eos >= 0 && id0 == target_eos);
        int64_t id1 = 0;
        int64_t expected_count = first_eos ? 1 : 2;
        int64_t expected_cache_len = first_eos ? 3 : 4;
        if (first_eos) {
          OK(et_g3c4_private_p2g2_terminal_commit_v1(
              context, output, &r0, 9, NULL, 0));
        } else {
          OK(et_g3c4_private_p2g2_prefix_commit_v1(context, output, &r0));
          CHECK(context->p2g2_prefix_committed == 1u);
          c2 = new_carrier();
          OK(et_g3c4_private_p2g2_second_frame_carrier_v1(
              context, output, &c2, 16));
          id1 = read_le64(c2.bytes);
          CHECK(id1 >= 0 && id1 <= 255);
          CHECK(id1 == context->token_frame_candidate);
          terminal_raw r1 = raw_id(id1);
          OK(et_g3c4_private_p2g2_terminal_commit_v1(
              context, output, &r0, 9, &r1, 9));
        }

        check_all_leases_cleared(context);
        CHECK(output->parent_ctx == NULL);
        CHECK(output->transport.state == ET_G3C4_OUTPUT_TERMINAL);
        CHECK(output->length == expected_count);
        CHECK(output->cache_length == expected_cache_len);
        cache_snapshot after_cache;
        snapshot_cache(context->cache, &after_cache);
        CHECK(after_cache.length == expected_cache_len);
        const uint8_t expected_mask[4] = {1u, 1u, 1u,
                                          (uint8_t)(expected_count == 2 ? 1u : 0u)};
        CHECK(memcmp(after_cache.keep, expected_mask, 4u) == 0);
        check_frozen_parameters(owner, frozen);
        verify_detached_snapshot_and_clone(
            output, id0, id1, expected_count, expected_cache_len,
            context->generator_rng_words);
      }
      OK(et_g3c4_private_generator_close_v1(context));
      OK(et_g3c4_private_tensor_release_v1(input));
    }
  }
}

static void run_coordinated_lease_blocking_and_retry(
    et_g3c4_model_owner_internal *owner, const frozen_parameters *frozen) {
  const int64_t prompt[2] = {7, 11};

  /* 1. Committed-A2 read lease blocks first-frame prefill, release, and abort;
   *    one-use consumption rejects second begin; release allows commit. */
  {
    et_g3c4_context_internal *foreign_ctx = p2g2_generator(owner, 0);
    CHECK(foreign_ctx != NULL);
    et_g3c4_context_internal *context = NULL;
    et_g3c4_input_internal *input = NULL;
    et_g3c4_output_internal *output = NULL;
    active_pair(owner, 1, prompt, &context, &input, &output, NULL);
    CHECK(foreign_ctx->cache != context->cache);
    cache_snapshot entry_cache;
    snapshot_cache(context->cache, &entry_cache);
    int64_t entry_rng[4];
    memcpy(entry_rng, context->generator_rng_words, sizeof(entry_rng));
    bridge_carrier c1 = new_carrier();

    OK(et_g3c4_p2g2_a2_read_begin(context, output));
    check_c4_error(et_g3c4_p2g2_a2_read_begin(context, output),
                   ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    check_a2_rejected(et_g3c4_private_p2g2_eos_first_frame_carrier_v1(
        context, input, &c1, 16));
    check_a2_rejected(et_g3c4_private_output_release_v1(output));
    check_a2_rejected(et_g3c4_private_call_abort_v1(context));
    CHECK(context->p2g2_a2_read.borrow != NULL);
    CHECK(memcmp(context->generator_rng_words, entry_rng, sizeof(entry_rng)) == 0);

    /* Substituted genuine non-NULL cache identity fails closed with IDENTITY. */
    et_a2_kv_cache *saved_cache = context->cache;
    context->cache = foreign_ctx->cache;
    check_c4_error(et_g3c4_p2g2_a2_read_end(context, output),
                   ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
    context->cache = saved_cache;

    OK(et_g3c4_p2g2_a2_read_end(context, output));
    cache_snapshot still_cache;
    snapshot_cache(context->cache, &still_cache);
    CHECK(memcmp(&still_cache, &entry_cache, sizeof(entry_cache)) == 0);
    /* One-use: second begin in same call rejected with LIFECYCLE. */
    check_c4_error(et_g3c4_p2g2_a2_read_begin(context, output),
                   ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);

    /* Now proceed through first-frame, hold BOTH I1 lease + staged-A2 view
     * simultaneously in READY frame, verify blocking, release both, commit! */
    OK(et_g3c4_private_p2g2_eos_first_frame_carrier_v1(
        context, input, &c1, 16));
    int64_t id0 = read_le64(c1.bytes);
    terminal_raw r0 = raw_id(id0);

    /* Committed-A2 read lease rejected in READY phase. */
    check_c4_error(et_g3c4_p2g2_a2_read_begin(context, output),
                   ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);

    /* Hold genuine I1 lease AND staged-A2 view simultaneously. */
    OK(et_g3c4_p2g2_call_i1_lease_begin(context, output));
    OK(et_g3c4_p2g2_a2_staged_begin(context, output));
    check_c4_error(et_g3c4_p2g2_call_i1_lease_begin(context, output),
                   ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    check_c4_error(et_g3c4_p2g2_a2_staged_begin(context, output),
                   ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);

    /* Prefix commit, release, and abort all reject recoverably. */
    CHECK(et_g3c4_private_p2g2_prefix_commit_v1(context, output, &r0) != 0);
    CHECK(et_g3c4_private_output_release_v1(output) != 0);
    CHECK(et_g3c4_private_call_abort_v1(context) != 0);
    CHECK(context->p2g2_prefix_committed == 0u);
    CHECK(context->token_frame_state == ET_G3C4_TOKEN_FRAME_READY);

    /* Release staged-A2 view first; I1 lease still blocks prefix commit & abort! */
    et_a2_kv_cache_transaction *saved_tx = context->token_frame_transaction;
    context->token_frame_transaction = (et_a2_kv_cache_transaction *)(uintptr_t)0x1000u;
    check_c4_error(et_g3c4_p2g2_a2_staged_end(context, output),
                   ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
    context->token_frame_transaction = saved_tx;
    OK(et_g3c4_p2g2_a2_staged_end(context, output));
    check_c4_error(et_g3c4_p2g2_a2_staged_begin(context, output),
                   ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);

    check_i1_borrowed(et_g3c4_private_p2g2_prefix_commit_v1(context, output, &r0));
    check_i1_borrowed(et_g3c4_private_call_abort_v1(context));

    /* Substituted genuine non-NULL I1 tensor fails with IDENTITY; original end succeeds. */
    et_i64_tensor *foreign_ids = NULL;
    et_i64_tensor_error foreign_i1_err;
    const uint64_t shape2[1] = {2u};
    OK(et_i64_tensor_create_v1(1u, shape2, &foreign_ids, &foreign_i1_err));
    et_i64_tensor *saved_ids = output->ids;
    output->ids = foreign_ids;
    check_c4_error(et_g3c4_p2g2_call_i1_lease_end(context, output),
                   ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
    output->ids = saved_ids;
    OK(et_i64_tensor_destroy_v1(&foreign_ids, &foreign_i1_err));
    OK(et_g3c4_p2g2_call_i1_lease_end(context, output));
    check_c4_error(et_g3c4_p2g2_call_i1_lease_begin(context, output),
                   ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);

    /* Clean prefix commit -> second frame -> terminal commit! */
    OK(et_g3c4_private_p2g2_prefix_commit_v1(context, output, &r0));
    bridge_carrier c2 = new_carrier();
    OK(et_g3c4_private_p2g2_second_frame_carrier_v1(context, output, &c2, 16));
    int64_t id1 = read_le64(c2.bytes);
    terminal_raw r1 = raw_id(id1);
    OK(et_g3c4_private_p2g2_terminal_commit_v1(context, output, &r0, 9, &r1, 9));
    check_all_leases_cleared(context);
    verify_detached_snapshot_and_clone(
        output, id0, id1, 2, 4, context->generator_rng_words);
    check_frozen_parameters(owner, frozen);
    OK(et_g3c4_private_generator_close_v1(context));
    OK(et_g3c4_private_generator_close_v1(foreign_ctx));
    OK(et_g3c4_private_tensor_release_v1(input));
  }

  /* 2. Staged-A2 view + I1 lease held in READY second-token frame and
   *    first-EOS frame block terminal commit & abort; release -> clean commit. */
  for (int first_eos = 0; first_eos <= 1; first_eos++) {
    et_g3c4_context_internal *context = NULL;
    et_g3c4_input_internal *input = NULL;
    et_g3c4_output_internal *output = NULL;
    terminal_raw first, second;
    terminal_ready(owner, prompt, first_eos, &context, &input, &output,
                   &first, &second);
    int64_t before_rng[4];
    memcpy(before_rng, context->generator_rng_words, sizeof(before_rng));
    et_a2_kv_cache_transaction *before_tx = context->token_frame_transaction;
    CHECK(before_tx != NULL);

    OK(et_g3c4_p2g2_call_i1_lease_begin(context, output));
    OK(et_g3c4_p2g2_a2_staged_begin(context, output));
    CHECK(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &first, 9, first_eos ? NULL : &second,
        first_eos ? 0 : 9) != 0);
    CHECK(et_g3c4_private_call_abort_v1(context) != 0);
    CHECK(output->transport.state == 0u);
    CHECK(output->parent_ctx == context);
    CHECK(context->token_frame_transaction == before_tx);
    CHECK(context->p2g2_a2_staged.view != NULL);
    CHECK(memcmp(context->generator_rng_words, before_rng, sizeof(before_rng)) == 0);

    OK(et_g3c4_p2g2_a2_staged_end(context, output));
    check_i1_borrowed(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &first, 9, first_eos ? NULL : &second,
        first_eos ? 0 : 9));
    OK(et_g3c4_p2g2_call_i1_lease_end(context, output));

    OK(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &first, 9, first_eos ? NULL : &second,
        first_eos ? 0 : 9));
    check_all_leases_cleared(context);
    verify_detached_snapshot_and_clone(
        output, first.byte, first_eos ? 0 : second.byte,
        first_eos ? 1 : 2, first_eos ? 3 : 4, context->generator_rng_words);
    check_frozen_parameters(owner, frozen);
    OK(et_g3c4_private_generator_close_v1(context));
    OK(et_g3c4_private_tensor_release_v1(input));
  }
}

static void run_abort_rollback_and_clean_retry(
    et_g3c4_model_owner_internal *owner, const frozen_parameters *frozen) {
  const int64_t prompt[2] = {0, 255};
  for (int stage = 0; stage < 3; stage++) {
    /* stage 0: abort after reserve (cache len 0, entry RNG)
     * stage 1: abort after first frame READY (P2 cache len 2, mask 1100, entry RNG)
     * stage 2: abort after prefix commit + second frame READY (P3 cache len 3, mask 1110, advanced RNG) */
    et_g3c4_context_internal *context = p2g2_generator(owner, 1);
    et_g3c4_input_internal *input = create_prompt(prompt, 2);
    CHECK(context != NULL && input != NULL);
    int64_t entry_rng[4];
    memcpy(entry_rng, context->generator_rng_words, sizeof(entry_rng));
    OK(et_g3c4_private_call_acquire_v1(context, 2, 2));
    et_g3c4_output_internal *output =
        (et_g3c4_output_internal *)et_g3c4_private_output_reserve_v1(context, 2);
    CHECK(output != NULL);

    int64_t expected_rng[4];
    memcpy(expected_rng, entry_rng, sizeof(expected_rng));
    int64_t expected_len = 0;
    uint8_t expected_mask[4] = {0u, 0u, 0u, 0u};
    bridge_carrier c1 = new_carrier(), c2 = new_carrier();
    if (stage >= 1) {
      OK(et_g3c4_private_p2g2_eos_first_frame_carrier_v1(
          context, input, &c1, 16));
      expected_len = 2;
      expected_mask[0] = 1u; expected_mask[1] = 1u;
    }
    if (stage == 2) {
      terminal_raw r0 = raw_id(read_le64(c1.bytes));
      OK(et_g3c4_private_p2g2_prefix_commit_v1(context, output, &r0));
      memcpy(expected_rng, context->generator_rng_words, sizeof(expected_rng));
      expected_len = 3;
      expected_mask[2] = 1u;
      OK(et_g3c4_private_p2g2_second_frame_carrier_v1(
          context, output, &c2, 16));
    }

    /* Hold a genuine lease before abort -> reject -> release -> abort succeeds. */
    if (stage == 0) {
      OK(et_g3c4_p2g2_a2_read_begin(context, output));
      check_a2_rejected(et_g3c4_private_call_abort_v1(context));
      OK(et_g3c4_p2g2_a2_read_end(context, output));
    } else {
      OK(et_g3c4_p2g2_a2_staged_begin(context, output));
      check_a2_rejected(et_g3c4_private_call_abort_v1(context));
      OK(et_g3c4_p2g2_a2_staged_end(context, output));
    }

    OK(et_g3c4_private_call_abort_v1(context));
    check_all_leases_cleared(context);
    CHECK(output->transport.state == ET_G3C4_CONTEXT_DEAD);
    cache_snapshot rolled;
    snapshot_cache(context->cache, &rolled);
    CHECK(rolled.length == expected_len);
    CHECK(memcmp(rolled.keep, expected_mask, 4u) == 0);
    CHECK(memcmp(context->generator_rng_words, expected_rng, sizeof(expected_rng)) == 0);

    /* Clean retry after rollback commits cleanly. */
    OK(et_g3c4_private_prompt_prefill_preflight_v1(context, input, 2));
    OK(et_g3c4_private_call_acquire_v1(context, 2, 2));
    et_g3c4_output_internal *retry_out =
        (et_g3c4_output_internal *)et_g3c4_private_output_reserve_v1(context, 2);
    CHECK(retry_out != NULL);
    c1 = new_carrier();
    OK(et_g3c4_private_p2g2_eos_first_frame_carrier_v1(context, input, &c1, 16));
    int64_t id0 = read_le64(c1.bytes);
    terminal_raw r0 = raw_id(id0);
    OK(et_g3c4_private_p2g2_prefix_commit_v1(context, retry_out, &r0));
    c2 = new_carrier();
    OK(et_g3c4_private_p2g2_second_frame_carrier_v1(context, retry_out, &c2, 16));
    int64_t id1 = read_le64(c2.bytes);
    terminal_raw r1 = raw_id(id1);
    OK(et_g3c4_private_p2g2_terminal_commit_v1(context, retry_out, &r0, 9, &r1, 9));
    check_all_leases_cleared(context);
    verify_detached_snapshot_and_clone(
        retry_out, id0, id1, 2, 4, context->generator_rng_words);
    check_frozen_parameters(owner, frozen);
    OK(et_g3c4_private_generator_close_v1(context));
    OK(et_g3c4_private_tensor_release_v1(input));
  }
}

static void run_failstop_post_commit_drain(et_g3c4_model_owner_internal *owner) {
  const int64_t prompt[2] = {7, 11};
  for (int first_eos = 0; first_eos <= 1; first_eos++) {
    et_g3c4_context_internal *context = NULL;
    et_g3c4_input_internal *input = NULL;
    et_g3c4_output_internal *output = NULL;
    terminal_raw first, second;
    terminal_ready(owner, prompt, first_eos, &context, &input, &output,
                   &first, &second);
    fflush(stdout);
    pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
      struct rlimit zero = {0, 0};
      (void)setrlimit(RLIMIT_CORE, &zero);
      et_g3c4_terminal_test_fail_drain = 1;
      (void)et_g3c4_private_p2g2_terminal_commit_v1(
          context, output, &first, 9, first_eos ? NULL : &second,
          first_eos ? 0 : 9);
      _exit(99);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    close_pair(context, input, output);
  }
}

int main(void) {
  et_g3c4_model_owner_internal *owner = create_owner();
  frozen_parameters frozen;
  freeze_parameters(owner, &frozen);

  run_clean_terminal_close_matrix(owner, &frozen);
  run_coordinated_lease_blocking_and_retry(owner, &frozen);
  run_abort_rollback_and_clean_retry(owner, &frozen);
  run_failstop_post_commit_drain(owner);

  check_frozen_parameters(owner, &frozen);
  printf("G3-C4 P2/G2 native terminal close coordinator PASS: checks=%zu\n",
         checks);
  return 0;
}
