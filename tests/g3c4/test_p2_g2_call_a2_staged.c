#define ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE 1
#define ET_G3C4_P2_G2_TERMINAL_TEST_MAIN terminal_predecessor
#include "test_p2_g2_native_terminal.c"
#undef ET_G3C4_P2_G2_TERMINAL_TEST_MAIN

typedef enum staged_ready_kind {
  READY_FIRST_NON_EOS = 0,
  READY_FIRST_EOS = 1,
  READY_SECOND_TOKEN = 2
} staged_ready_kind;

static void check_a2_rejected(int64_t category) {
  CHECK(category == ET_KERNEL_ERROR_INVALID_ARGUMENT);
  CHECK(et_g3c4_private_last_error_domain_v1() == ET_G3C4_DOMAIN_K1);
  CHECK(et_g3c4_private_last_error_code_v1() == ET_KERNEL_CODE_PROVIDER_REJECTED);
}

static void check_identity_error(int64_t category) {
  CHECK(category == ET_G3C4_INVALID_STATE);
  CHECK(et_g3c4_private_last_error_domain_v1() == ET_G3C4_DOMAIN_C4);
  CHECK(et_g3c4_private_last_error_code_v1() == ET_G3C4_CODE_IDENTITY);
}

static void check_lifecycle_error(int64_t category) {
  CHECK(category == ET_G3C4_INVALID_STATE);
  CHECK(et_g3c4_private_last_error_domain_v1() == ET_G3C4_DOMAIN_C4);
  CHECK(et_g3c4_private_last_error_code_v1() == ET_G3C4_CODE_LIFECYCLE);
}

static void snapshot_staged_transaction(et_a2_kv_cache_transaction *txn,
                                        cache_snapshot *out) {
  et_a2_kv_cache_transaction_view *view = NULL;
  const et_kernel_tensor_view_v1 *keys = NULL, *values = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL, *keep = NULL;
  et_kernel_error error;
  CHECK(txn != NULL);
  OK(et_a2_kv_cache_transaction_view_begin_v1(txn, 0u, &view, &error));
  OK(et_a2_kv_cache_transaction_view_tensors_v1(
      view, &keys, &values, &lengths, &keep, &error));
  memcpy(out->keys, keys->data, sizeof(out->keys));
  memcpy(out->values, values->data, sizeof(out->values));
  out->length = *(const int64_t *)lengths->data;
  memcpy(out->keep, keep->data, sizeof(out->keep));
  OK(et_a2_kv_cache_transaction_view_end_v1(&view, &error));
}

static void check_held_staged_view(et_a2_kv_cache_transaction_view *held,
                                   const cache_snapshot *expected,
                                   const et_g3c4_context_internal *context) {
  const et_kernel_tensor_view_v1 *keys = NULL, *values = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL, *keep = NULL;
  et_kernel_error error;
  CHECK(held != NULL);
  OK(et_a2_kv_cache_transaction_view_tensors_v1(
      held, &keys, &values, &lengths, &keep, &error));
  CHECK(keys != NULL && values != NULL && lengths != NULL && keep != NULL);
  CHECK(keys->byte_length == sizeof(expected->keys));
  CHECK(values->byte_length == sizeof(expected->values));
  CHECK(memcmp(keys->data, expected->keys, sizeof(expected->keys)) == 0);
  CHECK(memcmp(values->data, expected->values, sizeof(expected->values)) == 0);
  CHECK(memcmp(keys->data, context->p2g2_frame_keys,
               sizeof(context->p2g2_frame_keys)) == 0);
  CHECK(memcmp(values->data, context->p2g2_frame_values,
               sizeof(context->p2g2_frame_values)) == 0);
  CHECK(*(const int64_t *)lengths->data == expected->length);
  CHECK(memcmp(keep->data, expected->keep, sizeof(expected->keep)) == 0);
}

static void prepare_ready_state(et_g3c4_model_owner_internal *owner,
                                const int64_t prompt[2],
                                staged_ready_kind kind,
                                et_g3c4_context_internal **context,
                                et_g3c4_input_internal **input,
                                et_g3c4_output_internal **output,
                                terminal_raw *first, terminal_raw *second) {
  if (kind == READY_FIRST_NON_EOS) {
    bridge_carrier carrier = new_carrier();
    active_pair(owner, 0, prompt, context, input, output, NULL);
    OK(et_g3c4_private_p2g2_first_frame_carrier_v1(
        *context, *input, &carrier, 16));
    *first = raw_id((*context)->token_frame_candidate);
    *second = raw_id(0);
  } else {
    terminal_ready(owner, prompt, kind == READY_FIRST_EOS,
                   context, input, output, first, second);
  }
}

static void non_ready_phases_reject(et_g3c4_model_owner_internal *owner) {
  const int64_t prompt[2] = {7, 11};
  et_g3c4_context_internal *context = p2g2_generator(owner, 0);
  et_g3c4_input_internal *input = create_prompt(prompt, 2);
  float logits[256], next_logits[256];
  int64_t selected = -1;

  /* Idle generator rejects before call acquire. */
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_begin(context, input));
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_end(context, input));

  /* Budget-1 READY frame rejects because lease is bound to budget-2 P2/G2. */
  et_g3c4_context_internal *budget_one = create_generator(owner);
  OK(et_g3c4_private_call_acquire_v1(budget_one, 2, 1));
  et_g3c4_output_internal *b1_output =
      et_g3c4_private_output_reserve_v1(budget_one, 2);
  CHECK(b1_output != NULL);
  OK(et_g3c4_private_prompt_prefill_v1(budget_one, input, logits));
  OK(et_g3c4_private_token_frame_begin_last_v1(budget_one, logits, &selected));
  OK(et_g3c4_private_token_forward_v1(budget_one, selected, next_logits));
  CHECK(budget_one->token_frame_state == ET_G3C4_TOKEN_FRAME_READY);
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_begin(budget_one, b1_output));
  CHECK(budget_one->p2g2_a2_staged.output == NULL &&
        budget_one->p2g2_a2_staged.transaction == NULL &&
        budget_one->p2g2_a2_staged.view == NULL &&
        budget_one->p2g2_a2_staged.used == 0u);
  OK(et_g3c4_private_call_abort_v1(budget_one));
  OK(et_g3c4_private_generator_close_v1(budget_one));

  /* Phase 0 (pre-prefill IDLE), Phase 2 (post-prefill IDLE), SAMPLED, Phase 3. */
  OK(et_g3c4_private_call_acquire_v1(context, 2, 2));
  et_g3c4_output_internal *output = et_g3c4_private_output_reserve_v1(context, 2);
  CHECK(output != NULL);
  CHECK(context->p2g2_a2_staged.output == output &&
        context->p2g2_a2_staged.transaction == NULL);
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_begin(context, output));
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_end(context, output));

  OK(et_g3c4_private_prompt_prefill_v1(context, input, logits));
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_begin(context, output));

  selected = -1;
  OK(et_g3c4_private_token_frame_begin_last_v1(context, logits, &selected));
  CHECK(context->token_frame_state == ET_G3C4_TOKEN_FRAME_SAMPLED);
  CHECK(context->p2g2_a2_staged.transaction == context->token_frame_transaction &&
        context->p2g2_a2_staged.transaction != NULL);
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_begin(context, output));
  CHECK(context->p2g2_a2_staged.used == 0u &&
        context->p2g2_a2_staged.view == NULL);

  OK(et_g3c4_private_token_forward_v1(context, selected, next_logits));
  CHECK(context->token_frame_state == ET_G3C4_TOKEN_FRAME_READY);
  terminal_raw first = raw_id(selected);
  OK(et_g3c4_private_p2g2_prefix_commit_v1(context, output, &first));
  CHECK(context->token_frame_state == ET_G3C4_TOKEN_FRAME_IDLE &&
        context->p2g2_a2_staged.transaction == NULL);
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_begin(context, output));

  /* Advancing to Second READY after all rejected begins still succeeds. */
  bridge_carrier stage = new_carrier();
  OK(et_g3c4_private_p2g2_second_frame_carrier_v1(context, output, &stage, 16));
  CHECK(context->token_frame_state == ET_G3C4_TOKEN_FRAME_READY &&
        context->p2g2_a2_staged.used == 0u);
  OK(et_g3c4_p2g2_a2_staged_begin(context, output));
  CHECK(context->p2g2_a2_staged.view != NULL &&
        context->p2g2_a2_staged.used == 1u);
  OK(et_g3c4_p2g2_a2_staged_end(context, output));
  close_pair(context, input, output);
}

static void staged_ready_case(et_g3c4_model_owner_internal *owner,
                              et_g3c4_model_owner_internal *foreign_owner,
                              staged_ready_kind kind, int finish_by_commit) {
  const int64_t prompt[2] = {7, 11};
  et_g3c4_context_internal *context = NULL, *foreign = NULL;
  et_g3c4_input_internal *input = NULL, *foreign_input = NULL;
  et_g3c4_output_internal *output = NULL, *foreign_output = NULL;
  terminal_raw first = raw_id(0), second = raw_id(0);
  terminal_raw foreign_first = raw_id(0), foreign_second = raw_id(0);
  prepare_ready_state(owner, prompt, kind, &context, &input, &output,
                      &first, &second);
  prepare_ready_state(foreign_owner, prompt, READY_FIRST_NON_EOS,
                      &foreign, &foreign_input, &foreign_output,
                      &foreign_first, &foreign_second);

  et_a2_kv_cache *original_cache = context->cache;
  et_a2_kv_cache *foreign_cache = foreign->cache;
  et_a2_kv_cache_transaction *original_txn = context->token_frame_transaction;
  et_a2_kv_cache_transaction *foreign_txn = foreign->token_frame_transaction;
  CHECK(original_cache != foreign_cache && original_txn != foreign_txn);
  CHECK(context->p2g2_a2_staged.cache == original_cache &&
        context->p2g2_a2_staged.output == output &&
        context->p2g2_a2_staged.transaction == original_txn &&
        context->p2g2_a2_staged.view == NULL &&
        context->p2g2_a2_staged.used == 0u);

  const int64_t expected_length = (kind == READY_SECOND_TOKEN) ? 4 : 3;
  cache_snapshot staged_before;
  snapshot_staged_transaction(original_txn, &staged_before);
  CHECK(staged_before.length == expected_length);
  if (kind == READY_SECOND_TOKEN)
    CHECK(memcmp(staged_before.keep, (const uint8_t[4]){1, 1, 1, 1}, 4u) == 0);
  else
    CHECK(memcmp(staged_before.keep, (const uint8_t[4]){1, 1, 1, 0}, 4u) == 0);
  binding_snapshot binding;
  snapshot_binding(context, &binding);
  int64_t rng[4];
  memcpy(rng, context->generator_rng_words, sizeof(rng));

  /* Negative pre-begin identity checks leave slot clean and reusable. */
  et_g3c4_output_internal copy = *output;
  CHECK(et_g3c4_p2g2_a2_staged_begin(context, &copy) != 0);
  CHECK(et_g3c4_p2g2_a2_staged_begin(foreign, output) != 0);
  CHECK(et_g3c4_p2g2_a2_staged_begin(context, foreign_output) != 0);
  context->cache = foreign_cache;
  check_identity_error(et_g3c4_p2g2_a2_staged_begin(context, output));
  context->cache = original_cache;
  context->token_frame_transaction = foreign_txn;
  check_identity_error(et_g3c4_p2g2_a2_staged_begin(context, output));
  context->token_frame_transaction = original_txn;

  /* Unmanaged external transaction view blocks begin without consuming slot. */
  et_kernel_error error;
  et_a2_kv_cache_transaction_view *outside = NULL;
  OK(et_a2_kv_cache_transaction_view_begin_v1(
      original_txn, 0u, &outside, &error));
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_end(context, output));
  check_a2_rejected(et_g3c4_p2g2_a2_staged_begin(context, output));
  CHECK(context->p2g2_a2_staged.used == 0u &&
        context->p2g2_a2_staged.view == NULL);
  check_held_staged_view(outside, &staged_before, context);
  OK(et_a2_kv_cache_transaction_view_end_v1(&outside, &error));

  /* Allocation cut rolls back atomically and leaves begin retryable. */
  et_a2_kv_cache_test_fail_alloc_after_v1(0u);
  CHECK(et_g3c4_p2g2_a2_staged_begin(context, output) != 0);
  CHECK(et_g3c4_private_last_error_code_v1() == ET_KERNEL_CODE_ALLOCATION_FAILED);
  et_a2_kv_cache_test_reset_allocator_v1();
  CHECK(context->p2g2_a2_staged.used == 0u &&
        context->p2g2_a2_staged.view == NULL);

  /* Authentic begin succeeds and holds the exact staged A2 view. */
  OK(et_g3c4_p2g2_a2_staged_begin(context, output));
  et_a2_kv_cache_transaction_view *held = context->p2g2_a2_staged.view;
  CHECK(held != NULL && context->p2g2_a2_staged.used == 1u);
  check_held_staged_view(held, &staged_before, context);

  /* Double-begin and wrong-identity end reject without mutating the lease. */
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_begin(context, output));
  CHECK(et_g3c4_p2g2_a2_staged_end(context, &copy) != 0);
  CHECK(et_g3c4_p2g2_a2_staged_end(foreign, output) != 0);
  CHECK(et_g3c4_p2g2_a2_staged_end(context, foreign_output) != 0);
  CHECK(context->p2g2_a2_staged.view == held);

  /* Active borrow blocks commit, abort, finish, prepare-end, release, prefill,
   * sampling, frame abort, and carrier transitions without any mutation. */
  unsigned char context_bytes[sizeof(*context)], output_bytes[sizeof(*output)];
  memcpy(context_bytes, context, sizeof(context_bytes));
  memcpy(output_bytes, output, sizeof(output_bytes));
  float logits[256], original_logits[256];
  memset(logits, 0xa5, sizeof(logits));
  memcpy(original_logits, logits, sizeof(logits));
  bridge_carrier stage = new_carrier(), stage_before = stage;
  int64_t selected = -1;

  fail_terminal_copy = 1;
  fail_terminal_cache_commit = 1;
  check_a2_rejected(et_g3c4_private_call_abort_v1(context));
  check_a2_rejected(et_g3c4_private_call_finish_v1(context));
  check_a2_rejected(et_g3c4_private_call_prepare_end_v1(context));
  check_a2_rejected(et_g3c4_private_output_release_v1(output));
  check_a2_rejected(et_g3c4_private_token_frame_abort_v1(context));
  check_a2_rejected(et_g3c4_private_prompt_prefill_v1(context, input, logits));
  check_a2_rejected(et_g3c4_private_token_frame_begin_last_v1(
      context, logits, &selected));
  check_a2_rejected(et_g3c4_private_p2g2_first_frame_carrier_v1(
      context, input, &stage, 16));
  check_a2_rejected(et_g3c4_private_p2g2_second_frame_carrier_v1(
      context, output, &stage, 16));
  if (kind == READY_FIRST_NON_EOS) {
    check_a2_rejected(et_g3c4_private_p2g2_prefix_commit_v1(
        context, output, &first));
  } else if (kind == READY_FIRST_EOS) {
    check_a2_rejected(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &first, 9, NULL, 0));
  } else {
    check_a2_rejected(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &first, 9, &second, 9));
  }
  fail_terminal_copy = 0;
  fail_terminal_cache_commit = 0;
  CHECK(selected == -1);
  CHECK(memcmp(logits, original_logits, sizeof(logits)) == 0);
  CHECK(memcmp(&stage, &stage_before, sizeof(stage)) == 0);
  CHECK(memcmp(context, context_bytes, sizeof(context_bytes)) == 0);
  CHECK(memcmp(output, output_bytes, sizeof(output_bytes)) == 0);
  CHECK(context->owner->active == context);

  /* Tampered cache, transaction, parent edge, or output tuple rejects cleanly. */
  context->cache = foreign_cache;
  check_identity_error(et_g3c4_p2g2_a2_staged_end(context, output));
  check_identity_error(et_g3c4_private_call_abort_v1(context));
  check_identity_error(et_g3c4_private_output_release_v1(output));
  if (kind == READY_FIRST_NON_EOS)
    check_identity_error(et_g3c4_private_p2g2_prefix_commit_v1(
        context, output, &first));
  else
    check_identity_error(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &first, 9,
        kind == READY_FIRST_EOS ? NULL : &second,
        kind == READY_FIRST_EOS ? 0 : 9));
  context->cache = original_cache;

  context->token_frame_transaction = foreign_txn;
  check_identity_error(et_g3c4_p2g2_a2_staged_end(context, output));
  check_identity_error(et_g3c4_private_call_abort_v1(context));
  check_identity_error(et_g3c4_private_output_release_v1(output));
  if (kind == READY_FIRST_NON_EOS)
    check_identity_error(et_g3c4_private_p2g2_prefix_commit_v1(
        context, output, &first));
  else
    check_identity_error(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &first, 9,
        kind == READY_FIRST_EOS ? NULL : &second,
        kind == READY_FIRST_EOS ? 0 : 9));
  context->token_frame_transaction = original_txn;

  output->generated_length = 1;
  check_a2_rejected(et_g3c4_private_output_release_v1(output));
  output->generated_length = 2;

  output->parent_ctx = foreign;
  foreign_output->parent_ctx = context;
  check_identity_error(et_g3c4_p2g2_a2_staged_end(context, foreign_output));
  check_identity_error(et_g3c4_private_call_abort_v1(context));
  check_identity_error(et_g3c4_private_output_release_v1(output));
  output->parent_ctx = context;
  foreign_output->parent_ctx = foreign;
  CHECK(memcmp(context, context_bytes, sizeof(context_bytes)) == 0);
  CHECK(memcmp(output, output_bytes, sizeof(output_bytes)) == 0);

  /* Concurrent independent staged lease on foreign READY context is isolated. */
  cache_snapshot foreign_staged;
  snapshot_staged_transaction(foreign_txn, &foreign_staged);
  OK(et_g3c4_p2g2_a2_staged_begin(foreign, foreign_output));
  CHECK(foreign->p2g2_a2_staged.view != held);
  CHECK(et_g3c4_p2g2_a2_staged_end(context, foreign_output) != 0);
  CHECK(et_g3c4_p2g2_a2_staged_end(foreign, output) != 0);
  check_held_staged_view(held, &staged_before, context);
  check_held_staged_view(foreign->p2g2_a2_staged.view, &foreign_staged, foreign);

  /* Authentic end releases only this call's staged view; slot is one-use. */
  OK(et_g3c4_p2g2_a2_staged_end(context, output));
  CHECK(context->p2g2_a2_staged.view == NULL &&
        context->p2g2_a2_staged.used == 1u);
  check_held_staged_view(foreign->p2g2_a2_staged.view, &foreign_staged, foreign);
  OK(et_g3c4_p2g2_a2_staged_end(foreign, foreign_output));
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_end(context, output));
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_begin(context, output));

  if (!finish_by_commit) {
    /* Abort drains call cleanly and preserves committed cache/binding/RNG. */
    OK(et_g3c4_private_call_abort_v1(context));
    CHECK(et_g3c4_admit_idle_call(context) == context);
    CHECK(context->p2g2_a2_staged.output == NULL &&
          context->p2g2_a2_staged.transaction == NULL &&
          context->p2g2_a2_staged.view == NULL &&
          context->p2g2_a2_staged.used == 0u &&
          context->p2g2_a2_staged.cache == original_cache);
    cache_snapshot committed;
    snapshot_cache(original_cache, &committed);
    CHECK(committed.length == (kind == READY_SECOND_TOKEN ? 3 : 2));
    check_preserved(context, &committed, &binding, rng);

    /* Next call on same generator gets fresh authority; stale handle rejects. */
    OK(et_g3c4_private_call_acquire_v1(context, 2, 2));
    et_g3c4_output_internal *next =
        et_g3c4_private_output_reserve_v1(context, 2);
    CHECK(next != NULL && next != output);
    stage = new_carrier();
    OK(et_g3c4_private_p2g2_eos_first_frame_carrier_v1(
        context, input, &stage, 16));
    CHECK(et_g3c4_p2g2_a2_staged_begin(context, output) != 0);
    OK(et_g3c4_p2g2_a2_staged_begin(context, next));
    CHECK(et_g3c4_p2g2_a2_staged_end(context, output) != 0);
    OK(et_g3c4_p2g2_a2_staged_end(context, next));
    close_pair(context, input, next);
  } else if (kind == READY_FIRST_NON_EOS) {
    /* Prefix commit succeeds after release; one-use still holds for Frame 2. */
    OK(et_g3c4_private_p2g2_prefix_commit_v1(context, output, &first));
    CHECK(context->p2g2_prefix_committed == 1u &&
          context->p2g2_a2_staged.transaction == NULL &&
          context->p2g2_a2_staged.view == NULL &&
          context->p2g2_a2_staged.used == 1u);
    cache_snapshot after_prefix;
    snapshot_cache(original_cache, &after_prefix);
    check_cache_snapshot_equal(&after_prefix, &staged_before);
    stage = new_carrier();
    OK(et_g3c4_private_p2g2_second_frame_carrier_v1(
        context, output, &stage, 16));
    CHECK(context->p2g2_a2_staged.transaction ==
          context->token_frame_transaction);
    check_lifecycle_error(et_g3c4_p2g2_a2_staged_begin(context, output));
    second = raw_id(context->token_frame_candidate);
    OK(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &first, 9, &second, 9));
    CHECK(et_g3c4_admit_idle_call(context) == context);
    CHECK(context->p2g2_a2_staged.output == NULL &&
          context->p2g2_a2_staged.transaction == NULL &&
          context->p2g2_a2_staged.view == NULL &&
          context->p2g2_a2_staged.used == 0u);
    OK(et_g3c4_private_tensor_release_v1(input));
    OK(et_g3c4_private_output_release_v1(output));
    OK(et_g3c4_private_generator_close_v1(context));
  } else {
    /* Terminal commit succeeds after release and drains the lease cleanly. */
    OK(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &first, 9,
        kind == READY_FIRST_EOS ? NULL : &second,
        kind == READY_FIRST_EOS ? 0 : 9));
    CHECK(et_g3c4_admit_idle_call(context) == context);
    CHECK(context->p2g2_a2_staged.output == NULL &&
          context->p2g2_a2_staged.transaction == NULL &&
          context->p2g2_a2_staged.view == NULL &&
          context->p2g2_a2_staged.used == 0u);
    cache_snapshot committed;
    snapshot_cache(original_cache, &committed);
    check_cache_snapshot_equal(&committed, &staged_before);
    OK(et_g3c4_private_tensor_release_v1(input));
    OK(et_g3c4_private_output_release_v1(output));
    OK(et_g3c4_private_generator_close_v1(context));
  }
  close_pair(foreign, foreign_input, foreign_output);
}

static void cache_authority_and_replacement_output(
    et_g3c4_model_owner_internal *owner,
    et_g3c4_model_owner_internal *foreign_owner) {
  const int64_t prompt[3] = {7, 11, 13};
  et_g3c4_context_internal *context = p2g2_generator(owner, 0);
  et_g3c4_context_internal *foreign = p2g2_generator(foreign_owner, 0);
  et_a2_kv_cache *original_cache = context->cache;
  et_g3c4_input_internal *input = create_prompt(prompt, 2);
  CHECK(context->p2g2_a2_staged.cache == original_cache);

  /* Construction-time cache substitution rejects before any call acquires. */
  context->cache = foreign->cache;
  check_identity_error(
      et_g3c4_private_prompt_prefill_preflight_v1(context, input, 2));
  check_identity_error(et_g3c4_private_call_acquire_v1(context, 2, 2));
  check_identity_error(et_g3c4_private_generator_close_v1(context));
  context->cache = original_cache;

  /* Legitimate prefill1/prefill3 replacement updates staged cache authority. */
  float logits[256];
  OK(et_g3c4_private_call_acquire_v1(context, 0, 0));
  OK(et_g3c4_private_prefill1_v1(context, prompt[0], logits));
  CHECK(context->p2g2_a2_staged.cache == context->cache);
  OK(et_g3c4_private_call_abort_v1(context));
  OK(et_g3c4_private_call_acquire_v1(context, 0, 0));
  OK(et_g3c4_private_prefill3_v1(context, prompt, logits));
  CHECK(context->p2g2_a2_staged.cache == context->cache);
  OK(et_g3c4_private_call_abort_v1(context));

  /* Replacement output in same call cannot inherit first reservation's lease. */
  OK(et_g3c4_private_call_acquire_v1(context, 2, 2));
  et_g3c4_output_internal *first = et_g3c4_private_output_reserve_v1(context, 2);
  CHECK(first != NULL);
  OK(et_g3c4_private_output_release_v1(first));
  et_g3c4_output_internal *replacement =
      et_g3c4_private_output_reserve_v1(context, 2);
  CHECK(replacement != NULL && replacement != first);
  bridge_carrier stage = new_carrier();
  OK(et_g3c4_private_p2g2_first_frame_carrier_v1(context, input, &stage, 16));
  CHECK(et_g3c4_p2g2_a2_staged_begin(context, first) != 0);
  check_identity_error(et_g3c4_p2g2_a2_staged_begin(context, replacement));
  CHECK(context->p2g2_a2_staged.view == NULL &&
        context->p2g2_a2_staged.used == 0u);
  context->cache = foreign->cache;
  check_identity_error(et_g3c4_private_output_release_v1(replacement));
  context->cache = context->p2g2_a2_staged.cache;
  OK(et_g3c4_private_output_release_v1(replacement));
  OK(et_g3c4_private_call_abort_v1(context));
  OK(et_g3c4_private_tensor_release_v1(input));
  OK(et_g3c4_private_generator_close_v1(context));
  CHECK(context->p2g2_a2_staged.cache == NULL);
  OK(et_g3c4_private_generator_close_v1(context));
  OK(et_g3c4_private_generator_close_v1(foreign));
}

static void terminal_view_tamper_recheck(et_g3c4_model_owner_internal *owner) {
  const int64_t prompt[2] = {7, 11};
  et_g3c4_context_internal *context;
  et_g3c4_input_internal *input;
  et_g3c4_output_internal *output;
  terminal_raw first, second;
  terminal_ready(owner, prompt, 0, &context, &input, &output, &first, &second);
  et_a2_kv_cache *original_cache = context->cache;
  unsigned char context_bytes[sizeof(*context)], output_bytes[sizeof(*output)];
  memcpy(context_bytes, context, sizeof(context_bytes));
  memcpy(output_bytes, output, sizeof(output_bytes));
  tamper_terminal_view_owner = context;
  tamper_terminal_view_at = 2;
  terminal_view_ends = 0;
  fail_terminal_cache_commit = 1;
  fail_terminal_copy = 1;
  CHECK(et_g3c4_private_p2g2_terminal_commit_v1(
      context, output, &first, 9, &second, 9) != 0);
  CHECK(terminal_view_ends == 2);
  fail_terminal_copy = 0;
  fail_terminal_cache_commit = 0;
  tamper_terminal_view_owner = NULL;
  context->cache = original_cache;
  CHECK(memcmp(context, context_bytes, sizeof(context_bytes)) == 0);
  CHECK(memcmp(output, output_bytes, sizeof(output_bytes)) == 0);
  CHECK(et_a2_kv_cache_private_terminal_transaction_witness_v1(
      context->token_frame_transaction, original_cache, 3) == 1);
  close_pair(context, input, output);
}

#if defined(ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE) && \
    defined(ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE)
static void combined_i1_a2_read_and_a2_staged(
    et_g3c4_model_owner_internal *owner) {
  const int64_t prompt[2] = {7, 11};
  et_g3c4_context_internal *context;
  et_g3c4_input_internal *input;
  et_g3c4_output_internal *output;
  float logits[256], next_logits[256];
  int64_t selected = -1;

  /* Flow A: hold I1 + A2 committed-read at Phase 2 -> release A2 committed-read
   * -> enter First READY -> hold A2 staged alongside I1 -> release both -> abort. */
  active_pair(owner, 0, prompt, &context, &input, &output, NULL);
  OK(et_g3c4_private_prompt_prefill_v1(context, input, logits));
  OK(et_g3c4_p2g2_call_i1_lease_begin(context, output));
  OK(et_g3c4_p2g2_a2_read_begin(context, output));
  check_lifecycle_error(et_g3c4_p2g2_a2_staged_begin(context, output));
  check_a2_rejected(et_g3c4_private_call_abort_v1(context));
  OK(et_g3c4_p2g2_a2_read_end(context, output));
  OK(et_g3c4_private_token_frame_begin_last_v1(context, logits, &selected));
  OK(et_g3c4_private_token_forward_v1(context, selected, next_logits));
  check_lifecycle_error(et_g3c4_p2g2_a2_read_begin(context, output));
  OK(et_g3c4_p2g2_a2_staged_begin(context, output));
  CHECK(context->p2g2_i1_lease.borrow != NULL &&
        context->p2g2_a2_read.borrow == NULL &&
        context->p2g2_a2_staged.view != NULL);
  check_a2_rejected(et_g3c4_private_call_abort_v1(context));
  OK(et_g3c4_p2g2_a2_staged_end(context, output));
  CHECK(et_g3c4_private_call_abort_v1(context) ==
        ET_I64_TENSOR_ERROR_INVALID_STATE);
  CHECK(et_g3c4_private_last_error_domain_v1() == ET_G3C4_DOMAIN_I1);
  CHECK(et_g3c4_private_last_error_code_v1() == ET_I64_TENSOR_CODE_ACTIVE_BORROW);
  OK(et_g3c4_p2g2_call_i1_lease_end(context, output));
  OK(et_g3c4_private_call_abort_v1(context));
  CHECK(et_g3c4_admit_idle_call(context) == context);
  CHECK(context->p2g2_i1_lease.output == NULL &&
        context->p2g2_a2_read.output == NULL &&
        context->p2g2_a2_staged.output == NULL &&
        context->p2g2_a2_staged.transaction == NULL &&
        context->p2g2_a2_staged.used == 0u);
  OK(et_g3c4_private_tensor_release_v1(input));
  OK(et_g3c4_private_generator_close_v1(context));

  /* Flow B: prefix commit -> A2 committed-read at Phase 3 -> release ->
   * Second READY -> hold I1 + A2 staged -> release in order -> terminal commit. */
  start_prefix(owner, prompt, 1, -1, &context, &input, &output);
  terminal_raw first = raw_id(context->p2g2_prefix_token);
  OK(et_g3c4_p2g2_a2_read_begin(context, output));
  bridge_carrier stage = new_carrier();
  check_a2_rejected(et_g3c4_private_p2g2_second_frame_carrier_v1(
      context, output, &stage, 16));
  OK(et_g3c4_p2g2_a2_read_end(context, output));
  OK(et_g3c4_private_p2g2_second_frame_carrier_v1(context, output, &stage, 16));
  terminal_raw second = raw_id(context->token_frame_candidate);
  cache_snapshot expected_t4;
  snapshot_staged_transaction(context->token_frame_transaction, &expected_t4);
  CHECK(expected_t4.length == 4);

  OK(et_g3c4_p2g2_call_i1_lease_begin(context, output));
  OK(et_g3c4_p2g2_a2_staged_begin(context, output));
  check_held_staged_view(context->p2g2_a2_staged.view, &expected_t4, context);
  fail_terminal_copy = 1;
  fail_terminal_cache_commit = 1;
  CHECK(et_g3c4_private_p2g2_terminal_commit_v1(
      context, output, &first, 9, &second, 9) ==
      ET_I64_TENSOR_ERROR_INVALID_STATE);
  CHECK(et_g3c4_private_last_error_code_v1() == ET_I64_TENSOR_CODE_ACTIVE_BORROW);
  OK(et_g3c4_p2g2_call_i1_lease_end(context, output));
  check_a2_rejected(et_g3c4_private_p2g2_terminal_commit_v1(
      context, output, &first, 9, &second, 9));
  fail_terminal_copy = 0;
  fail_terminal_cache_commit = 0;
  OK(et_g3c4_p2g2_a2_staged_end(context, output));
  OK(et_g3c4_private_p2g2_terminal_commit_v1(
      context, output, &first, 9, &second, 9));
  CHECK(et_g3c4_admit_idle_call(context) == context);
  CHECK(context->p2g2_i1_lease.output == NULL &&
        context->p2g2_a2_read.output == NULL &&
        context->p2g2_a2_staged.output == NULL &&
        context->p2g2_a2_staged.transaction == NULL &&
        context->p2g2_a2_staged.view == NULL &&
        context->p2g2_a2_staged.used == 0u);
  cache_snapshot committed;
  snapshot_cache(context->cache, &committed);
  check_cache_snapshot_equal(&committed, &expected_t4);
  OK(et_g3c4_private_tensor_release_v1(input));
  OK(et_g3c4_private_output_release_v1(output));
  OK(et_g3c4_private_generator_close_v1(context));
}
#endif

int main(void) {
  et_g3c4_model_owner_internal *owner = create_owner();
  et_g3c4_model_owner_internal *foreign_owner = create_foreign_owner();
  non_ready_phases_reject(owner);
  staged_ready_case(owner, foreign_owner, READY_FIRST_NON_EOS, 0);
  staged_ready_case(owner, foreign_owner, READY_FIRST_NON_EOS, 1);
  staged_ready_case(owner, foreign_owner, READY_FIRST_EOS, 0);
  staged_ready_case(owner, foreign_owner, READY_FIRST_EOS, 1);
  staged_ready_case(owner, foreign_owner, READY_SECOND_TOKEN, 0);
  staged_ready_case(owner, foreign_owner, READY_SECOND_TOKEN, 1);
  cache_authority_and_replacement_output(owner, foreign_owner);
  terminal_view_tamper_recheck(owner);
#if defined(ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE) && \
    defined(ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE)
  combined_i1_a2_read_and_a2_staged(owner);
#endif
  printf("G3-C4 P2/G2 call A2 staged view PASS: checks=%zu\n", checks);
  return 0;
}
