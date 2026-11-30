/* Native C11 proof gate for the private P2/G2 detached logical I1 clone /
 * reader adapter composition over surviving terminal outputs with all three
 * call-bound lease aggregates enabled. */
#define ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE 1
#define ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE 1
#define ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE 1
#define ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE 1
#define ET_G3C4_P2_G1_PUBLICATION_PRIVATE 1
#define ET_G3C4_P2_G1_COPYOUT_PRIVATE 1
#define ET_G3C4_P2_G2_TERMINAL_TEST_MAIN terminal_i1_clone_predecessor_main
#include "test_p2_g2_native_terminal.c"
#undef ET_G3C4_P2_G2_TERMINAL_TEST_MAIN

typedef struct clone_readback_buffer {
  int64_t length;
  unsigned char payload[16];
  unsigned char guard[8];
} clone_readback_buffer;

static int64_t read_le_i64(const unsigned char *bytes) {
  uint64_t value = 0u;
  for (size_t i = 0u; i < 8u; i++)
    value |= (uint64_t)bytes[i] << (i * 8u);
  return (int64_t)value;
}

static size_t live_clone_count(void) {
  size_t count = 0u;
  const et_g3c4_transport_header_internal *header;
  for (header = et_g3c4_transport_registry; header != NULL;
       header = header->registry_next)
    if (header->kind == ET_G3C4_TERMINAL_IDS_KIND &&
        header->state == ET_G3C4_CONTEXT_LIVE)
      count++;
  return count;
}

static void check_i1_borrow_error(int64_t category) {
  CHECK(category == ET_I64_TENSOR_ERROR_INVALID_STATE);
  CHECK(et_g3c4_private_last_error_domain_v1() == ET_G3C4_DOMAIN_I1);
  CHECK(et_g3c4_private_last_error_code_v1() == ET_I64_TENSOR_CODE_ACTIVE_BORROW);
}

static void check_c4_err(int64_t category, int64_t expected_cat,
                         int64_t expected_code) {
  CHECK(category == expected_cat);
  CHECK(et_g3c4_private_last_error_domain_v1() == ET_G3C4_DOMAIN_C4);
  CHECK(et_g3c4_private_last_error_code_v1() == expected_code);
}

static void verify_clone_readback(
    void *clone, int64_t expected_count,
    int64_t expected_id0, int64_t expected_id1) {
  clone_readback_buffer buf;
  memset(&buf, 0xa5, sizeof(buf));
  buf.length = expected_count * 8;
  OK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone, expected_count, &buf, 8 + expected_count * 8));
  CHECK(read_le_i64(buf.payload) == expected_id0);
  if (expected_count == 2) {
    CHECK(read_le_i64(buf.payload + 8) == expected_id1);
  } else {
    for (size_t i = 8u; i < 16u; i++) CHECK(buf.payload[i] == 0xa5u);
  }
  for (size_t i = 0u; i < sizeof(buf.guard); i++)
    CHECK(buf.guard[i] == 0xa5u);
}

static void run_terminal_clone_composition_case(
    et_g3c4_model_owner_internal *owner, const frozen_parameters *frozen,
    const int64_t prompt[2], int categorical, int target_mode) {
  /* target_mode: 0=first-EOS (count=1), 1=second-non-EOS (count=2),
   * 2=second-EOS (count=2). */
  int64_t target_eos = -1;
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
      target_eos = probe->token_frame_candidate;
      if (target_eos == tok0) target_eos = (tok0 + 1) & 255;
    }
    close_pair(probe, probe_in, probe_out);
  }

  et_g3c4_input_internal *input = create_prompt(prompt, 2);
  CHECK(input != NULL);
  et_g3c4_context_internal *context =
      target_eos >= 0
          ? (et_g3c4_context_internal *)et_g3c4_private_generator_seed_v1(
                owner, 13, categorical, 0x3f800000, categorical ? 17 : 256,
                categorical ? 0x3f000000 : 0x3f800000, 2, target_eos)
          : p2g2_generator(owner, categorical);
  CHECK(context != NULL);

  OK(et_g3c4_private_prompt_prefill_preflight_v1(context, input, 2));
  OK(et_g3c4_private_call_acquire_v1(context, 2, 2));
  et_g3c4_output_internal *output =
      (et_g3c4_output_internal *)et_g3c4_private_output_reserve_v1(context, 2);
  CHECK(output != NULL);

  /* Pending output must be rejected by clone API before terminal commit. */
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_v1(output) == NULL);
  check_c4_err(et_g3c4_private_last_error_category_v1(),
               ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);

  bridge_carrier c1 = new_carrier();
  OK(et_g3c4_private_p2g2_eos_first_frame_carrier_v1(context, input, &c1, 16));
  int64_t id0 = read_le_i64(c1.bytes);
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
    /* Post-prefix pending output is still not terminal -> clone rejected. */
    CHECK(et_g3c4_private_p2g2_terminal_ids_clone_v1(output) == NULL);
    bridge_carrier c2 = new_carrier();
    OK(et_g3c4_private_p2g2_second_frame_carrier_v1(context, output, &c2, 16));
    id1 = read_le_i64(c2.bytes);
    terminal_raw r1 = raw_id(id1);
    OK(et_g3c4_private_p2g2_terminal_commit_v1(
        context, output, &r0, 9, &r1, 9));
  }

  /* Verify 72-byte detached snapshot matches expected values. */
  terminal_snapshot snap;
  memset(&snap, 0xcc, sizeof(snap));
  snap.length = 64;
  OK(et_g3c4_private_p2g2_terminal_snapshot_v1(output, &snap, 72));
  CHECK(word(&snap, 0) == id0);
  CHECK(word(&snap, 1) == (expected_count == 1 ? 0 : id1));
  CHECK(word(&snap, 2) == expected_count);
  CHECK(word(&snap, 3) == expected_cache_len);
  for (size_t i = 0u; i < 4u; i++)
    CHECK(word(&snap, 4u + i) == context->generator_rng_words[i]);

  size_t live_before = live_clone_count();

  /* Held genuine I1 borrow on surviving terminal output blocks BOTH clone
   * creation AND output release recoverably without leaking any clone. */
  et_i64_tensor_borrow *out_borrow = NULL;
  et_i64_tensor_error i1_err;
  OK(et_i64_tensor_borrow_begin_v1(output->ids, &out_borrow, &i1_err));
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_v1(output) == NULL);
  check_i1_borrow_error(et_g3c4_private_last_error_category_v1());
  CHECK(live_clone_count() == live_before);
  check_i1_borrow_error(et_g3c4_private_output_release_v1(output));
  CHECK(output->transport.state == ET_G3C4_OUTPUT_TERMINAL);
  OK(et_i64_tensor_borrow_end_v1(&out_borrow, &i1_err));

  /* Create two independent detached clones from the same surviving output. */
  void *clone_a = et_g3c4_private_p2g2_terminal_ids_clone_v1(output);
  void *clone_b = et_g3c4_private_p2g2_terminal_ids_clone_v1(output);
  CHECK(clone_a != NULL && clone_b != NULL && clone_a != clone_b);
  CHECK(live_clone_count() == live_before + 2u);

  et_g3c4_terminal_ids_clone_internal *rec_a =
      (et_g3c4_terminal_ids_clone_internal *)clone_a;
  et_g3c4_terminal_ids_clone_internal *rec_b =
      (et_g3c4_terminal_ids_clone_internal *)clone_b;
  CHECK(rec_a->transport.kind == ET_G3C4_TERMINAL_IDS_KIND);
  CHECK(rec_a->transport.magic == ET_G3C4_TERMINAL_IDS_MAGIC);
  CHECK(rec_a->logical_length == expected_count);
  CHECK(rec_b->logical_length == expected_count);
  CHECK(rec_a->ids != NULL && rec_b->ids != NULL &&
        rec_a->ids != rec_b->ids && rec_a->ids != output->ids);

  uint64_t dim0 = 0u;
  OK(et_i64_tensor_shape_at_v1(rec_a->ids, 0u, &dim0, &i1_err));
  CHECK(dim0 == (uint64_t)expected_count);
  OK(et_i64_tensor_shape_at_v1(rec_b->ids, 0u, &dim0, &i1_err));
  CHECK(dim0 == (uint64_t)expected_count);

  verify_clone_readback(clone_a, expected_count, id0, id1);
  verify_clone_readback(clone_b, expected_count, id0, id1);

  /* Detached clones MUST NOT block terminal output release! */
  OK(et_g3c4_private_output_release_v1(output));
  CHECK(output->transport.state == ET_G3C4_CONTEXT_DEAD);
  /* Repeated output release is idempotent. */
  OK(et_g3c4_private_output_release_v1(output));
  /* Released terminal output rejects subsequent clone creation & snapshot. */
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_v1(output) == NULL);
  CHECK(et_g3c4_private_p2g2_terminal_snapshot_v1(output, &snap, 72) != 0);
  CHECK(live_clone_count() == live_before + 2u);

  /* Both detached clones remain fully valid after source output release AND
   * generator/input teardown! */
  OK(et_g3c4_private_generator_close_v1(context));
  OK(et_g3c4_private_tensor_release_v1(input));
  verify_clone_readback(clone_a, expected_count, id0, id1);
  verify_clone_readback(clone_b, expected_count, id0, id1);

  /* Wrong expected_length, truncated extent, misaligned pointer, and alias
   * into clone control tail fail closed leaving destination byte-identical. */
  clone_readback_buffer bad;
  memset(&bad, 0x77, sizeof(bad));
  bad.length = expected_count * 8;
  clone_readback_buffer unchanged = bad;
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone_a, 3 - expected_count, &bad, 8 + expected_count * 8) != 0);
  CHECK(memcmp(&bad, &unchanged, sizeof(bad)) == 0);
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone_a, expected_count, &bad, 8 + expected_count * 8 - 1) != 0);
  CHECK(memcmp(&bad, &unchanged, sizeof(bad)) == 0);
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone_a, expected_count, (unsigned char *)&bad + 1u,
      8 + expected_count * 8) != 0);
  CHECK(memcmp(&bad, &unchanged, sizeof(bad)) == 0);
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone_a, expected_count, &rec_a->logical_length,
      8 + expected_count * 8) != 0);
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone_a, expected_count, rec_a->ids, 8 + expected_count * 8) != 0);

  /* Held genuine I1 borrow on clone_a rejects BOTH copy and release
   * recoverably without mutating destination or clone state. */
  et_i64_tensor_borrow *clone_borrow = NULL;
  OK(et_i64_tensor_borrow_begin_v1(rec_a->ids, &clone_borrow, &i1_err));
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone_a, expected_count, &bad, 8 + expected_count * 8) != 0);
  CHECK(memcmp(&bad, &unchanged, sizeof(bad)) == 0);
  check_i1_borrow_error(
      et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone_a));
  CHECK(rec_a->transport.state == ET_G3C4_CONTEXT_LIVE);
  OK(et_i64_tensor_borrow_end_v1(&clone_borrow, &i1_err));

  /* After borrow ends, copy and release succeed cleanly; release is
   * idempotent and does not affect clone_b. */
  verify_clone_readback(clone_a, expected_count, id0, id1);
  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone_a));
  CHECK(rec_a->transport.state == ET_G3C4_CONTEXT_DEAD);
  CHECK(rec_a->ids == NULL && rec_a->logical_length == 0);
  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone_a));
  CHECK(live_clone_count() == live_before + 1u);

  /* Copy on released clone_a fails closed; dead control-tail alias rejected. */
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone_a, expected_count, &bad, 8 + expected_count * 8) != 0);
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
      clone_b, expected_count, &rec_a->logical_length,
      8 + expected_count * 8) != 0);
  /* Cross-kind release rejected without mutating clone_b. */
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(output) != 0);
  CHECK(et_g3c4_private_output_release_v1(clone_b) != 0);

  /* clone_b remains completely intact and releasable. */
  verify_clone_readback(clone_b, expected_count, id0, id1);
  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone_b));
  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone_b));
  CHECK(live_clone_count() == live_before);
  check_frozen_parameters(owner, frozen);
}

static void run_alloc_cut_and_rejection_matrix(
    et_g3c4_model_owner_internal *owner, const frozen_parameters *frozen) {
  const int64_t prompt[2] = {7, 11};
  et_g3c4_context_internal *context = NULL;
  et_g3c4_input_internal *input = NULL;
  et_g3c4_output_internal *output = NULL;
  terminal_raw first, second;
  terminal_ready(owner, prompt, 0, &context, &input, &output, &first, &second);
  OK(et_g3c4_private_p2g2_terminal_commit_v1(
      context, output, &first, 9, &second, 9));
  OK(et_g3c4_private_generator_close_v1(context));
  OK(et_g3c4_private_tensor_release_v1(input));

  size_t live_before = live_clone_count();

  /* C4 control allocation cut leaves live count unchanged. */
  et_g3c4_context_allocation_limit = et_g3c4_context_successful_allocations;
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_v1(output) == NULL);
  et_g3c4_context_allocation_limit = SIZE_MAX;
  CHECK(live_clone_count() == live_before);

  /* Sweep I1 tensor allocation cuts during clone creation: zero leaks. */
  int failures = 0;
  for (size_t cut = 0u; cut < 8u; cut++) {
    et_i64_tensor_test_fail_alloc_after_v1(cut);
    void *clone = et_g3c4_private_p2g2_terminal_ids_clone_v1(output);
    et_i64_tensor_test_reset_allocator_v1();
    if (clone == NULL)
      failures++;
    else
      OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone));
    CHECK(live_clone_count() == live_before);
  }
  CHECK(failures >= 3);

  /* Clean clone + I1 borrow alloc cut during copy leaves destination intact. */
  void *clone = et_g3c4_private_p2g2_terminal_ids_clone_v1(output);
  CHECK(clone != NULL);
  clone_readback_buffer buf;
  memset(&buf, 0x5a, sizeof(buf));
  buf.length = 16;
  clone_readback_buffer unchanged = buf;
  et_i64_tensor_test_fail_alloc_after_v1(0u);
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(clone, 2, &buf, 24) != 0);
  et_i64_tensor_test_reset_allocator_v1();
  CHECK(memcmp(&buf, &unchanged, sizeof(buf)) == 0);
  verify_clone_readback(clone, 2, first.byte, second.byte);

  /* Foreign, NULL, and interior pointers fail closed. */
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_v1(NULL) == NULL);
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_v1(owner) == NULL);
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(NULL, 2, &buf, 24) != 0);
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(NULL) != 0);
  CHECK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(owner) != 0);

  OK(et_g3c4_private_output_release_v1(output));
  OK(et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone));
  CHECK(live_clone_count() == live_before);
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
        run_terminal_clone_composition_case(
            owner, &frozen, prompts[p], categorical, target_mode);
      }
    }
  }
  run_alloc_cut_and_rejection_matrix(owner, &frozen);
  check_frozen_parameters(owner, &frozen);
  printf("G3-C4 P2/G2 native detached I1 clone adapter PASS: checks=%zu\n",
         checks);
  return 0;
}
