/* Test-only native bridge for the private Eshkol P2/G2 terminal close gate. */
#include "p2_g2_t1_prefix_coordinator_native.c"

static et_i64_tensor_borrow *terminal_close_output_borrow;
static et_g3c4_output_internal *terminal_close_borrowed_output;

int64_t et_g3c4_terminal_close_test_i1_lease_v1(
    void *context, void *output, int64_t begin) {
  if (begin == 1) return et_g3c4_p2g2_call_i1_lease_begin(context, output);
  if (begin == 0) return et_g3c4_p2g2_call_i1_lease_end(context, output);
  return -1;
}

int64_t et_g3c4_terminal_close_test_a2_read_v1(
    void *context, void *output, int64_t begin) {
  if (begin == 1) return et_g3c4_p2g2_a2_read_begin(context, output);
  if (begin == 0) return et_g3c4_p2g2_a2_read_end(context, output);
  return -1;
}

int64_t et_g3c4_terminal_close_test_a2_staged_v1(
    void *context, void *output, int64_t begin) {
  if (begin == 1) return et_g3c4_p2g2_a2_staged_begin(context, output);
  if (begin == 0) return et_g3c4_p2g2_a2_staged_end(context, output);
  return -1;
}

static et_g3c4_output_internal *et_g3c4_terminal_close_find_output_any_borrow(
    const void *candidate) {
  et_g3c4_transport_header_internal *header;
  for (header = et_g3c4_transport_registry;
       header != NULL && (const void *)header != candidate;
       header = header->registry_next) {}
  if (header == NULL || !et_g3c4_transport_record_valid(header) ||
      header->kind != ET_G3C4_OUTPUT_KIND)
    return NULL;
  return (et_g3c4_output_internal *)header;
}

int64_t et_g3c4_terminal_close_test_output_borrow_v1(
    void *output_candidate, int64_t begin) {
  et_i64_tensor_error error;
  if (begin == 1 && terminal_close_output_borrow == NULL) {
    et_g3c4_output_internal *output = et_g3c4_admit_output(output_candidate, 0);
    if (output == NULL || output->ids == NULL) return -1;
    if (et_i64_tensor_borrow_begin_v1(
            output->ids, &terminal_close_output_borrow, &error) != 0)
      return -1;
    terminal_close_borrowed_output = output;
    return 0;
  }
  if (begin == 0 && terminal_close_output_borrow != NULL) {
    et_g3c4_output_internal *output =
        et_g3c4_terminal_close_find_output_any_borrow(output_candidate);
    if (output == NULL || output->ids == NULL ||
        terminal_close_borrowed_output != output)
      return -1;
    if (et_i64_tensor_borrow_end_v1(
            &terminal_close_output_borrow, &error) != 0)
      return -1;
    terminal_close_borrowed_output = NULL;
    return 0;
  }
  return -1;
}

int64_t et_g3c4_terminal_close_test_idle_v1(void *context_candidate) {
  et_g3c4_context_internal *context =
      et_g3c4_admit_idle_call(context_candidate);
  if (context == NULL) return 0;
  if (context->p2g2_i1_lease.output != NULL ||
      context->p2g2_i1_lease.ids != NULL ||
      context->p2g2_i1_lease.borrow != NULL ||
      context->p2g2_i1_lease.used != 0u ||
      context->p2g2_a2_read.output != NULL ||
      context->p2g2_a2_read.borrow != NULL ||
      context->p2g2_a2_read.used != 0u ||
      context->p2g2_a2_read.cache != context->cache ||
      context->p2g2_a2_staged.output != NULL ||
      context->p2g2_a2_staged.transaction != NULL ||
      context->p2g2_a2_staged.view != NULL ||
      context->p2g2_a2_staged.used != 0u ||
      context->p2g2_a2_staged.cache != context->cache ||
      !et_g3c4_token_frame_idle(context) ||
      context->p2g2_prefix_committed != 0u)
    return 0;
  return 1;
}

int64_t et_g3c4_terminal_close_test_cache_len_v1(void *context_candidate) {
  et_g3c4_context_internal *context =
      et_g3c4_admit_idle_call(context_candidate);
  et_a2_kv_cache_read_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *keys = NULL, *values = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL, *keep = NULL;
  et_kernel_error error;
  int64_t length = -1;
  if (context == NULL || context->cache == NULL) return -1;
  if (et_a2_kv_cache_read_borrow_begin_v1(
          context->cache, &borrow, &error) != 0)
    return -1;
  if (et_a2_kv_cache_read_borrow_layer_v1(
          borrow, 0u, &keys, &values, &lengths, &keep, &error) == 0 &&
      lengths != NULL && lengths->data != NULL &&
      lengths->byte_length == sizeof(int64_t))
    length = *(const int64_t *)lengths->data;
  if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
  return length;
}

int64_t et_g3c4_terminal_close_test_output_state_v1(void *output_candidate) {
  et_g3c4_output_internal *output =
      et_g3c4_terminal_close_find_output_any_borrow(output_candidate);
  if (output == NULL) return -1;
  if (output->transport.state == ET_G3C4_OUTPUT_TERMINAL &&
      output->parent_ctx == NULL)
    return 1;
  if (output->transport.state == ET_G3C4_CONTEXT_DEAD)
    return 2;
  if (output->transport.state == 0u)
    return 0;
  return -1;
}

void *et_g3c4_terminal_close_test_clone_create_v1(void *output_candidate) {
  return et_g3c4_private_p2g2_terminal_ids_clone_v1(output_candidate);
}

int64_t et_g3c4_terminal_close_test_clone_verify_and_release_v1(
    void *clone, int64_t expected_count,
    int64_t expected_id0, int64_t expected_id1) {
  struct {
    int64_t length;
    unsigned char bytes[16];
  } buffer;
  uint64_t w0 = 0u, w1 = 0u;
  if (clone == NULL || (expected_count != 1 && expected_count != 2))
    return -1;
  memset(&buffer, 0xaa, sizeof(buffer));
  buffer.length = expected_count * 8;
  if (et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
          clone, expected_count, &buffer, 8 + expected_count * 8) != 0)
    return -1;
  for (size_t i = 0u; i < 8u; i++) {
    w0 |= (uint64_t)buffer.bytes[i] << (i * 8u);
    if (expected_count == 2)
      w1 |= (uint64_t)buffer.bytes[8u + i] << (i * 8u);
  }
  if ((int64_t)w0 != expected_id0) return -1;
  if (expected_count == 2 && (int64_t)w1 != expected_id1) return -1;
  if (et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone) != 0)
    return -1;
  if (et_g3c4_private_p2g2_terminal_ids_clone_release_v1(clone) != 0)
    return -1;
  return 0;
}

void et_g3c4_terminal_close_test_flush_v1(void) {
  fflush(stdout);
}
