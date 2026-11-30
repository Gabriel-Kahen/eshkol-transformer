/* Test-only native bridge for the private Eshkol P2/G2 detached logical I1
 * clone and reader adapter gate. */
#include "p2_g2_terminal_close_native.c"

static et_i64_tensor_borrow *terminal_i1_clone_borrow;
static et_g3c4_terminal_ids_clone_internal *terminal_i1_borrowed_clone;

int64_t et_g3c4_terminal_i1_clone_test_borrow_v1(
    void *clone_candidate, int64_t begin) {
  et_g3c4_terminal_ids_clone_internal *clone =
      et_g3c4_terminal_ids_admit(clone_candidate, 0);
  et_i64_tensor_error error;
  if (clone == NULL || clone->ids == NULL) return -1;
  if (begin == 1 && terminal_i1_clone_borrow == NULL) {
    if (et_i64_tensor_borrow_begin_v1(
            clone->ids, &terminal_i1_clone_borrow, &error) != 0)
      return -1;
    terminal_i1_borrowed_clone = clone;
    return 0;
  }
  if (begin == 0 && terminal_i1_clone_borrow != NULL &&
      terminal_i1_borrowed_clone == clone) {
    if (et_i64_tensor_borrow_end_v1(
            &terminal_i1_clone_borrow, &error) != 0)
      return -1;
    terminal_i1_borrowed_clone = NULL;
    return 0;
  }
  return -1;
}

int64_t et_g3c4_terminal_i1_clone_test_state_v1(void *clone_candidate) {
  et_g3c4_terminal_ids_clone_internal *clone =
      et_g3c4_terminal_ids_admit(clone_candidate, 1);
  if (clone == NULL) return -1;
  if (clone->transport.state == ET_G3C4_CONTEXT_LIVE &&
      clone->transport.kind == ET_G3C4_TERMINAL_IDS_KIND &&
      clone->transport.magic == ET_G3C4_TERMINAL_IDS_MAGIC &&
      clone->ids != NULL &&
      (clone->logical_length == 1 || clone->logical_length == 2))
    return 1;
  if (clone->transport.state == ET_G3C4_CONTEXT_DEAD &&
      clone->ids == NULL && clone->logical_length == 0)
    return 2;
  return -1;
}

int64_t et_g3c4_terminal_i1_clone_test_shape_v1(void *clone_candidate) {
  et_g3c4_terminal_ids_clone_internal *clone =
      et_g3c4_terminal_ids_admit(clone_candidate, 0);
  et_i64_tensor_error error;
  uint64_t dim0 = 0u;
  if (clone == NULL || clone->ids == NULL) return -1;
  if (et_i64_tensor_shape_at_v1(clone->ids, 0u, &dim0, &error) != 0)
    return -1;
  if (dim0 != (uint64_t)clone->logical_length) return -1;
  return clone->logical_length;
}

int64_t et_g3c4_terminal_i1_clone_test_live_count_v1(void) {
  int64_t count = 0;
  const et_g3c4_transport_header_internal *header;
  for (header = et_g3c4_transport_registry; header != NULL;
       header = header->registry_next) {
    if (header->kind == ET_G3C4_TERMINAL_IDS_KIND &&
        header->state == ET_G3C4_CONTEXT_LIVE)
      count++;
  }
  return count;
}

void et_g3c4_terminal_i1_clone_test_fail_alloc_v1(int64_t cut) {
  if (cut < 0)
    et_i64_tensor_test_reset_allocator_v1();
  else
    et_i64_tensor_test_fail_alloc_after_v1((size_t)cut);
}
