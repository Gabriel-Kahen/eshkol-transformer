/* Test-only native bridge for the opt-in Eshkol P2/G2 multi-token + EOS
 * generation facade gate. */
#include "p2_g2_terminal_i1_clone_native.c"

int64_t et_g3c4_facade_test_live_terminal_output_count_v1(void) {
  int64_t count = 0;
  const et_g3c4_transport_header_internal *header;
  for (header = et_g3c4_transport_registry; header != NULL;
       header = header->registry_next) {
    if (header->kind == ET_G3C4_OUTPUT_KIND &&
        header->state != ET_G3C4_CONTEXT_DEAD)
      count++;
  }
  return count;
}

int64_t et_g3c4_facade_test_generator_rng_word_v1(
    void *context_candidate, int64_t index) {
  et_g3c4_context_internal *context =
      et_g3c4_admit_idle_call(context_candidate);
  if (context == NULL || index < 0 || index >= 4) return -1;
  return context->generator_rng_words[index];
}

int64_t et_g3c4_facade_test_input_length_v1(
    void *input_candidate, int64_t new_length) {
  et_g3c4_input_internal *input = et_g3c4_admit_input(input_candidate, 0);
  if (input == NULL || (new_length != 1 && new_length != 2)) return -1;
  input->length = new_length;
  return 0;
}
