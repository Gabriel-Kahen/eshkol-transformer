/* Fixed G3-G P2/G2 multi-token (1..2 + EOS) public boxed wrappers. */
#include "m3_package_bridge.c"

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_model_create_seeded_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_model_create_seeded_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_model_create_seeded_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_model_save_checkpoint_cabi_v1(eshkol_tagged_value_t arg0, eshkol_tagged_value_t arg1, eshkol_tagged_value_t arg2);
void et_e1b_public_g3_p2g2_model_save_checkpoint_v1(void *arg0, void *arg1, void *arg2, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_model_save_checkpoint_cabi_v1(*et_e1b_box_value_v1(arg0), *et_e1b_box_value_v1(arg1), *et_e1b_box_value_v1(arg2));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_model_load_checkpoint_cabi_v1(eshkol_tagged_value_t arg0, eshkol_tagged_value_t arg1);
void et_e1b_public_g3_p2g2_model_load_checkpoint_v1(void *arg0, void *arg1, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_model_load_checkpoint_cabi_v1(*et_e1b_box_value_v1(arg0), *et_e1b_box_value_v1(arg1));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generator_create_cabi_v1(eshkol_tagged_value_t arg0, eshkol_tagged_value_t arg1, eshkol_tagged_value_t arg2);
void et_e1b_public_g3_p2g2_generator_create_v1(void *arg0, void *arg1, void *arg2, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generator_create_cabi_v1(*et_e1b_box_value_v1(arg0), *et_e1b_box_value_v1(arg1), *et_e1b_box_value_v1(arg2));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generator_generate_cabi_v1(eshkol_tagged_value_t arg0, eshkol_tagged_value_t arg1);
void et_e1b_public_g3_p2g2_generator_generate_v1(void *arg0, void *arg1, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generator_generate_cabi_v1(*et_e1b_box_value_v1(arg0), *et_e1b_box_value_v1(arg1));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_input_create_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_input_create_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_input_create_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_result_token_count_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_result_token_count_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_result_token_count_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_result_stop_reason_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_result_stop_reason_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_result_stop_reason_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_result_ids_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_result_ids_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_result_ids_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_result_text_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_result_text_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_result_text_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_result_cache_length_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_result_cache_length_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_result_cache_length_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_result_rng_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_result_rng_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_result_rng_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_tensor_release_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_tensor_release_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_tensor_release_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_result_release_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_result_release_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_result_release_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generator_close_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generator_close_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generator_close_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_token_input_create_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_token_input_create_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_token_input_create_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generator_prefill_cabi_v1(eshkol_tagged_value_t arg0, eshkol_tagged_value_t arg1);
void et_e1b_public_g3_p2g2_generator_prefill_v1(void *arg0, void *arg1, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generator_prefill_cabi_v1(*et_e1b_box_value_v1(arg0), *et_e1b_box_value_v1(arg1));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generator_decode_step_cabi_v1(eshkol_tagged_value_t arg0, eshkol_tagged_value_t arg1);
void et_e1b_public_g3_p2g2_generator_decode_step_v1(void *arg0, void *arg1, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generator_decode_step_cabi_v1(*et_e1b_box_value_v1(arg0), *et_e1b_box_value_v1(arg1));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generation_logits_f32_bits_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generation_logits_f32_bits_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generation_logits_f32_bits_cabi_v1(*et_e1b_box_value_v1(arg0));
}

extern eshkol_tagged_value_t et_e1b_private_g3_p2g2_generator_cache_length_cabi_v1(eshkol_tagged_value_t arg0);
void et_e1b_public_g3_p2g2_generator_cache_length_v1(void *arg0, void *output) {
  et_e1b_ensure_private_initialized_v1();
  *et_e1b_box_value_v1(output) = et_e1b_private_g3_p2g2_generator_cache_length_cabi_v1(*et_e1b_box_value_v1(arg0));
}
