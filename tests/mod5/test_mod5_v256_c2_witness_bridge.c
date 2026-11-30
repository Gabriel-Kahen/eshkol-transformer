/* Unit & sanitizer test for the MOD5 V256 C2 witness native bridge. */
#include "mod5_v256_c2_witness_bridge.h"

#include "mod5_v256_c2_transfer.h"
#include "o2_optimizer_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

enum {
  TOKENS = 8,
  LOGIT_BYTES = TOKENS * 256 * 4,
  UNTIED_PARAMS = 12,
  TIED_PARAMS = 11
};

static const uint8_t DOCUMENTS[6][TOKENS + 1] = {
    {0u, 34u, 34u, 197u, 4u, 7u, 219u, 12u, 255u},
    {163u, 5u, 13u, 230u, 17u, 5u, 111u, 27u, 31u},
    {127u, 140u, 253u, 23u, 129u, 94u, 23u, 89u, 41u},
    {54u, 67u, 92u, 54u, 203u, 109u, 126u, 9u, 190u},
    {200u, 240u, 120u, 16u, 120u, 72u, 36u, 18u, 1u},
    {85u, 186u, 3u, 222u, 245u, 56u, 245u, 251u, 2u},
};

typedef struct bv8 {
  int64_t length;
  unsigned char data[8];
} bv8;

typedef struct bv_logits {
  int64_t length;
  unsigned char data[LOGIT_BYTES];
} bv_logits;

typedef struct bv_empty {
  int64_t length;
} bv_empty;

static uint64_t load_u64_le(const unsigned char *bytes) {
  uint64_t out = 0u;
  for (size_t i = 0u; i < 8u; ++i)
    out |= (uint64_t)bytes[i] << (8u * i);
  return out;
}

static void check_row_views(void) {
  const uint64_t shape[2] = {1u, TOKENS};
  int64_t tokens_i64[TOKENS] = {0, 34, 34, 197, 4, 7, 219, 12};
  uint8_t mask_ok[TOKENS] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u};
  uint8_t mask_bad[TOKENS] = {1u, 1u, 1u, 0u, 1u, 1u, 1u, 1u};

  et_kernel_tensor_view_v1 tok_view = {
      ET_KERNEL_TENSOR_VIEW_V1_0_SIZE,
      tokens_i64,
      sizeof(tokens_i64),
      "i64",
      "cpu",
      ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR,
      0u,
      2u,
      shape,
  };
  et_kernel_tensor_view_v1 mask_view = {
      ET_KERNEL_TENSOR_VIEW_V1_0_SIZE,
      mask_ok,
      sizeof(mask_ok),
      "bool",
      "cpu",
      ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR,
      0u,
      2u,
      shape,
  };
  bv8 out = {.length = TOKENS, .data = {0}};
  CHECK(et_mod5_v256_c2_test_copy_tokens_v1(&tok_view, &out) == 0);
  CHECK(memcmp(out.data, DOCUMENTS[0], TOKENS) == 0);
  CHECK(et_mod5_v256_c2_test_full_mask_v1(&mask_view) == 1);

  /* Negative view checks: bad mask, out-of-range token, wrong bytevector len. */
  mask_view.data = mask_bad;
  CHECK(et_mod5_v256_c2_test_full_mask_v1(&mask_view) == 0);

  tokens_i64[7] = 256;
  out.data[0] = 0x5au;
  CHECK(et_mod5_v256_c2_test_copy_tokens_v1(&tok_view, &out) != 0);
  CHECK(out.data[0] == 0x5au);

  tokens_i64[7] = 12;
  out.length = 7;
  CHECK(et_mod5_v256_c2_test_copy_tokens_v1(&tok_view, &out) != 0);
}

static void check_variant(int tied, uint64_t expected_final_doc0_loss_bits) {
  const size_t count = tied ? (size_t)TIED_PARAMS : (size_t)UNTIED_PARAMS;
  et_f32_parameter *params[UNTIED_PARAMS] = {NULL};
  bv_empty empty = {.length = 0};

  /* Negative parameter construction checks. */
  CHECK(et_mod5_v256_c2_test_parameter_v1(11, 1, &empty, 0) == NULL);
  CHECK(et_mod5_v256_c2_test_parameter_v1(12, 0, &empty, 0) == NULL);
  CHECK(et_mod5_v256_c2_test_parameter_v1(0, 2, &empty, 0) == NULL);
  CHECK(et_mod5_v256_c2_test_parameter_v1(0, 0, &empty, 4) == NULL);

  for (size_t slot = 0u; slot < count; ++slot) {
    params[slot] =
        et_mod5_v256_c2_test_parameter_v1((int64_t)slot, tied, &empty, 0);
    CHECK(params[slot] != NULL);
    CHECK(et_f32_parameter_bind_identity_v1(params[slot], params[slot],
                                            NULL) == 0);
  }
  if (tied)
    params[11] = params[9];

  /* Create O2 AdamW with identical clip/schedule/options to O2 witness. */
  et_o2_optimizer_builder *builder = NULL;
  CHECK(et_o2_optimizer_builder_create_v1(count, ET_O2_CLIP_GLOBAL_L2,
                                          UINT32_C(0x3f000000),
                                          ET_O2_SCHEDULE_LINEAR, 4u, 6u,
                                          UINT32_C(0x3e800000), &builder,
                                          NULL) == 0);
  for (size_t slot = 0u; slot < count; ++slot) {
    const uint32_t delta = (uint32_t)slot * UINT32_C(0x4000);
    CHECK(et_o2_optimizer_builder_set_v1(
              builder, slot, params[slot], params[slot],
              UINT32_C(0x3c800000) + delta, UINT32_C(0x3f600000) + delta,
              UINT32_C(0x3f780000) + delta, UINT32_C(0x35800000) + delta,
              UINT32_C(0x3c800000) + delta, NULL) == 0);
  }
  et_o2_optimizer *opt = NULL;
  CHECK(et_o2_optimizer_builder_finish_v1(&builder, &opt, NULL) == 0);

  bv8 in_bv = {.length = TOKENS};
  bv8 tgt_bv = {.length = TOKENS};
  bv8 loss_bv = {.length = 8};
  bv_logits *logits_bv = calloc(1u, sizeof(*logits_bv));
  CHECK(logits_bv != NULL);
  logits_bv->length = LOGIT_BYTES;

  /* Negative run checks: bad mode, tied/untied p11 mismatch, wrong len. */
  memcpy(in_bv.data, DOCUMENTS[0], TOKENS);
  memcpy(tgt_bv.data, DOCUMENTS[0] + 1, TOKENS);
  memset(loss_bv.data, 0xaa, sizeof(loss_bv.data));
  CHECK(et_mod5_v256_c2_test_run_v1(
            4, &in_bv, &tgt_bv, &loss_bv, logits_bv, params[0], params[1],
            params[2], params[3], params[4], params[5], params[6], params[7],
            params[8], params[9], params[10], params[11]) != 0);
  CHECK(et_mod5_v256_c2_test_run_v1(
            tied ? 0 : 1, &in_bv, &tgt_bv, &loss_bv, logits_bv, params[0],
            params[1], params[2], params[3], params[4], params[5], params[6],
            params[7], params[8], params[9], params[10], params[11]) != 0);
  /* Output buffers must remain untouched on rejected calls. */
  for (size_t i = 0u; i < 8u; ++i)
    CHECK(loss_bv.data[i] == 0xaa);

  /* Forward-only check at step 0, then 6 full training steps. */
  CHECK(et_mod5_v256_c2_test_run_v1(
            tied ? 3 : 2, &in_bv, &tgt_bv, &loss_bv, logits_bv, params[0],
            params[1], params[2], params[3], params[4], params[5], params[6],
            params[7], params[8], params[9], params[10], params[11]) == 0);
  double initial_loss = 0.0;
  uint64_t initial_bits = load_u64_le(loss_bv.data);
  memcpy(&initial_loss, &initial_bits, sizeof(initial_loss));
  CHECK(isfinite(initial_loss) && initial_loss > 0.0);

  for (size_t step = 0u; step < 6u; ++step) {
    memcpy(in_bv.data, DOCUMENTS[step], TOKENS);
    memcpy(tgt_bv.data, DOCUMENTS[step] + 1, TOKENS);
    CHECK(et_mod5_v256_c2_test_run_v1(
              tied ? 1 : 0, &in_bv, &tgt_bv, &loss_bv, logits_bv, params[0],
              params[1], params[2], params[3], params[4], params[5], params[6],
              params[7], params[8], params[9], params[10], params[11]) == 0);
    CHECK(et_o2_optimizer_step_v1(opt, NULL) == 0);
    CHECK(et_o2_optimizer_zero_grad_v1(opt, NULL) == 0);
  }

  /* Final doc-0 eval must match the exact O2 continuation witness loss bits! */
  memcpy(in_bv.data, DOCUMENTS[0], TOKENS);
  memcpy(tgt_bv.data, DOCUMENTS[0] + 1, TOKENS);
  CHECK(et_mod5_v256_c2_test_run_v1(
            tied ? 3 : 2, &in_bv, &tgt_bv, &loss_bv, logits_bv, params[0],
            params[1], params[2], params[3], params[4], params[5], params[6],
            params[7], params[8], params[9], params[10], params[11]) == 0);
  const uint64_t final_bits = load_u64_le(loss_bv.data);
  double final_loss = 0.0;
  memcpy(&final_loss, &final_bits, sizeof(final_loss));
  CHECK(isfinite(final_loss) && final_loss < initial_loss);
  if (expected_final_doc0_loss_bits != 0u) {
    CHECK(final_bits == expected_final_doc0_loss_bits);
  }
  printf("MOD5 V256 C2 witness bridge %s PASS: doc0=%.9f->%.9f bits=0x%016" PRIx64
         "\n",
         tied ? "tied" : "untied", initial_loss, final_loss, final_bits);

  free(logits_bv);
}

int main(void) {
  check_row_views();
  check_variant(0, UINT64_C(0x4015705f72c099da));
  check_variant(1, UINT64_C(0x4015a92929acfaa6));
  return EXIT_SUCCESS;
}
