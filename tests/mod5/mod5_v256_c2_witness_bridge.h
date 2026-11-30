#ifndef ESHKOL_TEST_MOD5_V256_C2_WITNESS_BRIDGE_H
#define ESHKOL_TEST_MOD5_V256_C2_WITNESS_BRIDGE_H

#include "eshkol_transformer/kernel_abi.h"
#include "f32_parameter_internal.h"

#include <stdint.h>

/* Test-only native bridge for the width-16 V=256 MOD5 Eshkol C2 witness.
 * Bytevector arguments receive the Eshkol bytevector header pointer
 * (int64_t length followed by payload bytes). */

et_f32_parameter *et_mod5_v256_c2_test_parameter_v1(
    int64_t slot, int64_t tied, void *bytes_header, int64_t byte_length);

int64_t et_mod5_v256_c2_test_copy_tokens_v1(
    const et_kernel_tensor_view_v1 *view, void *out_bytes_header);

int64_t et_mod5_v256_c2_test_full_mask_v1(
    const et_kernel_tensor_view_v1 *view);

/* mode:
 *   0 = untied forward + backward (commits gradients via mod5_v256_c2_transfer)
 *   1 = tied forward + backward (p11 must equal p9; commits summed slot 9 grad)
 *   2 = untied forward-only (writes loss and logits, touches no gradients)
 *   3 = tied forward-only (p11 must equal p9; writes loss and logits only)
 */
int64_t et_mod5_v256_c2_test_run_v1(
    int64_t mode, void *inputs_header, void *targets_header, void *loss_header,
    void *logits_header, et_f32_parameter *p0, et_f32_parameter *p1,
    et_f32_parameter *p2, et_f32_parameter *p3, et_f32_parameter *p4,
    et_f32_parameter *p5, et_f32_parameter *p6, et_f32_parameter *p7,
    et_f32_parameter *p8, et_f32_parameter *p9, et_f32_parameter *p10,
    et_f32_parameter *p11);

#endif
