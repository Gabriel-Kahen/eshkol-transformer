#ifndef ESHKOL_TRANSFORMER_CONSTRAINED_BEAM_ESHKOL_BRIDGE_H
#define ESHKOL_TRANSFORMER_CONSTRAINED_BEAM_ESHKOL_BRIDGE_H

#include "eshkol_transformer/constrained_beam_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Opt-in Eshkol AOT bridge for et_constrained_beam_step_v1.
 *
 * Composes with beam_search_eshkol_bridge.h (caller-owned et_beam_state_v1,
 * et_beam_config_v1, and et_beam_hypothesis_v1 buffers initialized, queried,
 * and finalized through BEAM5 AOT helpers) and adds:
 *   1. Explicit opaque CD5 vocabulary-index handle lifecycle bounded to
 *      BEAM5's vocabulary limits (ET_BEAM_MIN_VOCAB..ET_BEAM_MAX_VOCAB).
 *   2. Fail-closed, zero-allocation constrained beam step dispatch over
 *      et_constrained_beam_step_v1.
 *   3. Checked raw-buffer helpers for CPU binary32 logits, byte tables,
 *      state snapshot/comparison, and exact IEEE-754 binary64 bit inspection.
 *
 * All buffer and handle pointers are accepted as void * so raw Eshkol FFI
 * addresses (including intentionally misaligned ptr-add addresses) are
 * validated cleanly without misaligned-pointer UB.
 */
typedef struct et_cb_aot_index et_cb_aot_index;

/* ---- CD5 Vocabulary-Index Handle Lifecycle (returns et_cd_status) ---- */

/*
 * Compile a literal-choices DFA from packed choice bytes + u32 offset/length
 * tables and bind it to a token vocabulary from packed token bytes + u32
 * offset/length tables.
 *
 * Bounds:
 *   - 1 <= num_choices <= ET_CD_MAX_CHOICES
 *   - 1 <= choice_lens[i] <= ET_CD_MAX_CHOICE_BYTES
 *   - ET_BEAM_MIN_VOCAB (2) <= vocab_size <= ET_BEAM_MAX_VOCAB (4096)
 *   - 0 <= eos_token_id < vocab_size
 *   - token_lens[t] <= ET_CD_MAX_TOKEN_BYTES (0 is permitted for non-emittable
 *     or EOS tokens; offsets must still lie within [0, vocab_bytes_len]).
 *   - All buffers must be aligned and non-wrapping, and out_index_cell must
 *     not overlap any input buffer.
 *
 * On any error, *out_index_cell is preserved untouched with no leaked memory.
 */
int32_t et_cb_aot_index_create_literal_choices(
    void *out_index_cell, const void *choices_bytes, int64_t choices_bytes_len,
    const void *choice_offsets_u32, const void *choice_lens_u32,
    int64_t num_choices, const void *vocab_bytes, int64_t vocab_bytes_len,
    const void *token_offsets_u32, const void *token_lens_u32,
    int64_t vocab_size, int64_t eos_token_id);

/*
 * Parse a checksummed CD5 binary DFA artifact (ETCD1000 v1.0) and bind it to
 * a token vocabulary from packed token bytes + u32 offset/length tables.
 *
 * Enforces the same vocabulary bounds, alignment, aliasing, and failure
 * atomicity rules as et_cb_aot_index_create_literal_choices, returning exact
 * CD5 error codes on truncated, malformed, or tampered artifacts.
 */
int32_t et_cb_aot_index_create_from_artifact(
    void *out_index_cell, const void *artifact_bytes, int64_t artifact_len,
    const void *vocab_bytes, int64_t vocab_bytes_len,
    const void *token_offsets_u32, const void *token_lens_u32,
    int64_t vocab_size, int64_t eos_token_id);

/*
 * Destroy an index handle created by et_cb_aot_index_create_* (at most once).
 * NULL is a safe no-op; misaligned or invalid live-memory handles fail closed.
 */
void et_cb_aot_index_destroy(void *index_handle);

/*
 * Inspect a live index handle. Returns -1 on NULL, misaligned, or invalid
 * handle.
 */
int64_t et_cb_aot_index_vocab_size(const void *index_handle);
int64_t et_cb_aot_index_eos_token_id(const void *index_handle);
int64_t et_cb_aot_index_num_states(const void *index_handle);
int64_t et_cb_aot_index_live_states(const void *index_handle);
int64_t et_cb_aot_index_start_state(const void *index_handle);

/* ---- Constrained Beam Step Dispatch (returns et_beam_status) ---- */

/*
 * Zero-allocation, failure-atomic wrapper over et_constrained_beam_step_v1.
 * Validates pointer alignment, handle magic, non-negative dimensions, and
 * handle/state/logit disjointness before delegating to
 * et_constrained_beam_step_v1. On any error, state_buf is preserved
 * byte-for-byte untouched.
 */
int32_t et_cb_aot_step(void *state_buf, const void *index_handle,
                       const void *logits_f32, int64_t logits_rows,
                       int64_t logits_vocab);

/* ---- Checked Raw-Buffer & Bit-Inspection Helpers ---- */

/*
 * Store/load CPU binary32 (float) values in a caller-owned buffer.
 * Invalid, misaligned, or out-of-bounds stores return ET_BEAM_ERR_INVALID_ARG
 * without writing. Invalid loads return NaN.
 */
int32_t et_cb_aot_store_f32(void *buf, int64_t buf_bytes, int64_t index,
                            double value);
double et_cb_aot_load_f32(const void *buf, int64_t buf_bytes, int64_t index);

/*
 * Store/load unsigned bytes (u8) in a caller-owned buffer. Value must be in
 * [0, 255]. Invalid stores return ET_BEAM_ERR_INVALID_ARG without writing;
 * invalid loads return -1.
 */
int32_t et_cb_aot_store_u8(void *buf, int64_t buf_bytes, int64_t index,
                           int64_t value);
int64_t et_cb_aot_load_u8(const void *buf, int64_t buf_bytes, int64_t index);

/*
 * Checked disjoint byte copy and byte-for-byte equality comparison for
 * snapshotting and verifying atomic beam-state preservation across failures.
 *   copy_bytes : returns ET_BEAM_OK, ET_BEAM_ERR_INVALID_ARG, or
 *                ET_BEAM_ERR_ALIASING when dst and src overlap.
 *   bytes_equal: returns 1 if equal, 0 if unequal, or -1 on invalid args.
 */
int32_t et_cb_aot_copy_bytes(void *dst, const void *src, int64_t num_bytes);
int64_t et_cb_aot_bytes_equal(const void *a, const void *b, int64_t num_bytes);

/*
 * Reinterpret an IEEE-754 binary64 value as its exact 64-bit bit pattern
 * (returned as int64_t for bit-exact oracle parity checks in Eshkol AOT).
 */
int64_t et_cb_aot_f64_bits(double value);

#ifdef __cplusplus
}
#endif

#endif
