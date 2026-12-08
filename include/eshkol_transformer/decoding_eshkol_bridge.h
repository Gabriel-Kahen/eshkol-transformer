#ifndef ESHKOL_TRANSFORMER_DECODING_ESHKOL_BRIDGE_H
#define ESHKOL_TRANSFORMER_DECODING_ESHKOL_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Public ABI version for the Wave 5 Eshkol decoding handle bridge. */
#define ET_DECODING_ESHKOL_ABI_MAJOR 1u
#define ET_DECODING_ESHKOL_ABI_MINOR 0u

/* Maximum simultaneously live opaque handles across all decoding domains. */
#define ET_DECODING_ESHKOL_MAX_HANDLES 64u

/* Explicit fail-closed status codes (non-negative returns indicate success,
 * handles are strictly > 0, and negative values indicate errors). */
enum {
  ET_DEC_OK = 0,
  ET_DEC_ERR_INVALID_HANDLE = -1001,
  ET_DEC_ERR_INVALID_ARG = -1002,
  ET_DEC_ERR_CAPACITY = -1003,
  ET_DEC_ERR_STATE = -1004,
  ET_DEC_ERR_NOMEM = -1005,
  ET_DEC_ERR_OOM_BLOCKS = -1006,
  ET_DEC_ERR_NONFINITE = -1007,
  ET_DEC_ERR_NO_VALID_TOKENS = -1008,
  ET_DEC_ERR_CALLBACK = -1009,
  ET_DEC_ERR_UNDERLYING = -1010
};

/* Global live handle counter for strict teardown verification. */
int64_t et_decoding_eshkol_live_handles(void);

/* ---- Pillar 1: PKV5 Context-Bound CoW Paged KV ---- */

int64_t et_decoding_eshkol_pkv_pool_create(int64_t block_size,
                                           int64_t num_blocks,
                                           int64_t max_blocks_per_seq,
                                           int64_t n_kv_heads, int64_t head_dim,
                                           int64_t ctx_tag);
int32_t et_decoding_eshkol_pkv_pool_destroy(int64_t pool_handle);

int64_t et_decoding_eshkol_pkv_seq_alloc(int64_t pool_handle);
int64_t et_decoding_eshkol_pkv_seq_fork(int64_t pool_handle,
                                        int64_t parent_seq_id);
int32_t et_decoding_eshkol_pkv_seq_append_token_pattern(int64_t pool_handle,
                                                        int64_t seq_id,
                                                        int64_t pattern_seed);
int32_t et_decoding_eshkol_pkv_seq_truncate(int64_t pool_handle, int64_t seq_id,
                                            int64_t new_len);
int32_t et_decoding_eshkol_pkv_seq_free(int64_t pool_handle, int64_t seq_id);

int64_t et_decoding_eshkol_pkv_pool_used_blocks(int64_t pool_handle);
int64_t et_decoding_eshkol_pkv_pool_free_blocks(int64_t pool_handle);
int64_t et_decoding_eshkol_pkv_pool_active_seqs(int64_t pool_handle);
int64_t et_decoding_eshkol_pkv_pool_cow_copies(int64_t pool_handle);
int64_t et_decoding_eshkol_pkv_seq_len(int64_t pool_handle, int64_t seq_id);
int64_t et_decoding_eshkol_pkv_seq_phys_block(int64_t pool_handle,
                                              int64_t seq_id,
                                              int64_t logical_block);
int64_t et_decoding_eshkol_pkv_block_refcount(int64_t pool_handle,
                                              int64_t block_id);
int64_t et_decoding_eshkol_pkv_seq_read_k0_bits(int64_t pool_handle,
                                                int64_t seq_id, int64_t pos);

/* ---- Pillar 2: CD5 / BCD5 Byte-DFA Constrained Beam Search (T2 Vocab) ---- */

/* Compile pipe-delimited ('|') literal choices into a byte-level CD5 DFA
 * paired with a deterministic native T2 BPE vocabulary trained on the choices
 * (256 byte tokens + learned merges + EOS special token). */
int64_t et_decoding_eshkol_dfa_compile_choices(const char *choices_delim,
                                               int64_t byte_len);
int32_t et_decoding_eshkol_dfa_destroy(int64_t dfa_handle);
int64_t et_decoding_eshkol_dfa_vocab_size(int64_t dfa_handle);
int64_t et_decoding_eshkol_dfa_eos_id(int64_t dfa_handle);
int64_t et_decoding_eshkol_dfa_find_token(int64_t dfa_handle,
                                          const char *token_bytes,
                                          int64_t token_len);

/* Create an independent constrained beam engine bound to a copy of the DFA
 * and T2 vocabulary index. Destroying dfa_handle afterward is safe. */
int64_t et_decoding_eshkol_cd_beam_create(int64_t beam_width, int64_t eos_id,
                                          int64_t dfa_handle);
int32_t et_decoding_eshkol_cd_beam_destroy(int64_t beam_handle);

/* Advance one step via real et_constrained_beam_step_v1 on contiguous CPU f32
 * logits. preferred_token_id receives +6.0f; if forbidden_boost_token_id >= 0
 * it receives +50.0f (masked to -INFINITY by CD5 if disallowed).
 * inject_nonfinite: 0=finite, 1=NaN, 2=+Inf, 3=-Inf (atomic zero-mutation). */
int32_t et_decoding_eshkol_cd_beam_step_pattern(
    int64_t beam_handle, int64_t preferred_token_id,
    int64_t forbidden_boost_token_id, int64_t inject_nonfinite);

int64_t et_decoding_eshkol_cd_beam_active_count(int64_t beam_handle);
int64_t et_decoding_eshkol_cd_beam_finished_count(int64_t beam_handle);
int64_t et_decoding_eshkol_cd_beam_steps_done(int64_t beam_handle);
int64_t et_decoding_eshkol_cd_beam_is_done(int64_t beam_handle);
int64_t et_decoding_eshkol_cd_beam_best_gen_len(int64_t beam_handle);
int64_t et_decoding_eshkol_cd_beam_best_token_at(int64_t beam_handle,
                                                 int64_t gen_index);
/* Finalize a completed constrained beam search, decode the winning generated
 * tokens (excluding trailing EOS) with T2 BPE, and verify exact acceptance by
 * the compiled byte-DFA. Returns 1 on accept, 0 on reject, negative on error. */
int64_t et_decoding_eshkol_cd_beam_finalize_check(int64_t beam_handle);

/* ---- Pillar 3: SPEC5 Greedy Paged-KV Speculative Round ---- */

/* Create a handle-owned draft+target paged-KV speculative session prefilled
 * with prefix_len deterministic prompt tokens across two distinct pools. */
int64_t et_decoding_eshkol_spec_round_create(int64_t block_size,
                                             int64_t num_blocks,
                                             int64_t prefix_len);
int32_t et_decoding_eshkol_spec_round_destroy(int64_t spec_handle);

/* Execute one real et_spec_paged_round_greedy_v1 step with horizon drafts,
 * match_count in [0, horizon] matching target argmax (full-accept+bonus when
 * match_count == horizon; mid-draft-reject+truncate+correction when < horizon).
 * When fail_callback != 0, the recompute callback returns a nonzero error code
 * to prove atomic rollback of temporary children and block refcounts. */
int32_t et_decoding_eshkol_spec_round_step(int64_t spec_handle, int64_t horizon,
                                           int64_t match_count,
                                           int64_t fail_callback);

/* Commit the pending round's child sequences as the new parents (freeing old
 * parents) or discard the pending children (retaining existing parents). */
int32_t et_decoding_eshkol_spec_round_commit(int64_t spec_handle);
int32_t et_decoding_eshkol_spec_round_discard(int64_t spec_handle);

int64_t et_decoding_eshkol_spec_round_proposed(int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_accepted(int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_emitted(int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_rejected(int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_emitted_token(int64_t spec_handle,
                                                    int64_t idx);
int64_t et_decoding_eshkol_spec_round_parent_len(int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_child_len(int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_target_used_blocks(int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_target_active_seqs(int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_target_block0_refcount(
    int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_draft_used_blocks(int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_draft_active_seqs(int64_t spec_handle);
int64_t et_decoding_eshkol_spec_round_draft_block0_refcount(
    int64_t spec_handle);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_TRANSFORMER_DECODING_ESHKOL_BRIDGE_H */
