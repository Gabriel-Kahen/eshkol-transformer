#ifndef ESHKOL_TRANSFORMER_AC4_ESHKOL_BRIDGE_H
#define ESHKOL_TRANSFORMER_AC4_ESHKOL_BRIDGE_H

#include "eshkol_transformer/ac4_checkpointing_abi.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ET_AC4_ESHKOL_BRIDGE_ABI_MAJOR 1u
#define ET_AC4_ESHKOL_BRIDGE_ABI_MINOR 0u
#define ET_AC4_ESHKOL_MAX_SESSIONS 64u
#define ET_AC4_ESHKOL_SHAPE_ROW_COUNT 4u

/*
 * Uniform signed return convention across all Eshkol AOT bridge entry points:
 *   >= 0 : success (status 0, positive handle ID, byte count, replay count,
 *          parameter count, or non-negative IEEE-754 bit pattern)
 *   <  0 : explicit fail-closed error code
 *
 * Codes -1..-8 mirror negated et_ac4_status values; -9..-10 report bridge
 * slot-table / allocation capacity and invalid/stale/released handle errors.
 */
enum {
  ET_AC4_ESHKOL_OK = 0,
  ET_AC4_ESHKOL_ERR_INVALID_ARG = -(int)ET_AC4_INVALID_ARGUMENT,
  ET_AC4_ESHKOL_ERR_SHAPE_MISMATCH = -(int)ET_AC4_SHAPE_MISMATCH,
  ET_AC4_ESHKOL_ERR_UNSUPPORTED = -(int)ET_AC4_UNSUPPORTED,
  ET_AC4_ESHKOL_ERR_ALIASING = -(int)ET_AC4_ALIASING,
  ET_AC4_ESHKOL_ERR_ACTIVATION_LIMIT = -(int)ET_AC4_ACTIVATION_LIMIT,
  ET_AC4_ESHKOL_ERR_WORKSPACE_TOO_SMALL = -(int)ET_AC4_WORKSPACE_TOO_SMALL,
  ET_AC4_ESHKOL_ERR_NUMERIC = -(int)ET_AC4_NUMERIC_ERROR,
  ET_AC4_ESHKOL_ERR_PROVIDER = -(int)ET_AC4_PROVIDER_ERROR,
  ET_AC4_ESHKOL_ERR_CAPACITY = -9,
  ET_AC4_ESHKOL_ERR_INVALID_HANDLE = -10
};

/*
 * Verified AC4 shape rows (batch, tokens, query_heads, kv_heads, head_dim):
 *   row 0 : (1, 2, 2, 1, 2)  D=4, V=2
 *   row 1 : (2, 3, 4, 1, 2)  D=8, V=2
 *   row 2 : (2, 3, 4, 2, 2)  D=8, V=4  (GQA)
 *   row 3 : (2, 3, 2, 2, 2)  D=4, V=4  (MHA)
 */

/* C11 struct-based planner query (leaves *out_memory untouched on failure). */
int32_t et_ac4_eshkol_plan_workspace(int64_t layers, int64_t shape_row,
                                     int64_t policy, int64_t stride_k,
                                     et_ac4_memory_v1 *out_memory);

/* Pointer-free scalar planner queries for Eshkol AOT FFI. */
int64_t et_ac4_eshkol_plan_workspace_bytes(int64_t layers, int64_t shape_row,
                                           int64_t policy, int64_t stride_k);
int64_t et_ac4_eshkol_plan_activation_peak_bytes(int64_t layers,
                                                 int64_t shape_row,
                                                 int64_t policy,
                                                 int64_t stride_k);
int64_t et_ac4_eshkol_plan_replay_forwards(int64_t layers, int64_t shape_row,
                                           int64_t policy, int64_t stride_k);

/* Opaque generation-tagged handle lifecycle for Eshkol AOT FFI. */
int64_t et_ac4_eshkol_session_create(int64_t layers, int64_t shape_row,
                                     int64_t policy, int64_t stride_k,
                                     double dropout_rate, int64_t seed);
int64_t et_ac4_eshkol_session_set_activation_cap(int64_t handle,
                                                 int64_t cap_bytes);
int64_t et_ac4_eshkol_session_step(int64_t handle, int64_t step_idx, double lr);
int64_t et_ac4_eshkol_session_last_loss_bits(int64_t handle);
int64_t et_ac4_eshkol_session_last_replays(int64_t handle);
int64_t et_ac4_eshkol_session_workspace_bytes(int64_t handle);
int64_t et_ac4_eshkol_session_activation_peak_bytes(int64_t handle);
int64_t et_ac4_eshkol_session_param_count(int64_t handle);
int64_t et_ac4_eshkol_session_param_bits(int64_t handle, int64_t idx);
int64_t et_ac4_eshkol_session_destroy(int64_t handle);
int64_t et_ac4_eshkol_live_handle_count(void);

#ifdef __cplusplus
}
#endif

#endif
