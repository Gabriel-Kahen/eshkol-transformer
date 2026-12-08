#include "eshkol_transformer/decoding_eshkol_bridge.h"

#include "eshkol_transformer/beam_search_abi.h"
#include "eshkol_transformer/constrained_beam_abi.h"
#include "eshkol_transformer/constrained_decode_abi.h"
#include "eshkol_transformer/paged_kv_abi.h"
#include "eshkol_transformer/spec_decode_abi.h"
#include "eshkol_transformer/spec_paged_round_abi.h"
#include "eshkol_transformer/t2_bpe_trainer_abi.h"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

/* ---- Opaque Generation-Tagged Handle Table ---- */

enum {
  ET_DEC_KIND_NONE = 0u,
  ET_DEC_KIND_PKV_POOL = 1u,
  ET_DEC_KIND_DFA = 2u,
  ET_DEC_KIND_CD_BEAM = 3u,
  ET_DEC_KIND_SPEC_ROUND = 4u
};

#define ET_DEC_HANDLE_MAGIC UINT64_C(0x57)

typedef struct et_dec_slot {
  uint32_t kind;
  uint32_t generation;
  void *obj;
} et_dec_slot;

static et_dec_slot g_slots[ET_DECODING_ESHKOL_MAX_HANDLES];
static uint32_t g_live_handles = 0u;

static int64_t handle_encode(uint32_t kind, uint32_t generation,
                             uint32_t slot) {
  const uint64_t encoded =
      (ET_DEC_HANDLE_MAGIC << 40u) | ((uint64_t)(kind & 0xFFu) << 32u) |
      ((uint64_t)(generation & 0xFFFFu) << 16u) | (uint64_t)(slot & 0xFFFFu);
  return (int64_t)encoded;
}

static int64_t handle_alloc(uint32_t kind, void *obj) {
  if (obj == NULL || kind == ET_DEC_KIND_NONE) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  for (uint32_t i = 0u; i < ET_DECODING_ESHKOL_MAX_HANDLES; ++i) {
    if (g_slots[i].kind == ET_DEC_KIND_NONE) {
      if (g_slots[i].generation == 0u) {
        g_slots[i].generation = 1u;
      }
      g_slots[i].kind = kind;
      g_slots[i].obj = obj;
      ++g_live_handles;
      return handle_encode(kind, g_slots[i].generation, i);
    }
  }
  return ET_DEC_ERR_CAPACITY;
}

static void *handle_lookup(int64_t handle, uint32_t expected_kind,
                           uint32_t *out_slot) {
  if (handle <= 0) {
    return NULL;
  }
  const uint64_t raw = (uint64_t)handle;
  if ((raw >> 48u) != 0u) {
    return NULL;
  }
  const uint32_t magic = (uint32_t)((raw >> 40u) & 0xFFu);
  const uint32_t kind = (uint32_t)((raw >> 32u) & 0xFFu);
  const uint32_t gen = (uint32_t)((raw >> 16u) & 0xFFFFu);
  const uint32_t slot = (uint32_t)(raw & 0xFFFFu);
  if (magic != (uint32_t)ET_DEC_HANDLE_MAGIC || kind != expected_kind ||
      gen == 0u || slot >= ET_DECODING_ESHKOL_MAX_HANDLES) {
    return NULL;
  }
  if (g_slots[slot].kind != expected_kind || g_slots[slot].generation != gen ||
      g_slots[slot].obj == NULL) {
    return NULL;
  }
  if (out_slot != NULL) {
    *out_slot = slot;
  }
  return g_slots[slot].obj;
}

static void handle_release(uint32_t slot) {
  g_slots[slot].kind = ET_DEC_KIND_NONE;
  g_slots[slot].obj = NULL;
  g_slots[slot].generation =
      (g_slots[slot].generation >= 0xFFFFu) ? 1u : (g_slots[slot].generation + 1u);
  if (g_live_handles > 0u) {
    --g_live_handles;
  }
}

int64_t et_decoding_eshkol_live_handles(void) {
  return (int64_t)g_live_handles;
}

/* ---- Deterministic Prefix Context & Error Mapping Helpers ---- */

static void fill_context_fingerprint(uint8_t out[ET_PAGED_KV_HASH_BYTES],
                                     const char *domain, uint64_t tag) {
  memset(out, 0, ET_PAGED_KV_HASH_BYTES);
  const size_t dlen = strlen(domain);
  const size_t copy_len = dlen < 16u ? dlen : 16u;
  memcpy(out, domain, copy_len);
  for (size_t i = 0u; i < 8u; ++i) {
    out[16u + i] = (uint8_t)((tag >> (i * 8u)) & 0xFFu);
    out[24u + i] = (uint8_t)(out[16u + i] ^ (uint8_t)(0xA5u + i));
  }
}

static void build_prefix_context(et_paged_kv_prefix_context_v1 *ctx,
                                 uint64_t tag) {
  fill_context_fingerprint(ctx->model, "PKV5-ESHKOL-MOD", tag);
  fill_context_fingerprint(ctx->tokenizer, "PKV5-ESHKOL-TOK", tag);
  fill_context_fingerprint(ctx->producer_config, "PKV5-ESHKOL-CFG", tag);
}

static int32_t map_pkv_status(et_paged_kv_status st) {
  switch (st) {
    case ET_PAGED_KV_OK:
      return ET_DEC_OK;
    case ET_PAGED_KV_ERR_OOM_BLOCKS:
      return ET_DEC_ERR_OOM_BLOCKS;
    case ET_PAGED_KV_ERR_OOM_SEQS:
    case ET_PAGED_KV_ERR_SEQ_FULL:
      return ET_DEC_ERR_CAPACITY;
    case ET_PAGED_KV_ERR_NONFINITE:
      return ET_DEC_ERR_NONFINITE;
    case ET_PAGED_KV_ERR_NOMEM:
      return ET_DEC_ERR_NOMEM;
    case ET_PAGED_KV_ERR_STATE:
      return ET_DEC_ERR_STATE;
    case ET_PAGED_KV_ERR_ARGUMENT:
    case ET_PAGED_KV_ERR_SHAPE:
    case ET_PAGED_KV_ERR_INVALID_SEQ:
    case ET_PAGED_KV_ERR_INVALID_RANGE:
    case ET_PAGED_KV_ERR_CONTEXT:
      return ET_DEC_ERR_INVALID_ARG;
    default:
      return ET_DEC_ERR_UNDERLYING;
  }
}

static int32_t map_beam_status(et_beam_status st) {
  switch (st) {
    case ET_BEAM_OK:
      return ET_DEC_OK;
    case ET_BEAM_ERR_NONFINITE:
      return ET_DEC_ERR_NONFINITE;
    case ET_BEAM_ERR_NO_VALID_TOKENS:
      return ET_DEC_ERR_NO_VALID_TOKENS;
    case ET_BEAM_ERR_STATE:
      return ET_DEC_ERR_STATE;
    case ET_BEAM_ERR_INVALID_ARG:
    case ET_BEAM_ERR_LIMIT:
      return ET_DEC_ERR_INVALID_ARG;
    default:
      return ET_DEC_ERR_UNDERLYING;
  }
}

static float det_dyadic_f32(uint64_t seed, size_t idx) {
  const uint64_t u = (seed * UINT64_C(37)) +
                     ((uint64_t)idx * UINT64_C(19)) + (uint64_t)(idx / 3u);
  const int32_t bucket = (int32_t)(u % UINT64_C(41)) - 20;
  return (float)bucket * 0.0625f;
}

/* ==========================================================================
 * Pillar 1: PKV5 Context-Bound CoW Paged KV
 * ========================================================================== */

typedef struct et_dec_pkv_obj {
  et_paged_kv_pool *pool;
  et_paged_kv_config cfg;
  et_paged_kv_prefix_context_v1 prefix_ctx;
  float *k_scratch;
  float *v_scratch;
  size_t tok_floats;
} et_dec_pkv_obj;

int64_t et_decoding_eshkol_pkv_pool_create(int64_t block_size,
                                           int64_t num_blocks,
                                           int64_t max_blocks_per_seq,
                                           int64_t n_kv_heads, int64_t head_dim,
                                           int64_t ctx_tag) {
  if (block_size < 1 || block_size > (int64_t)ET_PAGED_KV_MAX_BLOCK_SIZE ||
      num_blocks < 1 || num_blocks > (int64_t)ET_PAGED_KV_MAX_BLOCKS ||
      max_blocks_per_seq < 1 ||
      max_blocks_per_seq > (int64_t)ET_PAGED_KV_MAX_BLOCKS_PER_SEQ ||
      max_blocks_per_seq > num_blocks || n_kv_heads < 1 ||
      n_kv_heads > (int64_t)ET_PAGED_KV_MAX_KV_HEADS || head_dim < 1 ||
      head_dim > (int64_t)ET_PAGED_KV_MAX_HEAD_DIM || ctx_tag < 0) {
    return ET_DEC_ERR_INVALID_ARG;
  }

  et_paged_kv_config cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.num_blocks = (uint32_t)num_blocks;
  cfg.num_layers = 1u;
  cfg.num_kv_heads = (uint32_t)n_kv_heads;
  cfg.block_size = (uint32_t)block_size;
  cfg.head_dim = (uint32_t)head_dim;
  cfg.max_seqs = 32u;
  cfg.max_blocks_per_seq = (uint32_t)max_blocks_per_seq;
  cfg.reserved = 0u;

  const et_paged_kv_status v_st = et_paged_kv_validate_config(&cfg);
  if (v_st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(v_st);
  }

  et_dec_pkv_obj *obj = (et_dec_pkv_obj *)calloc(1u, sizeof(*obj));
  if (obj == NULL) {
    return ET_DEC_ERR_NOMEM;
  }
  obj->cfg = cfg;
  build_prefix_context(&obj->prefix_ctx, (uint64_t)ctx_tag);
  obj->tok_floats =
      (size_t)cfg.num_layers * (size_t)cfg.num_kv_heads * (size_t)cfg.head_dim;

  obj->k_scratch = (float *)calloc(obj->tok_floats, sizeof(float));
  obj->v_scratch = (float *)calloc(obj->tok_floats, sizeof(float));
  if (obj->k_scratch == NULL || obj->v_scratch == NULL) {
    free(obj->k_scratch);
    free(obj->v_scratch);
    free(obj);
    return ET_DEC_ERR_NOMEM;
  }

  const et_paged_kv_status c_st = et_paged_kv_create_with_prefix_context_v1(
      &obj->cfg, &obj->prefix_ctx, NULL, 0u, &obj->pool);
  if (c_st != ET_PAGED_KV_OK) {
    free(obj->k_scratch);
    free(obj->v_scratch);
    free(obj);
    return (int64_t)map_pkv_status(c_st);
  }

  const int64_t handle = handle_alloc(ET_DEC_KIND_PKV_POOL, obj);
  if (handle < 0) {
    et_paged_kv_destroy(obj->pool);
    free(obj->k_scratch);
    free(obj->v_scratch);
    free(obj);
    return handle;
  }
  return handle;
}

int32_t et_decoding_eshkol_pkv_pool_destroy(int64_t pool_handle) {
  uint32_t slot = 0u;
  et_dec_pkv_obj *obj = (et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, &slot);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  et_paged_kv_destroy(obj->pool);
  free(obj->k_scratch);
  free(obj->v_scratch);
  free(obj);
  handle_release(slot);
  return ET_DEC_OK;
}

int64_t et_decoding_eshkol_pkv_seq_alloc(int64_t pool_handle) {
  et_dec_pkv_obj *obj = (et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  uint32_t seq_id = 0u;
  const et_paged_kv_status st = et_paged_kv_seq_alloc(obj->pool, &seq_id);
  if (st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(st);
  }
  return (int64_t)seq_id;
}

int64_t et_decoding_eshkol_pkv_seq_fork(int64_t pool_handle,
                                        int64_t parent_seq_id) {
  et_dec_pkv_obj *obj = (et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (parent_seq_id < 0 || parent_seq_id > (int64_t)UINT32_MAX) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  uint32_t child_id = 0u;
  const et_paged_kv_status st =
      et_paged_kv_seq_fork(obj->pool, (uint32_t)parent_seq_id, &child_id);
  if (st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(st);
  }
  return (int64_t)child_id;
}

int32_t et_decoding_eshkol_pkv_seq_append_token_pattern(int64_t pool_handle,
                                                        int64_t seq_id,
                                                        int64_t pattern_seed) {
  et_dec_pkv_obj *obj = (et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (seq_id < 0 || seq_id > (int64_t)UINT32_MAX) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  const uint64_t seed_u = (uint64_t)pattern_seed;
  for (size_t i = 0u; i < obj->tok_floats; ++i) {
    obj->k_scratch[i] = det_dyadic_f32(seed_u, i);
    obj->v_scratch[i] = det_dyadic_f32(seed_u + UINT64_C(13), i);
  }
  const et_paged_kv_status st = et_paged_kv_append_token(
      obj->pool, (uint32_t)seq_id, obj->k_scratch, obj->v_scratch);
  return map_pkv_status(st);
}

int32_t et_decoding_eshkol_pkv_seq_truncate(int64_t pool_handle, int64_t seq_id,
                                            int64_t new_len) {
  et_dec_pkv_obj *obj = (et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (seq_id < 0 || seq_id > (int64_t)UINT32_MAX || new_len < 0 ||
      new_len > (int64_t)UINT32_MAX) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  return map_pkv_status(et_paged_kv_seq_truncate(obj->pool, (uint32_t)seq_id,
                                                 (uint32_t)new_len));
}

int32_t et_decoding_eshkol_pkv_seq_free(int64_t pool_handle, int64_t seq_id) {
  et_dec_pkv_obj *obj = (et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (seq_id < 0 || seq_id > (int64_t)UINT32_MAX) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  return map_pkv_status(et_paged_kv_seq_free(obj->pool, (uint32_t)seq_id));
}

int64_t et_decoding_eshkol_pkv_pool_used_blocks(int64_t pool_handle) {
  const et_dec_pkv_obj *obj = (const et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  et_paged_kv_stats stats;
  const et_paged_kv_status st = et_paged_kv_stats_get(obj->pool, &stats);
  if (st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(st);
  }
  return (int64_t)stats.used_blocks;
}

int64_t et_decoding_eshkol_pkv_pool_free_blocks(int64_t pool_handle) {
  const et_dec_pkv_obj *obj = (const et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  et_paged_kv_stats stats;
  const et_paged_kv_status st = et_paged_kv_stats_get(obj->pool, &stats);
  if (st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(st);
  }
  return (int64_t)stats.free_blocks;
}

int64_t et_decoding_eshkol_pkv_pool_active_seqs(int64_t pool_handle) {
  const et_dec_pkv_obj *obj = (const et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  et_paged_kv_stats stats;
  const et_paged_kv_status st = et_paged_kv_stats_get(obj->pool, &stats);
  if (st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(st);
  }
  return (int64_t)stats.active_seqs;
}

int64_t et_decoding_eshkol_pkv_pool_cow_copies(int64_t pool_handle) {
  const et_dec_pkv_obj *obj = (const et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  et_paged_kv_stats stats;
  const et_paged_kv_status st = et_paged_kv_stats_get(obj->pool, &stats);
  if (st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(st);
  }
  return (int64_t)stats.cow_copies;
}

int64_t et_decoding_eshkol_pkv_seq_len(int64_t pool_handle, int64_t seq_id) {
  const et_dec_pkv_obj *obj = (const et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (seq_id < 0 || seq_id > (int64_t)UINT32_MAX) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  uint32_t len = 0u;
  const et_paged_kv_status st =
      et_paged_kv_seq_len(obj->pool, (uint32_t)seq_id, &len);
  if (st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(st);
  }
  return (int64_t)len;
}

int64_t et_decoding_eshkol_pkv_seq_phys_block(int64_t pool_handle,
                                              int64_t seq_id,
                                              int64_t logical_block) {
  const et_dec_pkv_obj *obj = (const et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (seq_id < 0 || seq_id > (int64_t)UINT32_MAX || logical_block < 0 ||
      logical_block >= (int64_t)obj->cfg.max_blocks_per_seq) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  uint32_t table[ET_PAGED_KV_MAX_BLOCKS_PER_SEQ];
  uint32_t count = 0u;
  const et_paged_kv_status st = et_paged_kv_seq_block_table(
      obj->pool, (uint32_t)seq_id, table, obj->cfg.max_blocks_per_seq, &count);
  if (st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(st);
  }
  if ((uint32_t)logical_block >= count) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  return (int64_t)table[logical_block];
}

int64_t et_decoding_eshkol_pkv_block_refcount(int64_t pool_handle,
                                              int64_t block_id) {
  const et_dec_pkv_obj *obj = (const et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (block_id < 0 || block_id > (int64_t)UINT32_MAX) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  uint32_t refcount = 0u;
  const et_paged_kv_status st =
      et_paged_kv_block_refcount(obj->pool, (uint32_t)block_id, &refcount);
  if (st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(st);
  }
  return (int64_t)refcount;
}

int64_t et_decoding_eshkol_pkv_seq_read_k0_bits(int64_t pool_handle,
                                                int64_t seq_id, int64_t pos) {
  et_dec_pkv_obj *obj = (et_dec_pkv_obj *)handle_lookup(
      pool_handle, ET_DEC_KIND_PKV_POOL, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (seq_id < 0 || seq_id > (int64_t)UINT32_MAX || pos < 0 ||
      pos > (int64_t)UINT32_MAX) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  const et_paged_kv_status st = et_paged_kv_read_token(
      obj->pool, (uint32_t)seq_id, (uint32_t)pos, 0u, 0u, obj->k_scratch,
      obj->v_scratch);
  if (st != ET_PAGED_KV_OK) {
    return (int64_t)map_pkv_status(st);
  }
  uint32_t bits = 0u;
  memcpy(&bits, &obj->k_scratch[0], sizeof(bits));
  return (int64_t)(uint64_t)bits;
}

/* ==========================================================================
 * Pillar 2: CD5 / BCD5 Byte-DFA Constrained Beam Search (Native T2 Vocab)
 * ========================================================================== */

typedef struct et_dec_dfa_obj {
  et_cd_dfa *dfa;
  et_t2_bpe_model *t2;
  et_t2_bpe_info t2_info;
} et_dec_dfa_obj;

typedef struct et_dec_cd_beam_obj {
  et_cd_dfa *dfa;
  et_t2_bpe_model *t2;
  et_t2_bpe_info t2_info;
  et_cd_vocab_index *vocab_index;
  et_beam_state_v1 beam;
  float *logits;
  uint32_t beam_width;
} et_dec_cd_beam_obj;

static int32_t clone_dfa(const et_cd_dfa *src, et_cd_dfa **out_dst) {
  size_t sz = 0u;
  if (et_cd_dfa_artifact_size(src, &sz) != ET_CD_OK || sz == 0u) {
    return ET_DEC_ERR_UNDERLYING;
  }
  uint8_t *buf = (uint8_t *)malloc(sz);
  if (buf == NULL) {
    return ET_DEC_ERR_NOMEM;
  }
  size_t written = 0u;
  uint8_t sha[ET_CD_SHA256_BYTES];
  et_cd_status st = et_cd_dfa_serialize(src, buf, sz, &written);
  if (st == ET_CD_OK) {
    st = et_cd_dfa_parse(buf, written, out_dst, sha);
  }
  free(buf);
  return st == ET_CD_OK ? ET_DEC_OK : ET_DEC_ERR_UNDERLYING;
}

static int32_t clone_t2(const et_t2_bpe_model *src,
                        et_t2_bpe_model **out_dst) {
  size_t sz = 0u;
  if (et_t2_bpe_serialize(src, NULL, 0u, &sz, NULL) != ET_T2_BPE_OK ||
      sz == 0u) {
    return ET_DEC_ERR_UNDERLYING;
  }
  uint8_t *buf = (uint8_t *)malloc(sz);
  if (buf == NULL) {
    return ET_DEC_ERR_NOMEM;
  }
  size_t written = 0u;
  et_t2_bpe_status st = et_t2_bpe_serialize(src, buf, sz, &written, NULL);
  if (st == ET_T2_BPE_OK) {
    st = et_t2_bpe_deserialize(buf, written, out_dst, NULL);
  }
  free(buf);
  return st == ET_T2_BPE_OK ? ET_DEC_OK : ET_DEC_ERR_UNDERLYING;
}

static int32_t build_t2_vocab_index(const et_cd_dfa *dfa,
                                    const et_t2_bpe_model *t2,
                                    const et_t2_bpe_info *info,
                                    et_cd_vocab_index **out_index) {
  const uint32_t V = info->vocab_size;
  uint8_t *storage = (uint8_t *)calloc((size_t)V, ET_T2_BPE_MAX_TOKEN_BYTES);
  const uint8_t **spellings =
      (const uint8_t **)calloc((size_t)V, sizeof(*spellings));
  size_t *lengths = (size_t *)calloc((size_t)V, sizeof(*lengths));
  if (storage == NULL || spellings == NULL || lengths == NULL) {
    free(storage);
    free(spellings);
    free(lengths);
    return ET_DEC_ERR_NOMEM;
  }

  for (uint32_t id = 0u; id < V; ++id) {
    uint8_t *dst = storage + (size_t)id * ET_T2_BPE_MAX_TOKEN_BYTES;
    size_t len = 0u;
    if (et_t2_bpe_token_bytes(t2, id, dst, ET_T2_BPE_MAX_TOKEN_BYTES, &len) !=
        ET_T2_BPE_OK) {
      free(storage);
      free(spellings);
      free(lengths);
      return ET_DEC_ERR_UNDERLYING;
    }
    spellings[id] = dst;
    lengths[id] = len;
  }

  const et_cd_status st = et_cd_vocab_index_build(
      dfa, spellings, lengths, V, info->eos_id, out_index);
  free(storage);
  free(spellings);
  free(lengths);
  return st == ET_CD_OK ? ET_DEC_OK : ET_DEC_ERR_UNDERLYING;
}

int64_t et_decoding_eshkol_dfa_compile_choices(const char *choices_delim,
                                               int64_t byte_len) {
  if (choices_delim == NULL || byte_len <= 0 || byte_len > 65536) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  const size_t total = (size_t)byte_len;
  const uint8_t *raw = (const uint8_t *)choices_delim;
  for (size_t i = 0u; i < total; ++i) {
    if (raw[i] == 0u) {
      return ET_DEC_ERR_INVALID_ARG;
    }
  }

  const uint8_t *ptrs[ET_CD_MAX_CHOICES];
  size_t lens[ET_CD_MAX_CHOICES];
  et_t2_bpe_document docs[ET_CD_MAX_CHOICES];
  size_t count = 0u;
  size_t start = 0u;

  for (size_t i = 0u; i <= total; ++i) {
    if (i == total || raw[i] == (uint8_t)'|') {
      const size_t seg_len = i - start;
      if (seg_len == 0u || seg_len > ET_CD_MAX_CHOICE_BYTES ||
          count >= ET_CD_MAX_CHOICES) {
        return ET_DEC_ERR_INVALID_ARG;
      }
      ptrs[count] = raw + start;
      lens[count] = seg_len;
      docs[count].bytes = raw + start;
      docs[count].byte_count = seg_len;
      ++count;
      start = i + 1u;
    }
  }
  if (count == 0u) {
    return ET_DEC_ERR_INVALID_ARG;
  }

  et_cd_dfa *dfa = NULL;
  const et_cd_status dfa_st =
      et_cd_dfa_compile_literal_choices(ptrs, lens, count, &dfa);
  if (dfa_st != ET_CD_OK) {
    return dfa_st == ET_CD_ERR_NOMEM ? ET_DEC_ERR_NOMEM
                                     : ET_DEC_ERR_INVALID_ARG;
  }

  et_t2_bpe_train_config t2_cfg;
  t2_cfg.target_vocab_size = 264u;
  t2_cfg.min_frequency = 2u;
  t2_cfg.special_mask = ET_T2_BPE_SPECIAL_EOS;

  et_t2_bpe_model *t2 = NULL;
  const et_t2_bpe_status t2_st = et_t2_bpe_train(docs, count, &t2_cfg, &t2);
  if (t2_st != ET_T2_BPE_OK) {
    et_cd_dfa_destroy(dfa);
    return t2_st == ET_T2_BPE_ERR_NOMEM ? ET_DEC_ERR_NOMEM
                                        : ET_DEC_ERR_UNDERLYING;
  }

  et_t2_bpe_info info;
  memset(&info, 0, sizeof(info));
  if (et_t2_bpe_get_info(t2, &info) != ET_T2_BPE_OK ||
      info.vocab_size < ET_BEAM_MIN_VOCAB ||
      info.vocab_size > ET_BEAM_MAX_VOCAB || info.eos_id >= info.vocab_size) {
    et_t2_bpe_destroy(t2);
    et_cd_dfa_destroy(dfa);
    return ET_DEC_ERR_UNDERLYING;
  }

  et_dec_dfa_obj *obj = (et_dec_dfa_obj *)calloc(1u, sizeof(*obj));
  if (obj == NULL) {
    et_t2_bpe_destroy(t2);
    et_cd_dfa_destroy(dfa);
    return ET_DEC_ERR_NOMEM;
  }
  obj->dfa = dfa;
  obj->t2 = t2;
  obj->t2_info = info;

  const int64_t handle = handle_alloc(ET_DEC_KIND_DFA, obj);
  if (handle < 0) {
    et_t2_bpe_destroy(obj->t2);
    et_cd_dfa_destroy(obj->dfa);
    free(obj);
    return handle;
  }
  return handle;
}

int32_t et_decoding_eshkol_dfa_destroy(int64_t dfa_handle) {
  uint32_t slot = 0u;
  et_dec_dfa_obj *obj =
      (et_dec_dfa_obj *)handle_lookup(dfa_handle, ET_DEC_KIND_DFA, &slot);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  et_t2_bpe_destroy(obj->t2);
  et_cd_dfa_destroy(obj->dfa);
  free(obj);
  handle_release(slot);
  return ET_DEC_OK;
}

int64_t et_decoding_eshkol_dfa_vocab_size(int64_t dfa_handle) {
  const et_dec_dfa_obj *obj =
      (const et_dec_dfa_obj *)handle_lookup(dfa_handle, ET_DEC_KIND_DFA, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return (int64_t)obj->t2_info.vocab_size;
}

int64_t et_decoding_eshkol_dfa_eos_id(int64_t dfa_handle) {
  const et_dec_dfa_obj *obj =
      (const et_dec_dfa_obj *)handle_lookup(dfa_handle, ET_DEC_KIND_DFA, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return (int64_t)obj->t2_info.eos_id;
}

int64_t et_decoding_eshkol_dfa_find_token(int64_t dfa_handle,
                                          const char *token_bytes,
                                          int64_t token_len) {
  const et_dec_dfa_obj *obj =
      (const et_dec_dfa_obj *)handle_lookup(dfa_handle, ET_DEC_KIND_DFA, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (token_bytes == NULL || token_len <= 0 ||
      token_len > (int64_t)ET_T2_BPE_MAX_TOKEN_BYTES) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  uint8_t buf[ET_T2_BPE_MAX_TOKEN_BYTES];
  for (uint32_t id = 0u; id < obj->t2_info.vocab_size; ++id) {
    size_t len = 0u;
    if (et_t2_bpe_token_bytes(obj->t2, id, buf, sizeof(buf), &len) ==
            ET_T2_BPE_OK &&
        len == (size_t)token_len &&
        memcmp(buf, token_bytes, (size_t)token_len) == 0) {
      return (int64_t)id;
    }
  }
  return ET_DEC_ERR_INVALID_ARG;
}

static void free_cd_beam_obj(et_dec_cd_beam_obj *obj) {
  if (obj == NULL) {
    return;
  }
  free(obj->logits);
  et_cd_vocab_index_destroy(obj->vocab_index);
  et_t2_bpe_destroy(obj->t2);
  et_cd_dfa_destroy(obj->dfa);
  free(obj);
}

int64_t et_decoding_eshkol_cd_beam_create(int64_t beam_width, int64_t eos_id,
                                          int64_t dfa_handle) {
  const et_dec_dfa_obj *dfa_obj =
      (const et_dec_dfa_obj *)handle_lookup(dfa_handle, ET_DEC_KIND_DFA, NULL);
  if (dfa_obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (beam_width < (int64_t)ET_BEAM_MIN_BEAMS ||
      beam_width > (int64_t)ET_BEAM_MAX_BEAMS ||
      eos_id != (int64_t)dfa_obj->t2_info.eos_id) {
    return ET_DEC_ERR_INVALID_ARG;
  }

  et_dec_cd_beam_obj *obj = (et_dec_cd_beam_obj *)calloc(1u, sizeof(*obj));
  if (obj == NULL) {
    return ET_DEC_ERR_NOMEM;
  }
  obj->t2_info = dfa_obj->t2_info;
  obj->beam_width = (uint32_t)beam_width;

  int32_t rc = clone_dfa(dfa_obj->dfa, &obj->dfa);
  if (rc != ET_DEC_OK) {
    free_cd_beam_obj(obj);
    return (int64_t)rc;
  }
  rc = clone_t2(dfa_obj->t2, &obj->t2);
  if (rc != ET_DEC_OK) {
    free_cd_beam_obj(obj);
    return (int64_t)rc;
  }
  rc = build_t2_vocab_index(obj->dfa, obj->t2, &obj->t2_info, &obj->vocab_index);
  if (rc != ET_DEC_OK) {
    free_cd_beam_obj(obj);
    return (int64_t)rc;
  }

  obj->logits = (float *)calloc(
      (size_t)obj->beam_width * (size_t)obj->t2_info.vocab_size, sizeof(float));
  if (obj->logits == NULL) {
    free_cd_beam_obj(obj);
    return ET_DEC_ERR_NOMEM;
  }

  et_beam_config_v1 cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size = sizeof(cfg);
  cfg.num_beams = obj->beam_width;
  cfg.vocab_size = obj->t2_info.vocab_size;
  cfg.eos_token_id = obj->t2_info.eos_id;
  cfg.max_new_tokens = 16u;
  cfg.min_new_tokens = 0u;
  cfg.no_repeat_ngram_size = 0u;
  cfg.early_stopping = 1u;
  cfg.reserved = 0u;
  cfg.length_penalty = 1.0;
  cfg.repetition_penalty = 1.0;

  const uint32_t prompt[1] = {0u};
  const et_beam_status b_st = et_beam_init_v1(&obj->beam, &cfg, prompt, 1u);
  if (b_st != ET_BEAM_OK) {
    free_cd_beam_obj(obj);
    return (int64_t)map_beam_status(b_st);
  }

  const int64_t handle = handle_alloc(ET_DEC_KIND_CD_BEAM, obj);
  if (handle < 0) {
    free_cd_beam_obj(obj);
    return handle;
  }
  return handle;
}

int32_t et_decoding_eshkol_cd_beam_destroy(int64_t beam_handle) {
  uint32_t slot = 0u;
  et_dec_cd_beam_obj *obj = (et_dec_cd_beam_obj *)handle_lookup(
      beam_handle, ET_DEC_KIND_CD_BEAM, &slot);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  free_cd_beam_obj(obj);
  handle_release(slot);
  return ET_DEC_OK;
}

int32_t et_decoding_eshkol_cd_beam_step_pattern(
    int64_t beam_handle, int64_t preferred_token_id,
    int64_t forbidden_boost_token_id, int64_t inject_nonfinite) {
  et_dec_cd_beam_obj *obj = (et_dec_cd_beam_obj *)handle_lookup(
      beam_handle, ET_DEC_KIND_CD_BEAM, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  const uint32_t V = obj->t2_info.vocab_size;
  if (preferred_token_id < 0 || preferred_token_id >= (int64_t)V ||
      (forbidden_boost_token_id != -1 &&
       (forbidden_boost_token_id < 0 ||
        forbidden_boost_token_id >= (int64_t)V)) ||
      inject_nonfinite < 0 || inject_nonfinite > 3) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  if (et_beam_is_done_v1(&obj->beam) != 0u) {
    return ET_DEC_ERR_STATE;
  }
  const uint32_t rows = et_beam_active_count_v1(&obj->beam);
  if (rows == 0u || rows > obj->beam_width) {
    return ET_DEC_ERR_STATE;
  }

  for (uint32_t r = 0u; r < rows; ++r) {
    float *row = obj->logits + (size_t)r * (size_t)V;
    for (uint32_t t = 0u; t < V; ++t) {
      row[t] = -2.0f + 0.001f * (float)(t % 17u) - 0.01f * (float)r;
    }
    row[(uint32_t)preferred_token_id] = 6.0f;
    if (forbidden_boost_token_id >= 0) {
      row[(uint32_t)forbidden_boost_token_id] = 50.0f;
    }
  }
  if (inject_nonfinite == 1) {
    obj->logits[0] = NAN;
  } else if (inject_nonfinite == 2) {
    obj->logits[0] = INFINITY;
  } else if (inject_nonfinite == 3) {
    obj->logits[0] = -INFINITY;
  }

  const et_beam_status st = et_constrained_beam_step_v1(
      &obj->beam, obj->vocab_index, obj->logits, (size_t)rows, (size_t)V);
  return map_beam_status(st);
}

int64_t et_decoding_eshkol_cd_beam_active_count(int64_t beam_handle) {
  const et_dec_cd_beam_obj *obj = (const et_dec_cd_beam_obj *)handle_lookup(
      beam_handle, ET_DEC_KIND_CD_BEAM, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return (int64_t)et_beam_active_count_v1(&obj->beam);
}

int64_t et_decoding_eshkol_cd_beam_finished_count(int64_t beam_handle) {
  const et_dec_cd_beam_obj *obj = (const et_dec_cd_beam_obj *)handle_lookup(
      beam_handle, ET_DEC_KIND_CD_BEAM, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return (int64_t)et_beam_finished_count_v1(&obj->beam);
}

int64_t et_decoding_eshkol_cd_beam_steps_done(int64_t beam_handle) {
  const et_dec_cd_beam_obj *obj = (const et_dec_cd_beam_obj *)handle_lookup(
      beam_handle, ET_DEC_KIND_CD_BEAM, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return (int64_t)et_beam_steps_done_v1(&obj->beam);
}

int64_t et_decoding_eshkol_cd_beam_is_done(int64_t beam_handle) {
  const et_dec_cd_beam_obj *obj = (const et_dec_cd_beam_obj *)handle_lookup(
      beam_handle, ET_DEC_KIND_CD_BEAM, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return (int64_t)et_beam_is_done_v1(&obj->beam);
}

int64_t et_decoding_eshkol_cd_beam_best_gen_len(int64_t beam_handle) {
  const et_dec_cd_beam_obj *obj = (const et_dec_cd_beam_obj *)handle_lookup(
      beam_handle, ET_DEC_KIND_CD_BEAM, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (et_beam_is_done_v1(&obj->beam) != 0u) {
    et_beam_hypothesis_v1 hyps[ET_BEAM_MAX_BEAMS];
    size_t count = 0u;
    const et_beam_status st =
        et_beam_finalize_v1(&obj->beam, hyps, ET_BEAM_MAX_BEAMS, &count);
    if (st != ET_BEAM_OK || count == 0u) {
      return ET_DEC_ERR_STATE;
    }
    return (int64_t)hyps[0].generated_len;
  }
  uint32_t tokens[ET_BEAM_MAX_SEQ_LEN];
  size_t len = 0u;
  double lp = 0.0;
  const et_beam_status st = et_beam_get_active_beam_v1(
      &obj->beam, 0u, tokens, ET_BEAM_MAX_SEQ_LEN, &len, &lp);
  if (st != ET_BEAM_OK || len < obj->beam.prompt_len) {
    return ET_DEC_ERR_STATE;
  }
  return (int64_t)(len - obj->beam.prompt_len);
}

int64_t et_decoding_eshkol_cd_beam_best_token_at(int64_t beam_handle,
                                                 int64_t gen_index) {
  const et_dec_cd_beam_obj *obj = (const et_dec_cd_beam_obj *)handle_lookup(
      beam_handle, ET_DEC_KIND_CD_BEAM, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (gen_index < 0) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  if (et_beam_is_done_v1(&obj->beam) != 0u) {
    et_beam_hypothesis_v1 hyps[ET_BEAM_MAX_BEAMS];
    size_t count = 0u;
    const et_beam_status st =
        et_beam_finalize_v1(&obj->beam, hyps, ET_BEAM_MAX_BEAMS, &count);
    if (st != ET_BEAM_OK || count == 0u) {
      return ET_DEC_ERR_STATE;
    }
    if ((uint64_t)gen_index >= (uint64_t)hyps[0].generated_len) {
      return ET_DEC_ERR_INVALID_ARG;
    }
    return (int64_t)hyps[0].tokens[obj->beam.prompt_len + (uint32_t)gen_index];
  }
  uint32_t tokens[ET_BEAM_MAX_SEQ_LEN];
  size_t len = 0u;
  double lp = 0.0;
  const et_beam_status st = et_beam_get_active_beam_v1(
      &obj->beam, 0u, tokens, ET_BEAM_MAX_SEQ_LEN, &len, &lp);
  if (st != ET_BEAM_OK || len < obj->beam.prompt_len) {
    return ET_DEC_ERR_STATE;
  }
  const size_t gen_len = len - obj->beam.prompt_len;
  if ((uint64_t)gen_index >= (uint64_t)gen_len) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  return (int64_t)tokens[obj->beam.prompt_len + (size_t)gen_index];
}

int64_t et_decoding_eshkol_cd_beam_finalize_check(int64_t beam_handle) {
  const et_dec_cd_beam_obj *obj = (const et_dec_cd_beam_obj *)handle_lookup(
      beam_handle, ET_DEC_KIND_CD_BEAM, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (et_beam_is_done_v1(&obj->beam) == 0u) {
    return ET_DEC_ERR_STATE;
  }
  et_beam_hypothesis_v1 hyps[ET_BEAM_MAX_BEAMS];
  size_t count = 0u;
  const et_beam_status st =
      et_beam_finalize_v1(&obj->beam, hyps, ET_BEAM_MAX_BEAMS, &count);
  if (st != ET_BEAM_OK || count == 0u) {
    return ET_DEC_ERR_STATE;
  }
  const et_beam_hypothesis_v1 *best = &hyps[0];
  if (best->finished == 0u || best->generated_len < 1u) {
    return 0;
  }
  const uint32_t *gen_tokens = best->tokens + obj->beam.prompt_len;
  if (gen_tokens[best->generated_len - 1u] != obj->t2_info.eos_id) {
    return 0;
  }
  const size_t body_len = (size_t)best->generated_len - 1u;
  /* max_new_tokens is 16 and each T2 token is at most ET_T2_BPE_MAX_TOKEN_BYTES. */
  uint8_t decoded[16u * ET_T2_BPE_MAX_TOKEN_BYTES];
  size_t decoded_len = 0u;
  if (et_t2_bpe_decode(obj->t2, gen_tokens, body_len, decoded, sizeof(decoded),
                       &decoded_len) != ET_T2_BPE_OK) {
    return ET_DEC_ERR_UNDERLYING;
  }
  uint32_t accepted = 0u;
  if (et_cd_dfa_accepts_bytes(obj->dfa, decoded, decoded_len, &accepted) !=
      ET_CD_OK) {
    return ET_DEC_ERR_UNDERLYING;
  }
  return accepted != 0u ? 1 : 0;
}

/* ==========================================================================
 * Pillar 3: SPEC5 Greedy Paged-KV Speculative Round
 * ========================================================================== */

enum {
  ET_DEC_SPEC_VOCAB = 16u,
  ET_DEC_SPEC_EOS = 0u,
  ET_DEC_SPEC_DRAFT_WIDTH = 2u,  /* 1 layer * 1 kv_head * 2 head_dim */
  ET_DEC_SPEC_TARGET_WIDTH = 4u  /* 2 layers * 2 kv_heads * 1 head_dim */
};

typedef struct et_dec_spec_obj {
  et_paged_kv_pool *draft_pool;
  et_paged_kv_pool *target_pool;
  uint32_t block_size;
  uint32_t num_blocks;
  uint32_t draft_parent;
  uint32_t target_parent;
  uint32_t parent_len;
  uint32_t has_pending_child;
  uint32_t pending_draft_child;
  uint32_t pending_target_child;
  uint32_t has_last_result;
  uint32_t last_proposed;
  uint32_t last_accepted;
  uint32_t last_emitted;
  uint32_t last_rejected;
  uint32_t last_tokens[ET_SPEC_MAX_HORIZON + 1u];
} et_dec_spec_obj;

typedef struct et_dec_spec_cb_ctx {
  const et_dec_spec_obj *obj;
  uint32_t expected_pos;
  int32_t fail_callback;
  float draft_k[ET_DEC_SPEC_DRAFT_WIDTH];
  float draft_v[ET_DEC_SPEC_DRAFT_WIDTH];
  float target_k[ET_DEC_SPEC_TARGET_WIDTH];
  float target_v[ET_DEC_SPEC_TARGET_WIDTH];
} et_dec_spec_cb_ctx;

static void spec_fill_kv(uint32_t model_id, uint32_t token, uint32_t pos,
                         size_t width, float *k, float *v) {
  for (size_t i = 0u; i < width; ++i) {
    const float val =
        (float)(model_id * 256u + token * 16u + pos * 2u + (uint32_t)i) *
        0.0625f;
    k[i] = val;
    v[i] = -val;
  }
}

static int32_t spec_recompute_cb(void *context, uint32_t token,
                                 uint32_t position,
                                 et_spec_paged_round_prefix_v1 draft,
                                 et_spec_paged_round_prefix_v1 target,
                                 et_spec_paged_kv_span_v1 *out_draft,
                                 et_spec_paged_kv_span_v1 *out_target) {
  et_dec_spec_cb_ctx *cb = (et_dec_spec_cb_ctx *)context;
  if (cb == NULL || cb->obj == NULL || position != cb->expected_pos) {
    return -101;
  }
  uint32_t d_len = 0u;
  uint32_t t_len = 0u;
  if (draft.pool != cb->obj->draft_pool ||
      target.pool != cb->obj->target_pool ||
      draft.seq_id == cb->obj->draft_parent ||
      target.seq_id == cb->obj->target_parent ||
      et_paged_kv_seq_len(draft.pool, draft.seq_id, &d_len) != ET_PAGED_KV_OK ||
      et_paged_kv_seq_len(target.pool, target.seq_id, &t_len) !=
          ET_PAGED_KV_OK ||
      d_len != position || t_len != position) {
    return -102;
  }
  if (cb->fail_callback != 0) {
    return -42;
  }
  spec_fill_kv(0u, token, position, ET_DEC_SPEC_DRAFT_WIDTH, cb->draft_k,
               cb->draft_v);
  spec_fill_kv(1u, token, position, ET_DEC_SPEC_TARGET_WIDTH, cb->target_k,
               cb->target_v);
  out_draft->keys = cb->draft_k;
  out_draft->values = cb->draft_v;
  out_draft->element_count = ET_DEC_SPEC_DRAFT_WIDTH;
  out_target->keys = cb->target_k;
  out_target->values = cb->target_v;
  out_target->element_count = ET_DEC_SPEC_TARGET_WIDTH;
  return 0;
}

static void free_spec_obj(et_dec_spec_obj *obj) {
  if (obj == NULL) {
    return;
  }
  if (obj->draft_pool != NULL) {
    if (obj->has_pending_child != 0u) {
      (void)et_paged_kv_seq_free(obj->draft_pool, obj->pending_draft_child);
    }
    (void)et_paged_kv_seq_free(obj->draft_pool, obj->draft_parent);
    et_paged_kv_destroy(obj->draft_pool);
  }
  if (obj->target_pool != NULL) {
    if (obj->has_pending_child != 0u) {
      (void)et_paged_kv_seq_free(obj->target_pool, obj->pending_target_child);
    }
    (void)et_paged_kv_seq_free(obj->target_pool, obj->target_parent);
    et_paged_kv_destroy(obj->target_pool);
  }
  free(obj);
}

int64_t et_decoding_eshkol_spec_round_create(int64_t block_size,
                                             int64_t num_blocks,
                                             int64_t prefix_len) {
  if (block_size < 1 || block_size > (int64_t)ET_PAGED_KV_MAX_BLOCK_SIZE ||
      num_blocks < 2 || num_blocks > (int64_t)ET_PAGED_KV_MAX_BLOCKS ||
      prefix_len < 1 || prefix_len > 64 ||
      (uint64_t)prefix_len >= (uint64_t)block_size * (uint64_t)num_blocks) {
    return ET_DEC_ERR_INVALID_ARG;
  }

  et_dec_spec_obj *obj = (et_dec_spec_obj *)calloc(1u, sizeof(*obj));
  if (obj == NULL) {
    return ET_DEC_ERR_NOMEM;
  }
  obj->block_size = (uint32_t)block_size;
  obj->num_blocks = (uint32_t)num_blocks;

  et_paged_kv_config draft_cfg = {(uint32_t)num_blocks,
                                  1u,
                                  1u,
                                  (uint32_t)block_size,
                                  2u,
                                  8u,
                                  (uint32_t)num_blocks,
                                  0u};
  et_paged_kv_config target_cfg = {(uint32_t)num_blocks,
                                   2u,
                                   2u,
                                   (uint32_t)block_size,
                                   1u,
                                   8u,
                                   (uint32_t)num_blocks,
                                   0u};
  et_paged_kv_prefix_context_v1 draft_ctx;
  et_paged_kv_prefix_context_v1 target_ctx;
  build_prefix_context(&draft_ctx, UINT64_C(0xD001));
  build_prefix_context(&target_ctx, UINT64_C(0x7A02));

  et_paged_kv_status st = et_paged_kv_create_with_prefix_context_v1(
      &draft_cfg, &draft_ctx, NULL, 0u, &obj->draft_pool);
  if (st != ET_PAGED_KV_OK) {
    free(obj);
    return (int64_t)map_pkv_status(st);
  }
  st = et_paged_kv_create_with_prefix_context_v1(&target_cfg, &target_ctx, NULL,
                                                 0u, &obj->target_pool);
  if (st != ET_PAGED_KV_OK) {
    et_paged_kv_destroy(obj->draft_pool);
    free(obj);
    return (int64_t)map_pkv_status(st);
  }

  if (et_paged_kv_seq_alloc(obj->draft_pool, &obj->draft_parent) !=
          ET_PAGED_KV_OK ||
      et_paged_kv_seq_alloc(obj->target_pool, &obj->target_parent) !=
          ET_PAGED_KV_OK) {
    et_paged_kv_destroy(obj->draft_pool);
    et_paged_kv_destroy(obj->target_pool);
    free(obj);
    return ET_DEC_ERR_UNDERLYING;
  }

  for (uint32_t pos = 0u; pos < (uint32_t)prefix_len; ++pos) {
    const uint32_t tok = 1u + (pos % 3u);
    float dk[ET_DEC_SPEC_DRAFT_WIDTH], dv[ET_DEC_SPEC_DRAFT_WIDTH];
    float tk[ET_DEC_SPEC_TARGET_WIDTH], tv[ET_DEC_SPEC_TARGET_WIDTH];
    spec_fill_kv(0u, tok, pos, ET_DEC_SPEC_DRAFT_WIDTH, dk, dv);
    spec_fill_kv(1u, tok, pos, ET_DEC_SPEC_TARGET_WIDTH, tk, tv);
    if (et_paged_kv_append_token(obj->draft_pool, obj->draft_parent, dk, dv) !=
            ET_PAGED_KV_OK ||
        et_paged_kv_append_token(obj->target_pool, obj->target_parent, tk,
                                 tv) != ET_PAGED_KV_OK) {
      free_spec_obj(obj);
      return ET_DEC_ERR_UNDERLYING;
    }
  }
  obj->parent_len = (uint32_t)prefix_len;

  const int64_t handle = handle_alloc(ET_DEC_KIND_SPEC_ROUND, obj);
  if (handle < 0) {
    free_spec_obj(obj);
    return handle;
  }
  return handle;
}

int32_t et_decoding_eshkol_spec_round_destroy(int64_t spec_handle) {
  uint32_t slot = 0u;
  et_dec_spec_obj *obj = (et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, &slot);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  free_spec_obj(obj);
  handle_release(slot);
  return ET_DEC_OK;
}

int32_t et_decoding_eshkol_spec_round_step(int64_t spec_handle, int64_t horizon,
                                           int64_t match_count,
                                           int64_t fail_callback) {
  et_dec_spec_obj *obj = (et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (horizon < (int64_t)ET_SPEC_MIN_HORIZON ||
      horizon > (int64_t)ET_SPEC_MAX_HORIZON || match_count < 0 ||
      match_count > horizon || (fail_callback != 0 && fail_callback != 1)) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  if (obj->has_pending_child != 0u) {
    return ET_DEC_ERR_STATE;
  }

  const uint32_t H = (uint32_t)horizon;
  const uint32_t M = (uint32_t)match_count;
  uint32_t draft_tokens[ET_SPEC_MAX_HORIZON];
  float draft_cand_k[ET_SPEC_MAX_HORIZON * ET_DEC_SPEC_DRAFT_WIDTH];
  float draft_cand_v[ET_SPEC_MAX_HORIZON * ET_DEC_SPEC_DRAFT_WIDTH];
  float target_cand_k[ET_SPEC_MAX_HORIZON * ET_DEC_SPEC_TARGET_WIDTH];
  float target_cand_v[ET_SPEC_MAX_HORIZON * ET_DEC_SPEC_TARGET_WIDTH];
  float target_logits[(ET_SPEC_MAX_HORIZON + 1u) * ET_DEC_SPEC_VOCAB];

  for (uint32_t j = 0u; j < H; ++j) {
    draft_tokens[j] = 4u + (j % 8u);
    spec_fill_kv(0u, draft_tokens[j], obj->parent_len + j,
                 ET_DEC_SPEC_DRAFT_WIDTH,
                 draft_cand_k + (size_t)j * ET_DEC_SPEC_DRAFT_WIDTH,
                 draft_cand_v + (size_t)j * ET_DEC_SPEC_DRAFT_WIDTH);
    spec_fill_kv(1u, draft_tokens[j], obj->parent_len + j,
                 ET_DEC_SPEC_TARGET_WIDTH,
                 target_cand_k + (size_t)j * ET_DEC_SPEC_TARGET_WIDTH,
                 target_cand_v + (size_t)j * ET_DEC_SPEC_TARGET_WIDTH);
  }

  for (uint32_t r = 0u; r <= H; ++r) {
    uint32_t winner = 15u;
    if (r < M) {
      winner = draft_tokens[r];
    } else if (r == M) {
      winner = (M == H) ? 14u : 13u;
    }
    for (uint32_t c = 0u; c < ET_DEC_SPEC_VOCAB; ++c) {
      target_logits[r * ET_DEC_SPEC_VOCAB + c] = (c == winner) ? 10.0f : -10.0f;
    }
  }

  et_dec_spec_cb_ctx cb_ctx;
  memset(&cb_ctx, 0, sizeof(cb_ctx));
  cb_ctx.obj = obj;
  cb_ctx.expected_pos = obj->parent_len + M;
  cb_ctx.fail_callback = (int32_t)fail_callback;

  et_spec_paged_round_request_v1 req;
  memset(&req, 0, sizeof(req));
  req.draft.pool = obj->draft_pool;
  req.draft.parent_seq_id = obj->draft_parent;
  req.draft.candidate_kv.keys = draft_cand_k;
  req.draft.candidate_kv.values = draft_cand_v;
  req.draft.candidate_kv.element_count = (size_t)H * ET_DEC_SPEC_DRAFT_WIDTH;

  req.target.pool = obj->target_pool;
  req.target.parent_seq_id = obj->target_parent;
  req.target.candidate_kv.keys = target_cand_k;
  req.target.candidate_kv.values = target_cand_v;
  req.target.candidate_kv.element_count = (size_t)H * ET_DEC_SPEC_TARGET_WIDTH;

  req.draft_tokens = draft_tokens;
  req.target_logits = target_logits;
  req.target_logit_count = (size_t)(H + 1u) * ET_DEC_SPEC_VOCAB;
  req.horizon = H;
  req.vocab_size = ET_DEC_SPEC_VOCAB;
  req.eos_token_id = ET_DEC_SPEC_EOS;
  req.recompute = spec_recompute_cb;
  req.context = &cb_ctx;

  et_spec_paged_round_result_v1 res;
  memset(&res, 0, sizeof(res));
  const et_spec_paged_round_status_v1 st =
      et_spec_paged_round_greedy_v1(&req, &res);
  if (st.kind != ET_SPEC_PAGED_ROUND_OK) {
    if (st.kind == ET_SPEC_PAGED_ROUND_ERR_RECOMPUTE) {
      return ET_DEC_ERR_CALLBACK;
    }
    if ((st.kind == ET_SPEC_PAGED_ROUND_ERR_DRAFT_CACHE ||
         st.kind == ET_SPEC_PAGED_ROUND_ERR_TARGET_CACHE) &&
        st.code == ET_PAGED_KV_ERR_OOM_BLOCKS) {
      return ET_DEC_ERR_OOM_BLOCKS;
    }
    if (st.kind == ET_SPEC_PAGED_ROUND_ERR_ARGUMENT) {
      return ET_DEC_ERR_INVALID_ARG;
    }
    return ET_DEC_ERR_UNDERLYING;
  }

  obj->has_pending_child = 1u;
  obj->pending_draft_child = res.draft_seq_id;
  obj->pending_target_child = res.target_seq_id;
  obj->has_last_result = 1u;
  obj->last_proposed = H;
  obj->last_accepted = res.verification.accepted_count;
  obj->last_emitted = res.verification.emitted_count;
  obj->last_rejected = res.verification.rejected;
  memcpy(obj->last_tokens, res.tokens, sizeof(obj->last_tokens));
  return ET_DEC_OK;
}

int32_t et_decoding_eshkol_spec_round_commit(int64_t spec_handle) {
  et_dec_spec_obj *obj = (et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (obj->has_pending_child == 0u) {
    return ET_DEC_ERR_STATE;
  }
  const et_paged_kv_status sd =
      et_paged_kv_seq_free(obj->draft_pool, obj->draft_parent);
  const et_paged_kv_status st =
      et_paged_kv_seq_free(obj->target_pool, obj->target_parent);
  if (sd != ET_PAGED_KV_OK || st != ET_PAGED_KV_OK) {
    return ET_DEC_ERR_UNDERLYING;
  }
  obj->draft_parent = obj->pending_draft_child;
  obj->target_parent = obj->pending_target_child;
  obj->parent_len += obj->last_emitted;
  obj->has_pending_child = 0u;
  obj->pending_draft_child = 0u;
  obj->pending_target_child = 0u;
  return ET_DEC_OK;
}

int32_t et_decoding_eshkol_spec_round_discard(int64_t spec_handle) {
  et_dec_spec_obj *obj = (et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (obj->has_pending_child == 0u) {
    return ET_DEC_ERR_STATE;
  }
  const et_paged_kv_status sd =
      et_paged_kv_seq_free(obj->draft_pool, obj->pending_draft_child);
  const et_paged_kv_status st =
      et_paged_kv_seq_free(obj->target_pool, obj->pending_target_child);
  if (sd != ET_PAGED_KV_OK || st != ET_PAGED_KV_OK) {
    return ET_DEC_ERR_UNDERLYING;
  }
  obj->has_pending_child = 0u;
  obj->pending_draft_child = 0u;
  obj->pending_target_child = 0u;
  return ET_DEC_OK;
}

int64_t et_decoding_eshkol_spec_round_proposed(int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (obj->has_last_result == 0u) {
    return ET_DEC_ERR_STATE;
  }
  return (int64_t)obj->last_proposed;
}

int64_t et_decoding_eshkol_spec_round_accepted(int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (obj->has_last_result == 0u) {
    return ET_DEC_ERR_STATE;
  }
  return (int64_t)obj->last_accepted;
}

int64_t et_decoding_eshkol_spec_round_emitted(int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (obj->has_last_result == 0u) {
    return ET_DEC_ERR_STATE;
  }
  return (int64_t)obj->last_emitted;
}

int64_t et_decoding_eshkol_spec_round_rejected(int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (obj->has_last_result == 0u) {
    return ET_DEC_ERR_STATE;
  }
  return (int64_t)obj->last_rejected;
}

int64_t et_decoding_eshkol_spec_round_emitted_token(int64_t spec_handle,
                                                    int64_t idx) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (obj->has_last_result == 0u) {
    return ET_DEC_ERR_STATE;
  }
  if (idx < 0 || (uint64_t)idx >= (uint64_t)obj->last_emitted) {
    return ET_DEC_ERR_INVALID_ARG;
  }
  return (int64_t)obj->last_tokens[idx];
}

int64_t et_decoding_eshkol_spec_round_parent_len(int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  uint32_t d_len = 0u, t_len = 0u;
  if (et_paged_kv_seq_len(obj->draft_pool, obj->draft_parent, &d_len) !=
          ET_PAGED_KV_OK ||
      et_paged_kv_seq_len(obj->target_pool, obj->target_parent, &t_len) !=
          ET_PAGED_KV_OK ||
      d_len != t_len) {
    return ET_DEC_ERR_UNDERLYING;
  }
  return (int64_t)t_len;
}

int64_t et_decoding_eshkol_spec_round_child_len(int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  if (obj->has_pending_child == 0u) {
    return ET_DEC_ERR_STATE;
  }
  uint32_t d_len = 0u, t_len = 0u;
  if (et_paged_kv_seq_len(obj->draft_pool, obj->pending_draft_child, &d_len) !=
          ET_PAGED_KV_OK ||
      et_paged_kv_seq_len(obj->target_pool, obj->pending_target_child,
                          &t_len) != ET_PAGED_KV_OK ||
      d_len != t_len) {
    return ET_DEC_ERR_UNDERLYING;
  }
  return (int64_t)t_len;
}

static int64_t spec_pool_used_blocks(const et_paged_kv_pool *pool) {
  et_paged_kv_stats stats;
  if (et_paged_kv_stats_get(pool, &stats) != ET_PAGED_KV_OK) {
    return ET_DEC_ERR_UNDERLYING;
  }
  return (int64_t)stats.used_blocks;
}

static int64_t spec_pool_active_seqs(const et_paged_kv_pool *pool) {
  et_paged_kv_stats stats;
  if (et_paged_kv_stats_get(pool, &stats) != ET_PAGED_KV_OK) {
    return ET_DEC_ERR_UNDERLYING;
  }
  return (int64_t)stats.active_seqs;
}

static int64_t spec_pool_block0_refcount(const et_paged_kv_pool *pool,
                                         uint32_t parent_seq_id,
                                         uint32_t max_blocks) {
  uint32_t table[ET_PAGED_KV_MAX_BLOCKS_PER_SEQ];
  uint32_t count = 0u;
  const uint32_t cap = max_blocks <= ET_PAGED_KV_MAX_BLOCKS_PER_SEQ
                           ? max_blocks
                           : ET_PAGED_KV_MAX_BLOCKS_PER_SEQ;
  if (et_paged_kv_seq_block_table(pool, parent_seq_id, table, cap, &count) !=
          ET_PAGED_KV_OK ||
      count == 0u) {
    return ET_DEC_ERR_UNDERLYING;
  }
  uint32_t rc = 0u;
  if (et_paged_kv_block_refcount(pool, table[0], &rc) != ET_PAGED_KV_OK) {
    return ET_DEC_ERR_UNDERLYING;
  }
  return (int64_t)rc;
}

int64_t et_decoding_eshkol_spec_round_target_used_blocks(int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return spec_pool_used_blocks(obj->target_pool);
}

int64_t et_decoding_eshkol_spec_round_target_active_seqs(int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return spec_pool_active_seqs(obj->target_pool);
}

int64_t et_decoding_eshkol_spec_round_target_block0_refcount(
    int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return spec_pool_block0_refcount(obj->target_pool, obj->target_parent,
                                   obj->num_blocks);
}

int64_t et_decoding_eshkol_spec_round_draft_used_blocks(int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return spec_pool_used_blocks(obj->draft_pool);
}

int64_t et_decoding_eshkol_spec_round_draft_active_seqs(int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return spec_pool_active_seqs(obj->draft_pool);
}

int64_t et_decoding_eshkol_spec_round_draft_block0_refcount(
    int64_t spec_handle) {
  const et_dec_spec_obj *obj = (const et_dec_spec_obj *)handle_lookup(
      spec_handle, ET_DEC_KIND_SPEC_ROUND, NULL);
  if (obj == NULL) {
    return ET_DEC_ERR_INVALID_HANDLE;
  }
  return spec_pool_block0_refcount(obj->draft_pool, obj->draft_parent,
                                   obj->num_blocks);
}
