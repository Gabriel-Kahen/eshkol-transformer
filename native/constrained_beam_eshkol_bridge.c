#include "constrained_beam_eshkol_bridge.h"

#include <math.h>
#include <stdalign.h>
#include <stdlib.h>
#include <string.h>

#define ET_CB_AOT_INDEX_MAGIC UINT64_C(0x45544342414F5431) /* "ETCBAOT1" */

struct et_cb_aot_index {
  uint64_t magic;
  et_cd_vocab_index *index;
};

static int aligned_span(const void *p, size_t alignment, size_t bytes) {
  return p != NULL && ((uintptr_t)p % alignment) == 0u &&
         (uintptr_t)p <= UINTPTR_MAX - bytes;
}

static int spans_overlap(const void *a, size_t a_bytes, const void *b,
                         size_t b_bytes) {
  if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u)
    return 0;
  const uintptr_t la = (uintptr_t)a;
  const uintptr_t lb = (uintptr_t)b;
  if (la > UINTPTR_MAX - a_bytes || lb > UINTPTR_MAX - b_bytes)
    return 1;
  return la < lb + b_bytes && lb < la + a_bytes;
}

static int read_valid_handle(const void *index_handle, et_cb_aot_index *out) {
  if (!aligned_span(index_handle, alignof(et_cb_aot_index),
                    sizeof(et_cb_aot_index)))
    return 0;
  et_cb_aot_index copy;
  memcpy(&copy, index_handle, sizeof(copy));
  if (copy.magic != ET_CB_AOT_INDEX_MAGIC || copy.index == NULL)
    return 0;
  *out = copy;
  return 1;
}

static int read_index_info(const void *index_handle,
                           et_cd_vocab_index_info *out_info) {
  et_cb_aot_index handle;
  if (!read_valid_handle(index_handle, &handle))
    return 0;
  return et_cd_vocab_index_info_get(handle.index, out_info) == ET_CD_OK;
}

static et_cd_status extract_vocab_table(
    void *out_index_cell, const void *vocab_bytes, int64_t vocab_bytes_len,
    const void *token_offsets_u32, const void *token_lens_u32,
    int64_t vocab_size, int64_t eos_token_id, const uint8_t **out_ptrs,
    size_t *out_lens) {
  if (!aligned_span(out_index_cell, alignof(et_cb_aot_index *),
                    sizeof(et_cb_aot_index *)))
    return ET_CD_ERR_ARGUMENT;
  if (vocab_size < (int64_t)ET_BEAM_MIN_VOCAB)
    return ET_CD_ERR_ARGUMENT;
  if (vocab_size > (int64_t)ET_BEAM_MAX_VOCAB)
    return ET_CD_ERR_LIMIT;
  if (eos_token_id < 0 || eos_token_id >= vocab_size)
    return ET_CD_ERR_ARGUMENT;
  if (vocab_bytes_len < 0)
    return ET_CD_ERR_ARGUMENT;
  if ((uint64_t)vocab_bytes_len > SIZE_MAX)
    return ET_CD_ERR_LIMIT;
  const size_t vbytes = (size_t)vocab_bytes_len;
  if (vbytes > 0u && !aligned_span(vocab_bytes, 1u, vbytes))
    return ET_CD_ERR_ARGUMENT;

  const size_t vcount = (size_t)vocab_size;
  const size_t table_bytes = vcount * sizeof(uint32_t);
  if (!aligned_span(token_offsets_u32, alignof(uint32_t), table_bytes) ||
      !aligned_span(token_lens_u32, alignof(uint32_t), table_bytes))
    return ET_CD_ERR_ARGUMENT;

  if (spans_overlap(out_index_cell, sizeof(et_cb_aot_index *), vocab_bytes,
                    vbytes) ||
      spans_overlap(out_index_cell, sizeof(et_cb_aot_index *),
                    token_offsets_u32, table_bytes) ||
      spans_overlap(out_index_cell, sizeof(et_cb_aot_index *), token_lens_u32,
                    table_bytes))
    return ET_CD_ERR_ALIASING;

  for (size_t t = 0u; t < vcount; ++t) {
    uint32_t off = 0u;
    uint32_t len = 0u;
    memcpy(&off, (const unsigned char *)token_offsets_u32 + t * sizeof(off),
           sizeof(off));
    memcpy(&len, (const unsigned char *)token_lens_u32 + t * sizeof(len),
           sizeof(len));
    if (len > ET_CD_MAX_TOKEN_BYTES)
      return ET_CD_ERR_LIMIT;
    if ((uint64_t)off > (uint64_t)vbytes ||
        (uint64_t)len > (uint64_t)vbytes - (uint64_t)off)
      return ET_CD_ERR_ARGUMENT;
    if (len == 0u) {
      out_ptrs[t] = NULL;
      out_lens[t] = 0u;
    } else {
      out_ptrs[t] = (const uint8_t *)vocab_bytes + (size_t)off;
      out_lens[t] = (size_t)len;
    }
  }
  return ET_CD_OK;
}

static et_cd_status wrap_and_publish_index(void *out_index_cell,
                                           const et_cd_dfa *dfa,
                                           const uint8_t *const *token_ptrs,
                                           const size_t *token_lens,
                                           uint32_t vocab_size,
                                           uint32_t eos_token_id) {
  et_cb_aot_index *handle =
      (et_cb_aot_index *)calloc(1u, sizeof(et_cb_aot_index));
  if (handle == NULL)
    return ET_CD_ERR_NOMEM;

  et_cd_vocab_index *idx = NULL;
  const et_cd_status st = et_cd_vocab_index_build(
      dfa, token_ptrs, token_lens, vocab_size, eos_token_id, &idx);
  if (st != ET_CD_OK) {
    free(handle);
    return st;
  }

  handle->magic = ET_CB_AOT_INDEX_MAGIC;
  handle->index = idx;
  memcpy(out_index_cell, &handle, sizeof(handle));
  return ET_CD_OK;
}

int32_t et_cb_aot_index_create_literal_choices(
    void *out_index_cell, const void *choices_bytes, int64_t choices_bytes_len,
    const void *choice_offsets_u32, const void *choice_lens_u32,
    int64_t num_choices, const void *vocab_bytes, int64_t vocab_bytes_len,
    const void *token_offsets_u32, const void *token_lens_u32,
    int64_t vocab_size, int64_t eos_token_id) {
  const uint8_t *token_ptrs[ET_BEAM_MAX_VOCAB];
  size_t token_lens[ET_BEAM_MAX_VOCAB];
  et_cd_status st = extract_vocab_table(
      out_index_cell, vocab_bytes, vocab_bytes_len, token_offsets_u32,
      token_lens_u32, vocab_size, eos_token_id, token_ptrs, token_lens);
  if (st != ET_CD_OK)
    return st;

  if (num_choices <= 0)
    return ET_CD_ERR_ARGUMENT;
  if (num_choices > (int64_t)ET_CD_MAX_CHOICES)
    return ET_CD_ERR_LIMIT;
  if (choices_bytes_len <= 0)
    return ET_CD_ERR_ARGUMENT;
  if ((uint64_t)choices_bytes_len > SIZE_MAX)
    return ET_CD_ERR_LIMIT;
  const size_t cbytes = (size_t)choices_bytes_len;
  if (!aligned_span(choices_bytes, 1u, cbytes))
    return ET_CD_ERR_ARGUMENT;

  const size_t ccount = (size_t)num_choices;
  const size_t ctable_bytes = ccount * sizeof(uint32_t);
  if (!aligned_span(choice_offsets_u32, alignof(uint32_t), ctable_bytes) ||
      !aligned_span(choice_lens_u32, alignof(uint32_t), ctable_bytes))
    return ET_CD_ERR_ARGUMENT;

  if (spans_overlap(out_index_cell, sizeof(et_cb_aot_index *), choices_bytes,
                    cbytes) ||
      spans_overlap(out_index_cell, sizeof(et_cb_aot_index *),
                    choice_offsets_u32, ctable_bytes) ||
      spans_overlap(out_index_cell, sizeof(et_cb_aot_index *), choice_lens_u32,
                    ctable_bytes))
    return ET_CD_ERR_ALIASING;

  const uint8_t *choice_ptrs[ET_CD_MAX_CHOICES];
  size_t choice_lens[ET_CD_MAX_CHOICES];
  for (size_t i = 0u; i < ccount; ++i) {
    uint32_t off = 0u;
    uint32_t len = 0u;
    memcpy(&off, (const unsigned char *)choice_offsets_u32 + i * sizeof(off),
           sizeof(off));
    memcpy(&len, (const unsigned char *)choice_lens_u32 + i * sizeof(len),
           sizeof(len));
    if (len == 0u)
      return ET_CD_ERR_ARGUMENT;
    if (len > ET_CD_MAX_CHOICE_BYTES)
      return ET_CD_ERR_LIMIT;
    if ((uint64_t)off > (uint64_t)cbytes ||
        (uint64_t)len > (uint64_t)cbytes - (uint64_t)off)
      return ET_CD_ERR_ARGUMENT;
    choice_ptrs[i] = (const uint8_t *)choices_bytes + (size_t)off;
    choice_lens[i] = (size_t)len;
  }

  et_cd_dfa *dfa = NULL;
  st = et_cd_dfa_compile_literal_choices(choice_ptrs, choice_lens, ccount,
                                         &dfa);
  if (st != ET_CD_OK)
    return st;

  st = wrap_and_publish_index(out_index_cell, dfa, token_ptrs, token_lens,
                              (uint32_t)vocab_size, (uint32_t)eos_token_id);
  et_cd_dfa_destroy(dfa);
  return st;
}

int32_t et_cb_aot_index_create_from_artifact(
    void *out_index_cell, const void *artifact_bytes, int64_t artifact_len,
    const void *vocab_bytes, int64_t vocab_bytes_len,
    const void *token_offsets_u32, const void *token_lens_u32,
    int64_t vocab_size, int64_t eos_token_id) {
  const uint8_t *token_ptrs[ET_BEAM_MAX_VOCAB];
  size_t token_lens[ET_BEAM_MAX_VOCAB];
  et_cd_status st = extract_vocab_table(
      out_index_cell, vocab_bytes, vocab_bytes_len, token_offsets_u32,
      token_lens_u32, vocab_size, eos_token_id, token_ptrs, token_lens);
  if (st != ET_CD_OK)
    return st;

  if (artifact_len <= 0)
    return ET_CD_ERR_ARGUMENT;
  if ((uint64_t)artifact_len > SIZE_MAX)
    return ET_CD_ERR_LIMIT;
  const size_t alen = (size_t)artifact_len;
  if (!aligned_span(artifact_bytes, 1u, alen))
    return ET_CD_ERR_ARGUMENT;
  if (spans_overlap(out_index_cell, sizeof(et_cb_aot_index *), artifact_bytes,
                    alen))
    return ET_CD_ERR_ALIASING;

  et_cd_dfa *dfa = NULL;
  st = et_cd_dfa_parse((const uint8_t *)artifact_bytes, alen, &dfa, NULL);
  if (st != ET_CD_OK)
    return st;

  st = wrap_and_publish_index(out_index_cell, dfa, token_ptrs, token_lens,
                              (uint32_t)vocab_size, (uint32_t)eos_token_id);
  et_cd_dfa_destroy(dfa);
  return st;
}

void et_cb_aot_index_destroy(void *index_handle) {
  et_cb_aot_index copy;
  if (!read_valid_handle(index_handle, &copy))
    return;
  et_cb_aot_index *handle = (et_cb_aot_index *)index_handle;
  handle->magic = 0u;
  handle->index = NULL;
  et_cd_vocab_index_destroy(copy.index);
  free(handle);
}

int64_t et_cb_aot_index_vocab_size(const void *index_handle) {
  et_cd_vocab_index_info info;
  return read_index_info(index_handle, &info) ? (int64_t)info.vocab_size : -1;
}

int64_t et_cb_aot_index_eos_token_id(const void *index_handle) {
  et_cd_vocab_index_info info;
  return read_index_info(index_handle, &info) ? (int64_t)info.eos_token_id : -1;
}

int64_t et_cb_aot_index_num_states(const void *index_handle) {
  et_cd_vocab_index_info info;
  return read_index_info(index_handle, &info) ? (int64_t)info.num_states : -1;
}

int64_t et_cb_aot_index_live_states(const void *index_handle) {
  et_cd_vocab_index_info info;
  return read_index_info(index_handle, &info) ? (int64_t)info.live_state_count
                                              : -1;
}

int64_t et_cb_aot_index_start_state(const void *index_handle) {
  et_cd_vocab_index_info info;
  return read_index_info(index_handle, &info) ? (int64_t)info.start_state : -1;
}

int32_t et_cb_aot_step(void *state_buf, const void *index_handle,
                       const void *logits_f32, int64_t logits_rows,
                       int64_t logits_vocab) {
  if (state_buf == NULL || index_handle == NULL || logits_f32 == NULL)
    return ET_BEAM_ERR_INVALID_ARG;
  if (logits_rows < 0 || logits_vocab < 0)
    return ET_BEAM_ERR_INVALID_ARG;
  if (!aligned_span(state_buf, alignof(et_beam_state_v1),
                    sizeof(et_beam_state_v1)))
    return ET_BEAM_ERR_INVALID_ARG;

  et_cb_aot_index handle;
  if (!read_valid_handle(index_handle, &handle))
    return ET_BEAM_ERR_INVALID_ARG;
  if (spans_overlap(state_buf, sizeof(et_beam_state_v1), index_handle,
                    sizeof(et_cb_aot_index)))
    return ET_BEAM_ERR_ALIASING;
  if (((uintptr_t)logits_f32 % alignof(float)) != 0u)
    return ET_BEAM_ERR_INVALID_ARG;

  if ((uint64_t)logits_rows <= ET_BEAM_MAX_BEAMS &&
      (uint64_t)logits_vocab <= ET_BEAM_MAX_VOCAB) {
    const size_t logits_bytes =
        (size_t)logits_rows * (size_t)logits_vocab * sizeof(float);
    if (logits_bytes > 0u) {
      if ((uintptr_t)logits_f32 > UINTPTR_MAX - logits_bytes)
        return ET_BEAM_ERR_INVALID_ARG;
      if (spans_overlap(logits_f32, logits_bytes, index_handle,
                        sizeof(et_cb_aot_index)))
        return ET_BEAM_ERR_ALIASING;
    }
  }
  if ((uint64_t)logits_rows > SIZE_MAX || (uint64_t)logits_vocab > SIZE_MAX)
    return ET_BEAM_ERR_INVALID_ARG;

  return et_constrained_beam_step_v1((et_beam_state_v1 *)state_buf,
                                     handle.index, (const float *)logits_f32,
                                     (size_t)logits_rows, (size_t)logits_vocab);
}

static int valid_element_span(const void *buf, int64_t buf_bytes,
                              int64_t index, size_t elem_size,
                              size_t alignment) {
  if (buf_bytes < 0 || index < 0 || (uint64_t)buf_bytes > SIZE_MAX ||
      (uint64_t)index > SIZE_MAX / elem_size)
    return 0;
  const size_t bytes = (size_t)buf_bytes;
  const size_t offset = (size_t)index * elem_size;
  return aligned_span(buf, alignment, bytes) && bytes >= elem_size &&
         offset <= bytes - elem_size;
}

int32_t et_cb_aot_store_f32(void *buf, int64_t buf_bytes, int64_t index,
                            double value) {
  if (!valid_element_span(buf, buf_bytes, index, sizeof(float), alignof(float)))
    return ET_BEAM_ERR_INVALID_ARG;
  const float v = (float)value;
  memcpy((unsigned char *)buf + (size_t)index * sizeof(v), &v, sizeof(v));
  return ET_BEAM_OK;
}

double et_cb_aot_load_f32(const void *buf, int64_t buf_bytes, int64_t index) {
  if (!valid_element_span(buf, buf_bytes, index, sizeof(float), alignof(float)))
    return (double)NAN;
  float v = 0.0f;
  memcpy(&v, (const unsigned char *)buf + (size_t)index * sizeof(v), sizeof(v));
  return (double)v;
}

int32_t et_cb_aot_store_u8(void *buf, int64_t buf_bytes, int64_t index,
                           int64_t value) {
  if (!valid_element_span(buf, buf_bytes, index, sizeof(uint8_t),
                          alignof(uint8_t)) ||
      value < 0 || value > 255)
    return ET_BEAM_ERR_INVALID_ARG;
  const uint8_t v = (uint8_t)value;
  memcpy((unsigned char *)buf + (size_t)index, &v, sizeof(v));
  return ET_BEAM_OK;
}

int64_t et_cb_aot_load_u8(const void *buf, int64_t buf_bytes, int64_t index) {
  if (!valid_element_span(buf, buf_bytes, index, sizeof(uint8_t),
                          alignof(uint8_t)))
    return -1;
  uint8_t v = 0u;
  memcpy(&v, (const unsigned char *)buf + (size_t)index, sizeof(v));
  return (int64_t)v;
}

int32_t et_cb_aot_copy_bytes(void *dst, const void *src, int64_t num_bytes) {
  if (num_bytes < 0 || (uint64_t)num_bytes > SIZE_MAX)
    return ET_BEAM_ERR_INVALID_ARG;
  const size_t n = (size_t)num_bytes;
  if (n == 0u)
    return (dst != NULL && src != NULL) ? ET_BEAM_OK : ET_BEAM_ERR_INVALID_ARG;
  if (!aligned_span(dst, 1u, n) || !aligned_span(src, 1u, n))
    return ET_BEAM_ERR_INVALID_ARG;
  if (spans_overlap(dst, n, src, n))
    return ET_BEAM_ERR_ALIASING;
  memcpy(dst, src, n);
  return ET_BEAM_OK;
}

int64_t et_cb_aot_bytes_equal(const void *a, const void *b, int64_t num_bytes) {
  if (num_bytes < 0 || (uint64_t)num_bytes > SIZE_MAX)
    return -1;
  const size_t n = (size_t)num_bytes;
  if (n == 0u)
    return (a != NULL && b != NULL) ? 1 : -1;
  if (!aligned_span(a, 1u, n) || !aligned_span(b, 1u, n))
    return -1;
  return memcmp(a, b, n) == 0 ? 1 : 0;
}

int64_t et_cb_aot_f64_bits(double value) {
  int64_t bits = 0;
  memcpy(&bits, &value, sizeof(bits));
  return bits;
}
