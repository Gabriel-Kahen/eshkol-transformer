#define _POSIX_C_SOURCE 200809L

#include "eshkol_transformer/data4_pipeline_abi.h"
#include "eshkol_transformer/t2_bpe_trainer_abi.h"
#include "d2_native.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Accepted native D1 checked exclusive-create file writer from native/data_io.c. */
extern int64_t et_d1_checked_write_new_v1(const char *path,
                                          const void *bytevector_header,
                                          int64_t expected_length);

enum {
  D1_MAGIC_LEN = 8,
  D1_SHARD_FIXED_HEADER = 80,
  D1_MANIFEST_FIXED_HEADER = 96,
  D1_MANIFEST_RECORD_BYTES = 56,
  D1_SHA256_BYTES = 32,
  D1_TOKEN_ENCODING_I64LE = 1,
  D1_CHECKSUM_SHA256 = 1,
  D1_FINGERPRINT_MIN = 1,
  D1_FINGERPRINT_MAX = 192,
  D1_SHARD_TOKEN_LIMIT = 64
};

enum {
  D1_OK = 0,
  D1_ERR_ARGUMENT = -1,
  D1_ERR_EXISTS = -2,
  D1_ERR_LOCK = -3,
  D1_ERR_IO = -4,
  D1_ERR_FORMAT = -5,
  D1_ERR_VERSION = -6,
  D1_ERR_UNSUPPORTED = -7,
  D1_ERR_CHECKSUM = -8,
  D1_ERR_FINGERPRINT = -9,
  D1_ERR_TOKEN_RANGE = -10,
  D1_ERR_NOMEM = -11
};

enum {
  PIPELINE_OK = 0,
  PIPELINE_ERR_NO_KEPT_DOCS = -100
};

static const uint8_t D1_SHARD_MAGIC[D1_MAGIC_LEN] = {'E', 'S', 'H', 'K',
                                                     'T', 'S', 'H', '1'};
static const uint8_t D1_MANIFEST_MAGIC[D1_MAGIC_LEN] = {'E', 'S', 'H', 'K',
                                                        'T', 'C', 'M', '1'};

static void fail_at(const char *expr, int line) {
  fprintf(stderr, "FAIL test_data4_quality_t2_native (%d): %s\n", line, expr);
  exit(EXIT_FAILURE);
}

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) fail_at(#cond, __LINE__);                                     \
  } while (0)

static void put_u16_le(uint8_t *dst, uint16_t v) {
  dst[0] = (uint8_t)(v & 0xFFu);
  dst[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

static void put_u32_le(uint8_t *dst, uint32_t v) {
  for (unsigned i = 0u; i < 4u; ++i) dst[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
}

static void put_u64_le(uint8_t *dst, uint64_t v) {
  for (unsigned i = 0u; i < 8u; ++i) dst[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
}

static uint16_t get_u16_le(const uint8_t *src) {
  return (uint16_t)((uint16_t)src[0] | ((uint16_t)src[1] << 8u));
}

static uint32_t get_u32_le(const uint8_t *src) {
  uint32_t v = 0u;
  for (unsigned i = 0u; i < 4u; ++i) v |= ((uint32_t)src[i]) << (8u * i);
  return v;
}

static uint64_t get_u64_le(const uint8_t *src) {
  uint64_t v = 0u;
  for (unsigned i = 0u; i < 8u; ++i) v |= ((uint64_t)src[i]) << (8u * i);
  return v;
}

static int all_zero(const uint8_t *buf, size_t len) {
  for (size_t i = 0u; i < len; ++i) {
    if (buf[i] != 0u) return 0;
  }
  return 1;
}

static void sha256_to_hex(const uint8_t digest[ET_DATA4_SHA256_BYTES],
                          char hex_out[65]) {
  static const char digits[] = "0123456789abcdef";
  for (size_t i = 0u; i < ET_DATA4_SHA256_BYTES; ++i) {
    hex_out[i * 2u] = digits[(digest[i] >> 4u) & 0x0Fu];
    hex_out[i * 2u + 1u] = digits[digest[i] & 0x0Fu];
  }
  hex_out[64] = '\0';
}

/* Allocate a pinned Eshkol bytevector buffer: int64_t length header + payload. */
static uint8_t *bv_alloc(size_t payload_len, void **header_out) {
  if (payload_len > (size_t)INT64_MAX - sizeof(int64_t)) return NULL;
  uint8_t *raw = (uint8_t *)calloc(1u, sizeof(int64_t) + payload_len);
  if (raw == NULL) return NULL;
  const int64_t declared = (int64_t)payload_len;
  memcpy(raw, &declared, sizeof(declared));
  *header_out = raw;
  return raw + sizeof(int64_t);
}

static int path_exists_lstat(const char *path) {
  struct stat st;
  return lstat(path, &st) == 0;
}

static void join_path(char out[4096], const char *dir, const char *leaf) {
  const int n = snprintf(out, 4096u, "%s/%s", dir, leaf);
  CHECK(n > 0 && n < 4096);
}

static void shard_name(char out[64], uint64_t index, int is_tmp) {
  const int n = snprintf(out, 64u, is_tmp ? "shard-%016" PRIu64 ".ets.tmp"
                                          : "shard-%016" PRIu64 ".ets",
                         index);
  CHECK(n > 0 && n < 64);
}

static void ensure_dir(const char *path) {
  if (mkdir(path, 0700) != 0) {
    CHECK(errno == EEXIST);
  }
}

static int dir_is_empty(const char *dir) {
  DIR *d = opendir(dir);
  if (d == NULL) return 0;
  int empty = 1;
  struct dirent *ent = NULL;
  while ((ent = readdir(d)) != NULL) {
    if (strcmp(ent->d_name, ".") != 0 && strcmp(ent->d_name, "..") != 0) {
      empty = 0;
      break;
    }
  }
  closedir(d);
  return empty;
}

static int d1_read_file_via_d2(const char *path, uint8_t **bytes_out,
                               size_t *size_out) {
  struct stat st;
  if (lstat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0)
    return D1_ERR_IO;
  const size_t file_size = (size_t)st.st_size;
  void *hdr = NULL;
  uint8_t *payload = bv_alloc(file_size, &hdr);
  if (payload == NULL) return D1_ERR_NOMEM;
  const size_t path_len_with_nul = strlen(path) + 1u;
  const int64_t rc = et_d2_exact_read_v1(
      path, (int64_t)path_len_with_nul, 0, hdr, (int64_t)file_size);
  if (rc != 0) {
    free(hdr);
    return D1_ERR_IO;
  }
  uint8_t *copy = NULL;
  if (file_size > 0u) {
    copy = (uint8_t *)malloc(file_size);
    if (copy == NULL) {
      free(hdr);
      return D1_ERR_NOMEM;
    }
    memcpy(copy, payload, file_size);
  }
  free(hdr);
  *bytes_out = copy;
  *size_out = file_size;
  return D1_OK;
}

static int write_raw_file_overwrite(const char *path, const uint8_t *bytes,
                                    size_t len) {
  FILE *f = fopen(path, "wb");
  if (f == NULL) return -1;
  if (len > 0u && fwrite(bytes, 1u, len, f) != len) {
    fclose(f);
    return -1;
  }
  return fclose(f) == 0 ? 0 : -1;
}

static int files_equal(const char *path_a, const char *path_b) {
  uint8_t *a = NULL;
  uint8_t *b = NULL;
  size_t na = 0u;
  size_t nb = 0u;
  if (d1_read_file_via_d2(path_a, &a, &na) != D1_OK) return 0;
  if (d1_read_file_via_d2(path_b, &b, &nb) != D1_OK) {
    free(a);
    return 0;
  }
  const int eq = (na == nb) && (na == 0u || memcmp(a, b, na) == 0);
  free(a);
  free(b);
  return eq;
}

static void copy_file(const char *src, const char *dst) {
  uint8_t *buf = NULL;
  size_t len = 0u;
  CHECK(d1_read_file_via_d2(src, &buf, &len) == D1_OK);
  CHECK(write_raw_file_overwrite(dst, buf, len) == 0);
  free(buf);
}

/* Publish canonical D1 v1.0 shards + manifest using et_d1_checked_write_new_v1
 * and et_data4_sha256, strictly following docs/TOKEN_SHARD_FORMAT.md. */
static int d1_publish_corpus(const char *corpus_dir, const uint32_t *tokens,
                             size_t token_count, uint64_t vocab_size,
                             uint64_t shard_token_limit,
                             const char *tokenizer_fp,
                             uint64_t *shard_count_out,
                             uint8_t manifest_sha256_out[D1_SHA256_BYTES]) {
  if (corpus_dir == NULL || tokenizer_fp == NULL || vocab_size == 0u ||
      shard_token_limit == 0u)
    return D1_ERR_ARGUMENT;
  if (token_count > 0u && tokens == NULL) return D1_ERR_ARGUMENT;

  const size_t fp_len = strlen(tokenizer_fp);
  if (fp_len < D1_FINGERPRINT_MIN || fp_len > D1_FINGERPRINT_MAX)
    return D1_ERR_ARGUMENT;
  if (et_data4_validate_utf8((const uint8_t *)tokenizer_fp, fp_len, NULL, NULL,
                             NULL) != ET_DATA4_OK)
    return D1_ERR_FINGERPRINT;

  for (size_t i = 0u; i < token_count; ++i) {
    if ((uint64_t)tokens[i] >= vocab_size) return D1_ERR_TOKEN_RANGE;
  }

  const uint64_t shard_count =
      token_count == 0u
          ? 0u
          : (((uint64_t)token_count + shard_token_limit - 1u) /
             shard_token_limit);

  char lock_path[4096];
  char manifest_path[4096];
  char manifest_tmp[4096];
  join_path(lock_path, corpus_dir, ".d1-writer-lock");
  join_path(manifest_path, corpus_dir, "manifest.etm");
  join_path(manifest_tmp, corpus_dir, "manifest.etm.tmp");

  if (mkdir(lock_path, 0700) != 0) return D1_ERR_LOCK;

  int status = D1_OK;
  uint64_t published_shards = 0u;
  uint64_t *shard_tokens = NULL;
  uint64_t *shard_file_bytes = NULL;
  uint8_t *shard_digests = NULL;
  uint64_t total_shard_bytes = 0u;

  /* Reject preexisting manifest final/tmp and any canonical shard final/tmp. */
  if (path_exists_lstat(manifest_path) || path_exists_lstat(manifest_tmp)) {
    status = D1_ERR_EXISTS;
    goto cleanup;
  }
  for (uint64_t s = 0u; s < shard_count; ++s) {
    char name_final[64];
    char name_tmp[64];
    char p_final[4096];
    char p_tmp[4096];
    shard_name(name_final, s, 0);
    shard_name(name_tmp, s, 1);
    join_path(p_final, corpus_dir, name_final);
    join_path(p_tmp, corpus_dir, name_tmp);
    if (path_exists_lstat(p_final) || path_exists_lstat(p_tmp)) {
      status = D1_ERR_EXISTS;
      goto cleanup;
    }
  }

  if (shard_count > 0u) {
    shard_tokens = (uint64_t *)calloc((size_t)shard_count, sizeof(uint64_t));
    shard_file_bytes = (uint64_t *)calloc((size_t)shard_count, sizeof(uint64_t));
    shard_digests = (uint8_t *)calloc((size_t)shard_count, D1_SHA256_BYTES);
    if (shard_tokens == NULL || shard_file_bytes == NULL ||
        shard_digests == NULL) {
      status = D1_ERR_NOMEM;
      goto cleanup;
    }
  }

  for (uint64_t s = 0u; s < shard_count; ++s) {
    const size_t offset = (size_t)(s * shard_token_limit);
    const size_t rem = token_count - offset;
    const uint64_t count =
        rem > (size_t)shard_token_limit ? shard_token_limit : (uint64_t)rem;
    const uint32_t header_bytes = (uint32_t)(D1_SHARD_FIXED_HEADER + fp_len);
    const uint64_t payload_bytes = count * UINT64_C(8);
    const uint64_t file_bytes =
        (uint64_t)header_bytes + payload_bytes + (uint64_t)D1_SHA256_BYTES;

    void *bv_hdr = NULL;
    uint8_t *buf = bv_alloc((size_t)file_bytes, &bv_hdr);
    if (buf == NULL) {
      status = D1_ERR_NOMEM;
      goto cleanup;
    }

    memcpy(buf + 0, D1_SHARD_MAGIC, D1_MAGIC_LEN);
    put_u16_le(buf + 8, 1u);
    put_u16_le(buf + 10, 0u);
    put_u32_le(buf + 12, header_bytes);
    put_u32_le(buf + 16, 0u);
    put_u32_le(buf + 20, D1_TOKEN_ENCODING_I64LE);
    put_u32_le(buf + 24, D1_CHECKSUM_SHA256);
    /* bytes 28..31 reserved = 0 */
    put_u64_le(buf + 32, s);
    put_u64_le(buf + 40, count);
    put_u64_le(buf + 48, payload_bytes);
    put_u64_le(buf + 56, vocab_size);
    put_u32_le(buf + 64, (uint32_t)fp_len);
    /* bytes 68..71 reserved = 0 */
    put_u64_le(buf + 72, file_bytes);
    memcpy(buf + 80, tokenizer_fp, fp_len);

    uint8_t *tok_dst = buf + header_bytes;
    for (uint64_t k = 0u; k < count; ++k) {
      put_u64_le(tok_dst + (size_t)(k * 8u), (uint64_t)tokens[offset + (size_t)k]);
    }

    uint8_t digest[D1_SHA256_BYTES];
    if (et_data4_sha256(buf, (size_t)(file_bytes - D1_SHA256_BYTES), digest) !=
        ET_DATA4_OK) {
      free(bv_hdr);
      status = D1_ERR_CHECKSUM;
      goto cleanup;
    }
    memcpy(buf + (file_bytes - D1_SHA256_BYTES), digest, D1_SHA256_BYTES);

    char name_tmp[64];
    char name_final[64];
    char p_tmp[4096];
    char p_final[4096];
    shard_name(name_tmp, s, 1);
    shard_name(name_final, s, 0);
    join_path(p_tmp, corpus_dir, name_tmp);
    join_path(p_final, corpus_dir, name_final);

    const int64_t wrc =
        et_d1_checked_write_new_v1(p_tmp, bv_hdr, (int64_t)file_bytes);
    free(bv_hdr);
    if (wrc != 0) {
      status = D1_ERR_IO;
      goto cleanup;
    }
    if (rename(p_tmp, p_final) != 0) {
      (void)unlink(p_tmp);
      status = D1_ERR_IO;
      goto cleanup;
    }

    published_shards = s + 1u;
    shard_tokens[s] = count;
    shard_file_bytes[s] = file_bytes;
    memcpy(shard_digests + (size_t)(s * D1_SHA256_BYTES), digest,
           D1_SHA256_BYTES);
    total_shard_bytes += file_bytes;
  }

  /* Build and write manifest.etm.tmp via et_d1_checked_write_new_v1. */
  const uint32_t m_header_bytes = (uint32_t)(D1_MANIFEST_FIXED_HEADER + fp_len);
  const uint64_t m_records_bytes = shard_count * (uint64_t)D1_MANIFEST_RECORD_BYTES;
  const uint64_t m_file_bytes =
      (uint64_t)m_header_bytes + m_records_bytes + (uint64_t)D1_SHA256_BYTES;

  void *m_bv_hdr = NULL;
  uint8_t *mbuf = bv_alloc((size_t)m_file_bytes, &m_bv_hdr);
  if (mbuf == NULL) {
    status = D1_ERR_NOMEM;
    goto cleanup;
  }

  memcpy(mbuf + 0, D1_MANIFEST_MAGIC, D1_MAGIC_LEN);
  put_u16_le(mbuf + 8, 1u);
  put_u16_le(mbuf + 10, 0u);
  put_u32_le(mbuf + 12, m_header_bytes);
  put_u32_le(mbuf + 16, 0u);
  put_u32_le(mbuf + 20, D1_TOKEN_ENCODING_I64LE);
  put_u32_le(mbuf + 24, D1_CHECKSUM_SHA256);
  /* bytes 28..31 reserved = 0 */
  put_u64_le(mbuf + 32, shard_count);
  put_u64_le(mbuf + 40, (uint64_t)token_count);
  put_u64_le(mbuf + 48, total_shard_bytes);
  put_u64_le(mbuf + 56, vocab_size);
  put_u64_le(mbuf + 64, shard_token_limit);
  put_u32_le(mbuf + 72, (uint32_t)fp_len);
  put_u32_le(mbuf + 76, D1_MANIFEST_RECORD_BYTES);
  put_u64_le(mbuf + 80, m_file_bytes);
  /* bytes 88..95 reserved = 0 */
  memcpy(mbuf + 96, tokenizer_fp, fp_len);

  for (uint64_t s = 0u; s < shard_count; ++s) {
    uint8_t *rec =
        mbuf + m_header_bytes + (size_t)(s * D1_MANIFEST_RECORD_BYTES);
    put_u64_le(rec + 0, s);
    put_u64_le(rec + 8, shard_tokens[s]);
    put_u64_le(rec + 16, shard_file_bytes[s]);
    memcpy(rec + 24, shard_digests + (size_t)(s * D1_SHA256_BYTES),
           D1_SHA256_BYTES);
  }

  uint8_t m_digest[D1_SHA256_BYTES];
  if (et_data4_sha256(mbuf, (size_t)(m_file_bytes - D1_SHA256_BYTES),
                      m_digest) != ET_DATA4_OK) {
    free(m_bv_hdr);
    status = D1_ERR_CHECKSUM;
    goto cleanup;
  }
  memcpy(mbuf + (m_file_bytes - D1_SHA256_BYTES), m_digest, D1_SHA256_BYTES);

  const int64_t mwrc =
      et_d1_checked_write_new_v1(manifest_tmp, m_bv_hdr, (int64_t)m_file_bytes);
  free(m_bv_hdr);
  if (mwrc != 0) {
    status = D1_ERR_IO;
    goto cleanup;
  }

  /* Release lock while manifest.etm.tmp remains an exclusion claim, then
   * perform manifest-last publication rename. */
  if (rmdir(lock_path) != 0) {
    (void)unlink(manifest_tmp);
    status = D1_ERR_IO;
    goto cleanup_no_lock;
  }
  if (rename(manifest_tmp, manifest_path) != 0) {
    (void)unlink(manifest_tmp);
    status = D1_ERR_IO;
    goto cleanup_no_lock;
  }

  if (shard_count_out != NULL) *shard_count_out = shard_count;
  if (manifest_sha256_out != NULL) {
    memcpy(manifest_sha256_out, m_digest, D1_SHA256_BYTES);
  }
  free(shard_tokens);
  free(shard_file_bytes);
  free(shard_digests);
  return D1_OK;

cleanup:
  (void)rmdir(lock_path);
cleanup_no_lock:
  for (uint64_t s = 0u; s < published_shards; ++s) {
    char name_final[64];
    char p_final[4096];
    shard_name(name_final, s, 0);
    join_path(p_final, corpus_dir, name_final);
    (void)unlink(p_final);
  }
  free(shard_tokens);
  free(shard_file_bytes);
  free(shard_digests);
  return status;
}

/* Validate published D1 v1.0 corpus using et_d2_exact_read_v1 + et_data4_sha256
 * + et_data4_validate_utf8, returning recovered token stream on success. */
static int d1_validate_and_load_corpus(const char *corpus_dir,
                                       const char *expected_fp,
                                       uint64_t expected_vocab_size,
                                       uint32_t **tokens_out,
                                       size_t *token_count_out,
                                       uint64_t *shard_count_out) {
  char manifest_path[4096];
  join_path(manifest_path, corpus_dir, "manifest.etm");

  uint8_t *mbuf = NULL;
  size_t msize = 0u;
  int rc = d1_read_file_via_d2(manifest_path, &mbuf, &msize);
  if (rc != D1_OK) return rc;

  if (msize < D1_MANIFEST_FIXED_HEADER + D1_SHA256_BYTES) {
    free(mbuf);
    return D1_ERR_FORMAT;
  }
  if (memcmp(mbuf, D1_MANIFEST_MAGIC, D1_MAGIC_LEN) != 0) {
    free(mbuf);
    return D1_ERR_FORMAT;
  }
  if (get_u16_le(mbuf + 8) != 1u || get_u16_le(mbuf + 10) != 0u) {
    free(mbuf);
    return D1_ERR_VERSION;
  }
  const uint32_t m_hdr_bytes = get_u32_le(mbuf + 12);
  const uint32_t req_features = get_u32_le(mbuf + 16);
  const uint32_t tok_enc = get_u32_le(mbuf + 20);
  const uint32_t csum_id = get_u32_le(mbuf + 24);
  if (req_features != 0u || tok_enc != D1_TOKEN_ENCODING_I64LE ||
      csum_id != D1_CHECKSUM_SHA256) {
    free(mbuf);
    return D1_ERR_UNSUPPORTED;
  }
  if (!all_zero(mbuf + 28, 4u) || !all_zero(mbuf + 88, 8u)) {
    free(mbuf);
    return D1_ERR_FORMAT;
  }

  const uint64_t shard_count = get_u64_le(mbuf + 32);
  const uint64_t total_tokens = get_u64_le(mbuf + 40);
  const uint64_t total_shard_bytes = get_u64_le(mbuf + 48);
  const uint64_t vocab_size = get_u64_le(mbuf + 56);
  const uint64_t shard_limit = get_u64_le(mbuf + 64);
  const uint32_t fp_len = get_u32_le(mbuf + 72);
  const uint32_t rec_bytes = get_u32_le(mbuf + 76);
  const uint64_t decl_file_bytes = get_u64_le(mbuf + 80);

  if (fp_len < D1_FINGERPRINT_MIN || fp_len > D1_FINGERPRINT_MAX ||
      m_hdr_bytes != D1_MANIFEST_FIXED_HEADER + fp_len ||
      rec_bytes != D1_MANIFEST_RECORD_BYTES || vocab_size == 0u ||
      shard_limit == 0u || shard_count > UINT64_C(10000000000000000) ||
      total_tokens > UINT64_C(1152921504606846900)) {
    free(mbuf);
    return D1_ERR_FORMAT;
  }
  const uint64_t expected_msize =
      (uint64_t)m_hdr_bytes + shard_count * (uint64_t)D1_MANIFEST_RECORD_BYTES +
      (uint64_t)D1_SHA256_BYTES;
  if (decl_file_bytes != expected_msize || (uint64_t)msize != expected_msize) {
    free(mbuf);
    return D1_ERR_FORMAT;
  }

  uint8_t computed_m_digest[D1_SHA256_BYTES];
  if (et_data4_sha256(mbuf, msize - D1_SHA256_BYTES, computed_m_digest) !=
          ET_DATA4_OK ||
      memcmp(computed_m_digest, mbuf + (msize - D1_SHA256_BYTES),
             D1_SHA256_BYTES) != 0) {
    free(mbuf);
    return D1_ERR_CHECKSUM;
  }

  const uint8_t *m_fp = mbuf + D1_MANIFEST_FIXED_HEADER;
  if (et_data4_validate_utf8(m_fp, fp_len, NULL, NULL, NULL) != ET_DATA4_OK) {
    free(mbuf);
    return D1_ERR_FINGERPRINT;
  }
  if (expected_fp != NULL) {
    const size_t exp_fp_len = strlen(expected_fp);
    if (exp_fp_len != (size_t)fp_len || memcmp(m_fp, expected_fp, fp_len) != 0) {
      free(mbuf);
      return D1_ERR_FINGERPRINT;
    }
  }
  if (expected_vocab_size > 0u && vocab_size != expected_vocab_size) {
    free(mbuf);
    return D1_ERR_FORMAT;
  }

  uint32_t *all_tokens = NULL;
  if (total_tokens > 0u) {
    all_tokens = (uint32_t *)malloc((size_t)total_tokens * sizeof(uint32_t));
    if (all_tokens == NULL) {
      free(mbuf);
      return D1_ERR_NOMEM;
    }
  }

  uint64_t sum_tokens = 0u;
  uint64_t sum_bytes = 0u;
  for (uint64_t s = 0u; s < shard_count; ++s) {
    const uint8_t *rec =
        mbuf + m_hdr_bytes + (size_t)(s * D1_MANIFEST_RECORD_BYTES);
    const uint64_t rec_idx = get_u64_le(rec + 0);
    const uint64_t rec_toks = get_u64_le(rec + 8);
    const uint64_t rec_fbytes = get_u64_le(rec + 16);
    const uint8_t *rec_digest = rec + 24;

    if (rec_idx != s || rec_toks == 0u || rec_toks > shard_limit ||
        (s + 1u < shard_count && rec_toks != shard_limit)) {
      free(all_tokens);
      free(mbuf);
      return D1_ERR_FORMAT;
    }

    char name_final[64];
    char spath[4096];
    shard_name(name_final, s, 0);
    join_path(spath, corpus_dir, name_final);

    uint8_t *sbuf = NULL;
    size_t ssize = 0u;
    rc = d1_read_file_via_d2(spath, &sbuf, &ssize);
    if (rc != D1_OK) {
      free(all_tokens);
      free(mbuf);
      return rc;
    }

    if ((uint64_t)ssize != rec_fbytes ||
        ssize < D1_SHARD_FIXED_HEADER + D1_SHA256_BYTES) {
      free(sbuf);
      free(all_tokens);
      free(mbuf);
      return D1_ERR_FORMAT;
    }
    if (memcmp(sbuf, D1_SHARD_MAGIC, D1_MAGIC_LEN) != 0) {
      free(sbuf);
      free(all_tokens);
      free(mbuf);
      return D1_ERR_FORMAT;
    }
    if (get_u16_le(sbuf + 8) != 1u || get_u16_le(sbuf + 10) != 0u) {
      free(sbuf);
      free(all_tokens);
      free(mbuf);
      return D1_ERR_VERSION;
    }
    const uint32_t s_hdr_bytes = get_u32_le(sbuf + 12);
    if (get_u32_le(sbuf + 16) != 0u ||
        get_u32_le(sbuf + 20) != D1_TOKEN_ENCODING_I64LE ||
        get_u32_le(sbuf + 24) != D1_CHECKSUM_SHA256) {
      free(sbuf);
      free(all_tokens);
      free(mbuf);
      return D1_ERR_UNSUPPORTED;
    }
    if (!all_zero(sbuf + 28, 4u) || !all_zero(sbuf + 68, 4u)) {
      free(sbuf);
      free(all_tokens);
      free(mbuf);
      return D1_ERR_FORMAT;
    }
    const uint64_t s_idx = get_u64_le(sbuf + 32);
    const uint64_t s_toks = get_u64_le(sbuf + 40);
    const uint64_t s_payload = get_u64_le(sbuf + 48);
    const uint64_t s_vocab = get_u64_le(sbuf + 56);
    const uint32_t s_fp_len = get_u32_le(sbuf + 64);
    const uint64_t s_decl_bytes = get_u64_le(sbuf + 72);

    if (s_idx != s || s_toks != rec_toks ||
        s_toks > UINT64_C(1152921504606846900) || s_payload != s_toks * 8u ||
        s_vocab != vocab_size || s_hdr_bytes != D1_SHARD_FIXED_HEADER + s_fp_len ||
        s_decl_bytes != (uint64_t)s_hdr_bytes + s_payload + D1_SHA256_BYTES ||
        s_decl_bytes != (uint64_t)ssize) {
      free(sbuf);
      free(all_tokens);
      free(mbuf);
      return D1_ERR_FORMAT;
    }
    if (s_fp_len != fp_len ||
        memcmp(sbuf + D1_SHARD_FIXED_HEADER, m_fp, fp_len) != 0) {
      free(sbuf);
      free(all_tokens);
      free(mbuf);
      return D1_ERR_FINGERPRINT;
    }

    uint8_t computed_s_digest[D1_SHA256_BYTES];
    if (et_data4_sha256(sbuf, ssize - D1_SHA256_BYTES, computed_s_digest) !=
            ET_DATA4_OK ||
        memcmp(computed_s_digest, sbuf + (ssize - D1_SHA256_BYTES),
               D1_SHA256_BYTES) != 0 ||
        memcmp(computed_s_digest, rec_digest, D1_SHA256_BYTES) != 0) {
      free(sbuf);
      free(all_tokens);
      free(mbuf);
      return D1_ERR_CHECKSUM;
    }

    const uint8_t *payload = sbuf + s_hdr_bytes;
    for (uint64_t k = 0u; k < s_toks; ++k) {
      const uint64_t raw_tok = get_u64_le(payload + (size_t)(k * 8u));
      if (raw_tok >= vocab_size || raw_tok > (uint64_t)UINT32_MAX) {
        free(sbuf);
        free(all_tokens);
        free(mbuf);
        return D1_ERR_TOKEN_RANGE;
      }
      if (sum_tokens + k >= total_tokens) {
        free(sbuf);
        free(all_tokens);
        free(mbuf);
        return D1_ERR_FORMAT;
      }
      all_tokens[(size_t)(sum_tokens + k)] = (uint32_t)raw_tok;
    }

    if (s_toks > total_tokens - sum_tokens ||
        (uint64_t)ssize > total_shard_bytes - sum_bytes) {
      free(sbuf);
      free(all_tokens);
      free(mbuf);
      return D1_ERR_FORMAT;
    }
    sum_tokens += s_toks;
    sum_bytes += (uint64_t)ssize;
    free(sbuf);
  }

  free(mbuf);
  if (sum_tokens != total_tokens || sum_bytes != total_shard_bytes) {
    free(all_tokens);
    return D1_ERR_FORMAT;
  }

  if (tokens_out != NULL) {
    *tokens_out = all_tokens;
  } else {
    free(all_tokens);
  }
  if (token_count_out != NULL) *token_count_out = (size_t)total_tokens;
  if (shard_count_out != NULL) *shard_count_out = shard_count;
  return D1_OK;
}

typedef struct {
  et_data4_pipeline_summary summary;
  uint8_t report_sha256[ET_DATA4_SHA256_BYTES];
  size_t report_bytes;
  et_t2_bpe_info bpe_info;
  uint8_t bpe_sha256[ET_T2_BPE_SHA256_BYTES];
  size_t bpe_artifact_bytes;
  size_t raw_kept_bytes;
  size_t unframed_token_count;
  size_t framed_token_count;
  uint64_t shard_count;
  uint8_t manifest_sha256[D1_SHA256_BYTES];
  char tokenizer_fp[128];
  uint64_t near_jaccard_num;
  uint64_t near_jaccard_den;
} pipeline_receipt;

static int run_end_to_end_pipeline(const et_data4_document *docs,
                                   size_t doc_count,
                                   const et_data4_pipeline_config *cfg,
                                   const char *out_dir,
                                   pipeline_receipt *receipt_out,
                                   int verify_main_expectations) {
  ensure_dir(out_dir);

  et_data4_doc_result *results = NULL;
  if (doc_count > 0u) {
    results = (et_data4_doc_result *)calloc(doc_count, sizeof(*results));
    CHECK(results != NULL);
  }
  et_data4_pipeline_summary summary;
  memset(&summary, 0, sizeof(summary));

  CHECK(et_data4_pipeline_run(docs, doc_count, cfg, results, doc_count,
                              &summary) == ET_DATA4_OK);

  /* Format & round-trip verify canonical DATA4-Q provenance report. */
  size_t rep_len = 0u;
  uint8_t rep_sha[ET_DATA4_SHA256_BYTES];
  CHECK(et_data4_report_format(cfg, &summary, results, doc_count, NULL, 0u,
                               &rep_len, rep_sha) == ET_DATA4_OK);
  char *report = (char *)malloc(rep_len + 1u);
  CHECK(report != NULL);
  size_t rep_written = 0u;
  uint8_t rep_sha2[ET_DATA4_SHA256_BYTES];
  CHECK(et_data4_report_format(cfg, &summary, results, doc_count, report,
                               rep_len + 1u, &rep_written, rep_sha2) ==
        ET_DATA4_OK);
  CHECK(rep_written == rep_len);
  CHECK(memcmp(rep_sha, rep_sha2, ET_DATA4_SHA256_BYTES) == 0);

  et_data4_pipeline_config v_cfg;
  et_data4_pipeline_summary v_sum;
  et_data4_doc_result *v_res = NULL;
  if (doc_count > 0u) {
    v_res = (et_data4_doc_result *)calloc(doc_count, sizeof(*v_res));
    CHECK(v_res != NULL);
  }
  CHECK(et_data4_report_verify(report, rep_written, &v_cfg, &v_sum, v_res,
                               doc_count) == ET_DATA4_OK);
  CHECK(memcmp(v_sum.report_sha256, rep_sha, ET_DATA4_SHA256_BYTES) == 0);
  CHECK(v_sum.input_documents == summary.input_documents);
  CHECK(v_sum.kept_documents == summary.kept_documents);
  CHECK(v_sum.kept_bytes == summary.kept_bytes);
  for (size_t i = 0u; i < doc_count; ++i) {
    CHECK(v_res[i].ordinal == results[i].ordinal);
    CHECK(v_res[i].disposition == results[i].disposition);
    CHECK(strcmp(v_res[i].source_id, results[i].source_id) == 0);
    CHECK(memcmp(v_res[i].sha256, results[i].sha256, ET_DATA4_SHA256_BYTES) ==
          0);
    CHECK(v_res[i].jaccard_num == results[i].jaccard_num);
    CHECK(v_res[i].jaccard_den == results[i].jaccard_den);
  }
  free(v_res);

  /* Fail-closed: zero kept documents must NOT publish tokenizer or D1 shards. */
  if (summary.kept_documents == 0u) {
    free(report);
    free(results);
    if (receipt_out != NULL) {
      memset(receipt_out, 0, sizeof(*receipt_out));
      receipt_out->summary = summary;
      memcpy(receipt_out->report_sha256, rep_sha, ET_DATA4_SHA256_BYTES);
      receipt_out->report_bytes = rep_written;
    }
    return PIPELINE_ERR_NO_KEPT_DOCS;
  }

  /* Verify tampered DATA4-Q report is rejected (both format and checksum). */
  char *tampered_report = (char *)malloc(rep_written + 1u);
  CHECK(tampered_report != NULL);
  memcpy(tampered_report, report, rep_written + 1u);
  tampered_report[0] = 'X';
  CHECK(et_data4_report_verify(tampered_report, rep_written, NULL, NULL, NULL,
                               0u) == ET_DATA4_ERR_FORMAT);
  memcpy(tampered_report, report, rep_written + 1u);
  CHECK(rep_written >= 3u);
  tampered_report[rep_written - 2u] =
      (tampered_report[rep_written - 2u] == '0') ? '1' : '0';
  CHECK(et_data4_report_verify(tampered_report, rep_written, NULL, NULL, NULL,
                               0u) == ET_DATA4_ERR_CHECKSUM);
  free(tampered_report);

  /* Build T2-N training corpus strictly from DATA4-Q kept documents. */
  et_t2_bpe_document *kept_docs = (et_t2_bpe_document *)calloc(
      (size_t)summary.kept_documents, sizeof(*kept_docs));
  uint64_t *kept_ordinals =
      (uint64_t *)calloc((size_t)summary.kept_documents, sizeof(uint64_t));
  CHECK(kept_docs != NULL && kept_ordinals != NULL);

  size_t kept_idx = 0u;
  size_t total_kept_bytes = 0u;
  for (size_t i = 0u; i < doc_count; ++i) {
    /* Cross-check per-doc SHA-256 against et_data4_sha256. */
    uint8_t doc_digest[ET_DATA4_SHA256_BYTES];
    CHECK(et_data4_sha256(docs[i].bytes, docs[i].byte_count, doc_digest) ==
          ET_DATA4_OK);
    CHECK(memcmp(doc_digest, results[i].sha256, ET_DATA4_SHA256_BYTES) == 0);
    CHECK(et_data4_disposition_name(results[i].disposition) != NULL);

    if (results[i].disposition == ET_DATA4_DISP_KEPT) {
      kept_docs[kept_idx].bytes = docs[i].bytes;
      kept_docs[kept_idx].byte_count = docs[i].byte_count;
      kept_ordinals[kept_idx] = results[i].ordinal;
      total_kept_bytes += docs[i].byte_count;
      ++kept_idx;
    }
  }
  CHECK(kept_idx == (size_t)summary.kept_documents);
  CHECK((uint64_t)total_kept_bytes == summary.kept_bytes);

  uint64_t near_jnum = 0u;
  uint64_t near_jden = 0u;
  if (verify_main_expectations) {
    CHECK(summary.input_documents == 10u);
    CHECK(summary.kept_documents == 3u);
    CHECK(summary.rejected_utf8_documents == 1u);
    CHECK(summary.rejected_length_documents == 1u);
    CHECK(summary.rejected_quality_documents == 2u);
    CHECK(summary.rejected_repetition_documents == 1u);
    CHECK(summary.duplicate_exact_documents == 1u);
    CHECK(summary.duplicate_near_documents == 1u);
    CHECK(kept_ordinals[0] == 5u && kept_ordinals[1] == 8u &&
          kept_ordinals[2] == 9u);

    CHECK(results[0].disposition == ET_DATA4_DISP_REJECTED_UTF8);
    CHECK(results[1].disposition == ET_DATA4_DISP_REJECTED_LENGTH);
    CHECK(results[2].disposition == ET_DATA4_DISP_REJECTED_QUALITY);
    CHECK(results[3].disposition == ET_DATA4_DISP_REJECTED_REPETITION);
    CHECK(results[4].disposition == ET_DATA4_DISP_REJECTED_QUALITY);
    CHECK(results[5].disposition == ET_DATA4_DISP_KEPT);
    CHECK(results[6].disposition == ET_DATA4_DISP_DUPLICATE_EXACT);
    CHECK(results[6].has_matched_canonical == 1u);
    CHECK(results[6].matched_canonical_ordinal == 5u);
    CHECK(strcmp(results[6].matched_source_id, "doc-alpha") == 0);
    CHECK(results[6].jaccard_num == 0u && results[6].jaccard_den == 0u);

    CHECK(results[7].disposition == ET_DATA4_DISP_DUPLICATE_NEAR);
    CHECK(results[7].has_matched_canonical == 1u);
    CHECK(results[7].matched_canonical_ordinal == 5u);
    CHECK(strcmp(results[7].matched_source_id, "doc-alpha") == 0);
    CHECK(et_data4_exact_jaccard(docs[5].bytes, docs[5].byte_count,
                                 docs[7].bytes, docs[7].byte_count,
                                 cfg->dedup_ngram_size, &near_jnum,
                                 &near_jden) == ET_DATA4_OK);
    CHECK(results[7].jaccard_num == near_jnum &&
          results[7].jaccard_den == near_jden);
    CHECK(near_jden > 0u &&
          (double)near_jnum / (double)near_jden >=
              cfg->near_dup_jaccard_threshold);

    /* Confirm MinHash signature band collision between doc-alpha and near-dup. */
    uint64_t sig_a[64];
    uint64_t sig_n[64];
    uint64_t uniq_a = 0u;
    uint64_t uniq_n = 0u;
    CHECK(et_data4_compute_minhash(docs[5].bytes, docs[5].byte_count,
                                   cfg->dedup_ngram_size, cfg->minhash_num_perms,
                                   cfg->minhash_seed, sig_a, 64u, &uniq_a) ==
          ET_DATA4_OK);
    CHECK(et_data4_compute_minhash(docs[7].bytes, docs[7].byte_count,
                                   cfg->dedup_ngram_size, cfg->minhash_num_perms,
                                   cfg->minhash_seed, sig_n, 64u, &uniq_n) ==
          ET_DATA4_OK);
    CHECK(uniq_a > 0u && uniq_n > 0u);
    const uint32_t rows_per_band = cfg->minhash_num_perms / cfg->minhash_bands;
    int band_hit = 0;
    for (uint32_t b = 0u; b < cfg->minhash_bands; ++b) {
      int eq = 1;
      for (uint32_t r = 0u; r < rows_per_band; ++r) {
        if (sig_a[b * rows_per_band + r] != sig_n[b * rows_per_band + r]) {
          eq = 0;
          break;
        }
      }
      if (eq) {
        band_hit = 1;
        break;
      }
    }
    CHECK(band_hit == 1);
  }

  /* Train T2-N BPE tokenizer on the DATA4-Q kept documents. */
  const et_t2_bpe_train_config bpe_cfg = {
      .target_vocab_size = 288u,
      .min_frequency = 2u,
      .special_mask = ET_T2_BPE_SPECIAL_BOS | ET_T2_BPE_SPECIAL_EOS,
  };
  et_t2_bpe_model *model = NULL;
  CHECK(et_t2_bpe_train(kept_docs, kept_idx, &bpe_cfg, &model) == ET_T2_BPE_OK);

  et_t2_bpe_info info;
  CHECK(et_t2_bpe_get_info(model, &info) == ET_T2_BPE_OK);
  CHECK(info.merge_count >= 10u);
  CHECK(info.vocab_size == ET_T2_BPE_BASE_VOCAB_SIZE + info.merge_count + 2u);
  CHECK(info.bos_id == ET_T2_BPE_BASE_VOCAB_SIZE + info.merge_count);
  CHECK(info.eos_id == ET_T2_BPE_BASE_VOCAB_SIZE + info.merge_count + 1u);
  CHECK(info.pad_id == ET_T2_BPE_TOKEN_NONE &&
        info.unk_id == ET_T2_BPE_TOKEN_NONE);

  /* Verify merge inspection and special-token zero byte length. */
  et_t2_bpe_merge first_merge;
  CHECK(et_t2_bpe_get_merge(model, 0u, &first_merge) == ET_T2_BPE_OK);
  CHECK(first_merge.new_id == ET_T2_BPE_BASE_VOCAB_SIZE);
  size_t tok_len = 0u;
  CHECK(et_t2_bpe_token_bytes(model, first_merge.new_id, NULL, 0u, &tok_len) ==
        ET_T2_BPE_OK);
  CHECK(tok_len >= 2u);
  size_t bos_len = 99u;
  CHECK(et_t2_bpe_token_bytes(model, info.bos_id, NULL, 0u, &bos_len) ==
        ET_T2_BPE_OK);
  CHECK(bos_len == 0u);

  /* Serialize canonical ETBPE100 v1.0 artifact to memory & disk, then reload. */
  size_t bpe_size = 0u;
  uint8_t bpe_sha_mem[ET_T2_BPE_SHA256_BYTES];
  CHECK(et_t2_bpe_serialize(model, NULL, 0u, &bpe_size, bpe_sha_mem) ==
        ET_T2_BPE_OK);
  CHECK(bpe_size >= ET_T2_BPE_ARTIFACT_MIN_BYTES);
  uint8_t *bpe_bytes = (uint8_t *)malloc(bpe_size);
  CHECK(bpe_bytes != NULL);
  size_t bpe_written = 0u;
  uint8_t bpe_sha_ser[ET_T2_BPE_SHA256_BYTES];
  CHECK(et_t2_bpe_serialize(model, bpe_bytes, bpe_size, &bpe_written,
                            bpe_sha_ser) == ET_T2_BPE_OK);
  CHECK(bpe_written == bpe_size);
  CHECK(memcmp(bpe_bytes, ET_T2_BPE_MAGIC, ET_T2_BPE_MAGIC_LEN) == 0);
  CHECK(memcmp(bpe_sha_mem, bpe_sha_ser, ET_T2_BPE_SHA256_BYTES) == 0);

  /* Cross-check ETBPE100 payload trailer SHA-256 and full-file SHA-256 via
   * et_data4_sha256 (proving cross-module SHA-256 agreement). */
  uint8_t bpe_payload_sha[ET_DATA4_SHA256_BYTES];
  CHECK(et_data4_sha256(bpe_bytes, bpe_size - ET_T2_BPE_SHA256_BYTES,
                        bpe_payload_sha) == ET_DATA4_OK);
  CHECK(memcmp(bpe_payload_sha, bpe_sha_ser, ET_T2_BPE_SHA256_BYTES) == 0);
  uint8_t bpe_file_sha[ET_DATA4_SHA256_BYTES];
  CHECK(et_data4_sha256(bpe_bytes, bpe_size, bpe_file_sha) == ET_DATA4_OK);

  char bpe_path[4096];
  join_path(bpe_path, out_dir, "tokenizer.etbpe");
  uint8_t bpe_sha_save[ET_T2_BPE_SHA256_BYTES];
  CHECK(et_t2_bpe_save_file(model, bpe_path, bpe_sha_save) == ET_T2_BPE_OK);
  CHECK(memcmp(bpe_sha_save, bpe_sha_ser, ET_T2_BPE_SHA256_BYTES) == 0);

  /* Reload from memory AND from disk. */
  et_t2_bpe_model *reloaded_mem = NULL;
  uint8_t bpe_sha_deser[ET_T2_BPE_SHA256_BYTES];
  CHECK(et_t2_bpe_deserialize(bpe_bytes, bpe_size, &reloaded_mem,
                              bpe_sha_deser) == ET_T2_BPE_OK);
  CHECK(memcmp(bpe_sha_deser, bpe_sha_ser, ET_T2_BPE_SHA256_BYTES) == 0);
  et_t2_bpe_destroy(reloaded_mem);

  et_t2_bpe_model *reloaded = NULL;
  uint8_t bpe_sha_load[ET_T2_BPE_SHA256_BYTES];
  CHECK(et_t2_bpe_load_file(bpe_path, &reloaded, bpe_sha_load) == ET_T2_BPE_OK);
  CHECK(memcmp(bpe_sha_load, bpe_sha_ser, ET_T2_BPE_SHA256_BYTES) == 0);

  /* Encode all kept documents (raw + BOS/EOS framed) and verify exact decode. */
  size_t unframed_total = 0u;
  size_t framed_total = 0u;
  uint32_t *corpus_tokens = NULL;
  size_t corpus_cap = 0u;

  uint8_t *expected_concat = (uint8_t *)malloc(total_kept_bytes);
  CHECK(expected_concat != NULL);
  size_t concat_pos = 0u;

  for (size_t k = 0u; k < kept_idx; ++k) {
    const uint8_t *doc_bytes = kept_docs[k].bytes;
    const size_t doc_len = kept_docs[k].byte_count;
    memcpy(expected_concat + concat_pos, doc_bytes, doc_len);
    concat_pos += doc_len;

    /* 1. Raw encode & exact round-trip decode. */
    size_t raw_tok_cnt = 0u;
    CHECK(et_t2_bpe_encode(reloaded, doc_bytes, doc_len, NULL, 0u,
                           &raw_tok_cnt) == ET_T2_BPE_OK);
    CHECK(raw_tok_cnt > 0u && raw_tok_cnt < doc_len);
    uint32_t *raw_toks = (uint32_t *)malloc(raw_tok_cnt * sizeof(uint32_t));
    CHECK(raw_toks != NULL);
    size_t raw_tok_out = 0u;
    CHECK(et_t2_bpe_encode(reloaded, doc_bytes, doc_len, raw_toks, raw_tok_cnt,
                           &raw_tok_out) == ET_T2_BPE_OK);
    CHECK(raw_tok_out == raw_tok_cnt);

    size_t dec_len = 0u;
    CHECK(et_t2_bpe_decode(reloaded, raw_toks, raw_tok_cnt, NULL, 0u,
                           &dec_len) == ET_T2_BPE_OK);
    CHECK(dec_len == doc_len);
    uint8_t *dec_bytes = (uint8_t *)malloc(dec_len);
    CHECK(dec_bytes != NULL);
    size_t dec_out = 0u;
    CHECK(et_t2_bpe_decode(reloaded, raw_toks, raw_tok_cnt, dec_bytes, dec_len,
                           &dec_out) == ET_T2_BPE_OK);
    CHECK(dec_out == doc_len && memcmp(dec_bytes, doc_bytes, doc_len) == 0);
    free(dec_bytes);
    free(raw_toks);
    unframed_total += raw_tok_cnt;

    /* 2. BOS/EOS framed encode & exact round-trip decode. */
    size_t fr_cnt = 0u;
    CHECK(et_t2_bpe_encode_ex(reloaded, doc_bytes, doc_len, 1u, 1u, NULL, 0u,
                              &fr_cnt) == ET_T2_BPE_OK);
    CHECK(fr_cnt == raw_tok_cnt + 2u);
    uint32_t *fr_toks = (uint32_t *)malloc(fr_cnt * sizeof(uint32_t));
    CHECK(fr_toks != NULL);
    size_t fr_out = 0u;
    CHECK(et_t2_bpe_encode_ex(reloaded, doc_bytes, doc_len, 1u, 1u, fr_toks,
                              fr_cnt, &fr_out) == ET_T2_BPE_OK);
    CHECK(fr_out == fr_cnt);
    CHECK(fr_toks[0] == info.bos_id && fr_toks[fr_cnt - 1u] == info.eos_id);

    size_t fr_dec_len = 0u;
    CHECK(et_t2_bpe_decode(reloaded, fr_toks, fr_cnt, NULL, 0u, &fr_dec_len) ==
          ET_T2_BPE_OK);
    CHECK(fr_dec_len == doc_len);
    uint8_t *fr_dec = (uint8_t *)malloc(fr_dec_len);
    CHECK(fr_dec != NULL);
    CHECK(et_t2_bpe_decode(reloaded, fr_toks, fr_cnt, fr_dec, fr_dec_len,
                           &fr_dec_len) == ET_T2_BPE_OK);
    CHECK(fr_dec_len == doc_len && memcmp(fr_dec, doc_bytes, doc_len) == 0);
    free(fr_dec);

    if (framed_total + fr_cnt > corpus_cap) {
      corpus_cap = framed_total + fr_cnt;
      corpus_tokens =
          (uint32_t *)realloc(corpus_tokens, corpus_cap * sizeof(uint32_t));
      CHECK(corpus_tokens != NULL);
    }
    memcpy(corpus_tokens + framed_total, fr_toks, fr_cnt * sizeof(uint32_t));
    framed_total += fr_cnt;
    free(fr_toks);
  }

  /* Verify lossless all-256 byte round-trip on reloaded tokenizer. */
  uint8_t all256[256];
  for (unsigned b = 0u; b < 256u; ++b) all256[b] = (uint8_t)b;
  size_t a256_tok_cnt = 0u;
  CHECK(et_t2_bpe_encode(reloaded, all256, sizeof(all256), NULL, 0u,
                         &a256_tok_cnt) == ET_T2_BPE_OK);
  uint32_t *a256_toks = (uint32_t *)malloc(a256_tok_cnt * sizeof(uint32_t));
  CHECK(a256_toks != NULL);
  CHECK(et_t2_bpe_encode(reloaded, all256, sizeof(all256), a256_toks,
                         a256_tok_cnt, &a256_tok_cnt) == ET_T2_BPE_OK);
  uint8_t a256_dec[256];
  size_t a256_dec_len = 0u;
  CHECK(et_t2_bpe_decode(reloaded, a256_toks, a256_tok_cnt, a256_dec,
                         sizeof(a256_dec), &a256_dec_len) == ET_T2_BPE_OK);
  CHECK(a256_dec_len == sizeof(all256) &&
        memcmp(a256_dec, all256, sizeof(all256)) == 0);
  free(a256_toks);

  /* Publish DATA4-Q provenance report via et_d1_checked_write_new_v1. */
  char report_path[4096];
  join_path(report_path, out_dir, "quality_report.tsv");
  void *rep_bv = NULL;
  uint8_t *rep_payload = bv_alloc(rep_written, &rep_bv);
  CHECK(rep_payload != NULL);
  memcpy(rep_payload, report, rep_written);
  CHECK(et_d1_checked_write_new_v1(report_path, rep_bv, (int64_t)rep_written) ==
        0);
  free(rep_bv);

  /* Derive canonical UTF-8 tokenizer fingerprint from ETBPE100 file SHA-256. */
  char bpe_hex[65];
  sha256_to_hex(bpe_file_sha, bpe_hex);
  char tokenizer_fp[128];
  const int fp_n = snprintf(tokenizer_fp, sizeof(tokenizer_fp),
                            "sha256:eshkol-etbpe100-v1:%s", bpe_hex);
  CHECK(fp_n > 0 && (size_t)fp_n < sizeof(tokenizer_fp));

  /* Publish canonical D1 v1.0 multi-shard corpus. */
  char corpus_dir[4096];
  join_path(corpus_dir, out_dir, "corpus");
  ensure_dir(corpus_dir);
  uint64_t shard_count = 0u;
  uint8_t manifest_sha[D1_SHA256_BYTES];
  CHECK(d1_publish_corpus(corpus_dir, corpus_tokens, framed_total,
                          (uint64_t)info.vocab_size, D1_SHARD_TOKEN_LIMIT,
                          tokenizer_fp, &shard_count, manifest_sha) == D1_OK);
  CHECK(shard_count >= 2u);

  /* Read back & validate published D1 corpus via et_d2_exact_read_v1. */
  uint32_t *loaded_tokens = NULL;
  size_t loaded_token_count = 0u;
  uint64_t loaded_shard_count = 0u;
  CHECK(d1_validate_and_load_corpus(corpus_dir, tokenizer_fp,
                                    (uint64_t)info.vocab_size, &loaded_tokens,
                                    &loaded_token_count,
                                    &loaded_shard_count) == D1_OK);
  CHECK(loaded_shard_count == shard_count);
  CHECK(loaded_token_count == framed_total);
  CHECK(memcmp(loaded_tokens, corpus_tokens,
               framed_total * sizeof(uint32_t)) == 0);

  /* Decode recovered D1 corpus token stream back to exact kept UTF-8 bytes. */
  size_t corpus_dec_len = 0u;
  CHECK(et_t2_bpe_decode(reloaded, loaded_tokens, loaded_token_count, NULL, 0u,
                         &corpus_dec_len) == ET_T2_BPE_OK);
  CHECK(corpus_dec_len == total_kept_bytes);
  uint8_t *corpus_dec = (uint8_t *)malloc(corpus_dec_len);
  CHECK(corpus_dec != NULL);
  CHECK(et_t2_bpe_decode(reloaded, loaded_tokens, loaded_token_count,
                         corpus_dec, corpus_dec_len, &corpus_dec_len) ==
        ET_T2_BPE_OK);
  CHECK(corpus_dec_len == total_kept_bytes &&
        memcmp(corpus_dec, expected_concat, total_kept_bytes) == 0);

  if (receipt_out != NULL) {
    memset(receipt_out, 0, sizeof(*receipt_out));
    receipt_out->summary = summary;
    memcpy(receipt_out->report_sha256, rep_sha, ET_DATA4_SHA256_BYTES);
    receipt_out->report_bytes = rep_written;
    receipt_out->bpe_info = info;
    memcpy(receipt_out->bpe_sha256, bpe_file_sha, ET_T2_BPE_SHA256_BYTES);
    receipt_out->bpe_artifact_bytes = bpe_size;
    receipt_out->raw_kept_bytes = total_kept_bytes;
    receipt_out->unframed_token_count = unframed_total;
    receipt_out->framed_token_count = framed_total;
    receipt_out->shard_count = shard_count;
    memcpy(receipt_out->manifest_sha256, manifest_sha, D1_SHA256_BYTES);
    memcpy(receipt_out->tokenizer_fp, tokenizer_fp, strlen(tokenizer_fp) + 1u);
    receipt_out->near_jaccard_num = near_jnum;
    receipt_out->near_jaccard_den = near_jden;
  }

  free(corpus_dec);
  free(loaded_tokens);
  free(expected_concat);
  free(corpus_tokens);
  free(bpe_bytes);
  et_t2_bpe_destroy(reloaded);
  et_t2_bpe_destroy(model);
  free(kept_ordinals);
  free(kept_docs);
  free(report);
  free(results);
  return PIPELINE_OK;
}

static void verify_t2_tamper_rejections(const char *work_dir,
                                        const char *good_bpe_path) {
  uint8_t *art = NULL;
  size_t len = 0u;
  CHECK(d1_read_file_via_d2(good_bpe_path, &art, &len) == D1_OK);
  CHECK(len >= ET_T2_BPE_ARTIFACT_MIN_BYTES + ET_T2_BPE_MERGE_RECORD_BYTES);

  et_t2_bpe_model *bad_model = NULL;

  /* 1. Flipped payload bit -> ET_T2_BPE_ERR_CHECKSUM (-8). */
  uint8_t *tampered = (uint8_t *)malloc(len);
  CHECK(tampered != NULL);
  memcpy(tampered, art, len);
  tampered[ET_T2_BPE_HEADER_BYTES] ^= 0x01u;
  CHECK(et_t2_bpe_deserialize(tampered, len, &bad_model, NULL) ==
        ET_T2_BPE_ERR_CHECKSUM);
  CHECK(bad_model == NULL);
  free(tampered);

  /* 2. Truncated artifact -> ET_T2_BPE_ERR_FORMAT (-7). */
  CHECK(et_t2_bpe_deserialize(art, len - 4u, &bad_model, NULL) ==
        ET_T2_BPE_ERR_FORMAT);
  CHECK(bad_model == NULL);

  /* 3. Bad magic -> ET_T2_BPE_ERR_MAGIC (-5). */
  uint8_t *bad_magic = (uint8_t *)malloc(len);
  CHECK(bad_magic != NULL);
  memcpy(bad_magic, art, len);
  bad_magic[0] = (uint8_t)'X';
  CHECK(et_t2_bpe_deserialize(bad_magic, len, &bad_model, NULL) ==
        ET_T2_BPE_ERR_MAGIC);
  CHECK(bad_model == NULL);
  free(bad_magic);

  /* 4. Bumped major version -> ET_T2_BPE_ERR_VERSION (-6). */
  uint8_t *bad_ver = (uint8_t *)malloc(len);
  CHECK(bad_ver != NULL);
  memcpy(bad_ver, art, len);
  bad_ver[8] = 2u;
  bad_ver[9] = 0u;
  CHECK(et_t2_bpe_deserialize(bad_ver, len, &bad_model, NULL) ==
        ET_T2_BPE_ERR_VERSION);
  CHECK(bad_model == NULL);
  free(bad_ver);

  /* 5. Symlink rejection on load and save -> ET_T2_BPE_ERR_IO (-11). */
  char link_path[4096];
  join_path(link_path, work_dir, "tokenizer-link.etbpe");
  CHECK(symlink(good_bpe_path, link_path) == 0);
  CHECK(et_t2_bpe_load_file(link_path, &bad_model, NULL) == ET_T2_BPE_ERR_IO);
  CHECK(bad_model == NULL);

  et_t2_bpe_model *good = NULL;
  CHECK(et_t2_bpe_load_file(good_bpe_path, &good, NULL) == ET_T2_BPE_OK);
  CHECK(et_t2_bpe_save_file(good, link_path, NULL) == ET_T2_BPE_ERR_IO);
  et_t2_bpe_destroy(good);

  free(art);
}

static void clone_corpus_dir(const char *src_dir, const char *dst_dir,
                             uint64_t shard_count) {
  ensure_dir(dst_dir);
  char s[4096];
  char d[4096];
  join_path(s, src_dir, "manifest.etm");
  join_path(d, dst_dir, "manifest.etm");
  copy_file(s, d);
  for (uint64_t i = 0u; i < shard_count; ++i) {
    char name[64];
    shard_name(name, i, 0);
    join_path(s, src_dir, name);
    join_path(d, dst_dir, name);
    copy_file(s, d);
  }
}

static void verify_d1_tamper_and_preexisting_rejections(
    const char *work_dir, const char *good_corpus_dir,
    const char *peer_corpus_dir, const pipeline_receipt *rec) {
  const uint32_t dummy_tokens[4] = {1u, 2u, 3u, 4u};

  /* 1. Preexisting published corpus target must fail closed without mutation. */
  CHECK(d1_publish_corpus(good_corpus_dir, dummy_tokens, 4u,
                          (uint64_t)rec->bpe_info.vocab_size,
                          D1_SHARD_TOKEN_LIMIT, rec->tokenizer_fp, NULL,
                          NULL) == D1_ERR_EXISTS);
  char pa[4096];
  char pb[4096];
  join_path(pa, good_corpus_dir, "manifest.etm");
  join_path(pb, peer_corpus_dir, "manifest.etm");
  CHECK(files_equal(pa, pb));
  for (uint64_t s = 0u; s < rec->shard_count; ++s) {
    char name[64];
    shard_name(name, s, 0);
    join_path(pa, good_corpus_dir, name);
    join_path(pb, peer_corpus_dir, name);
    CHECK(files_equal(pa, pb));
  }

  /* 2. Preexisting manifest.etm.tmp sentinel blocks publication without change. */
  char blocked_tmp_dir[4096];
  join_path(blocked_tmp_dir, work_dir, "blocked-tmp");
  ensure_dir(blocked_tmp_dir);
  char sentinel_path[4096];
  join_path(sentinel_path, blocked_tmp_dir, "manifest.etm.tmp");
  const char sentinel[] = "sentinel-tmp-do-not-clobber\n";
  CHECK(write_raw_file_overwrite(sentinel_path, (const uint8_t *)sentinel,
                                 sizeof(sentinel) - 1u) == 0);
  CHECK(d1_publish_corpus(blocked_tmp_dir, dummy_tokens, 4u,
                          (uint64_t)rec->bpe_info.vocab_size,
                          D1_SHARD_TOKEN_LIMIT, rec->tokenizer_fp, NULL,
                          NULL) == D1_ERR_EXISTS);
  uint8_t *sent_after = NULL;
  size_t sent_len = 0u;
  CHECK(d1_read_file_via_d2(sentinel_path, &sent_after, &sent_len) == D1_OK);
  CHECK(sent_len == sizeof(sentinel) - 1u &&
        memcmp(sent_after, sentinel, sent_len) == 0);
  free(sent_after);
  char unexpected_manifest[4096];
  join_path(unexpected_manifest, blocked_tmp_dir, "manifest.etm");
  CHECK(!path_exists_lstat(unexpected_manifest));

  /* 3. Preexisting .d1-writer-lock blocks publication cleanly. */
  char blocked_lock_dir[4096];
  join_path(blocked_lock_dir, work_dir, "blocked-lock");
  ensure_dir(blocked_lock_dir);
  char existing_lock[4096];
  join_path(existing_lock, blocked_lock_dir, ".d1-writer-lock");
  ensure_dir(existing_lock);
  CHECK(d1_publish_corpus(blocked_lock_dir, dummy_tokens, 4u,
                          (uint64_t)rec->bpe_info.vocab_size,
                          D1_SHARD_TOKEN_LIMIT, rec->tokenizer_fp, NULL,
                          NULL) == D1_ERR_LOCK);
  CHECK(path_exists_lstat(existing_lock));
  join_path(unexpected_manifest, blocked_lock_dir, "manifest.etm");
  CHECK(!path_exists_lstat(unexpected_manifest));

  /* 4. Tampered shard payload byte -> D1_ERR_CHECKSUM. */
  char t_shard_dir[4096];
  join_path(t_shard_dir, work_dir, "tamper-shard");
  clone_corpus_dir(good_corpus_dir, t_shard_dir, rec->shard_count);
  char s0_path[4096];
  join_path(s0_path, t_shard_dir, "shard-0000000000000000.ets");
  uint8_t *buf = NULL;
  size_t len = 0u;
  CHECK(d1_read_file_via_d2(s0_path, &buf, &len) == D1_OK);
  CHECK(len > D1_SHA256_BYTES + 1u);
  buf[len - D1_SHA256_BYTES - 1u] ^= 0x01u;
  CHECK(write_raw_file_overwrite(s0_path, buf, len) == 0);
  free(buf);
  CHECK(d1_validate_and_load_corpus(t_shard_dir, rec->tokenizer_fp,
                                    (uint64_t)rec->bpe_info.vocab_size, NULL,
                                    NULL, NULL) == D1_ERR_CHECKSUM);

  /* 5. Tampered manifest digest byte -> D1_ERR_CHECKSUM. */
  char t_man_dir[4096];
  join_path(t_man_dir, work_dir, "tamper-manifest");
  clone_corpus_dir(good_corpus_dir, t_man_dir, rec->shard_count);
  char m_path[4096];
  join_path(m_path, t_man_dir, "manifest.etm");
  CHECK(d1_read_file_via_d2(m_path, &buf, &len) == D1_OK);
  buf[len - 1u] ^= 0x01u;
  CHECK(write_raw_file_overwrite(m_path, buf, len) == 0);
  free(buf);
  CHECK(d1_validate_and_load_corpus(t_man_dir, rec->tokenizer_fp,
                                    (uint64_t)rec->bpe_info.vocab_size, NULL,
                                    NULL, NULL) == D1_ERR_CHECKSUM);

  /* 6. Tampered tokenizer fingerprint (re-checksummed) -> D1_ERR_FINGERPRINT. */
  char wrong_fp[128];
  memcpy(wrong_fp, rec->tokenizer_fp, strlen(rec->tokenizer_fp) + 1u);
  wrong_fp[strlen(wrong_fp) - 1u] =
      (wrong_fp[strlen(wrong_fp) - 1u] == '0') ? '1' : '0';
  CHECK(d1_validate_and_load_corpus(good_corpus_dir, wrong_fp,
                                    (uint64_t)rec->bpe_info.vocab_size, NULL,
                                    NULL, NULL) == D1_ERR_FINGERPRINT);

  /* Also test manifest-vs-shard fingerprint mismatch (re-checksummed shard). */
  char t_fp_dir[4096];
  join_path(t_fp_dir, work_dir, "tamper-fp-mismatch");
  clone_corpus_dir(good_corpus_dir, t_fp_dir, rec->shard_count);
  join_path(s0_path, t_fp_dir, "shard-0000000000000000.ets");
  CHECK(d1_read_file_via_d2(s0_path, &buf, &len) == D1_OK);
  buf[D1_SHARD_FIXED_HEADER] ^= 0x01u;
  uint8_t new_s_digest[D1_SHA256_BYTES];
  CHECK(et_data4_sha256(buf, len - D1_SHA256_BYTES, new_s_digest) == ET_DATA4_OK);
  memcpy(buf + (len - D1_SHA256_BYTES), new_s_digest, D1_SHA256_BYTES);
  CHECK(write_raw_file_overwrite(s0_path, buf, len) == 0);
  free(buf);
  CHECK(d1_validate_and_load_corpus(t_fp_dir, rec->tokenizer_fp,
                                    (uint64_t)rec->bpe_info.vocab_size, NULL,
                                    NULL, NULL) == D1_ERR_FINGERPRINT);

  /* 7. Truncated shard -> D1_ERR_FORMAT. */
  char t_trunc_dir[4096];
  join_path(t_trunc_dir, work_dir, "tamper-trunc");
  clone_corpus_dir(good_corpus_dir, t_trunc_dir, rec->shard_count);
  join_path(s0_path, t_trunc_dir, "shard-0000000000000000.ets");
  CHECK(d1_read_file_via_d2(s0_path, &buf, &len) == D1_OK);
  CHECK(write_raw_file_overwrite(s0_path, buf, len - 3u) == 0);
  free(buf);
  CHECK(d1_validate_and_load_corpus(t_trunc_dir, rec->tokenizer_fp,
                                    (uint64_t)rec->bpe_info.vocab_size, NULL,
                                    NULL, NULL) == D1_ERR_FORMAT);

  /* 8. Out-of-range token ID (with valid re-signed shard & manifest) ->
   *    D1_ERR_TOKEN_RANGE. */
  char t_tok_dir[4096];
  join_path(t_tok_dir, work_dir, "tamper-token-range");
  clone_corpus_dir(good_corpus_dir, t_tok_dir, rec->shard_count);
  join_path(s0_path, t_tok_dir, "shard-0000000000000000.ets");
  CHECK(d1_read_file_via_d2(s0_path, &buf, &len) == D1_OK);
  const uint32_t s_hdr = get_u32_le(buf + 12);
  put_u64_le(buf + s_hdr, (uint64_t)rec->bpe_info.vocab_size);
  CHECK(et_data4_sha256(buf, len - D1_SHA256_BYTES, new_s_digest) == ET_DATA4_OK);
  memcpy(buf + (len - D1_SHA256_BYTES), new_s_digest, D1_SHA256_BYTES);
  CHECK(write_raw_file_overwrite(s0_path, buf, len) == 0);
  free(buf);
  join_path(m_path, t_tok_dir, "manifest.etm");
  CHECK(d1_read_file_via_d2(m_path, &buf, &len) == D1_OK);
  const uint32_t m_hdr = get_u32_le(buf + 12);
  memcpy(buf + m_hdr + 24u, new_s_digest, D1_SHA256_BYTES);
  uint8_t new_m_digest[D1_SHA256_BYTES];
  CHECK(et_data4_sha256(buf, len - D1_SHA256_BYTES, new_m_digest) == ET_DATA4_OK);
  memcpy(buf + (len - D1_SHA256_BYTES), new_m_digest, D1_SHA256_BYTES);
  CHECK(write_raw_file_overwrite(m_path, buf, len) == 0);
  free(buf);
  CHECK(d1_validate_and_load_corpus(t_tok_dir, rec->tokenizer_fp,
                                    (uint64_t)rec->bpe_info.vocab_size, NULL,
                                    NULL, NULL) == D1_ERR_TOKEN_RANGE);

  /* 9. Tampered manifest record shard-digest (re-signed manifest) ->
   *    D1_ERR_CHECKSUM. */
  char t_rec_dir[4096];
  join_path(t_rec_dir, work_dir, "tamper-manifest-record-digest");
  clone_corpus_dir(good_corpus_dir, t_rec_dir, rec->shard_count);
  join_path(m_path, t_rec_dir, "manifest.etm");
  CHECK(d1_read_file_via_d2(m_path, &buf, &len) == D1_OK);
  buf[get_u32_le(buf + 12) + 24u] ^= 0x01u;
  CHECK(et_data4_sha256(buf, len - D1_SHA256_BYTES, new_m_digest) == ET_DATA4_OK);
  memcpy(buf + (len - D1_SHA256_BYTES), new_m_digest, D1_SHA256_BYTES);
  CHECK(write_raw_file_overwrite(m_path, buf, len) == 0);
  free(buf);
  CHECK(d1_validate_and_load_corpus(t_rec_dir, rec->tokenizer_fp,
                                    (uint64_t)rec->bpe_info.vocab_size, NULL,
                                    NULL, NULL) == D1_ERR_CHECKSUM);

  /* 10. Trailing byte on shard -> D1_ERR_FORMAT. */
  char t_trail_dir[4096];
  join_path(t_trail_dir, work_dir, "tamper-trailing-byte");
  clone_corpus_dir(good_corpus_dir, t_trail_dir, rec->shard_count);
  join_path(s0_path, t_trail_dir, "shard-0000000000000000.ets");
  CHECK(d1_read_file_via_d2(s0_path, &buf, &len) == D1_OK);
  uint8_t *extended = (uint8_t *)malloc(len + 1u);
  CHECK(extended != NULL);
  memcpy(extended, buf, len);
  extended[len] = 0xAAu;
  free(buf);
  CHECK(write_raw_file_overwrite(s0_path, extended, len + 1u) == 0);
  free(extended);
  CHECK(d1_validate_and_load_corpus(t_trail_dir, rec->tokenizer_fp,
                                    (uint64_t)rec->bpe_info.vocab_size, NULL,
                                    NULL, NULL) == D1_ERR_FORMAT);

  /* 11. Manifest version bump -> D1_ERR_VERSION. */
  char t_ver_dir[4096];
  join_path(t_ver_dir, work_dir, "tamper-manifest-version");
  clone_corpus_dir(good_corpus_dir, t_ver_dir, rec->shard_count);
  join_path(m_path, t_ver_dir, "manifest.etm");
  CHECK(d1_read_file_via_d2(m_path, &buf, &len) == D1_OK);
  put_u16_le(buf + 8, 2u);
  CHECK(write_raw_file_overwrite(m_path, buf, len) == 0);
  free(buf);
  CHECK(d1_validate_and_load_corpus(t_ver_dir, rec->tokenizer_fp,
                                    (uint64_t)rec->bpe_info.vocab_size, NULL,
                                    NULL, NULL) == D1_ERR_VERSION);
}

int main(int argc, char **argv) {
  if (argc != 2 || argv[1][0] == '\0') {
    fprintf(stderr, "usage: %s <work-dir>\n", argv[0]);
    return EXIT_FAILURE;
  }
  const char *work_dir = argv[1];
  ensure_dir(work_dir);

  /* Deterministic multi-document raw corpus covering all 7 DATA4-Q
   * dispositions, rejected-doc non-suppression, multi-byte UTF-8, and
   * compressible prose for T2-N BPE merge learning. */
  static const uint8_t bad_utf8_doc[] = {
      0xEDu, 0xA0u, 0x80u, ' ', 'i', 'n', 'v', 'a', 'l', 'i', 'd', ' ',
      'u',   't',   'f',   '8', ' ', 's', 'u', 'r', 'r', 'o', 'g', 'a',
      't',   'e',   ' ',   'd', 'o', 'c', 'u', 'm', 'e', 'n', 't'};
  static const char short_doc[] = "short text";
  static const char low_quality_doc[] =
      "!!!???@@@###$$$%%%^^^&&&***((()))---___===+++";
  static const char repetitive_doc[] =
      "repeat line alpha beta gamma delta\n"
      "repeat line alpha beta gamma delta\n"
      "repeat line alpha beta gamma delta\n"
      "repeat line alpha beta gamma delta\n"
      "repeat line alpha beta gamma delta\n"
      "repeat line alpha beta gamma delta\n";
  static const uint8_t noisy_precursor_doc[] =
      "\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f\x10\x11\x12\x13"
      "\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f\x10\x11\x12\x13"
      "The deterministic Eshkol transformer native corpus pipeline filters "
      "invalid UTF-8, low quality prose, repetitive lines, exact duplicates, "
      "and near duplicates before tokenizer training and shard publication.";
  static const char doc_alpha[] =
      "The deterministic Eshkol transformer native corpus pipeline filters "
      "invalid UTF-8, low quality prose, repetitive lines, exact duplicates, "
      "and near duplicates before tokenizer training and shard publication.";
  static const char doc_alpha_near[] =
      "The deterministic Eshkol transformer native corpus pipeline filters "
      "invalid UTF-8, low quality prose, repetitive lines, exact duplicates, "
      "and near duplicates before tokenizer training and shard checks.";
  static const char doc_beta_utf8[] =
      "Multilingual caf\xC3\xA9 na\xC3\xAFve r\xC3\xA9sum\xC3\xA9 and "
      "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E sequences enter the deterministic "
      "transformer tokenizer training pipeline so byte-level merges preserve "
      "lossless UTF-8 decoding across every published token shard.";
  static const char doc_gamma[] =
      "Every published token shard records canonical tokenizer fingerprints, "
      "little-endian signed token streams, and trailing SHA-256 digests so "
      "deterministic transformer training verifies corpus integrity before "
      "reading batches from disk.";

  const et_data4_document raw_corpus[10] = {
      {"raw-bad-utf8", bad_utf8_doc, sizeof(bad_utf8_doc)},
      {"raw-too-short", (const uint8_t *)short_doc, sizeof(short_doc) - 1u},
      {"raw-low-quality", (const uint8_t *)low_quality_doc,
       sizeof(low_quality_doc) - 1u},
      {"raw-repetitive", (const uint8_t *)repetitive_doc,
       sizeof(repetitive_doc) - 1u},
      {"raw-noisy-precursor", noisy_precursor_doc,
       sizeof(noisy_precursor_doc) - 1u},
      {"doc-alpha", (const uint8_t *)doc_alpha, sizeof(doc_alpha) - 1u},
      {"doc-alpha-exact", (const uint8_t *)doc_alpha, sizeof(doc_alpha) - 1u},
      {"doc-alpha-near", (const uint8_t *)doc_alpha_near,
       sizeof(doc_alpha_near) - 1u},
      {"doc-beta-utf8", (const uint8_t *)doc_beta_utf8,
       sizeof(doc_beta_utf8) - 1u},
      {"doc-gamma", (const uint8_t *)doc_gamma, sizeof(doc_gamma) - 1u},
  };

  et_data4_pipeline_config cfg;
  CHECK(et_data4_config_default(&cfg) == ET_DATA4_OK);
  cfg.min_bytes = 24u;
  cfg.max_bytes = 2048u;
  cfg.min_codepoints = 20u;
  cfg.max_codepoints = 2048u;
  cfg.min_printable_ratio = 0.90;
  cfg.min_alnum_ratio = 0.50;
  cfg.max_dup_line_ratio = 0.30;
  cfg.max_repeated_ngram_ratio = 0.40;
  cfg.rep_ngram_size = 5u;
  cfg.near_dup_enabled = 1u;
  cfg.dedup_ngram_size = 5u;
  cfg.minhash_num_perms = 64u;
  cfg.minhash_bands = 16u;
  cfg.minhash_seed = UINT64_C(0x4441544134534545);
  cfg.near_dup_jaccard_threshold = 0.75;

  /* 1. Two independent end-to-end runs -> byte-identical artifacts. */
  char run_a[4096];
  char run_b[4096];
  join_path(run_a, work_dir, "run-a");
  join_path(run_b, work_dir, "run-b");

  pipeline_receipt rec_a;
  pipeline_receipt rec_b;
  CHECK(run_end_to_end_pipeline(raw_corpus, 10u, &cfg, run_a, &rec_a, 1) ==
        PIPELINE_OK);
  CHECK(run_end_to_end_pipeline(raw_corpus, 10u, &cfg, run_b, &rec_b, 1) ==
        PIPELINE_OK);

  CHECK(memcmp(rec_a.report_sha256, rec_b.report_sha256,
               ET_DATA4_SHA256_BYTES) == 0);
  CHECK(memcmp(rec_a.bpe_sha256, rec_b.bpe_sha256, ET_T2_BPE_SHA256_BYTES) ==
        0);
  CHECK(memcmp(rec_a.manifest_sha256, rec_b.manifest_sha256, D1_SHA256_BYTES) ==
        0);
  CHECK(rec_a.shard_count == rec_b.shard_count);
  CHECK(rec_a.framed_token_count == rec_b.framed_token_count);

  char fa[4096];
  char fb[4096];
  join_path(fa, run_a, "quality_report.tsv");
  join_path(fb, run_b, "quality_report.tsv");
  CHECK(files_equal(fa, fb));
  join_path(fa, run_a, "tokenizer.etbpe");
  join_path(fb, run_b, "tokenizer.etbpe");
  CHECK(files_equal(fa, fb));

  char corpus_a[4096];
  char corpus_b[4096];
  join_path(corpus_a, run_a, "corpus");
  join_path(corpus_b, run_b, "corpus");
  join_path(fa, corpus_a, "manifest.etm");
  join_path(fb, corpus_b, "manifest.etm");
  CHECK(files_equal(fa, fb));
  for (uint64_t s = 0u; s < rec_a.shard_count; ++s) {
    char name[64];
    shard_name(name, s, 0);
    join_path(fa, corpus_a, name);
    join_path(fb, corpus_b, name);
    CHECK(files_equal(fa, fb));
  }

  /* 2. T2-N ETBPE100 tamper & symlink rejection checks. */
  char good_bpe[4096];
  join_path(good_bpe, run_a, "tokenizer.etbpe");
  verify_t2_tamper_rejections(work_dir, good_bpe);

  /* 3. D1 preexisting-target, lock, and tamper rejection checks. */
  verify_d1_tamper_and_preexisting_rejections(work_dir, corpus_a, corpus_b,
                                              &rec_a);

  /* 4. Empty corpus edge case: fails closed cleanly with zero published files. */
  char empty_dir[4096];
  join_path(empty_dir, work_dir, "empty-corpus");
  pipeline_receipt rec_empty;
  CHECK(run_end_to_end_pipeline(NULL, 0u, &cfg, empty_dir, &rec_empty, 0) ==
        PIPELINE_ERR_NO_KEPT_DOCS);
  CHECK(rec_empty.summary.input_documents == 0u &&
        rec_empty.summary.kept_documents == 0u);
  CHECK(dir_is_empty(empty_dir));

  /* 5. All-rejected corpus edge case: fails closed with zero published files. */
  const et_data4_document all_rejected[4] = {
      raw_corpus[0],
      raw_corpus[1],
      raw_corpus[2],
      raw_corpus[3],
  };
  char rej_dir[4096];
  join_path(rej_dir, work_dir, "all-rejected-corpus");
  pipeline_receipt rec_rej;
  CHECK(run_end_to_end_pipeline(all_rejected, 4u, &cfg, rej_dir, &rec_rej, 0) ==
        PIPELINE_ERR_NO_KEPT_DOCS);
  CHECK(rec_rej.summary.input_documents == 4u &&
        rec_rej.summary.kept_documents == 0u &&
        rec_rej.summary.rejected_utf8_documents == 1u &&
        rec_rej.summary.rejected_length_documents == 1u &&
        rec_rej.summary.rejected_quality_documents == 1u &&
        rec_rej.summary.rejected_repetition_documents == 1u);
  CHECK(dir_is_empty(rej_dir));

  /* Deterministic stdout (path-independent for cross-run cmp). */
  char rep_hex[65];
  char bpe_hex[65];
  char man_hex[65];
  sha256_to_hex(rec_a.report_sha256, rep_hex);
  sha256_to_hex(rec_a.bpe_sha256, bpe_hex);
  sha256_to_hex(rec_a.manifest_sha256, man_hex);

  printf(
      "DATA4Q input=%" PRIu64 " kept=%" PRIu64 " ordinals=5,8,9 utf8=%" PRIu64
      " length=%" PRIu64 " quality=%" PRIu64 " repetition=%" PRIu64
      " exact=%" PRIu64 " near=%" PRIu64 " near_jaccard=%" PRIu64 "/%" PRIu64
      " report_bytes=%zu report_sha256=%s\n",
      rec_a.summary.input_documents, rec_a.summary.kept_documents,
      rec_a.summary.rejected_utf8_documents,
      rec_a.summary.rejected_length_documents,
      rec_a.summary.rejected_quality_documents,
      rec_a.summary.rejected_repetition_documents,
      rec_a.summary.duplicate_exact_documents,
      rec_a.summary.duplicate_near_documents, rec_a.near_jaccard_num,
      rec_a.near_jaccard_den, rec_a.report_bytes, rep_hex);
  printf("T2N vocab=%" PRIu32 " merges=%" PRIu32 " bos=%" PRIu32
         " eos=%" PRIu32 " artifact_bytes=%zu sha256=%s unframed_tokens=%zu"
         " framed_tokens=%zu kept_bytes=%zu roundtrip=EXACT\n",
         rec_a.bpe_info.vocab_size, rec_a.bpe_info.merge_count,
         rec_a.bpe_info.bos_id, rec_a.bpe_info.eos_id,
         rec_a.bpe_artifact_bytes, bpe_hex, rec_a.unframed_token_count,
         rec_a.framed_token_count, rec_a.raw_kept_bytes);
  printf("D1 shards=%" PRIu64 " shard_limit=%d total_tokens=%zu"
         " manifest_sha256=%s repeat_parity=BYTE_IDENTICAL"
         " tamper_reject=ALL_PASS edge_empty_all_rejected=FAIL_CLOSED\n",
         rec_a.shard_count, D1_SHARD_TOKEN_LIMIT, rec_a.framed_token_count,
         man_hex);
  return EXIT_SUCCESS;
}
