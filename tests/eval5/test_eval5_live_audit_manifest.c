#define _POSIX_C_SOURCE 200809L

#define ET_G3C4_NATIVE_OWNER_PRIVATE 1
#define ET_G3C4_NATIVE_PINS_PRIVATE 1
#define ET_G3C4_CONTEXT_PRIVATE 1
#define ET_G3C4_ACTIVE_CALL_PRIVATE 1
#define ET_G3C4_GENERATOR_PRIVATE 1
#define ET_G3C4_PROVIDER_ROUTES_PRIVATE 1
#define ET_G3C4_FULL_PREFIX_FORWARD_PRIVATE 1

#include "../../src/eshkol_transformer/m3_call_f32_integration.c"
#include "../../src/eshkol_transformer/g3c4_model_owner.c"
#include "eshkol_transformer/eval5_benchmark_abi.h"

#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))
#define CHECK(condition)                                                     \
  do {                                                                       \
    if (!(condition)) {                                                      \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);        \
      exit(EXIT_FAILURE);                                                    \
    }                                                                        \
  } while (0)

enum {
  WINDOW = 4,
  VOCAB = 256,
  PROMPT = 2,
  FP_BYTES = 96,
  MAX_DOCS = 8,
  MAX_DOC_BYTES = 16,
  SPLIT_TRAIN = 0,
  SPLIT_CLEAN = 1,
  SPLIT_CONTAM = 2,
  SPLIT_COUNT = 3,
  CLEAN_CASES = 5,
  CONTAM_4B_CASES = 4
};

/* Standalone SHA-256 helper used to digest sealed G3-C4 weights and to
 * independently reseal/verify canonical EVAL5 manifests in negative tests. */
typedef struct {
  uint32_t h[8];
  uint64_t length;
  uint8_t block[64];
  size_t used;
} test_sha256_state;

static uint32_t test_rotr32(uint32_t x, unsigned n) {
  return (x >> n) | (x << (32u - n));
}

static void test_sha256_block(test_sha256_state *state,
                              const uint8_t block[64]) {
  static const uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
      0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
      0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
      0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
      0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
      0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
      0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
      0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  uint32_t w[64];
  for (size_t i = 0; i < 16u; ++i) {
    size_t j = i * 4u;
    w[i] = ((uint32_t)block[j] << 24u) | ((uint32_t)block[j + 1u] << 16u) |
           ((uint32_t)block[j + 2u] << 8u) | (uint32_t)block[j + 3u];
  }
  for (size_t i = 16u; i < 64u; ++i) {
    uint32_t s0 = test_rotr32(w[i - 15u], 7u) ^ test_rotr32(w[i - 15u], 18u) ^
                  (w[i - 15u] >> 3u);
    uint32_t s1 = test_rotr32(w[i - 2u], 17u) ^ test_rotr32(w[i - 2u], 19u) ^
                  (w[i - 2u] >> 10u);
    w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
  }
  uint32_t a = state->h[0], b = state->h[1], c = state->h[2], d = state->h[3];
  uint32_t e = state->h[4], f = state->h[5], g = state->h[6], h = state->h[7];
  for (size_t i = 0; i < 64u; ++i) {
    uint32_t s1 = test_rotr32(e, 6u) ^ test_rotr32(e, 11u) ^ test_rotr32(e, 25u);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + s1 + ch + k[i] + w[i];
    uint32_t s0 = test_rotr32(a, 2u) ^ test_rotr32(a, 13u) ^ test_rotr32(a, 22u);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = s0 + maj;
    h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  state->h[0] += a; state->h[1] += b; state->h[2] += c; state->h[3] += d;
  state->h[4] += e; state->h[5] += f; state->h[6] += g; state->h[7] += h;
}

static void test_sha256_init(test_sha256_state *state) {
  static const uint32_t init[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                   0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                   0x1f83d9abu, 0x5be0cd19u};
  memcpy(state->h, init, sizeof(init));
  state->length = 0u;
  state->used = 0u;
}

static void test_sha256_update(test_sha256_state *state, const void *data,
                               size_t length) {
  const uint8_t *bytes = (const uint8_t *)data;
  state->length += (uint64_t)length;
  while (length != 0u) {
    size_t take = 64u - state->used;
    if (take > length) take = length;
    memcpy(state->block + state->used, bytes, take);
    state->used += take;
    bytes += take;
    length -= take;
    if (state->used == 64u) {
      test_sha256_block(state, state->block);
      state->used = 0u;
    }
  }
}

static void test_sha256_final(test_sha256_state *state, uint8_t digest[32]) {
  uint64_t bits = state->length * UINT64_C(8);
  state->block[state->used++] = 0x80u;
  if (state->used > 56u) {
    memset(state->block + state->used, 0, 64u - state->used);
    test_sha256_block(state, state->block);
    state->used = 0u;
  }
  memset(state->block + state->used, 0, 56u - state->used);
  for (size_t i = 0; i < 8u; ++i)
    state->block[63u - i] = (uint8_t)(bits >> (8u * i));
  test_sha256_block(state, state->block);
  for (size_t i = 0; i < 8u; ++i) {
    digest[i * 4u] = (uint8_t)(state->h[i] >> 24u);
    digest[i * 4u + 1u] = (uint8_t)(state->h[i] >> 16u);
    digest[i * 4u + 2u] = (uint8_t)(state->h[i] >> 8u);
    digest[i * 4u + 3u] = (uint8_t)state->h[i];
  }
}

static void test_sha256(const void *data, size_t length, uint8_t digest[32]) {
  test_sha256_state state;
  test_sha256_init(&state);
  test_sha256_update(&state, data, length);
  test_sha256_final(&state, digest);
}

static void hex_encode(const uint8_t digest[32], char out[65]) {
  static const char digits[] = "0123456789abcdef";
  for (size_t i = 0; i < 32u; ++i) {
    out[2u * i] = digits[digest[i] >> 4u];
    out[2u * i + 1u] = digits[digest[i] & 0xfu];
  }
  out[64] = '\0';
}

static void put_le32(uint8_t out[4], uint32_t value) {
  out[0] = (uint8_t)(value & 0xffu);
  out[1] = (uint8_t)((value >> 8u) & 0xffu);
  out[2] = (uint8_t)((value >> 16u) & 0xffu);
  out[3] = (uint8_t)((value >> 24u) & 0xffu);
}

static void put_le64(uint8_t out[8], uint64_t value) {
  for (size_t i = 0; i < 8u; ++i)
    out[i] = (uint8_t)((value >> (8u * i)) & 0xffu);
}

static uint32_t read_le32(FILE *file) {
  uint8_t b[4];
  CHECK(fread(b, 1u, 4u, file) == 4u);
  return (uint32_t)b[0] | ((uint32_t)b[1] << 8u) |
         ((uint32_t)b[2] << 16u) | ((uint32_t)b[3] << 24u);
}

typedef struct {
  uint8_t dataset_sha256[ET_EVAL5_SHA256_BYTES];
  uint8_t fp[FP_BYTES];
  uint32_t vocab_size;
  size_t doc_count;
  uint8_t raw[MAX_DOCS][MAX_DOC_BYTES];
  uint32_t tok[MAX_DOCS][MAX_DOC_BYTES];
  size_t byte_len[MAX_DOCS];
  size_t token_len[MAX_DOCS];
  et_eval5_document docs[MAX_DOCS];
} corpus_bundle;

typedef struct {
  uint8_t tokenizer_fp[FP_BYTES];
  uint32_t tokenizer_vocab;
  uint8_t mapping[VOCAB];
  corpus_bundle splits[SPLIT_COUNT];
} fixture_inputs;

typedef struct {
  uint32_t tokens[WINDOW];
  float rows[WINDOW * VOCAB];
} live_window;

static void load_fixture_inputs(const char *path, fixture_inputs *out) {
  memset(out, 0, sizeof(*out));
  FILE *file = fopen(path, "rb");
  CHECK(file != NULL);
  char magic[8];
  CHECK(fread(magic, 1u, 8u, file) == 8u);
  CHECK(memcmp(magic, "E5LV1\0\0\0", 8u) == 0);
  out->tokenizer_vocab = read_le32(file);
  uint32_t fp_len = read_le32(file);
  CHECK(out->tokenizer_vocab == VOCAB && fp_len == FP_BYTES);
  CHECK(fread(out->tokenizer_fp, 1u, FP_BYTES, file) == FP_BYTES);
  CHECK(fread(out->mapping, 1u, VOCAB, file) == VOCAB);
  for (size_t i = 0; i < VOCAB; ++i)
    CHECK(out->mapping[i] == i);
  uint32_t split_count = read_le32(file);
  CHECK(split_count == SPLIT_COUNT);
  for (size_t s = 0; s < SPLIT_COUNT; ++s) {
    corpus_bundle *split = &out->splits[s];
    CHECK(fread(split->dataset_sha256, 1u, ET_EVAL5_SHA256_BYTES, file) ==
          ET_EVAL5_SHA256_BYTES);
    split->vocab_size = read_le32(file);
    uint32_t corpus_fp_len = read_le32(file);
    CHECK(split->vocab_size == VOCAB && corpus_fp_len == FP_BYTES);
    CHECK(fread(split->fp, 1u, FP_BYTES, file) == FP_BYTES);
    uint32_t doc_count = read_le32(file);
    CHECK(doc_count > 0u && doc_count <= MAX_DOCS);
    split->doc_count = doc_count;
    for (size_t d = 0; d < doc_count; ++d) {
      uint32_t blen = read_le32(file);
      uint32_t tlen = read_le32(file);
      CHECK(blen > 0u && blen <= MAX_DOC_BYTES && tlen == blen);
      split->byte_len[d] = blen;
      split->token_len[d] = tlen;
      CHECK(fread(split->raw[d], 1u, blen, file) == blen);
      for (size_t t = 0; t < tlen; ++t) {
        split->tok[d][t] = read_le32(file);
        CHECK(split->tok[d][t] == out->mapping[split->raw[d][t]]);
      }
      split->docs[d] = (et_eval5_document){
          .bytes = split->raw[d],
          .byte_count = split->byte_len[d],
          .tokens = split->tok[d],
          .token_count = split->token_len[d],
      };
    }
  }
  CHECK(fgetc(file) == EOF && !ferror(file) && fclose(file) == 0);
}

static void digest_g3c4_weights(void *owner, const char *weights_path,
                                uint8_t out_sha256[ET_EVAL5_SHA256_BYTES]) {
  static const char header[16] = "G3C4-WEIGHTS-V1\0";
  FILE *file = fopen(weights_path, "wb");
  CHECK(file != NULL);
  test_sha256_state hasher;
  test_sha256_init(&hasher);

  test_sha256_update(&hasher, header, sizeof(header));
  CHECK(fwrite(header, 1u, sizeof(header), file) == sizeof(header));

  uint8_t count_le[4];
  put_le32(count_le, 14u);
  test_sha256_update(&hasher, count_le, sizeof(count_le));
  CHECK(fwrite(count_le, 1u, sizeof(count_le), file) == sizeof(count_le));

  for (int64_t i = 0; i < 14; ++i) {
    void *param = et_g3c4_private_model_owner_parameter_v1(owner, i);
    CHECK(param != NULL);
    const et_f32_tensor *tensor = NULL;
    et_f32_tensor_error error;
    CHECK(et_f32_parameter_value_tensor_v1(param, &tensor, &error) == 0);
    CHECK(tensor != NULL);

    size_t rank = 0, elements = 0;
    CHECK(et_f32_tensor_rank_v1(tensor, &rank, &error) == 0);
    CHECK(rank > 0u && rank <= 4u);
    CHECK(et_f32_tensor_element_count_v1(tensor, &elements, &error) == 0);
    CHECK(elements > 0u);

    uint8_t rank_le[4];
    put_le32(rank_le, (uint32_t)rank);
    test_sha256_update(&hasher, rank_le, sizeof(rank_le));
    CHECK(fwrite(rank_le, 1u, sizeof(rank_le), file) == sizeof(rank_le));

    for (size_t d = 0; d < rank; ++d) {
      uint64_t extent = 0;
      uint8_t ext_le[8];
      CHECK(et_f32_tensor_shape_at_v1(tensor, d, &extent, &error) == 0);
      put_le64(ext_le, extent);
      test_sha256_update(&hasher, ext_le, sizeof(ext_le));
      CHECK(fwrite(ext_le, 1u, sizeof(ext_le), file) == sizeof(ext_le));
    }

    uint32_t *bits = malloc(elements * sizeof(uint32_t));
    uint8_t *le_bytes = malloc(elements * 4u);
    CHECK(bits != NULL && le_bytes != NULL);
    CHECK(et_f32_tensor_copy_bits_to_v1(tensor, bits, elements, &error) == 0);
    for (size_t e = 0; e < elements; ++e)
      put_le32(le_bytes + 4u * e, bits[e]);
    test_sha256_update(&hasher, le_bytes, elements * 4u);
    CHECK(fwrite(le_bytes, 1u, elements * 4u, file) == elements * 4u);
    free(le_bytes);
    free(bits);
  }
  CHECK(fclose(file) == 0);
  test_sha256_final(&hasher, out_sha256);
}

static void run_live_g3c4_forwards(
    const fixture_inputs *inputs, const char *weights_path,
    uint8_t checkpoint_sha256[ET_EVAL5_SHA256_BYTES],
    live_window clean_windows[CLEAN_CASES],
    live_window contam_windows[CONTAM_4B_CASES]) {
  static unsigned char identities[14];
  void *owner = et_g3c4_private_model_owner_create_seeded_v1(1729);
  CHECK(owner != NULL);
  for (int64_t i = 0; i < (int64_t)COUNT(identities); ++i)
    CHECK(et_g3c4_private_model_owner_bind_v1(owner, i, &identities[i]) == 0);
  for (int64_t i = 0; i < (int64_t)COUNT(identities); ++i)
    CHECK(et_g3c4_private_model_owner_initialize_v1(owner, i) == 0);
  CHECK(et_g3c4_private_model_owner_prepare_seal_v1(owner) == 0);
  CHECK(et_g3c4_private_model_owner_commit_seal_v1(owner) == 0);

  digest_g3c4_weights(owner, weights_path, checkpoint_sha256);

  void *context = et_g3c4_private_generator_seed_v1(
      owner, 7, 0, INT64_C(0x3f800000), VOCAB, INT64_C(0x3f800000), 1, -1);
  CHECK(context != NULL);
  CHECK(et_g3c4_private_call_acquire_v1(context, 0, 0) == 0);

  const corpus_bundle *clean = &inputs->splits[SPLIT_CLEAN];
  CHECK(clean->doc_count == CLEAN_CASES);
  for (size_t i = 0; i < CLEAN_CASES; ++i) {
    int64_t ids[WINDOW];
    CHECK(clean->token_len[i] == WINDOW);
    for (size_t t = 0; t < WINDOW; ++t) {
      clean_windows[i].tokens[t] = clean->tok[i][t];
      ids[t] = (int64_t)clean->tok[i][t];
    }
    CHECK(et_g3c4_private_full_prefix_forward_v1(context, ids,
                                                 clean_windows[i].rows) == 0);
    for (size_t j = 0; j < WINDOW * VOCAB; ++j)
      CHECK(isfinite(clean_windows[i].rows[j]));
  }

  const corpus_bundle *contam = &inputs->splits[SPLIT_CONTAM];
  size_t out_idx = 0;
  for (size_t i = 0; i < contam->doc_count; ++i) {
    if (contam->token_len[i] != WINDOW) continue;
    CHECK(out_idx < CONTAM_4B_CASES);
    int64_t ids[WINDOW];
    for (size_t t = 0; t < WINDOW; ++t) {
      contam_windows[out_idx].tokens[t] = contam->tok[i][t];
      ids[t] = (int64_t)contam->tok[i][t];
    }
    CHECK(et_g3c4_private_full_prefix_forward_v1(
              context, ids, contam_windows[out_idx].rows) == 0);
    for (size_t j = 0; j < WINDOW * VOCAB; ++j)
      CHECK(isfinite(contam_windows[out_idx].rows[j]));
    ++out_idx;
  }
  CHECK(out_idx == CONTAM_4B_CASES);

  /* Verify live causal prefix invariance across the clean windows. */
  for (size_t i = 0; i < CLEAN_CASES; ++i) {
    for (size_t j = i + 1u; j < CLEAN_CASES; ++j) {
      size_t common = 0;
      while (common < WINDOW &&
             clean_windows[i].tokens[common] == clean_windows[j].tokens[common])
        ++common;
      CHECK(common >= PROMPT && common < WINDOW);
      CHECK(memcmp(clean_windows[i].rows, clean_windows[j].rows,
                   common * VOCAB * sizeof(float)) == 0);
      CHECK(memcmp(clean_windows[i].rows + common * VOCAB,
                   clean_windows[j].rows + common * VOCAB,
                   VOCAB * sizeof(float)) != 0);
    }
  }
  /* Verify live reuse parity between clean[0..1] and contam[2..3] ("Q=1.", "Q=11"). */
  CHECK(memcmp(clean_windows[0].rows, contam_windows[2].rows,
               sizeof(clean_windows[0].rows)) == 0);
  CHECK(memcmp(clean_windows[1].rows, contam_windows[3].rows,
               sizeof(clean_windows[1].rows)) == 0);

  CHECK(et_g3c4_private_call_finish_v1(context) == 0);
  CHECK(et_g3c4_private_generator_close_v1(context) == 0);
}

static et_eval5_sequence make_choice(const live_window *source, size_t length) {
  CHECK(length > 0u && length <= WINDOW - PROMPT);
  return (et_eval5_sequence){
      .logits = source->rows + (PROMPT - 1u) * VOCAB,
      .target_ids = source->tokens + PROMPT,
      .token_count = length,
      .vocab_size = VOCAB,
      .logit_count = length * VOCAB,
  };
}

static long double ref_sequence_nll(const et_eval5_sequence *seq) {
  long double total = 0.0L;
  for (size_t r = 0; r < seq->token_count; ++r) {
    const float *row = seq->logits + r * seq->vocab_size;
    long double top = row[0];
    for (size_t c = 1u; c < seq->vocab_size; ++c)
      if ((long double)row[c] > top) top = (long double)row[c];
    long double sum = 0.0L;
    for (size_t c = 0; c < seq->vocab_size; ++c)
      sum += expl((long double)row[c] - top);
    total += (top - (long double)row[seq->target_ids[r]]) + logl(sum);
  }
  CHECK(isfinite(total));
  return total;
}

static void check_close_ld(double actual, long double expected, double rtol) {
  long double diff = fabsl((long double)actual - expected);
  long double scale = fabsl(expected) > 1.0L ? fabsl(expected) : 1.0L;
  CHECK(diff <= (long double)rtol * scale);
}

static void check_no_temp_manifests(const char *dir_path) {
  DIR *dir = opendir(dir_path);
  CHECK(dir != NULL);
  struct dirent *entry;
  while ((entry = readdir(dir)) != NULL) {
    CHECK(strncmp(entry->d_name, ".eval5-manifest.", 16u) != 0);
  }
  CHECK(closedir(dir) == 0);
}

static int file_exists(const char *path) {
  struct stat st;
  if (lstat(path, &st) == 0) return 1;
  CHECK(errno == ENOENT);
  return 0;
}

static void read_all_bytes(const char *path, char *buf, size_t capacity,
                           size_t *out_size) {
  FILE *file = fopen(path, "rb");
  CHECK(file != NULL);
  size_t n = fread(buf, 1u, capacity, file);
  CHECK(!ferror(file) && feof(file) && fclose(file) == 0);
  *out_size = n;
}

static void write_all_bytes(const char *path, const char *buf, size_t size) {
  FILE *file = fopen(path, "wb");
  CHECK(file != NULL);
  CHECK(fwrite(buf, 1u, size, file) == size);
  CHECK(fclose(file) == 0);
}

static et_eval5_status run_and_publish(const et_eval5_benchmark_request *req,
                                       const char *path,
                                       et_eval5_benchmark_result *out) {
  et_eval5_status status = et_eval5_run_benchmark(req, out);
  if (status != ET_EVAL5_OK) return status;
  return et_eval5_manifest_write_atomic(path, &out->manifest);
}

static void verify_published_manifest(const char *path,
                                      const et_eval5_benchmark_result *expected) {
  char disk_bytes[ET_EVAL5_MANIFEST_MAX_BYTES + 1u];
  size_t disk_size = 0;
  read_all_bytes(path, disk_bytes, sizeof(disk_bytes), &disk_size);
  CHECK(disk_size == expected->canonical_size);
  CHECK(memcmp(disk_bytes, expected->canonical_bytes, disk_size) == 0);

  et_eval5_manifest parsed_file;
  memset(&parsed_file, 0x5a, sizeof(parsed_file));
  CHECK(et_eval5_manifest_read_file(path, &parsed_file) == ET_EVAL5_OK);

  et_eval5_manifest parsed_mem;
  memset(&parsed_mem, 0xa5, sizeof(parsed_mem));
  CHECK(et_eval5_manifest_parse(expected->canonical_bytes,
                                expected->canonical_size,
                                &parsed_mem) == ET_EVAL5_OK);

  CHECK(memcmp(&parsed_file, &parsed_mem, sizeof(parsed_file)) == 0);
  CHECK(memcmp(&parsed_file, &expected->manifest, sizeof(parsed_file)) == 0);

  /* Independent SHA-256 check over prefix preceding manifest_sha256=. */
  const char *checksum_line = strstr(expected->canonical_bytes,
                                     "\nmanifest_sha256=");
  CHECK(checksum_line != NULL);
  size_t payload_len = (size_t)(checksum_line - expected->canonical_bytes) + 1u;
  uint8_t digest[32];
  test_sha256(expected->canonical_bytes, payload_len, digest);
  CHECK(memcmp(digest, parsed_file.manifest_sha256, 32u) == 0);

  /* Canonical re-format must be byte-for-byte identical. */
  char reformatted[ET_EVAL5_MANIFEST_MAX_BYTES + 1u];
  size_t reformatted_size = 0;
  CHECK(et_eval5_manifest_format(&parsed_file, reformatted, sizeof(reformatted),
                                 &reformatted_size) == ET_EVAL5_OK);
  CHECK(reformatted_size == expected->canonical_size);
  CHECK(memcmp(reformatted, expected->canonical_bytes, reformatted_size + 1u) ==
        0);
}

static void check_rejected_benchmark(const et_eval5_benchmark_request *req,
                                     et_eval5_status expected_status) {
  et_eval5_benchmark_result result;
  unsigned char before[sizeof(result)];
  memset(&result, 0xcd, sizeof(result));
  memcpy(before, &result, sizeof(result));
  et_eval5_status status = et_eval5_run_benchmark(req, &result);
  CHECK(status == expected_status);
  CHECK(memcmp(&result, before, sizeof(result)) == 0);
}

static void check_tampered_manifests(const char *out_dir,
                                     const et_eval5_benchmark_result *clean) {
  char buf[ET_EVAL5_MANIFEST_MAX_BYTES + 16u];
  et_eval5_manifest out;
  unsigned char sentinel[sizeof(out)];
  memset(&out, 0x3c, sizeof(out));
  memcpy(sentinel, &out, sizeof(out));

  /* 1. Flip one hex character in manifest_sha256 -> ERR_CHECKSUM. */
  memcpy(buf, clean->canonical_bytes, clean->canonical_size + 1u);
  size_t last_hex = clean->canonical_size - 2u;
  buf[last_hex] = (buf[last_hex] == '0') ? '1' : '0';
  CHECK(et_eval5_manifest_parse(buf, clean->canonical_size, &out) ==
        ET_EVAL5_ERR_CHECKSUM);
  CHECK(memcmp(&out, sentinel, sizeof(out)) == 0);

  /* Also verify via file read path (et_eval5_manifest_read_file). */
  char tamper_path[512];
  CHECK(snprintf(tamper_path, sizeof(tamper_path), "%s/tampered.tmp", out_dir) <
        (int)sizeof(tamper_path));
  write_all_bytes(tamper_path, buf, clean->canonical_size);
  CHECK(et_eval5_manifest_read_file(tamper_path, &out) == ET_EVAL5_ERR_CHECKSUM);
  CHECK(memcmp(&out, sentinel, sizeof(out)) == 0);

  /* 2. Mutate suite field without updating checksum -> ERR_CHECKSUM. */
  memcpy(buf, clean->canonical_bytes, clean->canonical_size + 1u);
  char *suite = strstr(buf, "suite=");
  CHECK(suite != NULL);
  suite[6] = (suite[6] == 'g') ? 'h' : 'g';
  CHECK(et_eval5_manifest_parse(buf, clean->canonical_size, &out) ==
        ET_EVAL5_ERR_CHECKSUM);
  CHECK(memcmp(&out, sentinel, sizeof(out)) == 0);

  /* 3. Trailing byte after manifest_sha256 -> ERR_FORMAT. */
  memcpy(buf, clean->canonical_bytes, clean->canonical_size);
  buf[clean->canonical_size] = '\n';
  CHECK(et_eval5_manifest_parse(buf, clean->canonical_size + 1u, &out) ==
        ET_EVAL5_ERR_FORMAT);
  CHECK(memcmp(&out, sentinel, sizeof(out)) == 0);

  /* 4. Reseal with tampered inconsistent lm.mean_nll -> ERR_FORMAT. */
  memcpy(buf, clean->canonical_bytes, clean->canonical_size + 1u);
  char *mean_field = strstr(buf, "lm.mean_nll=");
  CHECK(mean_field != NULL);
  mean_field[12] = (mean_field[12] == '4') ? '3' : '4';
  char *ck = strstr(buf, "\nmanifest_sha256=");
  CHECK(ck != NULL);
  size_t payload_len = (size_t)(ck - buf) + 1u;
  uint8_t digest[32];
  char hex[65];
  test_sha256(buf, payload_len, digest);
  hex_encode(digest, hex);
  memcpy(ck + 17, hex, 64u);
  write_all_bytes(tamper_path, buf, clean->canonical_size);
  CHECK(et_eval5_manifest_read_file(tamper_path, &out) == ET_EVAL5_ERR_FORMAT);
  CHECK(memcmp(&out, sentinel, sizeof(out)) == 0);

  /* 5. Reseal with inconsistent mc.accuracy -> ERR_FORMAT. */
  memcpy(buf, clean->canonical_bytes, clean->canonical_size + 1u);
  char *acc_field = strstr(buf, "mc.accuracy=");
  CHECK(acc_field != NULL);
  memcpy(acc_field + 12, "0000000000000000", 16u);
  ck = strstr(buf, "\nmanifest_sha256=");
  CHECK(ck != NULL);
  payload_len = (size_t)(ck - buf) + 1u;
  test_sha256(buf, payload_len, digest);
  hex_encode(digest, hex);
  memcpy(ck + 17, hex, 64u);
  CHECK(et_eval5_manifest_parse(buf, clean->canonical_size, &out) ==
        ET_EVAL5_ERR_FORMAT);
  CHECK(memcmp(&out, sentinel, sizeof(out)) == 0);

  /* 5b. Reseal with inconsistent audit.contamination_rate -> ERR_FORMAT. */
  memcpy(buf, clean->canonical_bytes, clean->canonical_size + 1u);
  char *rate_field = strstr(buf, "audit.contamination_rate=");
  CHECK(rate_field != NULL);
  memcpy(rate_field + 25, "3fe0000000000000", 16u);
  ck = strstr(buf, "\nmanifest_sha256=");
  CHECK(ck != NULL);
  payload_len = (size_t)(ck - buf) + 1u;
  test_sha256(buf, payload_len, digest);
  hex_encode(digest, hex);
  memcpy(ck + 17, hex, 64u);
  CHECK(et_eval5_manifest_parse(buf, clean->canonical_size, &out) ==
        ET_EVAL5_ERR_FORMAT);
  CHECK(memcmp(&out, sentinel, sizeof(out)) == 0);

  /* 6. Reseal with unsupported version=2.0 -> ERR_VERSION. */
  memcpy(buf, clean->canonical_bytes, clean->canonical_size + 1u);
  char *ver = strstr(buf, "version=1.0\n");
  CHECK(ver != NULL);
  ver[8] = '2';
  ck = strstr(buf, "\nmanifest_sha256=");
  CHECK(ck != NULL);
  payload_len = (size_t)(ck - buf) + 1u;
  test_sha256(buf, payload_len, digest);
  hex_encode(digest, hex);
  memcpy(ck + 17, hex, 64u);
  CHECK(et_eval5_manifest_parse(buf, clean->canonical_size, &out) ==
        ET_EVAL5_ERR_VERSION);
  CHECK(memcmp(&out, sentinel, sizeof(out)) == 0);

  /* 7. Symlink to valid manifest rejected by O_NOFOLLOW -> ERR_IO. */
  char valid_path[512], link_path[512];
  CHECK(snprintf(valid_path, sizeof(valid_path), "%s/clean-token-lm-mc.manifest",
                 out_dir) < (int)sizeof(valid_path));
  CHECK(snprintf(link_path, sizeof(link_path), "%s/manifest-symlink.tmp",
                 out_dir) < (int)sizeof(link_path));
  (void)unlink(link_path);
  CHECK(symlink(valid_path, link_path) == 0);
  CHECK(et_eval5_manifest_read_file(link_path, &out) == ET_EVAL5_ERR_IO);
  CHECK(memcmp(&out, sentinel, sizeof(out)) == 0);

  CHECK(unlink(link_path) == 0);
  CHECK(unlink(tamper_path) == 0);
}

int main(int argc, char **argv) {
  CHECK(argc == 3);
  const char *inputs_path = argv[1];
  const char *out_dir = argv[2];

  fixture_inputs inputs;
  load_fixture_inputs(inputs_path, &inputs);

  char weights_path[512];
  CHECK(snprintf(weights_path, sizeof(weights_path), "%s/checkpoint-weights.bin",
                 out_dir) < (int)sizeof(weights_path));

  uint8_t checkpoint_sha256[ET_EVAL5_SHA256_BYTES];
  live_window clean_windows[CLEAN_CASES];
  live_window contam_windows[CONTAM_4B_CASES];
  run_live_g3c4_forwards(&inputs, weights_path, checkpoint_sha256,
                         clean_windows, contam_windows);

  /* Dump live logits for independent Python oracle scoring parity. */
  char logits_path[512];
  CHECK(snprintf(logits_path, sizeof(logits_path), "%s/live-logits.bin",
                 out_dir) < (int)sizeof(logits_path));
  FILE *logits_file = fopen(logits_path, "wb");
  CHECK(logits_file != NULL);
  for (size_t i = 0; i < CLEAN_CASES; ++i) {
    CHECK(fwrite(clean_windows[i].tokens, sizeof(uint32_t), WINDOW,
                 logits_file) == WINDOW);
    CHECK(fwrite(clean_windows[i].rows, sizeof(float), WINDOW * VOCAB,
                 logits_file) == WINDOW * VOCAB);
  }
  for (size_t i = 0; i < CONTAM_4B_CASES; ++i) {
    CHECK(fwrite(contam_windows[i].tokens, sizeof(uint32_t), WINDOW,
                 logits_file) == WINDOW);
    CHECK(fwrite(contam_windows[i].rows, sizeof(float), WINDOW * VOCAB,
                 logits_file) == WINDOW * VOCAB);
  }
  CHECK(fclose(logits_file) == 0);

  /* Build flattened causal LM inputs over the 5 clean 4-byte windows (15 rows). */
  enum { CLEAN_LM_ROWS = CLEAN_CASES * (WINDOW - 1) };
  float clean_lm_logits[CLEAN_LM_ROWS * VOCAB];
  uint32_t clean_lm_targets[CLEAN_LM_ROWS];
  for (size_t i = 0; i < CLEAN_CASES; ++i) {
    memcpy(clean_lm_logits + i * (WINDOW - 1u) * VOCAB, clean_windows[i].rows,
           (WINDOW - 1u) * VOCAB * sizeof(float));
    for (size_t t = 0; t < WINDOW - 1u; ++t)
      clean_lm_targets[i * (WINDOW - 1u) + t] = clean_windows[i].tokens[t + 1u];
  }
  const et_eval5_sequence clean_lm_seq = {
      .logits = clean_lm_logits,
      .target_ids = clean_lm_targets,
      .token_count = CLEAN_LM_ROWS,
      .vocab_size = VOCAB,
      .logit_count = CLEAN_LM_ROWS * VOCAB,
  };

  /* Build live MC items over clean windows (length contrast + exact ties). */
  const et_eval5_sequence contrast_choices[] = {
      make_choice(&clean_windows[0], 1u), make_choice(&clean_windows[1], 2u)};
  const et_eval5_sequence tied_choices[] = {
      make_choice(&clean_windows[0], 1u), make_choice(&clean_windows[2], 1u)};
  const et_eval5_choice_item clean_mc_items[] = {
      {contrast_choices, COUNT(contrast_choices), 1u},
      {tied_choices, COUNT(tied_choices), 0u},
      {tied_choices, COUNT(tied_choices), 1u},
  };

  /* Confirm standalone contamination audit on clean corpus (token & byte). */
  const et_eval5_contamination_config strict_token_policy = {
      .ngram_mode = ET_EVAL5_NGRAM_TOKENS,
      .ngram_order = 3u,
      .forbid_exact_match = 1u,
      .min_ngram_overlap = 0.25,
      .max_allowed_rate = 0.0,
  };
  const et_eval5_contamination_config strict_byte_policy = {
      .ngram_mode = ET_EVAL5_NGRAM_BYTES,
      .ngram_order = 3u,
      .forbid_exact_match = 1u,
      .min_ngram_overlap = 0.25,
      .max_allowed_rate = 0.0,
  };

  uint64_t audit_indices[MAX_DOCS];
  et_eval5_contamination_summary audit_summary;
  CHECK(et_eval5_audit_contamination(
            inputs.splits[SPLIT_TRAIN].docs, inputs.splits[SPLIT_TRAIN].doc_count,
            inputs.splits[SPLIT_CLEAN].docs, inputs.splits[SPLIT_CLEAN].doc_count,
            &strict_token_policy, audit_indices, COUNT(audit_indices),
            &audit_summary) == ET_EVAL5_OK);
  CHECK(audit_summary.eval_documents == 5u &&
        audit_summary.contaminated_documents == 0u &&
        audit_summary.exact_doc_matches == 0u &&
        audit_summary.ngram_contaminated_docs == 0u &&
        audit_summary.total_eval_ngrams == 10u &&
        audit_summary.matched_eval_ngrams == 0u &&
        audit_summary.contamination_rate == 0.0);

  /* Case 1: Clean corpus, Token 3-gram audit, LM + MC (normalized), max_samples=0. */
  et_eval5_benchmark_request clean_token_req = {
      .suite = "g3c4-live-audit-manifest",
      .task = "lm-and-mc",
      .split = "eval-clean.v1",
      .context_length = WINDOW,
      .max_samples = 0u,
      .contamination = strict_token_policy,
      .tokenizer = {inputs.tokenizer_fp, FP_BYTES, VOCAB},
      .train = {inputs.splits[SPLIT_TRAIN].docs,
                inputs.splits[SPLIT_TRAIN].doc_count,
                {inputs.splits[SPLIT_TRAIN].fp, FP_BYTES, VOCAB},
                {0}},
      .eval = {inputs.splits[SPLIT_CLEAN].docs,
               inputs.splits[SPLIT_CLEAN].doc_count,
               {inputs.splits[SPLIT_CLEAN].fp, FP_BYTES, VOCAB},
               {0}},
      .metric_mask = ET_EVAL5_METRIC_LM | ET_EVAL5_METRIC_MC,
      .mc_normalize_by_length = 1u,
      .lm_sequence = &clean_lm_seq,
      .lm_byte_count = CLEAN_LM_ROWS,
      .lm_sample_count = CLEAN_CASES,
      .mc_items = clean_mc_items,
      .mc_item_count = COUNT(clean_mc_items),
  };
  memcpy(clean_token_req.train.dataset_sha256,
         inputs.splits[SPLIT_TRAIN].dataset_sha256, ET_EVAL5_SHA256_BYTES);
  memcpy(clean_token_req.eval.dataset_sha256,
         inputs.splits[SPLIT_CLEAN].dataset_sha256, ET_EVAL5_SHA256_BYTES);
  memcpy(clean_token_req.checkpoint_sha256, checkpoint_sha256,
         ET_EVAL5_SHA256_BYTES);

  et_eval5_benchmark_result clean_token_res;
  char clean_token_path[512];
  CHECK(snprintf(clean_token_path, sizeof(clean_token_path),
                 "%s/clean-token-lm-mc.manifest", out_dir) <
        (int)sizeof(clean_token_path));
  CHECK(run_and_publish(&clean_token_req, clean_token_path, &clean_token_res) ==
        ET_EVAL5_OK);
  verify_published_manifest(clean_token_path, &clean_token_res);
  check_no_temp_manifests(out_dir);

  /* Verify numeric parity against standalone EVAL5 scorers & long double oracle. */
  et_eval5_lm_metrics direct_lm;
  et_eval5_mc_metrics direct_mc_norm, direct_mc_raw;
  CHECK(et_eval5_score_lm(&clean_lm_seq, CLEAN_LM_ROWS, &direct_lm) ==
        ET_EVAL5_OK);
  CHECK(et_eval5_score_mc(clean_mc_items, COUNT(clean_mc_items), 1u,
                          &direct_mc_norm) == ET_EVAL5_OK);
  CHECK(et_eval5_score_mc(clean_mc_items, COUNT(clean_mc_items), 0u,
                          &direct_mc_raw) == ET_EVAL5_OK);
  CHECK(memcmp(&clean_token_res.manifest.lm, &direct_lm, sizeof(direct_lm)) ==
        0);
  CHECK(memcmp(&clean_token_res.manifest.mc, &direct_mc_norm,
               sizeof(direct_mc_norm)) == 0);
  CHECK(clean_token_res.manifest.mc.correct_count == 2u &&
        clean_token_res.manifest.mc.total_count == 3u);
  CHECK(direct_mc_raw.correct_count == 1u && direct_mc_raw.total_count == 3u);

  uint8_t expected_tok_sha[ET_EVAL5_SHA256_BYTES];
  CHECK(et_eval5_bind_tokenizer_identity(
            inputs.tokenizer_fp, FP_BYTES, VOCAB,
            inputs.splits[SPLIT_CLEAN].fp, FP_BYTES, VOCAB,
            expected_tok_sha) == ET_EVAL5_OK);
  CHECK(memcmp(clean_token_res.manifest.tokenizer_sha256, expected_tok_sha,
               ET_EVAL5_SHA256_BYTES) == 0);

  long double ref_total = ref_sequence_nll(&clean_lm_seq);
  long double ref_mean = ref_total / (long double)CLEAN_LM_ROWS;
  long double ref_ppl = expl(ref_mean);
  long double ref_bpb = ref_total / (logl(2.0L) * (long double)CLEAN_LM_ROWS);
  check_close_ld(clean_token_res.manifest.lm.total_nll, ref_total, 1e-13);
  check_close_ld(clean_token_res.manifest.lm.mean_nll, ref_mean, 1e-13);
  check_close_ld(clean_token_res.manifest.lm.perplexity, ref_ppl, 1e-13);
  check_close_ld(clean_token_res.manifest.lm.bits_per_byte, ref_bpb, 1e-13);

  /* Case 2: Clean corpus, Byte 3-gram audit, LM + MC (raw mode), max_samples=5. */
  et_eval5_benchmark_request clean_byte_req = clean_token_req;
  memcpy(clean_byte_req.task, "lm-and-mc-raw", sizeof("lm-and-mc-raw"));
  clean_byte_req.max_samples = 5u;
  clean_byte_req.contamination = strict_byte_policy;
  clean_byte_req.mc_normalize_by_length = 0u;

  et_eval5_benchmark_result clean_byte_res;
  char clean_byte_path[512];
  CHECK(snprintf(clean_byte_path, sizeof(clean_byte_path),
                 "%s/clean-byte-lm-mc-raw.manifest", out_dir) <
        (int)sizeof(clean_byte_path));
  CHECK(run_and_publish(&clean_byte_req, clean_byte_path, &clean_byte_res) ==
        ET_EVAL5_OK);
  verify_published_manifest(clean_byte_path, &clean_byte_res);
  CHECK(clean_byte_res.manifest.mc.correct_count == 1u &&
        clean_byte_res.manifest.mc.total_count == 3u);
  CHECK(memcmp(&clean_byte_res.manifest.lm, &direct_lm, sizeof(direct_lm)) == 0);

  /* Case 3: Contaminated corpus (exact match + n-gram overlap + exact-only short doc). */
  for (int mode = 0; mode < 2; ++mode) {
    const et_eval5_contamination_config *pol =
        mode == 0 ? &strict_token_policy : &strict_byte_policy;
    memset(audit_indices, 0xee, sizeof(audit_indices));
    memset(&audit_summary, 0xee, sizeof(audit_summary));
    CHECK(et_eval5_audit_contamination(
              inputs.splits[SPLIT_TRAIN].docs,
              inputs.splits[SPLIT_TRAIN].doc_count,
              inputs.splits[SPLIT_CONTAM].docs,
              inputs.splits[SPLIT_CONTAM].doc_count,
              pol, audit_indices, COUNT(audit_indices),
              &audit_summary) == ET_EVAL5_ERR_CONTAMINATED);
    CHECK(audit_summary.eval_documents == 5u &&
          audit_summary.contaminated_documents == 3u &&
          audit_summary.exact_doc_matches == 2u &&
          audit_summary.ngram_contaminated_docs == 2u &&
          audit_summary.total_eval_ngrams == 8u &&
          audit_summary.matched_eval_ngrams == 3u &&
          audit_summary.contamination_rate == 0.6);
    CHECK(audit_indices[0] == 0u && audit_indices[1] == 1u &&
          audit_indices[2] == 2u);
  }

  /* Build live LM & MC inputs for contaminated corpus (4 full 4-byte docs = 12 rows). */
  enum { CONTAM_LM_ROWS = CONTAM_4B_CASES * (WINDOW - 1) };
  float contam_lm_logits[CONTAM_LM_ROWS * VOCAB];
  uint32_t contam_lm_targets[CONTAM_LM_ROWS];
  for (size_t i = 0; i < CONTAM_4B_CASES; ++i) {
    memcpy(contam_lm_logits + i * (WINDOW - 1u) * VOCAB, contam_windows[i].rows,
           (WINDOW - 1u) * VOCAB * sizeof(float));
    for (size_t t = 0; t < WINDOW - 1u; ++t)
      contam_lm_targets[i * (WINDOW - 1u) + t] = contam_windows[i].tokens[t + 1u];
  }
  const et_eval5_sequence contam_lm_seq = {
      .logits = contam_lm_logits,
      .target_ids = contam_lm_targets,
      .token_count = CONTAM_LM_ROWS,
      .vocab_size = VOCAB,
      .logit_count = CONTAM_LM_ROWS * VOCAB,
  };
  const et_eval5_sequence contam_mc_0[] = {
      make_choice(&contam_windows[2], 1u), make_choice(&contam_windows[3], 2u)};
  const et_eval5_sequence contam_mc_1[] = {
      make_choice(&contam_windows[0], 2u), make_choice(&contam_windows[1], 2u)};
  const et_eval5_choice_item contam_mc_items[] = {
      {contam_mc_0, COUNT(contam_mc_0), 1u},
      {contam_mc_1, COUNT(contam_mc_1), 0u},
  };

  et_eval5_benchmark_request contam_req = clean_token_req;
  memcpy(contam_req.split, "eval-contaminated.v1",
         sizeof("eval-contaminated.v1"));
  contam_req.eval.documents = inputs.splits[SPLIT_CONTAM].docs;
  contam_req.eval.document_count = inputs.splits[SPLIT_CONTAM].doc_count;
  contam_req.eval.tokenizer = (et_eval5_tokenizer_identity){
      inputs.splits[SPLIT_CONTAM].fp, FP_BYTES, VOCAB};
  memcpy(contam_req.eval.dataset_sha256,
         inputs.splits[SPLIT_CONTAM].dataset_sha256, ET_EVAL5_SHA256_BYTES);
  contam_req.lm_sequence = &contam_lm_seq;
  contam_req.lm_byte_count = CONTAM_LM_ROWS;
  contam_req.lm_sample_count = CONTAM_4B_CASES;
  contam_req.mc_items = contam_mc_items;
  contam_req.mc_item_count = COUNT(contam_mc_items);

  /* Reject under strict gate, exact-forbid gate (even at rate=1.0), and rate<0.6. */
  check_rejected_benchmark(&contam_req, ET_EVAL5_ERR_CONTAMINATED);
  {
    /* Audit-first guarantee: even with deliberately non-finite LM logits,
     * contamination rejection must fire before touching metrics! */
    float nan_logits[CONTAM_LM_ROWS * VOCAB];
    memcpy(nan_logits, contam_lm_logits, sizeof(nan_logits));
    nan_logits[0] = NAN;
    et_eval5_sequence nan_seq = contam_lm_seq;
    nan_seq.logits = nan_logits;
    et_eval5_benchmark_request audit_first = contam_req;
    audit_first.lm_sequence = &nan_seq;
    check_rejected_benchmark(&audit_first, ET_EVAL5_ERR_CONTAMINATED);
  }
  {
    et_eval5_benchmark_request forbid_exact = contam_req;
    forbid_exact.contamination.forbid_exact_match = 1u;
    forbid_exact.contamination.max_allowed_rate = 1.0;
    check_rejected_benchmark(&forbid_exact, ET_EVAL5_ERR_CONTAMINATED);
  }
  {
    et_eval5_benchmark_request rate_cap = contam_req;
    rate_cap.contamination.forbid_exact_match = 0u;
    rate_cap.contamination.max_allowed_rate = 0.59;
    check_rejected_benchmark(&rate_cap, ET_EVAL5_ERR_CONTAMINATED);
  }

  /* Permissive exact boundary (forbid_exact_match=0, max_allowed_rate=0.6) succeeds! */
  et_eval5_benchmark_request contam_admit_req = contam_req;
  contam_admit_req.contamination.forbid_exact_match = 0u;
  contam_admit_req.contamination.max_allowed_rate = 0.6;
  et_eval5_benchmark_result contam_admit_res;
  char contam_admit_path[512];
  CHECK(snprintf(contam_admit_path, sizeof(contam_admit_path),
                 "%s/contaminated-admitted.manifest", out_dir) <
        (int)sizeof(contam_admit_path));
  CHECK(run_and_publish(&contam_admit_req, contam_admit_path,
                        &contam_admit_res) == ET_EVAL5_OK);
  verify_published_manifest(contam_admit_path, &contam_admit_res);
  CHECK(contam_admit_res.manifest.audit.eval_documents == 5u &&
        contam_admit_res.manifest.audit.contaminated_documents == 3u &&
        contam_admit_res.manifest.audit.exact_doc_matches == 2u &&
        contam_admit_res.manifest.audit.ngram_contaminated_docs == 2u &&
        contam_admit_res.manifest.audit.total_eval_ngrams == 8u &&
        contam_admit_res.manifest.audit.matched_eval_ngrams == 3u &&
        contam_admit_res.manifest.audit.contamination_rate == 0.6);

  /* Case 4: Zero partial manifest publication on rejection + clean retry. */
  char retry_path[512];
  CHECK(snprintf(retry_path, sizeof(retry_path), "%s/retry-gate.manifest",
                 out_dir) < (int)sizeof(retry_path));
  (void)unlink(retry_path);

  et_eval5_benchmark_result retry_res;
  unsigned char poisoned[sizeof(retry_res)];
  memset(&retry_res, 0x7e, sizeof(retry_res));
  memcpy(poisoned, &retry_res, sizeof(retry_res));

  /* 4a. Contamination rejection leaves zero file and zero temp files. */
  CHECK(run_and_publish(&contam_req, retry_path, &retry_res) ==
        ET_EVAL5_ERR_CONTAMINATED);
  CHECK(memcmp(&retry_res, poisoned, sizeof(retry_res)) == 0);
  CHECK(!file_exists(retry_path));
  check_no_temp_manifests(out_dir);

  /* 4b. Tokenizer identity mismatch leaves zero file and zero temp files. */
  {
    uint8_t bad_fp[FP_BYTES];
    memcpy(bad_fp, inputs.tokenizer_fp, FP_BYTES);
    bad_fp[FP_BYTES - 1u] = (bad_fp[FP_BYTES - 1u] == '4') ? '5' : '4';
    et_eval5_benchmark_request bad_id = clean_token_req;
    bad_id.eval.tokenizer.fingerprint = bad_fp;
    CHECK(run_and_publish(&bad_id, retry_path, &retry_res) ==
          ET_EVAL5_ERR_IDENTITY);
    CHECK(memcmp(&retry_res, poisoned, sizeof(retry_res)) == 0);
    CHECK(!file_exists(retry_path));
    check_no_temp_manifests(out_dir);
  }

  /* 4c. Non-finite live logit rejection leaves zero file and zero temp files. */
  {
    float bad_lm[CLEAN_LM_ROWS * VOCAB];
    memcpy(bad_lm, clean_lm_logits, sizeof(bad_lm));
    bad_lm[7u * VOCAB + 42u] = INFINITY;
    et_eval5_sequence bad_seq = clean_lm_seq;
    bad_seq.logits = bad_lm;
    et_eval5_benchmark_request bad_inf = clean_token_req;
    bad_inf.lm_sequence = &bad_seq;
    CHECK(run_and_publish(&bad_inf, retry_path, &retry_res) ==
          ET_EVAL5_ERR_NONFINITE);
    CHECK(memcmp(&retry_res, poisoned, sizeof(retry_res)) == 0);
    CHECK(!file_exists(retry_path));
    check_no_temp_manifests(out_dir);
  }

  /* 4d. Direct atomic write with malformed manifest leaves zero file & temp. */
  {
    et_eval5_manifest invalid_manifest = clean_token_res.manifest;
    invalid_manifest.context_length = 0u;
    CHECK(et_eval5_manifest_write_atomic(retry_path, &invalid_manifest) ==
          ET_EVAL5_ERR_FORMAT);
    CHECK(!file_exists(retry_path));
    check_no_temp_manifests(out_dir);
  }

  /* 4e. Clean retry publishes byte-identical manifest and verifies cleanly. */
  CHECK(run_and_publish(&clean_token_req, retry_path, &retry_res) ==
        ET_EVAL5_OK);
  verify_published_manifest(retry_path, &retry_res);
  CHECK(retry_res.canonical_size == clean_token_res.canonical_size &&
        memcmp(retry_res.canonical_bytes, clean_token_res.canonical_bytes,
               retry_res.canonical_size + 1u) == 0);
  check_no_temp_manifests(out_dir);

  /* 4f. Failed atomic overwrite preserves existing published manifest bytes. */
  {
    et_eval5_manifest invalid_manifest = clean_token_res.manifest;
    invalid_manifest.metric_mask = 0u;
    CHECK(et_eval5_manifest_write_atomic(retry_path, &invalid_manifest) ==
          ET_EVAL5_ERR_FORMAT);
    verify_published_manifest(retry_path, &retry_res);
    check_no_temp_manifests(out_dir);
  }

  /* Case 5: Comprehensive negative tests on identities, logits, shapes, tampering. */
  /* 5a. Mismatched corpus tokenizer identity & vocab. */
  {
    uint8_t bad_fp[FP_BYTES];
    memcpy(bad_fp, inputs.tokenizer_fp, FP_BYTES);
    bad_fp[FP_BYTES - 1u] = (bad_fp[FP_BYTES - 1u] == '4') ? '5' : '4';

    et_eval5_benchmark_request req = clean_token_req;
    req.train.tokenizer.fingerprint = bad_fp;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_IDENTITY);

    req = clean_token_req;
    req.eval.tokenizer.fingerprint = bad_fp;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_IDENTITY);

    req = clean_token_req;
    req.train.tokenizer.vocab_size = VOCAB + 1u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_IDENTITY);

    req = clean_token_req;
    req.eval.tokenizer.vocab_size = VOCAB - 1u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_IDENTITY);

    /* Malformed active tokenizer fingerprint (uppercase hex) -> ERR_FORMAT. */
    uint8_t upper_fp[FP_BYTES];
    memcpy(upper_fp, inputs.tokenizer_fp, FP_BYTES);
    upper_fp[32] = 'A';
    req = clean_token_req;
    req.tokenizer.fingerprint = upper_fp;
    req.train.tokenizer.fingerprint = upper_fp;
    req.eval.tokenizer.fingerprint = upper_fp;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_FORMAT);

    /* Active tokenizer vocab below T1 minimum (255) -> ERR_FORMAT. */
    req = clean_token_req;
    req.tokenizer.vocab_size = 255u;
    req.train.tokenizer.vocab_size = 255u;
    req.eval.tokenizer.vocab_size = 255u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_FORMAT);

    /* LM sequence vocab mismatch -> ERR_IDENTITY. */
    et_eval5_sequence bad_vocab_lm = clean_lm_seq;
    bad_vocab_lm.vocab_size = VOCAB - 1u;
    bad_vocab_lm.logit_count = CLEAN_LM_ROWS * (VOCAB - 1u);
    req = clean_token_req;
    req.lm_sequence = &bad_vocab_lm;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_IDENTITY);

    /* MC candidate vocab mismatch -> ERR_IDENTITY. */
    et_eval5_sequence bad_mc_choices[2] = {contrast_choices[0],
                                           contrast_choices[1]};
    bad_mc_choices[1].vocab_size = VOCAB - 1u;
    bad_mc_choices[1].logit_count = 2u * (VOCAB - 1u);
    et_eval5_choice_item bad_mc_items[1] = {{bad_mc_choices, 2u, 0u}};
    req = clean_token_req;
    req.mc_items = bad_mc_items;
    req.mc_item_count = 1u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_IDENTITY);
  }

  /* 5b. Non-finite live logits (NaN in LM, -Inf in MC). */
  {
    float nan_lm[CLEAN_LM_ROWS * VOCAB];
    memcpy(nan_lm, clean_lm_logits, sizeof(nan_lm));
    nan_lm[CLEAN_LM_ROWS * VOCAB - 1u] = NAN;
    et_eval5_sequence seq = clean_lm_seq;
    seq.logits = nan_lm;
    et_eval5_benchmark_request req = clean_token_req;
    req.lm_sequence = &seq;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_NONFINITE);

    float inf_mc[2u * VOCAB];
    memcpy(inf_mc, contrast_choices[1].logits, sizeof(inf_mc));
    inf_mc[VOCAB + 17u] = -INFINITY;
    et_eval5_sequence bad_choices[2] = {contrast_choices[0],
                                        contrast_choices[1]};
    bad_choices[1].logits = inf_mc;
    et_eval5_choice_item bad_items[1] = {{bad_choices, 2u, 1u}};
    req = clean_token_req;
    req.mc_items = bad_items;
    req.mc_item_count = 1u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_NONFINITE);
  }

  /* 5c. Malformed document & candidate shapes, bounds, and targets. */
  {
    /* Document with byte_count > 0 and NULL bytes -> ERR_ARGUMENT. */
    et_eval5_document bad_docs[1] = {inputs.splits[SPLIT_CLEAN].docs[0]};
    bad_docs[0].bytes = NULL;
    et_eval5_benchmark_request req = clean_token_req;
    req.eval.documents = bad_docs;
    req.eval.document_count = 1u;
    req.lm_sample_count = 1u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_ARGUMENT);

    /* Token-mode document with token_count > 0 and NULL tokens -> ERR_ARGUMENT. */
    bad_docs[0] = inputs.splits[SPLIT_CLEAN].docs[0];
    bad_docs[0].tokens = NULL;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_ARGUMENT);

    /* Out-of-vocab token in eval document -> ERR_TARGET. */
    uint32_t oov_tok[WINDOW] = {81u, 61u, VOCAB, 46u};
    bad_docs[0] = inputs.splits[SPLIT_CLEAN].docs[0];
    bad_docs[0].tokens = oov_tok;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_TARGET);

    /* Out-of-vocab token in train document -> ERR_TARGET. */
    et_eval5_document bad_train[1] = {inputs.splits[SPLIT_TRAIN].docs[0]};
    bad_train[0].tokens = oov_tok;
    req = clean_token_req;
    req.train.documents = bad_train;
    req.train.document_count = 1u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_TARGET);

    /* LM logit_count mismatch -> ERR_BOUNDS. */
    et_eval5_sequence bad_lm = clean_lm_seq;
    bad_lm.logit_count = CLEAN_LM_ROWS * VOCAB - 1u;
    req = clean_token_req;
    req.lm_sequence = &bad_lm;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_BOUNDS);

    /* LM out-of-range target ID -> ERR_TARGET. */
    uint32_t bad_targets[CLEAN_LM_ROWS];
    memcpy(bad_targets, clean_lm_targets, sizeof(bad_targets));
    bad_targets[CLEAN_LM_ROWS - 1u] = VOCAB;
    bad_lm = clean_lm_seq;
    bad_lm.target_ids = bad_targets;
    req = clean_token_req;
    req.lm_sequence = &bad_lm;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_TARGET);

    /* LM zero byte count -> ERR_ARGUMENT. */
    req = clean_token_req;
    req.lm_byte_count = 0u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_ARGUMENT);

    /* LM sample count exceeding eval document count -> ERR_BOUNDS. */
    req = clean_token_req;
    req.lm_sample_count = CLEAN_CASES + 1u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_BOUNDS);

    /* LM sample count exceeding max_samples -> ERR_BOUNDS. */
    req = clean_token_req;
    req.max_samples = 4u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_BOUNDS);

    /* MC zero choice_count -> ERR_ARGUMENT. */
    et_eval5_choice_item zero_choices[1] = {{contrast_choices, 0u, 0u}};
    req = clean_token_req;
    req.mc_items = zero_choices;
    req.mc_item_count = 1u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_ARGUMENT);

    /* MC out-of-range correct_index -> ERR_TARGET. */
    et_eval5_choice_item bad_correct[1] = {{contrast_choices, 2u, 2u}};
    req = clean_token_req;
    req.mc_items = bad_correct;
    req.mc_item_count = 1u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_TARGET);

    /* MC item count exceeding max_samples -> ERR_BOUNDS. */
    req = clean_token_req;
    req.max_samples = 2u;
    req.lm_sample_count = 2u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_BOUNDS);

    /* MC candidate logit_count mismatch -> ERR_BOUNDS. */
    et_eval5_sequence short_choice[2] = {contrast_choices[0],
                                         contrast_choices[1]};
    short_choice[0].logit_count = VOCAB - 1u;
    et_eval5_choice_item bad_extent[1] = {{short_choice, 2u, 0u}};
    req = clean_token_req;
    req.mc_items = bad_extent;
    req.mc_item_count = 1u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_BOUNDS);

    /* Disabled MC metric with non-NULL mc_items -> ERR_ARGUMENT. */
    req = clean_token_req;
    req.metric_mask = ET_EVAL5_METRIC_LM;
    req.mc_normalize_by_length = 0u;
    check_rejected_benchmark(&req, ET_EVAL5_ERR_ARGUMENT);
  }

  /* 5d. Tampered manifest checksum, fields, resealed invalid fields & O_NOFOLLOW. */
  check_tampered_manifests(out_dir, &clean_token_res);
  check_no_temp_manifests(out_dir);

  char ckpt_hex[65], manifest_hex[65];
  hex_encode(checkpoint_sha256, ckpt_hex);
  hex_encode(clean_token_res.manifest.manifest_sha256, manifest_hex);
  printf("EVAL5 live audit+manifest PASS: ckpt=%s manifest=%s "
         "clean_lm_nll=%.12f clean_mc_norm=%" PRIu64 "/%" PRIu64
         " clean_mc_raw=%" PRIu64 "/%" PRIu64
         " contam_docs=%" PRIu64 "/%" PRIu64 "\n",
         ckpt_hex, manifest_hex, clean_token_res.manifest.lm.total_nll,
         clean_token_res.manifest.mc.correct_count,
         clean_token_res.manifest.mc.total_count,
         clean_byte_res.manifest.mc.correct_count,
         clean_byte_res.manifest.mc.total_count,
         contam_admit_res.manifest.audit.contaminated_documents,
         contam_admit_res.manifest.audit.eval_documents);
  return EXIT_SUCCESS;
}
