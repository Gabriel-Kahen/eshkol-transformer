/* Test-only observation of real O2 moments and prepare failpoints. */
#include "tr3_o2_step_clear_internal.h"
#include "eshkol_transformer/g3c4_model_owner_internal.h"

#include <stdint.h>
#include <string.h>

int64_t et_cpu4_o2_fixture_moment(void *optimizer, int64_t index, int64_t kind, void *header,
                                  int64_t byte_count) {
  if (!header || index < 0 || index >= 14 || kind < 0 || kind > 1 || byte_count <= 0 ||
      byte_count > 4096 || byte_count % 4)
    return -1;
  int64_t length;
  memcpy(&length, header, sizeof(length));
  if (length != byte_count)
    return -1;
  const et_f32_tensor *moment = et_o2_trainer_step_clear_test_moment_storage_v1(
      optimizer, (size_t)index, (uint32_t)kind);
  uint32_t words[1024];
  et_f32_tensor_error error;
  size_t count = (size_t)byte_count / sizeof(*words);
  if (!moment || et_f32_tensor_copy_bits_to_v1(moment, words, count, &error))
    return -1;
  unsigned char *out = (unsigned char *)header + sizeof(length);
  for (size_t i = 0; i < count; i++)
    for (size_t j = 0; j < sizeof(*words); j++)
      out[i * sizeof(*words) + j] = (unsigned char)(words[i] >> (8 * j));
  return 0;
}

int64_t et_cpu4_o2_fixture_fail_publication(int64_t enabled) {
  et_o2_trainer_step_clear_test_fail_publication_v1(enabled != 0);
  return 0;
}

int64_t et_cpu4_o2_fixture_plan_state(int64_t expected_live) {
  et_o2_trainer_step_clear_test_counts_v1 counts = {.struct_size = sizeof(counts)};
  et_o2_trainer_step_clear_test_counts_snapshot_v1(&counts);
  size_t live = expected_live == 0 ? 0 : 1;
  /* The CPU4 owner has 14 canonical entries, each with 3 staged tensors. */
  return counts.live_plans == live && counts.live_stages == live * 42 ? 0 : -1;
}

typedef struct storage_row {
  et_f32_parameter *parameter;
  const void *identity;
  const et_f32_tensor *weight;
  const et_f32_tensor *first;
  const et_f32_tensor *second;
} storage_row;

int64_t et_cpu4_o2_fixture_storage(void *lease, void *optimizer, int64_t check) {
  static storage_row original[14];
  for (size_t i = 0; i < 14; i++) {
    storage_row row = {
        .parameter = et_g3c4_private_training_lease_parameter_v1(lease, (int64_t)i),
        .identity = et_g3c4_private_training_lease_identity_v1(lease, (int64_t)i),
        .first = et_o2_trainer_step_clear_test_moment_storage_v1(optimizer, i, 0),
        .second = et_o2_trainer_step_clear_test_moment_storage_v1(optimizer, i, 1)};
    et_f32_tensor_error error;
    if (!row.parameter || !row.identity || !row.first || !row.second ||
        et_f32_parameter_value_tensor_v1(row.parameter, &row.weight, &error))
      return -1;
    if (check) {
      const storage_row *before = &original[i];
      if (row.parameter != before->parameter || row.identity != before->identity ||
          row.weight != before->weight || row.first != before->first ||
          row.second != before->second)
        return -1;
    } else {
      original[i] = row;
    }
  }
  return 0;
}
