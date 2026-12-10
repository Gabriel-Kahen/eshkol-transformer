/* Test-only closed bytevector adapters for observing the native C4 lease. */
#include "eshkol_transformer/g3c4_model_owner_internal.h"
#include "f32_parameter_internal.h"

#include <stdint.h>
#include <string.h>

static const size_t widths[] = {16, 16, 16, 16, 32, 32, 4, 4, 4, 4, 1024, 4, 4, 16};

static unsigned char *payload(void *bytevector, int64_t bytes) {
  int64_t length;
  if (!bytevector)
    return NULL;
  memcpy(&length, bytevector, sizeof(length));
  return length == bytes ? (unsigned char *)bytevector + sizeof(length) : NULL;
}

static void write_word(unsigned char *destination, uint32_t word) {
  for (size_t i = 0; i < 4; i++)
    destination[i] = (unsigned char)(word >> (8 * i));
}

int64_t et_cpu4_t4_fixture_seed(void *bytes) {
  unsigned char *out = payload(bytes, 4096);
  if (!out)
    return -1;
  for (size_t i = 0; i < 1024; i++) {
    float value = (float)((int)((i * 29 + 17) % 101) - 50) / 64.0f;
    uint32_t word;
    memcpy(&word, &value, sizeof(word));
    write_word(out + 4 * i, word);
  }
  return 0;
}

int64_t et_cpu4_t4_fixture_plane(void *lease, int64_t ordinal, int64_t gradient,
                                void *bytes, int64_t count) {
  if (ordinal < 0 || ordinal >= 14 || (gradient != 0 && gradient != 1) ||
      count != (int64_t)(4 * widths[ordinal]))
    return -1;
  unsigned char *out = payload(bytes, count);
  et_f32_parameter *parameter =
      et_g3c4_private_training_lease_parameter_v1(lease, ordinal);
  if (!out || !parameter)
    return -1;
  const et_f32_tensor *tensor = NULL;
  et_f32_tensor *snapshot = NULL;
  et_f32_tensor_error error;
  if (gradient) {
    if (et_f32_parameter_gradient_snapshot_v1(parameter, &snapshot, &error))
      return -1;
    tensor = snapshot;
  } else if (et_f32_parameter_value_tensor_v1(parameter, &tensor, &error)) {
    return -1;
  }
  uint32_t words[1024];
  int32_t status = et_f32_tensor_copy_bits_to_v1(tensor, words, widths[ordinal], &error);
  if (snapshot && et_f32_tensor_destroy_v1(&snapshot, &error))
    return -1;
  if (status)
    return -1;
  for (size_t i = 0; i < widths[ordinal]; i++)
    write_word(out + 4 * i, words[i]);
  return 0;
}

int64_t et_cpu4_t4_fixture_metadata(void *lease, int64_t ordinal, int64_t expected) {
  et_f32_parameter *parameter =
      et_g3c4_private_training_lease_parameter_v1(lease, ordinal);
  et_f32_gradient_metadata_v1 metadata = {.struct_size = sizeof(metadata)};
  et_f32_tensor_error error;
  if (!parameter || et_f32_parameter_gradient_metadata_v1(parameter, &metadata, &error))
    return -1;
  if (expected == 0)
    return metadata.state == ET_F32_GRADIENT_ABSENT && metadata.contribution_count == 0 &&
           metadata.normalization_weight_bits == 0 ? 0 : -1;
  return metadata.state == ET_F32_GRADIENT_PRESENT && metadata.contribution_count == 1 &&
         metadata.normalization_weight_bits == UINT32_C(0x40000000) ? 0 : -1;
}

#ifdef ET_CPU4_T4_HOST_TEST
/* Guile supplies only the binding token adapter. All native owners are real. */
static unsigned char identities[14];
void *et_cpu4_t4_fixture_host_lease(void) {
  void *owner = et_g3c4_private_model_owner_create_seeded_v1(1729);
  if (!owner)
    return NULL;
  for (int64_t i = 0; i < 14; i++)
    if (et_g3c4_private_model_owner_bind_v1(owner, i, &identities[i]))
      return NULL;
  for (int64_t i = 0; i < 14; i++)
    if (et_g3c4_private_model_owner_initialize_v1(owner, i))
      return NULL;
  if (et_g3c4_private_model_owner_prepare_seal_v1(owner) ||
      et_g3c4_private_model_owner_commit_seal_v1(owner))
    return NULL;
  return et_g3c4_private_training_lease_create_v1(owner);
}
#endif
