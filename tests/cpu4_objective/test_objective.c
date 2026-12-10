#define ET_F32_TENSOR_TESTING 1
#define ET_G3C4_NATIVE_OWNER_PRIVATE 1
#define ET_G3C4_NATIVE_OWNER_TESTING 1
#define ET_G3R_CANDIDATE_RETIRE_PRIVATE 1
#define ET_CPU4_TRAINING_PRIVATE 1
#define ET_CPU4_OBJECTIVE_PRIVATE 1
#include "../../src/eshkol_transformer/m3_call_f32_integration.c"
#include "../../src/eshkol_transformer/g3c4_model_owner.c"
#include "../../src/eshkol_transformer/cpu4_training_transport.c"
#include "d2_native.h"
#include "reference.h"
#include <stdio.h>

extern void et_m3t_test_k1_fail_after(size_t);
extern void et_m3t_test_k1_allocator_reset(void);
static size_t checks;
#define CHECK(x)                                                                              \
  do {                                                                                        \
    ++checks;                                                                                 \
    if (!(x)) {                                                                               \
      fprintf(stderr, "FAIL line %d: %s (domain %lld category %lld code %lld)\n", __LINE__,   \
              #x, (long long)c4t_domain, (long long)c4t_category, (long long)c4t_code);       \
      exit(1);                                                                                \
    }                                                                                         \
  } while (0)
#define OK(x) CHECK((x) == 0)
#define REJECT(x, domain, category, code)                                                     \
  do {                                                                                        \
    CHECK((x) != 0);                                                                          \
    CHECK(c4t_domain == (domain) && c4t_category == (category) && c4t_code == (code));        \
  } while (0)

typedef struct index_bytes {
  int64_t length;
  unsigned char data[32];
} index_bytes;
typedef struct mask_bytes {
  int64_t length;
  unsigned char data[4];
} mask_bytes;
typedef struct observation_bytes {
  int64_t length;
  unsigned char data[12];
} observation_bytes;
typedef struct logit_bytes {
  int64_t length;
  unsigned char data[4096];
} logit_bytes;

static unsigned char identities[2][14];
static size_t words(size_t i) {
  return cpu4_ref_parameter_offsets[i + 1] - cpu4_ref_parameter_offsets[i];
}
static et_g3c4_model_owner_internal *model(size_t ordinal) {
  et_g3c4_model_owner_internal *owner = et_g3c4_private_model_owner_create_seeded_v1(1729);
  CHECK(owner);
  for (int64_t i = 0; i < 14; i++)
    OK(et_g3c4_private_model_owner_bind_v1(owner, i, &identities[ordinal][i]));
  for (int64_t i = 0; i < 14; i++)
    OK(et_g3c4_private_model_owner_initialize_v1(owner, i));
  OK(et_g3c4_private_model_owner_prepare_seal_v1(owner));
  OK(et_g3c4_private_model_owner_commit_seal_v1(owner));
  for (size_t i = 0; i < 14; i++) {
    et_f32_tensor_error error;
    OK(et_f32_tensor_copy_bits_from_v1(owner->parameters[i]->value,
                                       cpu4_ref_parameter_bits + cpu4_ref_parameter_offsets[i],
                                       words(i), &error));
  }
  return owner;
}

static void authentic_d2_copy(void *lease) {
  unsigned char dataset = 0;
  index_bytes inputs = {32, {3, [8] = 197, [16] = 3, [24] = 41}};
  index_bytes targets = {32, {197, [8] = 3, [16] = 41, [24] = 7}};
  index_bytes padding = {32, {0}};
  mask_bytes expected = {4, {1, 0, 1, 1}};
  index_bytes copied = {.length = 32};
  mask_bytes mask = {.length = 4};
  OK(et_d2_dataset_open_v1(&dataset, 0));
  int64_t generation = et_d2_batch_create_v1(&dataset, 1, 4, 68);
  CHECK(generation > 0);
  OK(et_d2_batch_write_pair_i64le_source_span_v1(&dataset, generation, 0, &inputs, 32, 0,
                                                 &targets, 32, 0, 1));
  OK(et_d2_batch_write_pair_i64le_source_span_v1(&dataset, generation, 2, &inputs, 32, 16,
                                                 &targets, 32, 16, 2));
  OK(et_d2_batch_seal_v1(&dataset, generation));
  int64_t borrow = et_d2_batch_borrow_begin_v1(&dataset, generation);
  CHECK(borrow > 0);
  const et_kernel_tensor_view_v1 *i =
      et_d2_batch_borrow_inputs_v1(&dataset, generation, borrow);
  const et_kernel_tensor_view_v1 *t =
      et_d2_batch_borrow_targets_v1(&dataset, generation, borrow);
  const et_kernel_tensor_view_v1 *m =
      et_d2_batch_borrow_loss_mask_v1(&dataset, generation, borrow);
  CHECK(i && t && m);
  OK(et_cpu4_private_batch_copy_v1(lease, i, &copied, 0));
  memcpy(inputs.data + 8, padding.data, 8);
  CHECK(!memcmp(copied.data, inputs.data, 32));
  OK(et_cpu4_private_batch_copy_v1(lease, t, &copied, 1));
  memcpy(targets.data + 8, padding.data, 8);
  CHECK(!memcmp(copied.data, targets.data, 32));
  OK(et_cpu4_private_batch_copy_v1(lease, m, &mask, 2));
  CHECK(!memcmp(mask.data, expected.data, 4));

  /* The caller still owns the D2 borrow. Aliases cannot read a header from it. */
  REJECT(et_cpu4_private_batch_copy_v1(lease, t, (void *)t, 1), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_IDENTITY);
  REJECT(et_cpu4_private_batch_copy_v1(lease, t, t->data, 1), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_IDENTITY);
  OK(et_cpu4_private_batch_copy_v1(lease, t, &copied, 1));
  CHECK(!memcmp(copied.data, targets.data, 32));
  CHECK(et_d2_batch_release_preflight_v1(&dataset, generation) ==
        ET_D2_NATIVE_STATUS_INVALID_STATE);
  OK(et_d2_batch_borrow_end_v1(&dataset, generation, borrow));
  CHECK(et_d2_batch_borrow_targets_v1(&dataset, generation, borrow) == NULL);
  OK(et_d2_batch_release_v1(&dataset, generation));
  OK(et_d2_dataset_close_v1(&dataset));
}

static void malformed_batch(void *lease, et_g3c4_model_owner_internal *owner,
                            void *transport) {
  int64_t raw[] = {255, 0, 1, 3};
  index_bytes output = {32, {123, [24] = 200}};
  const index_bytes before = output;
  const uint64_t wrong_shape[] = {4, 1};
  et_kernel_tensor_view_v1 view = c4t_view(raw, sizeof(raw), "i64", 2, c4t_ids_shape);
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 3), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_SELECTOR);
  view.shape = wrong_shape;
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 1), 0, ET_M3T_SHAPE_MISMATCH,
         ET_M3T_CODE_SHAPE);
  view.shape = (const uint64_t *)(UINTPTR_MAX - 7);
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 1), 0, ET_M3T_SHAPE_MISMATCH,
         ET_M3T_CODE_SHAPE);
  view.shape = c4t_ids_shape;
  _Alignas(et_kernel_tensor_view_v1) unsigned char unaligned_view[sizeof(view) + 1];
  memcpy(unaligned_view + 1, &view, sizeof(view));
  REJECT(et_cpu4_private_batch_copy_v1(
             lease, (const et_kernel_tensor_view_v1 *)(const void *)(unaligned_view + 1),
             &output, 1),
         0, ET_M3T_SHAPE_MISMATCH, ET_M3T_CODE_SHAPE);
  view.dtype = "f32";
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 1), 1,
         ET_KERNEL_ERROR_DTYPE_MISMATCH, ET_KERNEL_CODE_INVALID_BUFFER);
  view.dtype = "i64";
  view.device = "cuda";
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 1), 1,
         ET_KERNEL_ERROR_DEVICE_MISMATCH, ET_KERNEL_CODE_INVALID_BUFFER);
  view.device = "cpu";
  view.offset_bytes = 8;
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 1), 1,
         ET_KERNEL_ERROR_NONCONTIGUOUS, ET_KERNEL_CODE_INVALID_BUFFER);
  view.offset_bytes = 0;
  raw[3] = -1;
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 1), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_SHAPE);
  raw[3] = 256;
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 0), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_SHAPE);
  raw[3] = 3;
  CHECK(!memcmp(output.data, before.data, 32) && output.length == before.length);

  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, lease, 1), 4, ET_G3C4_INVALID_ARGUMENT,
         ET_G3C4_CODE_ALIAS);
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, transport, 1), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_IDENTITY);
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, owner->parameters[10]->value->data, 1), 0,
         ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);
  view.shape = (uint64_t *)(void *)output.data;
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 1), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_IDENTITY);
  view.shape = c4t_ids_shape;
  memcpy(output.data + 1, "i64", sizeof("i64"));
  view.dtype = (const char *)output.data + 1;
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 1), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_IDENTITY);
  view.dtype = "i64";
  output.length = 31;
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &output, 1), 0, ET_M3T_SHAPE_MISMATCH,
         ET_M3T_CODE_SHAPE);

  unsigned char malformed_mask[] = {1, 0, 1, 2};
  mask_bytes mask = {4, {245, 246, 247, 248}};
  const mask_bytes mask_before = mask;
  view = c4t_view(malformed_mask, sizeof(malformed_mask), "bool", 2, c4t_ids_shape);
  REJECT(et_cpu4_private_batch_copy_v1(lease, &view, &mask, 2), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_SHAPE);
  CHECK(!memcmp(mask.data, mask_before.data, 4));
  memset(malformed_mask, 0, 4);
  OK(et_cpu4_private_batch_copy_v1(lease, &view, &mask, 2));
  CHECK(!memcmp(mask.data, malformed_mask, 4));
}

static double max_seed_error, max_gradient_error, max_observation_error;
static void near(double actual, double expected, double *max_error) {
  double error = fabs(actual - expected);
  if (error > *max_error)
    *max_error = error;
  CHECK(isfinite(actual) && isfinite(expected) && error <= 3e-4 + 5e-4 * fabs(expected));
}

static float float_word(const unsigned char *bytes) {
  uint32_t bits = (uint32_t)bytes[0] | (uint32_t)bytes[1] << 8 | (uint32_t)bytes[2] << 16 |
                  (uint32_t)bytes[3] << 24;
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

static void check_canonical(et_g3c4_model_owner_internal *owner, void *lease,
                            int contributed) {
  for (size_t i = 0; i < 14; i++) {
    et_f32_tensor_error error;
    et_f32_gradient_metadata_v1 meta = {.struct_size = sizeof(meta)};
    uint32_t bits[1024];
    CHECK(et_g3c4_private_training_lease_parameter_v1(lease, (int64_t)i) ==
          owner->parameters[i]);
    CHECK(et_g3c4_private_training_lease_identity_v1(lease, (int64_t)i) == &identities[0][i]);
    OK(et_f32_tensor_copy_bits_to_v1(owner->parameters[i]->value, bits, words(i), &error));
    const size_t off = cpu4_ref_parameter_offsets[i];
    CHECK(!memcmp(bits, cpu4_ref_parameter_bits + off, sizeof(*bits) * words(i)));
    OK(et_f32_parameter_gradient_metadata_v1(owner->parameters[i], &meta, &error));
    CHECK(meta.state == (contributed ? ET_F32_GRADIENT_PRESENT : ET_F32_GRADIENT_ABSENT));
    CHECK(meta.contribution_count == (uint64_t)contributed &&
          meta.normalization_weight_bits == (contributed ? UINT32_C(0x40400000) : 0));
    OK(et_f32_tensor_copy_bits_to_v1(owner->parameters[i]->gradient, bits, words(i), &error));
    for (size_t j = 0; j < words(i); j++) {
      if (contributed) {
        float value;
        memcpy(&value, &bits[j], sizeof(value));
        near(value, cpu4_ref_gradients[off + j], &max_gradient_error);
      } else {
        CHECK(bits[j] == 0);
      }
    }
  }
}

static void unchanged(void *seed, const logit_bytes *before,
                      const observation_bytes *observation,
                      const observation_bytes *observation_before) {
  logit_bytes after = {.length = 4096};
  OK(et_cpu4_private_logits_copy_to_v1(seed, &after, 4096));
  CHECK(!memcmp(after.data, before->data, 4096));
  CHECK(observation->length == observation_before->length &&
        !memcmp(observation->data, observation_before->data, 12));
}

static const int forward[21][2] = {{0, 0}, {0, 1}, {4, 0}, {2, 0}, {1, 0}, {1, 1}, {1, 2},
                                   {5, 0}, {5, 1}, {5, 2}, {7, 0}, {6, 0}, {1, 3}, {4, 1},
                                   {2, 1}, {1, 4}, {3, 0}, {1, 5}, {4, 2}, {2, 2}, {1, 6}};
static const int reverse[25][2] = {{1, 6}, {2, 2}, {4, 2}, {1, 5}, {3, 0}, {1, 4}, {2, 1},
                                   {8, 2}, {4, 1}, {1, 3}, {6, 0}, {7, 0}, {5, 0}, {5, 1},
                                   {5, 2}, {1, 0}, {1, 1}, {1, 2}, {8, 0}, {2, 0}, {8, 1},
                                   {4, 0}, {0, 0}, {0, 1}, {8, 3}};

int main(void) {
  et_g3c4_model_owner_internal *owner = model(0), *other = model(1);
  void *lease = et_g3c4_private_training_lease_create_v1(owner);
  void *mixed = et_g3c4_private_training_lease_create_v1(other);
  CHECK(lease && mixed);
  et_f32_test_live_counts_v1 baseline = {.struct_size = sizeof(baseline)};
  et_f32_test_live_counts_snapshot_v1(&baseline);
  authentic_d2_copy(lease);
  CHECK(!((et_g3c4_training_lease_internal *)lease)->children);
  OK(et_g3c4_private_training_lease_enter_v1(lease, CPU4_LEASE_READ));
  OK(et_g3c4_private_training_lease_enter_v1(mixed, CPU4_LEASE_READ));
  void *input = et_cpu4_private_input_create_v1(lease, 3, 197, 3, 41);
  CHECK(input);
  void *workspace = et_cpu4_private_workspace_create_v1(lease, input, 1);
  c4t_logits *logits = et_cpu4_private_logits_create_v1(lease);
  c4t_logits *seed = et_cpu4_private_logits_create_v1(lease);
  void *mixed_seed = et_cpu4_private_logits_create_v1(mixed);
  CHECK(workspace && logits && seed && mixed_seed);
  malformed_batch(lease, owner, workspace);

  for (size_t i = 0; i < 21; i++)
    OK(et_cpu4_private_workspace_role_v1(workspace, forward[i][0], forward[i][1], 0));
  OK(et_cpu4_private_workspace_copy_logits_v1(workspace, logits));
  index_bytes targets = {32, {197, [8] = 3, [16] = 41, [24] = 7}};
  const index_bytes pristine_targets = targets;
  mask_bytes mask = {4, {1, 0, 1, 1}};
  const mask_bytes pristine_mask = mask;
  observation_bytes observation = {12, {231, 184, 143, [11] = 196}};
  const observation_bytes observation_before = observation;
  logit_bytes initial_seed = {.length = 4096}, initial_logits = {.length = 4096};
  for (size_t i = 0; i < 1024; i++)
    initial_seed.data[4 * i + 3] = 63;
  OK(et_cpu4_private_logits_copy_from_v1(seed, &initial_seed, 4096));
  OK(et_cpu4_private_logits_copy_to_v1(logits, &initial_logits, 4096));

#define OBJECTIVE(destination, out)                                                           \
  et_cpu4_private_objective_prepare_v1(logits, (destination), &targets, &mask, (out))
#define UNCHANGED() unchanged(seed, &initial_seed, &observation, &observation_before)
  REJECT(OBJECTIVE(mixed_seed, &observation), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_IDENTITY);
  UNCHANGED();
  REJECT(OBJECTIVE(logits, &observation), 0, ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);
  UNCHANGED();
  /* Reject even index bits in a masked-out slot. */
  targets.data[15] = 128;
  REJECT(OBJECTIVE(seed, &observation), 0, ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_SHAPE);
  targets = pristine_targets;
  UNCHANGED();
  mask.data[3] = 2;
  REJECT(OBJECTIVE(seed, &observation), 0, ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_SHAPE);
  memset(mask.data, 0, sizeof(mask.data));
  REJECT(OBJECTIVE(seed, &observation), 0, ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_SHAPE);
  mask = pristine_mask;
  UNCHANGED();
  REJECT(OBJECTIVE(seed, lease), 4, ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  REJECT(OBJECTIVE(seed, workspace), 0, ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);
  REJECT(OBJECTIVE(seed, seed->tensor->data), 0, ET_M3T_INVALID_ARGUMENT,
         ET_M3T_CODE_IDENTITY);
  unsigned char shared[64] = {0};
  memcpy(shared, &targets, sizeof(targets));
  unsigned char shared_before[sizeof(shared)];
  memcpy(shared_before, shared, sizeof(shared));
  REJECT(et_cpu4_private_objective_prepare_v1(logits, seed, shared, &mask, shared + 31), 0,
         ET_M3T_INVALID_ARGUMENT, ET_M3T_CODE_IDENTITY);
  CHECK(!memcmp(shared_before, shared, sizeof(shared)));
  observation.length = 8;
  REJECT(OBJECTIVE(seed, &observation), 0, ET_M3T_SHAPE_MISMATCH, ET_M3T_CODE_SHAPE);
  observation.length = 12;
  UNCHANGED();
  for (size_t cut = 0; cut < 2; cut++) {
    et_m3t_test_k1_fail_after(cut);
    REJECT(OBJECTIVE(seed, &observation), 1, ET_KERNEL_ERROR_INTERNAL,
           ET_KERNEL_CODE_ALLOCATION_FAILED);
    et_m3t_test_k1_allocator_reset();
    CHECK(!logits->tensor->active_borrow);
    UNCHANGED();
  }
  et_f32_tensor_error error;
  et_f32_scoped_guard_internal guard = {0};
  OK(et_f32_tensor_scoped_begin_internal(logits->tensor, &guard, &error));
  REJECT(OBJECTIVE(seed, &observation), 3, ET_F32_TENSOR_ERROR_INVALID_STATE,
         ET_F32_TENSOR_CODE_ACTIVE_BORROW);
  CHECK(logits->tensor->active_borrow != NULL);
  OK(et_f32_tensor_scoped_end_internal(&guard));
  UNCHANGED();

  if (ET_CPU4_OBJECTIVE_EXPECT_T4) {
    OK(et_f32_tensor_scoped_begin_internal(seed->tensor, &guard, &error));
    REJECT(OBJECTIVE(seed, &observation), 3, ET_F32_TENSOR_ERROR_INVALID_STATE,
           ET_F32_TENSOR_CODE_ACTIVE_BORROW);
    CHECK(!logits->tensor->active_borrow && seed->tensor->active_borrow);
    OK(et_f32_tensor_scoped_end_internal(&guard));
    UNCHANGED();
    /* Bytevector headers need not share the native i64 operand alignment. */
    _Alignas(int64_t) unsigned char unaligned_target[sizeof(targets) + 1];
    memcpy(unaligned_target + 1, &targets, sizeof(targets));
    OK(et_cpu4_private_objective_prepare_v1(logits, seed, unaligned_target + 1, &mask,
                                            &observation));
    CHECK(!memcmp(unaligned_target + 1, &targets, sizeof(targets)));
    for (size_t i = 0; i < 3; i++)
      near(float_word(observation.data + 4 * i), cpu4_objective_observation[i],
           &max_observation_error);
    CHECK(float_word(observation.data + 4) == 3.0f);
    check_canonical(owner, lease, 0);

    logit_bytes objective = {.length = 4096};
    OK(et_cpu4_private_logits_copy_to_v1(seed, &objective, 4096));
    for (size_t i = 0; i < 1024; i++) {
      uint32_t bits = cpu4_ref_upstream_bits[i];
      float expected;
      memcpy(&expected, &bits, sizeof(expected));
      near(float_word(objective.data + 4 * i), expected, &max_seed_error);
      if (i >= 256 && i < 512)
        CHECK(float_word(objective.data + 4 * i) == 0.0f);
    }
    OK(et_cpu4_private_workspace_vjp_begin_v1(workspace, seed));
    for (size_t i = 0; i < 25; i++)
      OK(et_cpu4_private_workspace_role_v1(workspace, reverse[i][0], reverse[i][1], 1));
    OK(et_cpu4_private_workspace_contribute_v1(workspace, 1, UINT32_C(0x40400000), 0));
    check_canonical(owner, lease, 1);
  } else {
    REJECT(OBJECTIVE(seed, &observation), 1, ET_KERNEL_ERROR_UNSUPPORTED,
           ET_KERNEL_CODE_CAPABILITY_NOT_VERIFIED);
    UNCHANGED();
    check_canonical(owner, lease, 0);
  }
  CHECK(!logits->tensor->active_borrow && !seed->tensor->active_borrow);
  logit_bytes after_logits = {.length = 4096};
  OK(et_cpu4_private_logits_copy_to_v1(logits, &after_logits, 4096));
  CHECK(!memcmp(initial_logits.data, after_logits.data, 4096));
  CHECK(!memcmp(targets.data, pristine_targets.data, 32) &&
        !memcmp(mask.data, pristine_mask.data, 4));
  OK(et_cpu4_private_logits_release_v1(seed));
  REJECT(OBJECTIVE(seed, &observation), 0, ET_M3T_INVALID_STATE, ET_M3T_CODE_LIFECYCLE);
  OK(et_cpu4_private_workspace_release_v1(workspace));
  OK(et_cpu4_private_input_release_v1(input));
  OK(et_cpu4_private_logits_release_v1(logits));
  OK(et_cpu4_private_logits_release_v1(mixed_seed));
  OK(et_g3c4_private_training_lease_leave_v1(lease));
  OK(et_g3c4_private_training_lease_leave_v1(mixed));
  OK(et_g3c4_private_training_lease_prepare_release_v1(lease));
  OK(et_g3c4_private_training_lease_commit_release_v1(lease));
  OK(et_g3c4_private_training_lease_prepare_release_v1(mixed));
  OK(et_g3c4_private_training_lease_commit_release_v1(mixed));
  et_kernel_tensor_view_v1 expired_view = c4t_view(mask.data, 4, "bool", 2, c4t_ids_shape);
  mask_bytes detached = {4, {189}};
  REJECT(et_cpu4_private_batch_copy_v1(lease, &expired_view, &detached, 2), 4,
         ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  CHECK(detached.data[0] == 189);
  et_f32_test_live_counts_v1 final = {.struct_size = sizeof(final)};
  et_f32_test_live_counts_snapshot_v1(&final);
  CHECK(!memcmp(&baseline, &final, sizeof(final)));
  printf("CPU4-OBJECTIVE-PASS t4=%s checks=%zu mask-active=%d seed-words=%d gradient-words=%d "
         "max-observation-error=%.9g max-seed-error=%.9g max-gradient-error=%.9g\n",
         ET_CPU4_OBJECTIVE_EXPECT_T4 ? "present" : "unsupported", checks,
         ET_CPU4_OBJECTIVE_EXPECT_T4 ? 3 : 0, ET_CPU4_OBJECTIVE_EXPECT_T4 ? 1024 : 0,
         ET_CPU4_OBJECTIVE_EXPECT_T4 ? 1192 : 0, max_observation_error, max_seed_error,
         max_gradient_error);
  return 0;
}
