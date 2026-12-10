#ifndef ET_G3C4_NATIVE_OWNER_PRIVATE
#define ET_G3C4_NATIVE_OWNER_PRIVATE 1
#endif

#include "g3c4_model_owner_internal.h"
#include "m3t_f32_scoped.h"
#include "eshkol_transformer/i64_tensor.h"
#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_PRIVATE
#include "../../native/i64_t1_pair_private.h"
#endif
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
#include "m3_model.h"
#endif
#include "eshkol_transformer/n3k_primitives_abi.h"
#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
#include "../../native/t1_i64_shell.h"
#endif
#if defined(ET_G3C4_T1_I1_EXACT_PAIR_PRIVATE) && \
    !defined(ET_G3C4_PROMPT_T1_BORROW_PRIVATE)
#error "C4 T1/I1 exact pair requires the private T1 prompt path"
#endif

#if defined(ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE) && \
    (!defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE) || \
     !defined(ET_G3C4_P2_G2_CARRIER_BRIDGE_PRIVATE))
#error "C4 P2/G2 second frame requires the authenticated prefix and carrier bridge"
#endif

#if defined(ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE) && \
    (!defined(ET_G3C4_P2_G2_TERMINAL_PRIVATE) || \
     !defined(ET_G3C4_OUTPUT_RESERVATION_PRIVATE) || \
     !defined(ET_G3C4_PROMPT_T1_BORROW_PRIVATE) || \
     !defined(ET_I64_TENSOR_STORAGE_QUERY_PRIVATE))
#error "C4 P2/G2 logical IDs clone requires terminal output and private I1 ownership"
#endif

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  ET_G3C4_OWNER_OPEN = 0,
  ET_G3C4_OWNER_PREPARED = 1,
  ET_G3C4_OWNER_SEALED = 2,
  ET_G3C4_OWNER_ABORTED = 3
};

#define ET_G3C4_OWNER_MAGIC UINT64_C(0x473343344f574e31)

typedef struct et_g3c4_model_owner_internal {
  uint64_t magic;
  struct et_g3c4_model_owner_internal *registry_next;
  int state;
  size_t initialized;
  int successor_ready;
  int64_t original[4];
  int64_t successor[4];
  et_f32_parameter *parameters[14];
  const void *handles[14];
  void *active;
#ifdef ET_CPU4_TRAINING_PRIVATE
  et_g3c4_training_lease_internal *training_lease;
  size_t live_contexts;
#endif
} et_g3c4_model_owner_internal;

static _Thread_local et_g3c4_error_state_internal et_g3c4_error_state;
static et_g3c4_model_owner_internal *et_g3c4_owner_registry;
static et_g3c4_model_owner_internal *staged_c4_owner;
static et_kernel_runtime *et_g3c4_initializer_runtime;

static const uint64_t et_g3c4_parameter_shapes[14][2] = {
  {4,4}, {4,4}, {4,4}, {4,4}, {4,8}, {8,4}, {4,0},
  {4,0}, {4,0}, {4,0}, {256,4}, {4,0}, {4,0}, {4,4}
};

#ifdef ET_G3C4_NATIVE_OWNER_TESTING
static size_t et_g3c4_allocation_limit = SIZE_MAX;
static size_t et_g3c4_successful_allocations;
#endif

static int et_g3c4_valid_error_triple(
    int64_t domain, int64_t category, int64_t code) {
  int64_t max_category;
  int64_t max_code;
  switch (domain) {
    case ET_G3C4_DOMAIN_C4:
      max_category = ET_G3C4_DETERMINISM_UNAVAILABLE;
      max_code = ET_G3C4_CODE_READINESS;
      break;
    case ET_G3C4_DOMAIN_K1:
      max_category = ET_KERNEL_ERROR_INTERNAL;
      max_code = ET_KERNEL_CODE_PROVIDER_REJECTED;
      break;
    case ET_G3C4_DOMAIN_I1:
      max_category = ET_I64_TENSOR_ERROR_INTERNAL;
      max_code = ET_I64_TENSOR_CODE_PROVIDER_REJECTED;
      break;
    case ET_G3C4_DOMAIN_I2:
      max_category = ET_F32_TENSOR_ERROR_INTERNAL;
      max_code = ET_F32_TENSOR_CODE_FLOAT_ENVIRONMENT;
      break;
    default:
      return 0;
  }
  if (category < 0 || category > max_category || code < 0 || code > max_code)
    return 0;
  return (category == 0) == (code == 0);
}

void et_g3c4_error_reset_internal(void) {
  memset(&et_g3c4_error_state, 0, sizeof(et_g3c4_error_state));
}

void et_g3c4_error_set_internal(
    int64_t domain, int64_t category, int64_t code) {
  if (!et_g3c4_valid_error_triple(domain, category, code)) {
    et_g3c4_error_state = (et_g3c4_error_state_internal){
      ET_G3C4_DOMAIN_C4, ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT};
    return;
  }
  et_g3c4_error_state =
      (et_g3c4_error_state_internal){domain, category, code};
}

et_g3c4_error_state_internal et_g3c4_error_snapshot_internal(void) {
  return et_g3c4_error_state;
}

void et_g3c4_error_restore_internal(et_g3c4_error_state_internal snapshot) {
  et_g3c4_error_set_internal(snapshot.domain, snapshot.category, snapshot.code);
}

int64_t et_g3c4_private_last_error_domain_v1(void) {
  return et_g3c4_error_state.domain;
}

int64_t et_g3c4_private_last_error_category_v1(void) {
  return et_g3c4_error_state.category;
}

int64_t et_g3c4_private_last_error_code_v1(void) {
  return et_g3c4_error_state.code;
}

static int64_t et_g3c4_fail(int64_t category, int64_t code) {
  et_g3c4_error_set_internal(ET_G3C4_DOMAIN_C4, category, code);
  return category;
}

static int32_t et_g3c4_capture_f32(
    int32_t status, const et_f32_tensor_error *error) {
  if (status != 0) {
    if (error == NULL) {
      et_g3c4_error_set_internal(-1, -1, -1);
    } else {
      et_g3c4_error_set_internal(
          ET_G3C4_DOMAIN_I2, error->category, error->code);
    }
  }
  return status;
}

#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
static int32_t et_g3c4_capture_i64(
    int32_t status, const et_i64_tensor_error *error) {
  if (status != 0) {
    if (error == NULL) {
      et_g3c4_error_set_internal(-1, -1, -1);
    } else {
      et_g3c4_error_set_internal(
          ET_G3C4_DOMAIN_I1, error->category, error->code);
    }
  }
  return status;
}
#endif

static int32_t et_g3c4_capture_kernel(
    int32_t status, const et_kernel_error *error) {
  if (status != 0) {
    if (error == NULL) {
      et_g3c4_error_set_internal(-1, -1, -1);
    } else {
      et_g3c4_error_set_internal(
          ET_G3C4_DOMAIN_K1, error->category, error->code);
    }
  }
  return status;
}

static void *et_g3c4_allocate(size_t size) {
#ifdef ET_G3C4_NATIVE_OWNER_TESTING
  if (et_g3c4_successful_allocations >= et_g3c4_allocation_limit) return NULL;
#endif
  void *allocation = calloc(1u, size);
#ifdef ET_G3C4_NATIVE_OWNER_TESTING
  if (allocation != NULL) et_g3c4_successful_allocations++;
#endif
  return allocation;
}

static size_t et_g3c4_parameter_rank(size_t index) {
  return et_g3c4_parameter_shapes[index][1] == 0u ? 1u : 2u;
}

static size_t et_g3c4_parameter_elements(size_t index) {
  return (size_t)et_g3c4_parameter_shapes[index][0] *
         (et_g3c4_parameter_rank(index) == 1u
              ? 1u : (size_t)et_g3c4_parameter_shapes[index][1]);
}

static et_g3c4_model_owner_internal *et_g3c4_admit_owner(
    const void *candidate, int allow_aborted) {
  et_g3c4_model_owner_internal *owner;
  for (owner = et_g3c4_owner_registry;
       owner != NULL && (const void *)owner != candidate;
       owner = owner->registry_next) {}
  if (owner == NULL || owner->magic != ET_G3C4_OWNER_MAGIC) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (owner->state == ET_G3C4_OWNER_ABORTED && !allow_aborted) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  return owner;
}

static const et_kernel_provider_v1 *et_g3c4_resolve_provider(
    void *context, const char *symbol) {
  return symbol != NULL && strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0
             ? (const et_kernel_provider_v1 *)context : NULL;
}

static int et_g3c4_require_initializer_row(
    et_kernel_runtime *runtime, size_t index) {
  et_kernel_request_v1 request = {
    sizeof(request), "n3k.matrix-init.uniform", "f32", "cpu", 2u,
    et_g3c4_parameter_shapes[index], 1u, {0}};
  const et_kernel_capability_v1 *entry = NULL;
  et_kernel_error error;
  return et_g3c4_capture_kernel(
      et_kernel_runtime_capability_require(
          runtime, "n3k.matrix-init", &request,
          &entry, &error), &error);
}

static int et_g3c4_discover_initializer(
    et_kernel_runtime **runtime_output, int *staged_output) {
  et_kernel_runtime *runtime = et_g3c4_initializer_runtime;
  int staged = 0;
  if (runtime == NULL) {
    et_kernel_error error;
    const et_kernel_provider_v1 *provider = et_n3k_kernel_provider_v1();
    if (et_g3c4_capture_kernel(
            et_kernel_runtime_discover(et_g3c4_resolve_provider,
                                       (void *)provider, &runtime, &error),
            &error))
      return (int)et_g3c4_error_state.category;
    staged = 1;
  }
  for (size_t index = 0u; index < 14u; index++) {
    if (et_g3c4_parameter_rank(index) == 2u &&
        et_g3c4_require_initializer_row(runtime, index)) {
      if (staged) et_kernel_runtime_destroy(runtime);
      return (int)et_g3c4_error_state.category;
    }
  }
  *runtime_output = runtime;
  *staged_output = staged;
  return 0;
}

static et_kernel_tensor_view_v1 et_g3c4_view(
    void *data, size_t bytes, const char *dtype,
    size_t rank, const uint64_t *shape) {
  return (et_kernel_tensor_view_v1){
    sizeof(et_kernel_tensor_view_v1), data, bytes, dtype, "cpu",
    ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR, 0u, rank, shape};
}

static int et_g3c4_dispatch_initializer(
    et_g3c4_model_owner_internal *owner, size_t index,
    et_kernel_tensor_view_v1 output) {
  static const uint64_t state_shape[1] = {4u};
  int64_t next[4] = {0, 0, 0, 0};
  et_kernel_tensor_view_v1 inputs[1] = {
    et_g3c4_view(owner->successor, sizeof(owner->successor),
                 "i64", 1u, state_shape)};
  et_kernel_tensor_view_v1 outputs[2] = {
    output,
    et_g3c4_view(next, sizeof(next), "i64", 1u, state_shape)};
  et_kernel_request_v1 request = {
    sizeof(request), "n3k.matrix-init.uniform", "f32", "cpu", 2u,
    et_g3c4_parameter_shapes[index], 1u, {0}};
  et_kernel_call_v1 call = {
    sizeof(call), "n3k.matrix-init", &request,
    1u, sizeof(inputs[0]), sizeof(inputs), inputs,
    2u, sizeof(outputs[0]), sizeof(outputs), outputs};
  et_kernel_error error;
  int32_t status = et_kernel_runtime_dispatch(
      et_g3c4_initializer_runtime, &call, &error);
  if (et_g3c4_capture_kernel(status, &error)) return (int)status;
  memcpy(owner->successor, next, sizeof(next));
  return 0;
}

static et_f32_tensor *et_g3c4_parameter_value(
    et_g3c4_model_owner_internal *owner, size_t index) {
  const et_f32_tensor *value = NULL;
  et_f32_tensor_error error;
  if (et_g3c4_capture_f32(
          et_f32_parameter_value_tensor_v1(
              owner->parameters[index], &value, &error), &error))
    return NULL;
  return (et_f32_tensor *)value;
}

static int et_g3c4_parameter_shape_valid(
    et_g3c4_model_owner_internal *owner, size_t index) {
  et_f32_tensor *value = et_g3c4_parameter_value(owner, index);
  et_f32_tensor_error error;
  size_t rank = 0u;
  size_t elements = 0u;
  size_t bytes = 0u;
  if (value == NULL) return 0;
  if (et_g3c4_capture_f32(
          et_f32_tensor_rank_v1(value, &rank, &error), &error) ||
      rank != et_g3c4_parameter_rank(index))
    return 0;
  for (size_t dimension = 0u; dimension < rank; dimension++) {
    uint64_t extent = 0u;
    if (et_g3c4_capture_f32(
            et_f32_tensor_shape_at_v1(
                value, dimension, &extent, &error), &error) ||
        extent != et_g3c4_parameter_shapes[index][dimension])
      return 0;
  }
  if (et_g3c4_capture_f32(
          et_f32_tensor_element_count_v1(value, &elements, &error), &error) ||
      et_g3c4_capture_f32(
          et_f32_tensor_byte_length_v1(value, &bytes, &error), &error))
    return 0;
  return elements == et_g3c4_parameter_elements(index) &&
         bytes == elements * sizeof(float);
}

static int et_g3c4_parameter_value_finite(
    et_g3c4_model_owner_internal *owner, size_t index) {
  uint32_t bits[1024];
  const size_t count = et_g3c4_parameter_elements(index);
  et_f32_tensor *value = et_g3c4_parameter_value(owner, index);
  et_f32_tensor_error error;
  if (value == NULL || count > sizeof(bits) / sizeof(bits[0]) ||
      et_g3c4_capture_f32(
          et_f32_tensor_copy_bits_to_v1(value, bits, count, &error), &error))
    return 0;
  for (size_t element = 0u; element < count; element++) {
    if ((bits[element] & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000)) {
      (void)et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_READINESS);
      return 0;
    }
  }
  return 1;
}

static int32_t et_g3c4_preflight_error(
    et_f32_tensor_error *error, const char *message) {
  if (error != NULL) {
    memset(error, 0, sizeof(*error));
    error->category = ET_F32_TENSOR_ERROR_INVALID_STATE;
    error->code = ET_F32_TENSOR_CODE_INVALID_HANDLE;
    (void)snprintf(error->operation, sizeof(error->operation), "%s",
                   "g3c4-construction-parameter-preflight");
    (void)snprintf(error->message, sizeof(error->message), "%s", message);
  }
  et_g3c4_error_set_internal(
      ET_G3C4_DOMAIN_I2, ET_F32_TENSOR_ERROR_INVALID_STATE,
      ET_F32_TENSOR_CODE_INVALID_HANDLE);
  return ET_F32_TENSOR_ERROR_INVALID_STATE;
}

static int32_t et_g3c4_owner_idle_preflight(
    et_g3c4_model_owner_internal *owner, et_f32_tensor_error *error) {
  et_f32_tensor_error local_error;
  et_f32_tensor_error *reported_error = error != NULL ? error : &local_error;
  for (size_t index = 0u; index < 14u; index++) {
    const void *actual = NULL;
    int32_t status;
    for (size_t prior = 0u; prior < index; prior++) {
      if (owner->parameters[prior] == owner->parameters[index] ||
          (owner->handles[index] != NULL &&
           owner->handles[prior] == owner->handles[index]))
        return et_g3c4_preflight_error(
            error, "owner parameter or identity repeats");
    }
    if (!et_f32_parameter_is_live_v1(owner->parameters[index]))
      return et_g3c4_preflight_error(error, "owner parameter is not live");
    status = et_f32_parameter_identity_v1(
        owner->parameters[index], &actual, reported_error);
    if (owner->handles[index] == NULL) {
      if (status == 0 ||
          reported_error->category != ET_F32_TENSOR_ERROR_INVALID_STATE ||
          reported_error->code != ET_F32_TENSOR_CODE_INVALID_HANDLE)
        return et_g3c4_preflight_error(
            error, "unbound owner parameter has an identity");
    } else {
      if (status != 0) {
        (void)et_g3c4_capture_f32(status, reported_error);
        return status;
      }
      if (actual != owner->handles[index])
        return et_g3c4_preflight_error(
            error, "owner parameter identity differs");
      status = et_f32_parameter_validate_identity_v1(
          owner->parameters[index], owner->handles[index], reported_error);
      if (status != 0) {
        (void)et_g3c4_capture_f32(status, reported_error);
        return status;
      }
    }
    status = et_f32_parameter_idle_preflight_internal(
        owner->parameters[index], reported_error);
    if (status != 0) {
      (void)et_g3c4_capture_f32(status, reported_error);
      return status;
    }
  }
  if (error != NULL) memset(error, 0, sizeof(*error));
  return 0;
}

void *et_g3c4_private_model_owner_create_seeded_v1(int64_t seed) {
  et_g3c4_model_owner_internal *owner = NULL;
  et_kernel_runtime *initializer = NULL;
  int staged_initializer = 0;
  et_g3c4_error_reset_internal();
  if (seed < 0) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return NULL;
  }
  if (staged_c4_owner != NULL) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  if (et_g3c4_discover_initializer(
          &initializer, &staged_initializer))
    return NULL;
  owner = (et_g3c4_model_owner_internal *)
      et_g3c4_allocate(sizeof(*owner));
  if (owner == NULL) {
    if (staged_initializer) et_kernel_runtime_destroy(initializer);
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  owner->magic = ET_G3C4_OWNER_MAGIC;
  owner->state = ET_G3C4_OWNER_OPEN;
  owner->original[0] = 1;
  owner->original[1] = seed;
  memcpy(owner->successor, owner->original, sizeof(owner->original));
  for (size_t index = 0u; index < 14u; index++) {
    et_f32_tensor *initial = NULL;
    et_f32_tensor_error error;
    const size_t rank = et_g3c4_parameter_rank(index);
    int32_t status = et_f32_tensor_create_v1(
        rank, et_g3c4_parameter_shapes[index], &initial, &error);
    if (status == 0)
      status = et_f32_parameter_create_v1(
          initial, &owner->parameters[index], &error);
    if (initial != NULL) {
      if (status != 0) (void)et_g3c4_capture_f32(status, &error);
      et_g3c4_error_state_internal first = et_g3c4_error_state;
      if (et_f32_tensor_destroy_v1(&initial, NULL) != 0) abort();
      et_g3c4_error_restore_internal(first);
    }
    if (status != 0) {
      et_g3c4_error_state_internal first;
      (void)et_g3c4_capture_f32(status, &error);
      first = et_g3c4_error_state;
      for (size_t prior = 0u; prior <= index; prior++) {
        if (owner->parameters[prior] != NULL)
          if (et_f32_parameter_destroy_v1(
                  &owner->parameters[prior], NULL) != 0)
            abort();
      }
      free(owner);
      if (staged_initializer) et_kernel_runtime_destroy(initializer);
      et_g3c4_error_restore_internal(first);
      return NULL;
    }
  }
  if (staged_initializer) et_g3c4_initializer_runtime = initializer;
  owner->registry_next = et_g3c4_owner_registry;
  et_g3c4_owner_registry = owner;
  staged_c4_owner = owner;
  return owner;
}

void *et_g3c4_private_model_owner_parameter_v1(
    void *candidate, int64_t index) {
  et_g3c4_model_owner_internal *owner;
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(candidate, 0);
  if (owner == NULL) return NULL;
  if (index < 0 || index >= 14) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return NULL;
  }
  return owner->parameters[index];
}

int64_t et_g3c4_private_model_owner_bind_v1(
    void *candidate, int64_t index, void *exact_handle) {
  et_g3c4_model_owner_internal *owner;
  et_f32_tensor_error error;
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(candidate, 0);
  if (owner == NULL) return et_g3c4_error_state.category;
  if (owner != staged_c4_owner || owner->state != ET_G3C4_OWNER_OPEN)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (index < 0 || index >= 14 || exact_handle == NULL)
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
  if (owner->handles[index] != NULL)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  for (size_t prior = 0u; prior < 14u; prior++) {
    if (owner->handles[prior] == exact_handle)
      return et_g3c4_fail(
          ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_TOPOLOGY);
  }
  if (et_g3c4_capture_f32(
          et_f32_parameter_bind_identity_v1(
              owner->parameters[index], exact_handle, &error), &error))
    return et_g3c4_error_state.category;
  owner->handles[index] = exact_handle;
  return 0;
}

int64_t et_g3c4_private_model_owner_initialize_v1(
    void *candidate, int64_t index) {
  et_g3c4_model_owner_internal *owner;
  et_f32_tensor *value;
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(candidate, 0);
  if (owner == NULL) return et_g3c4_error_state.category;
  if (owner != staged_c4_owner || owner->state != ET_G3C4_OWNER_OPEN)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (index < 0 || index >= 14)
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
  if ((size_t)index != owner->initialized)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  for (size_t bound = 0u; bound < 14u; bound++) {
    if (owner->handles[bound] == NULL)
      return et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_TOPOLOGY);
  }
  value = et_g3c4_parameter_value(owner, (size_t)index);
  if (value == NULL) return et_g3c4_error_state.category;
  if (et_g3c4_parameter_rank((size_t)index) == 1u) {
    uint32_t bits[4];
    const uint32_t bit =
        index == 7 || index == 9 || index == 12
            ? UINT32_C(0x3f800000) : UINT32_C(0);
    et_f32_tensor_error error;
    for (size_t element = 0u; element < 4u; element++) bits[element] = bit;
    if (et_g3c4_capture_f32(
            et_f32_tensor_copy_bits_from_v1(value, bits, 4u, &error), &error))
      return et_g3c4_error_state.category;
  } else {
    et_f32_scoped_guard_internal guard = {0};
    et_f32_tensor_error error;
    int32_t status = et_f32_tensor_scoped_begin_internal(
        value, &guard, &error);
    if (et_g3c4_capture_f32(status, &error))
      return et_g3c4_error_state.category;
    status = et_g3c4_dispatch_initializer(owner, (size_t)index, guard.view);
    if (et_f32_tensor_scoped_end_internal(&guard) != 0) abort();
    if (status != 0) return et_g3c4_error_state.category;
  }
  owner->initialized++;
  if (owner->initialized == 14u) owner->successor_ready = 1;
  return 0;
}

int64_t et_g3c4_private_model_owner_word_v1(
    void *candidate, int64_t index) {
  et_g3c4_model_owner_internal *owner;
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(candidate, 0);
  if (owner == NULL) return 0;
  if (index < 0 || index >= 8) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return 0;
  }
  if (index >= 4 && !owner->successor_ready) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_READINESS);
    return 0;
  }
  return index < 4 ? owner->original[index] : owner->successor[index - 4];
}

int32_t et_g3c4_construction_parameter_preflight_internal(
    const void *exact_owner, void *parameter,
    const void *exact_handle, et_f32_tensor_error *error) {
  et_g3c4_model_owner_internal *owner;
  size_t found = 14u;
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(exact_owner, 0);
  if (owner == NULL || owner != staged_c4_owner ||
      (owner->state != ET_G3C4_OWNER_OPEN &&
       owner->state != ET_G3C4_OWNER_PREPARED))
    return et_g3c4_preflight_error(error, "owner is not the staged C4 owner");
  for (size_t index = 0u; index < 14u; index++) {
    if (owner->parameters[index] == parameter) {
      if (found != 14u)
        return et_g3c4_preflight_error(error, "parameter repeats in owner");
      found = index;
    }
  }
  if (found == 14u || owner->handles[found] != exact_handle)
    return et_g3c4_preflight_error(
        error, "parameter or exact handle differs from owner membership");
  return et_g3c4_owner_idle_preflight(owner, error);
}

int64_t et_g3c4_private_model_owner_prepare_seal_v1(void *candidate) {
  et_g3c4_model_owner_internal *owner;
  et_f32_tensor_error error;
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(candidate, 0);
  if (owner == NULL) return et_g3c4_error_state.category;
  if (owner != staged_c4_owner || owner->state != ET_G3C4_OWNER_OPEN)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (owner->initialized != 14u || !owner->successor_ready)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_READINESS);
  if (owner->active != NULL)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (owner->original[0] != 1 || owner->original[1] < 0 ||
      owner->original[2] != 0 || owner->original[3] != 0 ||
      owner->successor[0] != 1 ||
      owner->successor[1] != owner->original[1] ||
      owner->successor[2] != 292 || owner->successor[3] != 0)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_INVARIANT);
  if (et_g3c4_owner_idle_preflight(owner, &error) != 0)
    return et_g3c4_error_state.category;
  for (size_t index = 0u; index < 14u; index++) {
    et_f32_gradient_metadata_v1 metadata = {sizeof(metadata), 0u, 0u, 0u};
    const et_f32_tensor *value = NULL;
    if (!et_g3c4_parameter_shape_valid(owner, index)) {
      if (et_g3c4_error_state.category == 0)
        (void)et_g3c4_fail(
            ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
      return et_g3c4_error_state.category;
    }
    if (!et_g3c4_parameter_value_finite(owner, index))
      return et_g3c4_error_state.category;
    if (et_g3c4_capture_f32(
            et_f32_parameter_value_tensor_v1(
                owner->parameters[index], &value, &error), &error))
      return et_g3c4_error_state.category;
    if (et_g3c4_capture_f32(
            et_f32_parameter_gradient_metadata_v1(
                owner->parameters[index], &metadata, &error), &error))
      return et_g3c4_error_state.category;
    if (metadata.state != ET_F32_GRADIENT_ABSENT ||
        metadata.contribution_count != 0u ||
        metadata.normalization_weight_bits != 0u)
      return et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_READINESS);
    for (size_t prior = 0u; prior < index; prior++) {
      const et_f32_tensor *prior_value = NULL;
      int32_t identical = 0;
      if (et_g3c4_capture_f32(
              et_f32_parameter_value_tensor_v1(
                  owner->parameters[prior], &prior_value, &error), &error) ||
          et_g3c4_capture_f32(
              et_f32_tensor_storage_identical_v1(
                  value, prior_value, &identical, &error), &error))
        return et_g3c4_error_state.category;
      if (owner->parameters[prior] == owner->parameters[index] ||
          owner->handles[prior] == owner->handles[index] || identical)
        return et_g3c4_fail(
            ET_G3C4_INVALID_STATE, ET_G3C4_CODE_TOPOLOGY);
    }
  }
  owner->state = ET_G3C4_OWNER_PREPARED;
  return 0;
}

int64_t et_g3c4_private_model_owner_commit_seal_v1(void *candidate) {
  et_g3c4_model_owner_internal *owner;
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(candidate, 0);
  if (owner == NULL) return et_g3c4_error_state.category;
  if (owner != staged_c4_owner || owner->state != ET_G3C4_OWNER_PREPARED)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  owner->state = ET_G3C4_OWNER_SEALED;
  staged_c4_owner = NULL;
  return 0;
}

int64_t et_g3c4_private_model_owner_abort_v1(void *candidate) {
  et_g3c4_model_owner_internal *owner;
  et_f32_tensor_error error;
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(candidate, 1);
  if (owner == NULL) return et_g3c4_error_state.category;
  if (owner->state == ET_G3C4_OWNER_ABORTED) return 0;
  if (owner == staged_c4_owner &&
      (owner->state == ET_G3C4_OWNER_OPEN ||
       owner->state == ET_G3C4_OWNER_PREPARED)) {
    if (et_g3c4_owner_idle_preflight(owner, &error) != 0)
      return et_g3c4_error_state.category;
    for (size_t index = 0u; index < 14u; index++) {
      if (et_f32_parameter_destroy_v1(
              &owner->parameters[index], &error) != 0)
        abort();
    }
    memset(owner->handles, 0, sizeof(owner->handles));
    owner->initialized = 0u;
    owner->successor_ready = 0;
    owner->active = NULL;
    owner->state = ET_G3C4_OWNER_ABORTED;
    staged_c4_owner = NULL;
    return 0;
  }
  return et_g3c4_fail(
      ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
}

#if defined(ET_G3C4_ACTIVE_CALL_PRIVATE) && \
    (!defined(ET_G3C4_CONTEXT_PRIVATE) || \
     !defined(ET_G3C4_NATIVE_PINS_PRIVATE))
#error "ET_G3C4_ACTIVE_CALL_PRIVATE requires context and C4 pins"
#endif

#if defined(ET_G3C4_GENERATOR_PRIVATE) && \
    (!defined(ET_G3C4_CONTEXT_PRIVATE) || \
     !defined(ET_G3C4_NATIVE_PINS_PRIVATE) || \
     !defined(ET_G3C4_ACTIVE_CALL_PRIVATE))
#error "ET_G3C4_GENERATOR_PRIVATE requires context, C4 pins, and active call"
#endif

#if defined(ET_G3C4_PROMPT_T1_BORROW_PRIVATE) && \
    !defined(ET_G3C4_GENERATOR_PRIVATE)
#error "ET_G3C4_PROMPT_T1_BORROW_PRIVATE requires the private generator"
#endif

#if defined(ET_G3C4_PROVIDER_ROUTES_PRIVATE) && \
    !defined(ET_G3C4_GENERATOR_PRIVATE)
#error "ET_G3C4_PROVIDER_ROUTES_PRIVATE requires the private generator"
#endif

#if defined(ET_G3C4_FULL_PREFIX_FORWARD_PRIVATE) && \
    !defined(ET_G3C4_PROVIDER_ROUTES_PRIVATE)
#error "ET_G3C4_FULL_PREFIX_FORWARD_PRIVATE requires provider routes"
#endif

#if defined(ET_G3C4_SAMPLER_TRANSPORT_PRIVATE) && \
    !defined(ET_G3C4_FULL_PREFIX_FORWARD_PRIVATE)
#error "ET_G3C4_SAMPLER_TRANSPORT_PRIVATE requires full-prefix forward"
#endif

#if defined(ET_G3C4_TOKEN_FRAME_PRIVATE) && \
    !defined(ET_G3C4_SAMPLER_TRANSPORT_PRIVATE)
#error "ET_G3C4_TOKEN_FRAME_PRIVATE requires Step 9A"
#endif

#if defined(ET_G3C4_TOKEN_FORWARD_PRIVATE) && \
    !defined(ET_G3C4_TOKEN_FRAME_PRIVATE)
#error "ET_G3C4_TOKEN_FORWARD_PRIVATE requires Step 10A"
#endif

#if defined(ET_G3C4_PREFILL3_PRIVATE) && \
    !defined(ET_G3C4_TOKEN_FORWARD_PRIVATE)
#error "ET_G3C4_PREFILL3_PRIVATE requires Step 11A"
#endif
#if defined(ET_G3C4_PREFILL3_PRIVATE) && \
    !defined(ET_A2_KV_CACHE_STORAGE_QUERY_PRIVATE)
#error "ET_G3C4_PREFILL3_PRIVATE requires the private A2 storage query"
#endif
#if defined(ET_G3C4_PREFILL1_PRIVATE) && \
    !defined(ET_G3C4_PREFILL3_PRIVATE)
#error "ET_G3C4_PREFILL1_PRIVATE requires Step 12A"
#endif
#if defined(ET_G3C4_PREFILL2_PRIVATE) && \
    !defined(ET_G3C4_PREFILL1_PRIVATE)
#error "ET_G3C4_PREFILL2_PRIVATE requires Step 16A"
#endif
#if defined(ET_G3C4_PROMPT_PREFILL_PRIVATE) && \
    (!defined(ET_G3C4_PROMPT_T1_BORROW_PRIVATE) || \
     !defined(ET_G3C4_PREFILL2_PRIVATE))
#error "ET_G3C4_PROMPT_PREFILL_PRIVATE requires Steps 15A and 17A"
#endif
#if defined(ET_G3C4_OUTPUT_RESERVATION_PRIVATE) && \
    !defined(ET_G3C4_PROMPT_PREFILL_PRIVATE)
#error "ET_G3C4_OUTPUT_RESERVATION_PRIVATE requires Step 18A"
#endif
#if defined(ET_G3C4_P2_G1_PENDING_PRIVATE) && \
    (!defined(ET_G3C4_OUTPUT_RESERVATION_PRIVATE) || \
     !defined(ET_G3C4_OUTPUT_PREPARE_PRIVATE) || \
     !defined(ET_G3C4_LAST_LOGIT_FRAME_PRIVATE))
#error "ET_G3C4_P2_G1_PENDING_PRIVATE requires pending output and last-logit frame"
#endif
#if defined(ET_G3C4_P2_G1_PUBLICATION_PRIVATE) && \
    (!defined(ET_G3C4_P2_G1_PENDING_PRIVATE) || \
     !defined(ET_G3C4_OUTPUT_DECODE_IDS_PRIVATE) || \
     !defined(ET_G3C4_OUTPUT_TEXT_PRIVATE) || \
     !defined(ET_G3C4_TOKEN_FORWARD_PRIVATE))
#error "ET_G3C4_P2_G1_PUBLICATION_PRIVATE requires pending P2/G1, output text, and token forward"
#endif
#if defined(ET_G3C4_P2_G1_COPYOUT_PRIVATE) && \
    (!defined(ET_G3C4_P2_G1_PUBLICATION_PRIVATE) || \
     !defined(ET_F32_TENSOR_STORAGE_QUERY_PRIVATE))
#error "ET_G3C4_P2_G1_COPYOUT_PRIVATE requires publication and private I2 storage inspection"
#endif
#if defined(ET_G3C4_P2_G1_COORDINATOR_PRIVATE) && \
    (!defined(ET_G3C4_P2_G1_PUBLICATION_PRIVATE) || \
     !defined(ET_G3C4_PROMPT_PREFILL_PRIVATE))
#error "ET_G3C4_P2_G1_COORDINATOR_PRIVATE requires publication and prompt prefill"
#endif
#if defined(ET_G3C4_P2_G1_PUBLIC_RESULT_PRIVATE) && \
    (!defined(ET_G3C4_P2_G1_COPYOUT_PRIVATE) || \
     !defined(ET_G3C4_T1_I1_EXACT_PAIR_PRIVATE))
#error "C4 public result owner requires copy-out and exact I1 inspection"
#endif
#if defined(ET_G3C4_P2_G1_PUBLIC_RESULT_TESTING) && \
    !defined(ET_G3C4_P2_G1_PUBLIC_RESULT_PRIVATE)
#error "C4 result inspection testing requires the private result owner"
#endif
#if defined(ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE) && \
    (!defined(ET_G3C4_P2_G1_PENDING_PRIVATE) || \
     !defined(ET_G3C4_TOKEN_FORWARD_PRIVATE))
#error "C4 P2/G2 first frame requires pending output and token forward"
#endif
#if defined(ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE) && \
    !defined(ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE)
#error "C4 P2/G2 committed A2 read requires P2/G2 first-frame ownership"
#endif
#if defined(ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE) && \
    !defined(ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE)
#error "C4 P2/G2 staged A2 view requires P2/G2 first-frame ownership"
#endif
#if defined(ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE) && \
    !defined(ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE)
#error "C4 P2/G2 call I1 lease requires P2/G2 first-frame ownership"
#endif
#if defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE) && \
    (!defined(ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE) || \
     !defined(ET_G3C4_OUTPUT_DECODE_IDS_PRIVATE))
#error "C4 P2/G2 prefix commit requires first frame and output ownership"
#endif
#if defined(ET_G3C4_P2_G2_CARRIER_BRIDGE_PRIVATE) && \
    (!defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE) || \
     !defined(ET_F32_TENSOR_STORAGE_QUERY_PRIVATE))
#error "C4 P2/G2 carrier bridge requires prefix commit and private f32 storage inspection"
#endif
#if defined(ET_G3C4_P2_G2_EOS_FIRST_FRAME_PRIVATE) && \
    !defined(ET_G3C4_P2_G2_CARRIER_BRIDGE_PRIVATE)
#error "C4 P2/G2 EOS first frame requires the authenticated carrier bridge"
#endif
#if defined(ET_G3C4_P2_G2_TERMINAL_PRIVATE) && \
    (!defined(ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE) || \
     !defined(ET_G3C4_P2_G2_EOS_FIRST_FRAME_PRIVATE) || \
     !defined(ET_G3C4_OUTPUT_RESERVATION_PRIVATE) || \
     !defined(ET_G3C4_TOKEN_FORWARD_PRIVATE) || \
     !defined(ET_A2_KV_CACHE_TERMINAL_WITNESS_PRIVATE))
#error "C4 P2/G2 terminal requires second/EOS frames, reservation, token forward and A2 witness"
#endif
#ifdef ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE
#define ET_G3C4_PRIVATE_MAX_NEW 2
#define ET_G3C4_P2_G2_TUPLE(prompt, budget) \
  ((prompt) == 2 && (budget) == 2)
#else
#define ET_G3C4_PRIVATE_MAX_NEW 1
#define ET_G3C4_P2_G2_TUPLE(prompt, budget) 0
#define ET_G3C4_P2_G2_FRAME_CHECK(context) 0
#endif
#ifdef ET_G3C4_P2_G1_PENDING_PRIVATE
#define ET_G3C4_PENDING_TOTAL_LIMIT 3
#else
#define ET_G3C4_PENDING_TOTAL_LIMIT 2
#endif
#if defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) && \
    (!defined(ET_G3C4_ACTIVE_CALL_PRIVATE) || \
     !defined(ET_G3C4_GENERATOR_PRIVATE) || \
     !defined(ET_G3C4_PROMPT_T1_BORROW_PRIVATE))
#error "ET_G3C4_LOGITS_RESERVATION_PRIVATE requires an active generator call and typed tensor release"
#endif
#if defined(ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE) && \
    (!defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) || \
     !defined(ET_G3C4_PROMPT_PREFILL_PRIVATE) || \
     !defined(ET_G3C4_OUTPUT_PREPARE_PRIVATE))
#error "ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE requires logits, input and committed-cache prerequisites"
#endif
#if defined(ET_G3C4_MANUAL_ROLE0_PRIVATE) && \
    (!defined(ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE) || \
     !defined(ET_G3C4_TOKEN_FORWARD_PRIVATE))
#error "ET_G3C4_MANUAL_ROLE0_PRIVATE requires manual frame and token provider routes"
#endif
#if defined(ET_G3C4_MANUAL_PRE_A2_PRIVATE) && \
    !defined(ET_G3C4_MANUAL_ROLE0_PRIVATE)
#error "ET_G3C4_MANUAL_PRE_A2_PRIVATE requires the first manual role"
#endif
#if defined(ET_G3C4_MANUAL_A2_PRIVATE) && \
    !defined(ET_G3C4_MANUAL_PRE_A2_PRIVATE)
#error "ET_G3C4_MANUAL_A2_PRIVATE requires manual pre-A2 roles"
#endif
#if defined(ET_G3C4_MANUAL_AT_PRIVATE) && \
    !defined(ET_G3C4_MANUAL_A2_PRIVATE)
#error "ET_G3C4_MANUAL_AT_PRIVATE requires manual A2 attention"
#endif
#if defined(ET_G3C4_MANUAL_AO_PRIVATE) && \
    !defined(ET_G3C4_MANUAL_AT_PRIVATE)
#error "ET_G3C4_MANUAL_AO_PRIVATE requires manual attention merge"
#endif
#if defined(ET_G3C4_MANUAL_R_PRIVATE) && \
    !defined(ET_G3C4_MANUAL_AO_PRIVATE)
#error "ET_G3C4_MANUAL_R_PRIVATE requires manual attention-out projection"
#endif
#if defined(ET_G3C4_MANUAL_TAIL_PRIVATE) && \
    !defined(ET_G3C4_MANUAL_R_PRIVATE)
#error "ET_G3C4_MANUAL_TAIL_PRIVATE requires manual attention residual"
#endif
#if defined(ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE) && \
    !defined(ET_G3C4_MANUAL_TAIL_PRIVATE)
#error "ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE requires the completed manual tail"
#endif
#if defined(ET_G3C4_MANUAL_ROLE_STEP_PRIVATE) && \
    !defined(ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE)
#error "ET_G3C4_MANUAL_ROLE_STEP_PRIVATE requires manual frame publication"
#endif
#if defined(ET_G3C4_LAST_LOGIT_FRAME_PRIVATE) && \
    !defined(ET_G3C4_PREFILL3_PRIVATE)
#error "ET_G3C4_LAST_LOGIT_FRAME_PRIVATE requires Step 12A"
#endif
#if defined(ET_G3C4_OUTPUT_PREPARE_PRIVATE) && \
    (!defined(ET_G3C4_OUTPUT_RESERVATION_PRIVATE) || \
     !defined(ET_G3C4_LAST_LOGIT_FRAME_PRIVATE))
#error "ET_G3C4_OUTPUT_PREPARE_PRIVATE requires Steps 13A and 19A"
#endif
#if defined(ET_G3C4_OUTPUT_DECODE_IDS_PRIVATE) && \
    (!defined(ET_G3C4_OUTPUT_PREPARE_PRIVATE) || \
     !defined(ET_I64_TENSOR_STORAGE_QUERY_PRIVATE))
#error "ET_G3C4_OUTPUT_DECODE_IDS_PRIVATE requires Step 20A and the private I1 storage query"
#endif
#if defined(ET_G3C4_OUTPUT_TEXT_PRIVATE) && \
    !defined(ET_G3C4_OUTPUT_DECODE_IDS_PRIVATE)
#error "ET_G3C4_OUTPUT_TEXT_PRIVATE requires Step 21A output ID staging"
#endif
#if defined(ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE) && \
    (!defined(ET_G3C4_GENERATOR_PRIVATE) || \
     !defined(ET_G3C4_ACTIVE_CALL_PRIVATE) || \
     !defined(ET_G3C4_PROMPT_T1_BORROW_PRIVATE) || \
     !defined(ET_G3C4_PROMPT_PREFILL_PRIVATE) || \
     !defined(ET_G3C4_PREFILL1_PRIVATE) || \
     !defined(ET_G3C4_PREFILL2_PRIVATE) || \
     !defined(ET_G3C4_TOKEN_FORWARD_PRIVATE) || \
     !defined(ET_G3C4_PROVIDER_ROUTES_PRIVATE))
#error "ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE requires active generator, prompt borrow/prefill, prefill1/2, token forward, and provider routes"
#endif

#ifdef ET_G3C4_PROVIDER_ROUTES_PRIVATE
#include "eshkol_transformer/g3c4_primitives_abi.h"
#include "eshkol_transformer/g3s_sampling_abi.h"
#ifdef ET_G3C4_TOKEN_FORWARD_PRIVATE
#include "eshkol_transformer/g3n_primitives_abi.h"
#include "eshkol_transformer/n2_primitives_abi.h"
#endif
#ifdef ET_G3C4_MANUAL_A2_PRIVATE
#include "eshkol_transformer/a2_attention_abi.h"
#endif
#endif

#ifdef ET_CPU4_TRAINING_PRIVATE
#include "cpu4_training_lease.inc"
#endif

#ifdef ET_G3C4_CONTEXT_PRIVATE
#include "g3c4_context_internal.h"
#include "eshkol_transformer/a2_kv_cache.h"
#ifdef ET_G3C4_ACTIVE_CALL_PRIVATE
#include "m3_call_pins.h"
#endif

#define ET_G3C4_CONTEXT_MAGIC UINT64_C(0x4733433443545831)
#ifdef ET_G3C4_GENERATOR_PRIVATE
#define ET_G3C4_RNG_MAGIC UINT64_C(0x47334334524e4731)
#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
#define ET_G3C4_INPUT_MAGIC UINT64_C(0x47334334494e5031)
#endif
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
#define ET_G3C4_OUTPUT_MAGIC UINT64_C(0x473343344f555431)
#if defined(ET_G3C4_P2_G1_PUBLICATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_TERMINAL_PRIVATE)
#define ET_G3C4_OUTPUT_PUBLISHED 3u
#endif
#ifdef ET_G3C4_P2_G2_TERMINAL_PRIVATE
#define ET_G3C4_OUTPUT_TERMINAL 4u
#endif
#ifdef ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE
#define ET_G3C4_TERMINAL_IDS_MAGIC UINT64_C(0x4733433454494431)
#endif
#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_PRIVATE
#define ET_G3C4_RESULT_MAGIC UINT64_C(0x4733433452455331)
#endif
#endif
#if defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE)
#define ET_G3C4_LOGITS_MAGIC UINT64_C(0x473343344c4f4731)
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
#define ET_G3C4_LOGITS_PUBLISHED 3u
#endif
#endif
#endif

enum {
  ET_G3C4_CONTEXT_KIND = 1,
  ET_G3C4_CONTEXT_LIVE = 1,
  ET_G3C4_CONTEXT_DEAD = 2
};

#ifdef ET_G3C4_GENERATOR_PRIVATE
enum {
#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
  ET_G3C4_INPUT_KIND = 2,
#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_PRIVATE
  ET_G3C4_IDS_KIND = 5,
  ET_G3C4_LENGTHS_KIND = 6,
  ET_G3C4_CACHE_LENGTHS_KIND = 7,
#endif
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  ET_G3C4_OUTPUT_KIND = 4,
#endif
#if defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE)
  ET_G3C4_LOGITS_KIND = 3,
#endif
  ET_G3C4_RNG_KIND = 8
#ifdef ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE
  , ET_G3C4_TERMINAL_IDS_KIND = 9
#endif
#else
  ET_G3C4_RNG_KIND = 2
#endif
};

typedef struct et_g3c4_transport_header_internal {
  struct et_g3c4_transport_header_internal *registry_next;
  uint64_t magic;
  uint32_t kind;
  uint32_t state;
  uint32_t busy;
} et_g3c4_transport_header_internal;
#endif

#ifdef ET_G3C4_ACTIVE_CALL_PRIVATE
enum {
  ET_G3C4_CALL_IDLE = 0,
  ET_G3C4_CALL_ACTIVE = 1,
  ET_G3C4_ACQUIRED_PINS = 1,
  ET_G3C4_ACQUIRED_METADATA = 2,
  ET_G3C4_ACQUIRED_BUSY = 4,
  ET_G3C4_ACQUIRED_OWNER = 8,
  ET_G3C4_ACQUIRED_FULL = 15
};
#endif

#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
enum {
  ET_G3C4_TOKEN_FRAME_IDLE = 0,
  ET_G3C4_TOKEN_FRAME_SAMPLED = 1,
  ET_G3C4_TOKEN_FRAME_READY = 2
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  , ET_G3C4_TOKEN_FRAME_PREPARED = 3,
  ET_G3C4_TOKEN_FRAME_END_READY = 4,
  ET_G3C4_TOKEN_FRAME_COMMITTED = 5
#endif
};
#endif

#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
typedef struct et_g3c4_manual_frame_internal {
  int64_t frame_kind;
  int64_t input_length;
  int64_t input_ids[2];
  int64_t next_ordinal;
#ifdef ET_G3C4_MANUAL_ROLE0_PRIVATE
  float et[8];
#endif
#ifdef ET_G3C4_MANUAL_PRE_A2_PRIVATE
  float ep[8], x[8], n1[8];
  float qt[8], kt[8], vt[8];
  float qh[8], kh[8], vh[8];
#endif
#ifdef ET_G3C4_MANUAL_A2_PRIVATE
  float ah[8];
  et_a2_kv_cache *a2_candidate;
  et_a2_kv_cache_transaction *a2_transaction;
#endif
#ifdef ET_G3C4_MANUAL_AT_PRIVATE
  float at[8];
#endif
#ifdef ET_G3C4_MANUAL_AO_PRIVATE
  float ao[8];
#endif
#ifdef ET_G3C4_MANUAL_R_PRIVATE
  float r[8];
#endif
#ifdef ET_G3C4_MANUAL_TAIL_PRIVATE
  float n2[8], fu[16], fg[16], fd[8], y[8], nf[8], z[512];
#endif
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
  uint32_t publication_state; /* 0 running, 1 prepared, 2 end-ready, 3 committed */
  const void *binding_identities[14];
  unsigned char binding_values[4768];
#endif
} et_g3c4_manual_frame_internal;
#endif

typedef struct et_g3c4_context_internal {
#ifdef ET_G3C4_GENERATOR_PRIVATE
  et_g3c4_transport_header_internal transport;
#else
  struct et_g3c4_context_internal *registry_next;
  uint64_t magic;
  uint32_t kind;
  uint32_t state;
  uint32_t busy;
#endif
  et_g3c4_model_owner_internal *owner;
  et_a2_kv_cache *cache;
#ifdef ET_G3C4_ACTIVE_CALL_PRIVATE
  et_g3c4_model_pins_internal pins;
  int64_t call_kind;
  int64_t budget;
  uint32_t acquired_mask;
#endif
#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
  et_g3c4_manual_frame_internal *manual_frame;
#endif
#ifdef ET_G3C4_GENERATOR_PRIVATE
  uint32_t generator_kind;
  uint32_t generator_ready;
  int64_t generator_policy[6];
  int64_t generator_rng_words[4];
#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
  et_a2_kv_cache_transaction *token_frame_transaction;
  uint32_t token_frame_state;
  int64_t token_frame_candidate;
  int64_t token_frame_successor[4];
#ifdef ET_G3C4_TOKEN_FORWARD_PRIVATE
  int64_t token_frame_position;
#endif
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
  uint32_t p2g2_prefix_committed;
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
  uint32_t p2g2_second_frame;
#endif
  int64_t p2g2_prefix_token;
  unsigned char p2g2_prefix_raw;
  float p2g2_frame_next_logits[256];
  float p2g2_frame_keys[16];
  float p2g2_frame_values[16];
  float p2g2_prefix_next_logits[256];
#endif
#endif
#ifdef ET_G3C4_PREFILL3_PRIVATE
  uint32_t prefill_binding_ready;
  uint32_t prefill_binding_reserved;
  const void *prefill_binding_identities[14];
  unsigned char prefill_binding_values[4768];
  int64_t prefill_tokens[3];
#endif
#endif
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
  struct {
    struct et_g3c4_output_internal *output;
    et_i64_tensor *ids;
    et_i64_tensor_borrow *borrow;
    uint32_t used;
  } p2g2_i1_lease;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  struct {
    struct et_g3c4_output_internal *output;
    et_a2_kv_cache *cache; /* Original installed cache, including while idle. */
    et_a2_kv_cache_read_borrow *borrow;
    uint32_t used;
  } p2g2_a2_read;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  struct {
    struct et_g3c4_output_internal *output;
    et_a2_kv_cache *cache; /* Original installed cache, including while idle. */
    et_a2_kv_cache_transaction *transaction;
    et_a2_kv_cache_transaction_view *view;
    uint32_t used;
  } p2g2_a2_staged;
#endif
} et_g3c4_context_internal;

#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
static int et_g3c4_manual_frame_valid(
    const et_g3c4_context_internal *context) {
  const et_g3c4_manual_frame_internal *frame = context->manual_frame;
  size_t index;
  if (frame == NULL) return 1;
  if (context->transport.state != ET_G3C4_CONTEXT_LIVE ||
      context->transport.busy != ET_G3C4_CALL_ACTIVE ||
      context->budget != 0 || frame->frame_kind < 1 ||
      frame->frame_kind > 2 ||
      context->call_kind != frame->frame_kind - 1 ||
#ifdef ET_G3C4_MANUAL_TAIL_PRIVATE
      (frame->next_ordinal < 0 || frame->next_ordinal > 21) ||
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
      frame->publication_state > 3u ||
      (frame->publication_state != 0u && frame->next_ordinal != 21) ||
      (frame->publication_state == 3u &&
       (frame->a2_candidate != NULL || frame->a2_transaction != NULL)) ||
#endif
      (frame->next_ordinal < 11 &&
       (frame->a2_candidate != NULL || frame->a2_transaction != NULL)) ||
      (frame->next_ordinal >= 11 &&
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
       frame->publication_state != 3u &&
#endif
       (frame->a2_candidate == NULL || frame->a2_transaction == NULL)) ||
#elif defined(ET_G3C4_MANUAL_R_PRIVATE)
      (frame->next_ordinal < 0 || frame->next_ordinal > 14) ||
      (frame->next_ordinal < 11 &&
       (frame->a2_candidate != NULL || frame->a2_transaction != NULL)) ||
      (frame->next_ordinal >= 11 &&
       (frame->a2_candidate == NULL || frame->a2_transaction == NULL)) ||
#elif defined(ET_G3C4_MANUAL_AO_PRIVATE)
      (frame->next_ordinal < 0 || frame->next_ordinal > 13) ||
      (frame->next_ordinal < 11 &&
       (frame->a2_candidate != NULL || frame->a2_transaction != NULL)) ||
      (frame->next_ordinal >= 11 &&
       (frame->a2_candidate == NULL || frame->a2_transaction == NULL)) ||
#elif defined(ET_G3C4_MANUAL_AT_PRIVATE)
      (frame->next_ordinal < 0 || frame->next_ordinal > 12) ||
      (frame->next_ordinal < 11 &&
       (frame->a2_candidate != NULL || frame->a2_transaction != NULL)) ||
      (frame->next_ordinal >= 11 &&
       (frame->a2_candidate == NULL || frame->a2_transaction == NULL)) ||
#elif defined(ET_G3C4_MANUAL_A2_PRIVATE)
      (frame->next_ordinal < 0 || frame->next_ordinal > 11) ||
      (frame->next_ordinal < 11 &&
       (frame->a2_candidate != NULL || frame->a2_transaction != NULL)) ||
      (frame->next_ordinal == 11 &&
       (frame->a2_candidate == NULL || frame->a2_transaction == NULL)) ||
#elif defined(ET_G3C4_MANUAL_PRE_A2_PRIVATE)
      (frame->next_ordinal < 0 || frame->next_ordinal > 10) ||
#elif defined(ET_G3C4_MANUAL_ROLE0_PRIVATE)
      (frame->next_ordinal != 0 && frame->next_ordinal != 1) ||
#else
      frame->next_ordinal != 0 ||
#endif
      frame->input_length < 1 || frame->input_length > 2 ||
      (frame->frame_kind == 2 && frame->input_length != 1))
    return 0;
  for (index = 0u; index < (size_t)frame->input_length; index++)
    if (frame->input_ids[index] < 0 || frame->input_ids[index] > 255)
      return 0;
  return 1;
}
#endif

#ifdef ET_G3C4_GENERATOR_PRIVATE
typedef struct et_g3c4_rng_internal {
  et_g3c4_transport_header_internal transport;
  int64_t words[4];
} et_g3c4_rng_internal;

#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
typedef struct et_g3c4_input_internal {
  et_g3c4_transport_header_internal transport;
  et_i64_tensor *tensor;
  int64_t length;
} et_g3c4_input_internal;
#ifdef ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE
typedef struct et_g3c4_terminal_ids_clone_internal {
  et_g3c4_transport_header_internal transport;
  et_i64_tensor *ids;
  int64_t logical_length;
} et_g3c4_terminal_ids_clone_internal;
#endif
#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_PRIVATE
typedef struct et_g3c4_result_tensor_internal {
  et_g3c4_transport_header_internal transport;
  et_i64_tensor *tensor;
  int64_t value;
} et_g3c4_result_tensor_internal;
#endif
#endif

#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
typedef struct et_g3c4_output_internal {
  et_g3c4_transport_header_internal transport;
  et_g3c4_context_internal *parent_ctx;
  int64_t prompt_length;
  int64_t generated_length;
  et_i64_tensor *ids;
  int64_t length;
  int64_t cache_length;
  int64_t rng[4];
  uint32_t numeric_ready;
  uint32_t ids_copied;
  uint32_t text_ready;
} et_g3c4_output_internal;
#endif

#if defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE)
typedef struct et_g3c4_logits_internal {
  et_g3c4_transport_header_internal transport;
  et_g3c4_context_internal *parent_ctx;
  et_f32_tensor *tensor;
} et_g3c4_logits_internal;
#endif

static et_g3c4_transport_header_internal *et_g3c4_transport_registry;
#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_TESTING
static int et_g3c4_result_inject_device;
void et_g3c4_private_result_test_inject_device_v1(int enabled) {
  et_g3c4_result_inject_device = enabled != 0;
}
#endif

#ifdef ET_G3C4_PROVIDER_ROUTES_PRIVATE
typedef struct et_g3c4_route_requirement {
  const char *capability;
  const char *operation;
  size_t rank;
  uint64_t shape[6];
} et_g3c4_route_requirement;

static et_kernel_runtime *et_g3c4_forward_runtime;
static et_kernel_runtime *et_g3c4_sampler_runtime;

static const et_g3c4_route_requirement et_g3c4_forward_routes[] = {
  {"g3c4.embedding-forward", "g3c4.embedding.forward", 4u,
   {1u, 4u, 4u, 4u}},
  {"g3c4.embedding-forward", "g3c4.embedding.forward", 4u,
   {1u, 4u, 256u, 4u}},
  {"g3c4.linear", "g3c4.linear.forward-no-bias", 4u,
   {1u, 4u, 4u, 4u}},
  {"g3c4.linear", "g3c4.linear.forward-no-bias", 4u,
   {1u, 4u, 4u, 8u}},
  {"g3c4.linear", "g3c4.linear.forward-no-bias", 4u,
   {1u, 4u, 8u, 4u}},
  {"g3c4.linear", "g3c4.linear.forward-no-bias", 4u,
   {1u, 4u, 4u, 256u}},
  {"g3c4.layer-norm", "g3c4.layer-norm.forward", 3u, {1u, 4u, 4u}},
  {"g3c4.gelu", "g3c4.gelu.forward", 3u, {1u, 4u, 8u}},
  {"g3c4.residual", "g3c4.residual.forward", 3u, {1u, 4u, 4u}},
  {"g3c4.head-layout", "g3c4.heads.split.forward", 4u,
   {1u, 4u, 2u, 2u}},
  {"g3c4.head-layout", "g3c4.heads.merge.forward", 4u,
   {1u, 4u, 2u, 2u}},
  {"g3c4.causal-attention", "g3c4.causal-attention.forward", 6u,
   {1u, 2u, 2u, 4u, 4u, 2u}},
};

static const et_g3c4_route_requirement et_g3c4_sampler_routes[] = {
  {"g3s.greedy", "g3s.greedy.forward", 2u, {1u, 256u}},
  {"g3s.categorical", "g3s.categorical.forward", 2u, {1u, 256u}},
};

static int et_g3c4_require_routes(
    et_kernel_runtime *runtime,
    const et_g3c4_route_requirement *routes, size_t count) {
  size_t index;
  for (index = 0u; index < count; index++) {
    et_kernel_request_v1 request = {
      sizeof(request), routes[index].operation, "f32", "cpu",
      routes[index].rank, routes[index].shape, 1u, {0}};
    const et_kernel_capability_v1 *entry = NULL;
    et_kernel_error error;
    if (et_g3c4_capture_kernel(
            et_kernel_runtime_capability_require(
                runtime, routes[index].capability, &request, &entry, &error),
            &error) != 0)
      return (int)et_g3c4_error_state.category;
    if (entry == NULL || entry->status != ET_KERNEL_CAPABILITY_VERIFIED ||
        entry->deterministic == 0u)
      return (int)et_g3c4_fail(
          ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  }
  return 0;
}

static int et_g3c4_discover_route_runtime(
    const et_kernel_provider_v1 *provider, size_t capability_count,
    const et_g3c4_route_requirement *routes, size_t route_count,
    et_kernel_runtime **runtime_output) {
  et_kernel_runtime *runtime = NULL;
  et_kernel_error error;
  if (provider == NULL || provider->capability_count != capability_count) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return (int)et_g3c4_error_state.category;
  }
  if (et_g3c4_capture_kernel(
          et_kernel_runtime_discover(et_g3c4_resolve_provider,
                                     (void *)provider, &runtime, &error),
          &error) != 0)
    return (int)et_g3c4_error_state.category;
  if (et_g3c4_require_routes(runtime, routes, route_count) != 0) {
    et_kernel_runtime_destroy(runtime);
    return (int)et_g3c4_error_state.category;
  }
  *runtime_output = runtime;
  return 0;
}

static void et_g3c4_abort_staged_routes(
    et_kernel_runtime *forward, et_kernel_runtime *sampler) {
  if (sampler != NULL && sampler != et_g3c4_sampler_runtime)
    et_kernel_runtime_destroy(sampler);
  if (forward != NULL && forward != et_g3c4_forward_runtime)
    et_kernel_runtime_destroy(forward);
}

static int et_g3c4_stage_provider_routes(
    const et_kernel_provider_v1 *forward_provider,
    const et_kernel_provider_v1 *sampler_provider,
    et_kernel_runtime **forward_output,
    et_kernel_runtime **sampler_output) {
  et_kernel_runtime *forward = et_g3c4_forward_runtime;
  et_kernel_runtime *sampler = et_g3c4_sampler_runtime;
  if (forward == NULL &&
      et_g3c4_discover_route_runtime(
          forward_provider, 7u, et_g3c4_forward_routes,
          sizeof(et_g3c4_forward_routes) /
              sizeof(et_g3c4_forward_routes[0]),
          &forward) != 0)
    return (int)et_g3c4_error_state.category;
  if (forward != NULL && forward == et_g3c4_forward_runtime &&
      et_g3c4_require_routes(
          forward, et_g3c4_forward_routes,
          sizeof(et_g3c4_forward_routes) /
              sizeof(et_g3c4_forward_routes[0])) != 0)
    return (int)et_g3c4_error_state.category;
  if (sampler == NULL &&
      et_g3c4_discover_route_runtime(
          sampler_provider, 2u, et_g3c4_sampler_routes,
          sizeof(et_g3c4_sampler_routes) /
              sizeof(et_g3c4_sampler_routes[0]),
          &sampler) != 0) {
    et_g3c4_abort_staged_routes(forward, sampler);
    return (int)et_g3c4_error_state.category;
  }
  if (sampler != NULL && sampler == et_g3c4_sampler_runtime &&
      et_g3c4_require_routes(
          sampler, et_g3c4_sampler_routes,
          sizeof(et_g3c4_sampler_routes) /
              sizeof(et_g3c4_sampler_routes[0])) != 0)
    return (int)et_g3c4_error_state.category;
  *forward_output = forward;
  *sampler_output = sampler;
  return 0;
}
#endif

#define ET_G3C4_CONTEXT_MAGIC_FIELD(context) ((context)->transport.magic)
#define ET_G3C4_CONTEXT_KIND_FIELD(context) ((context)->transport.kind)
#define ET_G3C4_CONTEXT_STATE(context) ((context)->transport.state)
#define ET_G3C4_CONTEXT_BUSY(context) ((context)->transport.busy)
#else
static et_g3c4_context_internal *et_g3c4_context_registry;

#define ET_G3C4_CONTEXT_MAGIC_FIELD(context) ((context)->magic)
#define ET_G3C4_CONTEXT_KIND_FIELD(context) ((context)->kind)
#define ET_G3C4_CONTEXT_STATE(context) ((context)->state)
#define ET_G3C4_CONTEXT_BUSY(context) ((context)->busy)
#endif

#ifdef ET_G3C4_GENERATOR_PRIVATE
static int et_g3c4_valid_generator_policy(
    int64_t mode, int64_t temperature_bits, int64_t k,
    int64_t p_bits, int64_t max_new, int64_t eos);

static int et_g3c4_zero_i64_words(const int64_t *words, size_t count) {
  size_t index;
  for (index = 0u; index < count; index++)
    if (words[index] != 0) return 0;
  return 1;
}

#ifdef ET_G3C4_PREFILL3_PRIVATE
static int et_g3c4_zero_bytes(const void *data, size_t count) {
  const unsigned char *bytes = (const unsigned char *)data;
  size_t index;
  for (index = 0u; index < count; index++)
    if (bytes[index] != 0u) return 0;
  return 1;
}

static int et_g3c4_prefill_binding_valid(
    const et_g3c4_context_internal *context) {
  size_t index;
  if (context->prefill_binding_reserved != 0u ||
      context->prefill_binding_ready > 1u)
    return 0;
  if (context->prefill_binding_ready == 0u)
    return et_g3c4_zero_bytes(
               context->prefill_binding_identities,
               sizeof(context->prefill_binding_identities)) &&
           et_g3c4_zero_bytes(
               context->prefill_binding_values,
               sizeof(context->prefill_binding_values)) &&
           et_g3c4_zero_i64_words(context->prefill_tokens, 3u);
  for (index = 0u; index < 14u; index++)
    if (context->prefill_binding_identities[index] == NULL) return 0;
  for (index = 0u; index < 3u; index++)
    if (context->prefill_tokens[index] < 0 ||
        context->prefill_tokens[index] > 255)
      return 0;
  return 1;
}

static void et_g3c4_prefill_binding_clear(
    et_g3c4_context_internal *context) {
  context->prefill_binding_ready = 0u;
  context->prefill_binding_reserved = 0u;
  memset(context->prefill_binding_identities, 0,
         sizeof(context->prefill_binding_identities));
  memset(context->prefill_binding_values, 0,
         sizeof(context->prefill_binding_values));
  memset(context->prefill_tokens, 0, sizeof(context->prefill_tokens));
}
#endif

#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
static int et_g3c4_token_frame_valid(
    const et_g3c4_context_internal *context) {
  if (context->token_frame_state == ET_G3C4_TOKEN_FRAME_IDLE)
    return context->token_frame_transaction == NULL &&
           context->token_frame_candidate == 0 &&
           et_g3c4_zero_i64_words(context->token_frame_successor, 4u)
#ifdef ET_G3C4_TOKEN_FORWARD_PRIVATE
           && context->token_frame_position == 0
#endif
           ;
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  if (context->token_frame_state == ET_G3C4_TOKEN_FRAME_COMMITTED)
    return context->call_kind == 2 && context->budget == 0 &&
           context->token_frame_transaction == NULL &&
           context->token_frame_candidate >= 0 &&
           context->token_frame_candidate <= 255 &&
           context->token_frame_position == 2 &&
           context->token_frame_successor[0] == 1 &&
           memcmp(context->token_frame_successor,
                  context->generator_rng_words,
                  sizeof(context->generator_rng_words)) == 0;
#endif
  if (context->token_frame_state != ET_G3C4_TOKEN_FRAME_SAMPLED &&
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
      && context->token_frame_state != ET_G3C4_TOKEN_FRAME_PREPARED &&
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_END_READY
#endif
      )
    return 0;
  return context->token_frame_transaction != NULL &&
         context->token_frame_candidate >= 0 &&
         context->token_frame_candidate <= 255 &&
         context->token_frame_successor[0] == 1 &&
         context->token_frame_successor[1] ==
             context->generator_rng_words[1]
#ifdef ET_G3C4_TOKEN_FORWARD_PRIVATE
         && context->token_frame_position >= 0 &&
         context->token_frame_position <= 3
#endif
         ;
}

static int et_g3c4_token_frame_idle(
    const et_g3c4_context_internal *context) {
  return context->token_frame_state == ET_G3C4_TOKEN_FRAME_IDLE &&
         et_g3c4_token_frame_valid(context);
}
#endif

#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
static int et_g3c4_p2g2_prefix_valid(
    const et_g3c4_context_internal *context) {
  if (context->p2g2_prefix_committed == 0u)
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
    return context->p2g2_prefix_token == 0 &&
           context->p2g2_prefix_raw == 0u && context->p2g2_second_frame == 0u;
#else
    return context->p2g2_prefix_token == 0 &&
           context->p2g2_prefix_raw == 0u;
#endif
  return context->p2g2_prefix_committed == 1u &&
         context->transport.state == ET_G3C4_CONTEXT_LIVE &&
         context->transport.busy == ET_G3C4_CALL_ACTIVE &&
         context->call_kind == 2 && context->budget == 2 &&
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
         ((context->p2g2_second_frame == 0u &&
           et_g3c4_token_frame_idle(context)) ||
          (context->p2g2_second_frame == 1u &&
           context->token_frame_position == 3 &&
           (context->token_frame_state == ET_G3C4_TOKEN_FRAME_SAMPLED ||
            context->token_frame_state == ET_G3C4_TOKEN_FRAME_READY))) &&
#else
         et_g3c4_token_frame_idle(context) &&
#endif
         context->p2g2_prefix_token >= 0 &&
         context->p2g2_prefix_token <= 255 &&
         context->p2g2_prefix_raw ==
             (unsigned char)context->p2g2_prefix_token;
}

static void et_g3c4_p2g2_prefix_clear(
    et_g3c4_context_internal *context) {
  context->p2g2_prefix_committed = 0u;
  context->p2g2_prefix_token = 0;
  context->p2g2_prefix_raw = 0u;
  memset(context->p2g2_prefix_next_logits, 0,
         sizeof(context->p2g2_prefix_next_logits));
}
#endif

static int et_g3c4_context_subtype_valid(
    const et_g3c4_context_internal *context) {
  if (context->generator_kind == 0u)
    return context->generator_ready == 0u &&
           et_g3c4_zero_i64_words(context->generator_policy, 6u) &&
           et_g3c4_zero_i64_words(context->generator_rng_words, 4u)
#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
           && context->manual_frame == NULL
#endif
           ;
  if (context->generator_kind != 1u) return 0;
  if (ET_G3C4_CONTEXT_STATE(context) == ET_G3C4_CONTEXT_DEAD)
    return context->generator_ready == 0u &&
           et_g3c4_zero_i64_words(context->generator_policy, 6u) &&
           et_g3c4_zero_i64_words(context->generator_rng_words, 4u)
#ifdef ET_G3C4_PREFILL3_PRIVATE
           && et_g3c4_prefill_binding_valid(context) &&
           context->prefill_binding_ready == 0u
#endif
#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
           && context->manual_frame == NULL
#endif
           ;
  return context->generator_ready == 1u &&
         et_g3c4_valid_generator_policy(
             context->generator_policy[0], context->generator_policy[1],
             context->generator_policy[2], context->generator_policy[3],
             context->generator_policy[4], context->generator_policy[5]) &&
         context->generator_rng_words[0] == 1 &&
         context->generator_rng_words[1] >= 0
#ifdef ET_G3C4_PREFILL3_PRIVATE
         && et_g3c4_prefill_binding_valid(context)
#endif
#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
         && et_g3c4_token_frame_valid(context)
#endif
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
         && et_g3c4_p2g2_prefix_valid(context)
#endif
#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
         && et_g3c4_manual_frame_valid(context)
#endif
         ;
}

static int et_g3c4_transport_record_valid(
    const et_g3c4_transport_header_internal *header) {
  if (header->kind == ET_G3C4_CONTEXT_KIND) {
    return header->magic == ET_G3C4_CONTEXT_MAGIC &&
           (header->state == ET_G3C4_CONTEXT_LIVE ||
            header->state == ET_G3C4_CONTEXT_DEAD) &&
           header->busy <= ET_G3C4_CALL_ACTIVE &&
           et_g3c4_context_subtype_valid(
               (const et_g3c4_context_internal *)header);
  }
  if (header->kind == ET_G3C4_RNG_KIND) {
    const et_g3c4_rng_internal *rng =
        (const et_g3c4_rng_internal *)header;
    return header->magic == ET_G3C4_RNG_MAGIC &&
           (header->state == ET_G3C4_CONTEXT_LIVE ||
            header->state == ET_G3C4_CONTEXT_DEAD) &&
           header->busy == 0u &&
           (header->state == ET_G3C4_CONTEXT_LIVE
                ? rng->words[0] == 1 && rng->words[1] >= 0
                : et_g3c4_zero_i64_words(rng->words, 4u));
  }
#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
  if (header->kind == ET_G3C4_INPUT_KIND) {
    const et_g3c4_input_internal *input =
        (const et_g3c4_input_internal *)header;
    return header->magic == ET_G3C4_INPUT_MAGIC &&
           (header->state == ET_G3C4_CONTEXT_LIVE ||
            header->state == ET_G3C4_CONTEXT_DEAD) &&
           header->busy == 0u &&
           (header->state == ET_G3C4_CONTEXT_LIVE
                ? input->tensor != NULL &&
                  (input->length == 1 || input->length == 2)
                : input->tensor == NULL && input->length == 0);
  }
#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_PRIVATE
  if (header->kind >= ET_G3C4_IDS_KIND &&
      header->kind <= ET_G3C4_CACHE_LENGTHS_KIND) {
    const et_g3c4_result_tensor_internal *result =
        (const et_g3c4_result_tensor_internal *)header;
    return header->magic == ET_G3C4_RESULT_MAGIC && header->busy == 0u &&
           (header->state == ET_G3C4_CONTEXT_LIVE ||
            header->state == ET_G3C4_CONTEXT_DEAD) &&
           (header->state == ET_G3C4_CONTEXT_DEAD
                ? result->tensor == NULL && result->value == 0
                : result->tensor != NULL &&
                  (header->kind == ET_G3C4_IDS_KIND
                       ? result->value >= 0 && result->value <= 255
                       : result->value ==
                             (header->kind == ET_G3C4_LENGTHS_KIND ? 1 : 3)));
  }
#endif
#ifdef ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE
  if (header->kind == ET_G3C4_TERMINAL_IDS_KIND) {
    const et_g3c4_terminal_ids_clone_internal *clone =
        (const et_g3c4_terminal_ids_clone_internal *)header;
    return header->magic == ET_G3C4_TERMINAL_IDS_MAGIC &&
           header->busy == 0u &&
           (header->state == ET_G3C4_CONTEXT_LIVE ||
            header->state == ET_G3C4_CONTEXT_DEAD) &&
           (header->state == ET_G3C4_CONTEXT_LIVE
                ? clone->ids != NULL &&
                  (clone->logical_length == 1 || clone->logical_length == 2)
                : clone->ids == NULL && clone->logical_length == 0);
  }
#endif
#endif
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  if (header->kind == ET_G3C4_OUTPUT_KIND) {
    const et_g3c4_output_internal *output =
        (const et_g3c4_output_internal *)header;
    if (header->magic != ET_G3C4_OUTPUT_MAGIC || header->busy != 0u ||
        (header->state != 0u && header->state != ET_G3C4_CONTEXT_DEAD
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
         && header->state != ET_G3C4_OUTPUT_PUBLISHED
#endif
#ifdef ET_G3C4_P2_G2_TERMINAL_PRIVATE
         && header->state != ET_G3C4_OUTPUT_TERMINAL
#endif
         ))
      return 0;
    if (header->state == ET_G3C4_CONTEXT_DEAD)
      return output->parent_ctx == NULL && output->prompt_length == 0 &&
             output->generated_length == 0 && output->ids == NULL &&
             output->length == 0 && output->cache_length == 0 &&
             et_g3c4_zero_i64_words(output->rng, 4u) &&
             output->numeric_ready == 0u && output->ids_copied == 0u &&
             output->text_ready == 0u;
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
    if (header->state == ET_G3C4_OUTPUT_PUBLISHED)
      return output->parent_ctx == NULL && output->prompt_length == 2 &&
             output->generated_length == 1 && output->ids != NULL &&
             output->length == 1 && output->cache_length == 3 &&
             output->rng[0] == 1 && output->rng[1] >= 0 &&
             output->numeric_ready == 1u && output->ids_copied == 1u &&
             output->text_ready == 1u;
#endif
#ifdef ET_G3C4_P2_G2_TERMINAL_PRIVATE
    if (header->state == ET_G3C4_OUTPUT_TERMINAL)
      return output->parent_ctx == NULL && output->prompt_length == 2 &&
             output->generated_length == 2 && output->ids != NULL &&
             (output->length == 1 || output->length == 2) &&
             output->cache_length == output->prompt_length + output->length &&
             output->rng[0] == 1 && output->rng[1] >= 0 &&
             output->numeric_ready == 1u && output->ids_copied == 1u &&
             output->text_ready == 1u;
#endif
    if (output->parent_ctx == NULL ||
        (output->prompt_length != 1 && output->prompt_length != 2) ||
        ((output->generated_length != 0 &&
          output->generated_length != 1) &&
         !ET_G3C4_P2_G2_TUPLE(
             output->prompt_length, output->generated_length)) ||
        ((output->prompt_length + output->generated_length >
              ET_G3C4_PENDING_TOTAL_LIMIT) &&
         !ET_G3C4_P2_G2_TUPLE(
             output->prompt_length, output->generated_length)) ||
        output->ids == NULL
#ifdef ET_G3C4_OUTPUT_TEXT_PRIVATE
        || output->text_ready > 1u
#else
        || output->text_ready != 0u
#endif
        )
      return 0;
    if (output->numeric_ready == 0u)
      return output->ids_copied == 0u && output->length == 0 &&
             output->cache_length == 0 &&
             output->text_ready == 0u &&
             et_g3c4_zero_i64_words(output->rng, 4u);
#ifdef ET_G3C4_OUTPUT_PREPARE_PRIVATE
    if (output->numeric_ready == 1u)
      return
#ifdef ET_G3C4_OUTPUT_DECODE_IDS_PRIVATE
             (output->ids_copied == 0u || output->ids_copied == 1u) &&
#else
             output->ids_copied == 0u &&
#endif
#ifdef ET_G3C4_OUTPUT_TEXT_PRIVATE
             (output->text_ready == 0u ||
              (output->text_ready == 1u && output->ids_copied == 1u)) &&
#else
             output->text_ready == 0u &&
#endif
             output->length == output->generated_length &&
             output->cache_length ==
                 output->prompt_length + output->generated_length &&
             output->rng[0] == 1 && output->rng[1] >= 0;
#endif
    return 0;
  }
#endif
#if defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE)
  if (header->kind == ET_G3C4_LOGITS_KIND) {
    const et_g3c4_logits_internal *logits =
        (const et_g3c4_logits_internal *)header;
    if (header->magic != ET_G3C4_LOGITS_MAGIC || header->busy != 0u ||
        (header->state != 0u && header->state != ET_G3C4_CONTEXT_DEAD
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
         && header->state != ET_G3C4_LOGITS_PUBLISHED
#endif
#ifdef ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE
         && header->state != ET_G3C4_CONTEXT_LIVE
#endif
         ))
      return 0;
    return header->state == 0u
               ? logits->parent_ctx != NULL && logits->tensor != NULL
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
               : header->state == ET_G3C4_LOGITS_PUBLISHED
                   ? logits->parent_ctx == NULL && logits->tensor != NULL
#endif
#ifdef ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE
               : header->state == ET_G3C4_CONTEXT_LIVE
                   ? logits->parent_ctx == NULL && logits->tensor != NULL
#endif
                   : logits->parent_ctx == NULL && logits->tensor == NULL;
  }
#endif
  return 0;
}
#endif

#ifdef ET_G3C4_ACTIVE_CALL_PRIVATE
static int et_g3c4_pins_idle(
    const et_g3c4_model_pins_internal *pins);
#endif

#ifdef ET_G3C4_CONTEXT_TESTING
static size_t et_g3c4_context_allocation_limit = SIZE_MAX;
static size_t et_g3c4_context_successful_allocations;
#endif

#if defined(ET_G3C4_ACTIVE_CALL_PRIVATE) && \
    defined(ET_G3C4_ACTIVE_CALL_TESTING)
static size_t et_g3c4_active_call_fail_after = SIZE_MAX;
#endif

static et_g3c4_context_internal *et_g3c4_admit_context(
    const void *candidate) {
#ifdef ET_G3C4_GENERATOR_PRIVATE
  et_g3c4_transport_header_internal *header;
  for (header = et_g3c4_transport_registry;
       header != NULL && (const void *)header != candidate;
       header = header->registry_next) {}
  if (header == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (!et_g3c4_transport_record_valid(header)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  if (header->kind != ET_G3C4_CONTEXT_KIND) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  et_g3c4_context_internal *context = (et_g3c4_context_internal *)header;
  if (context->p2g2_a2_read.cache != context->cache) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  {
    et_g3c4_context_internal *staged_ctx = (et_g3c4_context_internal *)header;
    if (staged_ctx->p2g2_a2_staged.cache != staged_ctx->cache ||
        ((staged_ctx->p2g2_a2_staged.transaction != NULL ||
          staged_ctx->p2g2_a2_staged.view != NULL) &&
         staged_ctx->budget != 2) ||
        (staged_ctx->budget == 2 &&
         staged_ctx->p2g2_a2_staged.transaction !=
             staged_ctx->token_frame_transaction)) {
      (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
      return NULL;
    }
  }
#endif
  return (et_g3c4_context_internal *)header;
#else
  et_g3c4_context_internal *context;
  for (context = et_g3c4_context_registry;
       context != NULL && (const void *)context != candidate;
       context = context->registry_next) {}
  if (context == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (context->magic != ET_G3C4_CONTEXT_MAGIC ||
      context->kind != ET_G3C4_CONTEXT_KIND) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  return context;
#endif
}

static et_g3c4_context_internal *et_g3c4_context_allocate(void) {
#ifdef ET_G3C4_CONTEXT_TESTING
  if (et_g3c4_context_successful_allocations >=
      et_g3c4_context_allocation_limit)
    return NULL;
#endif
  et_g3c4_context_internal *context =
      (et_g3c4_context_internal *)calloc(1u, sizeof(*context));
#ifdef ET_G3C4_CONTEXT_TESTING
  if (context != NULL) et_g3c4_context_successful_allocations++;
#endif
  return context;
}

#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
static et_g3c4_manual_frame_internal *et_g3c4_manual_frame_allocate(void) {
#ifdef ET_G3C4_CONTEXT_TESTING
  if (et_g3c4_context_successful_allocations >=
      et_g3c4_context_allocation_limit)
    return NULL;
#endif
  et_g3c4_manual_frame_internal *frame =
      (et_g3c4_manual_frame_internal *)calloc(1u, sizeof(*frame));
#ifdef ET_G3C4_CONTEXT_TESTING
  if (frame != NULL) et_g3c4_context_successful_allocations++;
#endif
  return frame;
}
#endif

#ifdef ET_G3C4_GENERATOR_PRIVATE
static et_g3c4_rng_internal *et_g3c4_rng_allocate(void) {
#ifdef ET_G3C4_CONTEXT_TESTING
  if (et_g3c4_context_successful_allocations >=
      et_g3c4_context_allocation_limit)
    return NULL;
#endif
  et_g3c4_rng_internal *rng =
      (et_g3c4_rng_internal *)calloc(1u, sizeof(*rng));
#ifdef ET_G3C4_CONTEXT_TESTING
  if (rng != NULL) et_g3c4_context_successful_allocations++;
#endif
  return rng;
}

#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
static et_g3c4_input_internal *et_g3c4_input_allocate(void) {
#ifdef ET_G3C4_CONTEXT_TESTING
  if (et_g3c4_context_successful_allocations >=
      et_g3c4_context_allocation_limit)
    return NULL;
#endif
  et_g3c4_input_internal *input =
      (et_g3c4_input_internal *)calloc(1u, sizeof(*input));
#ifdef ET_G3C4_CONTEXT_TESTING
  if (input != NULL) et_g3c4_context_successful_allocations++;
#endif
  return input;
}
#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_PRIVATE
static et_g3c4_result_tensor_internal *et_g3c4_result_allocate(void) {
#ifdef ET_G3C4_CONTEXT_TESTING
  if (et_g3c4_context_successful_allocations >=
      et_g3c4_context_allocation_limit)
    return NULL;
#endif
  et_g3c4_result_tensor_internal *result =
      (et_g3c4_result_tensor_internal *)calloc(1u, sizeof(*result));
#ifdef ET_G3C4_CONTEXT_TESTING
  if (result != NULL) et_g3c4_context_successful_allocations++;
#endif
  return result;
}
#endif
#endif

#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
static et_g3c4_output_internal *et_g3c4_output_allocate(void) {
#ifdef ET_G3C4_CONTEXT_TESTING
  if (et_g3c4_context_successful_allocations >=
      et_g3c4_context_allocation_limit)
    return NULL;
#endif
  et_g3c4_output_internal *output =
      (et_g3c4_output_internal *)calloc(1u, sizeof(*output));
#ifdef ET_G3C4_CONTEXT_TESTING
  if (output != NULL) et_g3c4_context_successful_allocations++;
#endif
  return output;
}
#endif

#if defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE)
static et_g3c4_logits_internal *et_g3c4_logits_allocate(void) {
#ifdef ET_G3C4_CONTEXT_TESTING
  if (et_g3c4_context_successful_allocations >=
      et_g3c4_context_allocation_limit)
    return NULL;
#endif
  et_g3c4_logits_internal *logits =
      (et_g3c4_logits_internal *)calloc(1u, sizeof(*logits));
#ifdef ET_G3C4_CONTEXT_TESTING
  if (logits != NULL) et_g3c4_context_successful_allocations++;
#endif
  return logits;
}
#endif

static et_g3c4_rng_internal *et_g3c4_admit_rng(
    const void *candidate, int allow_dead) {
  et_g3c4_transport_header_internal *header;
  et_g3c4_rng_internal *rng;
  for (header = et_g3c4_transport_registry;
       header != NULL && (const void *)header != candidate;
       header = header->registry_next) {}
  if (header == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (!et_g3c4_transport_record_valid(header)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  if (header->kind != ET_G3C4_RNG_KIND) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  rng = (et_g3c4_rng_internal *)header;
  if (rng->transport.state == ET_G3C4_CONTEXT_DEAD) {
    if (rng->words[0] != 0 || rng->words[1] != 0 ||
        rng->words[2] != 0 || rng->words[3] != 0) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      return NULL;
    }
    if (!allow_dead) {
      (void)et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
      return NULL;
    }
  } else if (rng->words[0] != 1 || rng->words[1] < 0) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  return rng;
}

#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
static et_g3c4_input_internal *et_g3c4_admit_input(
    const void *candidate, int allow_dead) {
  et_g3c4_transport_header_internal *header;
  et_g3c4_input_internal *input;
  for (header = et_g3c4_transport_registry;
       header != NULL && (const void *)header != candidate;
       header = header->registry_next) {}
  if (header == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (!et_g3c4_transport_record_valid(header)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  if (header->kind != ET_G3C4_INPUT_KIND) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  input = (et_g3c4_input_internal *)header;
  if (input->transport.state == ET_G3C4_CONTEXT_DEAD && !allow_dead) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  return input;
}
#endif

#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
static et_g3c4_output_internal *et_g3c4_admit_output(
    const void *candidate, int allow_dead) {
  et_g3c4_transport_header_internal *header;
  et_g3c4_output_internal *output;
  for (header = et_g3c4_transport_registry;
       header != NULL && (const void *)header != candidate;
       header = header->registry_next) {}
  if (header == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (!et_g3c4_transport_record_valid(header)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  if (header->kind != ET_G3C4_OUTPUT_KIND) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  output = (et_g3c4_output_internal *)header;
  if (output->transport.state == ET_G3C4_CONTEXT_DEAD && !allow_dead) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  if (output->transport.state == ET_G3C4_OUTPUT_PUBLISHED) {
    et_i64_tensor_error error;
    size_t rank = 0u, stride = 0u, count = 0u, bytes = 0u;
    uint64_t extent = 0u;
    /* Check registry liveness before any metadata API dereferences IDs. */
    if (et_g3c4_capture_i64(
            et_m3_private_i64_unborrowed_v1(output->ids, &error),
            &error) != 0 ||
        et_g3c4_capture_i64(et_i64_tensor_rank_v1(
            output->ids, &rank, &error), &error) != 0)
      return NULL;
    if (rank != 1u) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      return NULL;
    }
    if (et_g3c4_capture_i64(et_i64_tensor_shape_at_v1(
            output->ids, 0u, &extent, &error), &error) != 0 ||
        et_g3c4_capture_i64(et_i64_tensor_stride_bytes_at_v1(
            output->ids, 0u, &stride, &error), &error) != 0 ||
        et_g3c4_capture_i64(et_i64_tensor_element_count_v1(
            output->ids, &count, &error), &error) != 0 ||
        et_g3c4_capture_i64(et_i64_tensor_byte_length_v1(
            output->ids, &bytes, &error), &error) != 0)
      return NULL;
    if (extent != 1u || stride != sizeof(int64_t) || count != 1u ||
        bytes != sizeof(int64_t)) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      return NULL;
    }
  }
#endif
#ifdef ET_G3C4_P2_G2_TERMINAL_PRIVATE
  if (output->transport.state == ET_G3C4_OUTPUT_TERMINAL) {
    et_i64_tensor_error error;
    size_t rank = 0u, stride = 0u, count = 0u, bytes = 0u;
    uint64_t extent = 0u;
    if (et_g3c4_capture_i64(
            et_m3_private_i64_unborrowed_v1(output->ids, &error),
            &error) != 0 ||
        et_g3c4_capture_i64(et_i64_tensor_rank_v1(
            output->ids, &rank, &error), &error) != 0 ||
        et_g3c4_capture_i64(et_i64_tensor_shape_at_v1(
            output->ids, 0u, &extent, &error), &error) != 0 ||
        et_g3c4_capture_i64(et_i64_tensor_stride_bytes_at_v1(
            output->ids, 0u, &stride, &error), &error) != 0 ||
        et_g3c4_capture_i64(et_i64_tensor_element_count_v1(
            output->ids, &count, &error), &error) != 0 ||
        et_g3c4_capture_i64(et_i64_tensor_byte_length_v1(
            output->ids, &bytes, &error), &error) != 0)
      return NULL;
    if (rank != 1u || extent != 2u || stride != sizeof(int64_t) ||
        count != 2u || bytes != 2u * sizeof(int64_t)) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      return NULL;
    }
  }
#endif
  return output;
}

static int et_g3c4_pending_output_lookup(
    et_g3c4_context_internal *context,
    et_g3c4_output_internal **output_result) {
  et_g3c4_transport_header_internal *header;
  *output_result = NULL;
  for (header = et_g3c4_transport_registry;
       header != NULL; header = header->registry_next) {
    et_g3c4_output_internal *output;
    if (header->kind != ET_G3C4_OUTPUT_KIND) continue;
    if (!et_g3c4_transport_record_valid(header)) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      return -1;
    }
    output = (et_g3c4_output_internal *)header;
    if (output->transport.state != 0u || output->parent_ctx != context)
      continue;
    if (*output_result != NULL) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      return -1;
    }
    *output_result = output;
  }
  return 0;
}
#ifdef ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE
static int et_g3c4_p2g2_first_frame_preflight(
    et_g3c4_context_internal *context) {
  et_g3c4_output_internal *pending = NULL;
  if (context->budget != 2 || context->generator_policy[4] != 2)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
  if (context->p2g2_prefix_committed != 0u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL || pending->prompt_length != 2 ||
      pending->generated_length != 2 || pending->numeric_ready != 0u ||
      pending->ids_copied != 0u || pending->text_ready != 0u ||
      (context->token_frame_state != ET_G3C4_TOKEN_FRAME_IDLE &&
       context->token_frame_position != 2))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  return 0;
}
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
static int et_g3c4_p2g2_second_frame_preflight(
    et_g3c4_context_internal *context) {
  et_g3c4_output_internal *pending = NULL;
  if (context->call_kind != 2 || context->budget != 2 ||
      context->generator_policy[4] != 2 ||
      context->p2g2_prefix_committed != 1u ||
      context->p2g2_prefix_token == context->generator_policy[5] ||
      (et_g3c4_token_frame_idle(context) ?
       context->p2g2_second_frame != 0u :
       (context->p2g2_second_frame != 1u ||
        context->token_frame_position != 3)))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL || pending->prompt_length != 2 ||
      pending->generated_length != 2 || pending->numeric_ready != 0u ||
      pending->ids_copied != 0u || pending->text_ready != 0u)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  return 0;
}
#define ET_G3C4_P2_G2_FRAME_CHECK(context) \
  ((context)->p2g2_prefix_committed != 0u ? \
   et_g3c4_p2g2_second_frame_preflight(context) != 0 : \
   et_g3c4_p2g2_first_frame_preflight(context) != 0)
#else
#define ET_G3C4_P2_G2_FRAME_CHECK(context) \
  (et_g3c4_p2g2_first_frame_preflight(context) != 0)
#endif
#endif
#endif

#if defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE)
static et_g3c4_logits_internal *et_g3c4_admit_logits(
    const void *candidate, int allow_dead) {
  et_g3c4_transport_header_internal *header;
  for (header = et_g3c4_transport_registry;
       header != NULL && (const void *)header != candidate;
       header = header->registry_next) {}
  if (header == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (!et_g3c4_transport_record_valid(header)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  if (header->kind != ET_G3C4_LOGITS_KIND) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (header->state == ET_G3C4_CONTEXT_DEAD && !allow_dead) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  return (et_g3c4_logits_internal *)header;
}
#endif

#ifdef ET_G3C4_LOGITS_RESERVATION_PRIVATE
static int et_g3c4_pending_logits_lookup(
    et_g3c4_context_internal *context,
    et_g3c4_logits_internal **result) {
  et_g3c4_transport_header_internal *header;
  *result = NULL;
  for (header = et_g3c4_transport_registry;
       header != NULL; header = header->registry_next) {
    et_g3c4_logits_internal *logits;
    if (header->kind != ET_G3C4_LOGITS_KIND) continue;
    if (!et_g3c4_transport_record_valid(header))
      return (int)et_g3c4_fail(
          ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    logits = (et_g3c4_logits_internal *)header;
    if (header->state != 0u || logits->parent_ctx != context) continue;
    if (*result != NULL)
      return (int)et_g3c4_fail(
          ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    *result = logits;
  }
  return 0;
}
#endif

static void et_g3c4_enroll_context(et_g3c4_context_internal *context) {
#ifdef ET_CPU4_TRAINING_PRIVATE
  cpu4_context_published(context->owner);
#endif
  context->transport.registry_next = et_g3c4_transport_registry;
  et_g3c4_transport_registry = &context->transport;
}

static void et_g3c4_enroll_rng(et_g3c4_rng_internal *rng) {
  rng->transport.registry_next = et_g3c4_transport_registry;
  et_g3c4_transport_registry = &rng->transport;
}

#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
static void et_g3c4_enroll_input(et_g3c4_input_internal *input) {
  input->transport.registry_next = et_g3c4_transport_registry;
  et_g3c4_transport_registry = &input->transport;
}
#endif

#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
static void et_g3c4_enroll_output(et_g3c4_output_internal *output) {
  output->transport.registry_next = et_g3c4_transport_registry;
  et_g3c4_transport_registry = &output->transport;
}
#endif

#if defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE)
static void et_g3c4_enroll_logits(et_g3c4_logits_internal *logits) {
  logits->transport.registry_next = et_g3c4_transport_registry;
  et_g3c4_transport_registry = &logits->transport;
}
#endif

_Static_assert(sizeof(et_g3c4_transport_header_internal) == 32u,
               "G3-C4 transport header must be 32 bytes");
_Static_assert(offsetof(et_g3c4_context_internal, transport) == 0u,
               "G3-C4 context header must be first");
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
#if defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE) && \
    defined(ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE)
#define ET_G3C4_STAGED_BASE_BYTES 8704u
#elif defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE)
#define ET_G3C4_STAGED_BASE_BYTES 8696u
#elif defined(ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE)
#define ET_G3C4_STAGED_BASE_BYTES 6504u
#else
#define ET_G3C4_STAGED_BASE_BYTES 6496u
#endif
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
_Static_assert(offsetof(et_g3c4_context_internal, p2g2_i1_lease) ==
                   ET_G3C4_STAGED_BASE_BYTES &&
               sizeof(((et_g3c4_context_internal *)0)->p2g2_i1_lease) == 32u,
               "G3-C4 call I1 lease must precede A2 leases and occupy 32 bytes");
#define ET_G3C4_STAGED_AFTER_I1 (ET_G3C4_STAGED_BASE_BYTES + 32u)
#else
#define ET_G3C4_STAGED_AFTER_I1 ET_G3C4_STAGED_BASE_BYTES
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
_Static_assert(offsetof(et_g3c4_context_internal, p2g2_a2_read) ==
                   ET_G3C4_STAGED_AFTER_I1 &&
               sizeof(((et_g3c4_context_internal *)0)->p2g2_a2_read) == 32u,
               "G3-C4 call A2 read must precede staged A2 and occupy 32 bytes");
#define ET_G3C4_A2_STAGED_OFFSET (ET_G3C4_STAGED_AFTER_I1 + 32u)
#else
#define ET_G3C4_A2_STAGED_OFFSET ET_G3C4_STAGED_AFTER_I1
#endif
_Static_assert(offsetof(et_g3c4_context_internal, p2g2_a2_staged) ==
                   ET_G3C4_A2_STAGED_OFFSET &&
               sizeof(((et_g3c4_context_internal *)0)->p2g2_a2_staged) == 40u &&
               sizeof(et_g3c4_context_internal) == ET_G3C4_A2_STAGED_OFFSET + 40u,
               "G3-C4 call A2 staged must be the exact 40-byte private suffix");
#undef ET_G3C4_A2_STAGED_OFFSET
#undef ET_G3C4_STAGED_AFTER_I1
#undef ET_G3C4_STAGED_BASE_BYTES
#else
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
#if defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE) && \
    defined(ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE)
#define ET_G3C4_LEASE_BASE_BYTES 8704u
#elif defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE)
#define ET_G3C4_LEASE_BASE_BYTES 8696u
#elif defined(ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE)
#define ET_G3C4_LEASE_BASE_BYTES 6504u
#else
#define ET_G3C4_LEASE_BASE_BYTES 6496u
#endif
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
_Static_assert(offsetof(et_g3c4_context_internal, p2g2_i1_lease) ==
                   ET_G3C4_LEASE_BASE_BYTES &&
               sizeof(((et_g3c4_context_internal *)0)->p2g2_i1_lease) == 32u,
               "G3-C4 call I1 lease must precede A2 and occupy 32 bytes");
#define ET_G3C4_A2_READ_OFFSET (ET_G3C4_LEASE_BASE_BYTES + 32u)
#else
#define ET_G3C4_A2_READ_OFFSET ET_G3C4_LEASE_BASE_BYTES
#endif
_Static_assert(offsetof(et_g3c4_context_internal, p2g2_a2_read) ==
                   ET_G3C4_A2_READ_OFFSET &&
               sizeof(et_g3c4_context_internal) == ET_G3C4_A2_READ_OFFSET + 32u,
               "G3-C4 call A2 read must be the exact 32-byte private suffix");
#undef ET_G3C4_A2_READ_OFFSET
#undef ET_G3C4_LEASE_BASE_BYTES
#else
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
#if defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE) && \
    defined(ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE)
#define ET_G3C4_I1_LEASE_BASE_BYTES 8704u
#elif defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE)
#define ET_G3C4_I1_LEASE_BASE_BYTES 8696u
#elif defined(ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE)
#define ET_G3C4_I1_LEASE_BASE_BYTES 6504u
#else
#define ET_G3C4_I1_LEASE_BASE_BYTES 6496u
#endif
_Static_assert(offsetof(et_g3c4_context_internal, p2g2_i1_lease) ==
                   ET_G3C4_I1_LEASE_BASE_BYTES &&
               sizeof(et_g3c4_context_internal) ==
                   ET_G3C4_I1_LEASE_BASE_BYTES + 32u,
               "G3-C4 call I1 lease must be the exact 32-byte private suffix");
#undef ET_G3C4_I1_LEASE_BASE_BYTES
#elif defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE) && \
    defined(ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE)
_Static_assert(sizeof(et_g3c4_context_internal) == 8704u,
               "G3-C4 prefix/manual context must be 8704 bytes");
#elif defined(ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE)
_Static_assert(sizeof(et_g3c4_context_internal) == 8696u,
               "G3-C4 prefix context must be 8696 bytes");
#elif defined(ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE)
_Static_assert(sizeof(et_g3c4_context_internal) == 6504u,
               "G3-C4 manual-frame context must be 6504 bytes");
#elif defined(ET_G3C4_PREFILL3_PRIVATE)
_Static_assert(sizeof(et_g3c4_context_internal) == 6496u,
               "G3-C4 prefill3 context must be 6496 bytes");
#elif defined(ET_G3C4_TOKEN_FORWARD_PRIVATE)
_Static_assert(sizeof(et_g3c4_context_internal) == 1584u,
               "G3-C4 token-forward context must be 1584 bytes");
#elif defined(ET_G3C4_TOKEN_FRAME_PRIVATE)
_Static_assert(sizeof(et_g3c4_context_internal) == 1576u,
               "G3-C4 token-frame context must be 1576 bytes");
#else
_Static_assert(sizeof(et_g3c4_context_internal) == 1520u,
               "G3-C4 generator context must be 1520 bytes");
#endif
#endif
#endif
_Static_assert(sizeof(et_g3c4_rng_internal) == 64u,
               "G3-C4 RNG record must be 64 bytes");
#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
_Static_assert(sizeof(et_g3c4_input_internal) == 48u,
               "G3-C4 input record must be 48 bytes");
_Static_assert(offsetof(et_g3c4_input_internal, transport) == 0u,
               "G3-C4 input header must be first");
#endif
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
_Static_assert(sizeof(et_g3c4_output_internal) == 128u,
               "G3-C4 output record must be 128 bytes");
_Static_assert(offsetof(et_g3c4_output_internal, transport) == 0u,
               "G3-C4 output header must be first");
#endif
#if defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE)
_Static_assert(sizeof(et_g3c4_logits_internal) == 48u,
               "G3-C4 logits record must be 48 bytes");
_Static_assert(offsetof(et_g3c4_logits_internal, transport) == 0u,
               "G3-C4 logits header must be first");
#endif
#endif

void *et_g3c4_private_context_create_v1(void *candidate) {
  et_g3c4_model_owner_internal *owner;
  et_g3c4_context_internal *context;
  et_a2_kv_cache *cache = NULL;
  et_kernel_error error;
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(candidate, 0);
  if (owner == NULL) return NULL;
  if (owner->state != ET_G3C4_OWNER_SEALED || owner->active != NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
#ifdef ET_CPU4_TRAINING_PRIVATE
  if (!cpu4_context_available(owner)) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
#endif
  context = et_g3c4_context_allocate();
  if (context == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_create_v1(
              1u, 1u, 2u, 4u, 2u, &cache, &error),
          &error) != 0) {
    et_g3c4_error_state_internal first = et_g3c4_error_snapshot_internal();
    free(context);
    et_g3c4_error_restore_internal(first);
    return NULL;
  }
  ET_G3C4_CONTEXT_MAGIC_FIELD(context) = ET_G3C4_CONTEXT_MAGIC;
  ET_G3C4_CONTEXT_KIND_FIELD(context) = ET_G3C4_CONTEXT_KIND;
  ET_G3C4_CONTEXT_STATE(context) = ET_G3C4_CONTEXT_LIVE;
  ET_G3C4_CONTEXT_BUSY(context) = 0u;
  context->owner = owner;
  context->cache = cache;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  context->p2g2_a2_read.cache = cache;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  context->p2g2_a2_staged.cache = cache;
#endif
#ifdef ET_G3C4_GENERATOR_PRIVATE
  et_g3c4_enroll_context(context);
#else
#ifdef ET_CPU4_TRAINING_PRIVATE
  cpu4_context_published(owner);
#endif
  context->registry_next = et_g3c4_context_registry;
  et_g3c4_context_registry = context;
#endif
  return context;
}

int64_t et_g3c4_private_context_close_v1(void *candidate) {
  et_g3c4_context_internal *context;
  et_g3c4_model_owner_internal *owner;
  et_kernel_error error;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_context(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_GENERATOR_PRIVATE
  if (context->generator_kind != 0u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
#endif
  if (ET_G3C4_CONTEXT_STATE(context) == ET_G3C4_CONTEXT_DEAD) {
#ifdef ET_G3C4_ACTIVE_CALL_PRIVATE
    if (ET_G3C4_CONTEXT_BUSY(context) != ET_G3C4_CALL_IDLE ||
        context->call_kind != 0 ||
        context->budget != 0 || context->acquired_mask != 0u ||
        !et_g3c4_pins_idle(&context->pins))
      return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
#endif
    return 0;
  }
  if (ET_G3C4_CONTEXT_STATE(context) != ET_G3C4_CONTEXT_LIVE ||
      ET_G3C4_CONTEXT_BUSY(context) != 0u ||
      context->owner == NULL || context->cache == NULL)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#ifdef ET_G3C4_ACTIVE_CALL_PRIVATE
  if (context->call_kind != 0 || context->budget != 0 ||
      context->acquired_mask != 0u || !et_g3c4_pins_idle(&context->pins))
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
#endif
  owner = et_g3c4_admit_owner(context->owner, 0);
  if (owner == NULL) return et_g3c4_error_state.category;
  if (owner != context->owner || owner->state != ET_G3C4_OWNER_SEALED ||
      owner->active != NULL)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#ifdef ET_CPU4_TRAINING_PRIVATE
  if (cpu4_context_close_ready(owner)) return et_g3c4_error_state.category;
#endif
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_destroy_v1(&context->cache, &error), &error) != 0)
    return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  context->p2g2_a2_read.cache = NULL;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  context->p2g2_a2_staged.cache = NULL;
#endif
#ifdef ET_CPU4_TRAINING_PRIVATE
  owner->live_contexts--;
#endif
  context->owner = NULL;
  ET_G3C4_CONTEXT_STATE(context) = ET_G3C4_CONTEXT_DEAD;
  return 0;
}

#ifdef ET_G3C4_GENERATOR_PRIVATE
static int et_g3c4_positive_f32_bits(int64_t bits) {
  uint32_t value;
  if (bits < 0 || bits > (int64_t)UINT32_MAX) return 0;
  value = (uint32_t)bits;
  return (value & UINT32_C(0x80000000)) == 0u &&
         (value & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000) &&
         (value & UINT32_C(0x7fffffff)) != 0u;
}

static int et_g3c4_valid_generator_policy(
    int64_t mode, int64_t temperature_bits, int64_t k,
    int64_t p_bits, int64_t max_new, int64_t eos) {
  if ((mode != 0 && mode != 1) ||
      !et_g3c4_positive_f32_bits(temperature_bits) ||
      !et_g3c4_positive_f32_bits(p_bits) ||
      (uint32_t)p_bits > UINT32_C(0x3f800000) ||
      k < 1 || k > 256 || max_new < 0 ||
      max_new > ET_G3C4_PRIVATE_MAX_NEW ||
      eos < -1 || eos > 255)
    return 0;
  if (mode == 0 &&
      (temperature_bits != INT64_C(0x3f800000) || k != 256 ||
       p_bits != INT64_C(0x3f800000)))
    return 0;
  return 1;
}

void *et_g3c4_private_rng_seed_v1(int64_t seed) {
  et_g3c4_rng_internal *rng;
  et_g3c4_error_reset_internal();
  if (seed < 0) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return NULL;
  }
  rng = et_g3c4_rng_allocate();
  if (rng == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  rng->transport.magic = ET_G3C4_RNG_MAGIC;
  rng->transport.kind = ET_G3C4_RNG_KIND;
  rng->transport.state = ET_G3C4_CONTEXT_LIVE;
  rng->words[0] = 1;
  rng->words[1] = seed;
  et_g3c4_enroll_rng(rng);
  return rng;
}

void *et_g3c4_private_rng_clone_v1(void *candidate) {
  et_g3c4_rng_internal *source;
  et_g3c4_rng_internal *clone;
  et_g3c4_error_reset_internal();
  source = et_g3c4_admit_rng(candidate, 0);
  if (source == NULL) return NULL;
  clone = et_g3c4_rng_allocate();
  if (clone == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  clone->transport.magic = ET_G3C4_RNG_MAGIC;
  clone->transport.kind = ET_G3C4_RNG_KIND;
  clone->transport.state = ET_G3C4_CONTEXT_LIVE;
  memcpy(clone->words, source->words, sizeof(clone->words));
  et_g3c4_enroll_rng(clone);
  return clone;
}

int64_t et_g3c4_private_rng_word_v1(void *candidate, int64_t index) {
  et_g3c4_rng_internal *rng;
  et_g3c4_error_reset_internal();
  rng = et_g3c4_admit_rng(candidate, 0);
  if (rng == NULL) return 0;
  if (index < 0 || index >= 4) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return 0;
  }
  return rng->words[index];
}

int64_t et_g3c4_private_rng_release_v1(void *candidate) {
  et_g3c4_rng_internal *rng;
  et_g3c4_error_reset_internal();
  rng = et_g3c4_admit_rng(candidate, 1);
  if (rng == NULL) return et_g3c4_error_state.category;
  if (rng->transport.state == ET_G3C4_CONTEXT_DEAD) return 0;
  memset(rng->words, 0, sizeof(rng->words));
  rng->transport.state = ET_G3C4_CONTEXT_DEAD;
  return 0;
}

#ifdef ET_G3C4_PROMPT_T1_BORROW_PRIVATE
#ifndef ET_G3C4_T1_I1_EXACT_PAIR_PRIVATE
static int64_t et_g3c4_capture_t1_shell(int64_t status) {
  switch (status) {
    case ET_T1_I64_SHELL_STATUS_INVALID_ARGUMENT:
      return et_g3c4_fail(
          ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    case ET_T1_I64_SHELL_STATUS_INVALID_STATE:
      return et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    case ET_T1_I64_SHELL_STATUS_RANGE:
      return et_g3c4_fail(
          ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
    case ET_T1_I64_SHELL_STATUS_ALLOCATION_FAILED:
      return et_g3c4_fail(
          ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    default:
      return et_g3c4_fail(
          ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  }
}
#endif

static void et_g3c4_input_cleanup_unpublished(
    et_g3c4_input_internal *input) {
  if (input == NULL) return;
  if (input->tensor != NULL) {
    et_i64_tensor_error error;
    if (et_i64_tensor_destroy_v1(&input->tensor, &error) != 0) abort();
  }
  free(input);
}

static void *et_g3c4_input_from_t1_internal(void *sealed_t1,
                                             int require_p2) {
  int64_t words[2] = {0, 0};
  int64_t length;
  int64_t status;
  uint64_t shape[2];
  et_g3c4_input_internal *input;
  et_i64_tensor_error error;
  et_g3c4_error_reset_internal();

#ifdef ET_G3C4_T1_I1_EXACT_PAIR_PRIVATE
  status = et_t1_i64_shell_private_c4_read_v1(sealed_t1, words);
  if (status != ET_T1_C4_READ_OK) {
    if (status == ET_T1_C4_READ_INVALID_ARGUMENT)
      (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    else if (status == ET_T1_C4_READ_INVALID_STATE)
      (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    else
      (void)et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
    return NULL;
  }
  length = et_t1_i64_shell_length_v1(sealed_t1);
#else
  length = et_t1_i64_shell_length_v1(sealed_t1);
  status = et_t1_i64_shell_last_status_v1();
  if (status != ET_T1_I64_SHELL_STATUS_OK) {
    (void)et_g3c4_capture_t1_shell(status);
    return NULL;
  }
  if (length != 1 && length != 2) {
    (void)et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
    return NULL;
  }
  for (int64_t index = 0; index < length; index++) {
    words[index] = et_t1_i64_shell_read_v1(sealed_t1, index);
    status = et_t1_i64_shell_last_status_v1();
    if (status != ET_T1_I64_SHELL_STATUS_OK) {
      (void)et_g3c4_capture_t1_shell(status);
      return NULL;
    }
    if (words[index] < 0 || words[index] > 255) {
      (void)et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
      return NULL;
    }
  }
#endif

  if (require_p2 && length != 2) {
    (void)et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
    return NULL;
  }

  input = et_g3c4_input_allocate();
  if (input == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  shape[0] = 1u;
  shape[1] = (uint64_t)length;
  if (et_g3c4_capture_i64(
          et_i64_tensor_create_v1(2u, shape, &input->tensor, &error),
          &error) != 0) {
    et_g3c4_error_state_internal first =
        et_g3c4_error_snapshot_internal();
    et_g3c4_input_cleanup_unpublished(input);
    et_g3c4_error_restore_internal(first);
    return NULL;
  }
  if (et_g3c4_capture_i64(
          et_i64_tensor_copy_from_v1(
              input->tensor, words, (size_t)length, &error),
          &error) != 0) {
    et_g3c4_error_state_internal first =
        et_g3c4_error_snapshot_internal();
    et_g3c4_input_cleanup_unpublished(input);
    et_g3c4_error_restore_internal(first);
    return NULL;
  }
  input->transport.magic = ET_G3C4_INPUT_MAGIC;
  input->transport.kind = ET_G3C4_INPUT_KIND;
  input->transport.state = ET_G3C4_CONTEXT_LIVE;
  input->length = length;
  et_g3c4_enroll_input(input);
  return input;
}

void *et_g3c4_private_input_from_t1_v1(void *sealed_t1) {
  return et_g3c4_input_from_t1_internal(sealed_t1, 0);
}

#ifdef ET_G3C4_T1_I1_EXACT_PAIR_PRIVATE
void *et_g3c4_private_input_from_t1_p2_v1(void *sealed_t1) {
  return et_g3c4_input_from_t1_internal(sealed_t1, 1);
}
#endif

int64_t et_g3c4_private_tensor_release_v1(void *candidate) {
  et_g3c4_input_internal *input;
  et_i64_tensor_error error;
  et_g3c4_error_reset_internal();
#if defined(ET_G3C4_LOGITS_RESERVATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE)
  {
    et_g3c4_transport_header_internal *header;
    for (header = et_g3c4_transport_registry;
         header != NULL && (void *)header != candidate;
         header = header->registry_next) {}
    if (header != NULL && header->kind == ET_G3C4_LOGITS_KIND) {
      et_g3c4_logits_internal *logits =
          et_g3c4_admit_logits(candidate, 1);
      et_f32_tensor_error f32_error;
      if (logits == NULL) return et_g3c4_error_state.category;
      if (logits->transport.state == ET_G3C4_CONTEXT_DEAD) return 0;
      if (et_g3c4_capture_f32(
              et_f32_tensor_destroy_v1(&logits->tensor, &f32_error),
              &f32_error) != 0)
        return et_g3c4_error_state.category;
      logits->parent_ctx = NULL;
      logits->transport.state = ET_G3C4_CONTEXT_DEAD;
      return 0;
    }
  }
#endif
  input = et_g3c4_admit_input(candidate, 1);
  if (input == NULL) return et_g3c4_error_state.category;
  if (input->transport.state == ET_G3C4_CONTEXT_DEAD) return 0;
  if (et_g3c4_capture_i64(
          et_i64_tensor_destroy_v1(&input->tensor, &error), &error) != 0)
    return et_g3c4_error_state.category;
  input->length = 0;
  input->transport.state = ET_G3C4_CONTEXT_DEAD;
  return 0;
}
#endif

static void *et_g3c4_generator_create(
    et_g3c4_model_owner_internal *owner, const int64_t rng_words[4],
    int64_t mode, int64_t temperature_bits, int64_t k,
    int64_t p_bits, int64_t max_new, int64_t eos) {
  et_g3c4_context_internal *context;
  et_a2_kv_cache *cache = NULL;
  et_kernel_error error;
#ifdef ET_CPU4_TRAINING_PRIVATE
  if (!cpu4_context_available(owner)) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
#endif
#ifdef ET_G3C4_PROVIDER_ROUTES_PRIVATE
  et_kernel_runtime *forward_runtime = NULL;
  et_kernel_runtime *sampler_runtime = NULL;
#endif
  if (!et_g3c4_valid_generator_policy(
          mode, temperature_bits, k, p_bits, max_new, eos)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return NULL;
  }
#ifdef ET_G3C4_PROVIDER_ROUTES_PRIVATE
  if (et_g3c4_stage_provider_routes(
          et_g3c4_kernel_provider_v1(), et_g3s_kernel_provider_v1(),
          &forward_runtime, &sampler_runtime) != 0)
    return NULL;
#endif
  context = et_g3c4_context_allocate();
  if (context == NULL) {
#ifdef ET_G3C4_PROVIDER_ROUTES_PRIVATE
    et_g3c4_abort_staged_routes(forward_runtime, sampler_runtime);
#endif
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_create_v1(
              1u, 1u, 2u, 4u, 2u, &cache, &error),
          &error) != 0) {
    et_g3c4_error_state_internal first = et_g3c4_error_snapshot_internal();
    free(context);
#ifdef ET_G3C4_PROVIDER_ROUTES_PRIVATE
    et_g3c4_abort_staged_routes(forward_runtime, sampler_runtime);
#endif
    et_g3c4_error_restore_internal(first);
    return NULL;
  }
  context->transport.magic = ET_G3C4_CONTEXT_MAGIC;
  context->transport.kind = ET_G3C4_CONTEXT_KIND;
  context->transport.state = ET_G3C4_CONTEXT_LIVE;
  context->transport.busy = ET_G3C4_CALL_IDLE;
  context->owner = owner;
  context->cache = cache;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  context->p2g2_a2_read.cache = cache;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  context->p2g2_a2_staged.cache = cache;
#endif
  context->generator_kind = 1u;
  context->generator_ready = 1u;
  context->generator_policy[0] = mode;
  context->generator_policy[1] = temperature_bits;
  context->generator_policy[2] = k;
  context->generator_policy[3] = p_bits;
  context->generator_policy[4] = max_new;
  context->generator_policy[5] = eos;
  memcpy(context->generator_rng_words, rng_words,
         sizeof(context->generator_rng_words));
#ifdef ET_G3C4_PROVIDER_ROUTES_PRIVATE
  et_g3c4_forward_runtime = forward_runtime;
  et_g3c4_sampler_runtime = sampler_runtime;
#endif
  et_g3c4_enroll_context(context);
  return context;
}

void *et_g3c4_private_generator_seed_v1(
    void *candidate, int64_t seed, int64_t mode,
    int64_t temperature_bits, int64_t k, int64_t p_bits,
    int64_t max_new, int64_t eos) {
  et_g3c4_model_owner_internal *owner;
  int64_t rng_words[4] = {1, seed, 0, 0};
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(candidate, 0);
  if (owner == NULL) return NULL;
  if (owner->state != ET_G3C4_OWNER_SEALED || owner->active != NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  if (seed < 0) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return NULL;
  }
  return et_g3c4_generator_create(
      owner, rng_words, mode, temperature_bits, k, p_bits, max_new, eos);
}

void *et_g3c4_private_generator_rng_v1(
    void *candidate, void *rng_candidate, int64_t mode,
    int64_t temperature_bits, int64_t k, int64_t p_bits,
    int64_t max_new, int64_t eos) {
  et_g3c4_model_owner_internal *owner;
  et_g3c4_rng_internal *rng;
  int64_t rng_words[4];
  et_g3c4_error_reset_internal();
  owner = et_g3c4_admit_owner(candidate, 0);
  if (owner == NULL) return NULL;
  if (owner->state != ET_G3C4_OWNER_SEALED || owner->active != NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  rng = et_g3c4_admit_rng(rng_candidate, 0);
  if (rng == NULL) return NULL;
  if (rng->words[0] != 1 || rng->words[1] < 0) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  memcpy(rng_words, rng->words, sizeof(rng_words));
  return et_g3c4_generator_create(
      owner, rng_words, mode, temperature_bits, k, p_bits, max_new, eos);
}

static int et_g3c4_generator_dead_exact(
    const et_g3c4_context_internal *context) {
  return ET_G3C4_CONTEXT_BUSY(context) == ET_G3C4_CALL_IDLE &&
         context->owner == NULL && context->cache == NULL &&
         context->generator_ready == 0u &&
         context->call_kind == 0 && context->budget == 0 &&
         context->acquired_mask == 0u &&
         et_g3c4_pins_idle(&context->pins) &&
         et_g3c4_zero_i64_words(context->generator_policy, 6u) &&
         et_g3c4_zero_i64_words(context->generator_rng_words, 4u)
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
         && context->p2g2_a2_read.output == NULL &&
         context->p2g2_a2_read.borrow == NULL && context->p2g2_a2_read.used == 0u
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
         && context->p2g2_a2_staged.output == NULL &&
         context->p2g2_a2_staged.cache == NULL &&
         context->p2g2_a2_staged.transaction == NULL &&
         context->p2g2_a2_staged.view == NULL &&
         context->p2g2_a2_staged.used == 0u
#endif
#ifdef ET_G3C4_PREFILL3_PRIVATE
         && et_g3c4_prefill_binding_valid(context) &&
         context->prefill_binding_ready == 0u
#endif
#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
         && et_g3c4_token_frame_idle(context)
#endif
#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
         && context->manual_frame == NULL
#endif
         ;
}

int64_t et_g3c4_private_generator_close_v1(void *candidate) {
  et_g3c4_context_internal *context;
  et_g3c4_model_owner_internal *owner;
  et_kernel_error error;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_context(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (context->generator_kind != 1u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (ET_G3C4_CONTEXT_STATE(context) == ET_G3C4_CONTEXT_DEAD) {
    if (!et_g3c4_generator_dead_exact(context))
      return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return 0;
  }
  if (ET_G3C4_CONTEXT_STATE(context) != ET_G3C4_CONTEXT_LIVE ||
      ET_G3C4_CONTEXT_BUSY(context) != ET_G3C4_CALL_IDLE ||
      context->generator_ready != 1u || context->owner == NULL ||
      context->cache == NULL)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (context->call_kind != 0 || context->budget != 0 ||
      context->acquired_mask != 0u || !et_g3c4_pins_idle(&context->pins) ||
#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
      !et_g3c4_token_frame_idle(context) ||
#endif
      !et_g3c4_valid_generator_policy(
          context->generator_policy[0], context->generator_policy[1],
          context->generator_policy[2], context->generator_policy[3],
          context->generator_policy[4], context->generator_policy[5]) ||
      context->generator_rng_words[0] != 1 ||
      context->generator_rng_words[1] < 0)
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  owner = et_g3c4_admit_owner(context->owner, 0);
  if (owner == NULL) return et_g3c4_error_state.category;
  if (owner != context->owner || owner->state != ET_G3C4_OWNER_SEALED ||
      owner->active != NULL)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#ifdef ET_CPU4_TRAINING_PRIVATE
  if (cpu4_context_close_ready(owner)) return et_g3c4_error_state.category;
#endif
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_destroy_v1(&context->cache, &error), &error) != 0)
    return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  context->p2g2_a2_read.cache = NULL;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  context->p2g2_a2_staged.cache = NULL;
#endif
  memset(context->generator_policy, 0, sizeof(context->generator_policy));
  memset(context->generator_rng_words, 0,
         sizeof(context->generator_rng_words));
#ifdef ET_G3C4_PREFILL3_PRIVATE
  et_g3c4_prefill_binding_clear(context);
#endif
  context->generator_ready = 0u;
#ifdef ET_CPU4_TRAINING_PRIVATE
  owner->live_contexts--;
#endif
  context->owner = NULL;
  ET_G3C4_CONTEXT_STATE(context) = ET_G3C4_CONTEXT_DEAD;
  return 0;
}
#endif

#ifdef ET_G3C4_ACTIVE_CALL_PRIVATE
static int et_g3c4_valid_call_tuple(int64_t call_kind, int64_t budget) {
  return (call_kind == 0 && budget == 0) ||
         (call_kind == 1 && budget == 0) ||
         (call_kind == 2 &&
          (budget == 0 || budget == 1
#ifdef ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE
           || budget == 2
#endif
          ));
}

static int et_g3c4_pins_idle(
    const et_g3c4_model_pins_internal *pins) {
  size_t index;
  if (pins->self != NULL || pins->held_mask != 0u) return 0;
  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &pins->views[index];
    if (pins->parameters[index] != NULL || pins->identities[index] != NULL ||
        pins->values[index] != NULL || view->struct_size != 0u ||
        view->data != NULL || view->byte_length != 0u ||
        view->dtype != NULL || view->device != NULL || view->layout != 0u ||
        view->offset_bytes != 0u || view->rank != 0u || view->shape != NULL)
      return 0;
  }
  return 1;
}

static int64_t et_g3c4_cache_idle_preflight(
    et_g3c4_context_internal *context) {
  et_a2_kv_cache_read_borrow *borrow = NULL;
  et_kernel_error error;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_read_borrow_begin_v1(
              context->cache, &borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
  return 0;
}

static et_g3c4_context_internal *et_g3c4_admit_idle_call(
    void *candidate) {
  et_g3c4_context_internal *context = et_g3c4_admit_context(candidate);
  et_g3c4_model_owner_internal *model;
  if (context == NULL) return NULL;
  if (ET_G3C4_CONTEXT_STATE(context) != ET_G3C4_CONTEXT_LIVE ||
      context->owner == NULL || context->cache == NULL ||
      ET_G3C4_CONTEXT_BUSY(context) != ET_G3C4_CALL_IDLE) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
#ifdef ET_G3C4_GENERATOR_PRIVATE
  if (context->generator_kind != 1u || context->generator_ready != 1u) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
#endif
  model = et_g3c4_admit_owner(context->owner, 0);
  if (model == NULL) return NULL;
  if (model->state != ET_G3C4_OWNER_SEALED || model->active != NULL) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  if (context->acquired_mask != 0u || context->call_kind != 0 ||
      context->budget != 0 || !et_g3c4_pins_idle(&context->pins)
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
      || context->p2g2_i1_lease.output != NULL ||
      context->p2g2_i1_lease.ids != NULL ||
      context->p2g2_i1_lease.borrow != NULL || context->p2g2_i1_lease.used != 0u
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
      || context->p2g2_a2_read.output != NULL ||
      context->p2g2_a2_read.borrow != NULL || context->p2g2_a2_read.used != 0u
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
      || context->p2g2_a2_staged.output != NULL ||
      context->p2g2_a2_staged.transaction != NULL ||
      context->p2g2_a2_staged.view != NULL ||
      context->p2g2_a2_staged.used != 0u
#endif
#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
      || !et_g3c4_token_frame_idle(context)
#endif
#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
      || context->manual_frame != NULL
#endif
      ) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  return context;
}

static et_g3c4_context_internal *et_g3c4_admit_active_call(
    void *candidate) {
  et_g3c4_context_internal *context = et_g3c4_admit_context(candidate);
  et_g3c4_model_owner_internal *model;
  et_f32_tensor_error error;
  if (context == NULL) return NULL;
  if (ET_G3C4_CONTEXT_STATE(context) != ET_G3C4_CONTEXT_LIVE ||
      context->owner == NULL || context->cache == NULL ||
      ET_G3C4_CONTEXT_BUSY(context) != ET_G3C4_CALL_ACTIVE) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
#ifdef ET_G3C4_GENERATOR_PRIVATE
  if (context->generator_kind != 1u || context->generator_ready != 1u) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
#endif
  model = et_g3c4_admit_owner(context->owner, 0);
  if (model == NULL) return NULL;
  if (model->state != ET_G3C4_OWNER_SEALED || model->active != context) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  if (context->acquired_mask != ET_G3C4_ACQUIRED_FULL ||
      !et_g3c4_valid_call_tuple(context->call_kind, context->budget) ||
      context->pins.self != &context->pins ||
      context->pins.held_mask != UINT16_C(0x3fff)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  if (et_g3c4_capture_f32(
          et_g3c4_model_pins_check_internal(&context->pins, &error),
          &error) != 0)
    return NULL;
  return context;
}

#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
/* A committed-read lease belongs to the cache observed by this exact call.
 * A2 must report its genuine held-lease error before any mutation. */
static int64_t et_g3c4_p2g2_a2_read_transition_preflight(
    et_g3c4_context_internal *context) {
  if (context->p2g2_a2_read.cache != context->cache)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
  if (context->p2g2_a2_read.borrow == NULL) return 0;
  if (context->budget != 2)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
  et_g3c4_output_internal *pending = NULL;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL || context->p2g2_a2_read.output != pending)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
  if (et_g3c4_cache_idle_preflight(context) != 0)
    return et_g3c4_error_state.category;
  return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
}
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
/* A staged-view lease belongs to the READY transaction of this exact call.
 * A2 must report its genuine held-lease error before any mutation. */
static int64_t et_g3c4_p2g2_a2_staged_transition_preflight(
    et_g3c4_context_internal *context) {
  if (context->p2g2_a2_staged.cache != context->cache)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
  if ((context->p2g2_a2_staged.view != NULL ||
       context->p2g2_a2_staged.transaction != NULL) &&
      context->budget != 2)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
  if (context->budget == 2 &&
      context->p2g2_a2_staged.transaction != context->token_frame_transaction)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
  if (context->p2g2_a2_staged.view == NULL) return 0;
  if (context->call_kind != 2 || context->generator_policy[4] != 2 ||
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY ||
      context->p2g2_a2_staged.transaction == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
  et_g3c4_output_internal *pending = NULL;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL || context->p2g2_a2_staged.output != pending)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
  et_a2_kv_cache_transaction_view *probe = NULL;
  et_kernel_error error;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_begin_v1(
              context->p2g2_a2_staged.transaction, 0u, &probe, &error),
          &error) != 0)
    return et_g3c4_error_state.category;
  if (et_a2_kv_cache_transaction_view_end_v1(&probe, &error) != 0) abort();
  return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
}
#endif
static void et_g3c4_output_cleanup_unpublished(
    et_g3c4_output_internal *output) {
  if (output == NULL) return;
  if (output->ids != NULL) {
    et_i64_tensor_error error;
    if (et_i64_tensor_destroy_v1(&output->ids, &error) != 0) abort();
  }
  free(output);
}

static int64_t et_g3c4_output_discard_preflight(
    et_g3c4_output_internal *output) {
  et_i64_tensor_error error;
  if (output->transport.state != 0u || output->parent_ctx == NULL ||
      output->ids == NULL)
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
  if (output->generated_length == 2) {
    const et_g3c4_context_internal *context =
        et_g3c4_admit_context(output->parent_ctx);
    if (context == NULL) return et_g3c4_error_state.category;
    if (context->p2g2_i1_lease.borrow != NULL &&
        (context->p2g2_i1_lease.output != output ||
         context->p2g2_i1_lease.ids != output->ids))
      return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
  }
#endif
  if (et_g3c4_capture_i64(
          et_m3_private_i64_unborrowed_v1(output->ids, &error), &error) != 0)
    return et_g3c4_error_state.category;
  return 0;
}

static int64_t et_g3c4_output_discard_pending(
    et_g3c4_output_internal *output) {
  et_i64_tensor_error error;
  if (et_g3c4_output_discard_preflight(output) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_i64(
          et_i64_tensor_destroy_v1(&output->ids, &error), &error) != 0)
    return et_g3c4_error_state.category;
  output->parent_ctx = NULL;
  output->prompt_length = 0;
  output->generated_length = 0;
  output->length = 0;
  output->cache_length = 0;
  memset(output->rng, 0, sizeof(output->rng));
  output->numeric_ready = 0u;
  output->ids_copied = 0u;
  output->text_ready = 0u;
  output->transport.state = ET_G3C4_CONTEXT_DEAD;
  return 0;
}

void *et_g3c4_private_output_reserve_v1(
    void *context_candidate, int64_t prompt_length) {
  et_g3c4_context_internal *context;
  et_g3c4_output_internal *pending = NULL;
  et_g3c4_output_internal *output;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  uint64_t ids_shape[1];

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return NULL;
  if (context->call_kind != 2 ||
      (context->budget != 0 && context->budget != 1
#ifdef ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE
       && context->budget != 2
#endif
       )) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  if ((prompt_length != 1 && prompt_length != 2) ||
      (prompt_length + context->budget > ET_G3C4_PENDING_TOTAL_LIMIT &&
       !ET_G3C4_P2_G2_TUPLE(prompt_length, context->budget)) ||
      (context->budget == 2 &&
       !ET_G3C4_P2_G2_TUPLE(prompt_length, context->budget))) {
    (void)et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
    return NULL;
  }
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return NULL;
  if (pending != NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  output = et_g3c4_output_allocate();
  if (output == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  ids_shape[0] = (uint64_t)context->budget;
  if (et_g3c4_capture_i64(
          et_i64_tensor_create_v1(
              1u, ids_shape, &output->ids, &error), &error) != 0) {
    first = et_g3c4_error_snapshot_internal();
    et_g3c4_output_cleanup_unpublished(output);
    et_g3c4_error_restore_internal(first);
    return NULL;
  }
  output->transport.magic = ET_G3C4_OUTPUT_MAGIC;
  output->transport.kind = ET_G3C4_OUTPUT_KIND;
  output->transport.state = 0u;
  output->parent_ctx = context;
  output->prompt_length = prompt_length;
  output->generated_length = context->budget;
  et_g3c4_enroll_output(output);
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
  /* The first exact reservation is the native identity for this call. */
  if (ET_G3C4_P2_G2_TUPLE(prompt_length, context->budget) &&
      context->p2g2_i1_lease.output == NULL) {
    context->p2g2_i1_lease.output = output;
    context->p2g2_i1_lease.ids = output->ids;
  }
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (ET_G3C4_P2_G2_TUPLE(prompt_length, context->budget) &&
      context->p2g2_a2_read.output == NULL)
    context->p2g2_a2_read.output = output;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (ET_G3C4_P2_G2_TUPLE(prompt_length, context->budget) &&
      context->p2g2_a2_staged.output == NULL)
    context->p2g2_a2_staged.output = output;
#endif
  return output;
}

#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
static et_g3c4_context_internal *et_g3c4_p2g2_a2_read_admit(
    void *context_candidate, void *output_candidate) {
  et_g3c4_context_internal *context =
      et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return NULL;
  if (context->call_kind != 2 || context->budget != 2 ||
      context->generator_policy[4] != 2 || !et_g3c4_token_frame_idle(context)) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  et_g3c4_output_internal *output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return NULL;
  et_g3c4_output_internal *pending = NULL;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0) return NULL;
  if (pending != output || context->p2g2_a2_read.output != output ||
      !ET_G3C4_P2_G2_TUPLE(output->prompt_length, output->generated_length) ||
      output->numeric_ready != 0u) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  return context;
}

static inline __attribute__((unused)) int64_t
et_g3c4_p2g2_a2_read_begin(void *context_candidate, void *output_candidate) {
  et_g3c4_error_reset_internal();
  et_g3c4_context_internal *context =
      et_g3c4_p2g2_a2_read_admit(context_candidate, output_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (context->p2g2_a2_read.used != 0u ||
      context->p2g2_a2_read.borrow != NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  et_kernel_error error;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_read_borrow_begin_v1(
          context->p2g2_a2_read.cache,
          &context->p2g2_a2_read.borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  context->p2g2_a2_read.used = 1u;
  return 0;
}

static inline __attribute__((unused)) int64_t
et_g3c4_p2g2_a2_read_end(void *context_candidate, void *output_candidate) {
  et_g3c4_error_reset_internal();
  et_g3c4_context_internal *context =
      et_g3c4_p2g2_a2_read_admit(context_candidate, output_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (context->p2g2_a2_read.used != 1u ||
      context->p2g2_a2_read.borrow == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  et_kernel_error error;
  if (et_a2_kv_cache_read_borrow_end_v1(
          &context->p2g2_a2_read.borrow, &error) != 0)
    abort();
  return 0;
}
#endif

#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
static et_g3c4_context_internal *et_g3c4_p2g2_a2_staged_admit(
    void *context_candidate, void *output_candidate) {
  et_g3c4_context_internal *context =
      et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return NULL;
  if (context->call_kind != 2 || context->budget != 2 ||
      context->generator_policy[4] != 2 ||
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY ||
      context->token_frame_transaction == NULL ||
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
      (context->p2g2_second_frame == 0u ? context->token_frame_position != 2
                                        : context->token_frame_position != 3)
#else
      context->token_frame_position != 2
#endif
      ) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  if (context->p2g2_a2_staged.transaction == NULL ||
      context->p2g2_a2_staged.transaction !=
          context->token_frame_transaction) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  et_g3c4_output_internal *output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return NULL;
  et_g3c4_output_internal *pending = NULL;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0) return NULL;
  if (pending != output || context->p2g2_a2_staged.output != output ||
      !ET_G3C4_P2_G2_TUPLE(output->prompt_length, output->generated_length) ||
      output->numeric_ready != 0u) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  return context;
}

static inline __attribute__((unused)) int64_t
et_g3c4_p2g2_a2_staged_begin(void *context_candidate, void *output_candidate) {
  et_g3c4_error_reset_internal();
  et_g3c4_context_internal *context =
      et_g3c4_p2g2_a2_staged_admit(context_candidate, output_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (context->p2g2_a2_staged.used != 0u ||
      context->p2g2_a2_staged.view != NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  et_kernel_error error;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_begin_v1(
          context->p2g2_a2_staged.transaction, 0u,
          &context->p2g2_a2_staged.view, &error), &error) != 0)
    return et_g3c4_error_state.category;
  context->p2g2_a2_staged.used = 1u;
  return 0;
}

static inline __attribute__((unused)) int64_t
et_g3c4_p2g2_a2_staged_end(void *context_candidate, void *output_candidate) {
  et_g3c4_error_reset_internal();
  et_g3c4_context_internal *context =
      et_g3c4_p2g2_a2_staged_admit(context_candidate, output_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (context->p2g2_a2_staged.used != 1u ||
      context->p2g2_a2_staged.view == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  et_kernel_error error;
  if (et_a2_kv_cache_transaction_view_end_v1(
          &context->p2g2_a2_staged.view, &error) != 0)
    abort();
  return 0;
}
#endif

#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
/* The original pending output is the per-call identity, even when
 * another call reuses the same context. */
static inline et_g3c4_context_internal *et_g3c4_p2g2_call_i1_lease_admit(
    void *context_candidate, void *output_candidate) {
  et_g3c4_context_internal *context;
  et_g3c4_output_internal *output, *pending = NULL;
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return NULL;
  if (context->call_kind != 2 || context->budget != 2 ||
      context->generator_policy[4] != 2) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return NULL;
  if (output->transport.state != 0u ||
      !ET_G3C4_P2_G2_TUPLE(output->prompt_length, output->generated_length) ||
      output->numeric_ready != 0u) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  if (et_g3c4_pending_output_lookup(context, &pending) != 0) return NULL;
  if (pending != output || context->p2g2_i1_lease.output != output ||
      output->ids != context->p2g2_i1_lease.ids) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  return context;
}

static inline __attribute__((unused)) int64_t
et_g3c4_p2g2_call_i1_lease_begin(
    void *context_candidate, void *output_candidate) {
  et_i64_tensor_error error;
  et_g3c4_context_internal *context;
  et_g3c4_error_reset_internal();
  context = et_g3c4_p2g2_call_i1_lease_admit(context_candidate, output_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (context->p2g2_i1_lease.used != 0u ||
      context->p2g2_i1_lease.borrow != NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_begin_v1(
          context->p2g2_i1_lease.ids,
          &context->p2g2_i1_lease.borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  context->p2g2_i1_lease.used = 1u;
  return 0;
}

static inline __attribute__((unused)) int64_t
et_g3c4_p2g2_call_i1_lease_end(
    void *context_candidate, void *output_candidate) {
  et_i64_tensor_error error;
  et_g3c4_context_internal *context;
  et_g3c4_error_reset_internal();
  context = et_g3c4_p2g2_call_i1_lease_admit(context_candidate, output_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (context->p2g2_i1_lease.used != 1u ||
      context->p2g2_i1_lease.borrow == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_i64_tensor_borrow_end_v1(&context->p2g2_i1_lease.borrow, &error) != 0)
    abort();
  return 0;
}

#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
static int64_t et_g3c4_p2g2_i1_publication_preflight(
    et_g3c4_context_internal *context, et_g3c4_output_internal *output) {
  et_g3c4_output_internal *pending = NULL;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending != output || context->p2g2_i1_lease.output != output ||
      context->p2g2_i1_lease.ids != output->ids)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
  /* Use the existing no-mutation lease probe to preserve the I1 error. */
  if (et_g3c4_output_discard_preflight(output) != 0)
    return et_g3c4_error_state.category;
  if (context->p2g2_i1_lease.borrow != NULL)
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  return 0;
}
#endif
#endif

int64_t et_g3c4_private_output_release_v1(void *candidate) {
  et_g3c4_output_internal *output;
  et_g3c4_error_reset_internal();
  output = et_g3c4_admit_output(candidate, 1);
  if (output == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  /* Recognize the original reservation before using its mutable parent or
   * tuple. A replacement may be discarded but cannot inherit this lease. */
  for (et_g3c4_transport_header_internal *entry = et_g3c4_transport_registry;
       entry != NULL; entry = entry->registry_next) {
    if (entry->kind != ET_G3C4_CONTEXT_KIND) continue;
    et_g3c4_context_internal *owner = (et_g3c4_context_internal *)entry;
    if (owner->p2g2_a2_read.output != output) continue;
    if ((output->transport.state == 0u && output->parent_ctx != owner) ||
        (owner->p2g2_a2_read.borrow != NULL &&
         (owner->budget != 2 || output->transport.state != 0u)))
      return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
    if (owner->p2g2_a2_read.borrow != NULL)
      return et_g3c4_p2g2_a2_read_transition_preflight(owner);
    break;
  }
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  /* Recognize the original reservation before using its mutable parent or
   * tuple. A replacement may be discarded but cannot inherit this lease. */
  for (et_g3c4_transport_header_internal *entry = et_g3c4_transport_registry;
       entry != NULL; entry = entry->registry_next) {
    if (entry->kind != ET_G3C4_CONTEXT_KIND) continue;
    et_g3c4_context_internal *owner = (et_g3c4_context_internal *)entry;
    if (owner->p2g2_a2_staged.output != output) continue;
    if ((output->transport.state == 0u && output->parent_ctx != owner) ||
        (owner->p2g2_a2_staged.view != NULL &&
         (owner->budget != 2 || output->transport.state != 0u)))
      return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
    if (owner->p2g2_a2_staged.view != NULL)
      return et_g3c4_p2g2_a2_staged_transition_preflight(owner);
    break;
  }
#endif
  if (output->transport.state == ET_G3C4_CONTEXT_DEAD) return 0;
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  if (output->transport.state == ET_G3C4_OUTPUT_PUBLISHED) {
    et_i64_tensor_error error;
    if (et_g3c4_capture_i64(
            et_m3_private_i64_unborrowed_v1(output->ids, &error),
            &error) != 0)
      return et_g3c4_error_state.category;
    if (et_i64_tensor_destroy_v1(&output->ids, &error) != 0) abort();
    output->parent_ctx = NULL;
    output->prompt_length = output->generated_length = 0;
    output->length = output->cache_length = 0;
    memset(output->rng, 0, sizeof(output->rng));
    output->numeric_ready = output->ids_copied = output->text_ready = 0u;
    output->transport.state = ET_G3C4_CONTEXT_DEAD;
    return 0;
  }
#endif
#ifdef ET_G3C4_P2_G2_TERMINAL_PRIVATE
  if (output->transport.state == ET_G3C4_OUTPUT_TERMINAL) {
    et_i64_tensor_error error;
    if (et_g3c4_capture_i64(
            et_m3_private_i64_unborrowed_v1(output->ids, &error),
            &error) != 0)
      return et_g3c4_error_state.category;
    if (et_i64_tensor_destroy_v1(&output->ids, &error) != 0) abort();
    output->parent_ctx = NULL;
    output->prompt_length = output->generated_length = 0;
    output->length = output->cache_length = 0;
    memset(output->rng, 0, sizeof(output->rng));
    output->numeric_ready = output->ids_copied = output->text_ready = 0u;
    output->transport.state = ET_G3C4_CONTEXT_DEAD;
    return 0;
  }
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  et_g3c4_context_internal *context = et_g3c4_admit_context(output->parent_ctx);
  if (context == NULL ||
      et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  {
    et_g3c4_context_internal *staged_ctx =
        et_g3c4_admit_context(output->parent_ctx);
    if (staged_ctx == NULL ||
        et_g3c4_p2g2_a2_staged_transition_preflight(staged_ctx) != 0)
      return et_g3c4_error_state.category;
  }
#endif
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  if (output->parent_ctx != NULL &&
      output->parent_ctx->token_frame_state >=
          ET_G3C4_TOKEN_FRAME_PREPARED &&
      output->parent_ctx->token_frame_state <=
          ET_G3C4_TOKEN_FRAME_END_READY)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
  return et_g3c4_output_discard_pending(output);
}
#endif

#ifdef ET_G3C4_LOGITS_RESERVATION_PRIVATE
void *et_g3c4_private_logits_reserve_v1(void *candidate) {
  static const uint64_t shape[2] = {1u, 256u};
  et_g3c4_context_internal *context;
  et_g3c4_logits_internal *pending = NULL;
  et_g3c4_logits_internal *logits;
  et_f32_tensor_error error;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return NULL;
  if ((context->call_kind != 0 && context->call_kind != 1) ||
      context->budget != 0) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return NULL;
  if (pending != NULL) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  logits = et_g3c4_logits_allocate();
  if (logits == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  if (et_g3c4_capture_f32(
          et_f32_tensor_create_v1(2u, shape, &logits->tensor, &error),
          &error) != 0) {
    et_g3c4_error_state_internal first =
        et_g3c4_error_snapshot_internal();
    free(logits);
    et_g3c4_error_restore_internal(first);
    return NULL;
  }
  logits->transport.magic = ET_G3C4_LOGITS_MAGIC;
  logits->transport.kind = ET_G3C4_LOGITS_KIND;
  logits->transport.state = 0u;
  logits->parent_ctx = context;
  et_g3c4_enroll_logits(logits);
  return logits;
}
#endif

#ifdef ET_G3C4_FULL_PREFIX_FORWARD_PRIVATE
typedef struct et_g3c4_full_prefix_scratch {
  float et[16], ep[16], x[16], n1[16];
  float qt[16], kt[16], vt[16];
  float qh[16], kh[16], vh[16], ah[16];
  float at[16], ao[16], r[16], n2[16];
  float fu[32], fg[32], fd[16], y[16], nf[16], z[1024];
} et_g3c4_full_prefix_scratch;

static int et_g3c4_dispatch_forward(
    const char *capability, const char *operation,
    size_t rank, const uint64_t *shape,
    et_kernel_tensor_view_v1 *inputs, size_t input_count,
    et_kernel_tensor_view_v1 output) {
  et_kernel_request_v1 request = {
    sizeof(request), operation, "f32", "cpu", rank, shape, 1u, {0}};
  et_kernel_call_v1 call = {
    sizeof(call), capability, &request,
    input_count, sizeof(inputs[0]), input_count * sizeof(inputs[0]), inputs,
    1u, sizeof(output), sizeof(output), &output};
  et_kernel_error error;
  return et_g3c4_capture_kernel(
      et_kernel_runtime_dispatch(et_g3c4_forward_runtime, &call, &error),
      &error);
}

int64_t et_g3c4_private_full_prefix_forward_v1(
    void *candidate, const int64_t token_ids[4], float logits[1024]) {
  static const uint64_t ids_shape[2] = {1u, 4u};
  static const uint64_t token_embedding_row[4] = {1u, 4u, 256u, 4u};
  static const uint64_t position_embedding_row[4] = {1u, 4u, 4u, 4u};
  static const uint64_t d4_shape[3] = {1u, 4u, 4u};
  static const uint64_t d8_shape[3] = {1u, 4u, 8u};
  static const uint64_t heads_shape[4] = {1u, 2u, 4u, 2u};
  static const uint64_t head_layout_row[4] = {1u, 4u, 2u, 2u};
  static const uint64_t linear_d4_d4[4] = {1u, 4u, 4u, 4u};
  static const uint64_t linear_d4_d8[4] = {1u, 4u, 4u, 8u};
  static const uint64_t linear_d8_d4[4] = {1u, 4u, 8u, 4u};
  static const uint64_t linear_d4_v256[4] = {1u, 4u, 4u, 256u};
  static const uint64_t attention_row[6] = {1u, 2u, 2u, 4u, 4u, 2u};
  static const uint64_t attention_positions_shape[2] = {1u, 4u};
  static const uint64_t attention_mask_shape[3] = {1u, 4u, 4u};
  static const uint64_t append_shape[1] = {1u};
  et_g3c4_context_internal *context;
  et_g3c4_full_prefix_scratch scratch;
  et_a2_kv_cache_transaction *transaction = NULL;
  et_a2_kv_cache_transaction_view *transaction_view = NULL;
  const et_kernel_tensor_view_v1 *cached_keys = NULL;
  const et_kernel_tensor_view_v1 *cached_values = NULL;
  const et_kernel_tensor_view_v1 *effective_lengths = NULL;
  const et_kernel_tensor_view_v1 *key_keep = NULL;
  et_kernel_tensor_view_v1 inputs[6];
  et_kernel_tensor_view_v1 output;
  et_kernel_tensor_view_v1 append_counts;
  et_kernel_tensor_view_v1 staged_keys;
  et_kernel_tensor_view_v1 staged_values;
  et_kernel_error error;
  et_g3c4_error_state_internal first;
  int64_t positions[4] = {0, 1, 2, 3};
  int64_t append_count = 4;
  uint8_t causal_keep[16];
  uint32_t epsilon_bits = UINT32_C(0x3727c5ac);
  float epsilon;
  size_t query;
  size_t key;

  et_g3c4_error_reset_internal();
  if (token_ids == NULL || logits == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  for (query = 0u; query < 4u; query++)
    if (token_ids[query] < 0 || token_ids[query] > 255) {
      (void)et_g3c4_fail(
          ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
      return et_g3c4_error_state.category;
    }
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if ((context->call_kind != 0 && context->call_kind != 2) ||
      et_g3c4_forward_runtime == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
  memset(&scratch, 0, sizeof(scratch));
  memcpy(&epsilon, &epsilon_bits, sizeof(epsilon));

  inputs[0] = et_g3c4_view(
      (void *)token_ids, 4u * sizeof(token_ids[0]), "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[10];
  output = et_g3c4_view(
      scratch.et, sizeof(scratch.et), "f32", 3u, d4_shape);
  if (et_g3c4_dispatch_forward(
          "g3c4.embedding-forward", "g3c4.embedding.forward",
          4u, token_embedding_row, inputs, 2u, output) != 0)
    goto fail;

  inputs[0] = et_g3c4_view(
      positions, sizeof(positions), "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[13];
  output = et_g3c4_view(
      scratch.ep, sizeof(scratch.ep), "f32", 3u, d4_shape);
  if (et_g3c4_dispatch_forward(
          "g3c4.embedding-forward", "g3c4.embedding.forward",
          4u, position_embedding_row, inputs, 2u, output) != 0)
    goto fail;

  inputs[0] = et_g3c4_view(
      scratch.et, sizeof(scratch.et), "f32", 3u, d4_shape);
  inputs[1] = et_g3c4_view(
      scratch.ep, sizeof(scratch.ep), "f32", 3u, d4_shape);
  output = et_g3c4_view(scratch.x, sizeof(scratch.x), "f32", 3u, d4_shape);
  if (et_g3c4_dispatch_forward(
          "g3c4.residual", "g3c4.residual.forward",
          3u, d4_shape, inputs, 2u, output) != 0)
    goto fail;

  inputs[0] = output;
  inputs[1] = context->pins.views[7];
  inputs[2] = context->pins.views[6];
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
  output = et_g3c4_view(
      scratch.n1, sizeof(scratch.n1), "f32", 3u, d4_shape);
  if (et_g3c4_dispatch_forward(
          "g3c4.layer-norm", "g3c4.layer-norm.forward",
          3u, d4_shape, inputs, 4u, output) != 0)
    goto fail;

#define ET_G3C4_FORWARD_LINEAR(weight_index, source, target, row) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", 3u, \
      sizeof(source) == sizeof(scratch.fu) ? d8_shape : d4_shape); \
  inputs[1] = context->pins.views[(weight_index)]; \
  output = et_g3c4_view( \
      (target), sizeof(target), "f32", 3u, \
      sizeof(target) == sizeof(scratch.fu) ? d8_shape : \
      (sizeof(target) == sizeof(scratch.z) ? \
          (const uint64_t[3]){1u, 4u, 256u} : d4_shape)); \
  if (et_g3c4_dispatch_forward( \
          "g3c4.linear", "g3c4.linear.forward-no-bias", \
          4u, (row), inputs, 2u, output) != 0) \
    goto fail; \
} while (0)

  ET_G3C4_FORWARD_LINEAR(2u, scratch.n1, scratch.qt, linear_d4_d4);
  ET_G3C4_FORWARD_LINEAR(0u, scratch.n1, scratch.kt, linear_d4_d4);
  ET_G3C4_FORWARD_LINEAR(3u, scratch.n1, scratch.vt, linear_d4_d4);

#define ET_G3C4_FORWARD_LAYOUT( \
    operation, source, source_rank, source_shape, \
    target, target_rank, target_shape) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", (source_rank), (source_shape)); \
  output = et_g3c4_view( \
      (target), sizeof(target), "f32", (target_rank), (target_shape)); \
  if (et_g3c4_dispatch_forward( \
          "g3c4.head-layout", (operation), 4u, head_layout_row, \
          inputs, 1u, output) != 0) \
    goto fail; \
} while (0)

  ET_G3C4_FORWARD_LAYOUT(
      "g3c4.heads.split.forward", scratch.qt, 3u, d4_shape,
      scratch.qh, 4u, heads_shape);
  ET_G3C4_FORWARD_LAYOUT(
      "g3c4.heads.split.forward", scratch.kt, 3u, d4_shape,
      scratch.kh, 4u, heads_shape);
  ET_G3C4_FORWARD_LAYOUT(
      "g3c4.heads.split.forward", scratch.vt, 3u, d4_shape,
      scratch.vh, 4u, heads_shape);

  append_counts = et_g3c4_view(
      &append_count, sizeof(append_count), "i64", 1u, append_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_begin_v1(
              context->cache, 4u, &append_counts, &transaction, &error),
          &error) != 0)
    goto fail;
  staged_keys = et_g3c4_view(
      scratch.kh, sizeof(scratch.kh), "f32", 4u, heads_shape);
  staged_values = et_g3c4_view(
      scratch.vh, sizeof(scratch.vh), "f32", 4u, heads_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_stage_layer_v1(
              transaction, 0u, &staged_keys, &staged_values, &error),
          &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_begin_v1(
              transaction, 0u, &transaction_view, &error),
          &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_tensors_v1(
              transaction_view, &cached_keys, &cached_values,
              &effective_lengths, &key_keep, &error),
          &error) != 0)
    goto fail;
  if (effective_lengths == NULL || key_keep == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  for (query = 0u; query < 4u; query++)
    for (key = 0u; key < 4u; key++)
      causal_keep[query * 4u + key] =
          ((const uint8_t *)key_keep->data)[key] != 0u &&
          positions[key] <= positions[query] ? 1u : 0u;
  inputs[0] = et_g3c4_view(
      scratch.qh, sizeof(scratch.qh), "f32", 4u, heads_shape);
  inputs[1] = *cached_keys;
  inputs[2] = *cached_values;
  inputs[3] = et_g3c4_view(
      positions, sizeof(positions), "i64", 2u, attention_positions_shape);
  inputs[4] = inputs[3];
  inputs[5] = et_g3c4_view(
      causal_keep, sizeof(causal_keep), "bool", 3u,
      attention_mask_shape);
  output = et_g3c4_view(
      scratch.ah, sizeof(scratch.ah), "f32", 4u, heads_shape);
  if (et_g3c4_dispatch_forward(
          "g3c4.causal-attention", "g3c4.causal-attention.forward",
          6u, attention_row, inputs, 6u, output) != 0)
    goto fail;
  if (et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();

  ET_G3C4_FORWARD_LAYOUT(
      "g3c4.heads.merge.forward", scratch.ah, 4u, heads_shape,
      scratch.at, 3u, d4_shape);
  ET_G3C4_FORWARD_LINEAR(1u, scratch.at, scratch.ao, linear_d4_d4);

  inputs[0] = et_g3c4_view(
      scratch.x, sizeof(scratch.x), "f32", 3u, d4_shape);
  inputs[1] = et_g3c4_view(
      scratch.ao, sizeof(scratch.ao), "f32", 3u, d4_shape);
  output = et_g3c4_view(scratch.r, sizeof(scratch.r), "f32", 3u, d4_shape);
  if (et_g3c4_dispatch_forward(
          "g3c4.residual", "g3c4.residual.forward",
          3u, d4_shape, inputs, 2u, output) != 0)
    goto fail;

  inputs[0] = output;
  inputs[1] = context->pins.views[9];
  inputs[2] = context->pins.views[8];
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
  output = et_g3c4_view(
      scratch.n2, sizeof(scratch.n2), "f32", 3u, d4_shape);
  if (et_g3c4_dispatch_forward(
          "g3c4.layer-norm", "g3c4.layer-norm.forward",
          3u, d4_shape, inputs, 4u, output) != 0)
    goto fail;

  ET_G3C4_FORWARD_LINEAR(5u, scratch.n2, scratch.fu, linear_d4_d8);
  inputs[0] = et_g3c4_view(
      scratch.fu, sizeof(scratch.fu), "f32", 3u, d8_shape);
  output = et_g3c4_view(
      scratch.fg, sizeof(scratch.fg), "f32", 3u, d8_shape);
  if (et_g3c4_dispatch_forward(
          "g3c4.gelu", "g3c4.gelu.forward",
          3u, d8_shape, inputs, 1u, output) != 0)
    goto fail;
  ET_G3C4_FORWARD_LINEAR(4u, scratch.fg, scratch.fd, linear_d8_d4);

  inputs[0] = et_g3c4_view(
      scratch.r, sizeof(scratch.r), "f32", 3u, d4_shape);
  inputs[1] = et_g3c4_view(
      scratch.fd, sizeof(scratch.fd), "f32", 3u, d4_shape);
  output = et_g3c4_view(scratch.y, sizeof(scratch.y), "f32", 3u, d4_shape);
  if (et_g3c4_dispatch_forward(
          "g3c4.residual", "g3c4.residual.forward",
          3u, d4_shape, inputs, 2u, output) != 0)
    goto fail;

  inputs[0] = output;
  inputs[1] = context->pins.views[12];
  inputs[2] = context->pins.views[11];
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
  output = et_g3c4_view(
      scratch.nf, sizeof(scratch.nf), "f32", 3u, d4_shape);
  if (et_g3c4_dispatch_forward(
          "g3c4.layer-norm", "g3c4.layer-norm.forward",
          3u, d4_shape, inputs, 4u, output) != 0)
    goto fail;
  ET_G3C4_FORWARD_LINEAR(10u, scratch.nf, scratch.z, linear_d4_v256);

#undef ET_G3C4_FORWARD_LAYOUT
#undef ET_G3C4_FORWARD_LINEAR
  if (et_a2_kv_cache_transaction_abort_v1(&transaction, &error) != 0)
    abort();
  memcpy(logits, scratch.z, sizeof(scratch.z));
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (transaction_view != NULL &&
      et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();
  if (transaction != NULL &&
      et_a2_kv_cache_transaction_abort_v1(&transaction, &error) != 0)
    abort();
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}
#endif

#ifdef ET_G3C4_GENERATOR_PRIVATE
#ifdef ET_G3C4_SAMPLER_TRANSPORT_PRIVATE
static int et_g3c4_range_valid(const void *pointer, size_t bytes) {
  const uintptr_t start = (uintptr_t)pointer;
  return pointer != NULL && start <= UINTPTR_MAX - bytes;
}

static int et_g3c4_ranges_overlap(
    const void *left, size_t left_bytes,
    const void *right, size_t right_bytes) {
  const uintptr_t left_start = (uintptr_t)left;
  const uintptr_t right_start = (uintptr_t)right;
  return left_start < right_start + right_bytes &&
         right_start < left_start + left_bytes;
}

#if defined(ET_CPU4_TRAINING_PRIVATE) && \
    defined(ET_G3C4_OUTPUT_DECODE_IDS_PRIVATE)
/* Registered leases and child records keep their addresses after release.
 * Child identity pointers have no declared payload extent. */
static int cpu4_control_span_overlaps(const void *span, size_t bytes) {
  if (bytes == 0 || !et_g3c4_range_valid(span, bytes))
    return 1;
  for (const et_g3c4_training_lease_internal *lease = cpu4_training_leases;
       lease != NULL; lease = lease->next) {
    if (et_g3c4_ranges_overlap(span, bytes, lease, sizeof(*lease)))
      return 1;
    for (const cpu4_training_child *child = lease->children;
         child != NULL; child = child->next)
      if (et_g3c4_ranges_overlap(span, bytes, child, sizeof(*child)))
        return 1;
  }
  return 0;
}
#endif

int64_t et_g3c4_private_sample_last_v1(
    void *candidate, const float full_logits[1024],
    int64_t *token_output, int64_t successor_output[4]) {
  static const uint64_t logits_shape[2] = {1u, 256u};
  static const uint64_t rng_shape[1] = {4u};
  static const uint64_t token_shape[1] = {1u};
  et_g3c4_context_internal *context;
  float last_logits[256];
  float temperature;
  float top_p;
  int64_t top_k;
  int64_t numeric_rng[4];
  int64_t token_candidate = -1;
  int64_t successor_candidate[4] = {0, 0, 0, 0};
  et_kernel_tensor_view_v1 inputs[5];
  et_kernel_tensor_view_v1 outputs[2];
  et_kernel_request_v1 request;
  et_kernel_call_v1 call;
  et_kernel_error error;
  size_t input_count;
  uint32_t temperature_bits;
  uint32_t top_p_bits;
  int categorical;

  et_g3c4_error_reset_internal();
  if (!et_g3c4_range_valid(full_logits, 1024u * sizeof(float)) ||
      !et_g3c4_range_valid(token_output, sizeof(*token_output)) ||
      !et_g3c4_range_valid(successor_output,
                           4u * sizeof(successor_output[0])) ||
      (uintptr_t)full_logits % _Alignof(float) != 0u ||
      (uintptr_t)token_output % _Alignof(int64_t) != 0u ||
      (uintptr_t)successor_output % _Alignof(int64_t) != 0u) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (context->call_kind != 2 || context->budget != 1 ||
      et_g3c4_sampler_runtime == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
  if (et_g3c4_ranges_overlap(
          token_output, sizeof(*token_output),
          successor_output, 4u * sizeof(successor_output[0])) ||
      et_g3c4_ranges_overlap(
          token_output, sizeof(*token_output),
          full_logits, 1024u * sizeof(float)) ||
      et_g3c4_ranges_overlap(
          successor_output, 4u * sizeof(successor_output[0]),
          full_logits, 1024u * sizeof(float)) ||
      et_g3c4_ranges_overlap(
          token_output, sizeof(*token_output), context, sizeof(*context)) ||
      et_g3c4_ranges_overlap(
          successor_output, 4u * sizeof(successor_output[0]),
          context, sizeof(*context))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }

  memcpy(last_logits, full_logits + 3u * 256u, sizeof(last_logits));
  memcpy(numeric_rng, context->generator_rng_words, sizeof(numeric_rng));
  categorical = context->generator_policy[0] == 1;
  temperature_bits = (uint32_t)context->generator_policy[1];
  top_k = context->generator_policy[2];
  top_p_bits = (uint32_t)context->generator_policy[3];
  memcpy(&temperature, &temperature_bits, sizeof(temperature));
  memcpy(&top_p, &top_p_bits, sizeof(top_p));

  inputs[0] = et_g3c4_view(
      last_logits, sizeof(last_logits), "f32", 2u, logits_shape);
  if (categorical) {
    inputs[1] = et_g3c4_view(
        &temperature, sizeof(temperature), "f32", 0u, NULL);
    inputs[2] = et_g3c4_view(&top_k, sizeof(top_k), "i64", 0u, NULL);
    inputs[3] = et_g3c4_view(&top_p, sizeof(top_p), "f32", 0u, NULL);
    inputs[4] = et_g3c4_view(
        numeric_rng, sizeof(numeric_rng), "i64", 1u, rng_shape);
    input_count = 5u;
  } else {
    inputs[1] = et_g3c4_view(
        numeric_rng, sizeof(numeric_rng), "i64", 1u, rng_shape);
    input_count = 2u;
  }
  outputs[0] = et_g3c4_view(
      &token_candidate, sizeof(token_candidate), "i64", 1u, token_shape);
  outputs[1] = et_g3c4_view(
      successor_candidate, sizeof(successor_candidate),
      "i64", 1u, rng_shape);
  request = (et_kernel_request_v1){
    sizeof(request),
    categorical ? "g3s.categorical.forward" : "g3s.greedy.forward",
    "f32", "cpu", 2u, logits_shape, 1u, {0}};
  call = (et_kernel_call_v1){
    sizeof(call), categorical ? "g3s.categorical" : "g3s.greedy",
    &request, input_count, sizeof(inputs[0]), input_count * sizeof(inputs[0]),
    inputs, 2u, sizeof(outputs[0]), sizeof(outputs), outputs};
  if (et_g3c4_capture_kernel(
          et_kernel_runtime_dispatch(
              et_g3c4_sampler_runtime, &call, &error),
          &error) != 0)
    return et_g3c4_error_state.category;
  if (token_candidate < 0 || token_candidate > 255 ||
      successor_candidate[0] != 1 ||
      successor_candidate[1] != numeric_rng[1]) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return et_g3c4_error_state.category;
  }
  memcpy(token_output, &token_candidate, sizeof(token_candidate));
  memcpy(successor_output, successor_candidate, sizeof(successor_candidate));
  return 0;
}
#endif

#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
#ifdef ET_G3C4_PREFILL3_PRIVATE
static int et_g3c4_prefill_binding_matches_pins(
    const et_g3c4_context_internal *context) {
  size_t index;
  size_t offset = 0u;
  if (context->prefill_binding_ready != 1u) return 0;
  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &context->pins.views[index];
    if (context->prefill_binding_identities[index] !=
            context->pins.identities[index] ||
        view->data == NULL ||
        view->byte_length > sizeof(context->prefill_binding_values) - offset ||
        memcmp(context->prefill_binding_values + offset,
               view->data, view->byte_length) != 0)
      return 0;
    offset += view->byte_length;
  }
  return offset == sizeof(context->prefill_binding_values);
}

static int et_g3c4_prefill_reject_owned_aliases(
    et_g3c4_context_internal *context, const int64_t token_ids[3],
    float last_logits_output[256]) {
  size_t index;
  int overlap = 0;

  if (et_g3c4_ranges_overlap(
          token_ids, 3u * sizeof(token_ids[0]),
          context->owner, sizeof(*context->owner)) ||
      et_g3c4_ranges_overlap(
          last_logits_output, 256u * sizeof(last_logits_output[0]),
          context->owner, sizeof(*context->owner)))
    overlap = 1;
  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &context->pins.views[index];
    if (et_g3c4_ranges_overlap(
            token_ids, 3u * sizeof(token_ids[0]),
            view->data, view->byte_length) ||
        et_g3c4_ranges_overlap(
            last_logits_output, 256u * sizeof(last_logits_output[0]),
            view->data, view->byte_length))
      overlap = 1;
  }
  if (et_a2_kv_cache_private_storage_overlap_v1(
          token_ids, 3u * sizeof(token_ids[0])) != 0 ||
      et_a2_kv_cache_private_storage_overlap_v1(
          last_logits_output,
          256u * sizeof(last_logits_output[0])) != 0)
    overlap = 1;
  if (overlap) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return -1;
  }
  return 0;
}

#ifdef ET_G3C4_PREFILL1_PRIVATE
static int et_g3c4_prefill1_reject_output_aliases(
    et_g3c4_context_internal *context, float last_logits_output[256]) {
  size_t index;
  int overlap = et_g3c4_ranges_overlap(
      last_logits_output, 256u * sizeof(last_logits_output[0]),
      context->owner, sizeof(*context->owner));

  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &context->pins.views[index];
    if (et_g3c4_ranges_overlap(
            last_logits_output, 256u * sizeof(last_logits_output[0]),
            view->data, view->byte_length))
      overlap = 1;
  }
  if (et_a2_kv_cache_private_storage_overlap_v1(
          last_logits_output,
          256u * sizeof(last_logits_output[0])) != 0)
    overlap = 1;
  if (overlap) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return -1;
  }
  return 0;
}

#ifdef ET_G3C4_PREFILL2_PRIVATE
static int et_g3c4_prefill2_reject_owned_aliases(
    et_g3c4_context_internal *context, const int64_t token_ids[2],
    float last_logits_output[256]) {
  size_t index;
  int overlap = 0;

  if (et_g3c4_ranges_overlap(
          token_ids, 2u * sizeof(token_ids[0]),
          context->owner, sizeof(*context->owner)) ||
      et_g3c4_ranges_overlap(
          last_logits_output, 256u * sizeof(last_logits_output[0]),
          context->owner, sizeof(*context->owner)))
    overlap = 1;
  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &context->pins.views[index];
    if (et_g3c4_ranges_overlap(
            token_ids, 2u * sizeof(token_ids[0]),
            view->data, view->byte_length) ||
        et_g3c4_ranges_overlap(
            last_logits_output, 256u * sizeof(last_logits_output[0]),
            view->data, view->byte_length))
      overlap = 1;
  }
  if (et_a2_kv_cache_private_storage_overlap_v1(
          token_ids, 2u * sizeof(token_ids[0])) != 0 ||
      et_a2_kv_cache_private_storage_overlap_v1(
          last_logits_output,
          256u * sizeof(last_logits_output[0])) != 0)
    overlap = 1;
  if (overlap) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return -1;
  }
  return 0;
}
#endif
#endif
#endif

static void et_g3c4_token_frame_reset(
    et_g3c4_context_internal *context) {
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (context->p2g2_a2_staged.view != NULL) abort();
  context->p2g2_a2_staged.transaction = NULL;
#endif
  context->token_frame_transaction = NULL;
  context->token_frame_state = ET_G3C4_TOKEN_FRAME_IDLE;
  context->token_frame_candidate = 0;
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
  context->p2g2_second_frame = 0u;
#endif
  memset(context->token_frame_successor, 0,
         sizeof(context->token_frame_successor));
#ifdef ET_G3C4_TOKEN_FORWARD_PRIVATE
  context->token_frame_position = 0;
#endif
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
  memset(context->p2g2_frame_next_logits, 0,
         sizeof(context->p2g2_frame_next_logits));
  memset(context->p2g2_frame_keys, 0, sizeof(context->p2g2_frame_keys));
  memset(context->p2g2_frame_values, 0, sizeof(context->p2g2_frame_values));
#endif
}

static void et_g3c4_token_frame_discard(
    et_g3c4_context_internal *context) {
  et_kernel_error error;
  if (context->token_frame_transaction != NULL &&
      et_a2_kv_cache_transaction_abort_v1(
          &context->token_frame_transaction, &error) != 0)
    abort();
  et_g3c4_token_frame_reset(context);
}

int64_t et_g3c4_private_token_frame_begin_v1(
    void *candidate, const float full_logits[1024],
    int64_t *speculative_token_output) {
  static const uint64_t append_shape[1] = {1u};
  et_g3c4_context_internal *context;
  et_a2_kv_cache_transaction *transaction = NULL;
  et_kernel_tensor_view_v1 append_counts;
  et_kernel_error error;
  int64_t token_candidate = -1;
  int64_t successor_candidate[4] = {0, 0, 0, 0};
  int64_t append_count = 1;
#ifdef ET_G3C4_TOKEN_FORWARD_PRIVATE
  et_a2_kv_cache_read_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *borrowed_keys = NULL;
  const et_kernel_tensor_view_v1 *borrowed_values = NULL;
  const et_kernel_tensor_view_v1 *committed_lengths = NULL;
  const et_kernel_tensor_view_v1 *committed_keep = NULL;
  int64_t token_position;
  et_g3c4_error_state_internal first;
#endif

  et_g3c4_error_reset_internal();
  if (!et_g3c4_range_valid(full_logits, 1024u * sizeof(float)) ||
      !et_g3c4_range_valid(
          speculative_token_output, sizeof(*speculative_token_output)) ||
      (uintptr_t)full_logits % _Alignof(float) != 0u ||
      (uintptr_t)speculative_token_output % _Alignof(int64_t) != 0u) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (context->call_kind != 2 || context->budget != 1 ||
      !et_g3c4_token_frame_idle(context)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
#ifdef ET_G3C4_PREFILL3_PRIVATE
  if (!et_g3c4_prefill_binding_matches_pins(context)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);
    return et_g3c4_error_state.category;
  }
#endif
  if (et_g3c4_ranges_overlap(
          speculative_token_output, sizeof(*speculative_token_output),
          full_logits, 1024u * sizeof(float)) ||
      et_g3c4_ranges_overlap(
          speculative_token_output, sizeof(*speculative_token_output),
          context, sizeof(*context))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  if (et_g3c4_private_sample_last_v1(
          context, full_logits, &token_candidate,
          successor_candidate) != 0)
    return et_g3c4_error_state.category;
#ifdef ET_G3C4_TOKEN_FORWARD_PRIVATE
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_read_borrow_begin_v1(
              context->cache, &borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_read_borrow_layer_v1(
              borrow, 0u, &borrowed_keys, &borrowed_values,
              &committed_lengths, &committed_keep, &error),
          &error) != 0) {
    first = et_g3c4_error_snapshot_internal();
    if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
    et_g3c4_error_restore_internal(first);
    return et_g3c4_error_state.category;
  }
  if (borrowed_keys == NULL || borrowed_values == NULL ||
      committed_lengths == NULL || committed_keep == NULL ||
      committed_lengths->data == NULL ||
      *(const int64_t *)committed_lengths->data < 0 ||
      *(const int64_t *)committed_lengths->data > 3) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    first = et_g3c4_error_snapshot_internal();
    if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
    et_g3c4_error_restore_internal(first);
    return et_g3c4_error_state.category;
  }
  token_position = *(const int64_t *)committed_lengths->data;
  if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
#endif
  append_counts = et_g3c4_view(
      &append_count, sizeof(append_count), "i64", 1u, append_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_begin_v1(
              context->cache, 1u, &append_counts, &transaction, &error),
          &error) != 0)
    return et_g3c4_error_state.category;
  context->token_frame_transaction = transaction;
  context->token_frame_state = ET_G3C4_TOKEN_FRAME_SAMPLED;
  context->token_frame_candidate = token_candidate;
  memcpy(context->token_frame_successor, successor_candidate,
         sizeof(successor_candidate));
#ifdef ET_G3C4_TOKEN_FORWARD_PRIVATE
  context->token_frame_position = token_position;
#endif
  memcpy(speculative_token_output, &token_candidate,
         sizeof(token_candidate));
  return 0;
}

int64_t et_g3c4_private_token_frame_stage_v1(
    void *candidate, int64_t speculative_token,
    const float keys[4], const float values[4]) {
  static const uint64_t kv_shape[4] = {1u, 2u, 1u, 2u};
  et_g3c4_context_internal *context;
  et_kernel_tensor_view_v1 key_view;
  et_kernel_tensor_view_v1 value_view;
  et_kernel_error error;
  et_g3c4_error_state_internal first;

  et_g3c4_error_reset_internal();
  if (!et_g3c4_range_valid(keys, 4u * sizeof(float)) ||
      !et_g3c4_range_valid(values, 4u * sizeof(float)) ||
      (uintptr_t)keys % _Alignof(float) != 0u ||
      (uintptr_t)values % _Alignof(float) != 0u) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  if (context->call_kind != 2 ||
      (context->budget != 1 &&
       !ET_G3C4_P2_G2_TUPLE(2, context->budget)) ||
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_SAMPLED ||
      context->token_frame_transaction == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
  if (context->budget == 2 && ET_G3C4_P2_G2_FRAME_CHECK(context))
    return et_g3c4_error_state.category;
  if (speculative_token != context->token_frame_candidate) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return et_g3c4_error_state.category;
  }
  key_view = et_g3c4_view(
      (void *)keys, 4u * sizeof(float), "f32", 4u, kv_shape);
  value_view = et_g3c4_view(
      (void *)values, 4u * sizeof(float), "f32", 4u, kv_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_stage_layer_v1(
              context->token_frame_transaction, 0u,
              &key_view, &value_view, &error),
          &error) != 0) {
    first = et_g3c4_error_snapshot_internal();
    et_g3c4_token_frame_discard(context);
    et_g3c4_error_restore_internal(first);
    return et_g3c4_error_state.category;
  }
  context->token_frame_state = ET_G3C4_TOKEN_FRAME_READY;
  return 0;
}

int64_t et_g3c4_private_token_frame_publish_v1(
    void *candidate, int64_t *token_output) {
  et_g3c4_context_internal *context;
  et_kernel_error error;
  int64_t token_candidate;
  int64_t successor_candidate[4];

  et_g3c4_error_reset_internal();
  if (!et_g3c4_range_valid(token_output, sizeof(*token_output)) ||
      (uintptr_t)token_output % _Alignof(int64_t) != 0u) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (context->call_kind != 2 || context->budget != 1 ||
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY ||
      context->token_frame_transaction == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  {
    et_g3c4_output_internal *pending = NULL;
    if (et_g3c4_pending_output_lookup(context, &pending) != 0)
      return et_g3c4_error_state.category;
    if (pending != NULL)
      return et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  }
#endif
  if (et_g3c4_ranges_overlap(
          token_output, sizeof(*token_output), context, sizeof(*context))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  token_candidate = context->token_frame_candidate;
  memcpy(successor_candidate, context->token_frame_successor,
         sizeof(successor_candidate));
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_commit_v1(
              &context->token_frame_transaction, &error),
          &error) != 0)
    return et_g3c4_error_state.category;

  memcpy(context->generator_rng_words, successor_candidate,
         sizeof(successor_candidate));
  memcpy(token_output, &token_candidate, sizeof(token_candidate));
  context->budget = 0;
  et_g3c4_token_frame_reset(context);
  return 0;
}

int64_t et_g3c4_private_token_frame_abort_v1(void *candidate) {
  et_g3c4_context_internal *context;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  if (context->call_kind != 2)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  {
    et_g3c4_output_internal *pending = NULL;
    if (et_g3c4_pending_output_lookup(context, &pending) != 0)
      return et_g3c4_error_state.category;
    if (pending != NULL ||
        context->token_frame_state == ET_G3C4_TOKEN_FRAME_COMMITTED)
      return et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  }
#endif
  if (et_g3c4_token_frame_idle(context)) return 0;
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  if (context->token_frame_state == ET_G3C4_TOKEN_FRAME_READY ||
      context->token_frame_state == ET_G3C4_TOKEN_FRAME_PREPARED ||
      context->token_frame_state == ET_G3C4_TOKEN_FRAME_END_READY) {
    et_a2_kv_cache_transaction_view *view = NULL;
    et_kernel_error error;
    if (et_g3c4_capture_kernel(
            et_a2_kv_cache_transaction_view_begin_v1(
                context->token_frame_transaction, 0u, &view, &error),
            &error) != 0)
      return et_g3c4_error_state.category;
    if (et_a2_kv_cache_transaction_view_end_v1(&view, &error) != 0)
      abort();
  }
#endif
  et_g3c4_token_frame_discard(context);
  return 0;
}
#endif

#ifdef ET_G3C4_TOKEN_FORWARD_PRIVATE
typedef struct et_g3c4_token_forward_scratch {
  float et[4], ep[4], x[4], n1[4];
  float qt[4], kt[4], vt[4];
  float qh[4], kh[4], vh[4], ah[4];
  float at[4], ao[4], r[4], n2[4];
  float fu[8], fg[8], fd[4], y[4], nf[4], z[256];
} et_g3c4_token_forward_scratch;

static int et_g3c4_token_runtime_discover(
    const et_kernel_provider_v1 *provider,
    et_kernel_runtime **runtime_output) {
  et_kernel_error error;
  return et_g3c4_capture_kernel(
      et_kernel_runtime_discover(
          et_g3c4_resolve_provider, (void *)provider,
          runtime_output, &error), &error);
}

static int et_g3c4_token_dispatch(
    et_kernel_runtime *runtime, const char *capability,
    const char *operation, size_t rank, const uint64_t *shape,
    et_kernel_tensor_view_v1 *inputs, size_t input_count,
    et_kernel_tensor_view_v1 output) {
  et_kernel_request_v1 request = {
    sizeof(request), operation, "f32", "cpu", rank, shape, 1u, {0}};
  et_kernel_call_v1 call = {
    sizeof(call), capability, &request,
    input_count, sizeof(inputs[0]), input_count * sizeof(inputs[0]), inputs,
    1u, sizeof(output), sizeof(output), &output};
  et_kernel_error error;
  return et_g3c4_capture_kernel(
      et_kernel_runtime_dispatch(runtime, &call, &error), &error);
}

int64_t et_g3c4_private_token_forward_v1(
    void *candidate, int64_t speculative_token,
    float logits_output[256]) {
  static const uint64_t ids_shape[2] = {1u, 1u};
  static const uint64_t token_embedding_row[4] = {1u, 1u, 256u, 4u};
  static const uint64_t position_embedding_row[4] = {1u, 1u, 4u, 4u};
  static const uint64_t d4_shape[3] = {1u, 1u, 4u};
  static const uint64_t d8_shape[3] = {1u, 1u, 8u};
  static const uint64_t heads_shape[4] = {1u, 2u, 1u, 2u};
  static const uint64_t head_layout_row[4] = {1u, 1u, 2u, 2u};
  static const uint64_t linear_d4_d4[4] = {1u, 1u, 4u, 4u};
  static const uint64_t linear_d4_d8[4] = {1u, 1u, 4u, 8u};
  static const uint64_t linear_d8_d4[4] = {1u, 1u, 8u, 4u};
  static const uint64_t linear_d4_v256[4] = {1u, 1u, 4u, 256u};
  static const uint64_t attention_row[6] = {1u, 2u, 2u, 1u, 4u, 2u};
  static const uint64_t attention_query_shape[2] = {1u, 1u};
  static const uint64_t attention_key_shape[2] = {1u, 4u};
  static const uint64_t attention_mask_shape[3] = {1u, 1u, 4u};
  et_g3c4_context_internal *context;
  et_g3c4_token_forward_scratch scratch;
  et_kernel_runtime *g3n_runtime = NULL;
  et_kernel_runtime *n2_runtime = NULL;
  et_a2_kv_cache_transaction_view *transaction_view = NULL;
  const et_kernel_tensor_view_v1 *cached_keys = NULL;
  const et_kernel_tensor_view_v1 *cached_values = NULL;
  const et_kernel_tensor_view_v1 *effective_lengths = NULL;
  const et_kernel_tensor_view_v1 *key_keep = NULL;
  et_kernel_tensor_view_v1 inputs[6];
  et_kernel_tensor_view_v1 output;
  et_kernel_error error;
  et_g3c4_error_state_internal first;
  int64_t token_id = speculative_token;
  int64_t query_position;
  int64_t key_positions[4] = {0, 1, 2, 3};
  uint8_t causal_keep[4];
  uint32_t epsilon_bits = UINT32_C(0x3727c5ac);
  float epsilon;
  size_t key;

  et_g3c4_error_reset_internal();
  if (!et_g3c4_range_valid(logits_output, 256u * sizeof(float)) ||
      (uintptr_t)logits_output % _Alignof(float) != 0u) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  if (context->call_kind != 2 ||
      (context->budget != 1 &&
       !ET_G3C4_P2_G2_TUPLE(2, context->budget)) ||
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_SAMPLED ||
      context->token_frame_transaction == NULL) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
  if (context->budget == 2 && ET_G3C4_P2_G2_FRAME_CHECK(context))
    return et_g3c4_error_state.category;
  if (speculative_token != context->token_frame_candidate) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return et_g3c4_error_state.category;
  }
  if (et_g3c4_ranges_overlap(
          logits_output, 256u * sizeof(float), context, sizeof(*context))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  memset(&scratch, 0, sizeof(scratch));
  memcpy(&epsilon, &epsilon_bits, sizeof(epsilon));
  if (et_g3c4_token_runtime_discover(
          et_g3n_kernel_provider_v1(), &g3n_runtime) != 0)
    goto fail;
  if (et_g3c4_token_runtime_discover(
          et_n2_kernel_provider_v1(), &n2_runtime) != 0)
    goto fail;

  inputs[0] = et_g3c4_view(
      &token_id, sizeof(token_id), "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[10];
  output = et_g3c4_view(
      scratch.et, sizeof(scratch.et), "f32", 3u, d4_shape);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.embedding-forward", "g3n.embedding.forward",
          4u, token_embedding_row, inputs, 2u, output) != 0)
    goto fail;

  query_position = context->token_frame_position;
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.embedding-forward",
          "g3c4.embedding.forward", 4u, position_embedding_row,
          (et_kernel_tensor_view_v1[2]){
            et_g3c4_view(&query_position, sizeof(query_position),
                          "i64", 2u, ids_shape),
            context->pins.views[13]}, 2u,
          et_g3c4_view(scratch.ep, sizeof(scratch.ep),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.residual-forward", "g3n.residual.forward",
          3u, d4_shape,
          (et_kernel_tensor_view_v1[2]){
            et_g3c4_view(scratch.et, sizeof(scratch.et),
                          "f32", 3u, d4_shape),
            et_g3c4_view(scratch.ep, sizeof(scratch.ep),
                          "f32", 3u, d4_shape)}, 2u,
          et_g3c4_view(scratch.x, sizeof(scratch.x),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(
      scratch.x, sizeof(scratch.x), "f32", 3u, d4_shape);
  inputs[1] = context->pins.views[7];
  inputs[2] = context->pins.views[6];
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.layer-norm-forward",
          "g3n.layer-norm.forward", 3u, d4_shape, inputs, 4u,
          et_g3c4_view(scratch.n1, sizeof(scratch.n1),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;

#define ET_G3C4_TOKEN_LINEAR(weight_index, source, target, row) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", 3u, \
      sizeof(source) == sizeof(scratch.fu) ? d8_shape : d4_shape); \
  inputs[1] = context->pins.views[(weight_index)]; \
  output = et_g3c4_view( \
      (target), sizeof(target), "f32", 3u, \
      sizeof(target) == sizeof(scratch.fu) ? d8_shape : \
      (sizeof(target) == sizeof(scratch.z) ? \
          (const uint64_t[3]){1u, 1u, 256u} : d4_shape)); \
  if (et_g3c4_token_dispatch( \
          g3n_runtime, "g3n.linear-forward", \
          "g3n.linear.forward-no-bias", 4u, (row), \
          inputs, 2u, output) != 0) \
    goto fail; \
} while (0)

  ET_G3C4_TOKEN_LINEAR(2u, scratch.n1, scratch.qt, linear_d4_d4);
  ET_G3C4_TOKEN_LINEAR(0u, scratch.n1, scratch.kt, linear_d4_d4);
  ET_G3C4_TOKEN_LINEAR(3u, scratch.n1, scratch.vt, linear_d4_d4);

#define ET_G3C4_TOKEN_LAYOUT(operation, source, source_rank, source_shape, \
                            target, target_rank, target_shape) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", (source_rank), (source_shape)); \
  output = et_g3c4_view( \
      (target), sizeof(target), "f32", (target_rank), (target_shape)); \
  if (et_g3c4_token_dispatch( \
          g3n_runtime, "g3n.head-layout-forward", (operation), \
          4u, head_layout_row, inputs, 1u, output) != 0) \
    goto fail; \
} while (0)

  ET_G3C4_TOKEN_LAYOUT(
      "g3n.heads.split.forward", scratch.qt, 3u, d4_shape,
      scratch.qh, 4u, heads_shape);
  ET_G3C4_TOKEN_LAYOUT(
      "g3n.heads.split.forward", scratch.kt, 3u, d4_shape,
      scratch.kh, 4u, heads_shape);
  ET_G3C4_TOKEN_LAYOUT(
      "g3n.heads.split.forward", scratch.vt, 3u, d4_shape,
      scratch.vh, 4u, heads_shape);

  if (et_g3c4_private_token_frame_stage_v1(
          context, speculative_token, scratch.kh, scratch.vh) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_begin_v1(
              context->token_frame_transaction, 0u,
              &transaction_view, &error), &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_tensors_v1(
              transaction_view, &cached_keys, &cached_values,
              &effective_lengths, &key_keep, &error), &error) != 0)
    goto fail;
  if (cached_keys == NULL || cached_values == NULL ||
      effective_lengths == NULL || key_keep == NULL ||
      effective_lengths->data == NULL || key_keep->data == NULL ||
      *(const int64_t *)effective_lengths->data < 1 ||
      *(const int64_t *)effective_lengths->data > 4 ||
      *(const int64_t *)effective_lengths->data != query_position + 1) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
  if (context->budget == 2) {
    if (cached_keys->data == NULL || cached_values->data == NULL ||
        cached_keys->byte_length != sizeof(context->p2g2_frame_keys) ||
        cached_values->byte_length != sizeof(context->p2g2_frame_values)) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      goto fail;
    }
    memcpy(context->p2g2_frame_keys, cached_keys->data,
           sizeof(context->p2g2_frame_keys));
    memcpy(context->p2g2_frame_values, cached_values->data,
           sizeof(context->p2g2_frame_values));
  }
#endif
  for (key = 0u; key < 4u; key++)
    causal_keep[key] =
        ((const uint8_t *)key_keep->data)[key] != 0u &&
        key_positions[key] <= query_position ? 1u : 0u;
  inputs[0] = et_g3c4_view(
      scratch.qh, sizeof(scratch.qh), "f32", 4u, heads_shape);
  inputs[1] = *cached_keys;
  inputs[2] = *cached_values;
  inputs[3] = et_g3c4_view(
      &query_position, sizeof(query_position), "i64", 2u,
      attention_query_shape);
  inputs[4] = et_g3c4_view(
      key_positions, sizeof(key_positions), "i64", 2u,
      attention_key_shape);
  inputs[5] = et_g3c4_view(
      causal_keep, sizeof(causal_keep), "bool", 3u,
      attention_mask_shape);
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.causal-attention",
          "g3c4.causal-attention.forward", 6u, attention_row,
          inputs, 6u,
          et_g3c4_view(scratch.ah, sizeof(scratch.ah),
                       "f32", 4u, heads_shape)) != 0)
    goto fail;
  if (et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();

  ET_G3C4_TOKEN_LAYOUT(
      "g3n.heads.merge.forward", scratch.ah, 4u, heads_shape,
      scratch.at, 3u, d4_shape);
  ET_G3C4_TOKEN_LINEAR(1u, scratch.at, scratch.ao, linear_d4_d4);
  inputs[0] = et_g3c4_view(
      scratch.x, sizeof(scratch.x), "f32", 3u, d4_shape);
  inputs[1] = et_g3c4_view(
      scratch.ao, sizeof(scratch.ao), "f32", 3u, d4_shape);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.residual-forward", "g3n.residual.forward",
          3u, d4_shape, inputs, 2u,
          et_g3c4_view(scratch.r, sizeof(scratch.r),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(
      scratch.r, sizeof(scratch.r), "f32", 3u, d4_shape);
  inputs[1] = context->pins.views[9];
  inputs[2] = context->pins.views[8];
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.layer-norm-forward",
          "g3n.layer-norm.forward", 3u, d4_shape, inputs, 4u,
          et_g3c4_view(scratch.n2, sizeof(scratch.n2),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  ET_G3C4_TOKEN_LINEAR(5u, scratch.n2, scratch.fu, linear_d4_d8);
  inputs[0] = et_g3c4_view(
      scratch.fu, sizeof(scratch.fu), "f32", 3u, d8_shape);
  if (et_g3c4_token_dispatch(
          n2_runtime, "kernel.activation", "gelu.forward",
          3u, d8_shape, inputs, 1u,
          et_g3c4_view(scratch.fg, sizeof(scratch.fg),
                       "f32", 3u, d8_shape)) != 0)
    goto fail;
  ET_G3C4_TOKEN_LINEAR(4u, scratch.fg, scratch.fd, linear_d8_d4);
  inputs[0] = et_g3c4_view(
      scratch.r, sizeof(scratch.r), "f32", 3u, d4_shape);
  inputs[1] = et_g3c4_view(
      scratch.fd, sizeof(scratch.fd), "f32", 3u, d4_shape);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.residual-forward", "g3n.residual.forward",
          3u, d4_shape, inputs, 2u,
          et_g3c4_view(scratch.y, sizeof(scratch.y),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(
      scratch.y, sizeof(scratch.y), "f32", 3u, d4_shape);
  inputs[1] = context->pins.views[12];
  inputs[2] = context->pins.views[11];
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.layer-norm-forward",
          "g3n.layer-norm.forward", 3u, d4_shape, inputs, 4u,
          et_g3c4_view(scratch.nf, sizeof(scratch.nf),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  ET_G3C4_TOKEN_LINEAR(10u, scratch.nf, scratch.z, linear_d4_v256);

#undef ET_G3C4_TOKEN_LAYOUT
#undef ET_G3C4_TOKEN_LINEAR
  et_kernel_runtime_destroy(n2_runtime);
  et_kernel_runtime_destroy(g3n_runtime);
  memcpy(logits_output, scratch.z, sizeof(scratch.z));
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
  if (context->budget == 2)
    memcpy(context->p2g2_frame_next_logits, scratch.z, sizeof(scratch.z));
#endif
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (transaction_view != NULL &&
      et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();
  if (!et_g3c4_token_frame_idle(context))
    et_g3c4_token_frame_discard(context);
  if (n2_runtime != NULL) et_kernel_runtime_destroy(n2_runtime);
  if (g3n_runtime != NULL) et_kernel_runtime_destroy(g3n_runtime);
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}

#ifdef ET_G3C4_PREFILL3_PRIVATE
typedef struct et_g3c4_prefill3_scratch {
  float et[12], ep[12], x[12], n1[12];
  float qt[12], kt[12], vt[12];
  float qh[12], kh[12], vh[12], ah[12];
  float at[12], ao[12], r[12], n2[12];
  float fu[24], fg[24], fd[12], y[12], nf[12], z[768];
} et_g3c4_prefill3_scratch;

int64_t et_g3c4_private_prefill3_v1(
    void *candidate, const int64_t token_ids[3],
    float last_logits_output[256]) {
  static const uint64_t ids_shape[2] = {1u, 3u};
  static const uint64_t token_embedding_row[4] = {1u, 3u, 256u, 4u};
  static const uint64_t position_embedding_row[4] = {1u, 3u, 4u, 4u};
  static const uint64_t d4_shape[3] = {1u, 3u, 4u};
  static const uint64_t d8_shape[3] = {1u, 3u, 8u};
  static const uint64_t heads_shape[4] = {1u, 2u, 3u, 2u};
  static const uint64_t head_layout_row[4] = {1u, 3u, 2u, 2u};
  static const uint64_t linear_d4_d4[4] = {1u, 3u, 4u, 4u};
  static const uint64_t linear_d4_d8[4] = {1u, 3u, 4u, 8u};
  static const uint64_t linear_d8_d4[4] = {1u, 3u, 8u, 4u};
  static const uint64_t linear_d4_v256[4] = {1u, 3u, 4u, 256u};
  static const uint64_t attention_row[6] = {1u, 2u, 2u, 3u, 4u, 2u};
  static const uint64_t attention_query_shape[2] = {1u, 3u};
  static const uint64_t attention_key_shape[2] = {1u, 4u};
  static const uint64_t attention_mask_shape[3] = {1u, 3u, 4u};
  static const uint64_t append_shape[1] = {1u};
  et_g3c4_context_internal *context;
  et_g3c4_prefill3_scratch scratch;
  et_kernel_runtime *n2_runtime = NULL;
  et_a2_kv_cache *candidate_cache = NULL;
  et_a2_kv_cache *old_cache;
  et_a2_kv_cache_transaction *transaction = NULL;
  et_a2_kv_cache_transaction_view *transaction_view = NULL;
  const et_kernel_tensor_view_v1 *cached_keys = NULL;
  const et_kernel_tensor_view_v1 *cached_values = NULL;
  const et_kernel_tensor_view_v1 *effective_lengths = NULL;
  const et_kernel_tensor_view_v1 *key_keep = NULL;
  et_kernel_tensor_view_v1 inputs[6];
  et_kernel_tensor_view_v1 output;
  et_kernel_tensor_view_v1 append_counts;
  et_kernel_tensor_view_v1 staged_keys;
  et_kernel_tensor_view_v1 staged_values;
  const void *binding_identities[14];
  unsigned char binding_values[4768];
  et_kernel_error error;
  et_f32_tensor_error f32_error;
  et_g3c4_error_state_internal first;
  int64_t positions[3] = {0, 1, 2};
  int64_t key_positions[4] = {0, 1, 2, 3};
  int64_t append_count = 3;
  uint8_t causal_keep[12];
  uint32_t epsilon_bits = UINT32_C(0x3727c5ac);
  float epsilon;
  size_t index;
  size_t key;
  size_t binding_offset = 0u;

  et_g3c4_error_reset_internal();
  if (!et_g3c4_range_valid(token_ids, 3u * sizeof(token_ids[0])) ||
      !et_g3c4_range_valid(
          last_logits_output, 256u * sizeof(last_logits_output[0])) ||
      (uintptr_t)token_ids % _Alignof(int64_t) != 0u ||
      (uintptr_t)last_logits_output % _Alignof(float) != 0u ||
      et_g3c4_ranges_overlap(
          token_ids, 3u * sizeof(token_ids[0]),
          last_logits_output, 256u * sizeof(last_logits_output[0]))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  for (index = 0u; index < 3u; index++)
    if (token_ids[index] < 0 || token_ids[index] > 255) {
      (void)et_g3c4_fail(
          ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
      return et_g3c4_error_state.category;
    }
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (!((context->call_kind == 0 && context->budget == 0) ||
        (context->call_kind == 2 &&
         (context->budget == 0 || context->budget == 1))) ||
      !et_g3c4_token_frame_idle(context)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
  if (et_g3c4_ranges_overlap(
          token_ids, 3u * sizeof(token_ids[0]), context, sizeof(*context)) ||
      et_g3c4_ranges_overlap(
          last_logits_output, 256u * sizeof(last_logits_output[0]),
          context, sizeof(*context))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  if (et_g3c4_prefill_reject_owned_aliases(
          context, token_ids, last_logits_output) != 0)
    return et_g3c4_error_state.category;
  memset(&scratch, 0, sizeof(scratch));
  memset(binding_identities, 0, sizeof(binding_identities));
  memset(binding_values, 0, sizeof(binding_values));
  memcpy(&epsilon, &epsilon_bits, sizeof(epsilon));
  if (et_g3c4_token_runtime_discover(
          et_n2_kernel_provider_v1(), &n2_runtime) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_create_v1(
              1u, 1u, 2u, 4u, 2u, &candidate_cache, &error),
          &error) != 0)
    goto fail;

  inputs[0] = et_g3c4_view(
      (void *)token_ids, 3u * sizeof(token_ids[0]), "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[10];
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.embedding-forward",
          "g3c4.embedding.forward", 4u, token_embedding_row, inputs, 2u,
          et_g3c4_view(scratch.et, sizeof(scratch.et),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(
      positions, sizeof(positions), "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[13];
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.embedding-forward",
          "g3c4.embedding.forward", 4u, position_embedding_row,
          inputs, 2u,
          et_g3c4_view(scratch.ep, sizeof(scratch.ep),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;

#define ET_G3C4_PREFILL3_RESIDUAL(source_a, source_b, target) do { \
  inputs[0] = et_g3c4_view( \
      (source_a), sizeof(source_a), "f32", 3u, d4_shape); \
  inputs[1] = et_g3c4_view( \
      (source_b), sizeof(source_b), "f32", 3u, d4_shape); \
  if (et_g3c4_token_dispatch( \
          n2_runtime, "kernel.residual", "residual.forward", \
          3u, d4_shape, inputs, 2u, \
          et_g3c4_view((target), sizeof(target), \
                       "f32", 3u, d4_shape)) != 0) \
    goto fail; \
} while (0)

#define ET_G3C4_PREFILL3_NORM(source, gamma_index, beta_index, target) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", 3u, d4_shape); \
  inputs[1] = context->pins.views[(gamma_index)]; \
  inputs[2] = context->pins.views[(beta_index)]; \
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL); \
  if (et_g3c4_token_dispatch( \
          et_g3c4_forward_runtime, "g3c4.layer-norm", \
          "g3c4.layer-norm.forward", 3u, d4_shape, inputs, 4u, \
          et_g3c4_view((target), sizeof(target), \
                       "f32", 3u, d4_shape)) != 0) \
    goto fail; \
} while (0)

#define ET_G3C4_PREFILL3_LINEAR(weight_index, source, target, row) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", 3u, \
      sizeof(source) == sizeof(scratch.fu) ? d8_shape : d4_shape); \
  inputs[1] = context->pins.views[(weight_index)]; \
  output = et_g3c4_view( \
      (target), sizeof(target), "f32", 3u, \
      sizeof(target) == sizeof(scratch.fu) ? d8_shape : \
      (sizeof(target) == sizeof(scratch.z) ? \
          (const uint64_t[3]){1u, 3u, 256u} : d4_shape)); \
  if (et_g3c4_token_dispatch( \
          et_g3c4_forward_runtime, "g3c4.linear", \
          "g3c4.linear.forward-no-bias", 4u, (row), \
          inputs, 2u, output) != 0) \
    goto fail; \
} while (0)

#define ET_G3C4_PREFILL3_LAYOUT(operation, source, source_rank, source_shape, \
                               target, target_rank, target_shape) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", (source_rank), (source_shape)); \
  if (et_g3c4_token_dispatch( \
          et_g3c4_forward_runtime, "g3c4.head-layout", (operation), \
          4u, head_layout_row, inputs, 1u, \
          et_g3c4_view((target), sizeof(target), \
                       "f32", (target_rank), (target_shape))) != 0) \
    goto fail; \
} while (0)

  ET_G3C4_PREFILL3_RESIDUAL(scratch.et, scratch.ep, scratch.x);
  ET_G3C4_PREFILL3_NORM(scratch.x, 7u, 6u, scratch.n1);
  ET_G3C4_PREFILL3_LINEAR(2u, scratch.n1, scratch.qt, linear_d4_d4);
  ET_G3C4_PREFILL3_LINEAR(0u, scratch.n1, scratch.kt, linear_d4_d4);
  ET_G3C4_PREFILL3_LINEAR(3u, scratch.n1, scratch.vt, linear_d4_d4);
  ET_G3C4_PREFILL3_LAYOUT(
      "g3c4.heads.split.forward", scratch.qt, 3u, d4_shape,
      scratch.qh, 4u, heads_shape);
  ET_G3C4_PREFILL3_LAYOUT(
      "g3c4.heads.split.forward", scratch.kt, 3u, d4_shape,
      scratch.kh, 4u, heads_shape);
  ET_G3C4_PREFILL3_LAYOUT(
      "g3c4.heads.split.forward", scratch.vt, 3u, d4_shape,
      scratch.vh, 4u, heads_shape);

  append_counts = et_g3c4_view(
      &append_count, sizeof(append_count), "i64", 1u, append_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_begin_v1(
              candidate_cache, 3u, &append_counts, &transaction, &error),
          &error) != 0)
    goto fail;
  staged_keys = et_g3c4_view(
      scratch.kh, sizeof(scratch.kh), "f32", 4u, heads_shape);
  staged_values = et_g3c4_view(
      scratch.vh, sizeof(scratch.vh), "f32", 4u, heads_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_stage_layer_v1(
              transaction, 0u, &staged_keys, &staged_values, &error),
          &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_begin_v1(
              transaction, 0u, &transaction_view, &error), &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_tensors_v1(
              transaction_view, &cached_keys, &cached_values,
              &effective_lengths, &key_keep, &error), &error) != 0)
    goto fail;
  if (cached_keys == NULL || cached_values == NULL ||
      effective_lengths == NULL || key_keep == NULL ||
      effective_lengths->data == NULL || key_keep->data == NULL ||
      *(const int64_t *)effective_lengths->data != 3) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  for (index = 0u; index < 3u; index++)
    for (key = 0u; key < 4u; key++)
      causal_keep[index * 4u + key] =
          ((const uint8_t *)key_keep->data)[key] != 0u &&
          key_positions[key] <= positions[index] ? 1u : 0u;
  inputs[0] = et_g3c4_view(
      scratch.qh, sizeof(scratch.qh), "f32", 4u, heads_shape);
  inputs[1] = *cached_keys;
  inputs[2] = *cached_values;
  inputs[3] = et_g3c4_view(
      positions, sizeof(positions), "i64", 2u, attention_query_shape);
  inputs[4] = et_g3c4_view(
      key_positions, sizeof(key_positions), "i64", 2u,
      attention_key_shape);
  inputs[5] = et_g3c4_view(
      causal_keep, sizeof(causal_keep), "bool", 3u,
      attention_mask_shape);
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.causal-attention",
          "g3c4.causal-attention.forward", 6u, attention_row,
          inputs, 6u,
          et_g3c4_view(scratch.ah, sizeof(scratch.ah),
                       "f32", 4u, heads_shape)) != 0)
    goto fail;
  if (et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();

  ET_G3C4_PREFILL3_LAYOUT(
      "g3c4.heads.merge.forward", scratch.ah, 4u, heads_shape,
      scratch.at, 3u, d4_shape);
  ET_G3C4_PREFILL3_LINEAR(1u, scratch.at, scratch.ao, linear_d4_d4);
  ET_G3C4_PREFILL3_RESIDUAL(scratch.x, scratch.ao, scratch.r);
  ET_G3C4_PREFILL3_NORM(scratch.r, 9u, 8u, scratch.n2);
  ET_G3C4_PREFILL3_LINEAR(5u, scratch.n2, scratch.fu, linear_d4_d8);
  inputs[0] = et_g3c4_view(
      scratch.fu, sizeof(scratch.fu), "f32", 3u, d8_shape);
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.gelu", "g3c4.gelu.forward",
          3u, d8_shape, inputs, 1u,
          et_g3c4_view(scratch.fg, sizeof(scratch.fg),
                       "f32", 3u, d8_shape)) != 0)
    goto fail;
  ET_G3C4_PREFILL3_LINEAR(4u, scratch.fg, scratch.fd, linear_d8_d4);
  ET_G3C4_PREFILL3_RESIDUAL(scratch.r, scratch.fd, scratch.y);
  ET_G3C4_PREFILL3_NORM(scratch.y, 12u, 11u, scratch.nf);
  ET_G3C4_PREFILL3_LINEAR(10u, scratch.nf, scratch.z, linear_d4_v256);

#undef ET_G3C4_PREFILL3_LAYOUT
#undef ET_G3C4_PREFILL3_LINEAR
#undef ET_G3C4_PREFILL3_NORM
#undef ET_G3C4_PREFILL3_RESIDUAL

  if (et_g3c4_capture_f32(
          et_g3c4_model_pins_check_internal(&context->pins, &f32_error),
          &f32_error) != 0)
    goto fail;
  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &context->pins.views[index];
    if (view->data == NULL ||
        view->byte_length > sizeof(binding_values) - binding_offset) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      goto fail;
    }
    binding_identities[index] = context->pins.identities[index];
    memcpy(binding_values + binding_offset, view->data, view->byte_length);
    binding_offset += view->byte_length;
  }
  if (binding_offset != sizeof(binding_values)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_commit_v1(&transaction, &error),
          &error) != 0)
    goto fail;
  et_kernel_runtime_destroy(n2_runtime);
  n2_runtime = NULL;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    goto fail;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    goto fail;
#endif
  old_cache = context->cache;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_destroy_v1(&old_cache, &error), &error) != 0)
    goto fail;

  context->cache = candidate_cache;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  context->p2g2_a2_read.cache = candidate_cache;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  context->p2g2_a2_staged.cache = candidate_cache;
#endif
  candidate_cache = NULL;
  memcpy(context->prefill_binding_identities, binding_identities,
         sizeof(binding_identities));
  memcpy(context->prefill_binding_values, binding_values,
         sizeof(binding_values));
  memcpy(context->prefill_tokens, token_ids,
         sizeof(context->prefill_tokens));
  context->prefill_binding_ready = 1u;
  memcpy(last_logits_output, scratch.z + 2u * 256u,
         256u * sizeof(last_logits_output[0]));
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (transaction_view != NULL &&
      et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();
  if (transaction != NULL &&
      et_a2_kv_cache_transaction_abort_v1(&transaction, &error) != 0)
    abort();
  if (candidate_cache != NULL &&
      et_a2_kv_cache_destroy_v1(&candidate_cache, &error) != 0)
    abort();
  if (n2_runtime != NULL) et_kernel_runtime_destroy(n2_runtime);
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}

#ifdef ET_G3C4_PREFILL1_PRIVATE
int64_t et_g3c4_private_prefill1_v1(
    void *candidate, int64_t token_id,
    float last_logits_output[256]) {
  static const uint64_t ids_shape[2] = {1u, 1u};
  static const uint64_t token_embedding_row[4] = {1u, 1u, 256u, 4u};
  static const uint64_t position_embedding_row[4] = {1u, 1u, 4u, 4u};
  static const uint64_t d4_shape[3] = {1u, 1u, 4u};
  static const uint64_t d8_shape[3] = {1u, 1u, 8u};
  static const uint64_t heads_shape[4] = {1u, 2u, 1u, 2u};
  static const uint64_t head_layout_row[4] = {1u, 1u, 2u, 2u};
  static const uint64_t linear_d4_d4[4] = {1u, 1u, 4u, 4u};
  static const uint64_t linear_d4_d8[4] = {1u, 1u, 4u, 8u};
  static const uint64_t linear_d8_d4[4] = {1u, 1u, 8u, 4u};
  static const uint64_t linear_d4_v256[4] = {1u, 1u, 4u, 256u};
  static const uint64_t attention_row[6] = {1u, 2u, 2u, 1u, 4u, 2u};
  static const uint64_t attention_query_shape[2] = {1u, 1u};
  static const uint64_t attention_key_shape[2] = {1u, 4u};
  static const uint64_t attention_mask_shape[3] = {1u, 1u, 4u};
  static const uint64_t append_shape[1] = {1u};
  et_g3c4_context_internal *context;
  et_g3c4_token_forward_scratch scratch;
  et_kernel_runtime *g3n_runtime = NULL;
  et_kernel_runtime *n2_runtime = NULL;
  et_a2_kv_cache *candidate_cache = NULL;
  et_a2_kv_cache *old_cache;
  et_a2_kv_cache_transaction *transaction = NULL;
  et_a2_kv_cache_transaction_view *transaction_view = NULL;
  const et_kernel_tensor_view_v1 *cached_keys = NULL;
  const et_kernel_tensor_view_v1 *cached_values = NULL;
  const et_kernel_tensor_view_v1 *effective_lengths = NULL;
  const et_kernel_tensor_view_v1 *key_keep = NULL;
  et_kernel_tensor_view_v1 inputs[6];
  et_kernel_tensor_view_v1 output;
  et_kernel_tensor_view_v1 append_counts;
  et_kernel_tensor_view_v1 staged_keys;
  et_kernel_tensor_view_v1 staged_values;
  const void *binding_identities[14];
  unsigned char binding_values[4768];
  int64_t committed_tokens[3] = {token_id, 0, 0};
  et_kernel_error error;
  et_f32_tensor_error f32_error;
  et_g3c4_error_state_internal first;
  int64_t position = 0;
  int64_t key_positions[4] = {0, 1, 2, 3};
  int64_t append_count = 1;
  uint8_t causal_keep[4];
  uint32_t epsilon_bits = UINT32_C(0x3727c5ac);
  float epsilon;
  size_t index;
  size_t key;
  size_t binding_offset = 0u;

  et_g3c4_error_reset_internal();
  if (token_id < 0 || token_id > 255) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return et_g3c4_error_state.category;
  }
  if (!et_g3c4_range_valid(
          last_logits_output, 256u * sizeof(last_logits_output[0])) ||
      (uintptr_t)last_logits_output % _Alignof(float) != 0u) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (!((context->call_kind == 0 && context->budget == 0) ||
        (context->call_kind == 2 &&
         (context->budget == 0 || context->budget == 1))) ||
      !et_g3c4_token_frame_idle(context)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
  if (et_g3c4_ranges_overlap(
          last_logits_output, 256u * sizeof(last_logits_output[0]),
          context, sizeof(*context))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  if (et_g3c4_prefill1_reject_output_aliases(
          context, last_logits_output) != 0)
    return et_g3c4_error_state.category;

  memset(&scratch, 0, sizeof(scratch));
  memset(binding_identities, 0, sizeof(binding_identities));
  memset(binding_values, 0, sizeof(binding_values));
  memcpy(&epsilon, &epsilon_bits, sizeof(epsilon));
  if (et_g3c4_token_runtime_discover(
          et_g3n_kernel_provider_v1(), &g3n_runtime) != 0)
    goto fail;
  if (et_g3c4_token_runtime_discover(
          et_n2_kernel_provider_v1(), &n2_runtime) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_create_v1(
              1u, 1u, 2u, 4u, 2u, &candidate_cache, &error),
          &error) != 0)
    goto fail;

  inputs[0] = et_g3c4_view(
      &token_id, sizeof(token_id), "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[10];
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.embedding-forward", "g3n.embedding.forward",
          4u, token_embedding_row, inputs, 2u,
          et_g3c4_view(scratch.et, sizeof(scratch.et),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(
      &position, sizeof(position), "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[13];
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.embedding-forward",
          "g3c4.embedding.forward", 4u, position_embedding_row,
          inputs, 2u,
          et_g3c4_view(scratch.ep, sizeof(scratch.ep),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;

#define ET_G3C4_PREFILL1_RESIDUAL(source_a, source_b, target) do { \
  inputs[0] = et_g3c4_view( \
      (source_a), sizeof(source_a), "f32", 3u, d4_shape); \
  inputs[1] = et_g3c4_view( \
      (source_b), sizeof(source_b), "f32", 3u, d4_shape); \
  if (et_g3c4_token_dispatch( \
          g3n_runtime, "g3n.residual-forward", "g3n.residual.forward", \
          3u, d4_shape, inputs, 2u, \
          et_g3c4_view((target), sizeof(target), \
                       "f32", 3u, d4_shape)) != 0) \
    goto fail; \
} while (0)

#define ET_G3C4_PREFILL1_NORM(source, gamma_index, beta_index, target) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", 3u, d4_shape); \
  inputs[1] = context->pins.views[(gamma_index)]; \
  inputs[2] = context->pins.views[(beta_index)]; \
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL); \
  if (et_g3c4_token_dispatch( \
          g3n_runtime, "g3n.layer-norm-forward", \
          "g3n.layer-norm.forward", 3u, d4_shape, inputs, 4u, \
          et_g3c4_view((target), sizeof(target), \
                       "f32", 3u, d4_shape)) != 0) \
    goto fail; \
} while (0)

#define ET_G3C4_PREFILL1_LINEAR(weight_index, source, target, row) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", 3u, \
      sizeof(source) == sizeof(scratch.fu) ? d8_shape : d4_shape); \
  inputs[1] = context->pins.views[(weight_index)]; \
  output = et_g3c4_view( \
      (target), sizeof(target), "f32", 3u, \
      sizeof(target) == sizeof(scratch.fu) ? d8_shape : \
      (sizeof(target) == sizeof(scratch.z) ? \
          (const uint64_t[3]){1u, 1u, 256u} : d4_shape)); \
  if (et_g3c4_token_dispatch( \
          g3n_runtime, "g3n.linear-forward", \
          "g3n.linear.forward-no-bias", 4u, (row), \
          inputs, 2u, output) != 0) \
    goto fail; \
} while (0)

#define ET_G3C4_PREFILL1_LAYOUT(operation, source, source_rank, source_shape, \
                               target, target_rank, target_shape) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", (source_rank), (source_shape)); \
  if (et_g3c4_token_dispatch( \
          g3n_runtime, "g3n.head-layout-forward", (operation), \
          4u, head_layout_row, inputs, 1u, \
          et_g3c4_view((target), sizeof(target), \
                       "f32", (target_rank), (target_shape))) != 0) \
    goto fail; \
} while (0)

  ET_G3C4_PREFILL1_RESIDUAL(scratch.et, scratch.ep, scratch.x);
  ET_G3C4_PREFILL1_NORM(scratch.x, 7u, 6u, scratch.n1);
  ET_G3C4_PREFILL1_LINEAR(2u, scratch.n1, scratch.qt, linear_d4_d4);
  ET_G3C4_PREFILL1_LINEAR(0u, scratch.n1, scratch.kt, linear_d4_d4);
  ET_G3C4_PREFILL1_LINEAR(3u, scratch.n1, scratch.vt, linear_d4_d4);
  ET_G3C4_PREFILL1_LAYOUT(
      "g3n.heads.split.forward", scratch.qt, 3u, d4_shape,
      scratch.qh, 4u, heads_shape);
  ET_G3C4_PREFILL1_LAYOUT(
      "g3n.heads.split.forward", scratch.kt, 3u, d4_shape,
      scratch.kh, 4u, heads_shape);
  ET_G3C4_PREFILL1_LAYOUT(
      "g3n.heads.split.forward", scratch.vt, 3u, d4_shape,
      scratch.vh, 4u, heads_shape);

  append_counts = et_g3c4_view(
      &append_count, sizeof(append_count), "i64", 1u, append_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_begin_v1(
              candidate_cache, 1u, &append_counts, &transaction, &error),
          &error) != 0)
    goto fail;
  staged_keys = et_g3c4_view(
      scratch.kh, sizeof(scratch.kh), "f32", 4u, heads_shape);
  staged_values = et_g3c4_view(
      scratch.vh, sizeof(scratch.vh), "f32", 4u, heads_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_stage_layer_v1(
              transaction, 0u, &staged_keys, &staged_values, &error),
          &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_begin_v1(
              transaction, 0u, &transaction_view, &error), &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_tensors_v1(
              transaction_view, &cached_keys, &cached_values,
              &effective_lengths, &key_keep, &error), &error) != 0)
    goto fail;
  if (cached_keys == NULL || cached_values == NULL ||
      effective_lengths == NULL || key_keep == NULL ||
      effective_lengths->data == NULL || key_keep->data == NULL ||
      *(const int64_t *)effective_lengths->data != 1) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  for (key = 0u; key < 4u; key++)
    causal_keep[key] =
        ((const uint8_t *)key_keep->data)[key] != 0u &&
        key_positions[key] <= position ? 1u : 0u;
  inputs[0] = et_g3c4_view(
      scratch.qh, sizeof(scratch.qh), "f32", 4u, heads_shape);
  inputs[1] = *cached_keys;
  inputs[2] = *cached_values;
  inputs[3] = et_g3c4_view(
      &position, sizeof(position), "i64", 2u, attention_query_shape);
  inputs[4] = et_g3c4_view(
      key_positions, sizeof(key_positions), "i64", 2u,
      attention_key_shape);
  inputs[5] = et_g3c4_view(
      causal_keep, sizeof(causal_keep), "bool", 3u,
      attention_mask_shape);
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.causal-attention",
          "g3c4.causal-attention.forward", 6u, attention_row,
          inputs, 6u,
          et_g3c4_view(scratch.ah, sizeof(scratch.ah),
                       "f32", 4u, heads_shape)) != 0)
    goto fail;
  if (et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();

  ET_G3C4_PREFILL1_LAYOUT(
      "g3n.heads.merge.forward", scratch.ah, 4u, heads_shape,
      scratch.at, 3u, d4_shape);
  ET_G3C4_PREFILL1_LINEAR(1u, scratch.at, scratch.ao, linear_d4_d4);
  ET_G3C4_PREFILL1_RESIDUAL(scratch.x, scratch.ao, scratch.r);
  ET_G3C4_PREFILL1_NORM(scratch.r, 9u, 8u, scratch.n2);
  ET_G3C4_PREFILL1_LINEAR(5u, scratch.n2, scratch.fu, linear_d4_d8);
  inputs[0] = et_g3c4_view(
      scratch.fu, sizeof(scratch.fu), "f32", 3u, d8_shape);
  if (et_g3c4_token_dispatch(
          n2_runtime, "kernel.activation", "gelu.forward",
          3u, d8_shape, inputs, 1u,
          et_g3c4_view(scratch.fg, sizeof(scratch.fg),
                       "f32", 3u, d8_shape)) != 0)
    goto fail;
  ET_G3C4_PREFILL1_LINEAR(4u, scratch.fg, scratch.fd, linear_d8_d4);
  ET_G3C4_PREFILL1_RESIDUAL(scratch.r, scratch.fd, scratch.y);
  ET_G3C4_PREFILL1_NORM(scratch.y, 12u, 11u, scratch.nf);
  ET_G3C4_PREFILL1_LINEAR(10u, scratch.nf, scratch.z, linear_d4_v256);

#undef ET_G3C4_PREFILL1_LAYOUT
#undef ET_G3C4_PREFILL1_LINEAR
#undef ET_G3C4_PREFILL1_NORM
#undef ET_G3C4_PREFILL1_RESIDUAL

  if (et_g3c4_capture_f32(
          et_g3c4_model_pins_check_internal(&context->pins, &f32_error),
          &f32_error) != 0)
    goto fail;
  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &context->pins.views[index];
    if (view->data == NULL ||
        view->byte_length > sizeof(binding_values) - binding_offset) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      goto fail;
    }
    binding_identities[index] = context->pins.identities[index];
    memcpy(binding_values + binding_offset, view->data, view->byte_length);
    binding_offset += view->byte_length;
  }
  if (binding_offset != sizeof(binding_values)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_commit_v1(&transaction, &error),
          &error) != 0)
    goto fail;
  et_kernel_runtime_destroy(n2_runtime);
  n2_runtime = NULL;
  et_kernel_runtime_destroy(g3n_runtime);
  g3n_runtime = NULL;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    goto fail;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    goto fail;
#endif
  old_cache = context->cache;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_destroy_v1(&old_cache, &error), &error) != 0)
    goto fail;

  context->cache = candidate_cache;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  context->p2g2_a2_read.cache = candidate_cache;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  context->p2g2_a2_staged.cache = candidate_cache;
#endif
  candidate_cache = NULL;
  memcpy(context->prefill_binding_identities, binding_identities,
         sizeof(binding_identities));
  memcpy(context->prefill_binding_values, binding_values,
         sizeof(binding_values));
  memcpy(context->prefill_tokens, committed_tokens,
         sizeof(context->prefill_tokens));
  context->prefill_binding_ready = 1u;
  memcpy(last_logits_output, scratch.z, sizeof(scratch.z));
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (transaction_view != NULL &&
      et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();
  if (transaction != NULL &&
      et_a2_kv_cache_transaction_abort_v1(&transaction, &error) != 0)
    abort();
  if (candidate_cache != NULL &&
      et_a2_kv_cache_destroy_v1(&candidate_cache, &error) != 0)
    abort();
  if (n2_runtime != NULL) et_kernel_runtime_destroy(n2_runtime);
  if (g3n_runtime != NULL) et_kernel_runtime_destroy(g3n_runtime);
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}

#ifdef ET_G3C4_PREFILL2_PRIVATE
typedef struct et_g3c4_prefill2_scratch {
  float et[8], ep[8], x[8], n1[8];
  float qt[8], kt[8], vt[8];
  float qh[8], kh[8], vh[8], ah[8];
  float at[8], ao[8], r[8], n2[8];
  float fu[16], fg[16], fd[8], y[8], nf[8], z[512];
} et_g3c4_prefill2_scratch;

static int64_t et_g3c4_prefill2_impl(
    void *candidate, const int64_t token_ids[2],
    float last_logits_output[256],
    const et_g3c4_input_internal *owned_input,
    const et_kernel_tensor_view_v1 *owned_view) {
  static const uint64_t ids_shape[2] = {1u, 2u};
  static const uint64_t token_embedding_row[4] = {1u, 2u, 256u, 4u};
  static const uint64_t position_embedding_row[4] = {1u, 2u, 4u, 4u};
  static const uint64_t d4_shape[3] = {1u, 2u, 4u};
  static const uint64_t d8_shape[3] = {1u, 2u, 8u};
  static const uint64_t heads_shape[4] = {1u, 2u, 2u, 2u};
  static const uint64_t head_layout_row[4] = {1u, 2u, 2u, 2u};
  static const uint64_t linear_d4_d4[4] = {1u, 2u, 4u, 4u};
  static const uint64_t linear_d4_d8[4] = {1u, 2u, 4u, 8u};
  static const uint64_t linear_d8_d4[4] = {1u, 2u, 8u, 4u};
  static const uint64_t linear_d4_v256[4] = {1u, 2u, 4u, 256u};
  static const uint64_t attention_row[6] = {1u, 2u, 2u, 2u, 4u, 2u};
  static const uint64_t attention_query_shape[2] = {1u, 2u};
  static const uint64_t attention_key_shape[2] = {1u, 4u};
  static const uint64_t attention_mask_shape[3] = {1u, 2u, 4u};
  static const uint64_t append_shape[1] = {1u};
  et_g3c4_context_internal *context;
  et_g3c4_prefill2_scratch scratch;
  et_kernel_runtime *n3k_runtime = NULL;
  et_kernel_runtime *n2_runtime = NULL;
  et_a2_kv_cache *candidate_cache = NULL;
  et_a2_kv_cache *old_cache;
  et_a2_kv_cache_transaction *transaction = NULL;
  et_a2_kv_cache_transaction_view *transaction_view = NULL;
  const et_kernel_tensor_view_v1 *cached_keys = NULL;
  const et_kernel_tensor_view_v1 *cached_values = NULL;
  const et_kernel_tensor_view_v1 *effective_lengths = NULL;
  const et_kernel_tensor_view_v1 *key_keep = NULL;
  et_kernel_tensor_view_v1 inputs[6];
  et_kernel_tensor_view_v1 output;
  et_kernel_tensor_view_v1 append_counts;
  et_kernel_tensor_view_v1 staged_keys;
  et_kernel_tensor_view_v1 staged_values;
  const void *binding_identities[14];
  unsigned char binding_values[4768];
  int64_t committed_tokens[3];
  et_kernel_error error;
  et_f32_tensor_error f32_error;
  et_g3c4_error_state_internal first;
  int64_t positions[2] = {0, 1};
  int64_t key_positions[4] = {0, 1, 2, 3};
  int64_t append_count = 2;
  uint8_t causal_keep[8];
  uint32_t epsilon_bits = UINT32_C(0x3727c5ac);
  float epsilon;
  size_t index;
  size_t key;
  size_t binding_offset = 0u;

  et_g3c4_error_reset_internal();
  if (!et_g3c4_range_valid(token_ids, 2u * sizeof(token_ids[0])) ||
      !et_g3c4_range_valid(
          last_logits_output, 256u * sizeof(last_logits_output[0])) ||
      (uintptr_t)token_ids % _Alignof(int64_t) != 0u ||
      (uintptr_t)last_logits_output % _Alignof(float) != 0u ||
      et_g3c4_ranges_overlap(
          token_ids, 2u * sizeof(token_ids[0]),
          last_logits_output, 256u * sizeof(last_logits_output[0]))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  for (index = 0u; index < 2u; index++)
    if (token_ids[index] < 0 || token_ids[index] > 255) {
      (void)et_g3c4_fail(
          ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
      return et_g3c4_error_state.category;
    }
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  /* Only prompt_prefill may pass the active owned-I1 borrow for budget two.
   * The standalone raw-pointer entry below never carries that authority. */
  if (context->budget == 2 &&
      (owned_input == NULL || owned_view == NULL ||
       owned_input->tensor == NULL || owned_input->length != 2 ||
       owned_view->data != token_ids || owned_view->rank != 2u ||
       owned_view->shape == NULL || owned_view->shape[0] != 1u ||
       owned_view->shape[1] != 2u)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  if (!((context->call_kind == 0 && context->budget == 0) ||
        (context->call_kind == 2 &&
         (context->budget == 0 || context->budget == 1 ||
          ET_G3C4_P2_G2_TUPLE(2, context->budget)))) ||
      !et_g3c4_token_frame_idle(context)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  if (et_g3c4_ranges_overlap(
          token_ids, 2u * sizeof(token_ids[0]), context, sizeof(*context)) ||
      et_g3c4_ranges_overlap(
          last_logits_output, 256u * sizeof(last_logits_output[0]),
          context, sizeof(*context))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  if (et_g3c4_prefill2_reject_owned_aliases(
          context, token_ids, last_logits_output) != 0)
    return et_g3c4_error_state.category;

  committed_tokens[0] = token_ids[0];
  committed_tokens[1] = token_ids[1];
  committed_tokens[2] = 0;
  memset(&scratch, 0, sizeof(scratch));
  memset(binding_identities, 0, sizeof(binding_identities));
  memset(binding_values, 0, sizeof(binding_values));
  memcpy(&epsilon, &epsilon_bits, sizeof(epsilon));
  if (et_g3c4_token_runtime_discover(
          et_n3k_kernel_provider_v1(), &n3k_runtime) != 0)
    goto fail;
  if (et_g3c4_token_runtime_discover(
          et_n2_kernel_provider_v1(), &n2_runtime) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_create_v1(
              1u, 1u, 2u, 4u, 2u, &candidate_cache, &error),
          &error) != 0)
    goto fail;

  inputs[0] = et_g3c4_view(
      (void *)token_ids, 2u * sizeof(token_ids[0]), "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[10];
  if (et_g3c4_token_dispatch(
          n3k_runtime, "n3k.embedding-forward", "n3k.embedding.forward",
          4u, token_embedding_row, inputs, 2u,
          et_g3c4_view(scratch.et, sizeof(scratch.et),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(
      positions, sizeof(positions), "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[13];
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.embedding-forward",
          "g3c4.embedding.forward", 4u, position_embedding_row,
          inputs, 2u,
          et_g3c4_view(scratch.ep, sizeof(scratch.ep),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;

#define ET_G3C4_PREFILL2_RESIDUAL(source_a, source_b, target) do { \
  inputs[0] = et_g3c4_view( \
      (source_a), sizeof(source_a), "f32", 3u, d4_shape); \
  inputs[1] = et_g3c4_view( \
      (source_b), sizeof(source_b), "f32", 3u, d4_shape); \
  if (et_g3c4_token_dispatch( \
          n3k_runtime, "n3k.residual", "n3k.residual.forward", \
          3u, d4_shape, inputs, 2u, \
          et_g3c4_view((target), sizeof(target), \
                       "f32", 3u, d4_shape)) != 0) \
    goto fail; \
} while (0)

#define ET_G3C4_PREFILL2_NORM(source, gamma_index, beta_index, target) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", 3u, d4_shape); \
  inputs[1] = context->pins.views[(gamma_index)]; \
  inputs[2] = context->pins.views[(beta_index)]; \
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL); \
  if (et_g3c4_token_dispatch( \
          n2_runtime, "kernel.norm", "layer-norm.forward", \
          3u, d4_shape, inputs, 4u, \
          et_g3c4_view((target), sizeof(target), \
                       "f32", 3u, d4_shape)) != 0) \
    goto fail; \
} while (0)

#define ET_G3C4_PREFILL2_LINEAR(weight_index, source, target, row) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", 3u, \
      sizeof(source) == sizeof(scratch.fu) ? d8_shape : d4_shape); \
  inputs[1] = context->pins.views[(weight_index)]; \
  output = et_g3c4_view( \
      (target), sizeof(target), "f32", 3u, \
      sizeof(target) == sizeof(scratch.fu) ? d8_shape : \
      (sizeof(target) == sizeof(scratch.z) ? \
          (const uint64_t[3]){1u, 2u, 256u} : d4_shape)); \
  if (et_g3c4_token_dispatch( \
          n3k_runtime, "n3k.linear", \
          "n3k.linear.forward-no-bias", 4u, (row), \
          inputs, 2u, output) != 0) \
    goto fail; \
} while (0)

#define ET_G3C4_PREFILL2_LAYOUT(operation, source, source_rank, source_shape, \
                               target, target_rank, target_shape) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", (source_rank), (source_shape)); \
  if (et_g3c4_token_dispatch( \
          n3k_runtime, "n3k.head-layout", (operation), \
          4u, head_layout_row, inputs, 1u, \
          et_g3c4_view((target), sizeof(target), \
                       "f32", (target_rank), (target_shape))) != 0) \
    goto fail; \
} while (0)

  ET_G3C4_PREFILL2_RESIDUAL(scratch.et, scratch.ep, scratch.x);
  ET_G3C4_PREFILL2_NORM(scratch.x, 7u, 6u, scratch.n1);
  ET_G3C4_PREFILL2_LINEAR(2u, scratch.n1, scratch.qt, linear_d4_d4);
  ET_G3C4_PREFILL2_LINEAR(0u, scratch.n1, scratch.kt, linear_d4_d4);
  ET_G3C4_PREFILL2_LINEAR(3u, scratch.n1, scratch.vt, linear_d4_d4);
  ET_G3C4_PREFILL2_LAYOUT(
      "n3k.heads.split.forward", scratch.qt, 3u, d4_shape,
      scratch.qh, 4u, heads_shape);
  ET_G3C4_PREFILL2_LAYOUT(
      "n3k.heads.split.forward", scratch.kt, 3u, d4_shape,
      scratch.kh, 4u, heads_shape);
  ET_G3C4_PREFILL2_LAYOUT(
      "n3k.heads.split.forward", scratch.vt, 3u, d4_shape,
      scratch.vh, 4u, heads_shape);

  append_counts = et_g3c4_view(
      &append_count, sizeof(append_count), "i64", 1u, append_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_begin_v1(
              candidate_cache, 2u, &append_counts, &transaction, &error),
          &error) != 0)
    goto fail;
  staged_keys = et_g3c4_view(
      scratch.kh, sizeof(scratch.kh), "f32", 4u, heads_shape);
  staged_values = et_g3c4_view(
      scratch.vh, sizeof(scratch.vh), "f32", 4u, heads_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_stage_layer_v1(
              transaction, 0u, &staged_keys, &staged_values, &error),
          &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_begin_v1(
              transaction, 0u, &transaction_view, &error), &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_tensors_v1(
              transaction_view, &cached_keys, &cached_values,
              &effective_lengths, &key_keep, &error), &error) != 0)
    goto fail;
  if (cached_keys == NULL || cached_values == NULL ||
      effective_lengths == NULL || key_keep == NULL ||
      effective_lengths->data == NULL || key_keep->data == NULL ||
      *(const int64_t *)effective_lengths->data != 2) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  for (index = 0u; index < 2u; index++)
    for (key = 0u; key < 4u; key++)
      causal_keep[index * 4u + key] =
          ((const uint8_t *)key_keep->data)[key] != 0u &&
          key_positions[key] <= positions[index] ? 1u : 0u;
  inputs[0] = et_g3c4_view(
      scratch.qh, sizeof(scratch.qh), "f32", 4u, heads_shape);
  inputs[1] = *cached_keys;
  inputs[2] = *cached_values;
  inputs[3] = et_g3c4_view(
      positions, sizeof(positions), "i64", 2u,
      attention_query_shape);
  inputs[4] = et_g3c4_view(
      key_positions, sizeof(key_positions), "i64", 2u,
      attention_key_shape);
  inputs[5] = et_g3c4_view(
      causal_keep, sizeof(causal_keep), "bool", 3u,
      attention_mask_shape);
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.causal-attention",
          "g3c4.causal-attention.forward", 6u, attention_row,
          inputs, 6u,
          et_g3c4_view(scratch.ah, sizeof(scratch.ah),
                       "f32", 4u, heads_shape)) != 0)
    goto fail;
  if (et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();

  ET_G3C4_PREFILL2_LAYOUT(
      "n3k.heads.merge.forward", scratch.ah, 4u, heads_shape,
      scratch.at, 3u, d4_shape);
  ET_G3C4_PREFILL2_LINEAR(1u, scratch.at, scratch.ao, linear_d4_d4);
  ET_G3C4_PREFILL2_RESIDUAL(scratch.x, scratch.ao, scratch.r);
  ET_G3C4_PREFILL2_NORM(scratch.r, 9u, 8u, scratch.n2);
  ET_G3C4_PREFILL2_LINEAR(5u, scratch.n2, scratch.fu, linear_d4_d8);
  inputs[0] = et_g3c4_view(
      scratch.fu, sizeof(scratch.fu), "f32", 3u, d8_shape);
  if (et_g3c4_token_dispatch(
          n3k_runtime, "n3k.gelu", "n3k.gelu.forward",
          3u, d8_shape, inputs, 1u,
          et_g3c4_view(scratch.fg, sizeof(scratch.fg),
                       "f32", 3u, d8_shape)) != 0)
    goto fail;
  ET_G3C4_PREFILL2_LINEAR(4u, scratch.fg, scratch.fd, linear_d8_d4);
  ET_G3C4_PREFILL2_RESIDUAL(scratch.r, scratch.fd, scratch.y);
  ET_G3C4_PREFILL2_NORM(scratch.y, 12u, 11u, scratch.nf);
  ET_G3C4_PREFILL2_LINEAR(10u, scratch.nf, scratch.z, linear_d4_v256);

#undef ET_G3C4_PREFILL2_LAYOUT
#undef ET_G3C4_PREFILL2_LINEAR
#undef ET_G3C4_PREFILL2_NORM
#undef ET_G3C4_PREFILL2_RESIDUAL

  if (et_g3c4_capture_f32(
          et_g3c4_model_pins_check_internal(&context->pins, &f32_error),
          &f32_error) != 0)
    goto fail;
  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &context->pins.views[index];
    if (view->data == NULL ||
        view->byte_length > sizeof(binding_values) - binding_offset) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      goto fail;
    }
    binding_identities[index] = context->pins.identities[index];
    memcpy(binding_values + binding_offset, view->data, view->byte_length);
    binding_offset += view->byte_length;
  }
  if (binding_offset != sizeof(binding_values)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    goto fail;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    goto fail;
#endif
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_commit_v1(&transaction, &error),
          &error) != 0)
    goto fail;
  et_kernel_runtime_destroy(n2_runtime);
  n2_runtime = NULL;
  et_kernel_runtime_destroy(n3k_runtime);
  n3k_runtime = NULL;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    goto fail;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    goto fail;
#endif
  old_cache = context->cache;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_destroy_v1(&old_cache, &error), &error) != 0)
    goto fail;

  context->cache = candidate_cache;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  context->p2g2_a2_read.cache = candidate_cache;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  context->p2g2_a2_staged.cache = candidate_cache;
#endif
  candidate_cache = NULL;
  memcpy(context->prefill_binding_identities, binding_identities,
         sizeof(binding_identities));
  memcpy(context->prefill_binding_values, binding_values,
         sizeof(binding_values));
  memcpy(context->prefill_tokens, committed_tokens,
         sizeof(context->prefill_tokens));
  context->prefill_binding_ready = 1u;
  memcpy(last_logits_output, scratch.z + 256u,
         256u * sizeof(last_logits_output[0]));
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (transaction_view != NULL &&
      et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();
  if (transaction != NULL &&
      et_a2_kv_cache_transaction_abort_v1(&transaction, &error) != 0)
    abort();
  if (candidate_cache != NULL &&
      et_a2_kv_cache_destroy_v1(&candidate_cache, &error) != 0)
    abort();
  if (n2_runtime != NULL) et_kernel_runtime_destroy(n2_runtime);
  if (n3k_runtime != NULL) et_kernel_runtime_destroy(n3k_runtime);
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}

int64_t et_g3c4_private_prefill2_v1(
    void *candidate, const int64_t token_ids[2],
    float last_logits_output[256]) {
  return et_g3c4_prefill2_impl(
      candidate, token_ids, last_logits_output, NULL, NULL);
}
#endif

#ifdef ET_G3C4_PROMPT_PREFILL_PRIVATE
int64_t et_g3c4_private_prompt_prefill_preflight_v1(
    void *context_candidate, void *input_candidate, int64_t budget) {
  et_g3c4_context_internal *context;
  et_g3c4_input_internal *input;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_idle_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  input = et_g3c4_admit_input(input_candidate, 0);
  if (input == NULL) return et_g3c4_error_state.category;
  if (input->tensor == NULL || (input->length != 1 && input->length != 2))
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  if (((budget != 0 && budget != 1) ||
       input->length + budget > ET_G3C4_PENDING_TOTAL_LIMIT) &&
      !ET_G3C4_P2_G2_TUPLE(input->length, budget))
    return et_g3c4_fail(
        ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
#ifdef ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE
  if (budget == 2 && context->generator_policy[4] != 2)
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
#endif
  return 0;
}

static int et_g3c4_prompt_prefill_borrow(
    et_g3c4_input_internal *input, et_i64_tensor_borrow **borrow_output,
    const et_kernel_tensor_view_v1 **view_output) {
  et_i64_tensor_error error;
  const et_kernel_tensor_view_v1 *view;
  size_t index;
#ifdef ET_G3C4_P2_G1_PENDING_PRIVATE
  size_t stride0 = 0u, stride1 = 0u;
#endif

  if (et_g3c4_capture_i64(
          et_i64_tensor_borrow_begin_v1(
              input->tensor, borrow_output, &error), &error) != 0)
    return -1;
  if (et_g3c4_capture_i64(
          et_i64_tensor_borrow_view_v1(
              *borrow_output, view_output, &error), &error) != 0)
    return -1;
  view = *view_output;
#ifdef ET_G3C4_P2_G1_PENDING_PRIVATE
  if (et_g3c4_capture_i64(
          et_i64_tensor_stride_bytes_at_v1(
              input->tensor, 0u, &stride0, &error), &error) != 0 ||
      et_g3c4_capture_i64(
          et_i64_tensor_stride_bytes_at_v1(
              input->tensor, 1u, &stride1, &error), &error) != 0)
    return -1;
#endif
  if (view == NULL || view->struct_size != sizeof(*view) ||
      view->data == NULL ||
      !et_g3c4_range_valid(
          view->data, (size_t)input->length * sizeof(int64_t)) ||
      (uintptr_t)view->data % _Alignof(int64_t) != 0u ||
      view->byte_length != (size_t)input->length * sizeof(int64_t) ||
      view->dtype == NULL || strcmp(view->dtype, "i64") != 0 ||
      view->device == NULL || strcmp(view->device, "cpu") != 0 ||
      view->layout != ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR ||
      view->offset_bytes != 0u || view->rank != 2u ||
      view->shape == NULL || view->shape[0] != 1u ||
      view->shape[1] != (uint64_t)input->length
#ifdef ET_G3C4_P2_G1_PENDING_PRIVATE
      || stride0 != (size_t)input->length * sizeof(int64_t) ||
      stride1 != sizeof(int64_t)
#endif
      ) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return -1;
  }
  for (index = 0u; index < (size_t)input->length; index++)
    if (((const int64_t *)view->data)[index] < 0 ||
        ((const int64_t *)view->data)[index] > 255) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      return -1;
    }
  return 0;
}

#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
static int et_g3c4_prompt_prefill_reject_output_aliases(
    et_g3c4_output_internal *output, float last_logits_output[256]) {
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *view = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  int status = 0;

  if (et_g3c4_ranges_overlap(
          last_logits_output, 256u * sizeof(last_logits_output[0]),
          output, sizeof(*output))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return -1;
  }
  if (et_g3c4_capture_i64(
          et_i64_tensor_borrow_begin_v1(
              output->ids, &borrow, &error), &error) != 0)
    return -1;
  if (et_g3c4_capture_i64(
          et_i64_tensor_borrow_view_v1(borrow, &view, &error), &error) != 0) {
    status = -1;
    goto done;
  }
  if (view == NULL || view->rank != 1u || view->shape == NULL ||
      view->shape[0] != (uint64_t)output->generated_length ||
      view->byte_length !=
          (size_t)output->generated_length * sizeof(int64_t)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    status = -1;
  } else if (et_g3c4_ranges_overlap(
                 last_logits_output,
                 256u * sizeof(last_logits_output[0]),
                 view->data, view->byte_length)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    status = -1;
  }

done:
  if (status != 0) first = et_g3c4_error_snapshot_internal();
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
  if (status != 0) et_g3c4_error_restore_internal(first);
  return status;
}
#endif

int64_t et_g3c4_private_prompt_prefill_v1(
    void *context_candidate, void *input_candidate,
    float last_logits_output[256]) {
  et_g3c4_context_internal *context;
  et_g3c4_input_internal *input;
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *view = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  int64_t status;
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  et_g3c4_output_internal *pending_output = NULL;
#endif

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  input = et_g3c4_admit_input(input_candidate, 0);
  if (input == NULL) return et_g3c4_error_state.category;
  if (input->tensor == NULL || (input->length != 1 && input->length != 2))
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  if (context->call_kind != 2 ||
      (((context->budget != 0 && context->budget != 1) ||
        input->length + context->budget > ET_G3C4_PENDING_TOTAL_LIMIT) &&
       !ET_G3C4_P2_G2_TUPLE(input->length, context->budget)))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  if (et_g3c4_pending_output_lookup(context, &pending_output) != 0)
    return et_g3c4_error_state.category;
  if (pending_output == NULL ||
      pending_output->prompt_length != input->length ||
      pending_output->generated_length != context->budget)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
  if (!et_g3c4_range_valid(
          last_logits_output, 256u * sizeof(last_logits_output[0])) ||
      (uintptr_t)last_logits_output % _Alignof(float) != 0u ||
      et_g3c4_ranges_overlap(
          last_logits_output, 256u * sizeof(last_logits_output[0]),
          input, sizeof(*input)))
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  if (et_g3c4_prompt_prefill_reject_output_aliases(
          pending_output, last_logits_output) != 0)
    return et_g3c4_error_state.category;
#endif

  if (et_g3c4_prompt_prefill_borrow(input, &borrow, &view) != 0)
    goto fail;
  if (et_g3c4_ranges_overlap(
          last_logits_output, 256u * sizeof(last_logits_output[0]),
          view->data, view->byte_length)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    goto fail;
  }
#define ET_G3C4_PROMPT_CAT_INNER(a, b) a##b
#define ET_G3C4_PROMPT_CAT(a, b) ET_G3C4_PROMPT_CAT_INNER(a, b)
  if (input->length == 1)
    status = ET_G3C4_PROMPT_CAT(et_g3c4_private_pre, fill1_v1)(
        context, *(const int64_t *)view->data, last_logits_output);
  else {
#ifdef ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE
    if (context->budget == 2)
      status = et_g3c4_prefill2_impl(
          context, (const int64_t *)view->data,
          last_logits_output, input, view);
    else
#endif
      status = ET_G3C4_PROMPT_CAT(et_g3c4_private_pre, fill2_v1)(
          context, (const int64_t *)view->data, last_logits_output);
  }
#undef ET_G3C4_PROMPT_CAT
#undef ET_G3C4_PROMPT_CAT_INNER
  if (status != 0) goto fail;
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (borrow != NULL &&
      et_i64_tensor_borrow_end_v1(&borrow, &error) != 0)
    abort();
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}
#ifdef ET_G3C4_P2_G1_COORDINATOR_PRIVATE
int64_t et_g3c4_private_p2g1_preflight_v1(
    void *context_candidate, void *input_candidate) {
  et_g3c4_input_internal *input;
  int64_t status = et_g3c4_private_prompt_prefill_preflight_v1(
      context_candidate, input_candidate, 1);
  if (status != 0) return status;
  input = et_g3c4_admit_input(input_candidate, 0);
  if (input == NULL) return et_g3c4_error_state.category;
  if (input->length != 2)
    return et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  return 0;
}

int64_t et_g3c4_private_p2g1_run_v1(
    void *context_candidate, void *input_candidate) {
  et_g3c4_input_internal *input;
  float prefill_logits[256];
  float token_logits[256];
  int64_t token = -1;
  int64_t status;

  et_g3c4_error_reset_internal();
  input = et_g3c4_admit_input(input_candidate, 0);
  if (input == NULL) return et_g3c4_error_state.category;
  if (input->length != 2)
    return et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  status = et_g3c4_private_prompt_prefill_v1(
      context_candidate, input_candidate, prefill_logits);
  if (status != 0) return status;
  status = et_g3c4_private_token_frame_begin_last_v1(
      context_candidate, prefill_logits, &token);
  if (status != 0) return status;
  return et_g3c4_private_token_forward_v1(
      context_candidate, token, token_logits);
}
#endif
#endif
#endif
#endif

#ifdef ET_G3C4_LAST_LOGIT_FRAME_PRIVATE
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
static int64_t et_g3c4_token_frame_begin_last(
    void *candidate, const float last_logits[256],
    int64_t *speculative_token_output, int second_frame) {
#else
int64_t et_g3c4_private_token_frame_begin_last_v1(
    void *candidate, const float last_logits[256],
    int64_t *speculative_token_output) {
#endif
  static const uint64_t logits_shape[2] = {1u, 256u};
  static const uint64_t rng_shape[1] = {4u};
  static const uint64_t token_shape[1] = {1u};
  static const uint64_t append_shape[1] = {1u};
  et_g3c4_context_internal *context;
  et_a2_kv_cache_read_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *borrowed_keys = NULL;
  const et_kernel_tensor_view_v1 *borrowed_values = NULL;
  const et_kernel_tensor_view_v1 *committed_lengths = NULL;
  const et_kernel_tensor_view_v1 *committed_keep = NULL;
  et_a2_kv_cache_transaction *transaction = NULL;
  et_kernel_tensor_view_v1 inputs[5];
  et_kernel_tensor_view_v1 outputs[2];
  et_kernel_tensor_view_v1 append_counts;
  et_kernel_request_v1 request;
  et_kernel_call_v1 call;
  et_kernel_error error;
  et_g3c4_error_state_internal first;
  float private_logits[256];
  float temperature;
  float top_p;
  int64_t top_k;
  int64_t numeric_rng[4];
  int64_t token_candidate = -1;
  int64_t successor_candidate[4] = {0, 0, 0, 0};
  int64_t token_position;
  int64_t append_count = 1;
  size_t input_count;
  size_t index;
  uint32_t temperature_bits;
  uint32_t top_p_bits;
  int categorical;
  int overlap = 0;

  et_g3c4_error_reset_internal();
  if (!et_g3c4_range_valid(last_logits, sizeof(private_logits)) ||
      !et_g3c4_range_valid(
          speculative_token_output, sizeof(*speculative_token_output)) ||
      (uintptr_t)last_logits % _Alignof(float) != 0u ||
      (uintptr_t)speculative_token_output % _Alignof(int64_t) != 0u ||
      et_g3c4_ranges_overlap(
          last_logits, sizeof(private_logits),
          speculative_token_output, sizeof(*speculative_token_output))) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  if (context->call_kind != 2 ||
      (context->budget != 1 &&
       !ET_G3C4_P2_G2_TUPLE(2, context->budget)) ||
      et_g3c4_sampler_runtime == NULL ||
      !et_g3c4_token_frame_idle(context)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return et_g3c4_error_state.category;
  }
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
  if (second_frame ?
      (et_g3c4_p2g2_second_frame_preflight(context) != 0) :
      (context->budget == 2 &&
       et_g3c4_p2g2_first_frame_preflight(context) != 0))
    return et_g3c4_error_state.category;
#else
  if (context->budget == 2 && ET_G3C4_P2_G2_FRAME_CHECK(context))
    return et_g3c4_error_state.category;
#endif
  if (!et_g3c4_prefill_binding_matches_pins(context)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);
    return et_g3c4_error_state.category;
  }
  if (et_g3c4_ranges_overlap(
          last_logits, sizeof(private_logits), context, sizeof(*context)) ||
      et_g3c4_ranges_overlap(
          speculative_token_output, sizeof(*speculative_token_output),
          context, sizeof(*context)) ||
      et_g3c4_ranges_overlap(
          last_logits, sizeof(private_logits),
          context->owner, sizeof(*context->owner)) ||
      et_g3c4_ranges_overlap(
          speculative_token_output, sizeof(*speculative_token_output),
          context->owner, sizeof(*context->owner)))
    overlap = 1;
  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &context->pins.views[index];
    if (et_g3c4_ranges_overlap(
            last_logits, sizeof(private_logits),
            view->data, view->byte_length) ||
        et_g3c4_ranges_overlap(
            speculative_token_output, sizeof(*speculative_token_output),
            view->data, view->byte_length))
      overlap = 1;
  }
  if (et_a2_kv_cache_private_storage_overlap_v1(
          last_logits, sizeof(private_logits)) != 0 ||
      et_a2_kv_cache_private_storage_overlap_v1(
          speculative_token_output,
          sizeof(*speculative_token_output)) != 0)
    overlap = 1;
  if (overlap) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return et_g3c4_error_state.category;
  }

  memcpy(private_logits, last_logits, sizeof(private_logits));
  memcpy(numeric_rng, context->generator_rng_words, sizeof(numeric_rng));
  categorical = context->generator_policy[0] == 1;
  temperature_bits = (uint32_t)context->generator_policy[1];
  top_k = context->generator_policy[2];
  top_p_bits = (uint32_t)context->generator_policy[3];
  memcpy(&temperature, &temperature_bits, sizeof(temperature));
  memcpy(&top_p, &top_p_bits, sizeof(top_p));
  inputs[0] = et_g3c4_view(
      private_logits, sizeof(private_logits), "f32", 2u, logits_shape);
  if (categorical) {
    inputs[1] = et_g3c4_view(
        &temperature, sizeof(temperature), "f32", 0u, NULL);
    inputs[2] = et_g3c4_view(&top_k, sizeof(top_k), "i64", 0u, NULL);
    inputs[3] = et_g3c4_view(&top_p, sizeof(top_p), "f32", 0u, NULL);
    inputs[4] = et_g3c4_view(
        numeric_rng, sizeof(numeric_rng), "i64", 1u, rng_shape);
    input_count = 5u;
  } else {
    inputs[1] = et_g3c4_view(
        numeric_rng, sizeof(numeric_rng), "i64", 1u, rng_shape);
    input_count = 2u;
  }
  outputs[0] = et_g3c4_view(
      &token_candidate, sizeof(token_candidate), "i64", 1u, token_shape);
  outputs[1] = et_g3c4_view(
      successor_candidate, sizeof(successor_candidate),
      "i64", 1u, rng_shape);
  request = (et_kernel_request_v1){
    sizeof(request),
    categorical ? "g3s.categorical.forward" : "g3s.greedy.forward",
    "f32", "cpu", 2u, logits_shape, 1u, {0}};
  call = (et_kernel_call_v1){
    sizeof(call), categorical ? "g3s.categorical" : "g3s.greedy",
    &request, input_count, sizeof(inputs[0]), input_count * sizeof(inputs[0]),
    inputs, 2u, sizeof(outputs[0]), sizeof(outputs), outputs};
  if (et_g3c4_capture_kernel(
          et_kernel_runtime_dispatch(
              et_g3c4_sampler_runtime, &call, &error),
          &error) != 0)
    return et_g3c4_error_state.category;
  if (token_candidate < 0 || token_candidate > 255 ||
      successor_candidate[0] != 1 ||
      successor_candidate[1] != numeric_rng[1]) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return et_g3c4_error_state.category;
  }

  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_read_borrow_begin_v1(
              context->cache, &borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_read_borrow_layer_v1(
              borrow, 0u, &borrowed_keys, &borrowed_values,
              &committed_lengths, &committed_keep, &error),
          &error) != 0) {
    first = et_g3c4_error_snapshot_internal();
    if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
    et_g3c4_error_restore_internal(first);
    return et_g3c4_error_state.category;
  }
  if (borrowed_keys == NULL || borrowed_values == NULL ||
      committed_lengths == NULL || committed_keep == NULL ||
      committed_lengths->data == NULL ||
      *(const int64_t *)committed_lengths->data < 0 ||
      *(const int64_t *)committed_lengths->data > 3) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    first = et_g3c4_error_snapshot_internal();
    if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
    et_g3c4_error_restore_internal(first);
    return et_g3c4_error_state.category;
  }
  token_position = *(const int64_t *)committed_lengths->data;
  if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
  if (ET_G3C4_P2_G2_TUPLE(2, context->budget) &&
      token_position != (second_frame ? 3 : 2))
#else
  if (ET_G3C4_P2_G2_TUPLE(2, context->budget) && token_position != 2)
#endif
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  append_counts = et_g3c4_view(
      &append_count, sizeof(append_count), "i64", 1u, append_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_begin_v1(
              context->cache, 1u, &append_counts, &transaction, &error),
          &error) != 0)
    return et_g3c4_error_state.category;

  context->token_frame_transaction = transaction;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (ET_G3C4_P2_G2_TUPLE(2, context->budget))
    context->p2g2_a2_staged.transaction = transaction;
#endif
  context->token_frame_state = ET_G3C4_TOKEN_FRAME_SAMPLED;
  context->token_frame_candidate = token_candidate;
  memcpy(context->token_frame_successor, successor_candidate,
         sizeof(successor_candidate));
  context->token_frame_position = token_position;
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
  context->p2g2_second_frame = second_frame ? 1u : 0u;
#endif
  memcpy(speculative_token_output, &token_candidate,
         sizeof(token_candidate));
  return 0;
}
#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
int64_t et_g3c4_private_token_frame_begin_last_v1(
    void *candidate, const float last_logits[256],
    int64_t *speculative_token_output) {
  return et_g3c4_token_frame_begin_last(
      candidate, last_logits, speculative_token_output, 0);
}
#endif
#endif
#endif
#endif

#ifdef ET_G3C4_GENERATOR_PRIVATE
#ifdef ET_G3C4_OUTPUT_PREPARE_PRIVATE
static int et_g3c4_output_committed_cache_length(
    et_g3c4_context_internal *context, int64_t *length_result) {
  et_a2_kv_cache_read_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *keys = NULL;
  const et_kernel_tensor_view_v1 *values = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL;
  const et_kernel_tensor_view_v1 *keep = NULL;
  et_kernel_error error;
  et_g3c4_error_state_internal first;
  int64_t length;

  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_read_borrow_begin_v1(
              context->cache, &borrow, &error), &error) != 0)
    return -1;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_read_borrow_layer_v1(
              borrow, 0u, &keys, &values, &lengths, &keep, &error),
          &error) != 0)
    goto fail;
  if (keys == NULL || values == NULL || lengths == NULL || keep == NULL ||
      lengths->data == NULL || lengths->byte_length != sizeof(int64_t)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  length = *(const int64_t *)lengths->data;
  if (length < 0 || length > 2) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
  *length_result = length;
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (borrow != NULL &&
      et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0)
    abort();
  et_g3c4_error_restore_internal(first);
  return -1;
}

int64_t et_g3c4_private_output_prepare_v1(
    void *context_candidate, void *output_candidate) {
  et_g3c4_context_internal *context;
  et_g3c4_output_internal *output;
  et_g3c4_output_internal *pending = NULL;
  et_i64_tensor_error error;
  int64_t committed_length = 0;
  int64_t token_candidate;
  int64_t result_rng[4];

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE
  /* Budget two owns only a pending transcript in this feature slice. */
  if (context->budget == 2)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending != output || output->parent_ctx != context ||
      context->call_kind != 2 ||
      output->prompt_length + output->generated_length >
          ET_G3C4_PENDING_TOTAL_LIMIT ||
      output->generated_length != context->budget ||
      output->numeric_ready != 0u || output->ids_copied != 0u ||
      output->text_ready != 0u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (!et_g3c4_prefill_binding_matches_pins(context))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);

  if (output->generated_length == 0) {
    if (!et_g3c4_token_frame_idle(context))
      return et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    if (et_g3c4_output_committed_cache_length(
            context, &committed_length) != 0)
      return et_g3c4_error_state.category;
    if (committed_length != output->prompt_length)
      return et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    memcpy(result_rng, context->generator_rng_words, sizeof(result_rng));
  } else {
    if (context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY ||
        context->token_frame_transaction == NULL ||
        context->token_frame_position != output->prompt_length)
      return et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    token_candidate = context->token_frame_candidate;
    memcpy(result_rng, context->token_frame_successor, sizeof(result_rng));
    if (et_g3c4_capture_i64(
            et_i64_tensor_copy_from_v1(
                output->ids, &token_candidate, 1u, &error), &error) != 0)
      return et_g3c4_error_state.category;
    committed_length = output->prompt_length + 1;
  }

  output->length = output->generated_length;
  output->cache_length = committed_length;
  memcpy(output->rng, result_rng, sizeof(result_rng));
  output->numeric_ready = 1u;
  return 0;
}
#endif
#endif

#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
int64_t et_g3c4_private_frame_begin_v1(
    void *context_candidate, void *input_candidate, int64_t frame_kind) {
  et_g3c4_context_internal *context;
  et_g3c4_input_internal *input;
  et_g3c4_logits_internal *pending = NULL;
  et_g3c4_manual_frame_internal *frame;
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *view = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  int64_t ids[2] = {0, 0};
  int64_t committed_length = 0;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (frame_kind != 1 && frame_kind != 2)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SHAPE);
  if (context->call_kind != frame_kind - 1 || context->budget != 0 ||
      context->manual_frame != NULL ||
      !et_g3c4_token_frame_idle(context))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  input = et_g3c4_admit_input(input_candidate, 0);
  if (input == NULL) return et_g3c4_error_state.category;
  if (input->tensor == NULL || input->length < 1 || input->length > 2)
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  if (frame_kind == 2 && input->length != 1)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SHAPE);
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_cache_idle_preflight(context) != 0)
    return et_g3c4_error_state.category;
  if (frame_kind == 2) {
    if (!et_g3c4_prefill_binding_matches_pins(context))
      return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);
    if (et_g3c4_output_committed_cache_length(
            context, &committed_length) != 0)
      return et_g3c4_error_state.category;
    if (committed_length != 1)
      return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  }
  if (et_g3c4_prompt_prefill_borrow(input, &borrow, &view) != 0) {
    first = et_g3c4_error_snapshot_internal();
    if (borrow != NULL && et_i64_tensor_borrow_end_v1(&borrow, &error) != 0)
      abort();
    et_g3c4_error_restore_internal(first);
    return et_g3c4_error_state.category;
  }
  memcpy(ids, view->data, (size_t)input->length * sizeof(ids[0]));
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
  frame = et_g3c4_manual_frame_allocate();
  if (frame == NULL)
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
  frame->frame_kind = frame_kind;
  frame->input_length = input->length;
  memcpy(frame->input_ids, ids, sizeof(frame->input_ids));
  frame->next_ordinal = 0;
  context->manual_frame = frame;
  return 0;
}
#endif

#ifdef ET_G3C4_MANUAL_ROLE0_PRIVATE
/* Internal precursor to role_step: one token-embedding row, no publication. */
static inline __attribute__((unused)) int64_t et_g3c4_manual_role0_run(
    void *candidate) {
  et_g3c4_context_internal *context;
  et_g3c4_manual_frame_internal *frame;
  et_g3c4_logits_internal *pending = NULL;
  et_kernel_runtime *runtime = NULL;
  et_kernel_tensor_view_v1 inputs[2];
  uint64_t ids_shape[2], row_shape[4], et_shape[3];
  float et_candidate[8] = {0};
  size_t bytes;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  frame = context->manual_frame;
  if (frame == NULL || frame->next_ordinal != 0)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_cache_idle_preflight(context) != 0)
    return et_g3c4_error_state.category;

  ids_shape[0] = row_shape[0] = et_shape[0] = 1u;
  ids_shape[1] = row_shape[1] = et_shape[1] = (uint64_t)frame->input_length;
  row_shape[2] = 256u;
  row_shape[3] = et_shape[2] = 4u;
  bytes = (size_t)frame->input_length * 4u * sizeof(float);
  if (et_g3c4_token_runtime_discover(
          frame->input_length == 1 ? et_g3n_kernel_provider_v1() :
                                     et_n3k_kernel_provider_v1(),
          &runtime) != 0)
    return et_g3c4_error_state.category;
  inputs[0] = et_g3c4_view(frame->input_ids,
                            (size_t)frame->input_length * sizeof(int64_t),
                            "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[10];
  if (et_g3c4_token_dispatch(
          runtime,
          frame->input_length == 1 ? "g3n.embedding-forward" :
                                     "n3k.embedding-forward",
          frame->input_length == 1 ? "g3n.embedding.forward" :
                                     "n3k.embedding.forward",
          4u, row_shape, inputs, 2u,
          et_g3c4_view(et_candidate, bytes, "f32", 3u, et_shape)) != 0) {
    et_kernel_runtime_destroy(runtime);
    return et_g3c4_error_state.category;
  }
  et_kernel_runtime_destroy(runtime);
  memcpy(frame->et, et_candidate, bytes);
  frame->next_ordinal = 1;
  return 0;
}
#endif

#ifdef ET_G3C4_MANUAL_PRE_A2_PRIVATE
/* Internal ordinal 1..9 precursor; the accepted role_step is still absent. */
static inline __attribute__((unused)) int64_t et_g3c4_manual_pre_a2_run(
    void *candidate_context, int64_t ordinal) {
  et_g3c4_context_internal *context;
  et_g3c4_manual_frame_internal *frame;
  et_g3c4_logits_internal *pending = NULL;
  et_kernel_runtime *runtime = NULL;
  const et_kernel_provider_v1 *provider;
  et_kernel_tensor_view_v1 inputs[4];
  const char *capability, *operation;
  uint64_t ids_shape[2] = {1u, 0u};
  uint64_t table_shape[2] = {2u, 4u};
  uint64_t embedding_row[4] = {1u, 0u, 2u, 4u};
  uint64_t d4_shape[3] = {1u, 0u, 4u};
  uint64_t linear_row[4] = {1u, 0u, 4u, 4u};
  uint64_t layout_row[4] = {1u, 0u, 2u, 2u};
  uint64_t heads_shape[4] = {1u, 2u, 0u, 2u};
  const uint64_t *request_shape = d4_shape, *output_shape = d4_shape;
  size_t request_rank = 3u, output_rank = 3u, input_count = 0u, bytes;
  int64_t positions[2] = {0, 1};
  uint32_t epsilon_bits = UINT32_C(0x3727c5ac);
  float epsilon, step_candidate[8] = {0};
  float *destination = NULL;
  const float *source = NULL;
  int t2;

  et_g3c4_error_reset_internal();
  if (ordinal < 1 || ordinal > 9)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
  context = et_g3c4_admit_active_call(candidate_context);
  if (context == NULL) return et_g3c4_error_state.category;
  frame = context->manual_frame;
  if (frame == NULL || frame->next_ordinal != ordinal)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_cache_idle_preflight(context) != 0)
    return et_g3c4_error_state.category;

  t2 = frame->input_length == 2;
  ids_shape[1] = embedding_row[1] = d4_shape[1] =
      linear_row[1] = layout_row[1] = heads_shape[2] =
          (uint64_t)frame->input_length;
  bytes = (size_t)frame->input_length * 4u * sizeof(float);
  memcpy(&epsilon, &epsilon_bits, sizeof(epsilon));
  provider = t2 ? et_n3k_kernel_provider_v1() : et_g3n_kernel_provider_v1();

  switch (ordinal) {
    case 1:
      positions[0] = frame->frame_kind == 2 ? 1 : 0;
      inputs[0] = et_g3c4_view(positions,
          (size_t)frame->input_length * sizeof(int64_t), "i64", 2u, ids_shape);
      /* The accepted provider reads only positions 0..1 of pinned [4,4]. */
      inputs[1] = et_g3c4_view(context->pins.views[13].data,
          2u * 4u * sizeof(float), "f32", 2u, table_shape);
      input_count = 2u;
      request_shape = embedding_row;
      request_rank = 4u;
      capability = t2 ? "n3k.embedding-forward" : "g3n.embedding-forward";
      operation = t2 ? "n3k.embedding.forward" : "g3n.embedding.forward";
      destination = frame->ep;
      break;
    case 2:
      inputs[0] = et_g3c4_view(frame->et, bytes, "f32", 3u, d4_shape);
      inputs[1] = et_g3c4_view(frame->ep, bytes, "f32", 3u, d4_shape);
      input_count = 2u;
      capability = t2 ? "n3k.residual" : "g3n.residual-forward";
      operation = t2 ? "n3k.residual.forward" : "g3n.residual.forward";
      destination = frame->x;
      break;
    case 3:
      inputs[0] = et_g3c4_view(frame->x, bytes, "f32", 3u, d4_shape);
      inputs[1] = context->pins.views[7];
      inputs[2] = context->pins.views[6];
      inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
      input_count = 4u;
      provider = t2 ? et_n2_kernel_provider_v1() : provider;
      capability = t2 ? "kernel.norm" : "g3n.layer-norm-forward";
      operation = t2 ? "layer-norm.forward" : "g3n.layer-norm.forward";
      destination = frame->n1;
      break;
    case 4: case 5: case 6:
      inputs[0] = et_g3c4_view(frame->n1, bytes, "f32", 3u, d4_shape);
      inputs[1] = context->pins.views[ordinal == 4 ? 2u :
                                     (ordinal == 5 ? 0u : 3u)];
      input_count = 2u;
      request_shape = linear_row;
      request_rank = 4u;
      capability = t2 ? "n3k.linear" : "g3n.linear-forward";
      operation = t2 ? "n3k.linear.forward-no-bias" :
                       "g3n.linear.forward-no-bias";
      destination = ordinal == 4 ? frame->qt :
                    (ordinal == 5 ? frame->kt : frame->vt);
      break;
    default:
      source = ordinal == 7 ? frame->qt :
               (ordinal == 8 ? frame->kt : frame->vt);
      inputs[0] = et_g3c4_view((void *)source, bytes, "f32", 3u, d4_shape);
      input_count = 1u;
      request_shape = layout_row;
      request_rank = 4u;
      output_shape = heads_shape;
      output_rank = 4u;
      capability = t2 ? "n3k.head-layout" : "g3n.head-layout-forward";
      operation = t2 ? "n3k.heads.split.forward" :
                       "g3n.heads.split.forward";
      destination = ordinal == 7 ? frame->qh :
                    (ordinal == 8 ? frame->kh : frame->vh);
      break;
  }
  if (et_g3c4_token_runtime_discover(provider, &runtime) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_token_dispatch(
          runtime, capability, operation, request_rank, request_shape,
          inputs, input_count,
          et_g3c4_view(step_candidate, bytes, "f32", output_rank,
                        output_shape)) != 0) {
    et_kernel_runtime_destroy(runtime);
    return et_g3c4_error_state.category;
  }
  et_kernel_runtime_destroy(runtime);
  memcpy(destination, step_candidate, bytes);
  frame->next_ordinal = ordinal + 1;
  return 0;
}
#endif

#ifdef ET_G3C4_MANUAL_PRE_A2_PRIVATE
#ifdef ET_G3C4_MANUAL_A2_PRIVATE
/* One authentic ordinal-10 call; its cache remains a frame-owned candidate. */
static inline __attribute__((unused)) int64_t et_g3c4_manual_a2_run(
    void *candidate_context) {
  et_g3c4_context_internal *context;
  et_g3c4_manual_frame_internal *frame;
  et_g3c4_logits_internal *pending = NULL;
  et_a2_kv_cache *candidate = NULL;
  et_a2_kv_cache_transaction *transaction = NULL, *prefix = NULL;
  et_a2_kv_cache_transaction_view *view = NULL;
  et_a2_kv_cache_read_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *keys = NULL, *values = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL, *keep = NULL;
  et_kernel_runtime *runtime = NULL;
  et_kernel_tensor_view_v1 inputs[6];
  et_kernel_tensor_view_v1 count_view;
  et_kernel_error error;
  et_g3c4_error_state_internal first;
  uint64_t count_shape[1] = {1u}, stage_shape[4] = {1u, 2u, 0u, 2u};
  uint64_t head_shape[4] = {1u, 2u, 0u, 2u};
  uint64_t query_shape[2] = {1u, 0u}, key_shape[2] = {1u, 2u};
  uint64_t mask_shape[3] = {1u, 0u, 2u};
  uint64_t request_shape[6] = {1u, 2u, 2u, 0u, 2u, 2u};
  int64_t count, positions[2] = {0, 1}, key_positions[2] = {0, 1};
  uint8_t mask[4] = {0};
  float ah[8] = {0};
  float prefix_keys[4] = {0}, prefix_values[4] = {0};
  size_t bytes;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate_context);
  if (context == NULL) return et_g3c4_error_state.category;
  frame = context->manual_frame;
  if (frame == NULL || frame->next_ordinal != 10)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_cache_idle_preflight(context) != 0)
    return et_g3c4_error_state.category;

  count = frame->input_length;
  stage_shape[2] = head_shape[2] = query_shape[1] = mask_shape[1] =
      request_shape[3] = (uint64_t)count;
  bytes = (size_t)count * 4u * sizeof(float);
  if (frame->frame_kind == 2) positions[0] = 1;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_create_v1(
          1u, 1u, 2u, 2u, 2u, &candidate, &error), &error) != 0)
    return et_g3c4_error_state.category;

  if (frame->frame_kind == 2) {
    uint64_t prefix_shape[4] = {1u, 2u, 1u, 2u};
    int64_t one = 1;
    if (et_g3c4_capture_kernel(et_a2_kv_cache_read_borrow_begin_v1(
            context->cache, &borrow, &error), &error) != 0)
      goto fail;
    if (et_g3c4_capture_kernel(et_a2_kv_cache_read_borrow_layer_v1(
            borrow, 0u, &keys, &values, &lengths, &keep, &error),
            &error) != 0)
      goto fail;
    if (((const int64_t *)lengths->data)[0] != 1 ||
        ((const uint8_t *)keep->data)[0] != 1u) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      goto fail;
    }
    for (size_t head = 0u; head < 2u; head++) {
      memcpy(prefix_keys + head * 2u,
             (const float *)keys->data +
                 head * (size_t)keys->shape[2] * 2u, 2u * sizeof(float));
      memcpy(prefix_values + head * 2u,
             (const float *)values->data +
                 head * (size_t)values->shape[2] * 2u, 2u * sizeof(float));
    }
    if (et_g3c4_capture_kernel(et_a2_kv_cache_read_borrow_end_v1(
            &borrow, &error), &error) != 0)
      goto fail;
    keys = values = lengths = keep = NULL;
    count_view = et_g3c4_view(&one, sizeof(one), "i64", 1u, count_shape);
    if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_begin_v1(
            candidate, 1u, &count_view, &prefix, &error), &error) != 0)
      goto fail;
    inputs[0] = et_g3c4_view(prefix_keys, sizeof(prefix_keys), "f32", 4u,
                               prefix_shape);
    inputs[1] = et_g3c4_view(prefix_values, sizeof(prefix_values), "f32", 4u,
                               prefix_shape);
    if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_stage_layer_v1(
            prefix, 0u, &inputs[0], &inputs[1], &error), &error) != 0)
      goto fail;
    if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_commit_v1(
            &prefix, &error), &error) != 0)
      goto fail;
  }

  count_view = et_g3c4_view(&count, sizeof(count), "i64", 1u, count_shape);
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_begin_v1(
          candidate, (uint64_t)count, &count_view,
          &transaction, &error), &error) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(frame->kh, bytes, "f32", 4u, stage_shape);
  inputs[1] = et_g3c4_view(frame->vh, bytes, "f32", 4u, stage_shape);
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_stage_layer_v1(
          transaction, 0u, &inputs[0], &inputs[1], &error), &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_begin_v1(
          transaction, 0u, &view, &error), &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_tensors_v1(
          view, &keys, &values, &lengths, &keep, &error), &error) != 0)
    goto fail;
  if (((const int64_t *)lengths->data)[0] !=
      (frame->frame_kind == 2 ? 2 : count)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  for (size_t row = 0u; row < (size_t)count; row++)
    for (size_t key = 0u; key < 2u; key++)
      mask[row * 2u + key] = (uint8_t)(
          ((const uint8_t *)keep->data)[key] != 0u &&
          key_positions[key] <= positions[row]);
  if (et_g3c4_token_runtime_discover(et_a2_kernel_provider_v1(),
                                       &runtime) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(frame->qh, bytes, "f32", 4u, head_shape);
  inputs[1] = *keys;
  inputs[2] = *values;
  inputs[3] = et_g3c4_view(positions, (size_t)count * sizeof(int64_t),
                             "i64", 2u, query_shape);
  inputs[4] = et_g3c4_view(key_positions, sizeof(key_positions),
                             "i64", 2u, key_shape);
  inputs[5] = et_g3c4_view(mask, (size_t)count * 2u, "bool", 3u,
                             mask_shape);
  if (et_g3c4_token_dispatch(runtime, "kernel.causal-attention",
          "causal-attention.forward", 6u, request_shape, inputs, 6u,
          et_g3c4_view(ah, bytes, "f32", 4u, head_shape)) != 0)
    goto fail;
  et_kernel_runtime_destroy(runtime);
  runtime = NULL;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_end_v1(
          &view, &error), &error) != 0)
    goto fail;
  memcpy(frame->ah, ah, bytes);
  frame->a2_candidate = candidate;
  frame->a2_transaction = transaction;
  frame->next_ordinal = 11;
  return 0;

fail:
  first = et_g3c4_error_state;
  if (runtime != NULL) et_kernel_runtime_destroy(runtime);
  if (view != NULL && et_a2_kv_cache_transaction_view_end_v1(
          &view, &error) != 0) abort();
  if (borrow != NULL && et_a2_kv_cache_read_borrow_end_v1(
          &borrow, &error) != 0) abort();
  if (transaction != NULL && et_a2_kv_cache_transaction_abort_v1(
          &transaction, &error) != 0) abort();
  if (prefix != NULL && et_a2_kv_cache_transaction_abort_v1(
          &prefix, &error) != 0) abort();
  if (candidate != NULL && et_a2_kv_cache_destroy_v1(
          &candidate, &error) != 0) abort();
  et_g3c4_error_state = first;
  return first.category;
}
#endif
#endif

#ifdef ET_G3C4_MANUAL_PRE_A2_PRIVATE
#ifdef ET_G3C4_MANUAL_AT_PRIVATE
/* Internal ordinal 11: merge attention heads without publishing A2 state. */
static inline __attribute__((unused)) int64_t et_g3c4_manual_at_run(
    void *candidate_context) {
  et_g3c4_context_internal *context;
  et_g3c4_manual_frame_internal *frame;
  et_g3c4_logits_internal *pending = NULL;
  et_kernel_runtime *runtime = NULL;
  et_kernel_tensor_view_v1 input;
  uint64_t row[4] = {1u, 0u, 2u, 2u};
  uint64_t heads_shape[4] = {1u, 2u, 0u, 2u};
  uint64_t output_shape[3] = {1u, 0u, 4u};
  float at_candidate[8] = {0};
  int t2;
  size_t bytes;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate_context);
  if (context == NULL) return et_g3c4_error_state.category;
  frame = context->manual_frame;
  if (frame == NULL || frame->next_ordinal != 11)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_cache_idle_preflight(context) != 0)
    return et_g3c4_error_state.category;

  t2 = frame->input_length == 2;
  row[1] = heads_shape[2] = output_shape[1] =
      (uint64_t)frame->input_length;
  bytes = (size_t)frame->input_length * 4u * sizeof(float);
  input = et_g3c4_view(frame->ah, bytes, "f32", 4u, heads_shape);
  if (et_g3c4_token_runtime_discover(
          t2 ? et_n3k_kernel_provider_v1() : et_g3n_kernel_provider_v1(),
          &runtime) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_token_dispatch(
          runtime, t2 ? "n3k.head-layout" : "g3n.head-layout-forward",
          t2 ? "n3k.heads.merge.forward" : "g3n.heads.merge.forward",
          4u, row, &input, 1u,
          et_g3c4_view(at_candidate, bytes, "f32", 3u, output_shape)) != 0) {
    et_kernel_runtime_destroy(runtime);
    return et_g3c4_error_state.category;
  }
  et_kernel_runtime_destroy(runtime);
  memcpy(frame->at, at_candidate, bytes);
  frame->next_ordinal = 12;
  return 0;
}
#endif
#endif

#ifdef ET_G3C4_MANUAL_PRE_A2_PRIVATE
#ifdef ET_G3C4_MANUAL_AO_PRIVATE
/* Internal ordinal 12: project merged attention through pinned W_o. */
static inline __attribute__((unused)) int64_t et_g3c4_manual_ao_run(
    void *candidate_context) {
  et_g3c4_context_internal *context;
  et_g3c4_manual_frame_internal *frame;
  et_g3c4_logits_internal *pending = NULL;
  et_kernel_runtime *runtime = NULL;
  et_kernel_tensor_view_v1 inputs[2];
  uint64_t row[4] = {1u, 0u, 4u, 4u};
  uint64_t output_shape[3] = {1u, 0u, 4u};
  float ao_candidate[8] = {0};
  size_t bytes;
  int t2;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate_context);
  if (context == NULL) return et_g3c4_error_state.category;
  frame = context->manual_frame;
  if (frame == NULL || frame->next_ordinal != 12)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_cache_idle_preflight(context) != 0)
    return et_g3c4_error_state.category;

  t2 = frame->input_length == 2;
  row[1] = output_shape[1] = (uint64_t)frame->input_length;
  bytes = (size_t)frame->input_length * 4u * sizeof(float);
  inputs[0] = et_g3c4_view(frame->at, bytes, "f32", 3u, output_shape);
  inputs[1] = context->pins.views[1];
  if (et_g3c4_token_runtime_discover(
          t2 ? et_n3k_kernel_provider_v1() : et_g3n_kernel_provider_v1(),
          &runtime) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_token_dispatch(
          runtime, t2 ? "n3k.linear" : "g3n.linear-forward",
          t2 ? "n3k.linear.forward-no-bias" :
               "g3n.linear.forward-no-bias",
          4u, row, inputs, 2u,
          et_g3c4_view(ao_candidate, bytes, "f32", 3u, output_shape)) != 0) {
    et_kernel_runtime_destroy(runtime);
    return et_g3c4_error_state.category;
  }
  et_kernel_runtime_destroy(runtime);
  memcpy(frame->ao, ao_candidate, bytes);
  frame->next_ordinal = 13;
  return 0;
}
#endif
#endif

#ifdef ET_G3C4_MANUAL_PRE_A2_PRIVATE
#ifdef ET_G3C4_MANUAL_R_PRIVATE
/* Internal ordinal 13: add X and attention output in accepted order. */
static inline __attribute__((unused)) int64_t et_g3c4_manual_r_run(
    void *candidate_context) {
  et_g3c4_context_internal *context;
  et_g3c4_manual_frame_internal *frame;
  et_g3c4_logits_internal *pending = NULL;
  et_kernel_runtime *runtime = NULL;
  et_kernel_tensor_view_v1 inputs[2];
  uint64_t shape[3] = {1u, 0u, 4u};
  float r_candidate[8] = {0};
  size_t bytes;
  int t2;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate_context);
  if (context == NULL) return et_g3c4_error_state.category;
  frame = context->manual_frame;
  if (frame == NULL || frame->next_ordinal != 13)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_cache_idle_preflight(context) != 0)
    return et_g3c4_error_state.category;

  t2 = frame->input_length == 2;
  shape[1] = (uint64_t)frame->input_length;
  bytes = (size_t)frame->input_length * 4u * sizeof(float);
  inputs[0] = et_g3c4_view(frame->x, bytes, "f32", 3u, shape);
  inputs[1] = et_g3c4_view(frame->ao, bytes, "f32", 3u, shape);
  if (et_g3c4_token_runtime_discover(
          t2 ? et_n3k_kernel_provider_v1() : et_g3n_kernel_provider_v1(),
          &runtime) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_token_dispatch(
          runtime, t2 ? "n3k.residual" : "g3n.residual-forward",
          t2 ? "n3k.residual.forward" : "g3n.residual.forward",
          3u, shape, inputs, 2u,
          et_g3c4_view(r_candidate, bytes, "f32", 3u, shape)) != 0) {
    et_kernel_runtime_destroy(runtime);
    return et_g3c4_error_state.category;
  }
  et_kernel_runtime_destroy(runtime);
  memcpy(frame->r, r_candidate, bytes);
  frame->next_ordinal = 14;
  return 0;
}
#endif
#endif

#ifdef ET_G3C4_MANUAL_PRE_A2_PRIVATE
#ifdef ET_G3C4_MANUAL_TAIL_PRIVATE
/* Internal ordinals 14..20: one fixed provider call and local result each. */
static inline __attribute__((unused)) int64_t et_g3c4_manual_tail_run(
    void *candidate_context, int64_t ordinal) {
  et_g3c4_context_internal *context;
  et_g3c4_manual_frame_internal *frame;
  et_g3c4_logits_internal *pending = NULL;
  et_kernel_runtime *runtime = NULL;
  const et_kernel_provider_v1 *provider;
  et_kernel_tensor_view_v1 inputs[4];
  const char *capability, *operation;
  uint64_t d4[3] = {1u, 0u, 4u};
  uint64_t d8[3] = {1u, 0u, 8u};
  uint64_t z_shape[3] = {1u, 0u, 256u};
  uint64_t linear_row[4] = {1u, 0u, 0u, 0u};
  const uint64_t *request_shape = d4, *output_shape = d4;
  size_t request_rank = 3u, input_count = 0u, width = 4u;
  uint32_t epsilon_bits = UINT32_C(0x3727c5ac);
  float epsilon, result[512] = {0};
  float *destination = NULL;
  size_t bytes;
  int t2;

  et_g3c4_error_reset_internal();
  if (ordinal < 14 || ordinal > 20)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
  context = et_g3c4_admit_active_call(candidate_context);
  if (context == NULL) return et_g3c4_error_state.category;
  frame = context->manual_frame;
  if (frame == NULL || frame->next_ordinal != ordinal)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_cache_idle_preflight(context) != 0)
    return et_g3c4_error_state.category;

  t2 = frame->input_length == 2;
  d4[1] = d8[1] = z_shape[1] = linear_row[1] =
      (uint64_t)frame->input_length;
  memcpy(&epsilon, &epsilon_bits, sizeof(epsilon));
  provider = t2 ? et_n3k_kernel_provider_v1() :
                  et_g3n_kernel_provider_v1();
  switch (ordinal) {
    case 14: case 19:
      inputs[0] = et_g3c4_view(
          ordinal == 14 ? frame->r : frame->y,
          (size_t)frame->input_length * 4u * sizeof(float),
          "f32", 3u, d4);
      inputs[1] = context->pins.views[ordinal == 14 ? 9u : 12u];
      inputs[2] = context->pins.views[ordinal == 14 ? 8u : 11u];
      inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
      input_count = 4u;
      provider = t2 ? et_n2_kernel_provider_v1() : provider;
      capability = t2 ? "kernel.norm" : "g3n.layer-norm-forward";
      operation = t2 ? "layer-norm.forward" : "g3n.layer-norm.forward";
      destination = ordinal == 14 ? frame->n2 : frame->nf;
      break;
    case 15: case 17: case 20:
      inputs[0] = et_g3c4_view(
          ordinal == 15 ? frame->n2 :
          (ordinal == 17 ? frame->fg : frame->nf),
          (size_t)frame->input_length * (ordinal == 17 ? 8u : 4u) *
              sizeof(float), "f32", 3u, ordinal == 17 ? d8 : d4);
      inputs[1] = context->pins.views[ordinal == 15 ? 5u :
                                     (ordinal == 17 ? 4u : 10u)];
      input_count = 2u;
      linear_row[2] = ordinal == 17 ? 8u : 4u;
      linear_row[3] = ordinal == 15 ? 8u :
                      (ordinal == 17 ? 4u : 256u);
      request_shape = linear_row;
      request_rank = 4u;
      capability = t2 ? "n3k.linear" : "g3n.linear-forward";
      operation = t2 ? "n3k.linear.forward-no-bias" :
                       "g3n.linear.forward-no-bias";
      width = (size_t)linear_row[3];
      output_shape = ordinal == 15 ? d8 :
                     (ordinal == 17 ? d4 : z_shape);
      destination = ordinal == 15 ? frame->fu :
                    (ordinal == 17 ? frame->fd : frame->z);
      break;
    case 16:
      inputs[0] = et_g3c4_view(
          frame->fu, (size_t)frame->input_length * 8u * sizeof(float),
          "f32", 3u, d8);
      input_count = 1u;
      provider = t2 ? provider : et_n2_kernel_provider_v1();
      capability = t2 ? "n3k.gelu" : "kernel.activation";
      operation = t2 ? "n3k.gelu.forward" : "gelu.forward";
      request_shape = output_shape = d8;
      width = 8u;
      destination = frame->fg;
      break;
    case 18:
      inputs[0] = et_g3c4_view(
          frame->r, (size_t)frame->input_length * 4u * sizeof(float),
          "f32", 3u, d4);
      inputs[1] = et_g3c4_view(
          frame->fd, (size_t)frame->input_length * 4u * sizeof(float),
          "f32", 3u, d4);
      input_count = 2u;
      capability = t2 ? "n3k.residual" : "g3n.residual-forward";
      operation = t2 ? "n3k.residual.forward" : "g3n.residual.forward";
      destination = frame->y;
      break;
    default:
      return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  }
  bytes = (size_t)frame->input_length * width * sizeof(float);
  if (et_g3c4_token_runtime_discover(provider, &runtime) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_token_dispatch(
          runtime, capability, operation, request_rank, request_shape,
          inputs, input_count,
          et_g3c4_view(result, bytes, "f32", 3u, output_shape)) != 0) {
    et_kernel_runtime_destroy(runtime);
    return et_g3c4_error_state.category;
  }
  et_kernel_runtime_destroy(runtime);
  memcpy(destination, result, bytes);
  frame->next_ordinal = ordinal + 1;
  return 0;
}
#endif
#endif

#ifdef ET_G3C4_MANUAL_ROLE_STEP_PRIVATE
int64_t et_g3c4_private_role_step_v1(void *candidate, int64_t ordinal) {
  et_g3c4_context_internal *context;
  et_g3c4_manual_frame_internal *frame;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (ordinal < 0 || ordinal > 20)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
  frame = context->manual_frame;
  if (frame == NULL || frame->publication_state != 0u ||
      frame->next_ordinal != ordinal)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (ordinal == 0) return et_g3c4_manual_role0_run(context);
  if (ordinal <= 9) return et_g3c4_manual_pre_a2_run(context, ordinal);
  if (ordinal == 10) return et_g3c4_manual_a2_run(context);
  if (ordinal == 11) return et_g3c4_manual_at_run(context);
  if (ordinal == 12) return et_g3c4_manual_ao_run(context);
  if (ordinal == 13) return et_g3c4_manual_r_run(context);
  return et_g3c4_manual_tail_run(context, ordinal);
}
#endif

#ifdef ET_G3C4_GENERATOR_PRIVATE
#ifdef ET_G3C4_OUTPUT_DECODE_IDS_PRIVATE
static size_t et_g3c4_transport_record_bytes(
    const et_g3c4_transport_header_internal *header) {
  switch (header->kind) {
    case ET_G3C4_CONTEXT_KIND:
      return sizeof(et_g3c4_context_internal);
    case ET_G3C4_RNG_KIND:
      return sizeof(et_g3c4_rng_internal);
    case ET_G3C4_INPUT_KIND:
      return sizeof(et_g3c4_input_internal);
#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_PRIVATE
    case ET_G3C4_IDS_KIND:
    case ET_G3C4_LENGTHS_KIND:
    case ET_G3C4_CACHE_LENGTHS_KIND:
      return sizeof(et_g3c4_result_tensor_internal);
#endif
#ifdef ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE
    case ET_G3C4_TERMINAL_IDS_KIND:
      return sizeof(et_g3c4_terminal_ids_clone_internal);
#endif
    case ET_G3C4_OUTPUT_KIND:
      return sizeof(et_g3c4_output_internal);
#ifdef ET_G3C4_LOGITS_RESERVATION_PRIVATE
    case ET_G3C4_LOGITS_KIND:
      return sizeof(et_g3c4_logits_internal);
#endif
    default:
      return sizeof(*header);
  }
}

static int et_g3c4_output_decode_owned_alias(
    const et_g3c4_context_internal *context,
    const void *carrier, size_t carrier_bytes) {
  const et_g3c4_transport_header_internal *header;
#ifdef ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE
  const et_g3c4_model_owner_internal *model;
#endif
  size_t index;

#ifdef ET_CPU4_TRAINING_PRIVATE
  if (cpu4_control_span_overlaps(carrier, carrier_bytes))
    return 1;
#endif
  for (header = et_g3c4_transport_registry;
       header != NULL; header = header->registry_next) {
    if (et_g3c4_ranges_overlap(
            carrier, carrier_bytes, header,
            et_g3c4_transport_record_bytes(header)))
      return 1;
  }
#ifdef ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE
  for (model = et_g3c4_owner_registry; model != NULL;
       model = model->registry_next)
    if (et_g3c4_ranges_overlap(carrier, carrier_bytes,
                               model, sizeof(*model)))
      return 1;
#endif
  if (et_g3c4_ranges_overlap(
          carrier, carrier_bytes, context->owner,
          sizeof(*context->owner)))
    return 1;
  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &context->pins.views[index];
    if (et_g3c4_ranges_overlap(
            carrier, carrier_bytes, view->data, view->byte_length))
      return 1;
  }
  if (et_i64_tensor_private_storage_overlap_v1(
          carrier, carrier_bytes) != 0)
    return 1;
#ifdef ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE
  if (et_f32_tensor_private_storage_overlap_v1(
          carrier, carrier_bytes) != 0)
    return 1;
#endif
  return et_a2_kv_cache_private_storage_overlap_v1(
             carrier, carrier_bytes) != 0;
}

#ifdef ET_G3C4_P2_G2_CARRIER_BRIDGE_PRIVATE
static int et_g3c4_p2g2_carrier_owned_alias(
    const et_g3c4_context_internal *context, const void *carrier,
    size_t carrier_bytes) {
  const et_g3c4_transport_header_internal *transport;
  const et_g3c4_model_owner_internal *model;
  size_t index;

#ifdef ET_CPU4_TRAINING_PRIVATE
  if (cpu4_control_span_overlaps(carrier, carrier_bytes))
    return 1;
#endif
  for (transport = et_g3c4_transport_registry; transport != NULL;
       transport = transport->registry_next)
    if (et_g3c4_ranges_overlap(
            carrier, carrier_bytes, transport,
            et_g3c4_transport_record_bytes(transport)))
      return 1;
  for (model = et_g3c4_owner_registry; model != NULL;
       model = model->registry_next)
    if (et_g3c4_ranges_overlap(
            carrier, carrier_bytes, model, sizeof(*model)))
      return 1;
  for (index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *view = &context->pins.views[index];
    if (et_g3c4_ranges_overlap(
            carrier, carrier_bytes, view->data, view->byte_length))
      return 1;
  }
  if (et_i64_tensor_private_storage_overlap_v1(
          carrier, carrier_bytes) != 0 ||
      et_f32_tensor_private_storage_overlap_v1(
          carrier, carrier_bytes) != 0 ||
      et_a2_kv_cache_private_storage_overlap_v1(
          carrier, carrier_bytes) != 0)
    return 1;
  return 0;
}

#ifdef ET_G3C4_P2_G2_EOS_FIRST_FRAME_PRIVATE
static int64_t et_g3c4_p2g2_first_frame_carrier(
    void *context_candidate, void *input_candidate, void *staging_header,
    int64_t carrier_bytes, int allow_eos) {
#else
int64_t et_g3c4_private_p2g2_first_frame_carrier_v1(
    void *context_candidate, void *input_candidate, void *staging_header,
    int64_t carrier_bytes) {
#endif
  et_g3c4_context_internal *context;
  et_g3c4_input_internal *input;
  et_g3c4_output_internal *pending = NULL;
  float last_logits[256];
  float next_logits[256];
  int64_t declared_bytes;
  int64_t selected = -1;
  int64_t bridge_result;
  unsigned char encoded[8];
  size_t index;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  input = et_g3c4_admit_input(input_candidate, 0);
  if (input == NULL) return et_g3c4_error_state.category;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (context->call_kind != 2 || context->budget != 2 ||
      context->p2g2_prefix_committed != 0u ||
      !et_g3c4_token_frame_idle(context) || input->length != 2 ||
      pending == NULL || pending->parent_ctx != context ||
      pending->prompt_length != 2 || pending->generated_length != 2 ||
      pending->numeric_ready != 0u || pending->ids_copied != 0u ||
      pending->text_ready != 0u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (carrier_bytes != (int64_t)(sizeof(int64_t) + sizeof(encoded)) ||
      !et_g3c4_range_valid(staging_header, sizeof(int64_t) + sizeof(encoded)) ||
      (uintptr_t)staging_header % _Alignof(int64_t) != 0u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (et_g3c4_p2g2_carrier_owned_alias(
          context, staging_header, sizeof(int64_t) + sizeof(encoded)))
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  memcpy(&declared_bytes, staging_header, sizeof(declared_bytes));
  if (declared_bytes != (int64_t)sizeof(encoded))
    return et_g3c4_fail(
        ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);

  bridge_result = et_g3c4_private_prompt_prefill_v1(
      context, input, last_logits);
  if (bridge_result != 0) return bridge_result;
  bridge_result = et_g3c4_private_token_frame_begin_last_v1(
      context, last_logits, &selected);
  if (bridge_result != 0) return bridge_result;
  if (selected < 0 || selected > 255)
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
#ifdef ET_G3C4_P2_G2_EOS_FIRST_FRAME_PRIVATE
  if (!allow_eos && selected == context->generator_policy[5])
#else
  if (selected == context->generator_policy[5])
#endif
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  bridge_result = et_g3c4_private_token_forward_v1(
      context, selected, next_logits);
  if (bridge_result != 0) return bridge_result;
  if (context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY ||
      context->token_frame_candidate != selected)
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  /* A provider cannot receive this carrier; still reject callback tampering
   * before the sole carrier write. The caller authenticates its allocation. */
  if (et_g3c4_admit_active_call(context) == NULL ||
      et_g3c4_admit_input(input, 0) == NULL)
    return et_g3c4_error_state.category;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (context->call_kind != 2 || context->budget != 2 ||
      context->p2g2_prefix_committed != 0u ||
      !et_g3c4_prefill_binding_matches_pins(context) ||
      pending == NULL || pending->parent_ctx != context ||
      pending->prompt_length != 2 || pending->generated_length != 2 ||
      pending->numeric_ready != 0u || pending->ids_copied != 0u ||
      pending->text_ready != 0u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (!et_g3c4_range_valid(staging_header, sizeof(int64_t) + sizeof(encoded)) ||
      et_g3c4_p2g2_carrier_owned_alias(
          context, staging_header, sizeof(int64_t) + sizeof(encoded)))
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  memcpy(&declared_bytes, staging_header, sizeof(declared_bytes));
  if (declared_bytes != (int64_t)sizeof(encoded))
    return et_g3c4_fail(
        ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  for (index = 0u; index < sizeof(encoded); index++)
    encoded[index] = (unsigned char)((uint64_t)selected >> (8u * index));
  memcpy((unsigned char *)staging_header + sizeof(declared_bytes),
         encoded, sizeof(encoded));
  return 0;
}
#ifdef ET_G3C4_P2_G2_EOS_FIRST_FRAME_PRIVATE
int64_t et_g3c4_private_p2g2_first_frame_carrier_v1(
    void *context, void *input, void *staging_header, int64_t carrier_bytes) {
  return et_g3c4_p2g2_first_frame_carrier(
      context, input, staging_header, carrier_bytes, 0);
}

int64_t et_g3c4_private_p2g2_eos_first_frame_carrier_v1(
    void *context, void *input, void *staging_header, int64_t carrier_bytes) {
  return et_g3c4_p2g2_first_frame_carrier(
      context, input, staging_header, carrier_bytes, 1);
}
#endif
#endif

#ifdef ET_G3C4_P2_G2_SECOND_FRAME_PRIVATE
static int et_g3c4_p2g2_second_output_clean(
    et_g3c4_context_internal *context, et_g3c4_output_internal *output) {
  et_g3c4_output_internal *pending = NULL;
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *ids = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  size_t stride = 0u;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending != output || output->parent_ctx != context ||
      output->prompt_length != 2 || output->generated_length != 2 ||
      output->numeric_ready != 0u || output->ids_copied != 0u ||
      output->text_ready != 0u || output->length != 0 ||
      output->cache_length != 0)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
  if (et_g3c4_p2g2_i1_publication_preflight(context, output) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  if (et_g3c4_capture_i64(et_m3_private_i64_unborrowed_v1(
          output->ids, &error), &error) != 0 ||
      et_g3c4_capture_i64(et_i64_tensor_borrow_begin_v1(
          output->ids, &borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_view_v1(
          borrow, &ids, &error), &error) != 0 ||
      et_g3c4_capture_i64(et_i64_tensor_stride_bytes_at_v1(
          output->ids, 0u, &stride, &error), &error) != 0)
    goto fail;
  if (ids == NULL || ids->struct_size != sizeof(*ids) ||
      ids->rank != 1u || ids->shape == NULL || ids->shape[0] != 2u ||
      ids->data == NULL || ids->byte_length != 2u * sizeof(int64_t) ||
      ids->dtype == NULL || strcmp(ids->dtype, "i64") != 0 ||
      ids->device == NULL || strcmp(ids->device, "cpu") != 0 ||
      ids->layout != ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR ||
      ids->offset_bytes != 0u || stride != sizeof(int64_t) ||
      memcmp(ids->data, (const int64_t[2]){0, 0}, 2u * sizeof(int64_t)) != 0) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
  return 0;
fail:
  first = et_g3c4_error_snapshot_internal();
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}

static int et_g3c4_p2g2_second_cache_preflight(
    et_g3c4_context_internal *context) {
  et_a2_kv_cache_read_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *keys = NULL, *values = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL, *keep = NULL;
  et_kernel_error error;
  et_g3c4_error_state_internal first;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_read_borrow_begin_v1(
          context->cache, &borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_read_borrow_layer_v1(
          borrow, 0u, &keys, &values, &lengths, &keep, &error), &error) != 0)
    goto fail;
  if (keys == NULL || values == NULL || lengths == NULL || keep == NULL ||
      lengths->data == NULL || lengths->byte_length != sizeof(int64_t) ||
      *(const int64_t *)lengths->data != 3 || keep->data == NULL ||
      keep->byte_length != 4u ||
      memcmp(keep->data, (const uint8_t[4]){1, 1, 1, 0}, 4u) != 0) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    goto fail;
  }
  if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
  return 0;
fail:
  first = et_g3c4_error_snapshot_internal();
  if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}

int64_t et_g3c4_private_p2g2_second_frame_carrier_v1(
    void *context_candidate, void *output_candidate,
    void *staging_header, int64_t carrier_bytes) {
  et_g3c4_context_internal *context;
  et_g3c4_output_internal *output;
  float last_logits[256], next_logits[256];
  int64_t declared_bytes, selected = -1, prefix_token;
  int64_t policy[6], rng[4];
  unsigned char encoded[8];
  size_t index;
  int64_t result;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (et_g3c4_p2g2_second_frame_preflight(context) != 0)
    return et_g3c4_error_state.category;
  if (!et_g3c4_token_frame_idle(context))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (!et_g3c4_prefill_binding_matches_pins(context))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);
  if (et_g3c4_p2g2_second_output_clean(context, output) != 0)
    return et_g3c4_error_state.category;
  if (carrier_bytes != 16 || !et_g3c4_range_valid(staging_header, 16u) ||
      (uintptr_t)staging_header % _Alignof(int64_t) != 0u)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (et_g3c4_p2g2_carrier_owned_alias(context, staging_header, 16u))
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  memcpy(&declared_bytes, staging_header, sizeof(declared_bytes));
  if (declared_bytes != 8)
    return et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  if (et_g3c4_p2g2_second_cache_preflight(context) != 0)
    return et_g3c4_error_state.category;
  memcpy(last_logits, context->p2g2_prefix_next_logits, sizeof(last_logits));
  memcpy(policy, context->generator_policy, sizeof(policy));
  memcpy(rng, context->generator_rng_words, sizeof(rng));
  prefix_token = context->p2g2_prefix_token;
  result = et_g3c4_token_frame_begin_last(context, last_logits, &selected, 1);
  if (result != 0) return result;
  result = et_g3c4_private_token_forward_v1(context, selected, next_logits);
  if (result != 0) return result;
  if (et_g3c4_admit_active_call(context) == NULL ||
      et_g3c4_admit_output(output, 0) == NULL)
    return et_g3c4_error_state.category;
  if (et_g3c4_p2g2_second_frame_preflight(context) != 0)
    return et_g3c4_error_state.category;
  if (context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY ||
      context->token_frame_candidate != selected ||
      !et_g3c4_prefill_binding_matches_pins(context) ||
      context->p2g2_prefix_token != prefix_token ||
      memcmp(policy, context->generator_policy, sizeof(policy)) != 0 ||
      memcmp(rng, context->generator_rng_words, sizeof(rng)) != 0 ||
      memcmp(last_logits, context->p2g2_prefix_next_logits, sizeof(last_logits)) != 0)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_p2g2_second_output_clean(context, output) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_p2g2_carrier_owned_alias(context, staging_header, 16u))
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  memcpy(&declared_bytes, staging_header, sizeof(declared_bytes));
  if (declared_bytes != 8)
    return et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  for (index = 0u; index < sizeof(encoded); index++)
    encoded[index] = (unsigned char)((uint64_t)selected >> (8u * index));
  memcpy((unsigned char *)staging_header + sizeof(declared_bytes), encoded, sizeof(encoded));
  return 0;
}
#endif

int64_t et_g3c4_private_output_copy_decode_ids_v1(
    void *context_candidate, void *output_candidate,
    void *staging_header) {
  et_g3c4_context_internal *context;
  et_g3c4_output_internal *output;
  et_g3c4_output_internal *pending = NULL;
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *view = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  unsigned char encoded[8] = {0};
  int64_t declared_bytes;
  int64_t token = 0;
  size_t payload_bytes;
  size_t carrier_bytes;
  size_t index;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending != output || output->parent_ctx != context ||
      context->call_kind != 2 ||
      output->generated_length != context->budget ||
      output->numeric_ready != 1u || output->ids_copied != 0u ||
      output->text_ready != 0u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (!et_g3c4_prefill_binding_matches_pins(context))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);

  payload_bytes = (size_t)output->generated_length * sizeof(int64_t);
  carrier_bytes = sizeof(declared_bytes) + payload_bytes;
  if (!et_g3c4_range_valid(staging_header, carrier_bytes))
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (et_g3c4_output_decode_owned_alias(
          context, staging_header, carrier_bytes))
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);

  if (et_g3c4_capture_i64(
          et_i64_tensor_borrow_begin_v1(
              output->ids, &borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_i64(
          et_i64_tensor_borrow_view_v1(borrow, &view, &error),
          &error) != 0)
    goto fail;
  if (view == NULL || view->rank != 1u || view->shape == NULL ||
      view->shape[0] != (uint64_t)output->generated_length ||
      view->byte_length != payload_bytes ||
      (payload_bytes != 0u && view->data == NULL)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (payload_bytes != 0u &&
      et_g3c4_ranges_overlap(
          staging_header, carrier_bytes, view->data, view->byte_length)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
    goto fail;
  }
  memcpy(&declared_bytes, staging_header, sizeof(declared_bytes));
  if (declared_bytes < 0 || (uint64_t)declared_bytes != payload_bytes) {
    (void)et_g3c4_fail(
        ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
    goto fail;
  }
  if (output->generated_length == 1) {
    token = *(const int64_t *)view->data;
    if (token < 0 || token > 255) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      goto fail;
    }
    for (index = 0u; index < sizeof(encoded); index++)
      encoded[index] = (unsigned char)((uint64_t)token >> (8u * index));
  }
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();

  if (payload_bytes != 0u)
    memcpy((unsigned char *)staging_header + sizeof(declared_bytes),
           encoded, payload_bytes);
  output->ids_copied = 1u;
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (borrow != NULL &&
      et_i64_tensor_borrow_end_v1(&borrow, &error) != 0)
    abort();
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}

#ifdef ET_G3C4_OUTPUT_TEXT_PRIVATE
int64_t et_g3c4_private_output_accept_text_v1(
    void *context_candidate, void *output_candidate,
    void *raw_header) {
  et_g3c4_context_internal *context;
  et_g3c4_output_internal *output;
  et_g3c4_output_internal *pending = NULL;
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *view = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  int64_t declared_bytes;
  int64_t token = 0;
  size_t payload_bytes;
  size_t carrier_bytes;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending != output || output->parent_ctx != context ||
      context->call_kind != 2 ||
      output->generated_length != context->budget ||
      output->numeric_ready != 1u || output->ids_copied != 1u ||
      output->text_ready != 0u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (!et_g3c4_prefill_binding_matches_pins(context))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);

  payload_bytes = (size_t)output->generated_length;
  carrier_bytes = sizeof(declared_bytes) + payload_bytes;
  if (!et_g3c4_range_valid(raw_header, carrier_bytes))
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (et_g3c4_output_decode_owned_alias(
          context, raw_header, carrier_bytes))
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  memcpy(&declared_bytes, raw_header, sizeof(declared_bytes));
  if (declared_bytes < 0 || (uint64_t)declared_bytes != payload_bytes)
    return et_g3c4_fail(
        ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);

  if (et_g3c4_capture_i64(
          et_i64_tensor_borrow_begin_v1(
              output->ids, &borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_i64(
          et_i64_tensor_borrow_view_v1(borrow, &view, &error),
          &error) != 0)
    goto accept_fail;
  if (view == NULL || view->rank != 1u || view->shape == NULL ||
      view->shape[0] != (uint64_t)output->generated_length ||
      view->byte_length != payload_bytes * sizeof(int64_t) ||
      (payload_bytes != 0u && view->data == NULL)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto accept_fail;
  }
  if (payload_bytes != 0u &&
      et_g3c4_ranges_overlap(
          raw_header, carrier_bytes, view->data, view->byte_length)) {
    (void)et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
    goto accept_fail;
  }
  if (output->generated_length == 1) {
    token = *(const int64_t *)view->data;
    if (token < 0 || token > 255 ||
        ((const unsigned char *)raw_header)[sizeof(declared_bytes)] !=
            (unsigned char)token) {
      (void)et_g3c4_fail(
          ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SHAPE);
      goto accept_fail;
    }
  }
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();

  output->text_ready = 1u;
  return 0;

accept_fail:
  first = et_g3c4_error_snapshot_internal();
  if (borrow != NULL &&
      et_i64_tensor_borrow_end_v1(&borrow, &error) != 0)
    abort();
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}
#endif
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
/* The raw carrier is one decoded V256 byte, preceded by its byte count.
 * No output is made live by this intermediate commit. */
int64_t et_g3c4_private_p2g2_prefix_commit_v1(
    void *context_candidate, void *output_candidate,
    const void *raw_header) {
  et_g3c4_context_internal *context;
  et_g3c4_output_internal *output, *pending = NULL;
  et_i64_tensor_borrow *ids_borrow = NULL;
  const et_kernel_tensor_view_v1 *ids = NULL;
  et_a2_kv_cache_transaction_view *cache_view = NULL;
  const et_kernel_tensor_view_v1 *keys = NULL, *values = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL, *mask = NULL;
  et_i64_tensor_error ids_error;
  et_kernel_error cache_error;
  et_g3c4_error_state_internal first;
  int64_t raw_length;
  int64_t selected;
  unsigned char raw;
  size_t ids_stride = 0u;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending != output || output->parent_ctx != context ||
      output->prompt_length != 2 || output->generated_length != 2 ||
      output->numeric_ready != 0u || output->ids_copied != 0u ||
      output->text_ready != 0u || context->call_kind != 2 ||
      context->budget != 2 || context->p2g2_prefix_committed != 0u ||
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY ||
      context->token_frame_transaction == NULL ||
      context->token_frame_position != 2 ||
      !et_g3c4_prefill_binding_matches_pins(context))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
  if (et_g3c4_p2g2_i1_publication_preflight(context, output) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  selected = context->token_frame_candidate;
  /* First-token EOS needs the later terminal publication contract. */
  if (selected == context->generator_policy[5])
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (!et_g3c4_range_valid(raw_header, sizeof(raw_length) + 1u) ||
      et_g3c4_output_decode_owned_alias(
          context, raw_header, sizeof(raw_length) + 1u))
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  memcpy(&raw_length, raw_header, sizeof(raw_length));
  raw = ((const unsigned char *)raw_header)[sizeof(raw_length)];
  if (raw_length != 1 || raw != (unsigned char)selected)
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SHAPE);

  if (et_g3c4_capture_i64(et_i64_tensor_borrow_begin_v1(
          output->ids, &ids_borrow, &ids_error), &ids_error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_view_v1(
          ids_borrow, &ids, &ids_error), &ids_error) != 0)
    goto fail;
  if (et_g3c4_capture_i64(et_i64_tensor_stride_bytes_at_v1(
          output->ids, 0u, &ids_stride, &ids_error), &ids_error) != 0)
    goto fail;
  if (ids == NULL || ids->struct_size != sizeof(*ids) ||
      ids->rank != 1u || ids->shape == NULL || ids->shape[0] != 2u ||
      ids->data == NULL ||
      ids->byte_length != 2u * sizeof(int64_t) ||
      ids->dtype == NULL || strcmp(ids->dtype, "i64") != 0 ||
      ids->device == NULL || strcmp(ids->device, "cpu") != 0 ||
      ids->layout != ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR ||
      ids->offset_bytes != 0u || ids_stride != sizeof(int64_t) ||
      (uintptr_t)ids->data % _Alignof(int64_t) != 0u ||
      memcmp(ids->data, (const int64_t[2]){0, 0},
             2u * sizeof(int64_t)) != 0) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_i64_tensor_borrow_end_v1(&ids_borrow, &ids_error) != 0) abort();

  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_begin_v1(
          context->token_frame_transaction, 0u, &cache_view,
          &cache_error), &cache_error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_tensors_v1(
          cache_view, &keys, &values, &lengths, &mask,
          &cache_error), &cache_error) != 0)
    goto fail;
  if (keys == NULL || values == NULL || lengths == NULL || mask == NULL ||
      keys->rank != 4u || values->rank != 4u ||
      keys->shape == NULL || values->shape == NULL ||
      keys->shape[0] != 1u || keys->shape[1] != 2u ||
      keys->shape[2] != 4u || keys->shape[3] != 2u ||
      memcmp(keys->shape, values->shape, 4u * sizeof(uint64_t)) != 0 ||
      keys->data == NULL || values->data == NULL ||
      keys->byte_length != sizeof(context->p2g2_frame_keys) ||
      values->byte_length != sizeof(context->p2g2_frame_values) ||
      memcmp(keys->data, context->p2g2_frame_keys,
             sizeof(context->p2g2_frame_keys)) != 0 ||
      memcmp(values->data, context->p2g2_frame_values,
             sizeof(context->p2g2_frame_values)) != 0 ||
      lengths->rank != 1u || lengths->shape == NULL ||
      lengths->shape[0] != 1u || lengths->data == NULL ||
      lengths->byte_length != sizeof(int64_t) ||
      *(const int64_t *)lengths->data != 3 ||
      mask->rank != 2u || mask->shape == NULL ||
      mask->shape[0] != 1u || mask->shape[1] != 4u ||
      mask->data == NULL || mask->byte_length != 4u ||
      memcmp(mask->data, (const uint8_t[4]){1u, 1u, 1u, 0u}, 4u) != 0) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_a2_kv_cache_transaction_view_end_v1(
          &cache_view, &cache_error) != 0) abort();
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
  if (et_g3c4_p2g2_i1_publication_preflight(context, output) != 0)
    return et_g3c4_error_state.category;
#endif

#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  /* All fallible work is above this point. The A2 commit must succeed on
   * the verified, view-free transaction or the process fails closed. */
  if (et_a2_kv_cache_transaction_commit_v1(
          &context->token_frame_transaction, &cache_error) != 0) abort();
  memcpy(context->generator_rng_words, context->token_frame_successor,
         sizeof(context->generator_rng_words));
  memcpy(context->p2g2_prefix_next_logits,
         context->p2g2_frame_next_logits,
         sizeof(context->p2g2_prefix_next_logits));
  context->p2g2_prefix_token = selected;
  context->p2g2_prefix_raw = raw;
  et_g3c4_token_frame_reset(context);
  context->p2g2_prefix_committed = 1u;
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (cache_view != NULL &&
      et_a2_kv_cache_transaction_view_end_v1(
          &cache_view, &cache_error) != 0) abort();
  if (ids_borrow != NULL &&
      et_i64_tensor_borrow_end_v1(&ids_borrow, &ids_error) != 0) abort();
  et_g3c4_error_restore_internal(first);
  return first.category;
}
#endif
#endif
#endif

#ifdef ET_G3C4_P2_G1_COPYOUT_PRIVATE
static int64_t et_g3c4_copyout_carrier_preflight(
    const void *carrier, size_t bytes) {
  const et_g3c4_transport_header_internal *transport;
  const et_g3c4_model_owner_internal *model;
  int32_t overlap;
#ifdef ET_CPU4_TRAINING_PRIVATE
  if (cpu4_control_span_overlaps(carrier, bytes))
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
#endif
  for (transport = et_g3c4_transport_registry; transport != NULL;
       transport = transport->registry_next)
    if (et_g3c4_ranges_overlap(
            carrier, bytes, transport,
            et_g3c4_transport_record_bytes(transport)))
      return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  for (model = et_g3c4_owner_registry; model != NULL;
       model = model->registry_next)
    if (et_g3c4_ranges_overlap(carrier, bytes, model, sizeof(*model)))
      return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  overlap = et_i64_tensor_private_storage_overlap_v1(carrier, bytes);
  if (overlap < 0)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (overlap > 0)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  overlap = et_a2_kv_cache_private_storage_overlap_v1(carrier, bytes);
  if (overlap < 0)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (overlap > 0)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  overlap = et_f32_tensor_private_storage_overlap_v1(carrier, bytes);
  if (overlap < 0)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (overlap > 0)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  return 0;
}

int64_t et_g3c4_private_output_copy_snapshot_v1(
    void *output_candidate, void *raw_header, void *destination_header) {
  et_g3c4_output_internal *output;
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *view = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  int64_t declared_raw, declared_destination, selected;
  int64_t words[7];
  unsigned char encoded[56];
  const size_t raw_bytes = sizeof(int64_t) + 1u;
  const size_t destination_bytes = sizeof(int64_t) + sizeof(encoded);

  et_g3c4_error_reset_internal();
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (output->transport.state != ET_G3C4_OUTPUT_PUBLISHED ||
      output->parent_ctx != NULL || output->prompt_length != 2 ||
      output->generated_length != 1 || output->length != 1 ||
      output->cache_length != 3 || output->numeric_ready != 1u ||
      output->ids_copied != 1u || output->text_ready != 1u)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (!et_g3c4_range_valid(raw_header, raw_bytes) ||
      !et_g3c4_range_valid(destination_header, destination_bytes))
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (et_g3c4_ranges_overlap(
          raw_header, raw_bytes, destination_header, destination_bytes))
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  if (et_g3c4_copyout_carrier_preflight(raw_header, raw_bytes) != 0 ||
      et_g3c4_copyout_carrier_preflight(
          destination_header, destination_bytes) != 0)
    return et_g3c4_error_state.category;
  memcpy(&declared_raw, raw_header, sizeof(declared_raw));
  memcpy(&declared_destination, destination_header,
         sizeof(declared_destination));
  if (declared_raw != 1 || declared_destination != 56)
    return et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_begin_v1(
          output->ids, &borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_view_v1(
          borrow, &view, &error), &error) != 0)
    goto fail;
  if (view == NULL || view->rank != 1u || view->shape == NULL ||
      view->shape[0] != 1u || view->byte_length != sizeof(int64_t) ||
      view->data == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  memcpy(&selected, view->data, sizeof(selected));
  if (selected < 0 || selected > 255) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (((const unsigned char *)raw_header)[sizeof(int64_t)] !=
      (unsigned char)selected) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SHAPE);
    goto fail;
  }
  words[0] = selected;
  words[1] = output->length;
  words[2] = output->cache_length;
  memcpy(&words[3], output->rng, sizeof(output->rng));
  for (size_t word = 0u; word < 7u; word++)
    for (size_t byte = 0u; byte < sizeof(int64_t); byte++)
      encoded[word * sizeof(int64_t) + byte] =
          (unsigned char)((uint64_t)words[word] >> (8u * byte));
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
  memcpy((unsigned char *)destination_header + sizeof(int64_t),
         encoded, sizeof(encoded));
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (borrow != NULL && et_i64_tensor_borrow_end_v1(&borrow, &error) != 0)
    abort();
  et_g3c4_error_restore_internal(first);
  return et_g3c4_error_state.category;
}
#endif

#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
static int64_t et_g3c4_p2g1_publication_preflight(
    et_g3c4_context_internal *context,
    et_g3c4_output_internal *output) {
  et_g3c4_output_internal *pending = NULL;
  et_i64_tensor_borrow *ids_borrow = NULL;
  const et_kernel_tensor_view_v1 *ids = NULL;
  et_a2_kv_cache_transaction_view *cache_view = NULL;
  const et_kernel_tensor_view_v1 *keys = NULL, *values = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL, *mask = NULL;
  et_i64_tensor_error ids_error;
  et_kernel_error cache_error;
  et_g3c4_error_state_internal first;
  size_t ids_stride = 0u;

  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (output == NULL || pending != output || output->parent_ctx != context ||
      context->call_kind != 2 || context->budget != 1 ||
      context->token_frame_position != 2 ||
      context->token_frame_transaction == NULL ||
      (context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY &&
       context->token_frame_state != ET_G3C4_TOKEN_FRAME_PREPARED &&
       context->token_frame_state != ET_G3C4_TOKEN_FRAME_END_READY) ||
      output->transport.state != 0u || output->prompt_length != 2 ||
      output->generated_length != 1 || output->length != 1 ||
      output->cache_length != 3 || output->numeric_ready != 1u ||
      output->ids_copied != 1u || output->text_ready != 1u ||
      output->ids == NULL ||
      memcmp(output->rng, context->token_frame_successor,
             sizeof(output->rng)) != 0)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (!et_g3c4_prefill_binding_matches_pins(context))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);

  if (et_g3c4_capture_i64(et_i64_tensor_borrow_begin_v1(
          output->ids, &ids_borrow, &ids_error), &ids_error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_view_v1(
          ids_borrow, &ids, &ids_error), &ids_error) != 0)
    goto fail;
  if (et_g3c4_capture_i64(et_i64_tensor_stride_bytes_at_v1(
          output->ids, 0u, &ids_stride, &ids_error), &ids_error) != 0)
    goto fail;
  if (ids == NULL || ids->struct_size != sizeof(*ids) ||
      ids->rank != 1u || ids->shape == NULL || ids->shape[0] != 1u ||
      ids->data == NULL || ids->byte_length != sizeof(int64_t) ||
      ids->dtype == NULL || strcmp(ids->dtype, "i64") != 0 ||
      ids->device == NULL || strcmp(ids->device, "cpu") != 0 ||
      ids->layout != ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR ||
      ids->offset_bytes != 0u || ids_stride != sizeof(int64_t) ||
      (uintptr_t)ids->data % _Alignof(int64_t) != 0u ||
      *(const int64_t *)ids->data != context->token_frame_candidate ||
      *(const int64_t *)ids->data < 0 ||
      *(const int64_t *)ids->data > 255) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SHAPE);
    goto fail;
  }
  if (et_i64_tensor_borrow_end_v1(&ids_borrow, &ids_error) != 0) abort();

  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_begin_v1(
          context->token_frame_transaction, 0u, &cache_view,
          &cache_error), &cache_error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_tensors_v1(
          cache_view, &keys, &values, &lengths, &mask, &cache_error),
          &cache_error) != 0)
    goto fail;
  if (keys == NULL || values == NULL || lengths == NULL || mask == NULL ||
      keys->rank != 4u || values->rank != 4u ||
      keys->shape == NULL || values->shape == NULL ||
      keys->shape[0] != 1u || keys->shape[1] != 2u ||
      keys->shape[2] != 4u || keys->shape[3] != 2u ||
      memcmp(keys->shape, values->shape, 4u * sizeof(uint64_t)) != 0 ||
      keys->data == NULL || values->data == NULL ||
      keys->byte_length != 16u * sizeof(float) ||
      values->byte_length != 16u * sizeof(float) ||
      lengths->rank != 1u || lengths->shape == NULL ||
      lengths->shape[0] != 1u || lengths->data == NULL ||
      lengths->byte_length != sizeof(int64_t) ||
      *(const int64_t *)lengths->data != 3 ||
      mask->rank != 2u || mask->shape == NULL ||
      mask->shape[0] != 1u || mask->shape[1] != 4u ||
      mask->data == NULL || mask->byte_length != 4u ||
      memcmp(mask->data, (const uint8_t[4]){1u, 1u, 1u, 0u}, 4u) != 0) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_a2_kv_cache_transaction_view_end_v1(&cache_view,
                                               &cache_error) != 0)
    abort();
  return 0;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (cache_view != NULL &&
      et_a2_kv_cache_transaction_view_end_v1(
          &cache_view, &cache_error) != 0) abort();
  if (ids_borrow != NULL &&
      et_i64_tensor_borrow_end_v1(&ids_borrow, &ids_error) != 0) abort();
  et_g3c4_error_restore_internal(first);
  return first.category;
}

int64_t et_g3c4_private_generation_frame_prepare_v1(
    void *context_candidate, void *output_candidate) {
  et_g3c4_context_internal *context;
  et_g3c4_output_internal *output;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_p2g1_publication_preflight(context, output) != 0)
    return et_g3c4_error_state.category;
  context->token_frame_state = ET_G3C4_TOKEN_FRAME_PREPARED;
  return 0;
}

int64_t et_g3c4_private_generation_frame_commit_v1(
    void *context_candidate, void *output_candidate) {
  et_g3c4_context_internal *context;
  et_g3c4_output_internal *output;
  et_kernel_error error;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (context->token_frame_state != ET_G3C4_TOKEN_FRAME_END_READY)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_p2g1_publication_preflight(context, output) != 0)
    return et_g3c4_error_state.category;
  if (et_a2_kv_cache_transaction_commit_v1(
          &context->token_frame_transaction, &error) != 0) abort();
  memcpy(context->generator_rng_words, context->token_frame_successor,
         sizeof(context->generator_rng_words));
  context->budget = 0;
  output->parent_ctx = NULL;
  output->transport.state = ET_G3C4_OUTPUT_PUBLISHED;
  context->token_frame_state = ET_G3C4_TOKEN_FRAME_COMMITTED;
  return 0;
}
#endif

#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
static int64_t et_g3c4_manual_publication_preflight(
    et_g3c4_context_internal *context,
    et_g3c4_logits_internal *pending) {
  et_g3c4_manual_frame_internal *frame = context->manual_frame;
  et_a2_kv_cache_transaction_view *view = NULL;
  const et_kernel_tensor_view_v1 *keys = NULL, *values = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL, *mask = NULL;
  et_f32_tensor_borrow *tensor_borrow = NULL;
  et_f32_tensor_error f32_error;
  et_kernel_error kernel_error;
  et_g3c4_error_state_internal first;
  size_t offset = 0u;

  if (frame == NULL || frame->next_ordinal != 21 ||
      frame->a2_candidate == NULL || frame->a2_transaction == NULL ||
      pending == NULL || pending->parent_ctx != context ||
      !et_g3c4_token_frame_idle(context))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_capture_f32(et_g3c4_model_pins_check_internal(
          &context->pins, &f32_error), &f32_error) != 0 ||
      et_g3c4_cache_idle_preflight(context) != 0 ||
      et_g3c4_capture_f32(et_f32_tensor_borrow_begin_v1(
          pending->tensor, &tensor_borrow, &f32_error), &f32_error) != 0)
    return et_g3c4_error_state.category;
  if (et_f32_tensor_borrow_end_v1(&tensor_borrow, &f32_error) != 0)
    abort();
  if (frame->frame_kind == 2 &&
      !et_g3c4_prefill_binding_matches_pins(context))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);
  for (size_t index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *pin = &context->pins.views[index];
    if (pin->data == NULL ||
        pin->byte_length > sizeof(frame->binding_values) - offset)
      return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    if (frame->publication_state != 0u &&
        (frame->binding_identities[index] != context->pins.identities[index] ||
         memcmp(frame->binding_values + offset, pin->data,
                pin->byte_length) != 0))
      return et_g3c4_fail(
          ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);
    offset += pin->byte_length;
  }
  if (offset != sizeof(frame->binding_values))
    return et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_begin_v1(
          frame->a2_transaction, 0u, &view, &kernel_error),
          &kernel_error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_tensors_v1(
          view, &keys, &values, &lengths, &mask, &kernel_error),
          &kernel_error) != 0)
    goto fail;
  if (keys == NULL || values == NULL || lengths == NULL || mask == NULL ||
      ((const int64_t *)lengths->data)[0] !=
          (frame->frame_kind == 2 ? 2 : frame->input_length) ||
      ((const uint8_t *)mask->data)[0] != 1u ||
      ((frame->frame_kind == 2 || frame->input_length == 2) &&
       ((const uint8_t *)mask->data)[1] != 1u)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_a2_kv_cache_transaction_view_end_v1(&view, &kernel_error) != 0)
    abort();
  return 0;
fail:
  first = et_g3c4_error_snapshot_internal();
  if (et_a2_kv_cache_transaction_view_end_v1(&view, &kernel_error) != 0)
    abort();
  et_g3c4_error_restore_internal(first);
  return first.category;
}

int64_t et_g3c4_private_frame_prepare_v1(
    void *candidate, void *result) {
  et_g3c4_context_internal *context;
  et_g3c4_logits_internal *pending = NULL;
  et_g3c4_manual_frame_internal *frame;
  et_f32_tensor_error error;
  uint32_t bits[256];
  size_t offset = 0u;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  frame = context->manual_frame;
  if (frame == NULL || frame->publication_state != 0u ||
      frame->next_ordinal != 21)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending == NULL || pending != result)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (et_g3c4_manual_publication_preflight(context, pending) != 0)
    return et_g3c4_error_state.category;
  memcpy(bits, frame->z + (size_t)(frame->input_length - 1) * 256u,
         sizeof(bits));
  if (et_g3c4_capture_f32(et_f32_tensor_copy_bits_from_v1(
          pending->tensor, bits, 256u, &error), &error) != 0)
    return et_g3c4_error_state.category;
  for (size_t index = 0u; index < 14u; index++) {
    const et_kernel_tensor_view_v1 *pin = &context->pins.views[index];
    frame->binding_identities[index] = context->pins.identities[index];
    memcpy(frame->binding_values + offset, pin->data, pin->byte_length);
    offset += pin->byte_length;
  }
  frame->publication_state = 1u;
  return 0;
}

int64_t et_g3c4_private_frame_commit_v1(void *candidate) {
  et_g3c4_context_internal *context;
  et_g3c4_logits_internal *pending = NULL;
  et_g3c4_manual_frame_internal *frame;
  et_a2_kv_cache *old_cache;
  et_kernel_error error;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  frame = context->manual_frame;
  if (frame == NULL || frame->publication_state != 2u)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_pending_logits_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_manual_publication_preflight(context, pending) != 0)
    return et_g3c4_error_state.category;

  /* All recoverable checks precede this tail. Unexpected native failures
   * would otherwise expose a partially published cache. */
  if (et_a2_kv_cache_transaction_commit_v1(
          &frame->a2_transaction, &error) != 0) abort();
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  old_cache = context->p2g2_a2_read.cache;
#else
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  old_cache = context->p2g2_a2_staged.cache;
#else
  old_cache = context->cache;
#endif
#endif
  if (et_a2_kv_cache_destroy_v1(&old_cache, &error) != 0) abort();
  context->cache = frame->a2_candidate;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  context->p2g2_a2_read.cache = frame->a2_candidate;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  context->p2g2_a2_staged.cache = frame->a2_candidate;
#endif
  frame->a2_candidate = NULL;
  if (frame->frame_kind == 1) {
    memcpy(context->prefill_binding_identities, frame->binding_identities,
           sizeof(frame->binding_identities));
    memcpy(context->prefill_binding_values, frame->binding_values,
           sizeof(frame->binding_values));
    memset(context->prefill_tokens, 0, sizeof(context->prefill_tokens));
    memcpy(context->prefill_tokens, frame->input_ids,
           (size_t)frame->input_length * sizeof(frame->input_ids[0]));
    context->prefill_binding_ready = 1u;
  }
  pending->parent_ctx = NULL;
  pending->transport.state = ET_G3C4_LOGITS_PUBLISHED;
  frame->publication_state = 3u;
  return 0;
}
#endif

#ifdef ET_G3C4_ACTIVE_CALL_TESTING
static void et_g3c4_active_call_rollback(
    et_g3c4_context_internal *context,
    et_g3c4_error_state_internal first) {
  if ((context->acquired_mask & ET_G3C4_ACQUIRED_OWNER) != 0u) {
    if (context->owner->active != context) abort();
    context->owner->active = NULL;
    context->acquired_mask &= (uint32_t)~ET_G3C4_ACQUIRED_OWNER;
  }
  if ((context->acquired_mask & ET_G3C4_ACQUIRED_BUSY) != 0u) {
    ET_G3C4_CONTEXT_BUSY(context) = ET_G3C4_CALL_IDLE;
    context->acquired_mask &= (uint32_t)~ET_G3C4_ACQUIRED_BUSY;
  }
  if ((context->acquired_mask & ET_G3C4_ACQUIRED_METADATA) != 0u) {
    context->call_kind = 0;
    context->budget = 0;
    context->acquired_mask &= (uint32_t)~ET_G3C4_ACQUIRED_METADATA;
  }
  if ((context->acquired_mask & ET_G3C4_ACQUIRED_PINS) != 0u) {
    et_g3c4_model_pins_end_internal(&context->pins);
    context->acquired_mask &= (uint32_t)~ET_G3C4_ACQUIRED_PINS;
  }
  et_g3c4_error_restore_internal(first);
}

static int et_g3c4_active_call_inject(
    et_g3c4_context_internal *context, size_t completed) {
  et_g3c4_error_state_internal first;
  if (et_g3c4_active_call_fail_after != completed) return 0;
  (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
  first = et_g3c4_error_snapshot_internal();
  et_g3c4_active_call_rollback(context, first);
  return 1;
}
#endif

int64_t et_g3c4_private_call_acquire_v1(
    void *candidate, int64_t call_kind, int64_t budget) {
  et_g3c4_context_internal *context;
  et_f32_tensor_error error;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_idle_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  if (!et_g3c4_valid_call_tuple(call_kind, budget))
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
#ifdef ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE
  if (budget == 2 && context->generator_policy[4] != 2)
    return et_g3c4_fail(
        ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
#endif
  if (et_g3c4_cache_idle_preflight(context) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_f32(
          et_g3c4_model_pins_begin_internal(
              context->owner->parameters, context->owner->handles,
              &context->pins, &error), &error) != 0)
    return et_g3c4_error_state.category;
  context->acquired_mask = ET_G3C4_ACQUIRED_PINS;
#ifdef ET_G3C4_ACTIVE_CALL_TESTING
  if (et_g3c4_active_call_inject(context, 1u))
    return et_g3c4_error_state.category;
#endif
  context->call_kind = call_kind;
  context->budget = budget;
  context->acquired_mask |= ET_G3C4_ACQUIRED_METADATA;
#ifdef ET_G3C4_ACTIVE_CALL_TESTING
  if (et_g3c4_active_call_inject(context, 2u))
    return et_g3c4_error_state.category;
#endif
  ET_G3C4_CONTEXT_BUSY(context) = ET_G3C4_CALL_ACTIVE;
  context->acquired_mask |= ET_G3C4_ACQUIRED_BUSY;
#ifdef ET_G3C4_ACTIVE_CALL_TESTING
  if (et_g3c4_active_call_inject(context, 3u))
    return et_g3c4_error_state.category;
#endif
  context->owner->active = context;
  context->acquired_mask |= ET_G3C4_ACQUIRED_OWNER;
#ifdef ET_G3C4_ACTIVE_CALL_TESTING
  if (et_g3c4_active_call_inject(context, 4u))
    return et_g3c4_error_state.category;
#endif
  return 0;
}

int64_t et_g3c4_private_call_prepare_end_v1(void *candidate) {
  et_g3c4_context_internal *context;
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  et_g3c4_output_internal *pending_output = NULL;
#endif
#ifdef ET_G3C4_LOGITS_RESERVATION_PRIVATE
  et_g3c4_logits_internal *pending_logits = NULL;
#endif
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
  if (context->p2g2_prefix_committed != 0u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
  if (context->manual_frame != NULL
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
      && context->manual_frame->publication_state != 1u
#endif
      )
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  if (et_g3c4_pending_output_lookup(context, &pending_output) != 0)
    return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  if (pending_output != NULL &&
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_PREPARED)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#else
  if (pending_output != NULL)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#endif
#ifdef ET_G3C4_LOGITS_RESERVATION_PRIVATE
  if (et_g3c4_pending_logits_lookup(context, &pending_logits) != 0)
    return et_g3c4_error_state.category;
  if (pending_logits != NULL
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
      && context->manual_frame == NULL
#endif
      )
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  if (pending_output != NULL) {
    if (et_g3c4_p2g1_publication_preflight(
            context, pending_output) != 0)
      return et_g3c4_error_state.category;
    context->token_frame_state = ET_G3C4_TOKEN_FRAME_END_READY;
    return 0;
  }
#endif
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
  if (context->manual_frame != NULL) {
    if (et_g3c4_manual_publication_preflight(
            context, pending_logits) != 0)
      return et_g3c4_error_state.category;
    context->manual_frame->publication_state = 2u;
    return 0;
  }
#endif
#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
  if (context->token_frame_state == ET_G3C4_TOKEN_FRAME_READY)
    return 0;
  if (!et_g3c4_token_frame_idle(context))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
  return et_g3c4_cache_idle_preflight(context);
}

static int64_t et_g3c4_active_call_drain(
    et_g3c4_context_internal *context) {
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
  if (context->p2g2_i1_lease.borrow != NULL) abort();
  context->p2g2_i1_lease.output = NULL;
  context->p2g2_i1_lease.ids = NULL;
  context->p2g2_i1_lease.used = 0u;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (context->p2g2_a2_read.borrow != NULL) abort();
  context->p2g2_a2_read.output = NULL;
  context->p2g2_a2_read.used = 0u;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (context->p2g2_a2_staged.view != NULL) abort();
  context->p2g2_a2_staged.output = NULL;
  context->p2g2_a2_staged.transaction = NULL;
  context->p2g2_a2_staged.used = 0u;
#endif
  et_g3c4_model_pins_end_internal(&context->pins);
  context->owner->active = NULL;
  context->call_kind = 0;
  context->budget = 0;
  ET_G3C4_CONTEXT_BUSY(context) = ET_G3C4_CALL_IDLE;
  context->acquired_mask = 0u;
  return 0;
}

int64_t et_g3c4_private_call_finish_v1(void *candidate) {
  et_g3c4_context_internal *context;
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  et_g3c4_output_internal *pending_output = NULL;
#endif
#ifdef ET_G3C4_LOGITS_RESERVATION_PRIVATE
  et_g3c4_logits_internal *pending_logits = NULL;
#endif
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
  if (context->p2g2_prefix_committed != 0u)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
  if (context->manual_frame != NULL &&
      context->manual_frame->publication_state == 3u) {
    free(context->manual_frame);
    context->manual_frame = NULL;
    return et_g3c4_active_call_drain(context);
  }
#endif
#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
  if (context->manual_frame != NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  if (et_g3c4_pending_output_lookup(context, &pending_output) != 0)
    return et_g3c4_error_state.category;
  if (pending_output != NULL)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#ifdef ET_G3C4_LOGITS_RESERVATION_PRIVATE
  if (et_g3c4_pending_logits_lookup(context, &pending_logits) != 0)
    return et_g3c4_error_state.category;
  if (pending_logits != NULL)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  if (context->token_frame_state == ET_G3C4_TOKEN_FRAME_COMMITTED) {
    et_g3c4_token_frame_reset(context);
    return et_g3c4_active_call_drain(context);
  }
#endif
  if (!et_g3c4_token_frame_idle(context))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
  return et_g3c4_active_call_drain(context);
}

int64_t et_g3c4_private_call_abort_v1(void *candidate) {
  et_g3c4_context_internal *context;
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  int staged_frame = 0;
#endif
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  et_g3c4_output_internal *pending_output = NULL;
#endif
#ifdef ET_G3C4_LOGITS_RESERVATION_PRIVATE
  et_g3c4_logits_internal *pending_logits = NULL;
#endif
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(candidate);
  if (context == NULL) return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  if (context->token_frame_state == ET_G3C4_TOKEN_FRAME_COMMITTED)
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#ifdef ET_G3C4_MANUAL_FRAME_COMMIT_PRIVATE
  if (context->manual_frame != NULL &&
      context->manual_frame->publication_state == 3u)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  if (et_g3c4_pending_output_lookup(context, &pending_output) != 0)
    return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
  if (context->p2g2_i1_lease.borrow != NULL &&
      pending_output != context->p2g2_i1_lease.output)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_IDENTITY);
#endif
  if (pending_output != NULL &&
      et_g3c4_output_discard_preflight(pending_output) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_LOGITS_RESERVATION_PRIVATE
  if (et_g3c4_pending_logits_lookup(context, &pending_logits) != 0)
    return et_g3c4_error_state.category;
#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
  if (pending_logits != NULL && !et_g3c4_token_frame_idle(context))
    return et_g3c4_fail(
        ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
#endif
#endif
#ifdef ET_G3C4_TOKEN_FRAME_PRIVATE
  if (!et_g3c4_token_frame_idle(context)) {
#if defined(ET_G3C4_P2_G1_PUBLICATION_PRIVATE) || \
    defined(ET_G3C4_P2_G2_FIRST_FRAME_PRIVATE)
    if (context->token_frame_state == ET_G3C4_TOKEN_FRAME_READY
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
        || context->token_frame_state == ET_G3C4_TOKEN_FRAME_PREPARED ||
        context->token_frame_state == ET_G3C4_TOKEN_FRAME_END_READY
#endif
        ) {
      et_a2_kv_cache_transaction_view *view = NULL;
      et_kernel_error error;
      if (et_g3c4_capture_kernel(
              et_a2_kv_cache_transaction_view_begin_v1(
                  context->token_frame_transaction, 0u, &view, &error),
              &error) != 0)
        return et_g3c4_error_state.category;
      if (et_a2_kv_cache_transaction_view_end_v1(&view, &error) != 0)
        abort();
    }
#endif
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
    staged_frame = 1;
#endif
    et_g3c4_token_frame_discard(context);
  }
#endif
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
  if (!staged_frame && et_g3c4_cache_idle_preflight(context) != 0)
#else
  if (et_g3c4_cache_idle_preflight(context) != 0)
#endif
    return et_g3c4_error_state.category;
#ifdef ET_G3C4_LOGITS_RESERVATION_PRIVATE
  if (pending_logits != NULL) {
    et_f32_tensor_error error;
    if (et_g3c4_capture_f32(
            et_f32_tensor_destroy_v1(&pending_logits->tensor, &error),
            &error) != 0)
      return et_g3c4_error_state.category;
    pending_logits->parent_ctx = NULL;
    pending_logits->transport.state = ET_G3C4_CONTEXT_DEAD;
  }
#endif
#ifdef ET_G3C4_OUTPUT_RESERVATION_PRIVATE
  if (pending_output != NULL &&
      et_g3c4_output_discard_pending(pending_output) != 0) {
#ifdef ET_G3C4_P2_G1_PUBLICATION_PRIVATE
    if (staged_frame) abort();
#endif
    return et_g3c4_error_state.category;
  }
#endif
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
  et_g3c4_p2g2_prefix_clear(context);
#endif
#ifdef ET_G3C4_MANUAL_FRAME_BEGIN_PRIVATE
#ifdef ET_G3C4_MANUAL_A2_PRIVATE
  if (context->manual_frame != NULL) {
    et_kernel_error error;
    et_g3c4_manual_frame_internal *frame = context->manual_frame;
    if (frame->a2_transaction != NULL &&
        et_g3c4_capture_kernel(et_a2_kv_cache_transaction_abort_v1(
            &frame->a2_transaction, &error), &error) != 0)
      return et_g3c4_error_state.category;
    if (frame->a2_candidate != NULL &&
        et_g3c4_capture_kernel(et_a2_kv_cache_destroy_v1(
            &frame->a2_candidate, &error), &error) != 0)
      return et_g3c4_error_state.category;
  }
#endif
  free(context->manual_frame);
  context->manual_frame = NULL;
#endif
  return et_g3c4_active_call_drain(context);
}
#endif
#endif

#ifdef ET_G3C4_P2_G2_TERMINAL_PRIVATE
#ifdef ET_G3C4_P2_G2_TERMINAL_TESTING
static int et_g3c4_terminal_test_fail_drain;
#endif
static int et_g3c4_terminal_rng_valid(
    const et_g3c4_context_internal *context) {
  const int64_t *before = context->generator_rng_words;
  const int64_t *after = context->token_frame_successor;
  if (before[0] != 1 || before[1] < 0 || after[0] != 1 ||
      after[1] != before[1]) return 0;
  if (context->generator_policy[0] == 0)
    return memcmp(before, after, 4u * sizeof(int64_t)) == 0;
  if (context->generator_policy[0] != 1 ||
      (before[2] == -1 && before[3] == -1)) return 0;
  const uint64_t low = (uint64_t)before[2] + UINT64_C(1);
  const uint64_t high = (uint64_t)before[3] + (uint64_t)(low == 0u);
  return (uint64_t)after[2] == low && (uint64_t)after[3] == high;
}

static int64_t et_g3c4_terminal_raw_preflight(
    const et_g3c4_context_internal *context, const void *raw,
    int64_t extent, int64_t selected) {
  int64_t declared = 0;
  if (extent != 9 || !et_g3c4_range_valid(raw, 9u) ||
      (uintptr_t)raw % _Alignof(int64_t) != 0u)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (et_g3c4_p2g2_carrier_owned_alias(context, raw, 9u))
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  memcpy(&declared, raw, sizeof(declared));
  if (declared != 1 || selected < 0 || selected > 255 ||
      ((const unsigned char *)raw)[8] != (unsigned char)selected)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SHAPE);
  return 0;
}

static int64_t et_g3c4_terminal_candidate_preflight(
    et_g3c4_context_internal *context, int64_t prior) {
  et_a2_kv_cache_transaction_view *candidate = NULL;
  const et_kernel_tensor_view_v1 *k = NULL, *v = NULL;
  const et_kernel_tensor_view_v1 *lengths = NULL, *keep = NULL;
  et_kernel_error error;
  et_g3c4_error_state_internal first;
  const uint64_t shape[4] = {1u, 2u, 4u, 2u};
  const uint8_t final_masks[2][4] = {{1u, 1u, 1u, 0u},
                                     {1u, 1u, 1u, 1u}};
  if (!et_a2_kv_cache_private_terminal_transaction_witness_v1(
          context->token_frame_transaction, context->cache, prior))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_begin_v1(
          context->token_frame_transaction, 0u, &candidate, &error),
          &error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_kernel(et_a2_kv_cache_transaction_view_tensors_v1(
          candidate, &k, &v, &lengths, &keep, &error), &error) != 0)
    goto fail;
  if (k == NULL || v == NULL || lengths == NULL || keep == NULL ||
      k->data == NULL || v->data == NULL ||
      k->rank != 4u || v->rank != 4u ||
      k->shape == NULL || v->shape == NULL ||
      memcmp(k->shape, shape, sizeof(shape)) != 0 ||
      memcmp(v->shape, shape, sizeof(shape)) != 0 ||
      k->byte_length != sizeof(context->p2g2_frame_keys) ||
      v->byte_length != sizeof(context->p2g2_frame_values) ||
      memcmp(k->data, context->p2g2_frame_keys, k->byte_length) != 0 ||
      memcmp(v->data, context->p2g2_frame_values, v->byte_length) != 0 ||
      lengths->rank != 1u || lengths->shape == NULL ||
      lengths->shape[0] != 1u || lengths->data == NULL ||
      lengths->byte_length != sizeof(int64_t) ||
      *(const int64_t *)lengths->data != prior + 1 ||
      keep->rank != 2u || keep->shape == NULL ||
      keep->shape[0] != 1u || keep->shape[1] != 4u ||
      keep->data == NULL || keep->byte_length != 4u ||
      memcmp(keep->data, final_masks[prior - 2], 4u) != 0) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    goto fail;
  }
  if (et_a2_kv_cache_transaction_view_end_v1(&candidate, &error) != 0)
    abort();
  if (!et_a2_kv_cache_private_terminal_transaction_witness_v1(
          context->token_frame_transaction, context->cache, prior))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  return 0;
fail:
  first = et_g3c4_error_snapshot_internal();
  if (candidate != NULL &&
      et_a2_kv_cache_transaction_view_end_v1(&candidate, &error) != 0)
    abort();
  et_g3c4_error_restore_internal(first);
  return first.category;
}

int64_t et_g3c4_private_p2g2_terminal_commit_v1(
    void *context_candidate, void *output_candidate,
    const void *first_raw_header, int64_t first_raw_bytes,
    const void *second_raw_header, int64_t second_raw_bytes) {
  et_g3c4_context_internal *context;
  et_g3c4_output_internal *output, *pending = NULL;
  et_i64_tensor_error ids_error;
  et_kernel_error cache_error;
  int64_t ids[2] = {0, 0};
  int64_t count, prior;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return et_g3c4_error_state.category;
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending != output || output->parent_ctx != context ||
      output->transport.state != 0u || output->prompt_length != 2 ||
      output->generated_length != 2 || output->length != 0 ||
      output->cache_length != 0 || output->numeric_ready != 0u ||
      output->ids_copied != 0u || output->text_ready != 0u ||
      !et_g3c4_zero_i64_words(output->rng, 4u) ||
      context->call_kind != 2 || context->budget != 2 ||
      context->generator_policy[4] != 2 ||
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY ||
      context->token_frame_transaction == NULL ||
      !et_g3c4_terminal_rng_valid(context))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  count = context->p2g2_prefix_committed ? 2 : 1;
  prior = count == 1 ? 2 : 3;
  if (context->token_frame_position != prior ||
      context->p2g2_second_frame != (uint32_t)(count == 2) ||
      (count == 1 && context->token_frame_candidate !=
           context->generator_policy[5]) ||
      (count == 2 &&
       (context->p2g2_prefix_token == context->generator_policy[5] ||
        context->p2g2_prefix_raw !=
            (unsigned char)context->p2g2_prefix_token)))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (!et_g3c4_prefill_binding_matches_pins(context))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);
  ids[0] = count == 1 ? context->token_frame_candidate :
                        context->p2g2_prefix_token;
  if (count == 2) ids[1] = context->token_frame_candidate;
  if (et_g3c4_terminal_raw_preflight(
          context, first_raw_header, first_raw_bytes, ids[0]) != 0)
    return et_g3c4_error_state.category;
  if (count == 1) {
    if (second_raw_header != NULL || second_raw_bytes != 0)
      return et_g3c4_fail(
          ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SHAPE);
  } else {
    if (et_g3c4_terminal_raw_preflight(
            context, second_raw_header, second_raw_bytes, ids[1]) != 0)
      return et_g3c4_error_state.category;
    if (et_g3c4_ranges_overlap(
            first_raw_header, 9u, second_raw_header, 9u))
      return et_g3c4_fail(
          ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  }
  if (et_g3c4_p2g2_second_output_clean(context, output) != 0 ||
      et_g3c4_terminal_candidate_preflight(context, prior) != 0)
    return et_g3c4_error_state.category;
  /* Fallible borrows have ended. Recheck identities, binding, raw bytes, and
   * the sole pending edge before crossing the first-ID-write boundary. */
  if (et_g3c4_admit_active_call(context) == NULL ||
      et_g3c4_admit_output(output, 0) == NULL ||
      et_g3c4_pending_output_lookup(context, &pending) != 0)
    return et_g3c4_error_state.category;
  if (pending != output || output->parent_ctx != context ||
      output->transport.state != 0u || output->prompt_length != 2 ||
      output->generated_length != 2 || output->length != 0 ||
      output->cache_length != 0 || output->numeric_ready != 0u ||
      output->ids_copied != 0u || output->text_ready != 0u ||
      !et_g3c4_zero_i64_words(output->rng, 4u) ||
      context->call_kind != 2 || context->budget != 2 ||
      context->generator_policy[4] != 2 ||
      context->token_frame_state != ET_G3C4_TOKEN_FRAME_READY ||
      context->token_frame_position != prior ||
      context->p2g2_prefix_committed != (uint32_t)(count == 2) ||
      context->p2g2_second_frame != (uint32_t)(count == 2) ||
      (count == 1 && context->token_frame_candidate !=
           context->generator_policy[5]) ||
      (count == 2 &&
       (context->p2g2_prefix_token == context->generator_policy[5] ||
        context->p2g2_prefix_raw !=
            (unsigned char)context->p2g2_prefix_token)) ||
      !et_g3c4_prefill_binding_matches_pins(context) ||
      !et_g3c4_terminal_rng_valid(context) ||
      context->token_frame_candidate != ids[count - 1] ||
      (count == 2 && context->p2g2_prefix_token != ids[0]))
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_terminal_raw_preflight(
          context, first_raw_header, first_raw_bytes, ids[0]) != 0 ||
      (count == 2 && et_g3c4_terminal_raw_preflight(
          context, second_raw_header, second_raw_bytes, ids[1]) != 0) ||
      et_g3c4_p2g2_second_output_clean(context, output) != 0)
    return et_g3c4_error_state.category;
  if ((count == 1 &&
       (second_raw_header != NULL || second_raw_bytes != 0)) ||
      (count == 2 && et_g3c4_ranges_overlap(
          first_raw_header, 9u, second_raw_header, 9u)))
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  if (et_g3c4_terminal_candidate_preflight(context, prior) != 0)
    return et_g3c4_error_state.category;
#ifdef ET_G3C4_P2_G2_CALL_I1_LEASE_PRIVATE
  if (et_g3c4_p2g2_i1_publication_preflight(context, output) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return et_g3c4_error_state.category;
#endif
  /* The validated I1 copy and A2 commit are the no-failure terminal tail. */
  if (et_i64_tensor_copy_from_v1(output->ids, ids, 2u, &ids_error) != 0)
    abort();
  if (et_a2_kv_cache_transaction_commit_v1(
          &context->token_frame_transaction, &cache_error) != 0)
    abort();
  memcpy(context->generator_rng_words, context->token_frame_successor,
         sizeof(context->generator_rng_words));
  memcpy(output->rng, context->generator_rng_words, sizeof(output->rng));
  output->length = count;
  output->cache_length = prior + 1;
  output->numeric_ready = output->ids_copied = output->text_ready = 1u;
  et_g3c4_token_frame_reset(context);
  et_g3c4_p2g2_prefix_clear(context);
  output->parent_ctx = NULL;
  output->transport.state = ET_G3C4_OUTPUT_TERMINAL;
#ifdef ET_G3C4_P2_G2_TERMINAL_TESTING
  if (et_g3c4_terminal_test_fail_drain) abort();
#endif
  if (et_g3c4_active_call_drain(context) != 0) abort();
  return 0;
}

static int64_t et_g3c4_terminal_snapshot_alias(
    const void *destination, size_t bytes) {
  const et_g3c4_transport_header_internal *transport;
  const et_g3c4_model_owner_internal *model;
  int32_t overlap;
#ifdef ET_CPU4_TRAINING_PRIVATE
  if (cpu4_control_span_overlaps(destination, bytes))
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
#endif
  for (transport = et_g3c4_transport_registry; transport != NULL;
       transport = transport->registry_next)
    if (et_g3c4_ranges_overlap(destination, bytes, transport,
                               et_g3c4_transport_record_bytes(transport)))
      return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  for (model = et_g3c4_owner_registry; model != NULL;
       model = model->registry_next)
    if (et_g3c4_ranges_overlap(destination, bytes, model, sizeof(*model)))
      return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_ALIAS);
  overlap = et_i64_tensor_private_storage_overlap_v1(destination, bytes);
  if (overlap != 0)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT,
                        overlap < 0 ? ET_G3C4_CODE_IDENTITY : ET_G3C4_CODE_ALIAS);
  overlap = et_f32_tensor_private_storage_overlap_v1(destination, bytes);
  if (overlap != 0)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT,
                        overlap < 0 ? ET_G3C4_CODE_IDENTITY : ET_G3C4_CODE_ALIAS);
  overlap = et_a2_kv_cache_private_storage_overlap_v1(destination, bytes);
  if (overlap != 0)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT,
                        overlap < 0 ? ET_G3C4_CODE_IDENTITY : ET_G3C4_CODE_ALIAS);
  return 0;
}

int64_t et_g3c4_private_p2g2_terminal_snapshot_v1(
    void *output_candidate, void *destination_header,
    int64_t destination_bytes) {
  et_g3c4_output_internal *output;
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *view = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  int64_t declared, words[8];
  unsigned char encoded[64];
  et_g3c4_error_reset_internal();
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (output->transport.state != ET_G3C4_OUTPUT_TERMINAL ||
      output->parent_ctx != NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (destination_bytes != 72 ||
      !et_g3c4_range_valid(destination_header, 72u) ||
      (uintptr_t)destination_header % _Alignof(int64_t) != 0u)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (et_g3c4_terminal_snapshot_alias(destination_header, 72u) != 0)
    return et_g3c4_error_state.category;
  memcpy(&declared, destination_header, sizeof(declared));
  if (declared != 64)
    return et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_begin_v1(
          output->ids, &borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_view_v1(
          borrow, &view, &error), &error) != 0)
    goto fail;
  if (view == NULL || view->struct_size != sizeof(*view) ||
      view->rank != 1u || view->shape == NULL || view->shape[0] != 2u ||
      view->data == NULL || view->byte_length != 16u ||
      view->dtype == NULL || strcmp(view->dtype, "i64") != 0 ||
      view->device == NULL || strcmp(view->device, "cpu") != 0 ||
      view->layout != ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR ||
      view->offset_bytes != 0u ||
      (uintptr_t)view->data % _Alignof(int64_t) != 0u) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  memcpy(words, view->data, 16u);
  if (words[0] < 0 || words[0] > 255 ||
      (output->length == 1 ? words[1] != 0 :
       (words[1] < 0 || words[1] > 255))) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  words[2] = output->length;
  words[3] = output->cache_length;
  memcpy(words + 4, output->rng, sizeof(output->rng));
  for (size_t word = 0u; word < 8u; word++)
    for (size_t byte = 0u; byte < 8u; byte++)
      encoded[word * 8u + byte] =
          (unsigned char)((uint64_t)words[word] >> (8u * byte));
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
  output = et_g3c4_admit_output(output_candidate, 0);
  if (output == NULL) return et_g3c4_error_state.category;
  if (output->transport.state != ET_G3C4_OUTPUT_TERMINAL ||
      output->parent_ctx != NULL)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_terminal_snapshot_alias(destination_header, 72u) != 0)
    return et_g3c4_error_state.category;
  memcpy(&declared, destination_header, sizeof(declared));
  if (declared != 64)
    return et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  memcpy((unsigned char *)destination_header + 8u, encoded, sizeof(encoded));
  return 0;
fail:
  first = et_g3c4_error_snapshot_internal();
  if (borrow != NULL && et_i64_tensor_borrow_end_v1(&borrow, &error) != 0)
    abort();
  et_g3c4_error_restore_internal(first);
  return first.category;
}
#endif

#ifdef ET_G3C4_P2_G2_TERMINAL_IDS_CLONE_PRIVATE
static et_g3c4_terminal_ids_clone_internal *et_g3c4_terminal_ids_admit(
    const void *candidate, int allow_dead) {
  et_g3c4_transport_header_internal *header;
  for (header = et_g3c4_transport_registry;
       header != NULL && (const void *)header != candidate;
       header = header->registry_next) {}
  if (header == NULL || header->kind != ET_G3C4_TERMINAL_IDS_KIND) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (!et_g3c4_transport_record_valid(header)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  if (!allow_dead && header->state == ET_G3C4_CONTEXT_DEAD) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  return (et_g3c4_terminal_ids_clone_internal *)header;
}

static int64_t et_g3c4_terminal_ids_read(
    et_i64_tensor *tensor, int64_t length, int64_t words[2]) {
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *view = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  size_t stride = 0u;
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_begin_v1(
          tensor, &borrow, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_view_v1(
          borrow, &view, &error), &error) != 0 ||
      et_g3c4_capture_i64(et_i64_tensor_stride_bytes_at_v1(
          tensor, 0u, &stride, &error), &error) != 0)
    goto fail;
  if (view == NULL || view->struct_size != sizeof(*view) ||
      view->rank != 1u || view->shape == NULL ||
      view->shape[0] != (uint64_t)length ||
      view->data == NULL ||
      view->byte_length != (size_t)length * sizeof(int64_t) ||
      view->dtype == NULL || strcmp(view->dtype, "i64") != 0 ||
      view->device == NULL || strcmp(view->device, "cpu") != 0 ||
      view->layout != ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR ||
      view->offset_bytes != 0u || stride != sizeof(int64_t) ||
      (uintptr_t)view->data % _Alignof(int64_t) != 0u) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  memcpy(words, view->data, (size_t)length * sizeof(int64_t));
  for (int64_t index = 0; index < length; index++)
    if (words[index] < 0 || words[index] > 255) {
      (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
      goto fail;
    }
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
  return 0;
fail:
  first = et_g3c4_error_snapshot_internal();
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
  et_g3c4_error_restore_internal(first);
  return first.category;
}

static et_g3c4_output_internal *et_g3c4_terminal_ids_source(
    void *candidate) {
  et_g3c4_output_internal *output = et_g3c4_admit_output(candidate, 0);
  if (output == NULL) return NULL;
  if (output->transport.state != ET_G3C4_OUTPUT_TERMINAL ||
      output->parent_ctx != NULL || output->prompt_length != 2 ||
      output->generated_length != 2 ||
      (output->length != 1 && output->length != 2) ||
      output->cache_length != 2 + output->length ||
      output->numeric_ready != 1u || output->ids_copied != 1u ||
      output->text_ready != 1u || output->rng[0] != 1 ||
      output->rng[1] < 0 || output->ids == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  return output;
}

void *et_g3c4_private_p2g2_terminal_ids_clone_v1(void *source_candidate) {
  et_g3c4_output_internal *source;
  et_g3c4_terminal_ids_clone_internal *clone = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  uint64_t logical_shape[1];
  int64_t words[2] = {0, 0}, again[2] = {0, 0};
  int64_t rng[4], length;
  et_i64_tensor *original_ids;
  et_g3c4_error_reset_internal();
  source = et_g3c4_terminal_ids_source(source_candidate);
  if (source == NULL) return NULL;
  length = source->length;
  original_ids = source->ids;
  memcpy(rng, source->rng, sizeof(rng));
  if (et_g3c4_capture_i64(et_m3_private_i64_unborrowed_v1(
          original_ids, &error), &error) != 0 ||
      et_g3c4_terminal_ids_read(original_ids, 2, words) != 0)
    return NULL;
  if (length == 1 && words[1] != 0) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
#ifdef ET_G3C4_CONTEXT_TESTING
  if (et_g3c4_context_successful_allocations >=
      et_g3c4_context_allocation_limit) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
#endif
  clone = (et_g3c4_terminal_ids_clone_internal *)calloc(1u, sizeof(*clone));
  if (clone == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
#ifdef ET_G3C4_CONTEXT_TESTING
  et_g3c4_context_successful_allocations++;
#endif
  logical_shape[0] = (uint64_t)length;
  if (et_g3c4_capture_i64(et_i64_tensor_create_v1(
          1u, logical_shape, &clone->ids, &error), &error) != 0 ||
      et_g3c4_capture_i64(et_i64_tensor_copy_from_v1(
          clone->ids, words, (size_t)length, &error), &error) != 0)
    goto fail;
  source = et_g3c4_terminal_ids_source(source_candidate);
  if (source == NULL || source->ids != original_ids ||
      source->length != length || memcmp(source->rng, rng, sizeof(rng)) != 0) {
    if (source != NULL)
      (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    goto fail;
  }
  if (et_g3c4_terminal_ids_read(original_ids, 2, again) != 0)
    goto fail;
  if (memcmp(words, again, sizeof(words)) != 0) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    goto fail;
  }
  if (et_g3c4_terminal_ids_read(clone->ids, length, again) != 0)
    goto fail;
  if (memcmp(words, again, (size_t)length * sizeof(int64_t)) != 0) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  source = et_g3c4_terminal_ids_source(source_candidate);
  if (source == NULL || source->ids != original_ids ||
      source->length != length || memcmp(source->rng, rng, sizeof(rng)) != 0) {
    if (source != NULL)
      (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    goto fail;
  }
  clone->logical_length = length;
  clone->transport.magic = ET_G3C4_TERMINAL_IDS_MAGIC;
  clone->transport.kind = ET_G3C4_TERMINAL_IDS_KIND;
  clone->transport.state = ET_G3C4_CONTEXT_LIVE;
  clone->transport.registry_next = et_g3c4_transport_registry;
  et_g3c4_transport_registry = &clone->transport;
  return clone;
fail:
  first = et_g3c4_error_snapshot_internal();
  if (clone->ids != NULL && et_i64_tensor_destroy_v1(&clone->ids, &error) != 0)
    abort();
  free(clone);
  et_g3c4_error_restore_internal(first);
  return NULL;
}

int64_t et_g3c4_private_p2g2_terminal_ids_clone_copy_v1(
    void *clone_candidate, int64_t expected_length,
    void *destination_header, int64_t destination_bytes) {
  et_g3c4_terminal_ids_clone_internal *clone;
  et_i64_tensor *original_ids;
  int64_t declared, words[2] = {0, 0}, again[2] = {0, 0};
  unsigned char encoded[16];
  size_t extent;
  et_g3c4_error_reset_internal();
  clone = et_g3c4_terminal_ids_admit(clone_candidate, 0);
  if (clone == NULL) return et_g3c4_error_state.category;
  if (expected_length != clone->logical_length ||
      (expected_length != 1 && expected_length != 2))
    return et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  extent = 8u + 8u * (size_t)expected_length;
  if (destination_bytes != (int64_t)extent ||
      !et_g3c4_range_valid(destination_header, extent) ||
      (uintptr_t)destination_header % _Alignof(int64_t) != 0u)
    return et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
  if (et_g3c4_terminal_snapshot_alias(destination_header, extent) != 0)
    return et_g3c4_error_state.category;
  memcpy(&declared, destination_header, sizeof(declared));
  if (declared != 8 * expected_length)
    return et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  original_ids = clone->ids;
  if (et_g3c4_terminal_ids_read(original_ids, expected_length, words) != 0)
    return et_g3c4_error_state.category;
  for (int64_t index = 0; index < expected_length; index++)
    for (size_t byte = 0u; byte < 8u; byte++)
      encoded[(size_t)index * 8u + byte] =
          (unsigned char)((uint64_t)words[index] >> (8u * byte));
  clone = et_g3c4_terminal_ids_admit(clone_candidate, 0);
  if (clone == NULL) return et_g3c4_error_state.category;
  if (clone->ids != original_ids || clone->logical_length != expected_length)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_terminal_ids_read(original_ids, expected_length, again) != 0)
    return et_g3c4_error_state.category;
  if (memcmp(words, again, (size_t)expected_length * sizeof(int64_t)) != 0)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  clone = et_g3c4_terminal_ids_admit(clone_candidate, 0);
  if (clone == NULL) return et_g3c4_error_state.category;
  if (clone->ids != original_ids || clone->logical_length != expected_length)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_terminal_snapshot_alias(destination_header, extent) != 0)
    return et_g3c4_error_state.category;
  memcpy(&declared, destination_header, sizeof(declared));
  if (declared != 8 * expected_length)
    return et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
  memcpy((unsigned char *)destination_header + 8u, encoded, extent - 8u);
  return 0;
}

int64_t et_g3c4_private_p2g2_terminal_ids_clone_release_v1(
    void *clone_candidate) {
  et_g3c4_terminal_ids_clone_internal *clone;
  et_i64_tensor_error error;
  int64_t words[2] = {0, 0};
  et_i64_tensor *original_ids;
  int64_t length;
  et_g3c4_error_reset_internal();
  clone = et_g3c4_terminal_ids_admit(clone_candidate, 1);
  if (clone == NULL) return et_g3c4_error_state.category;
  if (clone->transport.state == ET_G3C4_CONTEXT_DEAD) return 0;
  original_ids = clone->ids;
  length = clone->logical_length;
  if (et_g3c4_capture_i64(et_m3_private_i64_unborrowed_v1(
          original_ids, &error), &error) != 0 ||
      et_g3c4_terminal_ids_read(
          original_ids, length, words) != 0)
    return et_g3c4_error_state.category;
  clone = et_g3c4_terminal_ids_admit(clone_candidate, 0);
  if (clone == NULL) return et_g3c4_error_state.category;
  if (clone->ids != original_ids || clone->logical_length != length)
    return et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
  if (et_g3c4_capture_i64(et_m3_private_i64_unborrowed_v1(
          original_ids, &error), &error) != 0)
    return et_g3c4_error_state.category;
  if (et_i64_tensor_destroy_v1(&clone->ids, &error) != 0) abort();
  clone->logical_length = 0;
  clone->transport.state = ET_G3C4_CONTEXT_DEAD;
  return 0;
}
#endif

#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_PRIVATE
/* Detached C4 result controls share the one transport registry. */
static et_g3c4_result_tensor_internal *et_g3c4_admit_result(
    const void *candidate, int allow_dead) {
  et_g3c4_transport_header_internal *header;
  for (header = et_g3c4_transport_registry;
       header != NULL && (const void *)header != candidate;
       header = header->registry_next) {}
  if (header == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (!et_g3c4_transport_record_valid(header)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  if (header->kind < ET_G3C4_IDS_KIND ||
      header->kind > ET_G3C4_CACHE_LENGTHS_KIND) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_IDENTITY);
    return NULL;
  }
  if (!allow_dead && header->state == ET_G3C4_CONTEXT_DEAD) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  return (et_g3c4_result_tensor_internal *)header;
}

void *et_g3c4_private_result_tensor_create_v1(
    int64_t kind, int64_t value) {
  et_g3c4_result_tensor_internal *result;
  et_i64_tensor_error error;
  const uint64_t shape[1] = {1u};
  et_g3c4_error_state_internal first;
  et_g3c4_error_reset_internal();
  if (!((kind == ET_G3C4_IDS_KIND && value >= 0 && value <= 255) ||
        (kind == ET_G3C4_LENGTHS_KIND && value == 1) ||
        (kind == ET_G3C4_CACHE_LENGTHS_KIND && value == 3))) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return NULL;
  }
  result = et_g3c4_result_allocate();
  if (result == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  if (et_g3c4_capture_i64(et_i64_tensor_create_v1(
          1u, shape, &result->tensor, &error), &error) != 0 ||
      et_g3c4_capture_i64(et_i64_tensor_copy_from_v1(
          result->tensor, &value, 1u, &error), &error) != 0) {
    first = et_g3c4_error_snapshot_internal();
    if (result->tensor != NULL &&
        et_i64_tensor_destroy_v1(&result->tensor, &error) != 0)
      abort();
    free(result);
    et_g3c4_error_restore_internal(first);
    return NULL;
  }
  result->transport.magic = ET_G3C4_RESULT_MAGIC;
  result->transport.kind = (uint32_t)kind;
  result->transport.state = ET_G3C4_CONTEXT_LIVE;
  result->value = value;
  result->transport.registry_next = et_g3c4_transport_registry;
  et_g3c4_transport_registry = &result->transport;
  return result;
}

int64_t et_g3c4_private_result_tensor_release_v1(void *candidate) {
  et_g3c4_result_tensor_internal *result;
  et_i64_tensor_error error;
  et_g3c4_error_reset_internal();
  result = et_g3c4_admit_result(candidate, 1);
  if (result == NULL) return et_g3c4_error_state.category;
  if (result->transport.state == ET_G3C4_CONTEXT_DEAD) return 0;
  if (et_g3c4_capture_i64(
          et_i64_tensor_destroy_v1(&result->tensor, &error), &error) != 0)
    return et_g3c4_error_state.category;
  result->value = 0;
  result->transport.state = ET_G3C4_CONTEXT_DEAD;
  return 0;
}

void *et_g3c4_private_result_rng_create_v1(
    int64_t w0, int64_t w1, int64_t w2, int64_t w3) {
  et_g3c4_rng_internal *rng;
  et_g3c4_error_reset_internal();
  if (w0 != 1 || w1 < 0) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return NULL;
  }
  rng = et_g3c4_rng_allocate();
  if (rng == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  rng->transport.magic = ET_G3C4_RNG_MAGIC;
  rng->transport.kind = ET_G3C4_RNG_KIND;
  rng->transport.state = ET_G3C4_CONTEXT_LIVE;
  rng->words[0] = w0;
  rng->words[1] = w1;
  rng->words[2] = w2;
  rng->words[3] = w3;
  et_g3c4_enroll_rng(rng);
  return rng;
}

int64_t et_g3c4_private_output_device_state_v1(void *candidate) {
  et_g3c4_output_internal *output;
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *view = NULL;
  et_i64_tensor_error error;
  et_g3c4_error_state_internal first;
  int32_t status;
  et_g3c4_error_reset_internal();
  output = et_g3c4_admit_output(candidate, 0);
  if (output == NULL) return -1;
  if (output->transport.state != ET_G3C4_OUTPUT_PUBLISHED ||
      output->parent_ctx != NULL || output->ids == NULL ||
      output->prompt_length != 2 || output->generated_length != 1 ||
      output->length != 1 || output->cache_length != 3 ||
      output->numeric_ready != 1u || output->ids_copied != 1u ||
      output->text_ready != 1u) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return -1;
  }
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_begin_v1(
          output->ids, &borrow, &error), &error) != 0)
    return -1;
  if (et_g3c4_capture_i64(et_i64_tensor_borrow_view_v1(
          borrow, &view, &error), &error) != 0)
    goto fail;
#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_TESTING
  const char *saved_device = view->device;
  if (et_g3c4_result_inject_device)
    ((et_kernel_tensor_view_v1 *)view)->device = "injected-non-cpu";
#endif
  status = et_i64_tensor_private_t1_pair_validate_v1(
      output->ids, borrow, view, 1);
#ifdef ET_G3C4_P2_G1_PUBLIC_RESULT_TESTING
  ((et_kernel_tensor_view_v1 *)view)->device = saved_device;
#endif
  if (status == ET_I64_T1_PAIR_DEVICE) {
    if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
    return 1;
  }
  if (status != ET_I64_T1_PAIR_OK) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_i64_tensor_borrow_end_v1(&borrow, &error) != 0) abort();
  return 0;
fail:
  first = et_g3c4_error_snapshot_internal();
  if (borrow != NULL && et_i64_tensor_borrow_end_v1(&borrow, &error) != 0)
    abort();
  et_g3c4_error_restore_internal(first);
  return -1;
}
#endif

#ifdef ET_G3C4_GENERATOR_PRIVATE
#ifdef ET_G3C4_P2_G2_MANUAL_STEP_PRIVATE
static void et_g3c4_p2g2_logits_cleanup_unpublished(
    et_g3c4_logits_internal *logits) {
  if (logits == NULL) return;
  if (logits->tensor != NULL) {
    et_f32_tensor_error error;
    if (et_f32_tensor_destroy_v1(&logits->tensor, &error) != 0) abort();
  }
  free(logits);
}

static et_g3c4_logits_internal *et_g3c4_p2g2_logits_prepare_unpublished(void) {
  static const uint64_t shape[2] = {1u, 256u};
  et_g3c4_logits_internal *logits;
  et_f32_tensor_error error;
  logits = et_g3c4_logits_allocate();
  if (logits == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  if (et_g3c4_capture_f32(
          et_f32_tensor_create_v1(2u, shape, &logits->tensor, &error),
          &error) != 0) {
    et_g3c4_error_state_internal first =
        et_g3c4_error_snapshot_internal();
    et_g3c4_p2g2_logits_cleanup_unpublished(logits);
    et_g3c4_error_restore_internal(first);
    return NULL;
  }
  return logits;
}

static int et_g3c4_p2g2_logits_all_finite(const uint32_t bits[256]) {
  size_t index;
  for (index = 0u; index < 256u; index++) {
    if ((bits[index] & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000))
      return 0;
  }
  return 1;
}

static int et_g3c4_p2g2_read_committed_cache_length(
    et_g3c4_context_internal *context, int64_t *length_output) {
  et_a2_kv_cache_read_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *borrowed_keys = NULL;
  const et_kernel_tensor_view_v1 *borrowed_values = NULL;
  const et_kernel_tensor_view_v1 *committed_lengths = NULL;
  const et_kernel_tensor_view_v1 *committed_keep = NULL;
  et_kernel_error error;
  et_g3c4_error_state_internal first;
  int64_t committed_length;

  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_read_borrow_begin_v1(
              context->cache, &borrow, &error), &error) != 0)
    return -1;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_read_borrow_layer_v1(
              borrow, 0u, &borrowed_keys, &borrowed_values,
              &committed_lengths, &committed_keep, &error),
          &error) != 0) {
    first = et_g3c4_error_snapshot_internal();
    if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
    et_g3c4_error_restore_internal(first);
    return -1;
  }
  if (borrowed_keys == NULL || borrowed_values == NULL ||
      committed_lengths == NULL || committed_keep == NULL ||
      committed_lengths->data == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    first = et_g3c4_error_snapshot_internal();
    if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
    et_g3c4_error_restore_internal(first);
    return -1;
  }
  committed_length = *(const int64_t *)committed_lengths->data;
  if (et_a2_kv_cache_read_borrow_end_v1(&borrow, &error) != 0) abort();
  if (committed_length < 0 || committed_length > 4) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return -1;
  }
  *length_output = committed_length;
  return 0;
}

void *et_g3c4_private_p2g2_token_input_create_v1(int64_t token) {
  static const uint64_t shape[2] = {1u, 1u};
  et_g3c4_input_internal *input;
  et_i64_tensor_error error;
  et_g3c4_error_reset_internal();
  if (token < 0 || token > 255) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return NULL;
  }
  input = et_g3c4_input_allocate();
  if (input == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_ALLOCATION);
    return NULL;
  }
  if (et_g3c4_capture_i64(
          et_i64_tensor_create_v1(2u, shape, &input->tensor, &error),
          &error) != 0) {
    et_g3c4_error_state_internal first =
        et_g3c4_error_snapshot_internal();
    et_g3c4_input_cleanup_unpublished(input);
    et_g3c4_error_restore_internal(first);
    return NULL;
  }
  if (et_g3c4_capture_i64(
          et_i64_tensor_copy_from_v1(input->tensor, &token, 1u, &error),
          &error) != 0) {
    et_g3c4_error_state_internal first =
        et_g3c4_error_snapshot_internal();
    et_g3c4_input_cleanup_unpublished(input);
    et_g3c4_error_restore_internal(first);
    return NULL;
  }
  input->transport.magic = ET_G3C4_INPUT_MAGIC;
  input->transport.kind = ET_G3C4_INPUT_KIND;
  input->transport.state = ET_G3C4_CONTEXT_LIVE;
  input->length = 1;
  et_g3c4_enroll_input(input);
  return input;
}

void *et_g3c4_private_p2g2_manual_prefill_v1(
    void *context_candidate, void *input_candidate) {
  et_g3c4_context_internal *context;
  et_g3c4_input_internal *input;
  et_g3c4_logits_internal *logits = NULL;
  et_i64_tensor_borrow *borrow = NULL;
  const et_kernel_tensor_view_v1 *view = NULL;
  et_i64_tensor_error i64_error;
  et_f32_tensor_error f32_error;
  et_g3c4_error_state_internal first;
  float last_logits[256];
  uint32_t bits[256];
  int64_t status;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return NULL;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return NULL;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return NULL;
#endif
  if (context->call_kind != 0 || context->budget != 0 ||
      !et_g3c4_token_frame_idle(context)
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
      || context->p2g2_prefix_committed != 0u
#endif
      ) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  input = et_g3c4_admit_input(input_candidate, 0);
  if (input == NULL) return NULL;
  if (input->tensor == NULL || (input->length != 1 && input->length != 2)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  logits = et_g3c4_p2g2_logits_prepare_unpublished();
  if (logits == NULL) return NULL;
  if (et_g3c4_prompt_prefill_borrow(input, &borrow, &view) != 0)
    goto fail;
#define ET_G3C4_MANUAL_PREFILL_CAT_INNER(a, b) a##b
#define ET_G3C4_MANUAL_PREFILL_CAT(a, b) ET_G3C4_MANUAL_PREFILL_CAT_INNER(a, b)
  if (input->length == 1)
    status = ET_G3C4_MANUAL_PREFILL_CAT(et_g3c4_private_pre, fill1_v1)(
        context, *(const int64_t *)view->data, last_logits);
  else
    status = ET_G3C4_MANUAL_PREFILL_CAT(et_g3c4_private_pre, fill2_v1)(
        context, (const int64_t *)view->data, last_logits);
#undef ET_G3C4_MANUAL_PREFILL_CAT
#undef ET_G3C4_MANUAL_PREFILL_CAT_INNER
  if (status != 0) goto fail;
  if (et_i64_tensor_borrow_end_v1(&borrow, &i64_error) != 0) abort();
  memcpy(bits, last_logits, sizeof(bits));
  if (!et_g3c4_p2g2_logits_all_finite(bits)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_g3c4_capture_f32(
          et_f32_tensor_copy_bits_from_v1(
              logits->tensor, bits, 256u, &f32_error),
          &f32_error) != 0)
    goto fail;
  logits->transport.magic = ET_G3C4_LOGITS_MAGIC;
  logits->transport.kind = ET_G3C4_LOGITS_KIND;
  logits->transport.state = ET_G3C4_CONTEXT_LIVE;
  logits->parent_ctx = NULL;
  et_g3c4_enroll_logits(logits);
  return logits;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (borrow != NULL &&
      et_i64_tensor_borrow_end_v1(&borrow, &i64_error) != 0)
    abort();
  et_g3c4_p2g2_logits_cleanup_unpublished(logits);
  et_g3c4_error_restore_internal(first);
  return NULL;
}

void *et_g3c4_private_p2g2_manual_decode_step_v1(
    void *context_candidate, void *input_candidate) {
  static const uint64_t ids_shape[2] = {1u, 1u};
  static const uint64_t token_embedding_row[4] = {1u, 1u, 256u, 4u};
  static const uint64_t position_embedding_row[4] = {1u, 1u, 4u, 4u};
  static const uint64_t d4_shape[3] = {1u, 1u, 4u};
  static const uint64_t d8_shape[3] = {1u, 1u, 8u};
  static const uint64_t heads_shape[4] = {1u, 2u, 1u, 2u};
  static const uint64_t head_layout_row[4] = {1u, 1u, 2u, 2u};
  static const uint64_t linear_d4_d4[4] = {1u, 1u, 4u, 4u};
  static const uint64_t linear_d4_d8[4] = {1u, 1u, 4u, 8u};
  static const uint64_t linear_d8_d4[4] = {1u, 1u, 8u, 4u};
  static const uint64_t linear_d4_v256[4] = {1u, 1u, 4u, 256u};
  static const uint64_t attention_row[6] = {1u, 2u, 2u, 1u, 4u, 2u};
  static const uint64_t attention_query_shape[2] = {1u, 1u};
  static const uint64_t attention_key_shape[2] = {1u, 4u};
  static const uint64_t attention_mask_shape[3] = {1u, 1u, 4u};
  static const uint64_t append_shape[1] = {1u};
  et_g3c4_context_internal *context;
  et_g3c4_input_internal *input;
  et_g3c4_logits_internal *logits = NULL;
  et_i64_tensor_borrow *input_borrow = NULL;
  const et_kernel_tensor_view_v1 *input_view = NULL;
  et_g3c4_token_forward_scratch scratch;
  et_kernel_runtime *g3n_runtime = NULL;
  et_kernel_runtime *n2_runtime = NULL;
  et_a2_kv_cache_transaction *transaction = NULL;
  et_a2_kv_cache_transaction_view *transaction_view = NULL;
  const et_kernel_tensor_view_v1 *cached_keys = NULL;
  const et_kernel_tensor_view_v1 *cached_values = NULL;
  const et_kernel_tensor_view_v1 *effective_lengths = NULL;
  const et_kernel_tensor_view_v1 *key_keep = NULL;
  et_kernel_tensor_view_v1 inputs[6];
  et_kernel_tensor_view_v1 output;
  et_kernel_tensor_view_v1 append_counts;
  et_kernel_tensor_view_v1 staged_keys;
  et_kernel_tensor_view_v1 staged_values;
  et_kernel_error error;
  et_i64_tensor_error i64_error;
  et_f32_tensor_error f32_error;
  et_g3c4_error_state_internal first;
  int64_t token_id = 0;
  int64_t query_position = 0;
  int64_t append_count = 1;
  int64_t key_positions[4] = {0, 1, 2, 3};
  uint8_t causal_keep[4];
  uint32_t epsilon_bits = UINT32_C(0x3727c5ac);
  uint32_t bits[256];
  float epsilon;
  size_t key;

  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_active_call(context_candidate);
  if (context == NULL) return NULL;
#ifdef ET_G3C4_P2_G2_CALL_A2_STAGED_PRIVATE
  if (et_g3c4_p2g2_a2_staged_transition_preflight(context) != 0)
    return NULL;
#endif
#ifdef ET_G3C4_P2_G2_CALL_A2_READ_PRIVATE
  if (et_g3c4_p2g2_a2_read_transition_preflight(context) != 0)
    return NULL;
#endif
  if (context->call_kind != 1 || context->budget != 0 ||
      !et_g3c4_token_frame_idle(context)
#ifdef ET_G3C4_P2_G2_PREFIX_COMMIT_PRIVATE
      || context->p2g2_prefix_committed != 0u
#endif
      ) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }
  input = et_g3c4_admit_input(input_candidate, 0);
  if (input == NULL) return NULL;
  if (input->tensor == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    return NULL;
  }
  if (input->length != 1) {
    (void)et_g3c4_fail(ET_G3C4_SHAPE_MISMATCH, ET_G3C4_CODE_SHAPE);
    return NULL;
  }
  if (et_g3c4_cache_idle_preflight(context) != 0) return NULL;
  if (!et_g3c4_prefill_binding_matches_pins(context)) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);
    return NULL;
  }
  if (et_g3c4_p2g2_read_committed_cache_length(context, &query_position) != 0)
    return NULL;
  if (query_position < 1 || query_position > 3) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return NULL;
  }

  logits = et_g3c4_p2g2_logits_prepare_unpublished();
  if (logits == NULL) return NULL;

  if (et_g3c4_prompt_prefill_borrow(input, &input_borrow, &input_view) != 0)
    goto fail;
  token_id = *(const int64_t *)input_view->data;
  if (et_i64_tensor_borrow_end_v1(&input_borrow, &i64_error) != 0) abort();

  memset(&scratch, 0, sizeof(scratch));
  memcpy(&epsilon, &epsilon_bits, sizeof(epsilon));
  if (et_g3c4_token_runtime_discover(
          et_g3n_kernel_provider_v1(), &g3n_runtime) != 0)
    goto fail;
  if (et_g3c4_token_runtime_discover(
          et_n2_kernel_provider_v1(), &n2_runtime) != 0)
    goto fail;

  append_counts = et_g3c4_view(
      &append_count, sizeof(append_count), "i64", 1u, append_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_begin_v1(
              context->cache, 1u, &append_counts, &transaction, &error),
          &error) != 0)
    goto fail;

  inputs[0] = et_g3c4_view(
      &token_id, sizeof(token_id), "i64", 2u, ids_shape);
  inputs[1] = context->pins.views[10];
  output = et_g3c4_view(
      scratch.et, sizeof(scratch.et), "f32", 3u, d4_shape);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.embedding-forward", "g3n.embedding.forward",
          4u, token_embedding_row, inputs, 2u, output) != 0)
    goto fail;
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.embedding-forward",
          "g3c4.embedding.forward", 4u, position_embedding_row,
          (et_kernel_tensor_view_v1[2]){
            et_g3c4_view(&query_position, sizeof(query_position),
                          "i64", 2u, ids_shape),
            context->pins.views[13]}, 2u,
          et_g3c4_view(scratch.ep, sizeof(scratch.ep),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.residual-forward", "g3n.residual.forward",
          3u, d4_shape,
          (et_kernel_tensor_view_v1[2]){
            et_g3c4_view(scratch.et, sizeof(scratch.et),
                          "f32", 3u, d4_shape),
            et_g3c4_view(scratch.ep, sizeof(scratch.ep),
                          "f32", 3u, d4_shape)}, 2u,
          et_g3c4_view(scratch.x, sizeof(scratch.x),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(
      scratch.x, sizeof(scratch.x), "f32", 3u, d4_shape);
  inputs[1] = context->pins.views[7];
  inputs[2] = context->pins.views[6];
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.layer-norm-forward",
          "g3n.layer-norm.forward", 3u, d4_shape, inputs, 4u,
          et_g3c4_view(scratch.n1, sizeof(scratch.n1),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;

#define ET_G3C4_P2G2_STEP_LINEAR(weight_index, source, target, row) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", 3u, \
      sizeof(source) == sizeof(scratch.fu) ? d8_shape : d4_shape); \
  inputs[1] = context->pins.views[(weight_index)]; \
  output = et_g3c4_view( \
      (target), sizeof(target), "f32", 3u, \
      sizeof(target) == sizeof(scratch.fu) ? d8_shape : \
      (sizeof(target) == sizeof(scratch.z) ? \
          (const uint64_t[3]){1u, 1u, 256u} : d4_shape)); \
  if (et_g3c4_token_dispatch( \
          g3n_runtime, "g3n.linear-forward", \
          "g3n.linear.forward-no-bias", 4u, (row), \
          inputs, 2u, output) != 0) \
    goto fail; \
} while (0)

#define ET_G3C4_P2G2_STEP_LAYOUT(operation, source, source_rank, source_shape, \
                                 target, target_rank, target_shape) do { \
  inputs[0] = et_g3c4_view( \
      (source), sizeof(source), "f32", (source_rank), (source_shape)); \
  output = et_g3c4_view( \
      (target), sizeof(target), "f32", (target_rank), (target_shape)); \
  if (et_g3c4_token_dispatch( \
          g3n_runtime, "g3n.head-layout-forward", (operation), \
          4u, head_layout_row, inputs, 1u, output) != 0) \
    goto fail; \
} while (0)

  ET_G3C4_P2G2_STEP_LINEAR(2u, scratch.n1, scratch.qt, linear_d4_d4);
  ET_G3C4_P2G2_STEP_LINEAR(0u, scratch.n1, scratch.kt, linear_d4_d4);
  ET_G3C4_P2G2_STEP_LINEAR(3u, scratch.n1, scratch.vt, linear_d4_d4);
  ET_G3C4_P2G2_STEP_LAYOUT(
      "g3n.heads.split.forward", scratch.qt, 3u, d4_shape,
      scratch.qh, 4u, heads_shape);
  ET_G3C4_P2G2_STEP_LAYOUT(
      "g3n.heads.split.forward", scratch.kt, 3u, d4_shape,
      scratch.kh, 4u, heads_shape);
  ET_G3C4_P2G2_STEP_LAYOUT(
      "g3n.heads.split.forward", scratch.vt, 3u, d4_shape,
      scratch.vh, 4u, heads_shape);

  staged_keys = et_g3c4_view(
      scratch.kh, sizeof(scratch.kh), "f32", 4u, heads_shape);
  staged_values = et_g3c4_view(
      scratch.vh, sizeof(scratch.vh), "f32", 4u, heads_shape);
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_stage_layer_v1(
              transaction, 0u, &staged_keys, &staged_values, &error),
          &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_begin_v1(
              transaction, 0u, &transaction_view, &error), &error) != 0)
    goto fail;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_view_tensors_v1(
              transaction_view, &cached_keys, &cached_values,
              &effective_lengths, &key_keep, &error), &error) != 0)
    goto fail;
  if (cached_keys == NULL || cached_values == NULL ||
      effective_lengths == NULL || key_keep == NULL ||
      effective_lengths->data == NULL || key_keep->data == NULL ||
      *(const int64_t *)effective_lengths->data < 1 ||
      *(const int64_t *)effective_lengths->data > 4 ||
      *(const int64_t *)effective_lengths->data != query_position + 1) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  for (key = 0u; key < 4u; key++)
    causal_keep[key] =
        ((const uint8_t *)key_keep->data)[key] != 0u &&
        key_positions[key] <= query_position ? 1u : 0u;
  inputs[0] = et_g3c4_view(
      scratch.qh, sizeof(scratch.qh), "f32", 4u, heads_shape);
  inputs[1] = *cached_keys;
  inputs[2] = *cached_values;
  inputs[3] = et_g3c4_view(
      &query_position, sizeof(query_position), "i64", 2u,
      attention_query_shape);
  inputs[4] = et_g3c4_view(
      key_positions, sizeof(key_positions), "i64", 2u,
      attention_key_shape);
  inputs[5] = et_g3c4_view(
      causal_keep, sizeof(causal_keep), "bool", 3u,
      attention_mask_shape);
  if (et_g3c4_token_dispatch(
          et_g3c4_forward_runtime, "g3c4.causal-attention",
          "g3c4.causal-attention.forward", 6u, attention_row,
          inputs, 6u,
          et_g3c4_view(scratch.ah, sizeof(scratch.ah),
                       "f32", 4u, heads_shape)) != 0)
    goto fail;
  if (et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();

  ET_G3C4_P2G2_STEP_LAYOUT(
      "g3n.heads.merge.forward", scratch.ah, 4u, heads_shape,
      scratch.at, 3u, d4_shape);
  ET_G3C4_P2G2_STEP_LINEAR(1u, scratch.at, scratch.ao, linear_d4_d4);
  inputs[0] = et_g3c4_view(
      scratch.x, sizeof(scratch.x), "f32", 3u, d4_shape);
  inputs[1] = et_g3c4_view(
      scratch.ao, sizeof(scratch.ao), "f32", 3u, d4_shape);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.residual-forward", "g3n.residual.forward",
          3u, d4_shape, inputs, 2u,
          et_g3c4_view(scratch.r, sizeof(scratch.r),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(
      scratch.r, sizeof(scratch.r), "f32", 3u, d4_shape);
  inputs[1] = context->pins.views[9];
  inputs[2] = context->pins.views[8];
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.layer-norm-forward",
          "g3n.layer-norm.forward", 3u, d4_shape, inputs, 4u,
          et_g3c4_view(scratch.n2, sizeof(scratch.n2),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  ET_G3C4_P2G2_STEP_LINEAR(5u, scratch.n2, scratch.fu, linear_d4_d8);
  inputs[0] = et_g3c4_view(
      scratch.fu, sizeof(scratch.fu), "f32", 3u, d8_shape);
  if (et_g3c4_token_dispatch(
          n2_runtime, "kernel.activation", "gelu.forward",
          3u, d8_shape, inputs, 1u,
          et_g3c4_view(scratch.fg, sizeof(scratch.fg),
                       "f32", 3u, d8_shape)) != 0)
    goto fail;
  ET_G3C4_P2G2_STEP_LINEAR(4u, scratch.fg, scratch.fd, linear_d8_d4);
  inputs[0] = et_g3c4_view(
      scratch.r, sizeof(scratch.r), "f32", 3u, d4_shape);
  inputs[1] = et_g3c4_view(
      scratch.fd, sizeof(scratch.fd), "f32", 3u, d4_shape);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.residual-forward", "g3n.residual.forward",
          3u, d4_shape, inputs, 2u,
          et_g3c4_view(scratch.y, sizeof(scratch.y),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  inputs[0] = et_g3c4_view(
      scratch.y, sizeof(scratch.y), "f32", 3u, d4_shape);
  inputs[1] = context->pins.views[12];
  inputs[2] = context->pins.views[11];
  inputs[3] = et_g3c4_view(&epsilon, sizeof(epsilon), "f32", 0u, NULL);
  if (et_g3c4_token_dispatch(
          g3n_runtime, "g3n.layer-norm-forward",
          "g3n.layer-norm.forward", 3u, d4_shape, inputs, 4u,
          et_g3c4_view(scratch.nf, sizeof(scratch.nf),
                       "f32", 3u, d4_shape)) != 0)
    goto fail;
  ET_G3C4_P2G2_STEP_LINEAR(10u, scratch.nf, scratch.z, linear_d4_v256);

#undef ET_G3C4_P2G2_STEP_LAYOUT
#undef ET_G3C4_P2G2_STEP_LINEAR

  if (et_g3c4_capture_f32(
          et_g3c4_model_pins_check_internal(&context->pins, &f32_error),
          &f32_error) != 0)
    goto fail;
  if (!et_g3c4_prefill_binding_matches_pins(context)) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_STALE_BINDING);
    goto fail;
  }
  memcpy(bits, scratch.z, sizeof(bits));
  if (!et_g3c4_p2g2_logits_all_finite(bits)) {
    (void)et_g3c4_fail(ET_G3C4_INTERNAL, ET_G3C4_CODE_INVARIANT);
    goto fail;
  }
  if (et_g3c4_capture_f32(
          et_f32_tensor_copy_bits_from_v1(
              logits->tensor, bits, 256u, &f32_error),
          &f32_error) != 0)
    goto fail;
  et_kernel_runtime_destroy(n2_runtime);
  n2_runtime = NULL;
  et_kernel_runtime_destroy(g3n_runtime);
  g3n_runtime = NULL;
  if (et_g3c4_capture_kernel(
          et_a2_kv_cache_transaction_commit_v1(&transaction, &error),
          &error) != 0)
    goto fail;
  logits->transport.magic = ET_G3C4_LOGITS_MAGIC;
  logits->transport.kind = ET_G3C4_LOGITS_KIND;
  logits->transport.state = ET_G3C4_CONTEXT_LIVE;
  logits->parent_ctx = NULL;
  et_g3c4_enroll_logits(logits);
  return logits;

fail:
  first = et_g3c4_error_snapshot_internal();
  if (transaction_view != NULL &&
      et_a2_kv_cache_transaction_view_end_v1(
          &transaction_view, &error) != 0)
    abort();
  if (transaction != NULL &&
      et_a2_kv_cache_transaction_abort_v1(&transaction, &error) != 0)
    abort();
  if (input_borrow != NULL &&
      et_i64_tensor_borrow_end_v1(&input_borrow, &i64_error) != 0)
    abort();
  if (n2_runtime != NULL) et_kernel_runtime_destroy(n2_runtime);
  if (g3n_runtime != NULL) et_kernel_runtime_destroy(g3n_runtime);
  et_g3c4_p2g2_logits_cleanup_unpublished(logits);
  et_g3c4_error_restore_internal(first);
  return NULL;
}

int64_t et_g3c4_private_p2g2_logits_word_v1(
    void *logits_candidate, int64_t index) {
  et_g3c4_logits_internal *logits;
  et_f32_tensor_error error;
  uint32_t words[256];
  et_g3c4_error_reset_internal();
  logits = et_g3c4_admit_logits(logits_candidate, 0);
  if (logits == NULL) return -1;
  if (logits->transport.state != ET_G3C4_CONTEXT_LIVE ||
      logits->parent_ctx != NULL || logits->tensor == NULL) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_STATE, ET_G3C4_CODE_LIFECYCLE);
    return -1;
  }
  if (index < 0 || index >= 256) {
    (void)et_g3c4_fail(ET_G3C4_INVALID_ARGUMENT, ET_G3C4_CODE_SELECTOR);
    return -1;
  }
  if (et_g3c4_capture_f32(
          et_f32_tensor_copy_bits_to_v1(
              logits->tensor, words, 256u, &error),
          &error) != 0)
    return -1;
  return (int64_t)words[(size_t)index];
}

int64_t et_g3c4_private_p2g2_generator_cache_length_v1(
    void *context_candidate) {
  et_g3c4_context_internal *context;
  int64_t committed_length = 0;
  et_g3c4_error_reset_internal();
  context = et_g3c4_admit_idle_call(context_candidate);
  if (context == NULL) return -1;
  if (et_g3c4_p2g2_read_committed_cache_length(
          context, &committed_length) != 0)
    return -1;
  return committed_length;
}
#endif
#endif
