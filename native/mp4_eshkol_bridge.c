#include "eshkol_transformer/mp4_eshkol_bridge.h"

#include "eshkol_transformer/kernel_abi.h"
#include "eshkol_transformer/mp4_loss_scaler_record.h"
#include "eshkol_transformer/mp4_mixed_precision_abi.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

enum {
  MP4_ESHKOL_MAX_SLOTS = 256u,
  MP4_ESHKOL_MAX_BUF_LEN = 1048576u,
  MP4_ESHKOL_KIND_SCALER = 0x41u,
  MP4_ESHKOL_KIND_BUFFER = 0x42u,
  MP4_ESHKOL_KIND_RECORD = 0x43u
};

#define F32_ABS_MASK UINT32_C(0x7fffffff)
#define F32_INF_BITS UINT32_C(0x7f800000)

typedef struct mp4_scaler_slot {
  uint8_t in_use;
  uint32_t generation;
  et_mp4_loss_scaler_v1 scaler;
  int64_t total_steps;
  int64_t skipped_steps;
  int64_t last_grad_status;
} mp4_scaler_slot;

typedef struct mp4_buffer_slot {
  uint8_t in_use;
  uint32_t generation;
  size_t len;
  float *data;
} mp4_buffer_slot;

typedef struct mp4_record_slot {
  uint8_t in_use;
  uint32_t generation;
  uint8_t bytes[ET_MP4_LOSS_SCALER_RECORD_V1_BYTES];
} mp4_record_slot;

static mp4_scaler_slot g_scalers[MP4_ESHKOL_MAX_SLOTS];
static mp4_buffer_slot g_buffers[MP4_ESHKOL_MAX_SLOTS];
static mp4_record_slot g_records[MP4_ESHKOL_MAX_SLOTS];

static int64_t g_live_scalers = 0;
static int64_t g_live_buffers = 0;
static int64_t g_live_records = 0;

static uint32_t next_generation(uint32_t gen) {
  gen = (gen + 1u) & UINT32_C(0x7fffffff);
  return gen == 0u ? 1u : gen;
}

static int64_t make_handle(uint8_t kind, uint32_t gen, size_t idx) {
  const uint64_t packed = ((uint64_t)kind << 48u) |
                          ((uint64_t)(gen & UINT32_C(0x7fffffff)) << 16u) |
                          (uint64_t)(idx + 1u);
  return (int64_t)packed;
}

static int parse_handle(int64_t handle, uint8_t expected_kind,
                        uint32_t *out_gen, size_t *out_idx) {
  if (handle <= 0)
    return 0;
  const uint64_t raw = (uint64_t)handle;
  if ((raw >> 56u) != 0u)
    return 0;
  const uint8_t kind = (uint8_t)((raw >> 48u) & 0xffu);
  if (kind != expected_kind)
    return 0;
  const uint32_t gen = (uint32_t)((raw >> 16u) & UINT64_C(0xffffffff));
  const uint64_t slot_1based = raw & UINT64_C(0xffff);
  if (gen == 0u || gen > UINT32_C(0x7fffffff) || slot_1based == 0u ||
      slot_1based > MP4_ESHKOL_MAX_SLOTS)
    return 0;
  *out_gen = gen;
  *out_idx = (size_t)(slot_1based - 1u);
  return 1;
}

static mp4_scaler_slot *lookup_scaler(int64_t handle) {
  uint32_t gen = 0u;
  size_t idx = 0u;
  if (!parse_handle(handle, MP4_ESHKOL_KIND_SCALER, &gen, &idx))
    return NULL;
  mp4_scaler_slot *slot = &g_scalers[idx];
  if (!slot->in_use || slot->generation != gen)
    return NULL;
  return slot;
}

static mp4_buffer_slot *lookup_buffer(int64_t handle) {
  uint32_t gen = 0u;
  size_t idx = 0u;
  if (!parse_handle(handle, MP4_ESHKOL_KIND_BUFFER, &gen, &idx))
    return NULL;
  mp4_buffer_slot *slot = &g_buffers[idx];
  if (!slot->in_use || slot->generation != gen || slot->data == NULL)
    return NULL;
  return slot;
}

static mp4_record_slot *lookup_record(int64_t handle) {
  uint32_t gen = 0u;
  size_t idx = 0u;
  if (!parse_handle(handle, MP4_ESHKOL_KIND_RECORD, &gen, &idx))
    return NULL;
  mp4_record_slot *slot = &g_records[idx];
  if (!slot->in_use || slot->generation != gen)
    return NULL;
  return slot;
}

static uint32_t f32_to_bits(float v) {
  uint32_t bits = 0u;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

static float bits_to_f32(uint32_t bits) {
  float v = 0.0f;
  memcpy(&v, &bits, sizeof(v));
  return v;
}

static int f32_bits_is_finite(uint32_t bits) {
  return (bits & F32_ABS_MASK) < F32_INF_BITS;
}

static int f32_bits_is_positive_finite(uint32_t bits) {
  return bits != 0u && bits < F32_INF_BITS;
}

static int double_fits_finite_f32(double v) {
  return isfinite(v) && fabs(v) <= (double)FLT_MAX;
}

typedef struct mp4_fmt_spec {
  const char *dtype;
  const char *cast_cap;
  const char *cast_to_narrow_op;
  const char *cast_to_f32_op;
  const char *unscale_op;
} mp4_fmt_spec;

static const mp4_fmt_spec g_fmt_f16 = {"f16", "kernel.cast-f16",
                                       "cast.f32-to-f16", "cast.f16-to-f32",
                                       "grad.unscale-f16-to-f32"};

static const mp4_fmt_spec g_fmt_bf16 = {"bf16", "kernel.cast-bf16",
                                        "cast.f32-to-bf16", "cast.bf16-to-f32",
                                        "grad.unscale-bf16-to-f32"};

static const mp4_fmt_spec *fmt_spec_for(int64_t fmt) {
  if (fmt == ET_MP4_ESHKOL_FMT_F16)
    return &g_fmt_f16;
  if (fmt == ET_MP4_ESHKOL_FMT_BF16)
    return &g_fmt_bf16;
  return NULL;
}

static const et_kernel_provider_v1 *resolve_mp4_provider(void *context,
                                                         const char *symbol) {
  (void)context;
  if (symbol != NULL && strcmp(symbol, ET_KERNEL_PROVIDER_SYMBOL_V1) == 0)
    return et_mp4_kernel_provider_v1();
  return NULL;
}

static int discover_mp4_runtime(et_kernel_runtime **out_rt) {
  et_kernel_error err;
  et_kernel_error_clear(&err);
  *out_rt = NULL;
  return et_kernel_runtime_discover(resolve_mp4_provider, NULL, out_rt, &err) ==
                 0 &&
         *out_rt != NULL;
}

static size_t choose_mp4_tile(size_t remaining) {
  static const size_t tiles[] = {256u, 64u, 16u, 8u, 1u};
  for (size_t i = 0u; i < sizeof(tiles) / sizeof(tiles[0]); ++i) {
    if (remaining >= tiles[i])
      return tiles[i];
  }
  return 1u;
}

static et_kernel_tensor_view_v1 make_view(void *data, const char *dtype,
                                          size_t elem_width, size_t rank,
                                          const uint64_t *shape,
                                          size_t elem_count) {
  return (et_kernel_tensor_view_v1){sizeof(et_kernel_tensor_view_v1),
                                    data,
                                    elem_count * elem_width,
                                    dtype,
                                    "cpu",
                                    ET_KERNEL_LAYOUT_DENSE_ROW_MAJOR,
                                    0u,
                                    rank,
                                    shape};
}

static int32_t dispatch_cast_f32_to_narrow(const et_kernel_runtime *rt,
                                           const mp4_fmt_spec *spec,
                                           float *src, uint16_t *dst,
                                           size_t count,
                                           et_kernel_error *err) {
  const uint64_t shape[1] = {(uint64_t)count};
  const et_kernel_request_v1 req = {sizeof(req), spec->cast_to_narrow_op,
                                    "f32",       "cpu",
                                    1u,          shape,
                                    1u,          {0}};
  const et_kernel_tensor_view_v1 in =
      make_view(src, "f32", sizeof(float), 1u, shape, count);
  et_kernel_tensor_view_v1 out =
      make_view(dst, spec->dtype, sizeof(uint16_t), 1u, shape, count);
  const et_kernel_call_v1 call = {sizeof(call), spec->cast_cap, &req,
                                  1u,           sizeof(in),     sizeof(in),
                                  &in,          1u,             sizeof(out),
                                  sizeof(out),  &out};
  et_kernel_error_clear(err);
  return et_kernel_runtime_dispatch(rt, &call, err);
}

static int32_t dispatch_cast_narrow_to_f32(const et_kernel_runtime *rt,
                                           const mp4_fmt_spec *spec,
                                           uint16_t *src, float *dst,
                                           size_t count,
                                           et_kernel_error *err) {
  const uint64_t shape[1] = {(uint64_t)count};
  const et_kernel_request_v1 req = {sizeof(req), spec->cast_to_f32_op,
                                    "f32",       "cpu",
                                    1u,          shape,
                                    1u,          {0}};
  const et_kernel_tensor_view_v1 in =
      make_view(src, spec->dtype, sizeof(uint16_t), 1u, shape, count);
  et_kernel_tensor_view_v1 out =
      make_view(dst, "f32", sizeof(float), 1u, shape, count);
  const et_kernel_call_v1 call = {sizeof(call), spec->cast_cap, &req,
                                  1u,           sizeof(in),     sizeof(in),
                                  &in,          1u,             sizeof(out),
                                  sizeof(out),  &out};
  et_kernel_error_clear(err);
  return et_kernel_runtime_dispatch(rt, &call, err);
}

static int32_t dispatch_unscale_narrow_to_f32(const et_kernel_runtime *rt,
                                              const mp4_fmt_spec *spec,
                                              uint16_t *src, float *inverse,
                                              float *dst, uint8_t *overflow,
                                              size_t count,
                                              et_kernel_error *err) {
  const uint64_t shape[1] = {(uint64_t)count};
  const et_kernel_request_v1 req = {sizeof(req), spec->unscale_op,
                                    "f32",       "cpu",
                                    1u,          shape,
                                    1u,          {0}};
  const et_kernel_tensor_view_v1 in[2] = {
      make_view(src, spec->dtype, sizeof(uint16_t), 1u, shape, count),
      make_view(inverse, "f32", sizeof(float), 0u, NULL, 1u)};
  *overflow = UINT8_MAX;
  et_kernel_tensor_view_v1 out[2] = {
      make_view(dst, "f32", sizeof(float), 1u, shape, count),
      make_view(overflow, "bool", sizeof(uint8_t), 0u, NULL, 1u)};
  const et_kernel_call_v1 call = {sizeof(call), "kernel.grad-unscale", &req,
                                  2u,           sizeof(in[0]),         sizeof(in),
                                  in,           2u,                    sizeof(out[0]),
                                  sizeof(out),  out};
  et_kernel_error_clear(err);
  return et_kernel_runtime_dispatch(rt, &call, err);
}

int64_t et_mp4_eshkol_provider_ready(int64_t fmt) {
  const mp4_fmt_spec *spec = fmt_spec_for(fmt);
  if (spec == NULL)
    return 0;
  et_kernel_runtime *rt = NULL;
  if (!discover_mp4_runtime(&rt))
    return 0;
  const et_kernel_capability_v1 *cast_cap =
      et_kernel_runtime_capability_find(rt, spec->cast_cap);
  const et_kernel_capability_v1 *unscale_cap =
      et_kernel_runtime_capability_find(rt, "kernel.grad-unscale");
  const int64_t ready =
      (cast_cap != NULL && cast_cap->status == ET_KERNEL_CAPABILITY_VERIFIED &&
       unscale_cap != NULL &&
       unscale_cap->status == ET_KERNEL_CAPABILITY_VERIFIED)
          ? 1
          : 0;
  et_kernel_runtime_destroy(rt);
  return ready;
}

int64_t et_mp4_eshkol_cast_f32_bits_to_narrow_bits(int64_t fmt,
                                                   int64_t f32_bits) {
  const mp4_fmt_spec *spec = fmt_spec_for(fmt);
  if (spec == NULL || f32_bits < 0 || f32_bits > (int64_t)UINT32_MAX)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;
  et_kernel_runtime *rt = NULL;
  if (!discover_mp4_runtime(&rt))
    return ET_MP4_ESHKOL_ERR_PROVIDER;
  const uint32_t bits = (uint32_t)f32_bits;
  float src = bits_to_f32(bits);
  uint16_t dst = 0u;
  et_kernel_error err;
  const int32_t status =
      dispatch_cast_f32_to_narrow(rt, spec, &src, &dst, 1u, &err);
  et_kernel_runtime_destroy(rt);
  if (status != 0) {
    if (err.category == ET_KERNEL_ERROR_UNSUPPORTED &&
        err.code == ET_KERNEL_CODE_PROVIDER_REJECTED)
      return ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT;
    if (err.category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
        err.code == ET_KERNEL_CODE_PROVIDER_REJECTED)
      return f32_bits_is_finite(bits) ? ET_MP4_ESHKOL_ERR_NARROW_OVERFLOW
                                      : ET_MP4_ESHKOL_ERR_NONFINITE;
    return ET_MP4_ESHKOL_ERR_PROVIDER;
  }
  return (int64_t)dst;
}

int64_t et_mp4_eshkol_widen_narrow_bits_to_f32_bits(int64_t fmt,
                                                    int64_t narrow_bits) {
  const mp4_fmt_spec *spec = fmt_spec_for(fmt);
  if (spec == NULL || narrow_bits < 0 || narrow_bits > (int64_t)UINT16_MAX)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;
  et_kernel_runtime *rt = NULL;
  if (!discover_mp4_runtime(&rt))
    return ET_MP4_ESHKOL_ERR_PROVIDER;
  uint16_t src = (uint16_t)narrow_bits;
  float dst = 0.0f;
  et_kernel_error err;
  const int32_t status =
      dispatch_cast_narrow_to_f32(rt, spec, &src, &dst, 1u, &err);
  et_kernel_runtime_destroy(rt);
  if (status != 0) {
    if (err.category == ET_KERNEL_ERROR_UNSUPPORTED &&
        err.code == ET_KERNEL_CODE_PROVIDER_REJECTED)
      return ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT;
    if (err.category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
        err.code == ET_KERNEL_CODE_PROVIDER_REJECTED)
      return ET_MP4_ESHKOL_ERR_NONFINITE;
    return ET_MP4_ESHKOL_ERR_PROVIDER;
  }
  return (int64_t)f32_to_bits(dst);
}

int64_t et_mp4_eshkol_cast_roundtrip(int64_t fmt, int64_t in_buf_handle,
                                     int64_t out_buf_handle) {
  const mp4_fmt_spec *spec = fmt_spec_for(fmt);
  if (spec == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;
  mp4_buffer_slot *in_buf = lookup_buffer(in_buf_handle);
  mp4_buffer_slot *out_buf = lookup_buffer(out_buf_handle);
  if (in_buf == NULL || out_buf == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (in_buf->len != out_buf->len || in_buf->len == 0u)
    return ET_MP4_ESHKOL_ERR_SIZE_MISMATCH;

  const size_t len = in_buf->len;
  float *staged = (float *)malloc(len * sizeof(float));
  if (staged == NULL)
    return ET_MP4_ESHKOL_ERR_ALLOC;

  et_kernel_runtime *rt = NULL;
  if (!discover_mp4_runtime(&rt)) {
    free(staged);
    return ET_MP4_ESHKOL_ERR_PROVIDER;
  }

  uint16_t narrow_tile[256];
  int64_t rc = ET_MP4_ESHKOL_OK;
  for (size_t offset = 0u; offset < len;) {
    const size_t tile = choose_mp4_tile(len - offset);
    et_kernel_error err;
    int32_t kstatus = dispatch_cast_f32_to_narrow(
        rt, spec, in_buf->data + offset, narrow_tile, tile, &err);
    if (kstatus != 0) {
      if (err.category == ET_KERNEL_ERROR_UNSUPPORTED &&
          err.code == ET_KERNEL_CODE_PROVIDER_REJECTED) {
        rc = ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT;
      } else if (err.category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
                 err.code == ET_KERNEL_CODE_PROVIDER_REJECTED) {
        int any_nonfinite = 0;
        for (size_t i = 0u; i < tile; ++i) {
          if (!f32_bits_is_finite(f32_to_bits(in_buf->data[offset + i]))) {
            any_nonfinite = 1;
            break;
          }
        }
        rc = any_nonfinite ? ET_MP4_ESHKOL_ERR_NONFINITE
                           : ET_MP4_ESHKOL_ERR_NARROW_OVERFLOW;
      } else {
        rc = ET_MP4_ESHKOL_ERR_PROVIDER;
      }
      break;
    }
    kstatus = dispatch_cast_narrow_to_f32(rt, spec, narrow_tile,
                                          staged + offset, tile, &err);
    if (kstatus != 0) {
      if (err.category == ET_KERNEL_ERROR_UNSUPPORTED &&
          err.code == ET_KERNEL_CODE_PROVIDER_REJECTED)
        rc = ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT;
      else
        rc = ET_MP4_ESHKOL_ERR_PROVIDER;
      break;
    }
    offset += tile;
  }

  et_kernel_runtime_destroy(rt);
  if (rc == ET_MP4_ESHKOL_OK)
    memcpy(out_buf->data, staged, len * sizeof(float));
  free(staged);
  return rc;
}

int64_t et_mp4_eshkol_scaler_create(double init_scale, double growth_factor,
                                    double backoff_factor,
                                    int64_t growth_interval, double min_scale,
                                    double max_scale) {
  if (!double_fits_finite_f32(init_scale) ||
      !double_fits_finite_f32(growth_factor) ||
      !double_fits_finite_f32(backoff_factor) ||
      !double_fits_finite_f32(min_scale) ||
      !double_fits_finite_f32(max_scale) || growth_interval <= 0 ||
      growth_interval > (int64_t)UINT32_MAX)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;

  et_mp4_loss_scaler_v1 state;
  const et_mp4_loss_scaler_status st = et_mp4_loss_scaler_init(
      &state, (float)init_scale, (float)growth_factor, (float)backoff_factor,
      (uint32_t)growth_interval, (float)min_scale, (float)max_scale);
  if (st != ET_MP4_LOSS_SCALER_STEP_ACCEPTED)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;

  for (size_t i = 0u; i < MP4_ESHKOL_MAX_SLOTS; ++i) {
    if (!g_scalers[i].in_use) {
      g_scalers[i].generation = next_generation(g_scalers[i].generation);
      g_scalers[i].in_use = 1u;
      g_scalers[i].scaler = state;
      g_scalers[i].total_steps = 0;
      g_scalers[i].skipped_steps = 0;
      g_scalers[i].last_grad_status = ET_MP4_ESHKOL_GRAD_CLEAN;
      g_live_scalers += 1;
      return make_handle(MP4_ESHKOL_KIND_SCALER, g_scalers[i].generation, i);
    }
  }
  return ET_MP4_ESHKOL_ERR_CAPACITY;
}

int64_t et_mp4_eshkol_scaler_valid(int64_t scaler_handle) {
  return lookup_scaler(scaler_handle) != NULL ? 1 : 0;
}

double et_mp4_eshkol_scaler_scale(int64_t scaler_handle) {
  const mp4_scaler_slot *slot = lookup_scaler(scaler_handle);
  if (slot == NULL)
    return (double)NAN;
  return (double)slot->scaler.scale;
}

int64_t et_mp4_eshkol_scaler_scale_bits(int64_t scaler_handle) {
  const mp4_scaler_slot *slot = lookup_scaler(scaler_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  return (int64_t)f32_to_bits(slot->scaler.scale);
}

int64_t et_mp4_eshkol_scaler_clean_steps(int64_t scaler_handle) {
  const mp4_scaler_slot *slot = lookup_scaler(scaler_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  return (int64_t)slot->scaler.clean_steps;
}

int64_t et_mp4_eshkol_scaler_total_steps(int64_t scaler_handle) {
  const mp4_scaler_slot *slot = lookup_scaler(scaler_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  return slot->total_steps;
}

int64_t et_mp4_eshkol_scaler_skipped_steps(int64_t scaler_handle) {
  const mp4_scaler_slot *slot = lookup_scaler(scaler_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  return slot->skipped_steps;
}

int64_t et_mp4_eshkol_scaler_last_grad_status(int64_t scaler_handle) {
  const mp4_scaler_slot *slot = lookup_scaler(scaler_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  return slot->last_grad_status;
}

int64_t et_mp4_eshkol_scaler_update(int64_t scaler_handle,
                                    int64_t found_overflow) {
  mp4_scaler_slot *slot = lookup_scaler(scaler_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (found_overflow != 0 && found_overflow != 1)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;

  const et_mp4_loss_scaler_status st =
      et_mp4_loss_scaler_update(&slot->scaler, (uint8_t)found_overflow);
  if (st == ET_MP4_LOSS_SCALER_STEP_ACCEPTED) {
    slot->total_steps += 1;
    return ET_MP4_ESHKOL_STEP_ACCEPTED;
  }
  if (st == ET_MP4_LOSS_SCALER_OVERFLOW_BACKOFF) {
    slot->total_steps += 1;
    slot->skipped_steps += 1;
    return ET_MP4_ESHKOL_STEP_OVERFLOW_BACKOFF;
  }
  if (st == ET_MP4_LOSS_SCALER_UNDERFLOW_FAULT)
    return ET_MP4_ESHKOL_ERR_UNDERFLOW_FAULT;
  if (st == ET_MP4_LOSS_SCALER_UNSUPPORTED_ENVIRONMENT)
    return ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT;
  return ET_MP4_ESHKOL_ERR_INVALID_ARG;
}

int64_t et_mp4_eshkol_scaler_destroy(int64_t scaler_handle) {
  mp4_scaler_slot *slot = lookup_scaler(scaler_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  slot->in_use = 0u;
  slot->generation = next_generation(slot->generation);
  memset(&slot->scaler, 0, sizeof(slot->scaler));
  slot->total_steps = 0;
  slot->skipped_steps = 0;
  slot->last_grad_status = 0;
  g_live_scalers -= 1;
  return ET_MP4_ESHKOL_OK;
}

int64_t et_mp4_eshkol_record_size(void) {
  return (int64_t)ET_MP4_LOSS_SCALER_RECORD_V1_BYTES;
}

int64_t et_mp4_eshkol_record_create(void) {
  for (size_t i = 0u; i < MP4_ESHKOL_MAX_SLOTS; ++i) {
    if (!g_records[i].in_use) {
      g_records[i].generation = next_generation(g_records[i].generation);
      g_records[i].in_use = 1u;
      memset(g_records[i].bytes, 0, sizeof(g_records[i].bytes));
      g_live_records += 1;
      return make_handle(MP4_ESHKOL_KIND_RECORD, g_records[i].generation, i);
    }
  }
  return ET_MP4_ESHKOL_ERR_CAPACITY;
}

int64_t et_mp4_eshkol_record_destroy(int64_t record_handle) {
  mp4_record_slot *slot = lookup_record(record_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  slot->in_use = 0u;
  slot->generation = next_generation(slot->generation);
  memset(slot->bytes, 0, sizeof(slot->bytes));
  g_live_records -= 1;
  return ET_MP4_ESHKOL_OK;
}

int64_t et_mp4_eshkol_record_get_byte(int64_t record_handle, int64_t index) {
  const mp4_record_slot *slot = lookup_record(record_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (index < 0 || index >= (int64_t)ET_MP4_LOSS_SCALER_RECORD_V1_BYTES)
    return ET_MP4_ESHKOL_ERR_INDEX_OUT_OF_RANGE;
  return (int64_t)slot->bytes[(size_t)index];
}

int64_t et_mp4_eshkol_record_set_byte(int64_t record_handle, int64_t index,
                                      int64_t byte_val) {
  mp4_record_slot *slot = lookup_record(record_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (index < 0 || index >= (int64_t)ET_MP4_LOSS_SCALER_RECORD_V1_BYTES)
    return ET_MP4_ESHKOL_ERR_INDEX_OUT_OF_RANGE;
  if (byte_val < 0 || byte_val > 255)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;
  slot->bytes[(size_t)index] = (uint8_t)byte_val;
  return ET_MP4_ESHKOL_OK;
}

int64_t et_mp4_eshkol_scaler_encode_record(int64_t scaler_handle,
                                           int64_t record_handle) {
  const mp4_scaler_slot *scaler = lookup_scaler(scaler_handle);
  mp4_record_slot *record = lookup_record(record_handle);
  if (scaler == NULL || record == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;

  uint8_t staged[ET_MP4_LOSS_SCALER_RECORD_V1_BYTES];
  const et_mp4_loss_scaler_record_status st =
      et_mp4_loss_scaler_encode_v1(&scaler->scaler, staged, sizeof(staged));
  if (st != ET_MP4_LOSS_SCALER_RECORD_OK)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;
  memcpy(record->bytes, staged, sizeof(staged));
  return ET_MP4_ESHKOL_OK;
}

int64_t et_mp4_eshkol_scaler_decode_record(int64_t scaler_handle,
                                           int64_t record_handle) {
  mp4_scaler_slot *scaler = lookup_scaler(scaler_handle);
  const mp4_record_slot *record = lookup_record(record_handle);
  if (scaler == NULL || record == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;

  et_mp4_loss_scaler_v1 decoded;
  const et_mp4_loss_scaler_record_status st = et_mp4_loss_scaler_decode_v1(
      record->bytes, sizeof(record->bytes), &decoded);
  if (st == ET_MP4_LOSS_SCALER_RECORD_OK) {
    scaler->scaler = decoded;
    scaler->total_steps = 0;
    scaler->skipped_steps = 0;
    scaler->last_grad_status = ET_MP4_ESHKOL_GRAD_CLEAN;
    return ET_MP4_ESHKOL_OK;
  }
  if (st == ET_MP4_LOSS_SCALER_RECORD_UNSUPPORTED_VERSION)
    return ET_MP4_ESHKOL_ERR_UNSUPPORTED_VERSION;
  if (st == ET_MP4_LOSS_SCALER_RECORD_INVALID_RECORD)
    return ET_MP4_ESHKOL_ERR_INVALID_RECORD;
  return ET_MP4_ESHKOL_ERR_INVALID_ARG;
}

int64_t et_mp4_eshkol_f32_buf_create(int64_t len) {
  if (len <= 0 || len > (int64_t)MP4_ESHKOL_MAX_BUF_LEN)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;
  for (size_t i = 0u; i < MP4_ESHKOL_MAX_SLOTS; ++i) {
    if (!g_buffers[i].in_use) {
      float *mem = (float *)calloc((size_t)len, sizeof(float));
      if (mem == NULL)
        return ET_MP4_ESHKOL_ERR_ALLOC;
      g_buffers[i].generation = next_generation(g_buffers[i].generation);
      g_buffers[i].in_use = 1u;
      g_buffers[i].len = (size_t)len;
      g_buffers[i].data = mem;
      g_live_buffers += 1;
      return make_handle(MP4_ESHKOL_KIND_BUFFER, g_buffers[i].generation, i);
    }
  }
  return ET_MP4_ESHKOL_ERR_CAPACITY;
}

int64_t et_mp4_eshkol_f32_buf_len(int64_t buf_handle) {
  const mp4_buffer_slot *slot = lookup_buffer(buf_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  return (int64_t)slot->len;
}

int64_t et_mp4_eshkol_f32_buf_set_bits(int64_t buf_handle, int64_t index,
                                       int64_t u32_bits) {
  mp4_buffer_slot *slot = lookup_buffer(buf_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (index < 0 || (size_t)index >= slot->len)
    return ET_MP4_ESHKOL_ERR_INDEX_OUT_OF_RANGE;
  if (u32_bits < 0 || u32_bits > (int64_t)UINT32_MAX)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;
  slot->data[(size_t)index] = bits_to_f32((uint32_t)u32_bits);
  return ET_MP4_ESHKOL_OK;
}

int64_t et_mp4_eshkol_f32_buf_get_bits(int64_t buf_handle, int64_t index) {
  const mp4_buffer_slot *slot = lookup_buffer(buf_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (index < 0 || (size_t)index >= slot->len)
    return ET_MP4_ESHKOL_ERR_INDEX_OUT_OF_RANGE;
  return (int64_t)f32_to_bits(slot->data[(size_t)index]);
}

int64_t et_mp4_eshkol_f32_buf_set_f64(int64_t buf_handle, int64_t index,
                                      double value) {
  mp4_buffer_slot *slot = lookup_buffer(buf_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (index < 0 || (size_t)index >= slot->len)
    return ET_MP4_ESHKOL_ERR_INDEX_OUT_OF_RANGE;
  if (!double_fits_finite_f32(value))
    return ET_MP4_ESHKOL_ERR_NONFINITE;
  slot->data[(size_t)index] = (float)value;
  return ET_MP4_ESHKOL_OK;
}

double et_mp4_eshkol_f32_buf_get_f64(int64_t buf_handle, int64_t index) {
  const mp4_buffer_slot *slot = lookup_buffer(buf_handle);
  if (slot == NULL || index < 0 || (size_t)index >= slot->len)
    return (double)NAN;
  return (double)slot->data[(size_t)index];
}

int64_t et_mp4_eshkol_f32_buf_copy(int64_t dst_handle, int64_t src_handle) {
  mp4_buffer_slot *dst = lookup_buffer(dst_handle);
  const mp4_buffer_slot *src = lookup_buffer(src_handle);
  if (dst == NULL || src == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (dst->len != src->len)
    return ET_MP4_ESHKOL_ERR_SIZE_MISMATCH;
  if (dst != src)
    memcpy(dst->data, src->data, dst->len * sizeof(float));
  return ET_MP4_ESHKOL_OK;
}

int64_t et_mp4_eshkol_f32_buf_equal_bits(int64_t a_handle, int64_t b_handle) {
  const mp4_buffer_slot *a = lookup_buffer(a_handle);
  const mp4_buffer_slot *b = lookup_buffer(b_handle);
  if (a == NULL || b == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (a->len != b->len)
    return ET_MP4_ESHKOL_ERR_SIZE_MISMATCH;
  return memcmp(a->data, b->data, a->len * sizeof(float)) == 0 ? 1 : 0;
}

int64_t et_mp4_eshkol_f32_buf_destroy(int64_t buf_handle) {
  mp4_buffer_slot *slot = lookup_buffer(buf_handle);
  if (slot == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  free(slot->data);
  slot->data = NULL;
  slot->len = 0u;
  slot->in_use = 0u;
  slot->generation = next_generation(slot->generation);
  g_live_buffers -= 1;
  return ET_MP4_ESHKOL_OK;
}

int64_t et_mp4_eshkol_narrow_unscale_step(int64_t scaler_handle, int64_t fmt,
                                          int64_t grad_buf_handle,
                                          int64_t out_buf_handle) {
  const mp4_fmt_spec *spec = fmt_spec_for(fmt);
  if (spec == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;
  mp4_scaler_slot *scaler = lookup_scaler(scaler_handle);
  const mp4_buffer_slot *grad_buf = lookup_buffer(grad_buf_handle);
  mp4_buffer_slot *out_buf = lookup_buffer(out_buf_handle);
  if (scaler == NULL || grad_buf == NULL || out_buf == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (grad_buf->len != out_buf->len || grad_buf->len == 0u)
    return ET_MP4_ESHKOL_ERR_SIZE_MISMATCH;

  const size_t len = grad_buf->len;
  float *scaled = (float *)malloc(len * sizeof(float));
  float *unscaled = (float *)malloc(len * sizeof(float));
  if (scaled == NULL || unscaled == NULL) {
    free(scaled);
    free(unscaled);
    return ET_MP4_ESHKOL_ERR_ALLOC;
  }

  const float scale = scaler->scaler.scale;
  float inverse = 1.0f / scale;
  int64_t grad_status = ET_MP4_ESHKOL_GRAD_CLEAN;

  for (size_t i = 0u; i < len; ++i) {
    const uint32_t raw_bits = f32_to_bits(grad_buf->data[i]);
    if (!f32_bits_is_finite(raw_bits)) {
      grad_status = ET_MP4_ESHKOL_GRAD_NONFINITE_INPUT;
      break;
    }
  }

  if (grad_status == ET_MP4_ESHKOL_GRAD_CLEAN) {
    for (size_t i = 0u; i < len; ++i) {
      const float s = grad_buf->data[i] * scale;
      if (!f32_bits_is_finite(f32_to_bits(s))) {
        grad_status = ET_MP4_ESHKOL_GRAD_F32_SCALE_OVERFLOW;
        break;
      }
      scaled[i] = s;
    }
  }

  if (grad_status == ET_MP4_ESHKOL_GRAD_CLEAN &&
      !f32_bits_is_positive_finite(f32_to_bits(inverse))) {
    grad_status = ET_MP4_ESHKOL_GRAD_UNSCALE_OVERFLOW;
  }

  if (grad_status == ET_MP4_ESHKOL_GRAD_CLEAN) {
    et_kernel_runtime *rt = NULL;
    if (!discover_mp4_runtime(&rt)) {
      free(scaled);
      free(unscaled);
      return ET_MP4_ESHKOL_ERR_PROVIDER;
    }

    uint16_t narrow_tile[256];
    for (size_t offset = 0u; offset < len;) {
      const size_t tile = choose_mp4_tile(len - offset);
      et_kernel_error err;
      int32_t kstatus = dispatch_cast_f32_to_narrow(
          rt, spec, scaled + offset, narrow_tile, tile, &err);
      if (kstatus != 0) {
        if (err.category == ET_KERNEL_ERROR_UNSUPPORTED &&
            err.code == ET_KERNEL_CODE_PROVIDER_REJECTED) {
          et_kernel_runtime_destroy(rt);
          free(scaled);
          free(unscaled);
          return ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT;
        }
        if (err.category == ET_KERNEL_ERROR_INVALID_ARGUMENT &&
            err.code == ET_KERNEL_CODE_PROVIDER_REJECTED) {
          grad_status = ET_MP4_ESHKOL_GRAD_NARROW_OVERFLOW;
          break;
        }
        et_kernel_runtime_destroy(rt);
        free(scaled);
        free(unscaled);
        return ET_MP4_ESHKOL_ERR_PROVIDER;
      }

      uint8_t overflow_flag = UINT8_MAX;
      kstatus = dispatch_unscale_narrow_to_f32(rt, spec, narrow_tile, &inverse,
                                               unscaled + offset,
                                               &overflow_flag, tile, &err);
      if (kstatus != 0 || overflow_flag > 1u) {
        const int64_t err_rc =
            (kstatus != 0 && err.category == ET_KERNEL_ERROR_UNSUPPORTED &&
             err.code == ET_KERNEL_CODE_PROVIDER_REJECTED)
                ? ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT
                : ET_MP4_ESHKOL_ERR_PROVIDER;
        et_kernel_runtime_destroy(rt);
        free(scaled);
        free(unscaled);
        return err_rc;
      }
      if (overflow_flag != 0u) {
        grad_status = ET_MP4_ESHKOL_GRAD_UNSCALE_OVERFLOW;
        break;
      }
      offset += tile;
    }

    et_kernel_runtime_destroy(rt);
  }

  const uint8_t found_overflow =
      (grad_status != ET_MP4_ESHKOL_GRAD_CLEAN) ? 1u : 0u;
  const et_mp4_loss_scaler_status st =
      et_mp4_loss_scaler_update(&scaler->scaler, found_overflow);

  int64_t rc = ET_MP4_ESHKOL_ERR_INVALID_ARG;
  if (st == ET_MP4_LOSS_SCALER_STEP_ACCEPTED) {
    memcpy(out_buf->data, unscaled, len * sizeof(float));
    scaler->total_steps += 1;
    scaler->last_grad_status = ET_MP4_ESHKOL_GRAD_CLEAN;
    rc = ET_MP4_ESHKOL_STEP_ACCEPTED;
  } else if (st == ET_MP4_LOSS_SCALER_OVERFLOW_BACKOFF) {
    scaler->total_steps += 1;
    scaler->skipped_steps += 1;
    scaler->last_grad_status = grad_status;
    rc = ET_MP4_ESHKOL_STEP_OVERFLOW_BACKOFF;
  } else if (st == ET_MP4_LOSS_SCALER_UNDERFLOW_FAULT) {
    rc = ET_MP4_ESHKOL_ERR_UNDERFLOW_FAULT;
  } else if (st == ET_MP4_LOSS_SCALER_UNSUPPORTED_ENVIRONMENT) {
    rc = ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT;
  }

  free(scaled);
  free(unscaled);
  return rc;
}

int64_t et_mp4_eshkol_apply_sgd_step(int64_t weights_handle,
                                     int64_t grad_handle, double lr) {
  mp4_buffer_slot *weights = lookup_buffer(weights_handle);
  const mp4_buffer_slot *grad = lookup_buffer(grad_handle);
  if (weights == NULL || grad == NULL)
    return ET_MP4_ESHKOL_ERR_INVALID_HANDLE;
  if (weights->len != grad->len || weights->len == 0u)
    return ET_MP4_ESHKOL_ERR_SIZE_MISMATCH;
  if (!double_fits_finite_f32(lr) || lr <= 0.0)
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;
  const float lr_f = (float)lr;
  if (!f32_bits_is_positive_finite(f32_to_bits(lr_f)))
    return ET_MP4_ESHKOL_ERR_INVALID_ARG;

  const size_t len = weights->len;
  float *next = (float *)malloc(len * sizeof(float));
  if (next == NULL)
    return ET_MP4_ESHKOL_ERR_ALLOC;

  for (size_t i = 0u; i < len; ++i) {
    const float w = weights->data[i];
    const float g = grad->data[i];
    if (!f32_bits_is_finite(f32_to_bits(w)) ||
        !f32_bits_is_finite(f32_to_bits(g))) {
      free(next);
      return ET_MP4_ESHKOL_ERR_NONFINITE;
    }
    const float delta = lr_f * g;
    const float updated = w - delta;
    if (!f32_bits_is_finite(f32_to_bits(delta)) ||
        !f32_bits_is_finite(f32_to_bits(updated))) {
      free(next);
      return ET_MP4_ESHKOL_ERR_NONFINITE;
    }
    next[i] = updated;
  }

  memcpy(weights->data, next, len * sizeof(float));
  free(next);
  return ET_MP4_ESHKOL_OK;
}

int64_t et_mp4_eshkol_live_handle_count(void) {
  return g_live_scalers + g_live_buffers + g_live_records;
}

int64_t et_mp4_eshkol_live_scaler_count(void) { return g_live_scalers; }

int64_t et_mp4_eshkol_live_buffer_count(void) { return g_live_buffers; }

int64_t et_mp4_eshkol_live_record_count(void) { return g_live_records; }
