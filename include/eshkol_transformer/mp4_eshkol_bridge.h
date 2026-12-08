#ifndef ESHKOL_TRANSFORMER_MP4_ESHKOL_BRIDGE_H
#define ESHKOL_TRANSFORMER_MP4_ESHKOL_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Opaque handle-owned C11 bridge exposing accepted MP4 (F16/BF16 K1 provider,
 * dynamic loss scaling, and 44-byte checksummed v1 scaler record codec) to
 * Eshkol Scheme code without exposing raw C pointers.
 *
 * Every created object is identified by a positive 64-bit handle encoding a
 * kind tag, monotonic generation counter, and bounded slot index. Invalid,
 * cross-kind, released, or double-freed handles fail closed with
 * ET_MP4_ESHKOL_ERR_INVALID_HANDLE.
 */

enum {
  ET_MP4_ESHKOL_FMT_F16 = 1,
  ET_MP4_ESHKOL_FMT_BF16 = 2
};

enum {
  ET_MP4_ESHKOL_OK = 0,
  ET_MP4_ESHKOL_STEP_ACCEPTED = 0,
  ET_MP4_ESHKOL_STEP_OVERFLOW_BACKOFF = 1
};

enum {
  ET_MP4_ESHKOL_GRAD_CLEAN = 0,
  ET_MP4_ESHKOL_GRAD_NONFINITE_INPUT = 1,
  ET_MP4_ESHKOL_GRAD_F32_SCALE_OVERFLOW = 2,
  ET_MP4_ESHKOL_GRAD_NARROW_OVERFLOW = 3,
  ET_MP4_ESHKOL_GRAD_UNSCALE_OVERFLOW = 4
};

enum {
  ET_MP4_ESHKOL_ERR_INVALID_HANDLE = -1,
  ET_MP4_ESHKOL_ERR_INVALID_ARG = -2,
  ET_MP4_ESHKOL_ERR_CAPACITY = -3,
  ET_MP4_ESHKOL_ERR_ALLOC = -4,
  ET_MP4_ESHKOL_ERR_INDEX_OUT_OF_RANGE = -5,
  ET_MP4_ESHKOL_ERR_PROVIDER = -6,
  ET_MP4_ESHKOL_ERR_NONFINITE = -7,
  ET_MP4_ESHKOL_ERR_NARROW_OVERFLOW = -8,
  ET_MP4_ESHKOL_ERR_F32_SCALE_OVERFLOW = -9,
  ET_MP4_ESHKOL_ERR_UNSCALE_OVERFLOW = -10,
  ET_MP4_ESHKOL_ERR_UNDERFLOW_FAULT = -11,
  ET_MP4_ESHKOL_ERR_INVALID_RECORD = -12,
  ET_MP4_ESHKOL_ERR_UNSUPPORTED_VERSION = -13,
  ET_MP4_ESHKOL_ERR_FP_ENVIRONMENT = -14,
  ET_MP4_ESHKOL_ERR_SIZE_MISMATCH = -15
};

/* K1 MP4 provider discovery and scalar/vector cast operations. */
int64_t et_mp4_eshkol_provider_ready(int64_t fmt);
int64_t et_mp4_eshkol_cast_f32_bits_to_narrow_bits(int64_t fmt,
                                                   int64_t f32_bits);
int64_t et_mp4_eshkol_widen_narrow_bits_to_f32_bits(int64_t fmt,
                                                    int64_t narrow_bits);
int64_t et_mp4_eshkol_cast_roundtrip(int64_t fmt, int64_t in_buf_handle,
                                     int64_t out_buf_handle);

/* Dynamic loss scaler handle lifecycle and state queries. */
int64_t et_mp4_eshkol_scaler_create(double init_scale, double growth_factor,
                                    double backoff_factor,
                                    int64_t growth_interval, double min_scale,
                                    double max_scale);
int64_t et_mp4_eshkol_scaler_valid(int64_t scaler_handle);
double et_mp4_eshkol_scaler_scale(int64_t scaler_handle);
int64_t et_mp4_eshkol_scaler_scale_bits(int64_t scaler_handle);
int64_t et_mp4_eshkol_scaler_clean_steps(int64_t scaler_handle);
int64_t et_mp4_eshkol_scaler_total_steps(int64_t scaler_handle);
int64_t et_mp4_eshkol_scaler_skipped_steps(int64_t scaler_handle);
int64_t et_mp4_eshkol_scaler_last_grad_status(int64_t scaler_handle);
int64_t et_mp4_eshkol_scaler_update(int64_t scaler_handle,
                                    int64_t found_overflow);
int64_t et_mp4_eshkol_scaler_destroy(int64_t scaler_handle);

/* 44-byte checksummed et_mp4_scaler_record_v1 opaque record handle API. */
int64_t et_mp4_eshkol_record_size(void);
int64_t et_mp4_eshkol_record_create(void);
int64_t et_mp4_eshkol_record_destroy(int64_t record_handle);
int64_t et_mp4_eshkol_record_get_byte(int64_t record_handle, int64_t index);
int64_t et_mp4_eshkol_record_set_byte(int64_t record_handle, int64_t index,
                                      int64_t byte_val);
int64_t et_mp4_eshkol_scaler_encode_record(int64_t scaler_handle,
                                           int64_t record_handle);
int64_t et_mp4_eshkol_scaler_decode_record(int64_t scaler_handle,
                                           int64_t record_handle);

/* Opaque F32 vector buffer handle API (IEEE-754 exact bit access + f64). */
int64_t et_mp4_eshkol_f32_buf_create(int64_t len);
int64_t et_mp4_eshkol_f32_buf_len(int64_t buf_handle);
int64_t et_mp4_eshkol_f32_buf_set_bits(int64_t buf_handle, int64_t index,
                                       int64_t u32_bits);
int64_t et_mp4_eshkol_f32_buf_get_bits(int64_t buf_handle, int64_t index);
int64_t et_mp4_eshkol_f32_buf_set_f64(int64_t buf_handle, int64_t index,
                                      double value);
double et_mp4_eshkol_f32_buf_get_f64(int64_t buf_handle, int64_t index);
int64_t et_mp4_eshkol_f32_buf_copy(int64_t dst_handle, int64_t src_handle);
int64_t et_mp4_eshkol_f32_buf_equal_bits(int64_t a_handle, int64_t b_handle);
int64_t et_mp4_eshkol_f32_buf_destroy(int64_t buf_handle);

/* Combined MP4 K1 scale -> narrow -> unscale -> scaler-update step & SGD. */
int64_t et_mp4_eshkol_narrow_unscale_step(int64_t scaler_handle, int64_t fmt,
                                          int64_t grad_buf_handle,
                                          int64_t out_buf_handle);
int64_t et_mp4_eshkol_apply_sgd_step(int64_t weights_handle,
                                     int64_t grad_handle, double lr);

/* Live handle leak-audit counters. */
int64_t et_mp4_eshkol_live_handle_count(void);
int64_t et_mp4_eshkol_live_scaler_count(void);
int64_t et_mp4_eshkol_live_buffer_count(void);
int64_t et_mp4_eshkol_live_record_count(void);

#ifdef __cplusplus
}
#endif

#endif
