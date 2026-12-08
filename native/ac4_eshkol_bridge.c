#include "eshkol_transformer/ac4_eshkol_bridge.h"

#include <stdalign.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#define ET_AC4_ESHKOL_MAGIC UINT32_C(0x41433445)
#define ET_AC4_ESHKOL_MAX_GEN UINT32_C(0x00FFFFFF)

typedef struct et_ac4_eshkol_session {
  et_ac4_config_v1 config;
  et_ac4_memory_v1 plan;
  float *input;
  float *target;
  float *parameters;
  float *next_parameters;
  float *output;
  float *d_input;
  float *d_parameters;
  float *workspace;
  int64_t last_loss_bits;
  int64_t last_replays;
  uint64_t steps_completed;
} et_ac4_eshkol_session;

typedef struct et_ac4_eshkol_slot {
  uint32_t magic;
  uint32_t generation;
  et_ac4_eshkol_session *session;
} et_ac4_eshkol_slot;

static const et_ac4_shape_v1 k_shape_rows[ET_AC4_ESHKOL_SHAPE_ROW_COUNT] = {
    {1u, 1u, 2u, 2u, 1u, 2u}, /* row 0: N=1, T=2, Hq=2, Hkv=1, Dh=2 */
    {1u, 2u, 3u, 4u, 1u, 2u}, /* row 1: N=2, T=3, Hq=4, Hkv=1, Dh=2 */
    {1u, 2u, 3u, 4u, 2u, 2u}, /* row 2: N=2, T=3, Hq=4, Hkv=2, Dh=2 */
    {1u, 2u, 3u, 2u, 2u, 2u}  /* row 3: N=2, T=3, Hq=2, Hkv=2, Dh=2 */
};

static et_ac4_eshkol_slot g_slots[ET_AC4_ESHKOL_MAX_SESSIONS];
static size_t g_live_handles = 0u;

static uint32_t f32_to_bits(float v) {
  uint32_t bits = 0u;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

static uint64_t f64_to_bits(double v) {
  uint64_t bits = 0u;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

static int is_finite_f32(float v) {
  return (f32_to_bits(v) & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000);
}

static int is_finite_f64(double v) {
  return (f64_to_bits(v) & UINT64_C(0x7FF0000000000000)) !=
         UINT64_C(0x7FF0000000000000);
}

static float sample_lcg(uint32_t *state) {
  *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
  return (float)(*state >> 16) * 0x1p-15f - 1.0f;
}

static int64_t map_ac4_status(et_ac4_status status) {
  if (status == ET_AC4_OK)
    return ET_AC4_ESHKOL_OK;
  return -(int64_t)status;
}

static int64_t build_config(int64_t layers, int64_t shape_row, int64_t policy,
                            int64_t stride_k, double dropout_rate, int64_t seed,
                            et_ac4_config_v1 *out_cfg) {
  if (layers < 1 || layers > (int64_t)ET_AC4_MAX_LAYERS)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;
  if (shape_row < 0 || shape_row >= (int64_t)ET_AC4_ESHKOL_SHAPE_ROW_COUNT)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;
  if (policy < (int64_t)ET_AC4_POLICY_NONE ||
      policy > (int64_t)ET_AC4_POLICY_EVERY_K_REPLAY_GRADIENTS)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;
  if (stride_k < 0 || stride_k > (int64_t)ET_AC4_MAX_LAYERS)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;
  if (!is_finite_f64(dropout_rate) || dropout_rate < 0.0 || dropout_rate >= 1.0)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;

  const float rate_f = (dropout_rate == 0.0) ? 0.0f : (float)dropout_rate;
  if (!is_finite_f32(rate_f) || rate_f < 0.0f || rate_f >= 1.0f)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;

  et_ac4_shape_v1 shape = k_shape_rows[(size_t)shape_row];
  shape.layers = (uint32_t)layers;

  *out_cfg = (et_ac4_config_v1){.shape = shape,
                                .mode = ET_AC4_FORWARD_BACKWARD,
                                .policy = (et_ac4_policy)policy,
                                .checkpoint_every = (uint32_t)stride_k,
                                .epsilon = 0.125f,
                                .dropout_rate = rate_f,
                                .seed = (uint64_t)seed,
                                .step = 0u,
                                .activation_limit_bytes = 0u};
  return ET_AC4_ESHKOL_OK;
}

static void free_session(et_ac4_eshkol_session *s) {
  if (s == NULL)
    return;
  free(s->workspace);
  free(s->d_parameters);
  free(s->d_input);
  free(s->output);
  free(s->next_parameters);
  free(s->parameters);
  free(s->target);
  free(s->input);
  free(s);
}

static et_ac4_eshkol_slot *lookup_slot(int64_t handle) {
  if (handle <= 0)
    return NULL;
  const uint64_t raw = (uint64_t)handle;
  if ((raw >> 40) != 0u)
    return NULL;
  const uint64_t slot_id = raw & UINT64_C(0xFFFF);
  const uint64_t gen = (raw >> 16) & UINT64_C(0x00FFFFFF);
  if (slot_id == 0u || slot_id > ET_AC4_ESHKOL_MAX_SESSIONS || gen == 0u)
    return NULL;
  et_ac4_eshkol_slot *slot = &g_slots[slot_id - 1u];
  if (slot->magic != ET_AC4_ESHKOL_MAGIC || slot->session == NULL ||
      slot->generation != (uint32_t)gen)
    return NULL;
  return slot;
}

static void fill_deterministic_fixture(et_ac4_eshkol_session *s) {
  const et_ac4_shape_v1 *shape = &s->config.shape;
  const size_t width = (size_t)shape->query_heads * (size_t)shape->head_dim;
  const size_t kv_width = (size_t)shape->kv_heads * (size_t)shape->head_dim;
  const size_t gamma2 = width + 2u * width * width + 2u * kv_width * width;
  const size_t per_layer = s->plan.parameter_floats_per_layer;
  const size_t x = s->plan.activation_floats;
  const size_t p = s->plan.parameter_floats;

  uint32_t state = UINT32_C(41);
  for (size_t i = 0u; i < x; ++i) {
    s->input[i] = 0.65f * sample_lcg(&state);
    s->target[i] = 0.62f * s->input[i] + 0.27f * sample_lcg(&state);
  }
  for (size_t i = 0u; i < p; ++i)
    s->parameters[i] = 0.28f * sample_lcg(&state);
  for (uint32_t layer = 0u; layer < shape->layers; ++layer) {
    float *layer_params = s->parameters + (size_t)layer * per_layer;
    for (size_t i = 0u; i < width; ++i) {
      layer_params[i] = 0.92f + 0.16f * sample_lcg(&state);
      layer_params[gamma2 + i] = 0.87f + 0.16f * sample_lcg(&state);
    }
  }
}

int32_t et_ac4_eshkol_plan_workspace(int64_t layers, int64_t shape_row,
                                     int64_t policy, int64_t stride_k,
                                     et_ac4_memory_v1 *out_memory) {
  if (out_memory == NULL ||
      ((uintptr_t)out_memory % alignof(et_ac4_memory_v1)) != 0u)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;

  et_ac4_config_v1 cfg;
  const int64_t cfg_err =
      build_config(layers, shape_row, policy, stride_k, 0.0, 0, &cfg);
  if (cfg_err != ET_AC4_ESHKOL_OK)
    return (int32_t)cfg_err;

  et_ac4_memory_v1 plan;
  const et_ac4_status st = et_ac4_plan_v1(&cfg, &plan);
  if (st != ET_AC4_OK)
    return (int32_t)map_ac4_status(st);

  *out_memory = plan;
  return ET_AC4_ESHKOL_OK;
}

int64_t et_ac4_eshkol_plan_workspace_bytes(int64_t layers, int64_t shape_row,
                                           int64_t policy, int64_t stride_k) {
  et_ac4_memory_v1 plan;
  const int32_t st =
      et_ac4_eshkol_plan_workspace(layers, shape_row, policy, stride_k, &plan);
  if (st != ET_AC4_ESHKOL_OK)
    return (int64_t)st;
  return (int64_t)plan.workspace_bytes;
}

int64_t et_ac4_eshkol_plan_activation_peak_bytes(int64_t layers,
                                                 int64_t shape_row,
                                                 int64_t policy,
                                                 int64_t stride_k) {
  et_ac4_memory_v1 plan;
  const int32_t st =
      et_ac4_eshkol_plan_workspace(layers, shape_row, policy, stride_k, &plan);
  if (st != ET_AC4_ESHKOL_OK)
    return (int64_t)st;
  return (int64_t)plan.activation_peak_bytes;
}

int64_t et_ac4_eshkol_plan_replay_forwards(int64_t layers, int64_t shape_row,
                                           int64_t policy, int64_t stride_k) {
  et_ac4_memory_v1 plan;
  const int32_t st =
      et_ac4_eshkol_plan_workspace(layers, shape_row, policy, stride_k, &plan);
  if (st != ET_AC4_ESHKOL_OK)
    return (int64_t)st;
  return (int64_t)plan.rematerialized_layers;
}

int64_t et_ac4_eshkol_session_create(int64_t layers, int64_t shape_row,
                                     int64_t policy, int64_t stride_k,
                                     double dropout_rate, int64_t seed) {
  et_ac4_config_v1 cfg;
  const int64_t cfg_err =
      build_config(layers, shape_row, policy, stride_k, dropout_rate, seed, &cfg);
  if (cfg_err != ET_AC4_ESHKOL_OK)
    return cfg_err;

  et_ac4_memory_v1 plan;
  const et_ac4_status plan_st = et_ac4_plan_v1(&cfg, &plan);
  if (plan_st != ET_AC4_OK)
    return map_ac4_status(plan_st);

  size_t slot_idx = ET_AC4_ESHKOL_MAX_SESSIONS;
  for (size_t i = 0u; i < ET_AC4_ESHKOL_MAX_SESSIONS; ++i) {
    if (g_slots[i].magic == 0u && g_slots[i].session == NULL) {
      slot_idx = i;
      break;
    }
  }
  if (slot_idx == ET_AC4_ESHKOL_MAX_SESSIONS)
    return ET_AC4_ESHKOL_ERR_CAPACITY;

  et_ac4_eshkol_session *s =
      (et_ac4_eshkol_session *)calloc(1u, sizeof(*s));
  if (s == NULL)
    return ET_AC4_ESHKOL_ERR_CAPACITY;

  s->config = cfg;
  s->plan = plan;
  s->input = (float *)calloc(plan.activation_floats, sizeof(float));
  s->target = (float *)calloc(plan.activation_floats, sizeof(float));
  s->parameters = (float *)calloc(plan.parameter_floats, sizeof(float));
  s->next_parameters = (float *)calloc(plan.parameter_floats, sizeof(float));
  s->output = (float *)calloc(plan.activation_floats, sizeof(float));
  s->d_input = (float *)calloc(plan.activation_floats, sizeof(float));
  s->d_parameters = (float *)calloc(plan.parameter_floats, sizeof(float));
  s->workspace =
      plan.workspace_bytes > 0u ? (float *)malloc(plan.workspace_bytes) : NULL;

  if (s->input == NULL || s->target == NULL || s->parameters == NULL ||
      s->next_parameters == NULL || s->output == NULL || s->d_input == NULL ||
      s->d_parameters == NULL || s->workspace == NULL) {
    free_session(s);
    return ET_AC4_ESHKOL_ERR_CAPACITY;
  }

  fill_deterministic_fixture(s);

  et_ac4_eshkol_slot *slot = &g_slots[slot_idx];
  uint32_t next_gen = slot->generation + 1u;
  if (next_gen == 0u || next_gen > ET_AC4_ESHKOL_MAX_GEN)
    next_gen = 1u;
  slot->generation = next_gen;
  slot->session = s;
  slot->magic = ET_AC4_ESHKOL_MAGIC;
  ++g_live_handles;

  return (int64_t)(((uint64_t)next_gen << 16) | (uint64_t)(slot_idx + 1u));
}

int64_t et_ac4_eshkol_session_set_activation_cap(int64_t handle,
                                                 int64_t cap_bytes) {
  et_ac4_eshkol_slot *slot = lookup_slot(handle);
  if (slot == NULL)
    return ET_AC4_ESHKOL_ERR_INVALID_HANDLE;
  if (cap_bytes < 0)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;

  slot->session->config.activation_limit_bytes = (size_t)cap_bytes;
  return ET_AC4_ESHKOL_OK;
}

int64_t et_ac4_eshkol_session_step(int64_t handle, int64_t step_idx,
                                   double lr) {
  et_ac4_eshkol_slot *slot = lookup_slot(handle);
  if (slot == NULL)
    return ET_AC4_ESHKOL_ERR_INVALID_HANDLE;
  if (step_idx < 0 || !is_finite_f64(lr) || lr < 0.0)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;

  const float lr_f = (lr == 0.0) ? 0.0f : (float)lr;
  if (!is_finite_f32(lr_f) || lr_f < 0.0f)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;

  et_ac4_eshkol_session *s = slot->session;
  et_ac4_config_v1 cfg = s->config;
  cfg.step = (uint64_t)step_idx;

  const et_ac4_io_v1 io = {
      .input = {s->input, s->plan.activation_floats},
      .target = {s->target, s->plan.activation_floats},
      .parameters = {s->parameters, s->plan.parameter_floats},
      .output = {s->output, s->plan.activation_floats},
      .d_input = {s->d_input, s->plan.activation_floats},
      .d_parameters = {s->d_parameters, s->plan.parameter_floats},
      .workspace = s->workspace,
      .workspace_bytes = s->plan.workspace_bytes};

  et_ac4_result_v1 result;
  const et_ac4_status st = et_ac4_run_v1(&cfg, &io, &result);
  if (st != ET_AC4_OK)
    return map_ac4_status(st);

  if (!is_finite_f64(result.loss) || result.loss < 0.0)
    return ET_AC4_ESHKOL_ERR_NUMERIC;

  const uint64_t loss_bits = f64_to_bits(result.loss);
  if ((loss_bits >> 63) != 0u)
    return ET_AC4_ESHKOL_ERR_NUMERIC;

  const size_t p_count = s->plan.parameter_floats;
  for (size_t i = 0u; i < p_count; ++i) {
    const float updated = s->parameters[i] - lr_f * s->d_parameters[i];
    if (!is_finite_f32(updated))
      return ET_AC4_ESHKOL_ERR_NUMERIC;
    s->next_parameters[i] = updated;
  }

  memcpy(s->parameters, s->next_parameters, p_count * sizeof(float));
  s->last_loss_bits = (int64_t)loss_bits;
  s->last_replays = (int64_t)result.memory.rematerialized_layers;
  s->steps_completed += 1u;
  return ET_AC4_ESHKOL_OK;
}

int64_t et_ac4_eshkol_session_last_loss_bits(int64_t handle) {
  et_ac4_eshkol_slot *slot = lookup_slot(handle);
  if (slot == NULL)
    return ET_AC4_ESHKOL_ERR_INVALID_HANDLE;
  return slot->session->last_loss_bits;
}

int64_t et_ac4_eshkol_session_last_replays(int64_t handle) {
  et_ac4_eshkol_slot *slot = lookup_slot(handle);
  if (slot == NULL)
    return ET_AC4_ESHKOL_ERR_INVALID_HANDLE;
  return slot->session->last_replays;
}

int64_t et_ac4_eshkol_session_workspace_bytes(int64_t handle) {
  et_ac4_eshkol_slot *slot = lookup_slot(handle);
  if (slot == NULL)
    return ET_AC4_ESHKOL_ERR_INVALID_HANDLE;
  return (int64_t)slot->session->plan.workspace_bytes;
}

int64_t et_ac4_eshkol_session_activation_peak_bytes(int64_t handle) {
  et_ac4_eshkol_slot *slot = lookup_slot(handle);
  if (slot == NULL)
    return ET_AC4_ESHKOL_ERR_INVALID_HANDLE;
  return (int64_t)slot->session->plan.activation_peak_bytes;
}

int64_t et_ac4_eshkol_session_param_count(int64_t handle) {
  et_ac4_eshkol_slot *slot = lookup_slot(handle);
  if (slot == NULL)
    return ET_AC4_ESHKOL_ERR_INVALID_HANDLE;
  return (int64_t)slot->session->plan.parameter_floats;
}

int64_t et_ac4_eshkol_session_param_bits(int64_t handle, int64_t idx) {
  et_ac4_eshkol_slot *slot = lookup_slot(handle);
  if (slot == NULL)
    return ET_AC4_ESHKOL_ERR_INVALID_HANDLE;
  if (idx < 0 || (size_t)idx >= slot->session->plan.parameter_floats)
    return ET_AC4_ESHKOL_ERR_INVALID_ARG;
  return (int64_t)f32_to_bits(slot->session->parameters[(size_t)idx]);
}

int64_t et_ac4_eshkol_session_destroy(int64_t handle) {
  et_ac4_eshkol_slot *slot = lookup_slot(handle);
  if (slot == NULL)
    return ET_AC4_ESHKOL_ERR_INVALID_HANDLE;
  et_ac4_eshkol_session *s = slot->session;
  slot->magic = 0u;
  slot->session = NULL;
  --g_live_handles;
  free_session(s);
  return ET_AC4_ESHKOL_OK;
}

int64_t et_ac4_eshkol_live_handle_count(void) {
  return (int64_t)g_live_handles;
}
