// Fast-FoundationStereo L1-Optimized Multi-Tier Zero-Copy C++ Engine
// Target: D-Robotics RDK S100 (Nash-e BPU + 6x ARM Cortex-A78AE NEON, UCP 3.13.6 / HBRT 4.7.5)
//
// L1 Optimizations Implemented:
//   - OPT-L1-1: M3 heterogeneous split: 6-core ARMv8 NEON sparse 10-point 1D linear lookup
//               + pure BPU ConvGRU_core (.hbm < 2 MB, zero dense TentLookup MatMul!).
//               Supports both stripped NHWC S8 `geo_feat` (4x less bandwidth, sequential cache writes)
//               and FP32 NCHW `geo_feat`, plus F32 / S16 / S8 volume outputs from M2/M12.
//   - OPT-L1-2: Supports both hardware-fused BGR UINT8 input (zero CPU normalization) and FP32 input.
//   - OPT-L1-3: Supports both 3-model fused pipeline (M12 + M3_core + M4) and 4-model pipeline
//               (M1 + M2 + M3_core + M4), with persistent zero-copy DMA wiring, cached volume/disp
//               buffers, and zero-overhead persistent 6-core worker thread pool.
//   - OPT-L1-4: Configurable iteration count K and optional consistency-gated temporal warm-start.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define FFS_HAS_NEON 1
#else
#define FFS_HAS_NEON 0
#endif

#include "hobot/dnn/hb_dnn.h"
#include "hobot/hb_ucp.h"
#include "hobot/hb_ucp_sys.h"

namespace {

constexpr int kLookupRadius = 4;
constexpr int kNumTaps = 2 * kLookupRadius + 1;  // 9
constexpr int kGeoChannels = 28;
constexpr int kTotalGeoFeatCh = 2 * (kGeoChannels + 1) * kNumTaps;  // 522

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct ModelSlot {
  hbDNNHandle_t handle = nullptr;
  std::string name;
  std::vector<std::string> in_names;
  std::vector<std::string> out_names;
  std::vector<hbDNNTensor> in_tensors;
  std::vector<hbDNNTensor> out_tensors;
  std::unordered_map<std::string, int> in_idx;
  std::unordered_map<std::string, int> out_idx;
};

struct TimingOut {
  double preproc_ms = 0.0;
  double m1_ms = 0.0;
  double m2_ms = 0.0;
  double m3_lookup_ms = 0.0;
  double m3_bpu_ms = 0.0;
  double m4_ms = 0.0;
  double bpu_e2e_ms = 0.0;
  double total_e2e_ms = 0.0;
};

struct LoadTimingOut {
  double load_models_ms = 0.0;
  double alloc_mem_ms = 0.0;
  double total_init_ms = 0.0;
};

static bool props_compatible(const hbDNNTensorProperties &a,
                             const hbDNNTensorProperties &b,
                             const char *tag) {
  if (a.alignedByteSize != b.alignedByteSize || a.tensorType != b.tensorType ||
      a.validShape.numDimensions != b.validShape.numDimensions) {
    std::fprintf(stderr,
                 "[FFS_L1] Tensor mismatch on %s: bytes(%lld vs %lld) type(%d vs %d) ndim(%d vs %d)\n",
                 tag, (long long)a.alignedByteSize, (long long)b.alignedByteSize,
                 a.tensorType, b.tensorType, a.validShape.numDimensions,
                 b.validShape.numDimensions);
    return false;
  }
  for (int d = 0; d < a.validShape.numDimensions; ++d) {
    if (a.validShape.dimensionSize[d] != b.validShape.dimensionSize[d] ||
        a.stride[d] != b.stride[d]) {
      std::fprintf(stderr,
                   "[FFS_L1] Shape/stride mismatch on %s dim %d: (%d,%lld) vs (%d,%lld)\n",
                   tag, d, a.validShape.dimensionSize[d], (long long)a.stride[d],
                   b.validShape.dimensionSize[d], (long long)b.stride[d]);
      return false;
    }
  }
  return true;
}

static inline float get_tensor_scale(const hbDNNTensorProperties &p) {
  if (p.quantiType == SCALE && p.scale.scaleLen > 0 && p.scale.scaleData != nullptr) {
    return p.scale.scaleData[0];
  }
  return 1.0f;
}

static inline int32_t get_tensor_zp(const hbDNNTensorProperties &p) {
  if (p.quantiType == SCALE && p.scale.zeroPointLen > 0 && p.scale.zeroPointData != nullptr) {
    return p.scale.zeroPointData[0];
  }
  return 0;
}

// Fast fused BGR uint8 (HWC) -> NCHW FP32 ImageNet normalized (ARM64 NEON vld3q_u8 accelerated!)
static void fuse_bgr_to_nchw_norm(const uint8_t *__restrict bgr,
                                  float *__restrict dst,
                                  int pixels) {
  float *__restrict ch_r = dst;
  float *__restrict ch_g = dst + pixels;
  float *__restrict ch_b = dst + 2 * pixels;
  constexpr float kMeanR = 123.675f, kInvStdR = 1.0f / 58.395f;
  constexpr float kMeanG = 116.280f, kInvStdG = 1.0f / 57.120f;
  constexpr float kMeanB = 103.530f, kInvStdB = 1.0f / 57.375f;
  int i = 0;
#if FFS_HAS_NEON
  const float32x4_t v_mr = vdupq_n_f32(kMeanR), v_sr = vdupq_n_f32(kInvStdR);
  const float32x4_t v_mg = vdupq_n_f32(kMeanG), v_sg = vdupq_n_f32(kInvStdG);
  const float32x4_t v_mb = vdupq_n_f32(kMeanB), v_sb = vdupq_n_f32(kInvStdB);
  auto store8 = [](uint8x8_t u8, float32x4_t vm, float32x4_t vs, float *out) {
    uint16x8_t u16 = vmovl_u8(u8);
    float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
    float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));
    vst1q_f32(out + 0, vmulq_f32(vsubq_f32(f0, vm), vs));
    vst1q_f32(out + 4, vmulq_f32(vsubq_f32(f1, vm), vs));
  };
  for (; i + 16 <= pixels; i += 16) {
    uint8x16x3_t p = vld3q_u8(bgr + i * 3);
    store8(vget_low_u8(p.val[0]), v_mb, v_sb, ch_b + i);
    store8(vget_high_u8(p.val[0]), v_mb, v_sb, ch_b + i + 8);
    store8(vget_low_u8(p.val[1]), v_mg, v_sg, ch_g + i);
    store8(vget_high_u8(p.val[1]), v_mg, v_sg, ch_g + i + 8);
    store8(vget_low_u8(p.val[2]), v_mr, v_sr, ch_r + i);
    store8(vget_high_u8(p.val[2]), v_mr, v_sr, ch_r + i + 8);
  }
#endif
  for (; i < pixels; ++i) {
    const int base = i * 3;
    ch_b[i] = (static_cast<float>(bgr[base + 0]) - kMeanB) * kInvStdB;
    ch_g[i] = (static_cast<float>(bgr[base + 1]) - kMeanG) * kInvStdG;
    ch_r[i] = (static_cast<float>(bgr[base + 2]) - kMeanR) * kInvStdR;
  }
}

// Copy BGR uint8 (HWC) into BPU strided BGR tensor (handles both U8 and S8 if shifted, though U8 is standard)
static void copy_bgr_u8_strided(const uint8_t *__restrict src,
                                const hbDNNTensor &dst_t,
                                int H, int W) {
  uint8_t *dst = static_cast<uint8_t *>(dst_t.sysMem.virAddr);
  const auto &p = dst_t.properties;
  // Determine H, W, C strides for NHWC [1, H, W, 3] or NCHW [1, 3, H, W]
  if (p.validShape.dimensionSize[3] == 3) {
    const int64_t row_stride = p.stride[1];
    const int64_t col_stride = p.stride[2];
    if (row_stride == static_cast<int64_t>(W) * 3 && col_stride == 3) {
      std::memcpy(dst, src, static_cast<size_t>(H) * W * 3);
    } else if (col_stride == 3) {
      for (int y = 0; y < H; ++y) {
        std::memcpy(dst + y * row_stride, src + static_cast<size_t>(y) * W * 3, static_cast<size_t>(W) * 3);
      }
    } else {
      for (int y = 0; y < H; ++y) {
        uint8_t *drow = dst + y * row_stride;
        const uint8_t *srow = src + static_cast<size_t>(y) * W * 3;
        for (int x = 0; x < W; ++x) {
          drow[x * col_stride + 0] = srow[x * 3 + 0];
          drow[x * col_stride + 1] = srow[x * 3 + 1];
          drow[x * col_stride + 2] = srow[x * 3 + 2];
        }
      }
    }
  } else {
    // Fallback NCHW uint8 [1, 3, H, W]
    const int64_t c_stride = p.stride[1];
    const int64_t h_stride = p.stride[2];
    for (int y = 0; y < H; ++y) {
      const uint8_t *srow = src + static_cast<size_t>(y) * W * 3;
      uint8_t *db = dst + 0 * c_stride + y * h_stride;
      uint8_t *dg = dst + 1 * c_stride + y * h_stride;
      uint8_t *dr = dst + 2 * c_stride + y * h_stride;
      for (int x = 0; x < W; ++x) {
        db[x] = srow[x * 3 + 0];
        dg[x] = srow[x * 3 + 1];
        dr[x] = srow[x * 3 + 2];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// High-speed 1D 9-tap sparse linear lookup kernels (NEON-accelerated on ARM64)
// ---------------------------------------------------------------------------

static inline int8_t quant_round_s8(float v) {
  int32_t q = static_cast<int32_t>(std::lrintf(v));
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  return static_cast<int8_t>(q);
}

// Convert 10 elements starting at k0 into float[10] with exact zero-padding outside [0, L-1]
template <typename T>
static inline void load10_padded_f32(const T *__restrict row, int L, int k0, float *__restrict tmp) {
  for (int i = 0; i < 10; ++i) {
    int idx = k0 + i;
    tmp[i] = (idx >= 0 && idx < L) ? static_cast<float>(row[idx]) : 0.0f;
  }
}

// Core 9-tap interpolation from 10 contiguous floats -> 9 int8 outputs (with pre-multiplied scale weights sw0, sw1)
static inline void interp9_f32_to_s8(const float *__restrict src10,
                                     float sw0, float sw1,
                                     int8_t *__restrict dst9) {
#if FFS_HAS_NEON
  float32x4_t v0_a = vld1q_f32(src10 + 0);
  float32x4_t v1_a = vld1q_f32(src10 + 1);
  float32x4_t r_a = vmlaq_n_f32(vmulq_n_f32(v0_a, sw0), v1_a, sw1);
  int32x4_t q_a = vcvtnq_s32_f32(r_a);

  float32x4_t v0_b = vld1q_f32(src10 + 4);
  float32x4_t v1_b = vld1q_f32(src10 + 5);
  float32x4_t r_b = vmlaq_n_f32(vmulq_n_f32(v0_b, sw0), v1_b, sw1);
  int32x4_t q_b = vcvtnq_s32_f32(r_b);

  int16x8_t q16 = vcombine_s16(vqmovn_s32(q_a), vqmovn_s32(q_b));
  int8x8_t q8 = vqmovn_s16(q16);
  vst1_s8(dst9, q8);
  dst9[8] = quant_round_s8(src10[8] * sw0 + src10[9] * sw1);
#else
  for (int t = 0; t < 9; ++t) {
    dst9[t] = quant_round_s8(src10[t] * sw0 + src10[t + 1] * sw1);
  }
#endif
}

// Pure NEON fixed-point int16x8 -> int8x9 (zero float conversions; exact to <1e-4 LSB!)
template <int SHIFT>
static inline void interp9_s16_fixed_to_s8(const int16_t *__restrict src10,
                                           int16_t w0, int16_t w1,
                                           int8_t *__restrict dst9) {
#if FFS_HAS_NEON
  int16x4_t s0_a = vld1_s16(src10 + 0);
  int16x4_t s1_a = vld1_s16(src10 + 1);
  int32x4_t a_lo = vmlal_n_s16(vmull_n_s16(s0_a, w0), s1_a, w1);

  int16x4_t s0_b = vld1_s16(src10 + 4);
  int16x4_t s1_b = vld1_s16(src10 + 5);
  int32x4_t a_hi = vmlal_n_s16(vmull_n_s16(s0_b, w0), s1_b, w1);

  int16x8_t q16 = vcombine_s16(vqrshrn_n_s32(a_lo, SHIFT), vqrshrn_n_s32(a_hi, SHIFT));
  vst1_s8(dst9, vqmovn_s16(q16));
  int32_t last = static_cast<int32_t>(src10[8]) * w0 + static_cast<int32_t>(src10[9]) * w1;
  last = (last + (1 << (SHIFT - 1))) >> SHIFT;
  if (last < -128) last = -128;
  else if (last > 127) last = 127;
  dst9[8] = static_cast<int8_t>(last);
#else
  for (int t = 0; t < 9; ++t) {
    int32_t v = static_cast<int32_t>(src10[t]) * w0 + static_cast<int32_t>(src10[t + 1]) * w1;
    v = (v + (1 << (SHIFT - 1))) >> SHIFT;
    if (v < -128) v = -128;
    else if (v > 127) v = 127;
    dst9[t] = static_cast<int8_t>(v);
  }
#endif
}

template <int SHIFT>
static inline void interp9_s8_fixed_to_s8(const int8_t *__restrict src10,
                                          int16_t w0, int16_t w1,
                                          int8_t *__restrict dst9) {
#if FFS_HAS_NEON
  int16x8_t s0 = vmovl_s8(vld1_s8(src10 + 0));
  int16x8_t s1 = vmovl_s8(vld1_s8(src10 + 1));
  int32x4_t a_lo = vmlal_n_s16(vmull_n_s16(vget_low_s16(s0), w0), vget_low_s16(s1), w1);
  int32x4_t a_hi = vmlal_n_s16(vmull_n_s16(vget_high_s16(s0), w0), vget_high_s16(s1), w1);
  int16x8_t q16 = vcombine_s16(vqrshrn_n_s32(a_lo, SHIFT), vqrshrn_n_s32(a_hi, SHIFT));
  vst1_s8(dst9, vqmovn_s16(q16));
  int32_t last = static_cast<int32_t>(src10[8]) * w0 + static_cast<int32_t>(src10[9]) * w1;
  last = (last + (1 << (SHIFT - 1))) >> SHIFT;
  if (last < -128) last = -128;
  else if (last > 127) last = 127;
  dst9[8] = static_cast<int8_t>(last);
#else
  for (int t = 0; t < 9; ++t) {
    int32_t v = static_cast<int32_t>(src10[t]) * w0 + static_cast<int32_t>(src10[t + 1]) * w1;
    v = (v + (1 << (SHIFT - 1))) >> SHIFT;
    if (v < -128) v = -128;
    else if (v > 127) v = 127;
    dst9[t] = static_cast<int8_t>(v);
  }
#endif
}

// Fast float fallback for arbitrary scale ratios
static inline void interp9_s16_to_s8(const int16_t *__restrict src10,
                                     float sw0, float sw1,
                                     int8_t *__restrict dst9) {
#if FFS_HAS_NEON
  int16x4_t s0_a = vld1_s16(src10 + 0);
  int16x4_t s1_a = vld1_s16(src10 + 1);
  float32x4_t v0_a = vcvtq_f32_s32(vmovl_s16(s0_a));
  float32x4_t v1_a = vcvtq_f32_s32(vmovl_s16(s1_a));
  int32x4_t q_a = vcvtnq_s32_f32(vmlaq_n_f32(vmulq_n_f32(v0_a, sw0), v1_a, sw1));

  int16x4_t s0_b = vld1_s16(src10 + 4);
  int16x4_t s1_b = vld1_s16(src10 + 5);
  float32x4_t v0_b = vcvtq_f32_s32(vmovl_s16(s0_b));
  float32x4_t v1_b = vcvtq_f32_s32(vmovl_s16(s1_b));
  int32x4_t q_b = vcvtnq_s32_f32(vmlaq_n_f32(vmulq_n_f32(v0_b, sw0), v1_b, sw1));

  int16x8_t q16 = vcombine_s16(vqmovn_s32(q_a), vqmovn_s32(q_b));
  vst1_s8(dst9, vqmovn_s16(q16));
  dst9[8] = quant_round_s8(static_cast<float>(src10[8]) * sw0 + static_cast<float>(src10[9]) * sw1);
#else
  for (int t = 0; t < 9; ++t) {
    dst9[t] = quant_round_s8(static_cast<float>(src10[t]) * sw0 + static_cast<float>(src10[t + 1]) * sw1);
  }
#endif
}

static inline void interp9_s8_to_s8(const int8_t *__restrict src10,
                                    float sw0, float sw1,
                                    int8_t *__restrict dst9) {
#if FFS_HAS_NEON
  int16x8_t s0_16 = vmovl_s8(vld1_s8(src10 + 0));
  int16x8_t s1_16 = vmovl_s8(vld1_s8(src10 + 1));

  float32x4_t v0_a = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0_16)));
  float32x4_t v1_a = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1_16)));
  int32x4_t q_a = vcvtnq_s32_f32(vmlaq_n_f32(vmulq_n_f32(v0_a, sw0), v1_a, sw1));

  float32x4_t v0_b = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0_16)));
  float32x4_t v1_b = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1_16)));
  int32x4_t q_b = vcvtnq_s32_f32(vmlaq_n_f32(vmulq_n_f32(v0_b, sw0), v1_b, sw1));

  int16x8_t q16 = vcombine_s16(vqmovn_s32(q_a), vqmovn_s32(q_b));
  vst1_s8(dst9, vqmovn_s16(q16));
  dst9[8] = quant_round_s8(static_cast<float>(src10[8]) * sw0 + static_cast<float>(src10[9]) * sw1);
#else
  for (int t = 0; t < 9; ++t) {
    dst9[t] = quant_round_s8(static_cast<float>(src10[t]) * sw0 + static_cast<float>(src10[t + 1]) * sw1);
  }
#endif
}

static inline void interp9_f32_to_f32(const float *__restrict src10,
                                      float sw0, float sw1,
                                      float *__restrict dst9) {
#if FFS_HAS_NEON
  float32x4_t r_a = vmlaq_n_f32(vmulq_n_f32(vld1q_f32(src10 + 0), sw0), vld1q_f32(src10 + 1), sw1);
  float32x4_t r_b = vmlaq_n_f32(vmulq_n_f32(vld1q_f32(src10 + 4), sw0), vld1q_f32(src10 + 5), sw1);
  vst1q_f32(dst9 + 0, r_a);
  vst1q_f32(dst9 + 4, r_b);
  dst9[8] = src10[8] * sw0 + src10[9] * sw1;
#else
  for (int t = 0; t < 9; ++t) {
    dst9[t] = src10[t] * sw0 + src10[t + 1] * sw1;
  }
#endif
}

struct VolDesc {
  const uint8_t *base = nullptr;
  int32_t tensor_type = HB_DNN_TENSOR_TYPE_F32;
  int H = 0, W = 0, C = 0, L = 0;
  int64_t stride_y = 0, stride_x = 0, stride_c = 0;
  float scale = 1.0f;
};

static VolDesc make_vol_desc(const hbDNNTensor &t) {
  VolDesc d;
  d.base = static_cast<const uint8_t *>(t.sysMem.virAddr);
  d.tensor_type = t.properties.tensorType;
  d.H = t.properties.validShape.dimensionSize[0];
  d.W = t.properties.validShape.dimensionSize[1];
  d.C = t.properties.validShape.dimensionSize[2];
  d.L = t.properties.validShape.dimensionSize[3];
  d.stride_y = t.properties.stride[0];
  d.stride_x = t.properties.stride[1];
  d.stride_c = t.properties.stride[2];
  d.scale = get_tensor_scale(t.properties);
  return d;
}

static inline void lookup_vol_pixel_to_s8(const VolDesc &v, int y, int x,
                                          float u_base, float inv_dst_scale,
                                          int8_t *__restrict dst) {
  const float u0 = u_base - static_cast<float>(kLookupRadius);
  const int k0 = static_cast<int>(std::floor(u0));
  const int i0 = (k0 < 0) ? -k0 : 0;
  const int i1 = (k0 + 10 > v.L) ? (v.L - k0) : 10;
  if (i0 >= i1) {
    std::memset(dst, 0, static_cast<size_t>(v.C) * kNumTaps);
    return;
  }

  const float alpha = u0 - static_cast<float>(k0);
  const float ratio = v.scale * inv_dst_scale;
  const float sw0 = (1.0f - alpha) * ratio;
  const float sw1 = alpha * ratio;

  const uint8_t *pix_ptr = v.base + y * v.stride_y + x * v.stride_x;
  const bool interior = (i0 == 0 && i1 == 10);
  const int valid_len = i1 - i0;
  const int src_off = k0 + i0;

  if (v.tensor_type == HB_DNN_TENSOR_TYPE_S16) {
    if (ratio <= 1.95f) {
      const int16_t w0 = static_cast<int16_t>(std::lrintf(sw0 * 16384.0f));
      const int16_t w1 = static_cast<int16_t>(std::lrintf(sw1 * 16384.0f));
      if (interior) {
        for (int c = 0; c < v.C; ++c) {
          const int16_t *row = reinterpret_cast<const int16_t *>(pix_ptr + c * v.stride_c);
          interp9_s16_fixed_to_s8<14>(row + k0, w0, w1, dst + c * kNumTaps);
        }
      } else {
        int16_t tmp[10];
        for (int c = 0; c < v.C; ++c) {
          std::memset(tmp, 0, sizeof(tmp));
          const int16_t *row = reinterpret_cast<const int16_t *>(pix_ptr + c * v.stride_c);
          std::memcpy(tmp + i0, row + src_off, static_cast<size_t>(valid_len) * sizeof(int16_t));
          interp9_s16_fixed_to_s8<14>(tmp, w0, w1, dst + c * kNumTaps);
        }
      }
    } else if (ratio <= 15.9f) {
      const int16_t w0 = static_cast<int16_t>(std::lrintf(sw0 * 2048.0f));
      const int16_t w1 = static_cast<int16_t>(std::lrintf(sw1 * 2048.0f));
      if (interior) {
        for (int c = 0; c < v.C; ++c) {
          const int16_t *row = reinterpret_cast<const int16_t *>(pix_ptr + c * v.stride_c);
          interp9_s16_fixed_to_s8<11>(row + k0, w0, w1, dst + c * kNumTaps);
        }
      } else {
        int16_t tmp[10];
        for (int c = 0; c < v.C; ++c) {
          std::memset(tmp, 0, sizeof(tmp));
          const int16_t *row = reinterpret_cast<const int16_t *>(pix_ptr + c * v.stride_c);
          std::memcpy(tmp + i0, row + src_off, static_cast<size_t>(valid_len) * sizeof(int16_t));
          interp9_s16_fixed_to_s8<11>(tmp, w0, w1, dst + c * kNumTaps);
        }
      }
    } else {
      if (interior) {
        for (int c = 0; c < v.C; ++c) {
          const int16_t *row = reinterpret_cast<const int16_t *>(pix_ptr + c * v.stride_c);
          interp9_s16_to_s8(row + k0, sw0, sw1, dst + c * kNumTaps);
        }
      } else {
        int16_t tmp[10];
        for (int c = 0; c < v.C; ++c) {
          std::memset(tmp, 0, sizeof(tmp));
          const int16_t *row = reinterpret_cast<const int16_t *>(pix_ptr + c * v.stride_c);
          std::memcpy(tmp + i0, row + src_off, static_cast<size_t>(valid_len) * sizeof(int16_t));
          interp9_s16_to_s8(tmp, sw0, sw1, dst + c * kNumTaps);
        }
      }
    }
  } else if (v.tensor_type == HB_DNN_TENSOR_TYPE_S8) {
    if (ratio <= 1.95f) {
      const int16_t w0 = static_cast<int16_t>(std::lrintf(sw0 * 16384.0f));
      const int16_t w1 = static_cast<int16_t>(std::lrintf(sw1 * 16384.0f));
      if (interior) {
        for (int c = 0; c < v.C; ++c) {
          const int8_t *row = reinterpret_cast<const int8_t *>(pix_ptr + c * v.stride_c);
          interp9_s8_fixed_to_s8<14>(row + k0, w0, w1, dst + c * kNumTaps);
        }
      } else {
        int8_t tmp[10];
        for (int c = 0; c < v.C; ++c) {
          std::memset(tmp, 0, sizeof(tmp));
          const int8_t *row = reinterpret_cast<const int8_t *>(pix_ptr + c * v.stride_c);
          std::memcpy(tmp + i0, row + src_off, static_cast<size_t>(valid_len));
          interp9_s8_fixed_to_s8<14>(tmp, w0, w1, dst + c * kNumTaps);
        }
      }
    } else if (ratio <= 15.9f) {
      const int16_t w0 = static_cast<int16_t>(std::lrintf(sw0 * 2048.0f));
      const int16_t w1 = static_cast<int16_t>(std::lrintf(sw1 * 2048.0f));
      if (interior) {
        for (int c = 0; c < v.C; ++c) {
          const int8_t *row = reinterpret_cast<const int8_t *>(pix_ptr + c * v.stride_c);
          interp9_s8_fixed_to_s8<11>(row + k0, w0, w1, dst + c * kNumTaps);
        }
      } else {
        int8_t tmp[10];
        for (int c = 0; c < v.C; ++c) {
          std::memset(tmp, 0, sizeof(tmp));
          const int8_t *row = reinterpret_cast<const int8_t *>(pix_ptr + c * v.stride_c);
          std::memcpy(tmp + i0, row + src_off, static_cast<size_t>(valid_len));
          interp9_s8_fixed_to_s8<11>(tmp, w0, w1, dst + c * kNumTaps);
        }
      }
    } else {
      if (interior) {
        for (int c = 0; c < v.C; ++c) {
          const int8_t *row = reinterpret_cast<const int8_t *>(pix_ptr + c * v.stride_c);
          interp9_s8_to_s8(row + k0, sw0, sw1, dst + c * kNumTaps);
        }
      } else {
        int8_t tmp[10];
        for (int c = 0; c < v.C; ++c) {
          std::memset(tmp, 0, sizeof(tmp));
          const int8_t *row = reinterpret_cast<const int8_t *>(pix_ptr + c * v.stride_c);
          std::memcpy(tmp + i0, row + src_off, static_cast<size_t>(valid_len));
          interp9_s8_to_s8(tmp, sw0, sw1, dst + c * kNumTaps);
        }
      }
    }
  } else {
    // F32 volume
    if (interior) {
      for (int c = 0; c < v.C; ++c) {
        const float *row = reinterpret_cast<const float *>(pix_ptr + c * v.stride_c);
        interp9_f32_to_s8(row + k0, sw0, sw1, dst + c * kNumTaps);
      }
    } else {
      float tmp[10];
      for (int c = 0; c < v.C; ++c) {
        std::memset(tmp, 0, sizeof(tmp));
        const float *row = reinterpret_cast<const float *>(pix_ptr + c * v.stride_c);
        std::memcpy(tmp + i0, row + src_off, static_cast<size_t>(valid_len) * sizeof(float));
        interp9_f32_to_s8(tmp, sw0, sw1, dst + c * kNumTaps);
      }
    }
  }
}

static inline void lookup_vol_pixel_to_f32(const VolDesc &v, int y, int x,
                                           float u_base, float *__restrict dst) {
  const float u0 = u_base - static_cast<float>(kLookupRadius);
  const int k0 = static_cast<int>(std::floor(u0));
  const float alpha = u0 - static_cast<float>(k0);
  const float sw0 = (1.0f - alpha) * v.scale;
  const float sw1 = alpha * v.scale;

  const uint8_t *pix_ptr = v.base + y * v.stride_y + x * v.stride_x;
  const bool interior = (k0 >= 0 && k0 + 9 < v.L);
  float tmp[10];

  if (v.tensor_type == HB_DNN_TENSOR_TYPE_F32) {
    if (interior) {
      for (int c = 0; c < v.C; ++c) {
        const float *row = reinterpret_cast<const float *>(pix_ptr + c * v.stride_c);
        interp9_f32_to_f32(row + k0, sw0, sw1, dst + c * kNumTaps);
      }
    } else {
      for (int c = 0; c < v.C; ++c) {
        const float *row = reinterpret_cast<const float *>(pix_ptr + c * v.stride_c);
        load10_padded_f32(row, v.L, k0, tmp);
        interp9_f32_to_f32(tmp, sw0, sw1, dst + c * kNumTaps);
      }
    }
  } else if (v.tensor_type == HB_DNN_TENSOR_TYPE_S16) {
    for (int c = 0; c < v.C; ++c) {
      const int16_t *row = reinterpret_cast<const int16_t *>(pix_ptr + c * v.stride_c);
      load10_padded_f32(row, v.L, k0, tmp);
      interp9_f32_to_f32(tmp, sw0, sw1, dst + c * kNumTaps);
    }
  } else {
    for (int c = 0; c < v.C; ++c) {
      const int8_t *row = reinterpret_cast<const int8_t *>(pix_ptr + c * v.stride_c);
      load10_padded_f32(row, v.L, k0, tmp);
      interp9_f32_to_f32(tmp, sw0, sw1, dst + c * kNumTaps);
    }
  }
}

// ---------------------------------------------------------------------------
// Notail Direct Lookup from geo_vol_raw ([Dp, H4, W4, 28] NHWC S8/S16/F32)
// Computes BOTH lvl0 and exact 2-tap-averaged lvl1 on-the-fly in ARM NEON!
// ---------------------------------------------------------------------------
struct RawGeoDesc {
  const uint8_t *base = nullptr;
  int32_t tensor_type = HB_DNN_TENSOR_TYPE_S8;
  int Dp = 0, H = 0, W = 0;
  int64_t stride_d = 0, stride_y = 0, stride_x = 0, stride_c = 0;
  float scale = 1.0f;
  bool is_nhwc = true;
};

static RawGeoDesc make_raw_geo_desc(const hbDNNTensor &t) {
  RawGeoDesc r;
  r.base = static_cast<const uint8_t *>(t.sysMem.virAddr);
  r.tensor_type = t.properties.tensorType;
  r.Dp = t.properties.validShape.dimensionSize[0];
  if (t.properties.validShape.dimensionSize[3] == kGeoChannels) {
    r.is_nhwc = true;
    r.H = t.properties.validShape.dimensionSize[1];
    r.W = t.properties.validShape.dimensionSize[2];
    r.stride_d = t.properties.stride[0];
    r.stride_y = t.properties.stride[1];
    r.stride_x = t.properties.stride[2];
    r.stride_c = t.properties.stride[3];
  } else {
    r.is_nhwc = false;
    r.H = t.properties.validShape.dimensionSize[2];
    r.W = t.properties.validShape.dimensionSize[3];
    r.stride_d = t.properties.stride[0];
    r.stride_c = t.properties.stride[1];
    r.stride_y = t.properties.stride[2];
    r.stride_x = t.properties.stride[3];
  }
  r.scale = get_tensor_scale(t.properties);
  return r;
}

static inline void load28_s8_raw(const int8_t *__restrict src, int8_t *__restrict dst32) {
#if FFS_HAS_NEON
  int8x16_t lo = vld1q_s8(src);
  int8x16_t hi = vld1q_s8(src + 12);
  vst1q_s8(dst32, lo);
  vst1q_s8(dst32 + 12, hi);
#else
  std::memcpy(dst32, src, 28);
#endif
}

template <int SHIFT>
static inline void interp28_s8_fixed_to_s8(const int8_t *__restrict v0,
                                           const int8_t *__restrict v1,
                                           int16_t w0, int16_t w1,
                                           int8_t *__restrict out32) {
#if FFS_HAS_NEON
  // Process channels 0..15 and 12..27 (two 16-wide vectors cover all 28 channels cleanly!)
  auto do16 = [&](int off) {
    int8x16_t a0 = vld1q_s8(v0 + off);
    int8x16_t a1 = vld1q_s8(v1 + off);
    int16x8_t l0 = vmovl_s8(vget_low_s8(a0));
    int16x8_t l1 = vmovl_s8(vget_low_s8(a1));
    int16x8_t h0 = vmovl_s8(vget_high_s8(a0));
    int16x8_t h1 = vmovl_s8(vget_high_s8(a1));
    int32x4_t r0 = vmlal_n_s16(vmull_n_s16(vget_low_s16(l0), w0), vget_low_s16(l1), w1);
    int32x4_t r1 = vmlal_n_s16(vmull_n_s16(vget_high_s16(l0), w0), vget_high_s16(l1), w1);
    int32x4_t r2 = vmlal_n_s16(vmull_n_s16(vget_low_s16(h0), w0), vget_low_s16(h1), w1);
    int32x4_t r3 = vmlal_n_s16(vmull_n_s16(vget_high_s16(h0), w0), vget_high_s16(h1), w1);
    int8x8_t qlo = vqmovn_s16(vcombine_s16(vqrshrn_n_s32(r0, SHIFT), vqrshrn_n_s32(r1, SHIFT)));
    int8x8_t qhi = vqmovn_s16(vcombine_s16(vqrshrn_n_s32(r2, SHIFT), vqrshrn_n_s32(r3, SHIFT)));
    vst1q_s8(out32 + off, vcombine_s8(qlo, qhi));
  };
  do16(0);
  do16(12);
#else
  for (int c = 0; c < 28; ++c) {
    int32_t v = static_cast<int32_t>(v0[c]) * w0 + static_cast<int32_t>(v1[c]) * w1;
    v = (v + (1 << (SHIFT - 1))) >> SHIFT;
    if (v < -128) v = -128;
    else if (v > 127) v = 127;
    out32[c] = static_cast<int8_t>(v);
  }
#endif
}

template <int SHIFT>
static inline void interp28_s8_pair_fixed_to_s8(const int8_t *__restrict a0,
                                                const int8_t *__restrict a1,
                                                const int8_t *__restrict b0,
                                                const int8_t *__restrict b1,
                                                int16_t w0, int16_t w1,
                                                int8_t *__restrict out32) {
#if FFS_HAS_NEON
  auto do16 = [&](int off) {
    int8x16_t va0 = vld1q_s8(a0 + off);
    int8x16_t va1 = vld1q_s8(a1 + off);
    int8x16_t vb0 = vld1q_s8(b0 + off);
    int8x16_t vb1 = vld1q_s8(b1 + off);
    int16x8_t s0_lo = vaddl_s8(vget_low_s8(va0), vget_low_s8(va1));
    int16x8_t s1_lo = vaddl_s8(vget_low_s8(vb0), vget_low_s8(vb1));
    int16x8_t s0_hi = vaddl_s8(vget_high_s8(va0), vget_high_s8(va1));
    int16x8_t s1_hi = vaddl_s8(vget_high_s8(vb0), vget_high_s8(vb1));
    int32x4_t r0 = vmlal_n_s16(vmull_n_s16(vget_low_s16(s0_lo), w0), vget_low_s16(s1_lo), w1);
    int32x4_t r1 = vmlal_n_s16(vmull_n_s16(vget_high_s16(s0_lo), w0), vget_high_s16(s1_lo), w1);
    int32x4_t r2 = vmlal_n_s16(vmull_n_s16(vget_low_s16(s0_hi), w0), vget_low_s16(s1_hi), w1);
    int32x4_t r3 = vmlal_n_s16(vmull_n_s16(vget_high_s16(s0_hi), w0), vget_high_s16(s1_hi), w1);
    int8x8_t qlo = vqmovn_s16(vcombine_s16(vqrshrn_n_s32(r0, SHIFT), vqrshrn_n_s32(r1, SHIFT)));
    int8x8_t qhi = vqmovn_s16(vcombine_s16(vqrshrn_n_s32(r2, SHIFT), vqrshrn_n_s32(r3, SHIFT)));
    vst1q_s8(out32 + off, vcombine_s8(qlo, qhi));
  };
  do16(0);
  do16(12);
#else
  for (int c = 0; c < 28; ++c) {
    int32_t s0 = static_cast<int32_t>(a0[c]) + static_cast<int32_t>(a1[c]);
    int32_t s1 = static_cast<int32_t>(b0[c]) + static_cast<int32_t>(b1[c]);
    int32_t v = s0 * w0 + s1 * w1;
    v = (v + (1 << (SHIFT - 1))) >> SHIFT;
    if (v < -128) v = -128;
    else if (v > 127) v = 127;
    out32[c] = static_cast<int8_t>(v);
  }
#endif
}

static inline void transpose_9x28_to_28x9(const int8_t q[9][32], int8_t *__restrict dst) {
  for (int c = 0; c < 28; ++c) {
    int8_t *dc = dst + c * 9;
    dc[0] = q[0][c]; dc[1] = q[1][c]; dc[2] = q[2][c];
    dc[3] = q[3][c]; dc[4] = q[4][c]; dc[5] = q[5][c];
    dc[6] = q[6][c]; dc[7] = q[7][c]; dc[8] = q[8][c];
  }
}

static inline void lookup_raw_geo_pixel_to_s8(const RawGeoDesc &r, int y, int x,
                                              float d0, float inv_dst_scale,
                                              int8_t *__restrict dst_g0,
                                              int8_t *__restrict dst_g1) {
  const uint8_t *pix_base = r.base + y * r.stride_y + x * r.stride_x;
  const float ratio = r.scale * inv_dst_scale;

  const float u0 = d0 - static_cast<float>(kLookupRadius);
  const int k0 = static_cast<int>(std::floor(u0));
  const float alpha0 = u0 - static_cast<float>(k0);

  const float d1 = d0 * 0.5f;
  const float u1 = d1 - static_cast<float>(kLookupRadius);
  const int k1 = static_cast<int>(std::floor(u1));
  const float alpha1 = u1 - static_cast<float>(k1);
  const int L1 = r.Dp / 2;

  // Fast fused path for native BPU NHWC S8: g0's 10 planes [k0..k0+9] are ALWAYS a subset
  // of g1's 20 planes [2*k1..2*k1+19]! Load each plane ONCE (33% fewer DDR reads + L1 prefetch!).
  if (r.is_nhwc && r.tensor_type == HB_DNN_TENSOR_TYPE_S8) {
    const int d_base = 2 * k1;
    const int off0 = k0 - d_base;  // mathematically always in [4..5]
    const bool g1_any = !(k1 + 9 < 0 || k1 >= L1);
    const bool g0_any = !(k0 + 9 < 0 || k0 >= r.Dp);
    if (!g1_any && !g0_any) {
      std::memset(dst_g0, 0, kGeoChannels * kNumTaps);
      std::memset(dst_g1, 0, kGeoChannels * kNumTaps);
      return;
    }

    // Load 20 planes ONCE into L1 stack (640B) + prefetch next pixel's cache lines
    alignas(16) int8_t raw20[20][32];
    const bool do_pf = (x + 2 < r.W);
    const int64_t pf_off = 2 * r.stride_x;
    for (int i = 0; i < 20; ++i) {
      int d = d_base + i;
      if (d >= 0 && d < r.Dp) {
        const uint8_t *p = pix_base + d * r.stride_d;
        if (do_pf) __builtin_prefetch(p + pf_off, 0, 1);
        load28_s8_raw(reinterpret_cast<const int8_t *>(p), raw20[i]);
      } else {
        std::memset(raw20[i], 0, 32);
      }
    }

    // Compute g0 directly from L1-resident raw20[off0 .. off0+9]
    if (!g0_any) {
      std::memset(dst_g0, 0, kGeoChannels * kNumTaps);
    } else {
      const float sw0 = (1.0f - alpha0) * ratio;
      const float sw1 = alpha0 * ratio;
      alignas(16) int8_t q0[9][32];
      if (ratio <= 1.95f) {
        const int16_t w0 = static_cast<int16_t>(std::lrintf(sw0 * 16384.0f));
        const int16_t w1 = static_cast<int16_t>(std::lrintf(sw1 * 16384.0f));
        for (int t = 0; t < 9; ++t) interp28_s8_fixed_to_s8<14>(raw20[off0 + t], raw20[off0 + t + 1], w0, w1, q0[t]);
      } else if (ratio <= 15.9f) {
        const int16_t w0 = static_cast<int16_t>(std::lrintf(sw0 * 2048.0f));
        const int16_t w1 = static_cast<int16_t>(std::lrintf(sw1 * 2048.0f));
        for (int t = 0; t < 9; ++t) interp28_s8_fixed_to_s8<11>(raw20[off0 + t], raw20[off0 + t + 1], w0, w1, q0[t]);
      } else {
        for (int t = 0; t < 9; ++t) {
          for (int c = 0; c < 28; ++c) {
            q0[t][c] = quant_round_s8(raw20[off0 + t][c] * sw0 + raw20[off0 + t + 1][c] * sw1);
          }
        }
      }
      transpose_9x28_to_28x9(q0, dst_g0);
    }

    // Compute g1 directly from L1-resident raw20[2*t] + raw20[2*t+1]
    if (!g1_any) {
      std::memset(dst_g1, 0, kGeoChannels * kNumTaps);
    } else {
      const float ratio_half = 0.5f * ratio;
      const float sw0 = (1.0f - alpha1) * ratio_half;
      const float sw1 = alpha1 * ratio_half;
      alignas(16) int8_t q1[9][32];
      if (ratio_half <= 1.95f) {
        const int16_t w0 = static_cast<int16_t>(std::lrintf(sw0 * 16384.0f));
        const int16_t w1 = static_cast<int16_t>(std::lrintf(sw1 * 16384.0f));
        for (int t = 0; t < 9; ++t) {
          interp28_s8_pair_fixed_to_s8<14>(raw20[2 * t], raw20[2 * t + 1],
                                           raw20[2 * t + 2], raw20[2 * t + 3], w0, w1, q1[t]);
        }
      } else if (ratio_half <= 15.9f) {
        const int16_t w0 = static_cast<int16_t>(std::lrintf(sw0 * 2048.0f));
        const int16_t w1 = static_cast<int16_t>(std::lrintf(sw1 * 2048.0f));
        for (int t = 0; t < 9; ++t) {
          interp28_s8_pair_fixed_to_s8<11>(raw20[2 * t], raw20[2 * t + 1],
                                           raw20[2 * t + 2], raw20[2 * t + 3], w0, w1, q1[t]);
        }
      } else {
        for (int t = 0; t < 9; ++t) {
          for (int c = 0; c < 28; ++c) {
            float s0 = static_cast<float>(raw20[2 * t][c]) + static_cast<float>(raw20[2 * t + 1][c]);
            float s1 = static_cast<float>(raw20[2 * t + 2][c]) + static_cast<float>(raw20[2 * t + 3][c]);
            q1[t][c] = quant_round_s8(s0 * sw0 + s1 * sw1);
          }
        }
      }
      transpose_9x28_to_28x9(q1, dst_g1);
    }
    return;
  }

  // Generic fallback (S16 / F32 / NCHW)
  {
    const float sw0 = (1.0f - alpha0) * ratio;
    const float sw1 = alpha0 * ratio;
    if (k0 + 9 < 0 || k0 >= r.Dp) {
      std::memset(dst_g0, 0, kGeoChannels * kNumTaps);
    } else {
      float tmp[10];
      for (int c = 0; c < kGeoChannels; ++c) {
        for (int t = 0; t < 10; ++t) {
          int d = k0 + t;
          if (d >= 0 && d < r.Dp) {
            const uint8_t *p = pix_base + d * r.stride_d + c * r.stride_c;
            if (r.tensor_type == HB_DNN_TENSOR_TYPE_S8) tmp[t] = static_cast<float>(*reinterpret_cast<const int8_t *>(p));
            else if (r.tensor_type == HB_DNN_TENSOR_TYPE_S16) tmp[t] = static_cast<float>(*reinterpret_cast<const int16_t *>(p));
            else tmp[t] = *reinterpret_cast<const float *>(p);
          } else {
            tmp[t] = 0.0f;
          }
        }
        interp9_f32_to_s8(tmp, sw0, sw1, dst_g0 + c * kNumTaps);
      }
    }
  }
  {
    const float ratio_half = 0.5f * ratio;
    const float sw0 = (1.0f - alpha1) * ratio_half;
    const float sw1 = alpha1 * ratio_half;
    if (k1 + 9 < 0 || k1 >= L1) {
      std::memset(dst_g1, 0, kGeoChannels * kNumTaps);
    } else {
      float tmp[10];
      for (int c = 0; c < kGeoChannels; ++c) {
        for (int t = 0; t < 10; ++t) {
          int j = k1 + t;
          if (j >= 0 && j < L1) {
            const uint8_t *p0 = pix_base + (2 * j) * r.stride_d + c * r.stride_c;
            const uint8_t *p1 = pix_base + (2 * j + 1) * r.stride_d + c * r.stride_c;
            if (r.tensor_type == HB_DNN_TENSOR_TYPE_S8) {
              tmp[t] = static_cast<float>(*reinterpret_cast<const int8_t *>(p0)) +
                       static_cast<float>(*reinterpret_cast<const int8_t *>(p1));
            } else if (r.tensor_type == HB_DNN_TENSOR_TYPE_S16) {
              tmp[t] = static_cast<float>(*reinterpret_cast<const int16_t *>(p0)) +
                       static_cast<float>(*reinterpret_cast<const int16_t *>(p1));
            } else {
              tmp[t] = *reinterpret_cast<const float *>(p0) + *reinterpret_cast<const float *>(p1);
            }
          } else {
            tmp[t] = 0.0f;
          }
        }
        interp9_f32_to_s8(tmp, sw0, sw1, dst_g1 + c * kNumTaps);
      }
    }
  }
}

// Compute init_corr_lvl1 (2-tap exact avg of init_corr_lvl0) on-the-fly
static inline void lookup_corr_lvl1_to_s8(const VolDesc &c0, int y, int x,
                                          float x1, float inv_dst_scale,
                                          int8_t *__restrict dst) {
  const float u0 = x1 - static_cast<float>(kLookupRadius);
  const int k0 = static_cast<int>(std::floor(u0));
  const int L1 = c0.L / 2;
  if (k0 + 9 < 0 || k0 >= L1) {
    std::memset(dst, 0, kNumTaps);
    return;
  }
  const float alpha = u0 - static_cast<float>(k0);
  const float ratio_half = 0.5f * c0.scale * inv_dst_scale;
  const float sw0 = (1.0f - alpha) * ratio_half;
  const float sw1 = alpha * ratio_half;
  const uint8_t *row_ptr = c0.base + y * c0.stride_y + x * c0.stride_x;

  if (c0.tensor_type == HB_DNN_TENSOR_TYPE_S8) {
    const int8_t *row = reinterpret_cast<const int8_t *>(row_ptr);
    int16_t sum10[10];
    for (int t = 0; t < 10; ++t) {
      int j = k0 + t;
      sum10[t] = (j >= 0 && j < L1) ? (static_cast<int16_t>(row[2 * j]) + static_cast<int16_t>(row[2 * j + 1])) : 0;
    }
    if (ratio_half <= 1.95f) {
      interp9_s16_fixed_to_s8<14>(sum10, static_cast<int16_t>(std::lrintf(sw0 * 16384.0f)),
                                  static_cast<int16_t>(std::lrintf(sw1 * 16384.0f)), dst);
    } else if (ratio_half <= 15.9f) {
      interp9_s16_fixed_to_s8<11>(sum10, static_cast<int16_t>(std::lrintf(sw0 * 2048.0f)),
                                  static_cast<int16_t>(std::lrintf(sw1 * 2048.0f)), dst);
    } else {
      interp9_s16_to_s8(sum10, sw0, sw1, dst);
    }
  } else {
    float tmp[10];
    for (int t = 0; t < 10; ++t) {
      int j = k0 + t;
      if (j >= 0 && j < L1) {
        if (c0.tensor_type == HB_DNN_TENSOR_TYPE_S16) {
          const int16_t *row = reinterpret_cast<const int16_t *>(row_ptr);
          tmp[t] = static_cast<float>(row[2 * j]) + static_cast<float>(row[2 * j + 1]);
        } else {
          const float *row = reinterpret_cast<const float *>(row_ptr);
          tmp[t] = row[2 * j] + row[2 * j + 1];
        }
      } else {
        tmp[t] = 0.0f;
      }
    }
    interp9_f32_to_s8(tmp, sw0, sw1, dst);
  }
}

// FP32 Notail Direct Lookup from geo_vol_raw ([Dp, 28, H4, W4] or [Dp, H4, W4, 28]) -> FP32 geo_feat
static inline void lookup_raw_geo_pixel_to_f32(const RawGeoDesc &r, int y, int x,
                                               float d0,
                                               float *__restrict dst_g0,
                                               float *__restrict dst_g1) {
  const float u0 = d0 - static_cast<float>(kLookupRadius);
  const int k0 = static_cast<int>(std::floor(u0));
  const float alpha0 = u0 - static_cast<float>(k0);

  const float d1 = d0 * 0.5f;
  const float u1 = d1 - static_cast<float>(kLookupRadius);
  const int k1 = static_cast<int>(std::floor(u1));
  const float alpha1 = u1 - static_cast<float>(k1);
  const int L1 = r.Dp / 2;

  const uint8_t *pix_base = r.base + y * r.stride_y + x * r.stride_x;

  // lvl0
  {
    const float sw0 = (1.0f - alpha0) * r.scale;
    const float sw1 = alpha0 * r.scale;
    if (k0 + 9 < 0 || k0 >= r.Dp) {
      std::memset(dst_g0, 0, kGeoChannels * kNumTaps * sizeof(float));
    } else {
      float tmp[10];
      for (int c = 0; c < kGeoChannels; ++c) {
        for (int t = 0; t < 10; ++t) {
          int d = k0 + t;
          if (d >= 0 && d < r.Dp) {
            const uint8_t *p = pix_base + d * r.stride_d + c * r.stride_c;
            if (r.tensor_type == HB_DNN_TENSOR_TYPE_S8) tmp[t] = static_cast<float>(*reinterpret_cast<const int8_t *>(p));
            else if (r.tensor_type == HB_DNN_TENSOR_TYPE_S16) tmp[t] = static_cast<float>(*reinterpret_cast<const int16_t *>(p));
            else tmp[t] = *reinterpret_cast<const float *>(p);
          } else {
            tmp[t] = 0.0f;
          }
        }
        interp9_f32_to_f32(tmp, sw0, sw1, dst_g0 + c * kNumTaps);
      }
    }
  }
  // lvl1 (exact 2-tap average of lvl0)
  {
    const float sw0 = (1.0f - alpha1) * 0.5f * r.scale;
    const float sw1 = alpha1 * 0.5f * r.scale;
    if (k1 + 9 < 0 || k1 >= L1) {
      std::memset(dst_g1, 0, kGeoChannels * kNumTaps * sizeof(float));
    } else {
      float tmp[10];
      for (int c = 0; c < kGeoChannels; ++c) {
        for (int t = 0; t < 10; ++t) {
          int j = k1 + t;
          if (j >= 0 && j < L1) {
            const uint8_t *p0 = pix_base + (2 * j) * r.stride_d + c * r.stride_c;
            const uint8_t *p1 = pix_base + (2 * j + 1) * r.stride_d + c * r.stride_c;
            if (r.tensor_type == HB_DNN_TENSOR_TYPE_S8) {
              tmp[t] = static_cast<float>(*reinterpret_cast<const int8_t *>(p0)) +
                       static_cast<float>(*reinterpret_cast<const int8_t *>(p1));
            } else if (r.tensor_type == HB_DNN_TENSOR_TYPE_S16) {
              tmp[t] = static_cast<float>(*reinterpret_cast<const int16_t *>(p0)) +
                       static_cast<float>(*reinterpret_cast<const int16_t *>(p1));
            } else {
              tmp[t] = *reinterpret_cast<const float *>(p0) + *reinterpret_cast<const float *>(p1);
            }
          } else {
            tmp[t] = 0.0f;
          }
        }
        interp9_f32_to_f32(tmp, sw0, sw1, dst_g1 + c * kNumTaps);
      }
    }
  }
}

static inline void lookup_corr_lvl1_to_f32(const VolDesc &c0, int y, int x,
                                           float x1, float *__restrict dst) {
  const float u0 = x1 - static_cast<float>(kLookupRadius);
  const int k0 = static_cast<int>(std::floor(u0));
  const int L1 = c0.L / 2;
  if (k0 + 9 < 0 || k0 >= L1) {
    std::memset(dst, 0, kNumTaps * sizeof(float));
    return;
  }
  const float alpha = u0 - static_cast<float>(k0);
  const float sw0 = (1.0f - alpha) * 0.5f * c0.scale;
  const float sw1 = alpha * 0.5f * c0.scale;
  const uint8_t *row_ptr = c0.base + y * c0.stride_y + x * c0.stride_x;
  float tmp[10];
  for (int t = 0; t < 10; ++t) {
    int j = k0 + t;
    if (j >= 0 && j < L1) {
      if (c0.tensor_type == HB_DNN_TENSOR_TYPE_S8) {
        const int8_t *row = reinterpret_cast<const int8_t *>(row_ptr);
        tmp[t] = static_cast<float>(row[2 * j]) + static_cast<float>(row[2 * j + 1]);
      } else if (c0.tensor_type == HB_DNN_TENSOR_TYPE_S16) {
        const int16_t *row = reinterpret_cast<const int16_t *>(row_ptr);
        tmp[t] = static_cast<float>(row[2 * j]) + static_cast<float>(row[2 * j + 1]);
      } else {
        const float *row = reinterpret_cast<const float *>(row_ptr);
        tmp[t] = row[2 * j] + row[2 * j + 1];
      }
    } else {
      tmp[t] = 0.0f;
    }
  }
  interp9_f32_to_f32(tmp, sw0, sw1, dst);
}

// ---------------------------------------------------------------------------
// Low-latency Persistent Thread Pool (6 threads on 6x Cortex-A78AE)
// ---------------------------------------------------------------------------
struct LookupJob {
  VolDesc g0, g1, c0, c1;
  RawGeoDesc raw_geo;
  bool notail_mode = false;
  float *packed_geo = nullptr;  // Optional [H4, 28, W4, Dp] FP32 pre-transposed geo_vol_raw (1x/frame)
  int task_kind = 0;            // 0 = lookup, 1 = pretranspose_raw_geo
  const uint8_t *disp_base = nullptr;
  int64_t disp_stride_y = 0;
  uint8_t *gf_base = nullptr;
  int64_t gf_stride_0 = 0;  // NHWC: stride_y; NCHW: stride_c
  int64_t gf_stride_1 = 0;  // NHWC: stride_x; NCHW: stride_y
  int64_t gf_stride_2 = 0;  // NCHW: stride_x
  float inv_dst_scale = 1.0f;
  int H4 = 0, W4 = 0;
  bool dst_nhwc_s8 = true;
};

// 1x/frame parallel L1-tiled pre-transpose:
//   NCHW FP32 geo_vol_raw [Dp, 28, H4, W4] -> packed_geo [H4, 28, W4, Dp]
// Eliminates 4KB cache-set aliasing on Tier B (stride_c = 49152B = 12*4KB) & unlocks contiguous NEON reads!
static void run_pretranspose_raw_geo(const LookupJob &job, int y_begin, int y_end) {
  const RawGeoDesc &r = job.raw_geo;
  const int W4 = job.W4;
  const int Dp = r.Dp;
  std::vector<float> l1_buf(static_cast<size_t>(Dp) * W4);
  const size_t row_bytes = static_cast<size_t>(W4) * sizeof(float);

  for (int y = y_begin; y < y_end; ++y) {
    const uint8_t *y_base = r.base + y * r.stride_y;
    for (int c = 0; c < kGeoChannels; ++c) {
      const uint8_t *yc_base = y_base + c * r.stride_c;
      // 1. Sequential per-depth copy into L1D buffer [Dp, W4]
      for (int d = 0; d < Dp; ++d) {
        std::memcpy(l1_buf.data() + static_cast<size_t>(d) * W4, yc_base + d * r.stride_d, row_bytes);
      }
      // 2. 4x4 NEON block transpose [Dp, W4] -> [W4, Dp] contiguous write
      float *dst = job.packed_geo + (static_cast<size_t>(y) * kGeoChannels + c) * W4 * Dp;
#if FFS_HAS_NEON
      const int D4 = Dp & ~3;
      const int W4_4 = W4 & ~3;
      for (int x = 0; x < W4_4; x += 4) {
        float *dx0 = dst + static_cast<size_t>(x + 0) * Dp;
        float *dx1 = dst + static_cast<size_t>(x + 1) * Dp;
        float *dx2 = dst + static_cast<size_t>(x + 2) * Dp;
        float *dx3 = dst + static_cast<size_t>(x + 3) * Dp;
        for (int d = 0; d < D4; d += 4) {
          float32x4_t r0 = vld1q_f32(l1_buf.data() + static_cast<size_t>(d + 0) * W4 + x);
          float32x4_t r1 = vld1q_f32(l1_buf.data() + static_cast<size_t>(d + 1) * W4 + x);
          float32x4_t r2 = vld1q_f32(l1_buf.data() + static_cast<size_t>(d + 2) * W4 + x);
          float32x4_t r3 = vld1q_f32(l1_buf.data() + static_cast<size_t>(d + 3) * W4 + x);
          float32x4_t t0 = vtrn1q_f32(r0, r1);
          float32x4_t t1 = vtrn2q_f32(r0, r1);
          float32x4_t t2 = vtrn1q_f32(r2, r3);
          float32x4_t t3 = vtrn2q_f32(r2, r3);
          vst1q_f32(dx0 + d, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
          vst1q_f32(dx1 + d, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
          vst1q_f32(dx2 + d, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
          vst1q_f32(dx3 + d, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
        }
        for (int d = D4; d < Dp; ++d) {
          dx0[d] = l1_buf[static_cast<size_t>(d) * W4 + x + 0];
          dx1[d] = l1_buf[static_cast<size_t>(d) * W4 + x + 1];
          dx2[d] = l1_buf[static_cast<size_t>(d) * W4 + x + 2];
          dx3[d] = l1_buf[static_cast<size_t>(d) * W4 + x + 3];
        }
      }
      for (int x = W4_4; x < W4; ++x) {
        float *dx = dst + static_cast<size_t>(x) * Dp;
        for (int d = 0; d < Dp; ++d) dx[d] = l1_buf[static_cast<size_t>(d) * W4 + x];
      }
#else
      for (int x = 0; x < W4; ++x) {
        float *dx = dst + static_cast<size_t>(x) * Dp;
        for (int d = 0; d < Dp; ++d) dx[d] = l1_buf[static_cast<size_t>(d) * W4 + x];
      }
#endif
    }
  }
}

// Fast channel-outer NCHW FP32 lookup from pre-transposed packed_geo [H4, 28, W4, Dp] + c0 [H4, W4, 1, W4]
// 100% L1D contiguous reads + 100% contiguous W4*4B streaming writes per channel (zero scatter, bit-exact!)
static void run_lookup_rows_packed_f32(const LookupJob &job, int y_begin, int y_end) {
  const int W4 = job.W4;
  const int Dp = job.raw_geo.Dp;
  const int L1 = Dp / 2;
  const float r_scale = job.raw_geo.scale;
  const float r_scale_half = 0.5f * r_scale;
  const VolDesc &c0 = job.c0;
  const int C0L = c0.L;
  const int C0L1 = C0L / 2;
  const float c_scale = c0.scale;
  const float c_scale_half = 0.5f * c_scale;
  const size_t row_bytes = static_cast<size_t>(W4) * sizeof(float);

  constexpr int kMaxW = 256;
  int k0_arr[kMaxW], k1_arr[kMaxW], ck0_arr[kMaxW], ck1_arr[kMaxW];
  float sw0_0[kMaxW], sw1_0[kMaxW], sw0_1[kMaxW], sw1_1[kMaxW];
  float csw0_0[kMaxW], csw1_0[kMaxW], csw0_1[kMaxW], csw1_1[kMaxW];
  alignas(64) float out0[kNumTaps][kMaxW];
  alignas(64) float out1[kNumTaps][kMaxW];
  float tmp10[10], tap9[kNumTaps];

  for (int y = y_begin; y < y_end; ++y) {
    const float *disp_row = reinterpret_cast<const float *>(job.disp_base + y * job.disp_stride_y);
    const int64_t y_off = y * job.gf_stride_1;

    // 1. Precompute per-x coordinates & linear weights once per row
    for (int x = 0; x < W4; ++x) {
      const float d0 = disp_row[x];
      const float u0 = d0 - static_cast<float>(kLookupRadius);
      const int k0 = static_cast<int>(std::floor(u0));
      const float a0 = u0 - static_cast<float>(k0);
      k0_arr[x] = k0;
      sw0_0[x] = (1.0f - a0) * r_scale;
      sw1_0[x] = a0 * r_scale;

      const float d1 = d0 * 0.5f;
      const float u1 = d1 - static_cast<float>(kLookupRadius);
      const int k1 = static_cast<int>(std::floor(u1));
      const float a1 = u1 - static_cast<float>(k1);
      k1_arr[x] = k1;
      sw0_1[x] = (1.0f - a1) * r_scale_half;
      sw1_1[x] = a1 * r_scale_half;

      const float x0 = static_cast<float>(x) - d0;
      const float cu0 = x0 - static_cast<float>(kLookupRadius);
      const int ck0 = static_cast<int>(std::floor(cu0));
      const float ca0 = cu0 - static_cast<float>(ck0);
      ck0_arr[x] = ck0;
      csw0_0[x] = (1.0f - ca0) * c_scale;
      csw1_0[x] = ca0 * c_scale;

      const float x1 = x0 * 0.5f;
      const float cu1 = x1 - static_cast<float>(kLookupRadius);
      const int ck1 = static_cast<int>(std::floor(cu1));
      const float ca1 = cu1 - static_cast<float>(ck1);
      ck1_arr[x] = ck1;
      csw0_1[x] = (1.0f - ca1) * c_scale_half;
      csw1_1[x] = ca1 * c_scale_half;
    }

    // 2. Channel-outer geo lookup (28 channels, lvl0 + lvl1 simultaneously)
    for (int c = 0; c < kGeoChannels; ++c) {
      const float *yc_base = job.packed_geo + (static_cast<size_t>(y) * kGeoChannels + c) * W4 * Dp;
      for (int x = 0; x < W4; ++x) {
        const float *row = yc_base + static_cast<size_t>(x) * Dp;
        // lvl0
        const int k0 = k0_arr[x];
        if (k0 >= 0 && k0 + 9 < Dp) {
          interp9_f32_to_f32(row + k0, sw0_0[x], sw1_0[x], tap9);
        } else if (k0 + 9 < 0 || k0 >= Dp) {
          std::memset(tap9, 0, sizeof(tap9));
        } else {
          load10_padded_f32(row, Dp, k0, tmp10);
          interp9_f32_to_f32(tmp10, sw0_0[x], sw1_0[x], tap9);
        }
        for (int t = 0; t < kNumTaps; ++t) out0[t][x] = tap9[t];

        // lvl1 (exact 2-tap sum of lvl0)
        const int k1 = k1_arr[x];
        if (k1 >= 0 && k1 + 9 < L1) {
          const float *p = row + 2 * k1;
#if FFS_HAS_NEON
          float32x4x2_t v0 = vld2q_f32(p);
          float32x4x2_t v1 = vld2q_f32(p + 8);
          vst1q_f32(tmp10 + 0, vaddq_f32(v0.val[0], v0.val[1]));
          vst1q_f32(tmp10 + 4, vaddq_f32(v1.val[0], v1.val[1]));
          tmp10[8] = p[16] + p[17];
          tmp10[9] = p[18] + p[19];
#else
          for (int t = 0; t < 10; ++t) tmp10[t] = p[2 * t] + p[2 * t + 1];
#endif
          interp9_f32_to_f32(tmp10, sw0_1[x], sw1_1[x], tap9);
        } else if (k1 + 9 < 0 || k1 >= L1) {
          std::memset(tap9, 0, sizeof(tap9));
        } else {
          for (int t = 0; t < 10; ++t) {
            int j = k1 + t;
            tmp10[t] = (j >= 0 && j < L1) ? (row[2 * j] + row[2 * j + 1]) : 0.0f;
          }
          interp9_f32_to_f32(tmp10, sw0_1[x], sw1_1[x], tap9);
        }
        for (int t = 0; t < kNumTaps; ++t) out1[t][x] = tap9[t];
      }
      // Stream contiguous W4*4B rows straight to NCHW geo_feat
      const int ch0_base = c * kNumTaps;
      const int ch1_base = 261 + c * kNumTaps;
      for (int t = 0; t < kNumTaps; ++t) {
        std::memcpy(job.gf_base + (ch0_base + t) * job.gf_stride_0 + y_off, out0[t], row_bytes);
        std::memcpy(job.gf_base + (ch1_base + t) * job.gf_stride_0 + y_off, out1[t], row_bytes);
      }
    }

    // 3. init_corr_lvl0 (ch 252..260) & init_corr_lvl1 (ch 513..521)
    const uint8_t *c0_y_base = c0.base + y * c0.stride_y;
    for (int x = 0; x < W4; ++x) {
      const float *crow = reinterpret_cast<const float *>(c0_y_base + x * c0.stride_x);
      const int ck0 = ck0_arr[x];
      if (ck0 >= 0 && ck0 + 9 < C0L) {
        interp9_f32_to_f32(crow + ck0, csw0_0[x], csw1_0[x], tap9);
      } else if (ck0 + 9 < 0 || ck0 >= C0L) {
        std::memset(tap9, 0, sizeof(tap9));
      } else {
        load10_padded_f32(crow, C0L, ck0, tmp10);
        interp9_f32_to_f32(tmp10, csw0_0[x], csw1_0[x], tap9);
      }
      for (int t = 0; t < kNumTaps; ++t) out0[t][x] = tap9[t];

      const int ck1 = ck1_arr[x];
      if (ck1 >= 0 && ck1 + 9 < C0L1) {
        const float *p = crow + 2 * ck1;
#if FFS_HAS_NEON
        float32x4x2_t v0 = vld2q_f32(p);
        float32x4x2_t v1 = vld2q_f32(p + 8);
        vst1q_f32(tmp10 + 0, vaddq_f32(v0.val[0], v0.val[1]));
        vst1q_f32(tmp10 + 4, vaddq_f32(v1.val[0], v1.val[1]));
        tmp10[8] = p[16] + p[17];
        tmp10[9] = p[18] + p[19];
#else
        for (int t = 0; t < 10; ++t) tmp10[t] = p[2 * t] + p[2 * t + 1];
#endif
        interp9_f32_to_f32(tmp10, csw0_1[x], csw1_1[x], tap9);
      } else if (ck1 + 9 < 0 || ck1 >= C0L1) {
        std::memset(tap9, 0, sizeof(tap9));
      } else {
        for (int t = 0; t < 10; ++t) {
          int j = ck1 + t;
          tmp10[t] = (j >= 0 && j < C0L1) ? (crow[2 * j] + crow[2 * j + 1]) : 0.0f;
        }
        interp9_f32_to_f32(tmp10, csw0_1[x], csw1_1[x], tap9);
      }
      for (int t = 0; t < kNumTaps; ++t) out1[t][x] = tap9[t];
    }
    for (int t = 0; t < kNumTaps; ++t) {
      std::memcpy(job.gf_base + (252 + t) * job.gf_stride_0 + y_off, out0[t], row_bytes);
      std::memcpy(job.gf_base + (513 + t) * job.gf_stride_0 + y_off, out1[t], row_bytes);
    }
  }
}

static void run_lookup_rows(const LookupJob &job, int y_begin, int y_end) {
  const int W4 = job.W4;
  if (job.dst_nhwc_s8) {
    if (job.notail_mode) {
      for (int y = y_begin; y < y_end; ++y) {
        const float *disp_row = reinterpret_cast<const float *>(job.disp_base + y * job.disp_stride_y);
        uint8_t *dst_row = job.gf_base + y * job.gf_stride_0;
        for (int x = 0; x < W4; ++x) {
          const float d0 = disp_row[x];
          const float x0 = static_cast<float>(x) - d0;
          const float x1 = x0 * 0.5f;
          int8_t *dst = reinterpret_cast<int8_t *>(dst_row + x * job.gf_stride_1);
          lookup_raw_geo_pixel_to_s8(job.raw_geo, y, x, d0, job.inv_dst_scale, dst + 0, dst + 261);
          lookup_vol_pixel_to_s8(job.c0, y, x, x0, job.inv_dst_scale, dst + 252);
          lookup_corr_lvl1_to_s8(job.c0, y, x, x1, job.inv_dst_scale, dst + 513);
        }
      }
    } else {
      for (int y = y_begin; y < y_end; ++y) {
        const float *disp_row = reinterpret_cast<const float *>(job.disp_base + y * job.disp_stride_y);
        uint8_t *dst_row = job.gf_base + y * job.gf_stride_0;
        for (int x = 0; x < W4; ++x) {
          const float d0 = disp_row[x];
          const float d1 = d0 * 0.5f;
          const float x0 = static_cast<float>(x) - d0;
          const float x1 = x0 * 0.5f;
          int8_t *dst = reinterpret_cast<int8_t *>(dst_row + x * job.gf_stride_1);
          lookup_vol_pixel_to_s8(job.g0, y, x, d0, job.inv_dst_scale, dst + 0);
          lookup_vol_pixel_to_s8(job.c0, y, x, x0, job.inv_dst_scale, dst + 252);
          lookup_vol_pixel_to_s8(job.g1, y, x, d1, job.inv_dst_scale, dst + 261);
          lookup_vol_pixel_to_s8(job.c1, y, x, x1, job.inv_dst_scale, dst + 513);
        }
      }
    }
  } else if (job.notail_mode && job.packed_geo != nullptr &&
             job.gf_stride_2 == static_cast<int64_t>(sizeof(float)) &&
             job.c0.tensor_type == HB_DNN_TENSOR_TYPE_F32 && job.W4 <= 256) {
    run_lookup_rows_packed_f32(job, y_begin, y_end);
  } else {
    constexpr int kTileX = 16;
    alignas(64) float tile_buf[kTotalGeoFeatCh * kTileX];  // 33.4 KB (fits in L1D!)
    float pix_buf[kTotalGeoFeatCh];
    for (int y = y_begin; y < y_end; ++y) {
      const float *disp_row = reinterpret_cast<const float *>(job.disp_base + y * job.disp_stride_y);
      const int64_t y_off = y * job.gf_stride_1;
      for (int x0 = 0; x0 < W4; x0 += kTileX) {
        const int x_end = std::min(x0 + kTileX, W4);
        const int nx = x_end - x0;
        for (int xi = 0; xi < nx; ++xi) {
          const int x = x0 + xi;
          const float d0 = disp_row[x];
          const float u_x0 = static_cast<float>(x) - d0;
          const float u_x1 = u_x0 * 0.5f;
          if (job.notail_mode) {
            lookup_raw_geo_pixel_to_f32(job.raw_geo, y, x, d0, pix_buf + 0, pix_buf + 261);
            lookup_vol_pixel_to_f32(job.c0, y, x, u_x0, pix_buf + 252);
            lookup_corr_lvl1_to_f32(job.c0, y, x, u_x1, pix_buf + 513);
          } else {
            const float d1 = d0 * 0.5f;
            lookup_vol_pixel_to_f32(job.g0, y, x, d0, pix_buf + 0);
            lookup_vol_pixel_to_f32(job.c0, y, x, u_x0, pix_buf + 252);
            lookup_vol_pixel_to_f32(job.g1, y, x, d1, pix_buf + 261);
            lookup_vol_pixel_to_f32(job.c1, y, x, u_x1, pix_buf + 513);
          }
          for (int ch = 0; ch < kTotalGeoFeatCh; ++ch) {
            tile_buf[ch * kTileX + xi] = pix_buf[ch];
          }
        }
        const int64_t yx0_off = y_off + x0 * job.gf_stride_2;
        if (job.gf_stride_2 == static_cast<int64_t>(sizeof(float))) {
          const size_t nbytes = static_cast<size_t>(nx) * sizeof(float);
          for (int ch = 0; ch < kTotalGeoFeatCh; ++ch) {
            std::memcpy(job.gf_base + ch * job.gf_stride_0 + yx0_off, &tile_buf[ch * kTileX], nbytes);
          }
        } else {
          for (int ch = 0; ch < kTotalGeoFeatCh; ++ch) {
            uint8_t *dst_c = job.gf_base + ch * job.gf_stride_0 + yx0_off;
            for (int xi = 0; xi < nx; ++xi) {
              *reinterpret_cast<float *>(dst_c + xi * job.gf_stride_2) = tile_buf[ch * kTileX + xi];
            }
          }
        }
      }
    }
  }
}

class LookupThreadPool {
 public:
  explicit LookupThreadPool(int total_threads = 6)
      : total_threads_(std::max(1, total_threads)) {
    const int workers = total_threads_ - 1;
    threads_.reserve(workers);
    for (int tid = 1; tid <= workers; ++tid) {
      threads_.emplace_back([this, tid]() { worker_loop(tid); });
    }
  }

  ~LookupThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_start_.notify_all();
    for (auto &t : threads_) {
      if (t.joinable()) t.join();
    }
  }

  void run(const LookupJob &job) {
    if (total_threads_ == 1) {
      if (job.task_kind == 1) run_pretranspose_raw_geo(job, 0, job.H4);
      else run_lookup_rows(job, 0, job.H4);
      return;
    }
    const int workers = total_threads_ - 1;
    {
      std::lock_guard<std::mutex> lk(mu_);
      cur_job_ = &job;
      done_count_.store(0, std::memory_order_relaxed);
      ++gen_;
    }
    cv_start_.notify_all();

    // Main thread executes chunk 0
    int y0 = 0;
    int y1 = (job.H4 * 1) / total_threads_;
    if (job.task_kind == 1) run_pretranspose_raw_geo(job, y0, y1);
    else run_lookup_rows(job, y0, y1);

    // Wait for workers (short spin then cv wait to avoid CPU waste while remaining sub-10us responsive)
    int spin = 0;
    while (done_count_.load(std::memory_order_acquire) < workers) {
      if (++spin < 1000) {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
      } else {
        std::unique_lock<std::mutex> lk(mu_done_);
        cv_done_.wait(lk, [&]() { return done_count_.load(std::memory_order_acquire) >= workers; });
      }
    }
  }

 private:
  void worker_loop(int tid) {
    uint64_t seen = 0;
    const int workers = total_threads_ - 1;
    while (true) {
      const LookupJob *job = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&]() { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
        job = cur_job_;
      }
      int y0 = (job->H4 * tid) / total_threads_;
      int y1 = (job->H4 * (tid + 1)) / total_threads_;
      if (job->task_kind == 1) run_pretranspose_raw_geo(*job, y0, y1);
      else run_lookup_rows(*job, y0, y1);
      if (done_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == workers) {
        std::lock_guard<std::mutex> lk(mu_done_);
        cv_done_.notify_one();
      }
    }
  }

  int total_threads_;
  std::vector<std::thread> threads_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::mutex mu_done_;
  std::condition_variable cv_done_;
  bool stop_ = false;
  uint64_t gen_ = 0;
  std::atomic<int> done_count_{0};
  const LookupJob *cur_job_ = nullptr;
};

// ---------------------------------------------------------------------------
// Main L1 Multi-Tier Zero-Copy Engine
// ---------------------------------------------------------------------------
class FFSL1Engine {
 public:
  FFSL1Engine() = default;
  ~FFSL1Engine() { cleanup(); }

  static int default_iters_for_hw(int h, int w) {
    if (h <= 256 && w <= 320) return 8;  // Tier C (256x320) default K=8
    if (h <= 384 && w <= 512) return 6;  // Tier B (384x512) default K=6
    return 6;                            // Tier A (480x736) default K=6
  }

  int init(const char *m1_or_m12_path, const char *m2_path_or_null,
           const char *m3_core_path, const char *m4_path,
           int iters, int num_threads, LoadTimingOut *load_tm) {
    auto t_all = std::chrono::steady_clock::now();
    fused_m12_ = (m2_path_or_null == nullptr || m2_path_or_null[0] == '\0');

    std::vector<const char *> files;
    files.push_back(m1_or_m12_path);
    if (!fused_m12_) files.push_back(m2_path_or_null);
    files.push_back(m3_core_path);
    files.push_back(m4_path);

    auto t0 = std::chrono::steady_clock::now();
    int32_t ret = hbDNNInitializeFromFiles(&packed_, files.data(), static_cast<int32_t>(files.size()));
    if (ret != 0) {
      std::fprintf(stderr, "[FFS_L1] hbDNNInitializeFromFiles failed: %d\n", ret);
      return ret;
    }
    double load_ms = elapsed_ms(t0);

    const char **names = nullptr;
    int32_t count = 0;
    ret = hbDNNGetModelNameList(&names, &count, packed_);
    if (ret != 0 || count != static_cast<int32_t>(files.size())) {
      std::fprintf(stderr, "[FFS_L1] hbDNNGetModelNameList failed: ret=%d count=%d\n", ret, count);
      return ret != 0 ? ret : -1;
    }

    for (int i = 0; i < count; ++i) {
      std::string nm(names[i]);
      ModelSlot *slot = nullptr;
      if (fused_m12_ && nm.find("M12") != std::string::npos) slot = &m1_;
      else if (!fused_m12_ && nm.find("M1_") != std::string::npos) slot = &m1_;
      else if (!fused_m12_ && nm.find("M2_") != std::string::npos) slot = &m2_;
      else if (nm.find("M3_") != std::string::npos) slot = &m3_;
      else if (nm.find("M4_") != std::string::npos) slot = &m4_;
      if (!slot) {
        std::fprintf(stderr, "[FFS_L1] Unexpected model name: %s\n", nm.c_str());
        return -2;
      }
      ret = load_slot(nm, slot);
      if (ret != 0) return ret;
    }
    if (!m1_.handle || (!fused_m12_ && !m2_.handle) || !m3_.handle || !m4_.handle) {
      std::fprintf(stderr, "[FFS_L1] Missing required model handles (fused_m12=%d)\n", (int)fused_m12_);
      return -3;
    }

    auto t_mem = std::chrono::steady_clock::now();
    ret = allocate_and_wire_buffers();
    if (ret != 0) return ret;
    double alloc_ms = elapsed_ms(t_mem);

    iters_ = (iters < 0) ? default_iters_for_hw(target_h_, target_w_) : iters;

    pool_ = new LookupThreadPool(num_threads > 0 ? num_threads : 6);

    if (load_tm) {
      load_tm->load_models_ms = load_ms;
      load_tm->alloc_mem_ms = alloc_ms;
      load_tm->total_init_ms = elapsed_ms(t_all);
    }
    initialized_ = true;
    return 0;
  }

  int target_h() const { return target_h_; }
  int target_w() const { return target_w_; }
  int iters() const { return iters_; }
  bool input_is_u8_bgr() const { return input_is_u8_bgr_; }

  void set_iters(int iters) {
    iters_ = (iters < 0) ? default_iters_for_hw(target_h_, target_w_) : iters;
  }

  void set_temporal_warm_start(bool enable, float diff_thresh, float alpha) {
    warm_start_enabled_ = enable;
    warm_diff_thresh_ = diff_thresh;
    warm_alpha_ = alpha;
    has_prev_disp_ = false;
  }

  void reset_temporal_state() { has_prev_disp_ = false; }

  int infer_bgr(const uint8_t *left_bgr, const uint8_t *right_bgr,
                float *out_disp, TimingOut *tm) {
    if (!initialized_) return -10;
    auto t_total = std::chrono::steady_clock::now();
    auto t0 = std::chrono::steady_clock::now();

    if (input_is_u8_bgr_) {
      copy_bgr_u8_strided(left_bgr, m1_.in_tensors[m1_left_idx_], target_h_, target_w_);
      copy_bgr_u8_strided(right_bgr, m1_.in_tensors[m1_right_idx_], target_h_, target_w_);
    } else {
      fuse_bgr_to_nchw_norm(left_bgr, static_cast<float *>(left_mem_.virAddr), target_h_ * target_w_);
      fuse_bgr_to_nchw_norm(right_bgr, static_cast<float *>(right_mem_.virAddr), target_h_ * target_w_);
    }
    hbUCPMemFlush(&left_mem_, HB_SYS_MEM_CACHE_CLEAN);
    hbUCPMemFlush(&right_mem_, HB_SYS_MEM_CACHE_CLEAN);
    double pre_ms = elapsed_ms(t0);

    return run_pipeline(out_disp, pre_ms, t_total, tm);
  }

  int infer_norm(const float *left_norm_nchw, const float *right_norm_nchw,
                 float *out_disp, TimingOut *tm) {
    if (!initialized_) return -10;
    if (input_is_u8_bgr_) {
      std::fprintf(stderr, "[FFS_L1] infer_norm called on U8-BGR fused model; use infer_bgr!\n");
      return -11;
    }
    auto t_total = std::chrono::steady_clock::now();
    auto t0 = std::chrono::steady_clock::now();
    const size_t nbytes = static_cast<size_t>(3) * target_h_ * target_w_ * sizeof(float);
    std::memcpy(left_mem_.virAddr, left_norm_nchw, nbytes);
    std::memcpy(right_mem_.virAddr, right_norm_nchw, nbytes);
    hbUCPMemFlush(&left_mem_, HB_SYS_MEM_CACHE_CLEAN);
    hbUCPMemFlush(&right_mem_, HB_SYS_MEM_CACHE_CLEAN);
    double pre_ms = elapsed_ms(t0);

    return run_pipeline(out_disp, pre_ms, t_total, tm);
  }

 private:
  int load_slot(const std::string &nm, ModelSlot *slot) {
    slot->name = nm;
    int32_t ret = hbDNNGetModelHandle(&slot->handle, packed_, nm.c_str());
    if (ret != 0) return ret;

    int32_t n_in = 0, n_out = 0;
    ret = hbDNNGetInputCount(&n_in, slot->handle);
    if (ret != 0) return ret;
    ret = hbDNNGetOutputCount(&n_out, slot->handle);
    if (ret != 0) return ret;

    slot->in_names.resize(n_in);
    slot->in_tensors.resize(n_in);
    for (int i = 0; i < n_in; ++i) {
      const char *tname = nullptr;
      ret = hbDNNGetInputName(&tname, slot->handle, i);
      if (ret != 0) return ret;
      slot->in_names[i] = tname;
      slot->in_idx[tname] = i;
      std::memset(&slot->in_tensors[i], 0, sizeof(hbDNNTensor));
      ret = hbDNNGetInputTensorProperties(&slot->in_tensors[i].properties, slot->handle, i);
      if (ret != 0) return ret;
    }

    slot->out_names.resize(n_out);
    slot->out_tensors.resize(n_out);
    for (int i = 0; i < n_out; ++i) {
      const char *tname = nullptr;
      ret = hbDNNGetOutputName(&tname, slot->handle, i);
      if (ret != 0) return ret;
      slot->out_names[i] = tname;
      slot->out_idx[tname] = i;
      std::memset(&slot->out_tensors[i], 0, sizeof(hbDNNTensor));
      ret = hbDNNGetOutputTensorProperties(&slot->out_tensors[i].properties, slot->handle, i);
      if (ret != 0) return ret;
    }
    return 0;
  }

  int alloc_mem(uint64_t size, bool cached, hbUCPSysMem *out) {
    std::memset(out, 0, sizeof(hbUCPSysMem));
    int32_t ret = cached ? hbUCPMallocCached(out, size, 0) : hbUCPMalloc(out, size, 0);
    if (ret != 0) {
      std::fprintf(stderr, "[FFS_L1] hbUCPMalloc(cached=%d, size=%llu) failed: %d\n",
                   (int)cached, (unsigned long long)size, ret);
      return ret;
    }
    owned_mems_.push_back(*out);
    return 0;
  }

  static bool is_volume_name(const std::string &nm) {
    return nm == "geo_vol_lvl0" || nm == "geo_vol_lvl1" ||
           nm == "geo_vol_raw" ||
           nm == "init_corr_lvl0" || nm == "init_corr_lvl1";
  }

  int allocate_and_wire_buffers() {
    int ret = 0;

    // 1. M1 / M12 inputs
    m1_left_idx_ = m1_.in_idx.at("left_image");
    m1_right_idx_ = m1_.in_idx.at("right_image");
    const auto &lp = m1_.in_tensors[m1_left_idx_].properties;
    input_is_u8_bgr_ = (lp.tensorType == HB_DNN_TENSOR_TYPE_U8 || lp.tensorType == HB_DNN_TENSOR_TYPE_S8);
    if (lp.validShape.dimensionSize[3] == 3) {
      target_h_ = lp.validShape.dimensionSize[1];
      target_w_ = lp.validShape.dimensionSize[2];
    } else {
      target_h_ = lp.validShape.dimensionSize[2];
      target_w_ = lp.validShape.dimensionSize[3];
    }
    h4_ = target_h_ / 4;
    w4_ = target_w_ / 4;

    if ((ret = alloc_mem(lp.alignedByteSize, true, &left_mem_)) != 0) return ret;
    if ((ret = alloc_mem(m1_.in_tensors[m1_right_idx_].properties.alignedByteSize, true, &right_mem_)) != 0) return ret;
    m1_.in_tensors[m1_left_idx_].sysMem = left_mem_;
    m1_.in_tensors[m1_right_idx_].sysMem = right_mem_;

    // 2. M1 / M12 outputs
    for (size_t i = 0; i < m1_.out_names.size(); ++i) {
      const std::string &nm = m1_.out_names[i];
      // Cache volumes & init_disp because ARM NEON reads them! Everything else is pure BPU uncached DMA.
      bool need_cache = is_volume_name(nm) || (nm == "init_disp");
      hbUCPSysMem mem;
      if ((ret = alloc_mem(m1_.out_tensors[i].properties.alignedByteSize, need_cache, &mem)) != 0) return ret;
      m1_.out_tensors[i].sysMem = mem;
      if (nm == "h_0") h_buf_[0] = mem;
      if (nm == "init_disp") disp_buf_[0] = mem;
    }

    int idx_h0 = m1_.out_idx.at("h_0");
    if ((ret = alloc_mem(m1_.out_tensors[idx_h0].properties.alignedByteSize, false, &h_buf_[1])) != 0) return ret;

    // 3. If not fused, wire M1 -> M2 and allocate M2 outputs
    ModelSlot &vol_src = fused_m12_ ? m1_ : m2_;
    if (!fused_m12_) {
      for (const char *nm : {"feat_l4", "feat_l8", "feat_l16", "feat_l32", "feat_r4"}) {
        int oi = m1_.out_idx.at(nm);
        int ii = m2_.in_idx.at(nm);
        if (!props_compatible(m1_.out_tensors[oi].properties, m2_.in_tensors[ii].properties, nm)) return -20;
        m2_.in_tensors[ii].sysMem = m1_.out_tensors[oi].sysMem;
      }
      for (size_t i = 0; i < m2_.out_names.size(); ++i) {
        const std::string &nm = m2_.out_names[i];
        bool need_cache = is_volume_name(nm) || (nm == "init_disp");
        hbUCPSysMem mem;
        if ((ret = alloc_mem(m2_.out_tensors[i].properties.alignedByteSize, need_cache, &mem)) != 0) return ret;
        m2_.out_tensors[i].sysMem = mem;
        if (nm == "init_disp") disp_buf_[0] = mem;
      }
    }

    int idx_idisp = vol_src.out_idx.at("init_disp");
    // Second cached ping-pong buffer for disp (read by NEON every step)
    if ((ret = alloc_mem(vol_src.out_tensors[idx_idisp].properties.alignedByteSize, true, &disp_buf_[1])) != 0) return ret;
    disp_stride_y_ = vol_src.out_tensors[idx_idisp].properties.stride[2];

    // Record volume descriptors and cached handles for 1x/frame invalidation
    notail_mode_ = (vol_src.out_idx.count("geo_vol_raw") > 0);
    lookup_job_.notail_mode = notail_mode_;
    if (notail_mode_) {
      int raw_idx = vol_src.out_idx.at("geo_vol_raw");
      vol_c0_idx_ = vol_src.out_idx.at("init_corr_lvl0");
      vol_mems_[0] = vol_src.out_tensors[raw_idx].sysMem;
      vol_mems_[1] = vol_src.out_tensors[vol_c0_idx_].sysMem;
      num_vol_mems_ = 2;
      lookup_job_.raw_geo = make_raw_geo_desc(vol_src.out_tensors[raw_idx]);
      lookup_job_.c0 = make_vol_desc(vol_src.out_tensors[vol_c0_idx_]);
    } else {
      vol_g0_idx_ = vol_src.out_idx.at("geo_vol_lvl0");
      vol_g1_idx_ = vol_src.out_idx.at("geo_vol_lvl1");
      vol_c0_idx_ = vol_src.out_idx.at("init_corr_lvl0");
      vol_c1_idx_ = vol_src.out_idx.at("init_corr_lvl1");
      vol_mems_[0] = vol_src.out_tensors[vol_g0_idx_].sysMem;
      vol_mems_[1] = vol_src.out_tensors[vol_g1_idx_].sysMem;
      vol_mems_[2] = vol_src.out_tensors[vol_c0_idx_].sysMem;
      vol_mems_[3] = vol_src.out_tensors[vol_c1_idx_].sysMem;
      num_vol_mems_ = 4;
      lookup_job_.g0 = make_vol_desc(vol_src.out_tensors[vol_g0_idx_]);
      lookup_job_.g1 = make_vol_desc(vol_src.out_tensors[vol_g1_idx_]);
      lookup_job_.c0 = make_vol_desc(vol_src.out_tensors[vol_c0_idx_]);
      lookup_job_.c1 = make_vol_desc(vol_src.out_tensors[vol_c1_idx_]);
    }
    lookup_job_.disp_stride_y = disp_stride_y_;
    lookup_job_.H4 = h4_;
    lookup_job_.W4 = w4_;

    // 4. Wire M3_ConvGRU_core inputs & allocate cached geo_feat buffer
    for (const char *nm : {"inp", "att", "att_inv"}) {
      int oi = m1_.out_idx.at(nm);
      int ii = m3_.in_idx.at(nm);
      if (!props_compatible(m1_.out_tensors[oi].properties, m3_.in_tensors[ii].properties, nm)) return -21;
      m3_.in_tensors[ii].sysMem = m1_.out_tensors[oi].sysMem;
    }

    m3_gf_idx_ = m3_.in_idx.at("geo_feat");
    const auto &gfp = m3_.in_tensors[m3_gf_idx_].properties;
    const bool is_nhwc_s8_gf = (gfp.tensorType == HB_DNN_TENSOR_TYPE_S8 && gfp.validShape.dimensionSize[3] == kTotalGeoFeatCh);
    // Default uncached (write-combining) geo_feat: now writes 64-byte full cache-line bursts for both NHWC S8 & NCHW F32!
    const char *env_ugf = std::getenv("FFS_UNCACHED_GF");
    uncached_gf_ = (env_ugf == nullptr || env_ugf[0] != '0');
    const char *env_prof = std::getenv("FFS_PROFILE_LK");
    profile_lk_ = (env_prof != nullptr && env_prof[0] == '1');
    const char *env_fifo = std::getenv("FFS_FIFO_QUEUE");
    // Default ON: queues M2 behind M1 & M4 behind last M3 on BPU Core 0 hardware FIFO (bit-exact, -1.2ms!)
    fifo_queue_ = (env_fifo == nullptr || env_fifo[0] != '0');

    if ((ret = alloc_mem(gfp.alignedByteSize, !uncached_gf_, &geo_feat_mem_)) != 0) return ret;
    m3_.in_tensors[m3_gf_idx_].sysMem = geo_feat_mem_;
    lookup_job_.gf_base = static_cast<uint8_t *>(geo_feat_mem_.virAddr);

    if (is_nhwc_s8_gf) {
      lookup_job_.dst_nhwc_s8 = true;
      lookup_job_.gf_stride_0 = gfp.stride[1];  // y stride
      lookup_job_.gf_stride_1 = gfp.stride[2];  // x stride
      float s_out = get_tensor_scale(gfp);
      lookup_job_.inv_dst_scale = (s_out > 0.0f) ? (1.0f / s_out) : 1.0f;
    } else if (gfp.tensorType == HB_DNN_TENSOR_TYPE_F32 && gfp.validShape.dimensionSize[1] == kTotalGeoFeatCh) {
      lookup_job_.dst_nhwc_s8 = false;
      lookup_job_.gf_stride_0 = gfp.stride[1];  // c stride
      lookup_job_.gf_stride_1 = gfp.stride[2];  // y stride
      lookup_job_.gf_stride_2 = gfp.stride[3];  // x stride
      lookup_job_.inv_dst_scale = 1.0f;
    } else {
      std::fprintf(stderr, "[FFS_L1] Unsupported geo_feat format: type=%d shape=[%d,%d,%d,%d]\n",
                   gfp.tensorType,
                   gfp.validShape.dimensionSize[0], gfp.validShape.dimensionSize[1],
                   gfp.validShape.dimensionSize[2], gfp.validShape.dimensionSize[3]);
      return -22;
    }

    const char *env_pg = std::getenv("FFS_PACKED_GEO");
    const bool enable_pg = (env_pg == nullptr || env_pg[0] != '0');
    if (enable_pg && notail_mode_ && !lookup_job_.dst_nhwc_s8 &&
        !lookup_job_.raw_geo.is_nhwc &&
        lookup_job_.raw_geo.tensor_type == HB_DNN_TENSOR_TYPE_F32 &&
        lookup_job_.raw_geo.stride_x == static_cast<int64_t>(sizeof(float)) &&
        lookup_job_.c0.tensor_type == HB_DNN_TENSOR_TYPE_F32 &&
        lookup_job_.gf_stride_2 == static_cast<int64_t>(sizeof(float)) &&
        w4_ <= 256) {
      packed_geo_buf_.resize(static_cast<size_t>(h4_) * kGeoChannels * w4_ * lookup_job_.raw_geo.Dp);
      lookup_job_.packed_geo = packed_geo_buf_.data();
    } else {
      packed_geo_buf_.clear();
      lookup_job_.packed_geo = nullptr;
    }

    m3_disp_in_idx_ = m3_.in_idx.at("disp_in");
    m3_h_in_idx_ = m3_.in_idx.at("h_in");
    m3_disp_out_idx_ = m3_.out_idx.at("disp_out");
    m3_h_out_idx_ = m3_.out_idx.at("h_out");
    if (!props_compatible(vol_src.out_tensors[idx_idisp].properties, m3_.in_tensors[m3_disp_in_idx_].properties, "disp_in")) return -23;
    if (!props_compatible(m3_.out_tensors[m3_disp_out_idx_].properties, m3_.in_tensors[m3_disp_in_idx_].properties, "disp_out")) return -24;
    if (!props_compatible(m1_.out_tensors[idx_h0].properties, m3_.in_tensors[m3_h_in_idx_].properties, "h_in")) return -25;
    if (!props_compatible(m3_.out_tensors[m3_h_out_idx_].properties, m3_.in_tensors[m3_h_in_idx_].properties, "h_out")) return -26;

    // 5. Wire M4 inputs & allocate cached output
    int m4_stem_idx = m4_.in_idx.at("stem_2x");
    int m1_stem_idx = m1_.out_idx.at("stem_2x");
    if (!props_compatible(m1_.out_tensors[m1_stem_idx].properties, m4_.in_tensors[m4_stem_idx].properties, "stem_2x")) return -27;
    m4_.in_tensors[m4_stem_idx].sysMem = m1_.out_tensors[m1_stem_idx].sysMem;

    m4_disp_in_idx_ = m4_.in_idx.at("disp_out");
    m4_h_in_idx_ = m4_.in_idx.at("h_out");
    if (!props_compatible(m3_.out_tensors[m3_disp_out_idx_].properties, m4_.in_tensors[m4_disp_in_idx_].properties, "m4_disp")) return -28;
    if (!props_compatible(m3_.out_tensors[m3_h_out_idx_].properties, m4_.in_tensors[m4_h_in_idx_].properties, "m4_h")) return -29;

    int m4_out_idx = m4_.out_idx.at("disparity");
    if ((ret = alloc_mem(m4_.out_tensors[m4_out_idx].properties.alignedByteSize, true, &disp_final_mem_)) != 0) return ret;
    m4_.out_tensors[m4_out_idx].sysMem = disp_final_mem_;
    disp_final_stride_y_ = m4_.out_tensors[m4_out_idx].properties.stride[2];

    prev_disp_q_.assign(static_cast<size_t>(h4_) * w4_, 0.0f);

    std::fprintf(stderr,
                 "[FFS_L1] Initialized %dx%d (H4=%d, W4=%d) | fused_m12=%d | notail=%d | packed_geo=%d | u8_bgr=%d | "
                 "geo_feat=%s (scale=%.6f) | vol_type=%d (g_s=%.6f c0_s=%.6f)\n",
                 target_h_, target_w_, h4_, w4_, (int)fused_m12_, (int)notail_mode_,
                 (int)(lookup_job_.packed_geo != nullptr), (int)input_is_u8_bgr_,
                 lookup_job_.dst_nhwc_s8 ? "NHWC_S8" : "NCHW_F32",
                 1.0f / lookup_job_.inv_dst_scale,
                 notail_mode_ ? lookup_job_.raw_geo.tensor_type : lookup_job_.g0.tensor_type,
                 notail_mode_ ? lookup_job_.raw_geo.scale : lookup_job_.g0.scale,
                 lookup_job_.c0.scale);
    return 0;
  }

  int prepare_task(ModelSlot &slot, hbUCPTaskHandle_t *out_task) {
    hbUCPTaskHandle_t task = nullptr;
    int32_t ret = hbDNNInferV2(&task, slot.out_tensors.data(),
                               slot.in_tensors.data(), slot.handle);
    if (ret != 0) {
      std::fprintf(stderr, "[FFS_L1] hbDNNInferV2(%s) failed: %d\n", slot.name.c_str(), ret);
      return ret;
    }
    *out_task = task;
    return 0;
  }

  int submit_prepared(const ModelSlot &slot, hbUCPTaskHandle_t task) {
    hbUCPSchedParam sched;
    HB_UCP_INITIALIZE_SCHED_PARAM(&sched);
    sched.backend = HB_UCP_BPU_CORE_0;
    int32_t ret = hbUCPSubmitTask(task, &sched);
    if (ret != 0) {
      std::fprintf(stderr, "[FFS_L1] hbUCPSubmitTask(%s) failed: %d\n", slot.name.c_str(), ret);
      hbUCPReleaseTask(task);
      return ret;
    }
    return 0;
  }

  int submit_async(ModelSlot &slot, hbUCPTaskHandle_t *out_task) {
    int ret = prepare_task(slot, out_task);
    if (ret != 0) return ret;
    return submit_prepared(slot, *out_task);
  }

  int wait_only(const ModelSlot &slot, hbUCPTaskHandle_t task) {
    int32_t ret = hbUCPWaitTaskDone(task, 0);
    if (ret != 0) {
      std::fprintf(stderr, "[FFS_L1] hbUCPWaitTaskDone(%s) failed: %d\n", slot.name.c_str(), ret);
    }
    return ret;
  }

  int wait_release(const ModelSlot &slot, hbUCPTaskHandle_t task) {
    int32_t ret = wait_only(slot, task);
    int32_t r2 = hbUCPReleaseTask(task);
    return ret != 0 ? ret : r2;
  }

  int run_one(ModelSlot &slot) {
    hbUCPTaskHandle_t task = nullptr;
    int ret = submit_async(slot, &task);
    if (ret != 0) return ret;
    return wait_release(slot, task);
  }

  void apply_temporal_warm_start() {
    // Fuse prev_disp_q_ with current M2 init_disp (in disp_buf_[0]) under consistency gate
    uint8_t *base = static_cast<uint8_t *>(disp_buf_[0].virAddr);
    const float thr = warm_diff_thresh_;
    const float a = warm_alpha_;
    const float b = 1.0f - a;
    for (int y = 0; y < h4_; ++y) {
      float *row = reinterpret_cast<float *>(base + y * disp_stride_y_);
      const float *prow = prev_disp_q_.data() + static_cast<size_t>(y) * w4_;
      for (int x = 0; x < w4_; ++x) {
        float d_init = row[x];
        float d_prev = prow[x];
        if (std::fabs(d_prev - d_init) < thr) {
          row[x] = a * d_prev + b * d_init;
        }
      }
    }
    hbUCPMemFlush(&disp_buf_[0], HB_SYS_MEM_CACHE_CLEAN);
  }

  void save_temporal_disp(int buf_idx) {
    hbUCPMemFlush(&disp_buf_[buf_idx], HB_SYS_MEM_CACHE_INVALIDATE);
    const uint8_t *base = static_cast<const uint8_t *>(disp_buf_[buf_idx].virAddr);
    for (int y = 0; y < h4_; ++y) {
      const float *row = reinterpret_cast<const float *>(base + y * disp_stride_y_);
      std::memcpy(prev_disp_q_.data() + static_cast<size_t>(y) * w4_, row, static_cast<size_t>(w4_) * sizeof(float));
    }
    has_prev_disp_ = true;
  }

  int run_pipeline(float *out_disp, double pre_ms,
                   std::chrono::steady_clock::time_point t_total,
                   TimingOut *tm) {
    auto t_bpu = std::chrono::steady_clock::now();

    auto t0 = std::chrono::steady_clock::now();
    hbUCPTaskHandle_t m1_task = nullptr, m2_task = nullptr;
    int ret = submit_async(m1_, &m1_task);
    if (ret != 0) return ret;

    double m1_ms = 0.0;
    double m2_ms = 0.0;
    if (!fused_m12_) {
      // Pre-prepare M2 task while BPU runs M1 (hides hbDNNInferV2 setup!)
      ret = prepare_task(m2_, &m2_task);
      if (ret != 0) {
        wait_release(m1_, m1_task);
        return ret;
      }
      if (fifo_queue_) {
        // Queue M2 directly behind M1 on BPU Core 0 hardware FIFO!
        ret = submit_prepared(m2_, m2_task);
        if (ret != 0) {
          wait_release(m1_, m1_task);
          return ret;
        }
        ret = wait_release(m1_, m1_task);
        if (ret != 0) {
          wait_release(m2_, m2_task);
          return ret;
        }
        m1_ms = elapsed_ms(t0);
        auto t2 = std::chrono::steady_clock::now();
        ret = wait_release(m2_, m2_task);
        if (ret != 0) return ret;
        m2_ms = elapsed_ms(t2);
      } else {
        ret = wait_only(m1_, m1_task);
        if (ret != 0) {
          hbUCPReleaseTask(m1_task);
          hbUCPReleaseTask(m2_task);
          return ret;
        }
        m1_ms = elapsed_ms(t0);
        auto t2 = std::chrono::steady_clock::now();
        ret = submit_prepared(m2_, m2_task);
        hbUCPReleaseTask(m1_task);  // Release M1 while BPU runs M2!
        if (ret != 0) return ret;
        ret = wait_release(m2_, m2_task);
        if (ret != 0) return ret;
        m2_ms = elapsed_ms(t2);
      }
    } else {
      ret = wait_release(m1_, m1_task);
      if (ret != 0) return ret;
      m1_ms = elapsed_ms(t0);
    }

    // Invalidate the static volume caches ONCE per frame (reused across all K iterations!)
    double m3_lookup_ms = 0.0;
    double m3_bpu_ms = 0.0;
    double prof_vol_inv = 0.0, prof_pretrans = 0.0, prof_disp_inv = 0.0, prof_neon = 0.0, prof_gf_clean = 0.0;
    if (iters_ > 0) {
      auto t_inv = std::chrono::steady_clock::now();
      for (int v = 0; v < num_vol_mems_; ++v) {
        hbUCPMemFlush(&vol_mems_[v], HB_SYS_MEM_CACHE_INVALIDATE);
      }
      prof_vol_inv = elapsed_ms(t_inv);
      if (lookup_job_.packed_geo != nullptr) {
        auto t_pt = std::chrono::steady_clock::now();
        lookup_job_.task_kind = 1;
        pool_->run(lookup_job_);
        lookup_job_.task_kind = 0;
        prof_pretrans = elapsed_ms(t_pt);
      }
      if (warm_start_enabled_ && has_prev_disp_) {
        hbUCPMemFlush(&disp_buf_[0], HB_SYS_MEM_CACHE_INVALIDATE);
        apply_temporal_warm_start();
      }
      m3_lookup_ms += elapsed_ms(t_inv);
    }

    double m4_ms = 0.0;
    bool m4_done = false;
    hbUCPTaskHandle_t pending_m3_rel = nullptr;
    for (int i = 0; i < iters_; ++i) {
      int src_b = i & 1;
      int dst_b = (i + 1) & 1;

      m3_.in_tensors[m3_disp_in_idx_].sysMem = disp_buf_[src_b];
      m3_.in_tensors[m3_h_in_idx_].sysMem = h_buf_[src_b];
      m3_.out_tensors[m3_disp_out_idx_].sysMem = disp_buf_[dst_b];
      m3_.out_tensors[m3_h_out_idx_].sysMem = h_buf_[dst_b];

      auto t_lk = std::chrono::steady_clock::now();
      if (!(i == 0 && warm_start_enabled_ && has_prev_disp_)) {
        hbUCPMemFlush(&disp_buf_[src_b], HB_SYS_MEM_CACHE_INVALIDATE);
      }
      double t1 = elapsed_ms(t_lk);
      prof_disp_inv += t1;

      auto t_n0 = std::chrono::steady_clock::now();
      lookup_job_.disp_base = static_cast<const uint8_t *>(disp_buf_[src_b].virAddr);
      pool_->run(lookup_job_);
      prof_neon += elapsed_ms(t_n0);

      if (!uncached_gf_) {
        auto t_c0 = std::chrono::steady_clock::now();
        hbUCPMemFlush(&geo_feat_mem_, HB_SYS_MEM_CACHE_CLEAN);
        prof_gf_clean += elapsed_ms(t_c0);
      }
      m3_lookup_ms += elapsed_ms(t_lk);

      auto t_mb = std::chrono::steady_clock::now();
      hbUCPTaskHandle_t m3_task = nullptr;
      ret = submit_async(m3_, &m3_task);
      if (pending_m3_rel) {
        hbUCPReleaseTask(pending_m3_rel);
        pending_m3_rel = nullptr;
      }
      if (ret != 0) return ret;

      // On the last M3 iteration, pre-prepare M4 while BPU runs M3!
      if (i == iters_ - 1) {
        int final_b = iters_ & 1;
        m4_.in_tensors[m4_disp_in_idx_].sysMem = disp_buf_[final_b];
        m4_.in_tensors[m4_h_in_idx_].sysMem = h_buf_[final_b];
        hbUCPTaskHandle_t m4_task = nullptr;
        ret = prepare_task(m4_, &m4_task);
        if (ret != 0) {
          wait_release(m3_, m3_task);
          return ret;
        }
        if (fifo_queue_) {
          ret = submit_prepared(m4_, m4_task);
          if (ret != 0) {
            wait_release(m3_, m3_task);
            return ret;
          }
          ret = wait_release(m3_, m3_task);
          if (ret != 0) {
            wait_release(m4_, m4_task);
            return ret;
          }
          m3_bpu_ms += elapsed_ms(t_mb);
          t0 = std::chrono::steady_clock::now();
          if (warm_start_enabled_) save_temporal_disp(final_b);
          ret = wait_release(m4_, m4_task);
          if (ret != 0) return ret;
          m4_ms = elapsed_ms(t0);
          m4_done = true;
        } else {
          ret = wait_only(m3_, m3_task);
          if (ret != 0) {
            hbUCPReleaseTask(m3_task);
            hbUCPReleaseTask(m4_task);
            return ret;
          }
          m3_bpu_ms += elapsed_ms(t_mb);
          t0 = std::chrono::steady_clock::now();
          ret = submit_prepared(m4_, m4_task);
          hbUCPReleaseTask(m3_task);
          if (ret != 0) return ret;
          if (warm_start_enabled_) save_temporal_disp(final_b);
          ret = wait_release(m4_, m4_task);
          if (ret != 0) return ret;
          m4_ms = elapsed_ms(t0);
          m4_done = true;
        }
      } else {
        ret = wait_only(m3_, m3_task);
        if (ret != 0) {
          hbUCPReleaseTask(m3_task);
          return ret;
        }
        pending_m3_rel = m3_task;
        m3_bpu_ms += elapsed_ms(t_mb);
      }
    }

    if (pending_m3_rel) {
      hbUCPReleaseTask(pending_m3_rel);
      pending_m3_rel = nullptr;
    }

    if (!m4_done) {
      int final_b = iters_ & 1;
      m4_.in_tensors[m4_disp_in_idx_].sysMem = disp_buf_[final_b];
      m4_.in_tensors[m4_h_in_idx_].sysMem = h_buf_[final_b];
      t0 = std::chrono::steady_clock::now();
      hbUCPTaskHandle_t m4_task = nullptr;
      ret = submit_async(m4_, &m4_task);
      if (ret != 0) return ret;
      if (warm_start_enabled_) save_temporal_disp(final_b);
      ret = wait_release(m4_, m4_task);
      if (ret != 0) return ret;
      m4_ms = elapsed_ms(t0);
    }

    if (profile_lk_ && (++prof_call_cnt_ % 10 == 0)) {
      std::fprintf(stderr,
                   "[FFS_L1_PROF] K=%d ugf=%d fifo=%d pg=%d | vol_inv=%.2fms pretrans=%.2fms disp_inv=%.2fms neon=%.2fms gf_clean=%.2fms (tot_lk=%.2fms)\n",
                   iters_, (int)uncached_gf_, (int)fifo_queue_, (int)(lookup_job_.packed_geo != nullptr),
                   prof_vol_inv, prof_pretrans, prof_disp_inv, prof_neon, prof_gf_clean, m3_lookup_ms);
    }

    double bpu_e2e_ms = elapsed_ms(t_bpu);

    hbUCPMemFlush(&disp_final_mem_, HB_SYS_MEM_CACHE_INVALIDATE);
    if (disp_final_stride_y_ == static_cast<int64_t>(target_w_) * sizeof(float)) {
      std::memcpy(out_disp, disp_final_mem_.virAddr,
                  static_cast<size_t>(target_h_) * target_w_ * sizeof(float));
    } else {
      const uint8_t *src = static_cast<const uint8_t *>(disp_final_mem_.virAddr);
      for (int y = 0; y < target_h_; ++y) {
        std::memcpy(out_disp + static_cast<size_t>(y) * target_w_,
                    src + y * disp_final_stride_y_,
                    static_cast<size_t>(target_w_) * sizeof(float));
      }
    }

    double total_e2e_ms = elapsed_ms(t_total);
    if (tm) {
      tm->preproc_ms = pre_ms;
      tm->m1_ms = m1_ms;
      tm->m2_ms = m2_ms;
      tm->m3_lookup_ms = m3_lookup_ms;
      tm->m3_bpu_ms = m3_bpu_ms;
      tm->m4_ms = m4_ms;
      tm->bpu_e2e_ms = bpu_e2e_ms;
      tm->total_e2e_ms = total_e2e_ms;
    }
    return 0;
  }

  void cleanup() {
    if (pool_) {
      delete pool_;
      pool_ = nullptr;
    }
    for (auto &mem : owned_mems_) {
      hbUCPFree(&mem);
    }
    owned_mems_.clear();
    packed_geo_buf_.clear();
    lookup_job_.packed_geo = nullptr;
    if (packed_) {
      hbDNNRelease(packed_);
      packed_ = nullptr;
    }
    initialized_ = false;
  }

  hbDNNPackedHandle_t packed_ = nullptr;
  ModelSlot m1_, m2_, m3_, m4_;
  bool fused_m12_ = false;
  bool notail_mode_ = false;
  int num_vol_mems_ = 4;
  bool input_is_u8_bgr_ = false;
  bool uncached_gf_ = true;
  bool fifo_queue_ = true;
  bool profile_lk_ = false;
  uint64_t prof_call_cnt_ = 0;
  int target_h_ = 0, target_w_ = 0, h4_ = 0, w4_ = 0;
  int m1_left_idx_ = -1, m1_right_idx_ = -1;
  int vol_g0_idx_ = -1, vol_g1_idx_ = -1, vol_c0_idx_ = -1, vol_c1_idx_ = -1;
  int m3_gf_idx_ = -1;
  int m3_disp_in_idx_ = -1, m3_h_in_idx_ = -1;
  int m3_disp_out_idx_ = -1, m3_h_out_idx_ = -1;
  int m4_disp_in_idx_ = -1, m4_h_in_idx_ = -1;
  int64_t disp_stride_y_ = 0;
  int64_t disp_final_stride_y_ = 0;

  hbUCPSysMem left_mem_{}, right_mem_{}, disp_final_mem_{}, geo_feat_mem_{};
  hbUCPSysMem disp_buf_[2]{}, h_buf_[2]{};
  hbUCPSysMem vol_mems_[4]{};
  std::vector<hbUCPSysMem> owned_mems_;

  LookupJob lookup_job_{};
  LookupThreadPool *pool_ = nullptr;

  int iters_ = 8;
  bool warm_start_enabled_ = false;
  float warm_diff_thresh_ = 2.5f;
  float warm_alpha_ = 0.7f;
  bool has_prev_disp_ = false;
  std::vector<float> prev_disp_q_;
  std::vector<float> packed_geo_buf_;

  bool initialized_ = false;
};

}  // namespace

extern "C" {

void *ffs_l1_create(const char *m1_or_m12_path, const char *m2_path_or_null,
                    const char *m3_core_path, const char *m4_path,
                    int iters, int num_threads,
                    int *out_hw_2, double *load_timings_3) {
  auto *eng = new FFSL1Engine();
  LoadTimingOut lt{};
  int ret = eng->init(m1_or_m12_path, m2_path_or_null, m3_core_path, m4_path,
                      iters, num_threads, &lt);
  if (ret != 0) {
    delete eng;
    return nullptr;
  }
  if (out_hw_2) {
    out_hw_2[0] = eng->target_h();
    out_hw_2[1] = eng->target_w();
  }
  if (load_timings_3) {
    load_timings_3[0] = lt.load_models_ms;
    load_timings_3[1] = lt.alloc_mem_ms;
    load_timings_3[2] = lt.total_init_ms;
  }
  return static_cast<void *>(eng);
}

void ffs_l1_set_iters(void *handle, int iters) {
  if (handle) static_cast<FFSL1Engine *>(handle)->set_iters(iters);
}

int ffs_l1_get_iters(void *handle) {
  return handle ? static_cast<FFSL1Engine *>(handle)->iters() : 0;
}

void ffs_l1_set_temporal(void *handle, int enable, float diff_thresh, float alpha) {
  if (handle) static_cast<FFSL1Engine *>(handle)->set_temporal_warm_start(enable != 0, diff_thresh, alpha);
}

void ffs_l1_reset_temporal(void *handle) {
  if (handle) static_cast<FFSL1Engine *>(handle)->reset_temporal_state();
}

int ffs_l1_infer_bgr(void *handle, const uint8_t *left_bgr, const uint8_t *right_bgr,
                     float *out_disp, double *timings_8) {
  if (!handle) return -1;
  auto *eng = static_cast<FFSL1Engine *>(handle);
  TimingOut tm{};
  int ret = eng->infer_bgr(left_bgr, right_bgr, out_disp, &tm);
  if (ret == 0 && timings_8) {
    timings_8[0] = tm.preproc_ms;
    timings_8[1] = tm.m1_ms;
    timings_8[2] = tm.m2_ms;
    timings_8[3] = tm.m3_lookup_ms;
    timings_8[4] = tm.m3_bpu_ms;
    timings_8[5] = tm.m4_ms;
    timings_8[6] = tm.bpu_e2e_ms;
    timings_8[7] = tm.total_e2e_ms;
  }
  return ret;
}

int ffs_l1_infer_norm(void *handle, const float *left_norm_nchw, const float *right_norm_nchw,
                      float *out_disp, double *timings_8) {
  if (!handle) return -1;
  auto *eng = static_cast<FFSL1Engine *>(handle);
  TimingOut tm{};
  int ret = eng->infer_norm(left_norm_nchw, right_norm_nchw, out_disp, &tm);
  if (ret == 0 && timings_8) {
    timings_8[0] = tm.preproc_ms;
    timings_8[1] = tm.m1_ms;
    timings_8[2] = tm.m2_ms;
    timings_8[3] = tm.m3_lookup_ms;
    timings_8[4] = tm.m3_bpu_ms;
    timings_8[5] = tm.m4_ms;
    timings_8[6] = tm.bpu_e2e_ms;
    timings_8[7] = tm.total_e2e_ms;
  }
  return ret;
}

void ffs_l1_destroy(void *handle) {
  if (handle) delete static_cast<FFSL1Engine *>(handle);
}

}  // extern "C"
