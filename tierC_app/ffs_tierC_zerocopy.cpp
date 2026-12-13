// Fast-FoundationStereo Tier C (256x320, K*=8) Zero-Copy C++ UCP/HBRT Engine
// Target: D-Robotics RDK S100 (Nash-e BPU, UCP 3.13.6 / HBRT 4.7.5)
//
// Zero-copy design:
//   - All 15 intermediate tensors (M1->M2, M1->M3, M2->M3, M1->M4) live permanently
//     in BPU physical DMA memory (hbUCPMalloc). Zero CPU memcpy / depad / repad!
//   - M3 recurrent states (disp, h) use 2 ping-pong BPU DMA buffers across K* steps.
//   - Input left/right & output disparity use cached BPU memory (hbUCPMallocCached)
//     with fused C++ BGR->RGB + ImageNet normalization writing directly into BPU buffers.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "hobot/dnn/hb_dnn.h"
#include "hobot/hb_ucp.h"
#include "hobot/hb_ucp_sys.h"

namespace {

constexpr int kTargetH = 256;
constexpr int kTargetW = 320;
constexpr int kPixels = kTargetH * kTargetW;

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
  double preproc_ms;
  double m1_ms;
  double m2_ms;
  double m3_total_ms;
  double m4_ms;
  double bpu_e2e_ms;
  double total_e2e_ms;
};

struct LoadTimingOut {
  double load_models_ms;
  double alloc_mem_ms;
  double total_init_ms;
};

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static bool props_compatible(const hbDNNTensorProperties &a,
                             const hbDNNTensorProperties &b,
                             const char *tag) {
  if (a.alignedByteSize != b.alignedByteSize || a.tensorType != b.tensorType ||
      a.validShape.numDimensions != b.validShape.numDimensions) {
    std::fprintf(stderr,
                 "[FFS_ZC] Tensor mismatch on %s: bytes(%lld vs %lld) type(%d vs %d) ndim(%d vs %d)\n",
                 tag, (long long)a.alignedByteSize, (long long)b.alignedByteSize,
                 a.tensorType, b.tensorType, a.validShape.numDimensions,
                 b.validShape.numDimensions);
    return false;
  }
  for (int d = 0; d < a.validShape.numDimensions; ++d) {
    if (a.validShape.dimensionSize[d] != b.validShape.dimensionSize[d] ||
        a.stride[d] != b.stride[d]) {
      std::fprintf(stderr,
                   "[FFS_ZC] Shape/stride mismatch on %s dim %d: (%d,%lld) vs (%d,%lld)\n",
                   tag, d, a.validShape.dimensionSize[d], (long long)a.stride[d],
                   b.validShape.dimensionSize[d], (long long)b.stride[d]);
      return false;
    }
  }
  return true;
}

static void fuse_bgr_to_nchw_norm(const uint8_t *__restrict bgr,
                                  float *__restrict dst) {
  float *__restrict ch_r = dst;
  float *__restrict ch_g = dst + kPixels;
  float *__restrict ch_b = dst + 2 * kPixels;
  constexpr float kMeanR = 123.675f, kInvStdR = 1.0f / 58.395f;
  constexpr float kMeanG = 116.280f, kInvStdG = 1.0f / 57.120f;
  constexpr float kMeanB = 103.530f, kInvStdB = 1.0f / 57.375f;
  for (int i = 0; i < kPixels; ++i) {
    const int base = i * 3;
    ch_b[i] = (static_cast<float>(bgr[base + 0]) - kMeanB) * kInvStdB;
    ch_g[i] = (static_cast<float>(bgr[base + 1]) - kMeanG) * kInvStdG;
    ch_r[i] = (static_cast<float>(bgr[base + 2]) - kMeanR) * kInvStdR;
  }
}

class FFSTierCZeroCopy {
 public:
  FFSTierCZeroCopy() = default;
  ~FFSTierCZeroCopy() { cleanup(); }

  int init(const char *m1_path, const char *m2_path, const char *m3_path,
           const char *m4_path, int iters, LoadTimingOut *load_tm) {
    auto t_all = std::chrono::steady_clock::now();
    iters_ = iters;

    const char *files[4] = {m1_path, m2_path, m3_path, m4_path};
    auto t0 = std::chrono::steady_clock::now();
    int32_t ret = hbDNNInitializeFromFiles(&packed_, files, 4);
    if (ret != 0) {
      std::fprintf(stderr, "[FFS_ZC] hbDNNInitializeFromFiles failed: %d\n", ret);
      return ret;
    }
    double load_ms = elapsed_ms(t0);

    const char **names = nullptr;
    int32_t count = 0;
    ret = hbDNNGetModelNameList(&names, &count, packed_);
    if (ret != 0 || count != 4) {
      std::fprintf(stderr, "[FFS_ZC] hbDNNGetModelNameList failed: ret=%d count=%d\n", ret, count);
      return ret != 0 ? ret : -1;
    }

    for (int i = 0; i < count; ++i) {
      std::string nm(names[i]);
      ModelSlot *slot = nullptr;
      if (nm.find("M1_") != std::string::npos) slot = &m1_;
      else if (nm.find("M2_") != std::string::npos) slot = &m2_;
      else if (nm.find("M3_") != std::string::npos) slot = &m3_;
      else if (nm.find("M4_") != std::string::npos) slot = &m4_;
      if (!slot) {
        std::fprintf(stderr, "[FFS_ZC] Unexpected model name: %s\n", nm.c_str());
        return -2;
      }
      ret = load_slot(nm, slot);
      if (ret != 0) return ret;
    }
    if (!m1_.handle || !m2_.handle || !m3_.handle || !m4_.handle) {
      std::fprintf(stderr, "[FFS_ZC] Missing one of M1/M2/M3/M4 handles\n");
      return -3;
    }

    auto t_mem = std::chrono::steady_clock::now();
    ret = allocate_and_wire_buffers();
    if (ret != 0) return ret;
    double alloc_ms = elapsed_ms(t_mem);

    if (load_tm) {
      load_tm->load_models_ms = load_ms;
      load_tm->alloc_mem_ms = alloc_ms;
      load_tm->total_init_ms = elapsed_ms(t_all);
    }
    initialized_ = true;
    return 0;
  }

  int infer_bgr(const uint8_t *left_bgr_256x320, const uint8_t *right_bgr_256x320,
                float *out_disp_256x320, TimingOut *tm) {
    if (!initialized_) return -10;
    auto t_total = std::chrono::steady_clock::now();

    auto t0 = std::chrono::steady_clock::now();
    fuse_bgr_to_nchw_norm(left_bgr_256x320,
                          static_cast<float *>(left_mem_.virAddr));
    fuse_bgr_to_nchw_norm(right_bgr_256x320,
                          static_cast<float *>(right_mem_.virAddr));
    hbUCPMemFlush(&left_mem_, HB_SYS_MEM_CACHE_CLEAN);
    hbUCPMemFlush(&right_mem_, HB_SYS_MEM_CACHE_CLEAN);
    double pre_ms = elapsed_ms(t0);

    int ret = run_pipeline(out_disp_256x320, pre_ms, t_total, tm);
    return ret;
  }

  int infer_norm(const float *left_norm_nchw, const float *right_norm_nchw,
                 float *out_disp_256x320, TimingOut *tm) {
    if (!initialized_) return -10;
    auto t_total = std::chrono::steady_clock::now();

    auto t0 = std::chrono::steady_clock::now();
    std::memcpy(left_mem_.virAddr, left_norm_nchw, 3 * kPixels * sizeof(float));
    std::memcpy(right_mem_.virAddr, right_norm_nchw, 3 * kPixels * sizeof(float));
    hbUCPMemFlush(&left_mem_, HB_SYS_MEM_CACHE_CLEAN);
    hbUCPMemFlush(&right_mem_, HB_SYS_MEM_CACHE_CLEAN);
    double pre_ms = elapsed_ms(t0);

    return run_pipeline(out_disp_256x320, pre_ms, t_total, tm);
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
      std::fprintf(stderr, "[FFS_ZC] hbUCPMalloc(cached=%d, size=%llu) failed: %d\n",
                   (int)cached, (unsigned long long)size, ret);
      return ret;
    }
    owned_mems_.push_back(*out);
    return 0;
  }

  int allocate_and_wire_buffers() {
    int ret = 0;
    // 1. M1 inputs (cached for fast CPU write + cache clean)
    int idx_l = m1_.in_idx.at("left_image");
    int idx_r = m1_.in_idx.at("right_image");
    if ((ret = alloc_mem(m1_.in_tensors[idx_l].properties.alignedByteSize, true, &left_mem_)) != 0) return ret;
    if ((ret = alloc_mem(m1_.in_tensors[idx_r].properties.alignedByteSize, true, &right_mem_)) != 0) return ret;
    m1_.in_tensors[idx_l].sysMem = left_mem_;
    m1_.in_tensors[idx_r].sysMem = right_mem_;

    // 2. M1 outputs (all uncached BPU DMA; h_0 goes into h_pingpong_[0])
    for (size_t i = 0; i < m1_.out_names.size(); ++i) {
      const std::string &nm = m1_.out_names[i];
      hbUCPSysMem mem;
      if ((ret = alloc_mem(m1_.out_tensors[i].properties.alignedByteSize, false, &mem)) != 0) return ret;
      m1_.out_tensors[i].sysMem = mem;
      if (nm == "h_0") {
        h_buf_[0] = mem;
      }
    }
    // Second ping-pong buffer for h
    int idx_h0 = m1_.out_idx.at("h_0");
    if ((ret = alloc_mem(m1_.out_tensors[idx_h0].properties.alignedByteSize, false, &h_buf_[1])) != 0) return ret;

    // Wire M1 -> M2 inputs (zero-copy!)
    for (const char *nm : {"feat_l4", "feat_l8", "feat_l16", "feat_l32", "feat_r4"}) {
      int oi = m1_.out_idx.at(nm);
      int ii = m2_.in_idx.at(nm);
      if (!props_compatible(m1_.out_tensors[oi].properties, m2_.in_tensors[ii].properties, nm)) return -20;
      m2_.in_tensors[ii].sysMem = m1_.out_tensors[oi].sysMem;
    }

    // 3. M2 outputs (all uncached BPU DMA; init_disp goes into disp_buf_[0])
    for (size_t i = 0; i < m2_.out_names.size(); ++i) {
      const std::string &nm = m2_.out_names[i];
      hbUCPSysMem mem;
      if ((ret = alloc_mem(m2_.out_tensors[i].properties.alignedByteSize, false, &mem)) != 0) return ret;
      m2_.out_tensors[i].sysMem = mem;
      if (nm == "init_disp") {
        disp_buf_[0] = mem;
      }
    }
    // Second ping-pong buffer for disp
    int idx_idisp = m2_.out_idx.at("init_disp");
    if ((ret = alloc_mem(m2_.out_tensors[idx_idisp].properties.alignedByteSize, false, &disp_buf_[1])) != 0) return ret;

    // 4. Wire static M3 inputs from M1 & M2 (zero-copy! Never touched again!)
    for (const char *nm : {"inp", "att", "att_inv"}) {
      int oi = m1_.out_idx.at(nm);
      int ii = m3_.in_idx.at(nm);
      if (!props_compatible(m1_.out_tensors[oi].properties, m3_.in_tensors[ii].properties, nm)) return -21;
      m3_.in_tensors[ii].sysMem = m1_.out_tensors[oi].sysMem;
    }
    for (const char *nm : {"geo_vol_lvl0", "geo_vol_lvl1", "init_corr_lvl0", "init_corr_lvl1"}) {
      int oi = m2_.out_idx.at(nm);
      int ii = m3_.in_idx.at(nm);
      if (!props_compatible(m2_.out_tensors[oi].properties, m3_.in_tensors[ii].properties, nm)) return -22;
      m3_.in_tensors[ii].sysMem = m2_.out_tensors[oi].sysMem;
    }

    // Verify ping-pong disp & h compatibility across M2/M1 -> M3 -> M4
    m3_disp_in_idx_ = m3_.in_idx.at("disp_in");
    m3_h_in_idx_ = m3_.in_idx.at("h_in");
    m3_disp_out_idx_ = m3_.out_idx.at("disp_out");
    m3_h_out_idx_ = m3_.out_idx.at("h_out");
    if (!props_compatible(m2_.out_tensors[idx_idisp].properties, m3_.in_tensors[m3_disp_in_idx_].properties, "disp_in")) return -23;
    if (!props_compatible(m3_.out_tensors[m3_disp_out_idx_].properties, m3_.in_tensors[m3_disp_in_idx_].properties, "disp_out")) return -24;
    if (!props_compatible(m1_.out_tensors[idx_h0].properties, m3_.in_tensors[m3_h_in_idx_].properties, "h_in")) return -25;
    if (!props_compatible(m3_.out_tensors[m3_h_out_idx_].properties, m3_.in_tensors[m3_h_in_idx_].properties, "h_out")) return -26;

    // 5. Wire M4 inputs & allocate M4 output (cached for fast CPU readback)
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

    return 0;
  }

  int run_one(ModelSlot &slot) {
    hbUCPTaskHandle_t task = nullptr;
    int32_t ret = hbDNNInferV2(&task, slot.out_tensors.data(),
                               slot.in_tensors.data(), slot.handle);
    if (ret != 0) {
      std::fprintf(stderr, "[FFS_ZC] hbDNNInferV2(%s) failed: %d\n", slot.name.c_str(), ret);
      return ret;
    }
    hbUCPSchedParam sched;
    HB_UCP_INITIALIZE_SCHED_PARAM(&sched);
    sched.backend = HB_UCP_BPU_CORE_0;
    ret = hbUCPSubmitTask(task, &sched);
    if (ret != 0) {
      std::fprintf(stderr, "[FFS_ZC] hbUCPSubmitTask(%s) failed: %d\n", slot.name.c_str(), ret);
      hbUCPReleaseTask(task);
      return ret;
    }
    ret = hbUCPWaitTaskDone(task, 0);
    int32_t r2 = hbUCPReleaseTask(task);
    if (ret != 0) {
      std::fprintf(stderr, "[FFS_ZC] hbUCPWaitTaskDone(%s) failed: %d\n", slot.name.c_str(), ret);
      return ret;
    }
    return r2;
  }

  int run_pipeline(float *out_disp_256x320, double pre_ms,
                   std::chrono::steady_clock::time_point t_total,
                   TimingOut *tm) {
    auto t_bpu = std::chrono::steady_clock::now();

    auto t0 = std::chrono::steady_clock::now();
    int ret = run_one(m1_);
    if (ret != 0) return ret;
    double m1_ms = elapsed_ms(t0);

    t0 = std::chrono::steady_clock::now();
    ret = run_one(m2_);
    if (ret != 0) return ret;
    double m2_ms = elapsed_ms(t0);

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters_; ++i) {
      int src_b = i & 1;
      int dst_b = (i + 1) & 1;
      m3_.in_tensors[m3_disp_in_idx_].sysMem = disp_buf_[src_b];
      m3_.in_tensors[m3_h_in_idx_].sysMem = h_buf_[src_b];
      m3_.out_tensors[m3_disp_out_idx_].sysMem = disp_buf_[dst_b];
      m3_.out_tensors[m3_h_out_idx_].sysMem = h_buf_[dst_b];
      ret = run_one(m3_);
      if (ret != 0) return ret;
    }
    double m3_ms = elapsed_ms(t0);

    int final_b = iters_ & 1;
    m4_.in_tensors[m4_disp_in_idx_].sysMem = disp_buf_[final_b];
    m4_.in_tensors[m4_h_in_idx_].sysMem = h_buf_[final_b];

    t0 = std::chrono::steady_clock::now();
    ret = run_one(m4_);
    if (ret != 0) return ret;
    double m4_ms = elapsed_ms(t0);

    double bpu_e2e_ms = elapsed_ms(t_bpu);

    hbUCPMemFlush(&disp_final_mem_, HB_SYS_MEM_CACHE_INVALIDATE);
    std::memcpy(out_disp_256x320, disp_final_mem_.virAddr,
                kPixels * sizeof(float));

    double total_e2e_ms = elapsed_ms(t_total);
    if (tm) {
      tm->preproc_ms = pre_ms;
      tm->m1_ms = m1_ms;
      tm->m2_ms = m2_ms;
      tm->m3_total_ms = m3_ms;
      tm->m4_ms = m4_ms;
      tm->bpu_e2e_ms = bpu_e2e_ms;
      tm->total_e2e_ms = total_e2e_ms;
    }
    return 0;
  }

  void cleanup() {
    for (auto &mem : owned_mems_) {
      hbUCPFree(&mem);
    }
    owned_mems_.clear();
    if (packed_) {
      hbDNNRelease(packed_);
      packed_ = nullptr;
    }
    initialized_ = false;
  }

  hbDNNPackedHandle_t packed_ = nullptr;
  ModelSlot m1_, m2_, m3_, m4_;
  hbUCPSysMem left_mem_{}, right_mem_{}, disp_final_mem_{};
  hbUCPSysMem disp_buf_[2]{}, h_buf_[2]{};
  std::vector<hbUCPSysMem> owned_mems_;
  int m3_disp_in_idx_ = -1, m3_h_in_idx_ = -1;
  int m3_disp_out_idx_ = -1, m3_h_out_idx_ = -1;
  int m4_disp_in_idx_ = -1, m4_h_in_idx_ = -1;
  int iters_ = 8;
  bool initialized_ = false;
};

}  // namespace

extern "C" {

void *ffs_zc_create(const char *m1_path, const char *m2_path,
                    const char *m3_path, const char *m4_path, int iters,
                    double *load_timings_3) {
  auto *eng = new FFSTierCZeroCopy();
  LoadTimingOut lt{};
  int ret = eng->init(m1_path, m2_path, m3_path, m4_path, iters, &lt);
  if (ret != 0) {
    delete eng;
    return nullptr;
  }
  if (load_timings_3) {
    load_timings_3[0] = lt.load_models_ms;
    load_timings_3[1] = lt.alloc_mem_ms;
    load_timings_3[2] = lt.total_init_ms;
  }
  return static_cast<void *>(eng);
}

int ffs_zc_infer_bgr(void *handle, const uint8_t *left_bgr_256x320,
                     const uint8_t *right_bgr_256x320, float *out_disp_256x320,
                     double *timings_7) {
  if (!handle) return -1;
  auto *eng = static_cast<FFSTierCZeroCopy *>(handle);
  TimingOut tm{};
  int ret = eng->infer_bgr(left_bgr_256x320, right_bgr_256x320,
                           out_disp_256x320, &tm);
  if (ret == 0 && timings_7) {
    timings_7[0] = tm.preproc_ms;
    timings_7[1] = tm.m1_ms;
    timings_7[2] = tm.m2_ms;
    timings_7[3] = tm.m3_total_ms;
    timings_7[4] = tm.m4_ms;
    timings_7[5] = tm.bpu_e2e_ms;
    timings_7[6] = tm.total_e2e_ms;
  }
  return ret;
}

int ffs_zc_infer_norm(void *handle, const float *left_norm_nchw,
                      const float *right_norm_nchw, float *out_disp_256x320,
                      double *timings_7) {
  if (!handle) return -1;
  auto *eng = static_cast<FFSTierCZeroCopy *>(handle);
  TimingOut tm{};
  int ret = eng->infer_norm(left_norm_nchw, right_norm_nchw,
                            out_disp_256x320, &tm);
  if (ret == 0 && timings_7) {
    timings_7[0] = tm.preproc_ms;
    timings_7[1] = tm.m1_ms;
    timings_7[2] = tm.m2_ms;
    timings_7[3] = tm.m3_total_ms;
    timings_7[4] = tm.m4_ms;
    timings_7[5] = tm.bpu_e2e_ms;
    timings_7[6] = tm.total_e2e_ms;
  }
  return ret;
}

void ffs_zc_destroy(void *handle) {
  if (handle) {
    delete static_cast<FFSTierCZeroCopy *>(handle);
  }
}

}  // extern "C"
