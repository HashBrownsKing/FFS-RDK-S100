// RMSL321 Stereo Infrared Capture Bridge for Fast-FoundationStereo Tier C
// Wraps Rockchip RMSLSDK 1.0.9 (librmsl_sdk.so) into a clean C ABI for Python ctypes.
//
// Extracts Left & Right Y8 infrared frames from RMSL321's combined NV12 IR stream
// (540x1280 -> two 540x640 planes -> rotated 90 deg CW -> 640x540 landscape L/R),
// matching official sdk_capture_sync_preview.cpp exactly.

#include "rmsl/rmsl.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

namespace {

static void rotate_90_cw(const uint8_t *src, int src_w, int src_h, size_t src_stride,
                         uint8_t *dst) {
  // src: (src_h, src_w) -> dst: (dst_h = src_w, dst_w = src_h)
  const int dst_w = src_h;
  for (int y = 0; y < src_h; ++y) {
    const uint8_t *row = src + static_cast<size_t>(y) * src_stride;
    const int dst_x = src_h - 1 - y;
    for (int x = 0; x < src_w; ++x) {
      dst[static_cast<size_t>(x) * dst_w + dst_x] = row[x];
    }
  }
}

class RMSL321Capture {
 public:
  RMSL321Capture() = default;
  ~RMSL321Capture() { close(); }

  int open(int high_res, int *out_w, int *out_h) {
    auto devices = ctx_.queryDeviceList();
    if (devices.getCount() == 0) {
      std::fprintf(stderr, "[RMSL321] No RMSL device found.\n");
      return -1;
    }
    dev_ = devices.sharedDevice(0);
    if (!dev_) {
      std::fprintf(stderr, "[RMSL321] Invalid device handle.\n");
      return -2;
    }

    // Best-effort: disable IR structured-light laser projector to reduce USB power
    // draw (prevents brownout disconnects) and remove speckle dots for passive stereo.
    if (auto pec = dev_->setProjectorEnabled(false)) {
      std::fprintf(stderr, "[RMSL321] Note: setProjectorEnabled(false) returned: %s\n",
                   pec.message().c_str());
    } else {
      std::fprintf(stderr, "[RMSL321] Laser projector disabled (passive stereo mode).\n");
    }

    rmsl::Config cfg;
    // Enable lowest-overhead Color + Depth alongside Infrared (required in rgb+depth+ir mode)
    const auto color_profs = dev_->queryStreamProfiles(rmsl::StreamType::Color);
    for (const auto &p : color_profs) {
      if (p.width() == 640 && p.height() == 360 && p.fps() == 10) {
        cfg.enableStream(p);
        break;
      }
    }
    const auto depth_profs = dev_->queryStreamProfiles(rmsl::StreamType::Depth);
    for (const auto &p : depth_profs) {
      if (p.width() == 320 && p.height() == 176) {
        cfg.enableStream(p);
        break;
      }
    }

    const int target_ir_w = high_res ? 1080 : 540;
    const int target_ir_h = high_res ? 2560 : 1280;
    bool ir_ok = false;
    const auto ir_profs = dev_->queryStreamProfiles(rmsl::StreamType::Infrared);
    for (const auto &p : ir_profs) {
      if (p.width() == target_ir_w && p.height() == target_ir_h) {
        cfg.enableStream(p);
        ir_ok = true;
        break;
      }
    }
    if (!ir_ok && !ir_profs.empty()) {
      cfg.enableStream(ir_profs.back());
      ir_ok = true;
    }
    if (!ir_ok) {
      std::fprintf(stderr, "[RMSL321] No Infrared stream profile available.\n");
      return -3;
    }

    pipe_ = std::make_unique<rmsl::Pipeline>(dev_);
    if (auto ec = pipe_->start(cfg)) {
      std::fprintf(stderr,
                   "[RMSL321] pipeline.start() failed: %s (check USB 3.0 cable/port!)\n",
                   ec.message().c_str());
      pipe_.reset();
      return -4;
    }

    // Output is rotated 90 deg CW: width = raw_h / 2 (640 or 1280), height = raw_w (540 or 1080)
    out_w_ = target_ir_h / 2;
    out_h_ = target_ir_w;
    if (out_w) *out_w = out_w_;
    if (out_h) *out_h = out_h_;
    started_ = true;
    std::fprintf(stderr, "[RMSL321] Opened successfully! Rotated IR stereo output: %dx%d Y8\n",
                 out_w_, out_h_);
    return 0;
  }

  int read(uint8_t *left_y8, uint8_t *right_y8, int timeout_ms) {
    if (!started_ || !pipe_) return -1;
    rmsl::FrameSet fs;
    if (auto ec = pipe_->waitForFrames(&fs, std::chrono::milliseconds(timeout_ms))) {
      return -2;
    }

    // Prefer SDK split getInfraredLeft/Right if available
    auto irl = fs.getInfraredLeft();
    auto irr = fs.getInfraredRight();
    if (irl && irr && irl->getData() && irr->getData()) {
      const int sw = irl->getWidth();
      const int sh = irl->getHeight();
      const size_t st_l = irl->getStrideBytes() ? irl->getStrideBytes() : static_cast<size_t>(sw);
      const size_t st_r = irr->getStrideBytes() ? irr->getStrideBytes() : static_cast<size_t>(sw);
      if (sh == out_w_ && sw == out_h_) {
        rotate_90_cw(irl->getData(), sw, sh, st_l, left_y8);
        rotate_90_cw(irr->getData(), sw, sh, st_r, right_y8);
        return 0;
      }
    }

    // Fallback: parse combined NV12 IR frame per sdk_capture_sync_preview.cpp
    auto ir = fs.getInfrared();
    if (!ir || !ir->getData()) return -3;
    const int full_w = ir->getWidth();
    const int single_h = ir->getHeight() / 2;
    const size_t stride = ir->getStrideBytes() ? ir->getStrideBytes() : static_cast<size_t>(full_w);
    const size_t single_y = stride * static_cast<size_t>(single_h);
    const size_t single_nv12 = single_y + single_y / 2;
    if (ir->getDataSize() < single_nv12 * 2 || single_h != out_w_ || full_w != out_h_) {
      return -4;
    }
    const uint8_t *pixels = ir->getData();
    rotate_90_cw(pixels, full_w, single_h, stride, left_y8);
    rotate_90_cw(pixels + single_nv12, full_w, single_h, stride, right_y8);
    return 0;
  }

  void close() {
    if (pipe_) {
      if (started_) {
        pipe_->stop();
      }
      pipe_.reset();
    }
    dev_.reset();
    started_ = false;
  }

 private:
  rmsl::Context ctx_;
  std::shared_ptr<rmsl::Device> dev_;
  std::unique_ptr<rmsl::Pipeline> pipe_;
  int out_w_ = 640;
  int out_h_ = 540;
  bool started_ = false;
};

}  // namespace

extern "C" {

void *rmsl_cap_open(int high_res, int *out_w, int *out_h) {
  auto *cap = new RMSL321Capture();
  if (cap->open(high_res, out_w, out_h) != 0) {
    delete cap;
    return nullptr;
  }
  return static_cast<void *>(cap);
}

int rmsl_cap_read(void *handle, uint8_t *left_y8, uint8_t *right_y8, int timeout_ms) {
  if (!handle) return -1;
  return static_cast<RMSL321Capture *>(handle)->read(left_y8, right_y8, timeout_ms);
}

void rmsl_cap_close(void *handle) {
  if (handle) {
    delete static_cast<RMSL321Capture *>(handle);
  }
}

}  // extern "C"
