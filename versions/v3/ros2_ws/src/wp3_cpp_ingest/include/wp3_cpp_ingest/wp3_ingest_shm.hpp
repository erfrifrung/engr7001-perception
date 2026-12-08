#pragma once
// Lock-free multi-slot POSIX Shared Memory layout between native C++ wp3_cpp_ingest
// and Python wp3_live_node (plus parallel out-of-process stitcher / advisory workers).
//
// Safety contract (Astra-hardened):
// - Versioned magic + layout_version + total_bytes + producer_generation nonce.
// - Per-slot monotonic even/odd sequence counter (odd = write in progress, even = published).
// - 4-slot ring per camera RGB and Depth stream so the writer rotates away from the
//   most recently published slots while readers copy out and verify seq_before == seq_after.
// - Preserves exact original ROS header stamp_ns and rx_ns (never refreshed on SHM read).
// - Separate CLOCK_MONOTONIC heartbeat for liveness independent of ROS/wall clock.

#include <atomic>
#include <cstdint>

namespace wp3_shm {

constexpr uint32_t kMagic = 0x57503349u;  // "WP3I"
constexpr uint32_t kLayoutVersion = 1u;
constexpr uint32_t kMaxCams = 3u;         // 0=wrist, 1=side/tripod, 2=third
constexpr uint32_t kNumFrameSlots = 4u;
constexpr uint32_t kMaxWidth = 1280u;
constexpr uint32_t kMaxHeight = 720u;
constexpr uint32_t kMaxRgbBytes = kMaxWidth * kMaxHeight * 3u;    // 2,764,800 B
constexpr uint32_t kMaxDepthBytes = kMaxWidth * kMaxHeight * 2u;  // 1,843,200 B
constexpr uint32_t kJointRingSize = 64u;
constexpr uint32_t kGyroRingSize = 64u;
constexpr uint32_t kMaxJoints = 16u;

constexpr uint32_t kEncUnknown = 0u;
constexpr uint32_t kEncRgb8 = 1u;
constexpr uint32_t kEncBgr8 = 2u;
constexpr uint32_t kEnc16UC1 = 3u;
constexpr uint32_t kEnc32FC1 = 4u;

struct alignas(64) CameraInfoSlot {
  std::atomic<uint64_t> seq;
  uint32_t valid;
  uint32_t width;
  uint32_t height;
  uint32_t _pad0;
  double K[9];
  double D[8];
  char frame_id[64];
};

struct alignas(64) RgbSlot {
  std::atomic<uint64_t> seq;
  int64_t stamp_ns;
  int64_t rx_ns;
  int64_t rx_mono_ns;
  uint32_t width;
  uint32_t height;
  uint32_t step;
  uint32_t data_bytes;
  uint32_t encoding_code;
  uint32_t _pad0;
  char frame_id[64];
  uint8_t data[kMaxRgbBytes];
};

struct alignas(64) DepthSlot {
  std::atomic<uint64_t> seq;
  int64_t stamp_ns;
  int64_t rx_ns;
  int64_t rx_mono_ns;
  uint32_t width;
  uint32_t height;
  uint32_t step;
  uint32_t data_bytes;
  uint32_t encoding_code;
  uint32_t _pad0;
  char frame_id[64];
  uint8_t data[kMaxDepthBytes];
};

struct alignas(64) CameraChannel {
  std::atomic<uint64_t> rgb_write_idx;
  std::atomic<uint64_t> depth_write_idx;
  std::atomic<uint64_t> rgb_rx_count;
  std::atomic<uint64_t> depth_rx_count;
  std::atomic<uint64_t> dropped_oversize;
  CameraInfoSlot cinfo;
  RgbSlot rgb[kNumFrameSlots];
  DepthSlot depth[kNumFrameSlots];
};

struct alignas(64) JointSlot {
  std::atomic<uint64_t> seq;
  int64_t stamp_ns;
  int64_t rx_ns;
  uint32_t n_joints;
  uint32_t _pad0;
  char names[kMaxJoints][32];
  double positions[kMaxJoints];
  double velocities[kMaxJoints];
};

struct alignas(64) GyroSlot {
  std::atomic<uint64_t> seq;
  int64_t stamp_ns;
  int64_t rx_ns;
  double wx;
  double wy;
  double wz;
};

struct alignas(64) ShmHeader {
  uint32_t magic;
  uint32_t layout_version;
  uint32_t header_bytes;
  uint32_t _pad0;
  uint64_t total_bytes;
  uint64_t producer_pid;
  uint64_t producer_generation;
  std::atomic<uint32_t> ready;  // 0=init, 1=ready, 2=shutdown
  uint32_t _pad1;
  std::atomic<uint64_t> global_frame_seq;
  std::atomic<int64_t> producer_heartbeat_mono_ns;
  std::atomic<uint64_t> joint_write_idx;
  std::atomic<uint64_t> gyro_write_idx;
  // Byte offsets exported in header so Python client verifies exact struct layout at runtime!
  uint64_t off_cams;
  uint64_t stride_cam;
  uint64_t off_cam_cinfo;
  uint64_t off_cam_rgb;
  uint64_t stride_rgb;
  uint64_t off_rgb_data;
  uint64_t off_cam_depth;
  uint64_t stride_depth;
  uint64_t off_depth_data;
  uint64_t off_joints;
  uint64_t stride_joint;
  uint64_t off_gyro;
  uint64_t stride_gyro;
};

struct ShmLayout {
  ShmHeader hdr;
  CameraChannel cams[kMaxCams];
  JointSlot joints[kJointRingSize];
  GyroSlot gyro[kGyroRingSize];
};

}  // namespace wp3_shm
