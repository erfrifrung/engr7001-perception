// Native C++ ROS 2 Jazzy Zero-GIL Sensor Ingest Daemon (wp3_cpp_ingest)
// Subscribes to 2-3 RealSense RGB+Depth+CameraInfo streams, /joint_states, and wrist /gyro/sample
// in pure C++ (no Python GIL!) and publishes lock-free multi-slot frames into POSIX Shared Memory.

#include "wp3_cpp_ingest/wp3_ingest_shm.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>

namespace {

std::atomic<wp3_shm::ShmLayout*> g_shm_ptr{nullptr};

int64_t monotonic_ns() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
}

uint32_t parse_encoding(const std::string& enc) {
  if (enc == "rgb8") return wp3_shm::kEncRgb8;
  if (enc == "bgr8") return wp3_shm::kEncBgr8;
  if (enc == "16UC1" || enc == "mono16") return wp3_shm::kEnc16UC1;
  if (enc == "32FC1") return wp3_shm::kEnc32FC1;
  return wp3_shm::kEncUnknown;
}

void copy_cstr(char* dst, size_t cap, const std::string& src) {
  if (cap == 0) return;
  const size_t n = std::min(cap - 1, src.size());
  if (n > 0) std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

}  // namespace

class WP3CppIngestNode : public rclcpp::Node {
 public:
  WP3CppIngestNode() : Node("wp3_cpp_ingest") {
    this->declare_parameter<std::string>("wrist_ns", "/perception/wrist");
    this->declare_parameter<std::string>("side_ns", "/perception/tripod");
    this->declare_parameter<std::string>("third_ns", "");
    this->declare_parameter<std::string>("shm_name", "");
    this->declare_parameter<bool>("subscribe_gyro", true);

    const auto wrist_ns = this->get_parameter("wrist_ns").as_string();
    const auto side_ns = this->get_parameter("side_ns").as_string();
    const auto third_ns = this->get_parameter("third_ns").as_string();
    const bool sub_gyro = this->get_parameter("subscribe_gyro").as_bool();

    std::string shm_name = this->get_parameter("shm_name").as_string();
    if (shm_name.empty()) {
      const char* dom = std::getenv("ROS_DOMAIN_ID");
      std::string dom_s = (dom && dom[0]) ? std::string(dom) : "0";
      shm_name = "/wp3_ingest_v1_d" + dom_s;
    }
    if (shm_name[0] != '/') shm_name = "/" + shm_name;
    shm_name_ = shm_name;

    init_shm();

    cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions sub_opts;
    sub_opts.callback_group = cb_group_;

    auto img_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
    auto state_qos = rclcpp::QoS(rclcpp::KeepLast(10)).best_effort().durability_volatile();

    const std::vector<std::pair<int, std::string>> cams = {
        {0, wrist_ns},
        {1, side_ns},
        {2, third_ns},
    };
    for (const auto& [idx, ns] : cams) {
      if (ns.empty()) continue;
      configured_[idx] = true;
      rgb_subs_.push_back(this->create_subscription<sensor_msgs::msg::Image>(
          ns + "/color/image_raw", img_qos,
          [this, idx](sensor_msgs::msg::Image::ConstSharedPtr msg) { this->on_rgb(idx, msg); },
          sub_opts));
      depth_subs_.push_back(this->create_subscription<sensor_msgs::msg::Image>(
          ns + "/aligned_depth_to_color/image_raw", img_qos,
          [this, idx](sensor_msgs::msg::Image::ConstSharedPtr msg) { this->on_depth(idx, msg); },
          sub_opts));
      cinfo_subs_.push_back(this->create_subscription<sensor_msgs::msg::CameraInfo>(
          ns + "/color/camera_info", img_qos,
          [this, idx](sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) { this->on_cinfo(idx, msg); },
          sub_opts));
      RCLCPP_INFO(this->get_logger(), "Subscribed C++ camera[%d]: %s", idx, ns.c_str());
    }

    // Joint states: use best_effort (compatible with both reliable and best_effort publishers in ROS 2!)
    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", state_qos,
        [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) { this->on_joint(msg); },
        sub_opts);

    if (sub_gyro && !wrist_ns.empty()) {
      gyro_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
          wrist_ns + "/gyro/sample", state_qos,
          [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) { this->on_gyro(msg); },
          sub_opts);
    }

    hb_timer_ = this->create_wall_timer(
        std::chrono::milliseconds(100),
        [this]() {
          if (owns_segment()) {
            shm_->hdr.producer_heartbeat_mono_ns.store(monotonic_ns(), std::memory_order_release);
          }
        },
        cb_group_);

    health_pub_ = this->create_publisher<std_msgs::msg::String>(
        "/wp3_live/ingest_health", rclcpp::QoS(1).reliable().transient_local());
    health_timer_ = this->create_wall_timer(std::chrono::milliseconds(500), [this]() { publish_health(); });

    // Mark SHM fully ready AFTER all subscriptions & offsets are initialized
    shm_->hdr.producer_heartbeat_mono_ns.store(monotonic_ns(), std::memory_order_release);
    shm_->hdr.ready.store(1u, std::memory_order_release);

    RCLCPP_INFO(this->get_logger(),
                "WP3 shared memory initialized: shm=%s bytes=%zu pid=%lu gen=%lu; see /wp3_live/ingest_health for camera readiness",
                shm_name_.c_str(), sizeof(wp3_shm::ShmLayout),
                static_cast<unsigned long>(shm_->hdr.producer_pid),
                static_cast<unsigned long>(shm_->hdr.producer_generation));
  }

  ~WP3CppIngestNode() override {
    if (shm_) {
      // 11 Dec: only mark the segment shut down if it is still ours. A second ingest started on the same
      // segment (relaunch while the old process was still exiting) re-initialises it with a new generation;
      // the old process must not flip ready=2 under the new one, which made the live node see
      // "shm_producer_offline" although the new ingest was running.
      if (owns_segment()) shm_->hdr.ready.store(2u, std::memory_order_release);
      g_shm_ptr.store(nullptr, std::memory_order_release);
      munmap(shm_, sizeof(wp3_shm::ShmLayout));
      shm_ = nullptr;
    }
    if (shm_fd_ >= 0) {
      close(shm_fd_);
      shm_fd_ = -1;
    }
  }

 private:
  void publish_health() {
    constexpr const char* roles[] = {"wrist", "tripod", "third"};
    constexpr int64_t max_receive_age_ns = 1'000'000'000LL;
    const auto now = monotonic_ns();
    const auto fresh = [now](const auto& value) {
      const int64_t received = value.load(std::memory_order_relaxed);
      return received > 0 && now - received <= max_receive_age_ns;
    };
    std::ostringstream roles_json;
    std::string missing;
    int count = 0;
    const bool owned = owns_segment();
    for (size_t index = 0; index < configured_.size(); ++index) {
      if (index > 0) roles_json << ',';
      const bool rgb = fresh(last_rgb_[index]);
      const bool depth = fresh(last_depth_[index]);
      const bool info = has_info_[index].load(std::memory_order_relaxed);
      const bool configured = configured_[index];
      count += configured;
      if (configured && !(rgb && depth && info)) {
        if (!missing.empty()) missing += ", ";
        missing += roles[index];
        if (!rgb) missing += "/rgb";
        if (!depth) missing += "/depth";
        if (!info) missing += "/camera_info";
      }
      const auto age_ms = [now](const auto& value) -> long long {
        const int64_t received = value.load(std::memory_order_relaxed);
        return received > 0 ? static_cast<long long>((now - received) / 1'000'000LL) : -1LL;
      };
      const auto& ch = shm_->cams[index];
      roles_json << '"' << roles[index] << "\":{\"configured\":" << std::boolalpha << configured
                 << ",\"rgb_recent\":" << rgb << ",\"depth_recent\":" << depth
                 << ",\"camera_info\":" << info
                 << ",\"rgb_age_ms\":" << age_ms(last_rgb_[index])
                 << ",\"depth_age_ms\":" << age_ms(last_depth_[index])
                 << ",\"rgb_rx\":" << ch.rgb_rx_count.load(std::memory_order_relaxed)
                 << ",\"depth_rx\":" << ch.depth_rx_count.load(std::memory_order_relaxed)
                 << ",\"dropped_oversize\":" << ch.dropped_oversize.load(std::memory_order_relaxed)
                 << ",\"bad_encoding\":" << bad_encoding_[index].load(std::memory_order_relaxed) << '}';
    }
    const bool ready = owned && count > 0 && missing.empty();
    if (ready && !ready_logged_) {
      RCLCPP_INFO(get_logger(), "Camera ingest ready: %d configured views", count);
      ready_logged_ = true;
    } else if (!ready) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Camera ingest waiting for: %s",
                           !owned ? "nothing (superseded by a newer wp3_cpp_ingest on the same segment; stop this one)"
                                  : (count > 0 ? missing.c_str() : "camera configuration"));
      ready_logged_ = false;
    }
    std_msgs::msg::String message;
    message.data = std::string("{\"configured_ready\":") + (ready ? "true" : "false") +
        ",\"all_three_ready\":" + (ready && count == 3 ? "true" : "false") +
        ",\"configured_views\":" + std::to_string(count) +
        ",\"missing\":\"" + missing + "\"" +
        ",\"owns_segment\":" + (owned ? "true" : "false") +
        ",\"pid\":" + std::to_string(static_cast<long long>(getpid())) +
        ",\"generation\":" + std::to_string(static_cast<unsigned long long>(my_generation_)) +
        ",\"shm\":\"" + shm_name_ + "\"" +
        ",\"views\":{" + roles_json.str() + "}}";
    health_pub_->publish(message);
  }

  void init_shm() {
    shm_fd_ = shm_open(shm_name_.c_str(), O_CREAT | O_RDWR, 0666);
    if (shm_fd_ < 0) {
      throw std::runtime_error("shm_open failed for " + shm_name_);
    }
    if (ftruncate(shm_fd_, static_cast<off_t>(sizeof(wp3_shm::ShmLayout))) != 0) {
      close(shm_fd_);
      throw std::runtime_error("ftruncate failed for " + shm_name_);
    }
    void* ptr = mmap(nullptr, sizeof(wp3_shm::ShmLayout), PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0);
    if (ptr == MAP_FAILED) {
      close(shm_fd_);
      throw std::runtime_error("mmap failed for " + shm_name_);
    }
    shm_ = static_cast<wp3_shm::ShmLayout*>(ptr);
    g_shm_ptr.store(shm_, std::memory_order_release);

    // 11 Dec: warn if another ingest is still alive on this segment (relaunch without pkill). It is
    // superseded below (new generation) and stops writing, but two processes still double the camera load.
    {
      const auto& old = shm_->hdr;
      const uint64_t old_pid = old.producer_pid;
      const int64_t old_hb = old.producer_heartbeat_mono_ns.load(std::memory_order_acquire);
      if (old.magic == wp3_shm::kMagic && old.ready.load(std::memory_order_acquire) == 1u && old_pid != 0 &&
          old_pid != static_cast<uint64_t>(getpid()) && ::kill(static_cast<pid_t>(old_pid), 0) == 0 &&
          monotonic_ns() - old_hb < 2'000'000'000LL) {
        RCLCPP_WARN(this->get_logger(),
                    "Another wp3_cpp_ingest (pid %llu) is still running on %s. This one takes over the segment and "
                    "the old one stops writing; kill it to free CPU: pkill -f wp3_cpp_ingest_node before relaunching.",
                    static_cast<unsigned long long>(old_pid), shm_name_.c_str());
      }
    }

    // Mark not-ready while zeroing and writing header layout offsets
    shm_->hdr.ready.store(0u, std::memory_order_release);
    std::memset(static_cast<void*>(shm_), 0, sizeof(wp3_shm::ShmLayout));

    std::random_device rd;
    uint64_t gen = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(monotonic_ns());
    if (gen == 0) gen = 1;
    my_generation_ = gen;

    auto& h = shm_->hdr;
    h.magic = wp3_shm::kMagic;
    h.layout_version = wp3_shm::kLayoutVersion;
    h.header_bytes = static_cast<uint32_t>(sizeof(wp3_shm::ShmHeader));
    h.total_bytes = static_cast<uint64_t>(sizeof(wp3_shm::ShmLayout));
    h.producer_pid = static_cast<uint64_t>(getpid());
    h.producer_generation = gen;
    h.off_cams = offsetof(wp3_shm::ShmLayout, cams);
    h.stride_cam = sizeof(wp3_shm::CameraChannel);
    h.off_cam_cinfo = offsetof(wp3_shm::CameraChannel, cinfo);
    h.off_cam_rgb = offsetof(wp3_shm::CameraChannel, rgb);
    h.stride_rgb = sizeof(wp3_shm::RgbSlot);
    h.off_rgb_data = offsetof(wp3_shm::RgbSlot, data);
    h.off_cam_depth = offsetof(wp3_shm::CameraChannel, depth);
    h.stride_depth = sizeof(wp3_shm::DepthSlot);
    h.off_depth_data = offsetof(wp3_shm::DepthSlot, data);
    h.off_joints = offsetof(wp3_shm::ShmLayout, joints);
    h.stride_joint = sizeof(wp3_shm::JointSlot);
    h.off_gyro = offsetof(wp3_shm::ShmLayout, gyro);
    h.stride_gyro = sizeof(wp3_shm::GyroSlot);
    std::atomic_thread_fence(std::memory_order_release);
  }

  void on_rgb(int cam_idx, const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
    if (!owns_segment() || cam_idx < 0 || cam_idx >= static_cast<int>(wp3_shm::kMaxCams)) return;
    auto& ch = shm_->cams[cam_idx];
    const size_t nbytes = msg->data.size();
    if (nbytes == 0 || nbytes > wp3_shm::kMaxRgbBytes) {
      ch.dropped_oversize.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    const int64_t rx_ns = this->get_clock()->now().nanoseconds();
    const int64_t rx_mono = monotonic_ns();
    const int64_t stamp_ns =
        static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
        static_cast<int64_t>(msg->header.stamp.nanosec);

    const uint64_t idx = ch.rgb_write_idx.fetch_add(1, std::memory_order_acq_rel) % wp3_shm::kNumFrameSlots;
    auto& slot = ch.rgb[idx];

    const uint64_t s = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(s + 1, std::memory_order_release);  // odd = writing

    slot.stamp_ns = stamp_ns;
    slot.rx_ns = rx_ns;
    slot.rx_mono_ns = rx_mono;
    slot.width = msg->width;
    slot.height = msg->height;
    slot.step = msg->step;
    slot.data_bytes = static_cast<uint32_t>(nbytes);
    const auto encoding = parse_encoding(msg->encoding);
    slot.encoding_code = encoding;
    copy_cstr(slot.frame_id, sizeof(slot.frame_id), msg->header.frame_id);
    std::memcpy(slot.data, msg->data.data(), nbytes);

    std::atomic_thread_fence(std::memory_order_release);
    slot.seq.store(s + 2, std::memory_order_release);  // even = published
    if (stamp_ns > 0 && (encoding == wp3_shm::kEncRgb8 || encoding == wp3_shm::kEncBgr8)) {
      last_rgb_[cam_idx].store(rx_mono, std::memory_order_relaxed);
    } else {
      bad_encoding_[cam_idx].fetch_add(1, std::memory_order_relaxed);
    }
    ch.rgb_rx_count.fetch_add(1, std::memory_order_relaxed);
    shm_->hdr.producer_heartbeat_mono_ns.store(rx_mono, std::memory_order_relaxed);
    shm_->hdr.global_frame_seq.fetch_add(1, std::memory_order_release);
  }

  void on_depth(int cam_idx, const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
    if (!owns_segment() || cam_idx < 0 || cam_idx >= static_cast<int>(wp3_shm::kMaxCams)) return;
    auto& ch = shm_->cams[cam_idx];
    const size_t nbytes = msg->data.size();
    if (nbytes == 0 || nbytes > wp3_shm::kMaxDepthBytes) {
      ch.dropped_oversize.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    const int64_t rx_ns = this->get_clock()->now().nanoseconds();
    const int64_t rx_mono = monotonic_ns();
    const int64_t stamp_ns =
        static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
        static_cast<int64_t>(msg->header.stamp.nanosec);

    const uint64_t idx = ch.depth_write_idx.fetch_add(1, std::memory_order_acq_rel) % wp3_shm::kNumFrameSlots;
    auto& slot = ch.depth[idx];

    const uint64_t s = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(s + 1, std::memory_order_release);

    slot.stamp_ns = stamp_ns;
    slot.rx_ns = rx_ns;
    slot.rx_mono_ns = rx_mono;
    slot.width = msg->width;
    slot.height = msg->height;
    slot.step = msg->step;
    slot.data_bytes = static_cast<uint32_t>(nbytes);
    const auto encoding = parse_encoding(msg->encoding);
    slot.encoding_code = encoding;
    copy_cstr(slot.frame_id, sizeof(slot.frame_id), msg->header.frame_id);
    std::memcpy(slot.data, msg->data.data(), nbytes);

    std::atomic_thread_fence(std::memory_order_release);
    slot.seq.store(s + 2, std::memory_order_release);
    if (stamp_ns > 0 && (encoding == wp3_shm::kEnc16UC1 || encoding == wp3_shm::kEnc32FC1)) {
      last_depth_[cam_idx].store(rx_mono, std::memory_order_relaxed);
    } else {
      bad_encoding_[cam_idx].fetch_add(1, std::memory_order_relaxed);
    }
    ch.depth_rx_count.fetch_add(1, std::memory_order_relaxed);
    shm_->hdr.producer_heartbeat_mono_ns.store(rx_mono, std::memory_order_relaxed);
    shm_->hdr.global_frame_seq.fetch_add(1, std::memory_order_release);
  }

  void on_cinfo(int cam_idx, const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) {
    if (!owns_segment() || cam_idx < 0 || cam_idx >= static_cast<int>(wp3_shm::kMaxCams)) return;
    if (msg->width == 0 || msg->height == 0 || msg->header.frame_id.empty() ||
        !(std::isfinite(msg->k[0]) && std::isfinite(msg->k[4]) && msg->k[0] > 0 && msg->k[4] > 0)) return;
    auto& ci = shm_->cams[cam_idx].cinfo;
    // Skip redundant writes if intrinsics & resolution already published identically
    if (ci.valid == 1u && ci.width == msg->width && ci.height == msg->height &&
        ci.K[0] == msg->k[0] && ci.K[4] == msg->k[4] && ci.K[2] == msg->k[2] && ci.K[5] == msg->k[5]) {
      return;
    }
    const uint64_t s = ci.seq.load(std::memory_order_relaxed);
    ci.seq.store(s + 1, std::memory_order_release);
    ci.width = msg->width;
    ci.height = msg->height;
    for (int i = 0; i < 9; ++i) ci.K[i] = msg->k[static_cast<size_t>(i)];
    const size_t nd = std::min<size_t>(8u, msg->d.size());
    for (size_t i = 0; i < 8u; ++i) ci.D[i] = (i < nd) ? msg->d[i] : 0.0;
    copy_cstr(ci.frame_id, sizeof(ci.frame_id), msg->header.frame_id);
    ci.valid = 1u;
    std::atomic_thread_fence(std::memory_order_release);
    ci.seq.store(s + 2, std::memory_order_release);
    has_info_[cam_idx].store(true, std::memory_order_relaxed);
  }

  void on_joint(const sensor_msgs::msg::JointState::ConstSharedPtr& msg) {
    if (!owns_segment()) return;
    const int64_t rx_ns = this->get_clock()->now().nanoseconds();
    const int64_t stamp_ns =
        static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
        static_cast<int64_t>(msg->header.stamp.nanosec);
    const uint64_t idx = shm_->hdr.joint_write_idx.fetch_add(1, std::memory_order_acq_rel) % wp3_shm::kJointRingSize;
    auto& slot = shm_->joints[idx];
    const uint64_t s = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(s + 1, std::memory_order_release);
    slot.stamp_ns = stamp_ns;
    slot.rx_ns = rx_ns;
    const size_t nj = std::min<size_t>(wp3_shm::kMaxJoints, msg->name.size());
    slot.n_joints = static_cast<uint32_t>(nj);
    for (size_t i = 0; i < nj; ++i) {
      copy_cstr(slot.names[i], sizeof(slot.names[i]), msg->name[i]);
      slot.positions[i] = (i < msg->position.size()) ? msg->position[i] : 0.0;
      slot.velocities[i] = (i < msg->velocity.size()) ? msg->velocity[i] : 0.0;
    }
    std::atomic_thread_fence(std::memory_order_release);
    slot.seq.store(s + 2, std::memory_order_release);
  }

  void on_gyro(const sensor_msgs::msg::Imu::ConstSharedPtr& msg) {
    if (!owns_segment()) return;
    const int64_t rx_ns = this->get_clock()->now().nanoseconds();
    const int64_t stamp_ns =
        static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
        static_cast<int64_t>(msg->header.stamp.nanosec);
    const uint64_t idx = shm_->hdr.gyro_write_idx.fetch_add(1, std::memory_order_acq_rel) % wp3_shm::kGyroRingSize;
    auto& slot = shm_->gyro[idx];
    const uint64_t s = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(s + 1, std::memory_order_release);
    slot.stamp_ns = stamp_ns;
    slot.rx_ns = rx_ns;
    slot.wx = msg->angular_velocity.x;
    slot.wy = msg->angular_velocity.y;
    slot.wz = msg->angular_velocity.z;
    std::atomic_thread_fence(std::memory_order_release);
    slot.seq.store(s + 2, std::memory_order_release);
  }

  // True while this process is the producer the segment header names (see init_shm / destructor).
  bool owns_segment() const {
    if (!shm_) return false;
    const bool mine = shm_->hdr.producer_generation == my_generation_ &&
                      shm_->hdr.producer_pid == static_cast<uint64_t>(getpid());
    if (!mine && !superseded_logged_.exchange(true)) {
      RCLCPP_ERROR(get_logger(),
                   "wp3_cpp_ingest superseded: a newer ingest re-initialised %s. This process stops writing frames; "
                   "stop it (Ctrl+C / pkill -f wp3_cpp_ingest_node).", shm_name_.c_str());
    }
    return mine;
  }

  std::string shm_name_;
  uint64_t my_generation_{0};
  mutable std::atomic<bool> superseded_logged_{false};
  std::array<std::atomic<uint64_t>, wp3_shm::kMaxCams> bad_encoding_{{0, 0, 0}};
  int shm_fd_{-1};
  wp3_shm::ShmLayout* shm_{nullptr};
  rclcpp::CallbackGroup::SharedPtr cb_group_;
  std::vector<rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr> rgb_subs_;
  std::vector<rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr> depth_subs_;
  std::vector<rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr> cinfo_subs_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr gyro_sub_;
  rclcpp::TimerBase::SharedPtr hb_timer_;
  rclcpp::TimerBase::SharedPtr health_timer_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr health_pub_;
  std::array<bool, wp3_shm::kMaxCams> configured_{};
  // Atomic default construction does not initialize the value under C++17.
  std::array<std::atomic<int64_t>, wp3_shm::kMaxCams> last_rgb_{{0, 0, 0}};
  std::array<std::atomic<int64_t>, wp3_shm::kMaxCams> last_depth_{{0, 0, 0}};
  std::array<std::atomic<bool>, wp3_shm::kMaxCams> has_info_{{false, false, false}};
  bool ready_logged_{false};
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<WP3CppIngestNode>();
    rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 4);
    exec.add_node(node);
    exec.spin();
  } catch (const std::exception& e) {
    fprintf(stderr, "[wp3_cpp_ingest] FATAL: %s\n", e.what());
    if (auto* p = g_shm_ptr.load(std::memory_order_acquire)) {
      // Only if the segment still names this process (never shut down a newer ingest's segment).
      if (p->hdr.producer_pid == static_cast<uint64_t>(getpid())) p->hdr.ready.store(2u, std::memory_order_release);
    }
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
