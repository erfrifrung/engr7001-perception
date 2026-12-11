#!/usr/bin/env bash
# Build ALL Tier-C native C++ components (pybind11 _wp3_cpp_core.so + rclcpp wp3_cpp_ingest)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V3_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "=== [1/2] Building _wp3_cpp_core.so (C++17 pybind11 hot kernels) ==="
bash "$V3_DIR/cpp/build_cpp_core.sh"

echo "=== [2/2] Building ROS 2 Jazzy wp3_cpp_ingest + wp3_live_perception ==="
set +u
source /opt/ros/jazzy/setup.bash
set -u
cd "$V3_DIR/ros2_ws"
colcon build --packages-select wp3_cpp_ingest wp3_live_perception --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release

echo "=== TIER-C C++ BUILD COMPLETE ==="
