"""11 Dec 2026: C++ ingest readiness from shared memory (tripod missing at start-up) and the flaky-test fix.

A tiny C++ producer built from the real ``wp3_ingest_shm.hpp`` writes the segment, so the Python offsets are
checked against the compiler's layout, not against a hand-written copy. Requires Linux shared memory and a C++ compiler.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wp3_live.shm_ingest_client import ShmIngestClient  # noqa: E402

HPP_DIR = ROOT / "ros2_ws" / "src" / "wp3_cpp_ingest" / "include"

PRODUCER = r'''
#include "wp3_cpp_ingest/wp3_ingest_shm.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>
static int64_t mono() { timespec ts{}; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000000000LL + ts.tv_nsec; }
// argv: shm_name wrist_age_ms tripod_mode(none|stale|oversize|ok) generation
int main(int argc, char** argv) {
  if (argc < 5) return 2;
  std::string name = argv[1];
  int fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0666);
  if (fd < 0 || ftruncate(fd, sizeof(wp3_shm::ShmLayout)) != 0) return 3;
  auto* s = static_cast<wp3_shm::ShmLayout*>(mmap(nullptr, sizeof(wp3_shm::ShmLayout), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  std::memset(static_cast<void*>(s), 0, sizeof(wp3_shm::ShmLayout));
  auto& h = s->hdr;
  h.magic = wp3_shm::kMagic; h.layout_version = wp3_shm::kLayoutVersion;
  h.header_bytes = sizeof(wp3_shm::ShmHeader); h.total_bytes = sizeof(wp3_shm::ShmLayout);
  h.producer_pid = getpid(); h.producer_generation = std::strtoull(argv[4], nullptr, 10);
  h.off_cams = offsetof(wp3_shm::ShmLayout, cams); h.stride_cam = sizeof(wp3_shm::CameraChannel);
  h.off_cam_cinfo = offsetof(wp3_shm::CameraChannel, cinfo); h.off_cam_rgb = offsetof(wp3_shm::CameraChannel, rgb);
  h.stride_rgb = sizeof(wp3_shm::RgbSlot); h.off_rgb_data = offsetof(wp3_shm::RgbSlot, data);
  h.off_cam_depth = offsetof(wp3_shm::CameraChannel, depth); h.stride_depth = sizeof(wp3_shm::DepthSlot);
  h.off_depth_data = offsetof(wp3_shm::DepthSlot, data); h.off_joints = offsetof(wp3_shm::ShmLayout, joints);
  h.stride_joint = sizeof(wp3_shm::JointSlot); h.off_gyro = offsetof(wp3_shm::ShmLayout, gyro);
  h.stride_gyro = sizeof(wp3_shm::GyroSlot);
  const int64_t now = mono();
  auto put = [&](int cam, int64_t age_ns) {
    auto& ch = s->cams[cam];
    ch.rgb[0].stamp_ns = 1000; ch.rgb[0].rx_mono_ns = now - age_ns; ch.rgb[0].width = 4; ch.rgb[0].height = 2;
    ch.rgb[0].step = 12; ch.rgb[0].data_bytes = 24; ch.rgb[0].encoding_code = wp3_shm::kEncRgb8; ch.rgb[0].seq.store(2);
    ch.depth[0].stamp_ns = 1000; ch.depth[0].rx_mono_ns = now - age_ns; ch.depth[0].width = 4; ch.depth[0].height = 2;
    ch.depth[0].step = 8; ch.depth[0].data_bytes = 16; ch.depth[0].encoding_code = wp3_shm::kEnc16UC1; ch.depth[0].seq.store(2);
    ch.rgb_rx_count.store(30); ch.depth_rx_count.store(31);
    ch.cinfo.valid = 1; ch.cinfo.width = 4; ch.cinfo.height = 2; ch.cinfo.K[0] = 1; ch.cinfo.K[4] = 1; ch.cinfo.seq.store(2);
  };
  put(0, std::atoll(argv[2]) * 1000000LL);
  std::string mode = argv[3];
  if (mode == "stale") put(1, 5000000000LL);
  if (mode == "ok") put(1, 0);
  if (mode == "oversize") s->cams[1].dropped_oversize.store(12);
  h.producer_heartbeat_mono_ns.store(now);
  h.ready.store(1u);
  munmap(s, sizeof(wp3_shm::ShmLayout));
  close(fd);
  return 0;
}
'''


@pytest.fixture(scope="module")
def producer(tmp_path_factory):
    if not sys.platform.startswith("linux"):
        pytest.skip("The ingest client opens Linux /dev/shm segments and the producer links librt")
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    d = tmp_path_factory.mktemp("shmprod")
    src = d / "prod.cpp"
    src.write_text(PRODUCER)
    exe = d / "prod"
    subprocess.run([cxx, "-std=c++17", "-O0", f"-I{HPP_DIR}", str(src), "-o", str(exe), "-lrt"], check=True)
    return exe


@pytest.fixture
def shm_name():
    name = f"/wp3_test_ingest_{uuid.uuid4().hex[:10]}"
    yield name
    try:
        os.unlink(f"/dev/shm{name}")
    except FileNotFoundError:
        pass


def _make(producer, name, wrist_age_ms, tripod_mode, gen=7):
    subprocess.run([str(producer), name, str(wrist_age_ms), tripod_mode, str(gen)], check=True)


@pytest.mark.parametrize("mode,reason", [
    ("none", "no_frames_received"),
    ("stale", "stream_stalled"),
    ("oversize", "frames_dropped_oversize"),
])
def test_view_status_explains_missing_tripod(producer, shm_name, mode, reason):
    _make(producer, shm_name, 10, mode)
    c = ShmIngestClient(shm_name=shm_name)
    assert c.connect()
    w = c.view_status("wrist")
    assert w["ready"] and w["rgb_rx"] == 30 and w["depth_rx"] == 31 and w["camera_info"]
    assert 0 <= w["rgb_age_ms"] < 1000
    t = c.view_status("tripod")
    assert not t["ready"] and t["reason"] == reason
    if mode == "oversize":
        assert t["dropped_oversize"] == 12
    c.close()


def test_view_status_ready_and_check_ingest_cli(producer, shm_name):
    _make(producer, shm_name, 10, "ok")
    c = ShmIngestClient(shm_name=shm_name)
    assert c.connect()
    assert c.view_status("tripod")["ready"] and c.view_status("side")["ready"]
    assert c.view_status("third")["reason"] == "no_frames_received"
    assert c.view_status("bogus")["reason"] == "unknown_role"
    c.close()
    sys.path.insert(0, str(ROOT / "tools"))
    import check_ingest
    assert check_ingest.main(["--shm", shm_name, "--views", "wrist,tripod"]) == 0
    assert check_ingest.main(["--shm", shm_name, "--views", "wrist,tripod,third"]) == 1
    assert check_ingest.main(["--shm", "/wp3_does_not_exist_x", "--views", "wrist"]) == 2
    t0 = time.monotonic()
    assert check_ingest.main(["--shm", shm_name, "--views", "third", "--wait", "0.6"]) == 1
    assert time.monotonic() - t0 >= 0.5


def test_client_follows_producer_restart(producer, shm_name):
    """A relaunched ingest re-initialises the segment with a new generation: the client re-attaches."""
    _make(producer, shm_name, 10, "ok", gen=7)
    c = ShmIngestClient(shm_name=shm_name)
    assert c.connect() and c.producer_generation == 7
    _make(producer, shm_name, 10, "none", gen=8)
    alive, tel = c.check_health()
    assert tel["connected"] and c.producer_generation == 8 and c.generation_changes == 1
    assert c.view_status("tripod")["reason"] == "no_frames_received"
    c.close()


def test_cpp_ingest_source_guards_superseded_producer():
    """Static check of the C++ fix (no ROS 2 here to build it): an old ingest never flips ready=2 or writes frames
    once a newer ingest owns the segment."""
    src = (ROOT / "ros2_ws/src/wp3_cpp_ingest/src/wp3_cpp_ingest_node.cpp").read_text()
    assert "bool owns_segment() const" in src
    assert src.count("if (!owns_segment()") >= 5            # rgb, depth, cinfo, joint, gyro
    assert "if (owns_segment()) shm_->hdr.ready.store(2u" in src
    assert "p->hdr.producer_pid == static_cast<uint64_t>(getpid())" in src
    assert '\\"missing\\":' in src and '\\"rgb_rx\\":' in src


def _live_node_class():
    sys.path.insert(0, str(ROOT / "tests"))
    sys.path.insert(0, str(ROOT / "ros2_ws/src/wp3_live_perception"))
    import ros_stubs
    with ros_stubs.stubbed():
        import rclpy.node
        rclpy.node.Node = type("Node", (object,), {})      # real base class, so the node class is a real class
        import importlib
        mod = importlib.import_module("wp3_live_perception.live_node")
        mod = importlib.reload(mod)
    return mod.WP3LivePerceptionNode


class _FakeLogger:
    def __init__(self):
        self.errors, self.fatals = [], []

    def error(self, msg, **_kw):
        self.errors.append(msg)

    def fatal(self, msg, **_kw):
        self.fatals.append(msg)


def _fake_node(cls, impl, guard=True, guard_max=3):
    import threading
    node = cls.__new__(cls)
    node._tick_lock = threading.Lock()
    node._tick_guard, node._tick_guard_max = guard, guard_max
    node._tick_errors_in_row = node._tick_errors_total = 0
    node._last_gpu_telemetry = {}
    log = _FakeLogger()
    node.get_logger = lambda: log
    node._tick_impl = impl
    return node, log


def test_tick_guard_survives_transient_errors_and_stops_on_persistent_ones():
    cls = _live_node_class()
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] in (1, 2):
            raise ValueError("camera changed resolution")

    node, log = _fake_node(cls, flaky)
    node._tick(); node._tick(); node._tick()
    assert calls["n"] == 3 and node._tick_errors_in_row == 0 and node._tick_errors_total == 2
    assert len(log.errors) == 2 and node._last_gpu_telemetry["tick_errors"]["total"] == 2
    assert not node._tick_lock.locked()

    def broken():
        raise RuntimeError("permanent")

    node2, log2 = _fake_node(cls, broken, guard_max=3)
    node2._tick(); node2._tick()
    with pytest.raises(RuntimeError):
        node2._tick()                                     # 3rd in a row: re-raised, node stops as before
    assert log2.fatals and not node2._tick_lock.locked()

    node3, _ = _fake_node(cls, broken, guard=False)       # WP3_TICK_GUARD=0: old behaviour
    with pytest.raises(RuntimeError):
        node3._tick()


def test_health_block_reports_views_and_never_raises(producer, shm_name):
    cls = _live_node_class()
    _make(producer, shm_name, 10, "none")
    node = cls.__new__(cls)
    node._shm_client = ShmIngestClient(shm_name=shm_name)
    node.third_ns = ""
    h = node._cpp_ingest_health()
    assert h["connected"] and set(h["views"]) == {"wrist", "side"} and h["all_views_ready"] is False
    assert h["views"]["side"]["reason"] == "no_frames_received"
    node._shm_client.check_health = lambda: (_ for _ in ()).throw(ValueError("mmap closed or invalid"))
    assert node._cpp_ingest_health()["connected"] is False
    node._shm_client = None
    assert node._cpp_ingest_health() == {"connected": False, "enabled": False}
