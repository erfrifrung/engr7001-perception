// WP3 Native C++17 Core Kernels (_wp3_cpp_core)
// Portable -O3 -fPIC pybind11 extension with exact mathematical parity to Python wp3_live.
// Releases Python GIL during all heavy loops after validating contiguous buffers.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// 1. Exact single-pass ROI deprojection + transform + workspace box filter.
// Matches geometry_cache.py:deproject_roi_points_fast point order and float32 arithmetic.
py::tuple deproject_roi_points_cpp(
    py::array_t<uint16_t, py::array::c_style | py::array::forcecast> depth_raw,
    py::object rgb_obj,
    py::array_t<float, py::array::c_style | py::array::forcecast> rays_f32,
    py::array_t<float, py::array::c_style | py::array::forcecast> R_f32,
    py::array_t<float, py::array::c_style | py::array::forcecast> t_f32,
    int sv0, int v1, int su0, int u1, int stride,
    double depth_scale_m,
    double min_depth_m,
    double max_depth_m,
    std::tuple<float, float, float> roi_min,
    std::tuple<float, float, float> roi_max) {
  auto d_buf = depth_raw.request();
  auto r_buf = rays_f32.request();
  auto R_buf = R_f32.request();
  auto t_buf = t_f32.request();

  if (d_buf.ndim != 2) throw std::runtime_error("depth_raw must be 2D");
  if (r_buf.ndim != 3 || r_buf.shape[2] != 3) throw std::runtime_error("rays_f32 must be (H, W, 3)");
  if (R_buf.size != 9 || t_buf.size != 3) throw std::runtime_error("R_f32 must have 9 elems and t_f32 3 elems");

  const int H = static_cast<int>(d_buf.shape[0]);
  const int W = static_cast<int>(d_buf.shape[1]);
  if (r_buf.shape[0] != H || r_buf.shape[1] != W) {
    throw std::runtime_error("rays_f32 shape mismatch with depth_raw");
  }

  bool has_rgb = !rgb_obj.is_none();
  py::array_t<uint8_t, py::array::c_style | py::array::forcecast> rgb_arr;
  const uint8_t* rgb_ptr = nullptr;
  if (has_rgb) {
    rgb_arr = rgb_obj.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
    auto rgb_buf = rgb_arr.request();
    if (rgb_buf.ndim != 3 || rgb_buf.shape[0] != H || rgb_buf.shape[1] != W || rgb_buf.shape[2] != 3) {
      throw std::runtime_error("rgb_img shape mismatch with depth_raw");
    }
    rgb_ptr = static_cast<const uint8_t*>(rgb_buf.ptr);
  }

  const uint16_t* depth_ptr = static_cast<const uint16_t*>(d_buf.ptr);
  const float* rays_ptr = static_cast<const float*>(r_buf.ptr);
  const float* Rp = static_cast<const float*>(R_buf.ptr);
  const float* tp = static_cast<const float*>(t_buf.ptr);

  const float R00 = Rp[0], R01 = Rp[1], R02 = Rp[2];
  const float R10 = Rp[3], R11 = Rp[4], R12 = Rp[5];
  const float R20 = Rp[6], R21 = Rp[7], R22 = Rp[8];
  const float tx = tp[0], ty = tp[1], tz = tp[2];

  const float lo0 = std::get<0>(roi_min), lo1 = std::get<1>(roi_min), lo2 = std::get<2>(roi_min);
  const float hi0 = std::get<0>(roi_max), hi1 = std::get<1>(roi_max), hi2 = std::get<2>(roi_max);
  const float scale_f = static_cast<float>(depth_scale_m);
  const float min_d_f = static_cast<float>(min_depth_m);
  const float max_d_f = static_cast<float>(max_depth_m);

  const int min_u = std::max(1, static_cast<int>(std::floor(min_depth_m / depth_scale_m)));
  const int max_u = static_cast<int>(std::ceil(max_depth_m / depth_scale_m)) + 1;

  sv0 = std::max(0, sv0);
  su0 = std::max(0, su0);
  v1 = std::min(H, v1);
  u1 = std::min(W, u1);
  stride = std::max(1, stride);

  const int nv = (v1 > sv0) ? ((v1 - sv0 + stride - 1) / stride) : 0;
  const int nu = (u1 > su0) ? ((u1 - su0 + stride - 1) / stride) : 0;
  const size_t max_pts = static_cast<size_t>(nv) * static_cast<size_t>(nu);

  std::vector<float> out_pts;
  std::vector<uint8_t> out_rgb;
  out_pts.reserve(max_pts * 3);
  if (has_rgb) out_rgb.reserve(max_pts * 3);

  {
    py::gil_scoped_release release;
    for (int v = sv0; v < v1; v += stride) {
      const size_t row_off = static_cast<size_t>(v) * static_cast<size_t>(W);
      for (int u = su0; u < u1; u += stride) {
        const size_t pix = row_off + static_cast<size_t>(u);
        const int raw = static_cast<int>(depth_ptr[pix]);
        if (raw < min_u || raw > max_u) continue;
        const float dm = static_cast<float>(raw) * scale_f;
        if (!(dm > min_d_f && dm < max_d_f)) continue;

        const float* ray = rays_ptr + pix * 3;
        const float rx = ray[0], ry = ray[1], rz = ray[2];

        const float vx = (rx * R00 + ry * R01 + rz * R02) * dm + tx;
        if (vx < lo0 || vx > hi0) continue;
        const float vy = (rx * R10 + ry * R11 + rz * R12) * dm + ty;
        if (vy < lo1 || vy > hi1) continue;
        const float vz = (rx * R20 + ry * R21 + rz * R22) * dm + tz;
        if (vz < lo2 || vz > hi2) continue;

        out_pts.push_back(vx);
        out_pts.push_back(vy);
        out_pts.push_back(vz);
        if (has_rgb) {
          const uint8_t* c = rgb_ptr + pix * 3;
          out_rgb.push_back(c[0]);
          out_rgb.push_back(c[1]);
          out_rgb.push_back(c[2]);
        }
      }
    }
  }

  const py::ssize_t n_pts = static_cast<py::ssize_t>(out_pts.size() / 3);
  py::array_t<float> pts_arr({n_pts, static_cast<py::ssize_t>(3)});
  if (n_pts > 0) {
    std::memcpy(pts_arr.mutable_data(), out_pts.data(), out_pts.size() * sizeof(float));
  }
  py::array_t<uint8_t> rgb_out({n_pts, static_cast<py::ssize_t>(3)});
  if (n_pts > 0) {
    if (has_rgb) {
      std::memcpy(rgb_out.mutable_data(), out_rgb.data(), out_rgb.size() * sizeof(uint8_t));
    } else {
      std::memset(rgb_out.mutable_data(), 0, static_cast<size_t>(n_pts) * 3);
    }
  }
  return py::make_tuple(pts_arr, rgb_out);
}

// 2. Direct drop-in replacement for fast_ops.heightmap_max_z_fast.
void heightmap_max_z_cpp(
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> flat,
    py::array_t<float, py::array::c_style | py::array::forcecast> z,
    py::array_t<float, py::array::c_style> h_flat,
    py::array_t<int32_t, py::array::c_style> counts_flat) {
  auto f_buf = flat.request();
  auto z_buf = z.request();
  auto h_buf = h_flat.request();
  auto c_buf = counts_flat.request();

  const py::ssize_t n = f_buf.size;
  if (z_buf.size != n) throw std::runtime_error("flat and z length mismatch");
  const py::ssize_t m = h_buf.size;
  if (c_buf.size != m) throw std::runtime_error("h_flat and counts_flat length mismatch");

  const int32_t* fp = static_cast<const int32_t*>(f_buf.ptr);
  const float* zp = static_cast<const float*>(z_buf.ptr);
  float* hp = static_cast<float*>(h_buf.ptr);
  int32_t* cp = static_cast<int32_t*>(c_buf.ptr);

  py::gil_scoped_release release;
  for (py::ssize_t k = 0; k < m; ++k) {
    hp[k] = kNegInf;
    cp[k] = 0;
  }
  for (py::ssize_t k = 0; k < n; ++k) {
    const int32_t idx = fp[k];
    if (idx < 0 || idx >= m) continue;
    const float zv = zp[k];
    if (zv > hp[idx]) hp[idx] = zv;
    cp[idx] += 1;
  }
}

// 3. Full fused build_heightmap_fast + fill_isolated_pinholes in one C++ call.
// Exact parity with heightmap_core.py:build_heightmap_fast.
py::tuple build_heightmap_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_tbl,
    py::object rgb_obj,
    double x0, double y0, double cell_m,
    int nx, int ny,
    double z_lo, double z_hi) {
  auto p_buf = pts_tbl.request();
  if (p_buf.ndim != 2 || p_buf.shape[1] != 3) {
    throw std::runtime_error("pts_tbl must be (N, 3)");
  }
  const py::ssize_t n_in = p_buf.shape[0];
  const float* pp = static_cast<const float*>(p_buf.ptr);

  bool has_rgb = !rgb_obj.is_none();
  py::array_t<uint8_t, py::array::c_style | py::array::forcecast> rgb_in;
  const uint8_t* rp = nullptr;
  if (has_rgb) {
    rgb_in = rgb_obj.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
    auto r_buf = rgb_in.request();
    if (r_buf.ndim != 2 || r_buf.shape[0] != n_in || r_buf.shape[1] != 3) {
      throw std::runtime_error("rgb_pts must be (N, 3)");
    }
    rp = static_cast<const uint8_t*>(r_buf.ptr);
  }

  const py::ssize_t n_cells = static_cast<py::ssize_t>(ny) * static_cast<py::ssize_t>(nx);
  py::array_t<float> h_out({ny, nx});
  py::array_t<float> h_filled({ny, nx});
  py::array_t<uint8_t> color_rgb({ny, nx, 3});
  py::array_t<bool> color_valid({ny, nx});
  py::array_t<int32_t> counts({ny, nx});

  float* ho = h_out.mutable_data();
  float* hf = h_filled.mutable_data();
  uint8_t* crgb = color_rgb.mutable_data();
  bool* cval = color_valid.mutable_data();
  int32_t* cnt = counts.mutable_data();

  std::vector<float> kept_pts;
  std::vector<uint8_t> kept_rgb;
  std::vector<int32_t> kept_flat;
  kept_pts.reserve(static_cast<size_t>(n_in) * 3);
  if (has_rgb) kept_rgb.reserve(static_cast<size_t>(n_in) * 3);
  kept_flat.reserve(static_cast<size_t>(n_in));

  {
    py::gil_scoped_release release;
    for (py::ssize_t k = 0; k < n_cells; ++k) {
      ho[k] = kNegInf;
      cnt[k] = 0;
      cval[k] = false;
    }
    std::memset(crgb, 0, static_cast<size_t>(n_cells) * 3);

    const float x0_f = static_cast<float>(x0);
    const float y0_f = static_cast<float>(y0);
    const float cell_f = static_cast<float>(cell_m);
    const float zlo_f = static_cast<float>(z_lo);
    const float zhi_f = static_cast<float>(z_hi);

    for (py::ssize_t k = 0; k < n_in; ++k) {
      const float px = pp[k * 3];
      const float py_v = pp[k * 3 + 1];
      const float pz = pp[k * 3 + 2];
      if (!(std::isfinite(px) && std::isfinite(py_v) && std::isfinite(pz))) continue;
      if (pz < zlo_f || pz > zhi_f) continue;

      const int32_t j = static_cast<int32_t>(std::floor((px - x0_f) / cell_f));
      if (j < 0 || j >= nx) continue;
      const int32_t i = static_cast<int32_t>(std::floor((py_v - y0_f) / cell_f));
      if (i < 0 || i >= ny) continue;

      const int32_t flat = i * nx + j;
      kept_pts.push_back(px);
      kept_pts.push_back(py_v);
      kept_pts.push_back(pz);
      kept_flat.push_back(flat);
      if (has_rgb) {
        kept_rgb.push_back(rp[k * 3]);
        kept_rgb.push_back(rp[k * 3 + 1]);
        kept_rgb.push_back(rp[k * 3 + 2]);
      }
      if (pz > ho[flat]) ho[flat] = pz;
      cnt[flat] += 1;
    }

    const size_t n_kept = kept_flat.size();
    if (has_rgb && n_kept > 0) {
      for (size_t k = 0; k < n_kept; ++k) {
        const int32_t flat = kept_flat[k];
        const float pz = kept_pts[k * 3 + 2];
        if (pz >= ho[flat] - 1e-5f) {
          crgb[flat * 3] = kept_rgb[k * 3];
          crgb[flat * 3 + 1] = kept_rgb[k * 3 + 1];
          crgb[flat * 3 + 2] = kept_rgb[k * 3 + 2];
          cval[flat] = true;
        }
      }
    }

    // Empty cells -> NaN
    for (py::ssize_t k = 0; k < n_cells; ++k) {
      if (cnt[k] == 0) {
        ho[k] = kNaN;
      }
      hf[k] = ho[k];
    }

    // fill_isolated_pinholes: strictly >= 3 finite cardinal neighbours, dilated cross max > -9.0f
    for (int r = 0; r < ny; ++r) {
      const int row_base = r * nx;
      for (int c = 0; c < nx; ++c) {
        const int idx = row_base + c;
        if (cnt[idx] > 0) continue;
        int card = 0;
        float best = -10.0f;
        if (r > 0 && cnt[idx - nx] > 0) {
          ++card;
          best = std::max(best, ho[idx - nx]);
        }
        if (r + 1 < ny && cnt[idx + nx] > 0) {
          ++card;
          best = std::max(best, ho[idx + nx]);
        }
        if (c > 0 && cnt[idx - 1] > 0) {
          ++card;
          best = std::max(best, ho[idx - 1]);
        }
        if (c + 1 < nx && cnt[idx + 1] > 0) {
          ++card;
          best = std::max(best, ho[idx + 1]);
        }
        if (card >= 3 && best > -9.0f) {
          hf[idx] = best;
        }
      }
    }
  }

  const py::ssize_t n_kept = static_cast<py::ssize_t>(kept_flat.size());
  py::array_t<int32_t> flat_out({n_kept});
  py::array_t<float> pts_out({n_kept, static_cast<py::ssize_t>(3)});
  py::array_t<uint8_t> rgb_out({n_kept, static_cast<py::ssize_t>(3)});
  if (n_kept > 0) {
    std::memcpy(flat_out.mutable_data(), kept_flat.data(), static_cast<size_t>(n_kept) * sizeof(int32_t));
    std::memcpy(pts_out.mutable_data(), kept_pts.data(), static_cast<size_t>(n_kept) * 3 * sizeof(float));
    if (has_rgb) {
      std::memcpy(rgb_out.mutable_data(), kept_rgb.data(), static_cast<size_t>(n_kept) * 3 * sizeof(uint8_t));
    } else {
      std::memset(rgb_out.mutable_data(), 0, static_cast<size_t>(n_kept) * 3);
    }
  }

  return py::make_tuple(h_out, h_filled, color_rgb, color_valid, counts, flat_out, pts_out, rgb_out);
}

// 4. Single-pass grouping of points into connected components (avoids O(n_comp * N) boolean scans).
std::vector<py::array_t<float>> group_component_points_cpp(
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> cell_lut,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> pts_cell_flat,
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_tbl,
    int n_comp,
    float z_lo_pad,
    float z_hi_pad) {
  auto lut_buf = cell_lut.request();
  auto f_buf = pts_cell_flat.request();
  auto p_buf = pts_tbl.request();

  const py::ssize_t n_cells = lut_buf.size;
  const py::ssize_t n_pts = f_buf.size;
  if (p_buf.ndim != 2 || p_buf.shape[0] != n_pts || p_buf.shape[1] != 3) {
    throw std::runtime_error("pts_tbl shape mismatch");
  }
  const int32_t* lut = static_cast<const int32_t*>(lut_buf.ptr);
  const int32_t* flat = static_cast<const int32_t*>(f_buf.ptr);
  const float* pp = static_cast<const float*>(p_buf.ptr);

  std::vector<std::vector<float>> buckets(static_cast<size_t>(std::max(0, n_comp)));
  {
    py::gil_scoped_release release;
    for (py::ssize_t i = 0; i < n_pts; ++i) {
      const float pz = pp[i * 3 + 2];
      if (pz < z_lo_pad || pz > z_hi_pad) continue;
      const int32_t fi = flat[i];
      if (fi < 0 || fi >= n_cells) continue;
      const int32_t lbl = lut[fi];
      if (lbl <= 0 || lbl >= n_comp) continue;
      auto& b = buckets[static_cast<size_t>(lbl)];
      b.push_back(pp[i * 3]);
      b.push_back(pp[i * 3 + 1]);
      b.push_back(pz);
    }
  }

  std::vector<py::array_t<float>> result;
  result.reserve(buckets.size());
  for (const auto& b : buckets) {
    const py::ssize_t m = static_cast<py::ssize_t>(b.size() / 3);
    py::array_t<float> arr({m, static_cast<py::ssize_t>(3)});
    if (m > 0) std::memcpy(arr.mutable_data(), b.data(), b.size() * sizeof(float));
    result.push_back(std::move(arr));
  }
  return result;
}

// 5. Fast ROI grayscale conversion (RGB8 -> uint8 gray) for dwell_gate sharpness without full-frame cvtColor.
py::array_t<uint8_t> rgb_roi_to_gray_cpp(
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> rgb_img,
    int u0, int v0, int u1, int v1, int stride) {
  auto buf = rgb_img.request();
  if (buf.ndim != 3 || buf.shape[2] != 3) throw std::runtime_error("rgb_img must be (H, W, 3)");
  const int H = static_cast<int>(buf.shape[0]);
  const int W = static_cast<int>(buf.shape[1]);
  u0 = std::max(0, std::min(W, u0));
  u1 = std::max(u0, std::min(W, u1));
  v0 = std::max(0, std::min(H, v0));
  v1 = std::max(v0, std::min(H, v1));
  stride = std::max(1, stride);

  const int oh = (v1 > v0) ? ((v1 - v0 + stride - 1) / stride) : 0;
  const int ow = (u1 > u0) ? ((u1 - u0 + stride - 1) / stride) : 0;
  py::array_t<uint8_t> out({oh, ow});
  uint8_t* dst = out.mutable_data();
  const uint8_t* src = static_cast<const uint8_t*>(buf.ptr);

  {
    py::gil_scoped_release release;
    for (int r = 0, v = v0; r < oh; ++r, v += stride) {
      const uint8_t* row = src + static_cast<size_t>(v) * static_cast<size_t>(W) * 3;
      uint8_t* drow = dst + static_cast<size_t>(r) * static_cast<size_t>(ow);
      for (int c = 0, u = u0; c < ow; ++c, u += stride) {
        const uint8_t* px = row + static_cast<size_t>(u) * 3;
        // Exact integer BT.601 approximation matching OpenCV RGB2GRAY (77*R + 150*G + 29*B + 128) >> 8
        drow[c] = static_cast<uint8_t>((77u * px[0] + 150u * px[1] + 29u * px[2] + 128u) >> 8);
      }
    }
  }
  return out;
}

}  // namespace

void register_policy_kernels(py::module_& m);   // wp3_policy_kernels.cpp (Lever 1, 11 Dec)
void register_cloud_kernels(py::module_& m);    // wp3_cloud_kernels.cpp (Lever 4, 11 Dec)

PYBIND11_MODULE(_wp3_cpp_core, m) {
  m.doc() = "WP3 Tier-C native C++17 perception hot kernels (exact Python parity)";
  m.def("deproject_roi_points_cpp", &deproject_roi_points_cpp,
        "Single-pass ROI deprojection + rigid transform + workspace box filter");
  m.def("heightmap_max_z_cpp", &heightmap_max_z_cpp,
        "O(N) max-Z heightmap scatter");
  m.def("build_heightmap_cpp", &build_heightmap_cpp,
        "Fused O(N) heightmap build + top-colour assignment + isolated pinhole fill");
  m.def("group_component_points_cpp", &group_component_points_cpp,
        "Single-pass grouping of heightmap points into connected component buckets");
  m.def("rgb_roi_to_gray_cpp", &rgb_roi_to_gray_cpp,
        "Fast strided ROI RGB->Gray conversion for dwell gate");
  register_policy_kernels(m);
  register_cloud_kernels(m);
  m.attr("ABI_VERSION") = 2;
}
