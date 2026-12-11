// WP3 policy-step C++ kernels (Lever 1, 11 Dec 2026). Part of the _wp3_cpp_core pybind11 module.
//
// Every kernel reproduces the existing NumPy code bit for bit (same float32 / float64 types and operation order,
// no FMA contraction: build with -ffp-contract=off), so poses do not change. Python selects them only when
// WP3_CPP_POLICY=1 (see wp3_live/cpp_policy.py); tests/test_cpp_policy_parity.py compares both paths.
//
//   deproject_roi_points_v2   two-pass-free rewrite of deproject_roi_points_cpp (writes straight into the output)
//   build_heightmap_v2        same for build_heightmap_cpp (no per-point push_back, no libm floor calls)
//   depth_to_f32_roi          policies._depth_to_float32_roi (uint16 path)
//   depth_cues_batch          proposals._evaluate_depth_cues_only for all candidate cuts of one direction
//   bilinear_u8               fast_ops.bilinear_sample_fast (uint8 gray/RGB/BGR path) fused with np.where(inside, v, nan)
//   stripe_peaks              proposals._count_periodic_dark_peaks after projectPoints
//   coarse_rgb_stats_batch    proposals._coarse_rgb_cut_plausible, everything except the 3-vector norm
//   median_f32                fast_ops.fast_median_1d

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

namespace wp3pk {

constexpr float kNaNf = std::numeric_limits<float>::quiet_NaN();
constexpr double kNaNd = std::numeric_limits<double>::quiet_NaN();
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// NaN sorts last, like np.partition / np.sort.
inline bool nan_last_less(float a, float b) {
  if (std::isnan(a)) return false;
  if (std::isnan(b)) return true;
  return a < b;
}

// fast_ops.fast_median_1d on a scratch buffer (modified in place). Returns a Python-float (double) value.
double median_f32_inplace(float* a, size_t n) {
  if (n == 0) return kNaNd;
  if (n == 1) return static_cast<double>(a[0]);
  if (n == 2) return 0.5 * (static_cast<double>(a[0]) + static_cast<double>(a[1]));
  if (n == 3) {
    const double x = a[0], y = a[1], z = a[2];
    // Python: x + y + z - min(x, y, z) - max(x, y, z)  (min/max of Python floats, left-to-right)
    double mn = x; if (y < mn) mn = y; if (z < mn) mn = z;
    double mx = x; if (y > mx) mx = y; if (z > mx) mx = z;
    return x + y + z - mn - mx;
  }
  const size_t mid = n >> 1;
  std::nth_element(a, a + mid, a + n, nan_last_less);
  if (n & 1) return static_cast<double>(a[mid]);
  // element mid-1 of the partitioned array = max of the lower part
  float lo = a[0];
  for (size_t k = 1; k < mid; ++k) if (nan_last_less(lo, a[k])) lo = a[k];
  return 0.5 * (static_cast<double>(lo) + static_cast<double>(a[mid]));
}

// fast_ops.fast_nanmedian_rows for one row of float32 values (both of its code paths give this value).
float nanmedian_row_f32(const float* row, int ncols, std::vector<float>& tmp) {
  tmp.clear();
  for (int c = 0; c < ncols; ++c) if (std::isfinite(row[c])) tmp.push_back(row[c]);
  const int cnt = static_cast<int>(tmp.size());
  if (cnt == 0) return kNaNf;
  std::sort(tmp.begin(), tmp.end());
  const int i1 = (cnt - 1) >> 1, i2 = cnt >> 1;
  const float s = tmp[i1] + tmp[i2];      // float32 add, then float32 * 0.5
  return 0.5f * s;
}

// ---------------------------------------------------------------------------------------------- deprojection
py::tuple deproject_roi_points_v2(
    py::array_t<uint16_t, py::array::c_style | py::array::forcecast> depth_raw,
    py::object rgb_obj,
    py::array_t<float, py::array::c_style | py::array::forcecast> rays_f32,
    py::array_t<float, py::array::c_style | py::array::forcecast> R_f32,
    py::array_t<float, py::array::c_style | py::array::forcecast> t_f32,
    int sv0, int v1, int su0, int u1, int stride,
    double depth_scale_m, double min_depth_m, double max_depth_m,
    std::tuple<float, float, float> roi_min, std::tuple<float, float, float> roi_max) {
  auto d_buf = depth_raw.request();
  auto r_buf = rays_f32.request();
  if (d_buf.ndim != 2) throw std::runtime_error("depth_raw must be 2D");
  const int H = static_cast<int>(d_buf.shape[0]);
  const int W = static_cast<int>(d_buf.shape[1]);
  if (r_buf.ndim != 3 || r_buf.shape[0] != H || r_buf.shape[1] != W || r_buf.shape[2] != 3)
    throw std::runtime_error("rays_f32 must be (H, W, 3) matching depth_raw");
  if (R_f32.size() != 9 || t_f32.size() != 3) throw std::runtime_error("R_f32 9 elems, t_f32 3 elems");

  const bool has_rgb = !rgb_obj.is_none();
  py::array_t<uint8_t, py::array::c_style | py::array::forcecast> rgb_arr;
  const uint8_t* rgb_ptr = nullptr;
  if (has_rgb) {
    rgb_arr = rgb_obj.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
    auto b = rgb_arr.request();
    if (b.ndim != 3 || b.shape[0] != H || b.shape[1] != W || b.shape[2] != 3)
      throw std::runtime_error("rgb_img shape mismatch with depth_raw");
    rgb_ptr = static_cast<const uint8_t*>(b.ptr);
  }
  const uint16_t* dp = static_cast<const uint16_t*>(d_buf.ptr);
  const float* rays = static_cast<const float*>(r_buf.ptr);
  const float* Rp = R_f32.data();
  const float* tp = t_f32.data();
  const float R00 = Rp[0], R01 = Rp[1], R02 = Rp[2], R10 = Rp[3], R11 = Rp[4], R12 = Rp[5];
  const float R20 = Rp[6], R21 = Rp[7], R22 = Rp[8];
  const float tx = tp[0], ty = tp[1], tz = tp[2];
  const float lo0 = std::get<0>(roi_min), lo1 = std::get<1>(roi_min), lo2 = std::get<2>(roi_min);
  const float hi0 = std::get<0>(roi_max), hi1 = std::get<1>(roi_max), hi2 = std::get<2>(roi_max);
  const float scale_f = static_cast<float>(depth_scale_m);
  const float min_d_f = static_cast<float>(min_depth_m);
  const float max_d_f = static_cast<float>(max_depth_m);
  const int min_u = std::max(1, static_cast<int>(std::floor(min_depth_m / depth_scale_m)));
  const int max_u = static_cast<int>(std::ceil(max_depth_m / depth_scale_m)) + 1;

  sv0 = std::max(0, sv0); su0 = std::max(0, su0); v1 = std::min(H, v1); u1 = std::min(W, u1);
  stride = std::max(1, stride);
  const int nv = (v1 > sv0) ? ((v1 - sv0 + stride - 1) / stride) : 0;
  const int nu = (u1 > su0) ? ((u1 - su0 + stride - 1) / stride) : 0;
  const py::ssize_t cap = static_cast<py::ssize_t>(nv) * nu;

  // Worst-case outputs, filled in place and returned as leading slices (no intermediate vectors).
  py::array_t<float> pts_all({cap, static_cast<py::ssize_t>(3)});
  py::array_t<uint8_t> rgb_all({cap, static_cast<py::ssize_t>(3)});
  float* op = pts_all.mutable_data();
  uint8_t* oc = rgb_all.mutable_data();
  py::ssize_t n = 0;
  {
    py::gil_scoped_release release;
    for (int v = sv0; v < v1; v += stride) {
      const size_t row = static_cast<size_t>(v) * W;
      for (int u = su0; u < u1; u += stride) {
        const size_t pix = row + u;
        const int raw = dp[pix];
        if (raw < min_u || raw > max_u) continue;
        const float dm = static_cast<float>(raw) * scale_f;
        if (!(dm > min_d_f && dm < max_d_f)) continue;
        const float* ray = rays + pix * 3;
        const float rx = ray[0], ry = ray[1], rz = ray[2];
        const float vx = (rx * R00 + ry * R01 + rz * R02) * dm + tx;
        if (vx < lo0 || vx > hi0) continue;
        const float vy = (rx * R10 + ry * R11 + rz * R12) * dm + ty;
        if (vy < lo1 || vy > hi1) continue;
        const float vz = (rx * R20 + ry * R21 + rz * R22) * dm + tz;
        if (vz < lo2 || vz > hi2) continue;
        float* o = op + n * 3;
        o[0] = vx; o[1] = vy; o[2] = vz;
        uint8_t* c = oc + n * 3;
        if (has_rgb) { const uint8_t* s = rgb_ptr + pix * 3; c[0] = s[0]; c[1] = s[1]; c[2] = s[2]; }
        else { c[0] = c[1] = c[2] = 0; }
        ++n;
      }
    }
  }
  py::slice head(0, n, 1);
  return py::make_tuple(pts_all[head], rgb_all[head]);
}

// ---------------------------------------------------------------------------------------------- heightmap
py::tuple build_heightmap_v2(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_tbl,
    py::object rgb_obj, double x0, double y0, double cell_m, int nx, int ny, double z_lo, double z_hi) {
  auto p_buf = pts_tbl.request();
  if (p_buf.ndim != 2 || p_buf.shape[1] != 3) throw std::runtime_error("pts_tbl must be (N, 3)");
  const py::ssize_t n_in = p_buf.shape[0];
  const float* pp = static_cast<const float*>(p_buf.ptr);
  const bool has_rgb = !rgb_obj.is_none();
  py::array_t<uint8_t, py::array::c_style | py::array::forcecast> rgb_in;
  const uint8_t* rp = nullptr;
  if (has_rgb) {
    rgb_in = rgb_obj.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
    auto b = rgb_in.request();
    if (b.ndim != 2 || b.shape[0] != n_in || b.shape[1] != 3) throw std::runtime_error("rgb_pts must be (N, 3)");
    rp = static_cast<const uint8_t*>(b.ptr);
  }
  const py::ssize_t n_cells = static_cast<py::ssize_t>(ny) * nx;
  py::array_t<float> h_out({ny, nx});
  py::array_t<float> h_filled({ny, nx});
  py::array_t<uint8_t> color_rgb({ny, nx, 3});
  py::array_t<bool> color_valid({ny, nx});
  py::array_t<int32_t> counts({ny, nx});
  py::array_t<int32_t> flat_all({n_in});
  py::array_t<float> pts_all({n_in, static_cast<py::ssize_t>(3)});
  py::array_t<uint8_t> rgb_all({n_in, static_cast<py::ssize_t>(3)});
  float* ho = h_out.mutable_data();
  float* hf = h_filled.mutable_data();
  uint8_t* crgb = color_rgb.mutable_data();
  bool* cval = color_valid.mutable_data();
  int32_t* cnt = counts.mutable_data();
  int32_t* fo = flat_all.mutable_data();
  float* po = pts_all.mutable_data();
  uint8_t* ro = rgb_all.mutable_data();
  py::ssize_t n = 0;
  {
    py::gil_scoped_release release;
    std::fill(ho, ho + n_cells, kNegInf);
    std::fill(cnt, cnt + n_cells, 0);
    std::fill(cval, cval + n_cells, false);
    std::memset(crgb, 0, static_cast<size_t>(n_cells) * 3);
    const float x0_f = static_cast<float>(x0), y0_f = static_cast<float>(y0), cell_f = static_cast<float>(cell_m);
    const float zlo_f = static_cast<float>(z_lo), zhi_f = static_cast<float>(z_hi);
    const float nx_f = static_cast<float>(nx), ny_f = static_cast<float>(ny);
    int32_t run_flat = -1;
    float run_max = kNegInf;
    int32_t run_cnt = 0;
    for (py::ssize_t k = 0; k < n_in; ++k) {
      const float px = pp[k * 3], pyv = pp[k * 3 + 1], pz = pp[k * 3 + 2];
      // NaN/inf z, NaN/inf x/y all fail these range tests exactly as isfinite + range + floor/bounds did.
      if (!(pz >= zlo_f && pz <= zhi_f)) continue;
      const float qj = (px - x0_f) / cell_f;
      if (!(qj >= 0.0f && qj < nx_f)) continue;          // floor(q) in [0, nx)  <=>  q in [0, nx)
      const float qi = (pyv - y0_f) / cell_f;
      if (!(qi >= 0.0f && qi < ny_f)) continue;
      const int32_t flat = static_cast<int32_t>(qi) * nx + static_cast<int32_t>(qj);   // trunc == floor for q >= 0
      fo[n] = flat;
      float* o = po + n * 3; o[0] = px; o[1] = pyv; o[2] = pz;
      uint8_t* c = ro + n * 3;
      if (has_rgb) { c[0] = rp[k * 3]; c[1] = rp[k * 3 + 1]; c[2] = rp[k * 3 + 2]; } else { c[0] = c[1] = c[2] = 0; }
      // Consecutive pixels usually land in the same cell: keep that cell's max/count in registers instead of a
      // load-compare-store chain through memory (same result, no store-forwarding stall per point).
      if (flat != run_flat) {
        if (run_flat >= 0) { if (run_max > ho[run_flat]) ho[run_flat] = run_max; cnt[run_flat] += run_cnt; }
        run_flat = flat; run_max = kNegInf; run_cnt = 0;
      }
      if (pz > run_max) run_max = pz;
      ++run_cnt;
      ++n;
    }
    if (run_flat >= 0) { if (run_max > ho[run_flat]) ho[run_flat] = run_max; cnt[run_flat] += run_cnt; }
    if (has_rgb) {
      for (py::ssize_t k = 0; k < n; ++k) {
        const int32_t flat = fo[k];
        if (po[k * 3 + 2] >= ho[flat] - 1e-5f) {
          crgb[flat * 3] = ro[k * 3]; crgb[flat * 3 + 1] = ro[k * 3 + 1]; crgb[flat * 3 + 2] = ro[k * 3 + 2];
          cval[flat] = true;
        }
      }
    }
    for (py::ssize_t k = 0; k < n_cells; ++k) {
      if (cnt[k] == 0) ho[k] = kNaNf;
      hf[k] = ho[k];
    }
    for (int r = 0; r < ny; ++r) {
      for (int c = 0; c < nx; ++c) {
        const int idx = r * nx + c;
        if (cnt[idx] > 0) continue;
        int card = 0;
        float best = -10.0f;
        if (r > 0 && cnt[idx - nx] > 0) { ++card; best = std::max(best, ho[idx - nx]); }
        if (r + 1 < ny && cnt[idx + nx] > 0) { ++card; best = std::max(best, ho[idx + nx]); }
        if (c > 0 && cnt[idx - 1] > 0) { ++card; best = std::max(best, ho[idx - 1]); }
        if (c + 1 < nx && cnt[idx + 1] > 0) { ++card; best = std::max(best, ho[idx + 1]); }
        if (card >= 3 && best > -9.0f) hf[idx] = best;
      }
    }
  }
  py::slice head(0, n, 1);
  return py::make_tuple(h_out, h_filled, color_rgb, color_valid, counts, flat_all[head], pts_all[head], rgb_all[head]);
}

// ---------------------------------------------------------------------------------------------- depth -> float32 ROI
py::array_t<float> depth_to_f32_roi(py::array_t<uint16_t, py::array::c_style | py::array::forcecast> depth_raw,
                                    double depth_scale_m, int u0, int v0, int u1, int v1) {
  auto b = depth_raw.request();
  if (b.ndim != 2) throw std::runtime_error("depth_raw must be 2D");
  const int H = static_cast<int>(b.shape[0]), W = static_cast<int>(b.shape[1]);
  // numpy slice semantics for out[v0:v1, u0:u1] with 0 <= v0, u0 (bbox comes from a clipped projection)
  u0 = std::max(0, std::min(W, u0)); u1 = std::max(u0, std::min(W, u1));
  v0 = std::max(0, std::min(H, v0)); v1 = std::max(v0, std::min(H, v1));
  py::array_t<float> out({H, W});
  float* o = out.mutable_data();
  const uint16_t* d = static_cast<const uint16_t*>(b.ptr);
  const float s = static_cast<float>(depth_scale_m);
  {
    py::gil_scoped_release release;
    const bool full = (u0 == 0 && v0 == 0 && u1 == W && v1 == H);
    if (!full) std::memset(o, 0, sizeof(float) * static_cast<size_t>(H) * W);
    for (int v = v0; v < v1; ++v) {
      const uint16_t* dr = d + static_cast<size_t>(v) * W;
      float* orow = o + static_cast<size_t>(v) * W;
      for (int u = u0; u < u1; ++u) orow[u] = static_cast<float>(dr[u]) * s;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------- depth cues
py::list depth_cues_batch(py::array_t<float, py::array::c_style | py::array::forcecast> heights,
                          py::array_t<float, py::array::c_style | py::array::forcecast> along,
                          std::vector<double> cut_vals, double flank_inner_m, double flank_outer_m, int flank_min_pts,
                          double depth_step_min_m, double face_step_min_m, double depth_trough_min_m) {
  const py::ssize_t n = heights.size();
  if (along.size() != n) throw std::runtime_error("heights/along length mismatch");
  const float* h = heights.data();
  const float* a = along.data();
  // numpy compares a float32 array with a Python float in float32
  const float neg_in = static_cast<float>(-flank_inner_m), neg_out = static_cast<float>(-flank_outer_m);
  const float pos_in = static_cast<float>(flank_inner_m), pos_out = static_cast<float>(flank_outer_m);
  const float seam = static_cast<float>(0.0022);
  struct Res { double step_mm, face_mm, trough_mm; bool step_ok, trough_ok; };
  std::vector<Res> res(cut_vals.size());
  {
    py::gil_scoped_release release;
    std::vector<float> L, R, LA, RA, S;
    L.reserve(n); R.reserve(n); LA.reserve(n); RA.reserve(n); S.reserve(n);
    for (size_t ci = 0; ci < cut_vals.size(); ++ci) {
      const float cv = static_cast<float>(cut_vals[ci]);
      L.clear(); R.clear(); LA.clear(); RA.clear(); S.clear();
      for (py::ssize_t k = 0; k < n; ++k) {
        const float d = a[k] - cv;
        const float hv = h[k];
        if (d < neg_in && d >= neg_out) L.push_back(hv);
        if (d > pos_in && d <= pos_out) R.push_back(hv);
        if (d < 0.0f) LA.push_back(hv); else RA.push_back(hv);   // right_all = ~left_all
        if (std::fabs(d) <= seam) S.push_back(hv);
      }
      Res r{0.0, 0.0, 0.0, false, false};
      if (static_cast<int>(std::min(L.size(), R.size())) >= flank_min_pts) {
        const double hl = median_f32_inplace(L.data(), L.size());
        const double hr = median_f32_inplace(R.data(), R.size());
        const double step_m = std::fabs(hl - hr);
        r.step_mm = step_m * 1000.0;
        if (!LA.empty() && !RA.empty()) {
          const double fl = median_f32_inplace(LA.data(), LA.size());
          const double fr = median_f32_inplace(RA.data(), RA.size());
          const double face_m = std::fabs(fl - fr);
          r.face_mm = face_m * 1000.0;
          const bool same_sign = (hl - hr) * (fl - fr) > 0.0;
          r.step_ok = same_sign && step_m >= depth_step_min_m && face_m >= face_step_min_m;
        }
        if (S.size() >= 3) {
          const double trough_m = std::min(hl, hr) - median_f32_inplace(S.data(), S.size());
          r.trough_mm = trough_m * 1000.0;
          r.trough_ok = trough_m >= depth_trough_min_m;
        }
      }
      res[ci] = r;
    }
  }
  py::list out;
  for (const auto& r : res) out.append(py::make_tuple(r.step_mm, r.face_mm, r.trough_mm, r.step_ok, r.trough_ok));
  return out;
}

// ---------------------------------------------------------------------------------------------- bilinear (uint8)
// bilinear_sample_fast's non-remap path. dx = float32 - int32 promotes to float64, so the blend is float64.
// channel_order: 0 = image as stored, 1 = reverse the last axis (bgr view of an RGB buffer).
void bilinear_u8_core(const uint8_t* img, int h, int w, int C, bool reverse, const float* uv, py::ssize_t n,
                      double* out) {
  const float wl = static_cast<float>(w - 1.001), hl = static_cast<float>(h - 1.001);
  for (py::ssize_t k = 0; k < n; ++k) {
    const float x = uv[2 * k], y = uv[2 * k + 1];
    double* o = out + k * C;
    const bool inside = (x >= 0.0f) && (x <= wl) && (y >= 0.0f) && (y <= hl);
    if (!inside) { for (int c = 0; c < C; ++c) o[c] = kNaNd; continue; }
    const float xi = x, yi = y;        // np.clip is a no-op inside
    const int x0 = static_cast<int>(std::floor(xi)), y0 = static_cast<int>(std::floor(yi));
    const double dx = static_cast<double>(xi) - static_cast<double>(x0);
    const double dy = static_cast<double>(yi) - static_cast<double>(y0);
    const uint8_t* p00 = img + (static_cast<size_t>(y0) * w + x0) * C;
    const uint8_t* p10 = p00 + C;
    const uint8_t* p01 = p00 + static_cast<size_t>(w) * C;
    const uint8_t* p11 = p01 + C;
    const double odx = 1.0 - dx, ody = 1.0 - dy;   // np.float32(1.0) - float64 -> float64 (exact)
    for (int c = 0; c < C; ++c) {
      const int cc = reverse ? (C - 1 - c) : c;
      const double v00 = p00[cc], v10 = p10[cc], v01 = p01[cc], v11 = p11[cc];
      o[c] = ody * (odx * v00 + dx * v10) + dy * (odx * v01 + dx * v11);
    }
  }
}

py::array_t<double> bilinear_u8(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> img,
                                py::array_t<float, py::array::c_style | py::array::forcecast> uv, bool reverse) {
  auto b = img.request();
  auto u = uv.request();
  if (u.ndim != 2 || u.shape[1] != 2) throw std::runtime_error("uv must be (N, 2)");
  const int h = static_cast<int>(b.shape[0]), w = static_cast<int>(b.shape[1]);
  const int C = b.ndim == 3 ? static_cast<int>(b.shape[2]) : 1;
  const py::ssize_t n = u.shape[0];
  py::array_t<double> out = b.ndim == 3 ? py::array_t<double>({n, static_cast<py::ssize_t>(C)}) : py::array_t<double>({n});
  {
    py::gil_scoped_release release;
    bilinear_u8_core(static_cast<const uint8_t*>(b.ptr), h, w, C, reverse, static_cast<const float*>(u.ptr), n,
                     out.mutable_data());
  }
  return out;
}

// gray + bgr in one call for _sample_rgb_grids_batch (rgb buffer, bgr = channel-reversed)
py::tuple sample_gray_bgr(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> gray,
                          py::array_t<uint8_t, py::array::c_style | py::array::forcecast> rgb,
                          py::array_t<float, py::array::c_style | py::array::forcecast> uv) {
  auto g = gray.request();
  auto r = rgb.request();
  auto u = uv.request();
  if (g.ndim != 2 || r.ndim != 3 || r.shape[2] != 3 || u.ndim != 2 || u.shape[1] != 2)
    throw std::runtime_error("gray (H,W), rgb (H,W,3), uv (N,2)");
  const py::ssize_t n = u.shape[0];
  py::array_t<double> go({n});
  py::array_t<double> bo({n, static_cast<py::ssize_t>(3)});
  {
    py::gil_scoped_release release;
    bilinear_u8_core(static_cast<const uint8_t*>(g.ptr), static_cast<int>(g.shape[0]), static_cast<int>(g.shape[1]),
                     1, false, static_cast<const float*>(u.ptr), n, go.mutable_data());
    bilinear_u8_core(static_cast<const uint8_t*>(r.ptr), static_cast<int>(r.shape[0]), static_cast<int>(r.shape[1]),
                     3, true, static_cast<const float*>(u.ptr), n, bo.mutable_data());
  }
  return py::make_tuple(go, bo);
}

// ---------------------------------------------------------------------------------------------- stripe peaks
int stripe_peaks(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> gray,
                 py::array_t<float, py::array::c_style | py::array::forcecast> uv, int n_along, int n_st, int half,
                 int min_sep, double blackhat_thresh) {
  auto g = gray.request();
  if (g.ndim != 2) throw std::runtime_error("gray must be 2D");
  if (uv.ndim() != 2 || uv.shape(0) != static_cast<py::ssize_t>(n_along) * n_st) throw std::runtime_error("uv size");
  int peaks = 0;
  {
    py::gil_scoped_release release;
    std::vector<double> samp(static_cast<size_t>(n_along) * n_st);
    bilinear_u8_core(static_cast<const uint8_t*>(g.ptr), static_cast<int>(g.shape[0]), static_cast<int>(g.shape[1]),
                     1, false, uv.data(), uv.shape(0), samp.data());
    std::vector<float> grid(samp.size());
    for (size_t k = 0; k < samp.size(); ++k) grid[k] = static_cast<float>(samp[k]);   // np.asarray(..., float32)
    std::vector<char> valid_a(n_along);
    int n_valid = 0;
    for (int a = 0; a < n_along; ++a) {
      int c = 0;
      for (int s = 0; s < n_st; ++s) c += std::isfinite(samp[static_cast<size_t>(a) * n_st + s]) ? 1 : 0;
      valid_a[a] = c >= 5;
      n_valid += valid_a[a];
    }
    if (n_valid < 9) return 0;
    std::vector<float> tmp;
    std::vector<float> prof(n_along);
    for (int a = 0; a < n_along; ++a) prof[a] = nanmedian_row_f32(&grid[static_cast<size_t>(a) * n_st], n_st, tmp);
    // fast_rolling_median_1d(prof, half, min_count=4): NaN-padded windows of 2*half+1
    std::vector<float> wing(n_along);
    std::vector<float> win(2 * half + 1);
    for (int k = 0; k < n_along; ++k) {
      int m = 0;
      for (int j = k - half; j <= k + half; ++j) win[m++] = (j >= 0 && j < n_along) ? prof[j] : kNaNf;
      int cnt = 0;
      for (int j = 0; j < m; ++j) cnt += std::isfinite(win[j]) ? 1 : 0;
      wing[k] = cnt >= 4 ? nanmedian_row_f32(win.data(), m, tmp) : kNaNf;
    }
    const float thr = static_cast<float>(blackhat_thresh);
    int last_k = -100;
    for (int k = 1; k < n_along - 1; ++k) {
      const bool lmin = valid_a[k] && (prof[k] <= prof[k - 1]) && (prof[k] <= prof[k + 1]);
      if (!lmin || !std::isfinite(wing[k])) continue;
      if (!((wing[k] - prof[k]) >= thr)) continue;
      if (k - last_k >= min_sep) { ++peaks; last_k = k; }
    }
  }
  return peaks;
}

// ---------------------------------------------------------------------------------------------- coarse RGB gate
// For each cut m: gc (n_off, n_st) and bc (n_off, n_st, 3) float64 grids (NaN = outside the image).
// Returns per cut (rows_ok, trough_c, grad_c, bl_c[3] f32, br_c[3] f32, n_valid_st, n_ge5).
py::list coarse_rgb_stats_batch(py::array_t<double, py::array::c_style | py::array::forcecast> gc_all,
                                py::array_t<double, py::array::c_style | py::array::forcecast> bc_all,
                                py::array_t<int64_t, py::array::c_style | py::array::forcecast> which) {
  auto g = gc_all.request();
  auto b = bc_all.request();
  if (g.ndim != 3 || b.ndim != 4 || b.shape[3] != 3 || b.shape[0] != g.shape[0] || b.shape[1] != g.shape[1] ||
      b.shape[2] != g.shape[2])
    throw std::runtime_error("gc_all (M, n_off, n_st), bc_all (M, n_off, n_st, 3)");
  const int n_off = static_cast<int>(g.shape[1]), n_st = static_cast<int>(g.shape[2]);
  if (n_off < 6) throw std::runtime_error("need >= 6 offsets");
  const double* G = static_cast<const double*>(g.ptr);
  const double* B = static_cast<const double*>(b.ptr);
  struct Res { bool rows_ok; double trough, grad; float bl[3], br[3]; int n_vst, n_ge5; };
  const py::ssize_t nw = which.size();
  const int64_t* wi = which.data();
  std::vector<Res> res(nw);
  {
    py::gil_scoped_release release;
    std::vector<float> row(n_st), tmp, col;
    std::vector<float> prof(n_off);
    for (py::ssize_t q = 0; q < nw; ++q) {
      const int64_t m = wi[q];
      if (m < 0 || m >= g.shape[0]) throw std::runtime_error("cut index out of range");
      const double* gm = G + static_cast<size_t>(m) * n_off * n_st;
      const double* bm = B + static_cast<size_t>(m) * n_off * n_st * 3;
      Res r{};
      r.rows_ok = true;
      for (int o = 0; o < n_off && r.rows_ok; ++o) {
        int c = 0;
        for (int s = 0; s < n_st; ++s) c += std::isfinite(gm[o * n_st + s]) ? 1 : 0;
        if (c < 4) r.rows_ok = false;
      }
      if (!r.rows_ok) { res[q] = r; continue; }
      for (int o = 0; o < n_off; ++o) {
        for (int s = 0; s < n_st; ++s) row[s] = static_cast<float>(gm[o * n_st + s]);
        prof[o] = nanmedian_row_f32(row.data(), n_st, tmp);
      }
      float t3[3] = {prof[0], prof[1], prof[2]};
      const double l_c = median_f32_inplace(t3, 3);
      float u3[3] = {prof[n_off - 3], prof[n_off - 2], prof[n_off - 1]};
      const double r_c = median_f32_inplace(u3, 3);
      int s_idx = 3;
      for (int o = 4; o < 6; ++o) if (prof[o] < prof[s_idx]) s_idx = o;   // np.argmin: first minimum
      const double s_val = static_cast<double>(prof[s_idx]);
      r.trough = std::min(l_c, r_c) - s_val;
      r.grad = std::max(std::fabs(l_c - s_val), std::fabs(r_c - s_val));
      // fast_nanmedian_cols(bc[:3].reshape(-1, 3)) and bc[-3:]
      for (int side = 0; side < 2; ++side) {
        const int o0 = side == 0 ? 0 : n_off - 3;
        for (int ch = 0; ch < 3; ++ch) {
          col.clear();
          for (int o = o0; o < o0 + 3; ++o)
            for (int s = 0; s < n_st; ++s) col.push_back(static_cast<float>(bm[(o * n_st + s) * 3 + ch]));
          const float med = nanmedian_row_f32(col.data(), static_cast<int>(col.size()), tmp);
          (side == 0 ? r.bl : r.br)[ch] = med;
        }
      }
      // fast_nanmedian_3rows(gc[:3]) / gc[-3:] in float32, then stc = max(min(l, r) - gc[s_idx], |r - l|) in float64
      auto med3 = [](float x, float y, float z) -> float {
        const bool fx = std::isfinite(x), fy = std::isfinite(y), fz = std::isfinite(z);
        const int c = fx + fy + fz;
        if (c == 3) {
          const float s = x + y + z;
          const float mn = std::min(std::min(x, y), z), mx = std::max(std::max(x, y), z);
          return s - mn - mx;
        }
        const float s = (fx ? x : 0.0f) + (fy ? y : 0.0f) + (fz ? z : 0.0f);
        if (c == 2) return 0.5f * s;
        if (c == 1) return s;
        return kNaNf;
      };
      int n_vst = 0, n_ge5 = 0;
      for (int s = 0; s < n_st; ++s) {
        const float sl = med3(static_cast<float>(gm[0 * n_st + s]), static_cast<float>(gm[1 * n_st + s]),
                              static_cast<float>(gm[2 * n_st + s]));
        const float sr = med3(static_cast<float>(gm[(n_off - 3) * n_st + s]),
                              static_cast<float>(gm[(n_off - 2) * n_st + s]),
                              static_cast<float>(gm[(n_off - 1) * n_st + s]));
        const double centre = gm[s_idx * n_st + s];
        float mn;
        if (std::isnan(sl) || std::isnan(sr)) mn = kNaNf; else mn = std::min(sl, sr);   // np.minimum propagates NaN
        const double a = static_cast<double>(mn) - centre;
        const double bb = static_cast<double>(std::fabs(sr - sl));
        double stc;
        if (std::isnan(a) || std::isnan(bb)) stc = kNaNd; else stc = std::max(a, bb);
        if (std::isfinite(stc)) { ++n_vst; if (stc >= 5.0) ++n_ge5; }
      }
      r.n_vst = n_vst;
      r.n_ge5 = n_ge5;
      res[q] = r;
    }
  }
  py::list out;
  for (const auto& r : res) {
    py::array_t<float> bl(3), br(3);
    std::memcpy(bl.mutable_data(), r.bl, sizeof(r.bl));
    std::memcpy(br.mutable_data(), r.br, sizeof(r.br));
    out.append(py::make_tuple(r.rows_ok, r.trough, r.grad, bl, br, r.n_vst, r.n_ge5));
  }
  return out;
}

// ---------------------------------------------------------------------------------------------- median
double median_f32(py::array_t<float, py::array::c_style | py::array::forcecast> arr) {
  const py::ssize_t n = arr.size();
  if (n <= 3) {
    float tmp[3];
    for (py::ssize_t k = 0; k < n; ++k) tmp[k] = arr.data()[k];
    return median_f32_inplace(tmp, static_cast<size_t>(n));
  }
  std::vector<float> buf(arr.data(), arr.data() + n);
  return median_f32_inplace(buf.data(), buf.size());
}

// fast_ops.fast_percentiles_2col for a finite (N, 2) float32 array, N >= 2: (lo[2], hi[2]) float32
py::tuple percentiles_2col(py::array_t<float, py::array::c_style | py::array::forcecast> arr, double q_lo, double q_hi) {
  auto b = arr.request();
  if (b.ndim != 2 || b.shape[1] != 2 || b.shape[0] < 2) throw std::runtime_error("need (N>=2, 2)");
  const py::ssize_t n = b.shape[0];
  const float* a = static_cast<const float*>(b.ptr);
  const double idx_lo = (q_lo / 100.0) * static_cast<double>(n - 1);
  const double idx_hi = (q_hi / 100.0) * static_cast<double>(n - 1);
  const py::ssize_t lo_f = static_cast<py::ssize_t>(std::floor(idx_lo)), lo_c = static_cast<py::ssize_t>(std::ceil(idx_lo));
  const py::ssize_t hi_f = static_cast<py::ssize_t>(std::floor(idx_hi)), hi_c = static_cast<py::ssize_t>(std::ceil(idx_hi));
  const float w_lo = static_cast<float>(idx_lo - static_cast<double>(lo_f));
  const float w_hi = static_cast<float>(idx_hi - static_cast<double>(hi_f));
  py::array_t<float> vlo(2), vhi(2);
  float* ol = vlo.mutable_data();
  float* oh = vhi.mutable_data();
  {
    py::gil_scoped_release release;
    std::vector<float> col(n);
    for (int c = 0; c < 2; ++c) {
      for (py::ssize_t k = 0; k < n; ++k) col[k] = a[k * 2 + c];
      auto kth = [&](py::ssize_t i) { std::nth_element(col.begin(), col.begin() + i, col.end(), nan_last_less); return col[i]; };
      // order statistics are independent of the partition order, so separate selections give np.partition's values
      const float plf = kth(lo_f), plc = kth(lo_c), phf = kth(hi_f), phc = kth(hi_c);
      ol[c] = plf * (1.0f - w_lo) + plc * w_lo;
      oh[c] = phf * (1.0f - w_hi) + phc * w_hi;
    }
  }
  return py::make_tuple(vlo, vhi);
}

}  // namespace wp3pk

void register_policy_kernels(py::module_& m) {
  using namespace wp3pk;
  m.def("deproject_roi_points_v2", &deproject_roi_points_v2, "deproject_roi_points_cpp without intermediate vectors");
  m.def("build_heightmap_v2", &build_heightmap_v2, "build_heightmap_cpp without intermediate vectors");
  m.def("depth_to_f32_roi", &depth_to_f32_roi, "policies._depth_to_float32_roi (uint16 path)");
  m.def("depth_cues_batch", &depth_cues_batch, "_evaluate_depth_cues_only for many cuts of one direction");
  m.def("bilinear_u8", &bilinear_u8, "bilinear_sample_fast (uint8) with NaN outside, float64 out");
  m.def("sample_gray_bgr", &sample_gray_bgr, "gray + bgr bilinear samples for _sample_rgb_grids_batch");
  m.def("stripe_peaks", &stripe_peaks, "_count_periodic_dark_peaks after projectPoints");
  m.def("coarse_rgb_stats_batch", &coarse_rgb_stats_batch, "_coarse_rgb_cut_plausible statistics per cut");
  m.def("median_f32", &median_f32, "fast_median_1d");
  m.def("percentiles_2col", &percentiles_2col, "fast_percentiles_2col");
}
