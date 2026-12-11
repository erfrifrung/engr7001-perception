// WP3 multi-core C++ cloud stitcher (Lever 4, 11 Dec 2026). Part of the _wp3_cpp_core pybind11 module.
//
// Replaces MultiViewEnvironmentStitcher's NumPy CPU path (extract views -> robot capsule mask -> workspace/context
// split -> voxel fusion -> point budget) and encode_wp3c_binary's record packing with one GIL-free call that uses
// a few worker threads. Target: ~120k output points at 60 Hz on the lab Ryzen 5 5600.
//
// Same algorithm and the same float32/float64 operation order as the NumPy code, with two documented exceptions
// (the NumPy path uses BLAS for p @ R.T and ap @ ab, which may use FMA): those 3-term dot products are evaluated
// left to right here, so a coordinate can differ by 1 ulp and a point lying exactly on a voxel boundary can land
// in the neighbouring voxel. tests/test_cpp_cloud_parity.py bounds both. The display cloud is not used for poses.
//
// Determinism: voxel sums are accumulated in input-point order (like np.bincount) by partitioning voxels across
// threads by key hash (each thread scans all points in order and owns its keys), and the output is sorted by
// voxel key (like np.unique), so the result does not depend on the thread count.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace wp3ck {

template <typename F>
void parallel_for(int n_tasks, int n_threads, F&& fn) {
  n_threads = std::max(1, std::min(n_threads, n_tasks));
  if (n_threads == 1) {
    for (int t = 0; t < n_tasks; ++t) fn(t);
    return;
  }
  std::atomic<int> next{0};
  std::vector<std::thread> pool;
  pool.reserve(n_threads - 1);
  auto worker = [&]() {
    for (int t = next.fetch_add(1); t < n_tasks; t = next.fetch_add(1)) fn(t);
  };
  for (int i = 0; i < n_threads - 1; ++i) pool.emplace_back(worker);
  worker();
  for (auto& th : pool) th.join();
}

// 3-term dot product evaluated in the same order as the machine's BLAS kernel (probed in Python, see
// wp3_live/cpp_policy.py:blas_dot3_codes) so p @ R.T and ap @ ab match NumPy bit for bit.
// code 0: (x0*y0 + x1*y1) + x2*y2. code 1 + 2*perm + v: perm = (i, j, k) from kPerm;
// v = 0: fma(xk, yk, fma(xj, yj, xi*yi)); v = 1: fma(xk, yk, xi*yi + xj*yj).
constexpr int kPerm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
inline float dot3(const float* x, const float* y, int code) {
  if (code <= 0) return (x[0] * y[0] + x[1] * y[1]) + x[2] * y[2];
  const int pi = (code - 1) >> 1, v = (code - 1) & 1;
  const int i = kPerm[pi][0], j = kPerm[pi][1], k = kPerm[pi][2];
  if (v == 0) return std::fma(x[k], y[k], std::fma(x[j], y[j], x[i] * y[i]));
  return std::fma(x[k], y[k], x[i] * y[i] + x[j] * y[j]);
}

struct Pts {   // structure of arrays
  std::vector<float> x, y, z, nx, ny, nz, w;
  std::vector<uint8_t> r, g, b;
  void clear() { x.clear(); y.clear(); z.clear(); nx.clear(); ny.clear(); nz.clear(); w.clear(); r.clear(); g.clear(); b.clear(); }
  size_t size() const { return x.size(); }
  void push(float px, float py, float pz, uint8_t cr, uint8_t cg, uint8_t cb, float n0, float n1, float n2, float wc) {
    x.push_back(px); y.push_back(py); z.push_back(pz); r.push_back(cr); g.push_back(cg); b.push_back(cb);
    nx.push_back(n0); ny.push_back(n1); nz.push_back(n2); w.push_back(wc);
  }
};

struct View {
  const uint16_t* depth = nullptr;
  const float* depth_f = nullptr;     // float32 metres instead of uint16
  const uint8_t* rgb = nullptr;
  const float* rays = nullptr;
  int H = 0, W = 0;
  float scale = 0.001f;
  float R[9], t[3];
};

struct Capsule { float a[3], ab[3]; float ab_len2; float r2; bool point; float lo[3], hi[3]; };

// One band of subsampled rows [r0, r1) of a view (MultiViewEnvironmentStitcher._extract_view). Rows i-1, i, i+1
// of depth and camera-frame points are kept in rolling buffers, so each pixel's point is computed once (the same
// float32 ray * depth products as NumPy's pts_cam = r_sub * d_m[:, :, None]).
void extract_band(const View& v, int s, int r0, int r1, const float bmin[3], const float bmax[3], int gemm_code,
                  Pts& out) {
  const int h = (v.H + s - 1) / s, w = (v.W + s - 1) / s;
  if (h < 3 || w < 3) return;    // NumPy: no inner pixels -> the edge mask is all False
  const int i0 = std::max(1, r0), i1 = std::min(h - 1, r1);
  if (i0 >= i1) return;
  std::vector<float> Dbuf(3 * static_cast<size_t>(w)), Pbuf(9 * static_cast<size_t>(w));
  float* D[3] = {Dbuf.data(), Dbuf.data() + w, Dbuf.data() + 2 * w};
  float* Pr[3] = {Pbuf.data(), Pbuf.data() + 3 * w, Pbuf.data() + 6 * w};
  auto load = [&](int i, float* Dr, float* Pp) {
    const size_t base = static_cast<size_t>(i) * s * v.W;
    for (int j = 0; j < w; ++j) {
      const size_t pix = base + static_cast<size_t>(j) * s;
      const float d = v.depth_f ? v.depth_f[pix] : static_cast<float>(v.depth[pix]) * v.scale;
      Dr[j] = d;
      const float* ray = v.rays + pix * 3;
      Pp[3 * j] = ray[0] * d; Pp[3 * j + 1] = ray[1] * d; Pp[3 * j + 2] = ray[2] * d;
    }
  };
  load(i0 - 1, D[0], Pr[0]);
  load(i0, D[1], Pr[1]);
  const size_t cap = static_cast<size_t>(i1 - i0) * static_cast<size_t>(w);
  out.x.resize(cap); out.y.resize(cap); out.z.resize(cap); out.nx.resize(cap); out.ny.resize(cap); out.nz.resize(cap);
  out.w.resize(cap); out.r.resize(cap); out.g.resize(cap); out.b.resize(cap);
  size_t n = 0;
  const float jump = 0.018f;
  const float* R = v.R;
  for (int i = i0; i < i1; ++i) {
    load(i + 1, D[2], Pr[2]);
    const float* Du = D[0]; const float* Dc = D[1]; const float* Dd = D[2];
    const float* Pu = Pr[0]; const float* Pc = Pr[1]; const float* Pd = Pr[2];
    const uint8_t* crow = v.rgb + static_cast<size_t>(i) * s * v.W * 3;
    for (int j = 1; j < w - 1; ++j) {
      const float c = Dc[j];
      if (!(c > 0.14f && c < 1.85f && std::isfinite(c))) continue;
      float md = std::fabs(c - Du[j]);
      md = std::max(md, std::fabs(c - Dd[j]));
      md = std::max(md, std::fabs(c - Dc[j - 1]));
      md = std::max(md, std::fabs(c - Dc[j + 1]));
      if (!(md < jump)) continue;
      const float* pc = Pc + 3 * j;
      const float dx0 = Pc[3 * j + 3] - Pc[3 * j - 3], dx1 = Pc[3 * j + 4] - Pc[3 * j - 2], dx2 = Pc[3 * j + 5] - Pc[3 * j - 1];
      const float dy0 = Pd[3 * j] - Pu[3 * j], dy1 = Pd[3 * j + 1] - Pu[3 * j + 1], dy2 = Pd[3 * j + 2] - Pu[3 * j + 2];
      float c0 = dy1 * dx2 - dy2 * dx1;
      float c1 = dy2 * dx0 - dy0 * dx2;
      float c2 = dy0 * dx1 - dy1 * dx0;
      const float nrm = std::sqrt((c0 * c0 + c1 * c1) + c2 * c2) + 1e-6f;
      c0 /= nrm; c1 /= nrm; c2 /= nrm;
      if (c2 > 0.0f) { c0 = -c0; c1 = -c1; c2 = -c2; }
      const float cosv = std::min(1.0f, std::max(0.0f, -c2));
      if (!(cosv > 0.25f)) continue;
      // p_c @ R.T + t, n_c @ R.T (float32 matmul in the BLAS kernel's order)
      const float qx = dot3(pc, R, gemm_code) + v.t[0];
      const float qy = dot3(pc, R + 3, gemm_code) + v.t[1];
      const float qz = dot3(pc, R + 6, gemm_code) + v.t[2];
      if (!(qx >= bmin[0] && qx <= bmax[0] && qy >= bmin[1] && qy <= bmax[1] && qz >= bmin[2] && qz <= bmax[2])) continue;
      const float cn[3] = {c0, c1, c2};
      out.x[n] = qx; out.y[n] = qy; out.z[n] = qz;
      out.nx[n] = dot3(cn, R, gemm_code); out.ny[n] = dot3(cn, R + 3, gemm_code); out.nz[n] = dot3(cn, R + 6, gemm_code);
      out.w[n] = cosv * std::sqrt(cosv);
      const uint8_t* col = crow + static_cast<size_t>(j) * s * 3;
      out.r[n] = col[0]; out.g[n] = col[1]; out.b[n] = col[2];
      ++n;
    }
    std::swap(D[0], D[1]); std::swap(D[1], D[2]);
    std::swap(Pr[0], Pr[1]); std::swap(Pr[1], Pr[2]);
  }
  out.x.resize(n); out.y.resize(n); out.z.resize(n); out.nx.resize(n); out.ny.resize(n); out.nz.resize(n);
  out.w.resize(n); out.r.resize(n); out.g.resize(n); out.b.resize(n);
}

inline uint64_t mix64(uint64_t k) {
  k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
  return k;
}

struct Fused {
  std::vector<float> x, y, z, nx, ny, nz, cf;
  std::vector<uint8_t> r, g, b;
  size_t size() const { return x.size(); }
};

// MultiViewEnvironmentStitcher._voxel_fuse_tier (NumPy branch) over the points idx[] of src.
// Voxels are split across P threads by key hash. Each thread walks its own points in input order (so every
// voxel's float64 sums follow np.bincount's order), then the per-thread key lists are sorted and merged
// (np.unique's order). The result is independent of P.
void voxel_fuse(const Pts& src, const std::vector<uint32_t>& idx, float voxel_m, const float bmin[3], bool split_normals,
                int n_threads, Fused& out) {
  const size_t n = idx.size();
  out = Fused();
  if (n == 0) return;
  const int P = std::max(1, n_threads);
  constexpr size_t CH = 32768;
  const int n_chunks = static_cast<int>((n + CH - 1) / CH);
  std::vector<int64_t> keys(n);
  std::vector<uint8_t> part(n);
  std::vector<uint32_t> cnt(static_cast<size_t>(n_chunks) * P, 0);
  const float vox = voxel_m;
  parallel_for(n_chunks, n_threads, [&](int t) {
    const size_t k0 = static_cast<size_t>(t) * CH, k1 = std::min(n, k0 + CH);
    uint32_t* c = cnt.data() + static_cast<size_t>(t) * P;
    int64_t last_key = std::numeric_limits<int64_t>::min();
    uint8_t last_part = 0;
    for (size_t k = k0; k < k1; ++k) {
      const uint32_t i = idx[k];
      const int64_t q0 = static_cast<int64_t>(std::floor((src.x[i] - bmin[0]) / vox));
      const int64_t q1 = static_cast<int64_t>(std::floor((src.y[i] - bmin[1]) / vox));
      const int64_t q2 = static_cast<int64_t>(std::floor((src.z[i] - bmin[2]) / vox));
      int64_t key = q0 * 1048576 + q1 * 1024 + q2;
      if (split_normals) {
        const float a0 = std::fabs(src.nx[i]), a1 = std::fabs(src.ny[i]), a2 = std::fabs(src.nz[i]);
        int axis = 0; float best = a0;          // argmax: first maximum
        if (a1 > best) { axis = 1; best = a1; }
        if (a2 > best) { axis = 2; }
        const float comp = axis == 0 ? src.nx[i] : (axis == 1 ? src.ny[i] : src.nz[i]);
        key = key * 6 + axis * 2 + (comp < 0.0f ? 1 : 0);
      }
      keys[k] = key;
      if (key != last_key) { last_key = key; last_part = static_cast<uint8_t>(mix64(static_cast<uint64_t>(key)) % P); }
      part[k] = last_part;
      ++c[last_part];
    }
  });
  // per-partition ordered point lists (prefix sums over chunks keep the input order)
  std::vector<std::vector<uint32_t>> plist(P);
  std::vector<size_t> off(static_cast<size_t>(n_chunks) * P);
  for (int p = 0; p < P; ++p) {
    size_t acc = 0;
    for (int t = 0; t < n_chunks; ++t) { off[static_cast<size_t>(t) * P + p] = acc; acc += cnt[static_cast<size_t>(t) * P + p]; }
    plist[p].resize(acc);
  }
  parallel_for(n_chunks, n_threads, [&](int t) {
    const size_t k0 = static_cast<size_t>(t) * CH, k1 = std::min(n, k0 + CH);
    std::vector<size_t> o(off.begin() + static_cast<size_t>(t) * P, off.begin() + static_cast<size_t>(t + 1) * P);
    for (size_t k = k0; k < k1; ++k) plist[part[k]][o[part[k]]++] = static_cast<uint32_t>(k);
  });

  struct Acc { double ws, px, py, pz, cr, cg, cb, nx, ny, nz; };
  struct KS { int64_t key; uint32_t slot; };
  std::vector<std::vector<Acc>> accs(P);
  std::vector<std::vector<KS>> kss(P);
  parallel_for(P, P, [&](int p) {
    const auto& L = plist[p];
    size_t cap = 1024;
    while (cap < 2 * L.size() + 16) cap <<= 1;     // <= 50% load even if every point is its own voxel
    std::vector<int64_t> tkey(cap);
    std::vector<int32_t> tslot(cap, -1);
    auto& acc = accs[p];
    auto& ks = kss[p];
    acc.reserve(L.size() / 2 + 16);
    ks.reserve(L.size() / 2 + 16);
    int64_t last_key = std::numeric_limits<int64_t>::min();
    int32_t last_slot = -1;
    for (uint32_t k : L) {
      const int64_t key = keys[k];
      int32_t slot;
      if (key == last_key) {
        slot = last_slot;                      // neighbouring pixels usually share a voxel
      } else {
        size_t pos = static_cast<size_t>(mix64(static_cast<uint64_t>(key)) >> 7) & (cap - 1);
        while (tslot[pos] >= 0 && tkey[pos] != key) pos = (pos + 1) & (cap - 1);
        if (tslot[pos] < 0) {
          tkey[pos] = key;
          tslot[pos] = static_cast<int32_t>(acc.size());
          acc.push_back(Acc{0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
          ks.push_back(KS{key, static_cast<uint32_t>(acc.size() - 1)});
        }
        slot = tslot[pos];
        last_key = key; last_slot = slot;
      }
      Acc& a = acc[slot];
      const uint32_t i = idx[k];
      const float w = std::max(src.w[i], 0.05f);
      // np.bincount(inv, weights=float32 product): float32 product, float64 running sum in input order
      a.ws += static_cast<double>(w);
      a.px += static_cast<double>(src.x[i] * w);
      a.py += static_cast<double>(src.y[i] * w);
      a.pz += static_cast<double>(src.z[i] * w);
      a.cr += static_cast<double>(static_cast<float>(src.r[i]) * w);
      a.cg += static_cast<double>(static_cast<float>(src.g[i]) * w);
      a.cb += static_cast<double>(static_cast<float>(src.b[i]) * w);
      a.nx += static_cast<double>(src.nx[i] * w);
      a.ny += static_cast<double>(src.ny[i] * w);
      a.nz += static_cast<double>(src.nz[i] * w);
    }
    std::sort(ks.begin(), ks.end(), [](const KS& l, const KS& r) { return l.key < r.key; });
  });

  // k-way merge of the sorted partitions (np.unique order)
  size_t m = 0;
  for (auto& k : kss) m += k.size();
  std::vector<const Acc*> order(m);
  {
    std::vector<size_t> head(P, 0);
    for (size_t q = 0; q < m; ++q) {
      int bp = -1;
      for (int p = 0; p < P; ++p)
        if (head[p] < kss[p].size() && (bp < 0 || kss[p][head[p]].key < kss[bp][head[bp]].key)) bp = p;
      order[q] = &accs[bp][kss[bp][head[bp]++].slot];
    }
  }
  out.x.resize(m); out.y.resize(m); out.z.resize(m); out.nx.resize(m); out.ny.resize(m); out.nz.resize(m);
  out.cf.resize(m); out.r.resize(m); out.g.resize(m); out.b.resize(m);
  parallel_for(static_cast<int>((m + 16383) / 16384), n_threads, [&](int t) {
    const size_t q0 = static_cast<size_t>(t) * 16384, q1 = std::min(m, q0 + 16384);
    for (size_t q = q0; q < q1; ++q) {
      const Acc& a = *order[q];
      const float wsum = static_cast<float>(a.ws);
      const float inv_w = 1.0f / std::max(wsum, 1e-6f);
      out.x[q] = static_cast<float>(a.px) * inv_w;
      out.y[q] = static_cast<float>(a.py) * inv_w;
      out.z[q] = static_cast<float>(a.pz) * inv_w;
      auto u8 = [&](double sum) {
        double v = sum * static_cast<double>(inv_w);
        v = std::min(255.0, std::max(0.0, v));
        return static_cast<uint8_t>(v);
      };
      out.r[q] = u8(a.cr); out.g[q] = u8(a.cg); out.b[q] = u8(a.cb);
      const float n0 = static_cast<float>(a.nx), n1 = static_cast<float>(a.ny), n2 = static_cast<float>(a.nz);
      const float nn = std::max(std::sqrt((n0 * n0 + n1 * n1) + n2 * n2), 1e-6f);
      out.nx[q] = n0 / nn; out.ny[q] = n1 / nn; out.nz[q] = n2 / nn;
      out.cf[q] = std::min(1.0f, std::max(0.1f, wsum * 0.5f));
    }
  });
}

// _sample_points: indices = arange(limit) * n // limit
std::vector<uint32_t> sample_indices(size_t n, long long limit) {
  std::vector<uint32_t> idx;
  if (limit < 0 || static_cast<size_t>(limit) >= n) {
    idx.resize(n);
    for (size_t k = 0; k < n; ++k) idx[k] = static_cast<uint32_t>(k);
    return idx;
  }
  idx.resize(static_cast<size_t>(limit));
  for (long long k = 0; k < limit; ++k) idx[k] = static_cast<uint32_t>((static_cast<unsigned long long>(k) * n) / limit);
  return idx;
}

View parse_view(const py::dict& d, std::vector<py::object>& keep) {
  View v;
  py::array depth = py::array::ensure(d["depth_raw"], py::array::c_style);
  py::array rgb = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>::ensure(d["rgb_img"]);
  py::array rays = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(d["rays_f32"]);
  py::array T = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(d["T_table_cam"]);
  if (!depth || !rgb || !rays || !T) throw std::runtime_error("view arrays could not be converted");
  if (depth.ndim() != 2 || rgb.ndim() != 3 || rgb.shape(2) != 3 || rays.ndim() != 3 || T.size() != 16)
    throw std::runtime_error("view: depth (H,W), rgb (H,W,3), rays (H,W,3), T 4x4");
  v.H = static_cast<int>(depth.shape(0)); v.W = static_cast<int>(depth.shape(1));
  if (rgb.shape(0) != v.H || rgb.shape(1) != v.W || rays.shape(0) != v.H || rays.shape(1) != v.W)
    throw std::runtime_error("view: image shapes differ");
  if (depth.dtype().is(py::dtype::of<uint16_t>())) {
    v.depth = static_cast<const uint16_t*>(depth.data());
  } else {
    py::array df = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(depth);
    keep.push_back(df);
    v.depth_f = static_cast<const float*>(df.data());
  }
  v.rgb = static_cast<const uint8_t*>(rgb.data());
  v.rays = static_cast<const float*>(rays.data());
  v.scale = static_cast<float>(d.contains("depth_scale_m") ? d["depth_scale_m"].cast<double>() : 0.001);
  const float* Tp = static_cast<const float*>(T.data());
  for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) v.R[r * 3 + c] = Tp[r * 4 + c]; v.t[r] = Tp[r * 4 + 3]; }
  keep.push_back(depth); keep.push_back(rgb); keep.push_back(rays); keep.push_back(T);
  return v;
}

py::array_t<float> to_xyz(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& c,
                          const std::vector<uint32_t>& sel) {
  py::array_t<float> o({static_cast<py::ssize_t>(sel.size()), static_cast<py::ssize_t>(3)});
  float* p = o.mutable_data();
  for (size_t k = 0; k < sel.size(); ++k) { p[3 * k] = a[sel[k]]; p[3 * k + 1] = b[sel[k]]; p[3 * k + 2] = c[sel[k]]; }
  return o;
}

// views: list of (role, dict) in stitch order. capsules: list of (a f32[3], b f32[3], ab_len2 float, r float).
// Returns (pts, rgb, nrm, conf, workspace_count, per_view_counts dict, masked_count).
py::tuple stitch_cloud(py::list views, py::list capsules, std::tuple<float, float, float> bounds_min,
                       std::tuple<float, float, float> bounds_max, std::tuple<float, float, float> roi_min,
                       std::tuple<float, float, float> roi_max, int stride, double voxel_roi_m, double voxel_env_m,
                       bool include_background, bool split_normals, long long ws_limit, long long bg_limit,
                       int n_threads, int gemm_code, int gemv_code) {
  std::vector<py::object> keep_alive;
  std::vector<std::string> roles;
  std::vector<View> vs;
  for (auto item : views) {
    auto tup = item.cast<py::tuple>();
    roles.push_back(tup[0].cast<std::string>());
    vs.push_back(parse_view(tup[1].cast<py::dict>(), keep_alive));
  }
  std::vector<Capsule> caps;
  for (auto item : capsules) {
    auto tup = item.cast<py::tuple>();
    auto a = tup[0].cast<std::vector<float>>();
    auto b = tup[1].cast<std::vector<float>>();
    Capsule c;
    for (int k = 0; k < 3; ++k) { c.a[k] = a[k]; c.ab[k] = b[k] - a[k]; }
    c.ab_len2 = static_cast<float>(tup[2].cast<double>());
    const double r = tup[3].cast<double>();
    c.r2 = static_cast<float>(r * r);
    c.point = tup[2].cast<double>() < 1e-12;
    // Conservative box: a point outside the segment's AABB grown by r + 0.1 mm is farther than r from the
    // segment by >= 0.1 mm, far above float32 rounding, so it always passes d2 > r2 (skipping it changes nothing).
    const float grow = static_cast<float>(r) + 1e-4f + 1e-3f * static_cast<float>(r);
    for (int k = 0; k < 3; ++k) { c.lo[k] = std::min(a[k], b[k]) - grow; c.hi[k] = std::max(a[k], b[k]) + grow; }
    caps.push_back(c);
  }
  float bmin[3] = {std::get<0>(bounds_min), std::get<1>(bounds_min), std::get<2>(bounds_min)};
  float bmax[3] = {std::get<0>(bounds_max), std::get<1>(bounds_max), std::get<2>(bounds_max)};
  const float rmin[3] = {std::get<0>(roi_min), std::get<1>(roi_min), std::get<2>(roi_min)};
  const float rmax[3] = {std::get<0>(roi_max), std::get<1>(roi_max), std::get<2>(roi_max)};
  float ebmin[3], ebmax[3];   // extraction bounds (workspace_only when no background)
  for (int k = 0; k < 3; ++k) {
    ebmin[k] = include_background ? bmin[k] : std::max(bmin[k], rmin[k]);
    ebmax[k] = include_background ? bmax[k] : std::min(bmax[k], rmax[k]);
  }
  stride = std::max(1, stride);
  n_threads = std::max(1, n_threads);

  Pts all;
  double t_ms[5] = {0, 0, 0, 0, 0};
  auto clk = [] { return std::chrono::steady_clock::now(); };
  auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  std::vector<size_t> view_counts(vs.size(), 0);
  Fused ws_f, bg_f;
  size_t masked = 0;
  std::vector<uint32_t> ws_sel, bg_sel;
  {
    py::gil_scoped_release release;
    // A: extraction, (view, row band) tasks, concatenated in view/row order
    const int band = 24;
    struct Task { int v, r0, r1; };
    std::vector<Task> tasks;
    for (int vi = 0; vi < static_cast<int>(vs.size()); ++vi) {
      const int h = (vs[vi].H + stride - 1) / stride;
      for (int r0 = 0; r0 < h; r0 += band) tasks.push_back(Task{vi, r0, std::min(h, r0 + band)});
    }
    auto c0 = clk();
    std::vector<Pts> outs(tasks.size());
    parallel_for(static_cast<int>(tasks.size()), n_threads, [&](int t) {
      extract_band(vs[tasks[t].v], stride, tasks[t].r0, tasks[t].r1, ebmin, ebmax, gemm_code, outs[t]);
    });
    size_t total = 0;
    std::vector<size_t> toff(tasks.size());
    for (size_t t = 0; t < tasks.size(); ++t) {
      toff[t] = total;
      view_counts[tasks[t].v] += outs[t].size();
      total += outs[t].size();
    }
    all.x.resize(total); all.y.resize(total); all.z.resize(total); all.nx.resize(total); all.ny.resize(total);
    all.nz.resize(total); all.w.resize(total); all.r.resize(total); all.g.resize(total); all.b.resize(total);
    parallel_for(static_cast<int>(tasks.size()), n_threads, [&](int t) {
      const Pts& o = outs[t];
      const size_t d = toff[t];
      std::copy(o.x.begin(), o.x.end(), all.x.begin() + d); std::copy(o.y.begin(), o.y.end(), all.y.begin() + d);
      std::copy(o.z.begin(), o.z.end(), all.z.begin() + d); std::copy(o.nx.begin(), o.nx.end(), all.nx.begin() + d);
      std::copy(o.ny.begin(), o.ny.end(), all.ny.begin() + d); std::copy(o.nz.begin(), o.nz.end(), all.nz.begin() + d);
      std::copy(o.w.begin(), o.w.end(), all.w.begin() + d); std::copy(o.r.begin(), o.r.end(), all.r.begin() + d);
      std::copy(o.g.begin(), o.g.end(), all.g.begin() + d); std::copy(o.b.begin(), o.b.end(), all.b.begin() + d);
    });
    auto c1 = clk();
    t_ms[0] = ms(c0, c1);

    // B: capsule mask + workspace/context split
    std::vector<uint8_t> cls(total);   // 0 = masked, 1 = workspace, 2 = context
    parallel_for(static_cast<int>((total + 32767) / 32768), n_threads, [&](int t) {
      const size_t k0 = static_cast<size_t>(t) * 32768, k1 = std::min(total, k0 + 32768);
      for (size_t k = k0; k < k1; ++k) {
        const float px = all.x[k], py = all.y[k], pz = all.z[k];
        bool keep = true;
        for (const Capsule& c : caps) {
          if (px < c.lo[0] || px > c.hi[0] || py < c.lo[1] || py > c.hi[1] || pz < c.lo[2] || pz > c.hi[2]) continue;
          float d2;
          if (c.point) {
            const float e0 = px - c.a[0], e1 = py - c.a[1], e2 = pz - c.a[2];
            d2 = e0 * e0 + e1 * e1 + e2 * e2;
          } else {
            const float ap[3] = {px - c.a[0], py - c.a[1], pz - c.a[2]};
            float tt = dot3(ap, c.ab, gemv_code) / c.ab_len2;      // (ap @ ab) / ab_len2
            tt = std::min(1.0f, std::max(0.0f, tt));
            const float e0 = px - (c.a[0] + tt * c.ab[0]);
            const float e1 = py - (c.a[1] + tt * c.ab[1]);
            const float e2 = pz - (c.a[2] + tt * c.ab[2]);
            d2 = e0 * e0 + e1 * e1 + e2 * e2;
          }
          if (!(d2 > c.r2)) { keep = false; break; }
        }
        if (!keep) { cls[k] = 0; continue; }
        const bool in_roi = !include_background || (px >= rmin[0] && px <= rmax[0] && py >= rmin[1] && py <= rmax[1] &&
                                                     pz >= rmin[2] && pz <= rmax[2]);
        cls[k] = in_roi ? 1 : 2;
      }
    });
    std::vector<uint32_t> ws_idx, bg_idx;
    ws_idx.reserve(total);
    for (size_t k = 0; k < total; ++k) {
      if (cls[k] == 0) ++masked;
      else if (cls[k] == 1) ws_idx.push_back(static_cast<uint32_t>(k));
      else bg_idx.push_back(static_cast<uint32_t>(k));
    }
    auto c2 = clk();
    t_ms[1] = ms(c1, c2);
    // C: voxel fusion per tier (workspace keeps the split-normal keys; context never splits)
    voxel_fuse(all, ws_idx, static_cast<float>(voxel_roi_m), bmin, split_normals, n_threads, ws_f);
    ws_sel = sample_indices(ws_f.size(), ws_limit);
    auto c3 = clk();
    t_ms[2] = ms(c2, c3);
    if (include_background) {
      voxel_fuse(all, bg_idx, static_cast<float>(voxel_env_m), bmin, false, n_threads, bg_f);
      bg_sel = sample_indices(bg_f.size(), bg_limit);
    }
    t_ms[3] = ms(c3, clk());
  }
  const py::ssize_t n_out = static_cast<py::ssize_t>(ws_sel.size() + bg_sel.size());
  py::array_t<float> pts({n_out, static_cast<py::ssize_t>(3)}), nrm({n_out, static_cast<py::ssize_t>(3)});
  py::array_t<uint8_t> rgb({n_out, static_cast<py::ssize_t>(3)});
  py::array_t<float> conf({n_out});
  float* pp = pts.mutable_data();
  float* np_ = nrm.mutable_data();
  uint8_t* cp = rgb.mutable_data();
  float* fp = conf.mutable_data();
  size_t o = 0;
  for (int tier = 0; tier < 2; ++tier) {
    const Fused& f = tier == 0 ? ws_f : bg_f;
    const auto& sel = tier == 0 ? ws_sel : bg_sel;
    for (uint32_t i : sel) {
      pp[3 * o] = f.x[i]; pp[3 * o + 1] = f.y[i]; pp[3 * o + 2] = f.z[i];
      np_[3 * o] = f.nx[i]; np_[3 * o + 1] = f.ny[i]; np_[3 * o + 2] = f.nz[i];
      cp[3 * o] = f.r[i]; cp[3 * o + 1] = f.g[i]; cp[3 * o + 2] = f.b[i];
      fp[o] = f.cf[i];
      ++o;
    }
  }
  py::dict per_view;
  for (size_t k = 0; k < roles.size(); ++k) per_view[py::str(roles[k])] = static_cast<long long>(view_counts[k]);
  py::dict timing;
  timing["extract_ms"] = t_ms[0];
  timing["mask_split_ms"] = t_ms[1];
  timing["fuse_workspace_ms"] = t_ms[2];
  timing["fuse_context_ms"] = t_ms[3];
  timing["input_points"] = static_cast<long long>(all.size());
  return py::make_tuple(pts, rgb, nrm, conf, static_cast<long long>(ws_sel.size()), per_view,
                        static_cast<long long>(masked), timing);
}

// encode_wp3c_binary record packing (no decimation: the caller keeps n <= WP3C_MAX_POINTS).
// Returns (bmin f32[3], bmax f32[3], records uint8 (n*12)).
py::tuple encode_wp3c_records(py::array_t<float, py::array::c_style | py::array::forcecast> pts,
                              py::array_t<uint8_t, py::array::c_style | py::array::forcecast> rgb,
                              py::array_t<float, py::array::c_style | py::array::forcecast> nrm,
                              py::array_t<float, py::array::c_style | py::array::forcecast> conf, int n_threads) {
  const py::ssize_t n = pts.ndim() == 2 ? pts.shape(0) : 0;
  if (n == 0 || pts.shape(1) != 3 || rgb.size() != n * 3 || nrm.size() != n * 3 || conf.size() != n)
    throw std::runtime_error("encode: need n > 0 and matching (n,3)/(n,) arrays");
  const float* p = pts.data();
  const uint8_t* c = rgb.data();
  const float* nm = nrm.data();
  const float* cf = conf.data();
  py::array_t<float> vmin(3), vmax(3);
  py::array_t<uint8_t> rec(n * 12);
  float bmin[3], bmax[3], span[3];
  uint8_t* out = rec.mutable_data();
  {
    py::gil_scoped_release release;
    for (int k = 0; k < 3; ++k) { bmin[k] = p[k]; bmax[k] = p[k]; }
    for (py::ssize_t i = 1; i < n; ++i)
      for (int k = 0; k < 3; ++k) {
        const float v = p[3 * i + k];
        if (v < bmin[k]) bmin[k] = v;     // stitched points are finite (bounds-checked)
        if (v > bmax[k]) bmax[k] = v;
      }
    for (int k = 0; k < 3; ++k) { bmax[k] = std::max(bmax[k], bmin[k] + 1e-3f); span[k] = bmax[k] - bmin[k]; }
    parallel_for(static_cast<int>((n + 32767) / 32768), n_threads, [&](int t) {
      const py::ssize_t i0 = static_cast<py::ssize_t>(t) * 32768, i1 = std::min<py::ssize_t>(n, i0 + 32768);
      for (py::ssize_t i = i0; i < i1; ++i) {
        uint8_t* r = out + 12 * i;
        for (int k = 0; k < 3; ++k) {
          float q = std::nearbyint((p[3 * i + k] - bmin[k]) / span[k] * 65535.0f);
          q = std::min(65535.0f, std::max(0.0f, q));
          const uint16_t u = static_cast<uint16_t>(q);
          r[2 * k] = static_cast<uint8_t>(u & 0xFF);
          r[2 * k + 1] = static_cast<uint8_t>(u >> 8);
        }
        r[6] = c[3 * i]; r[7] = c[3 * i + 1]; r[8] = c[3 * i + 2];
        for (int k = 0; k < 2; ++k) {
          float q = std::nearbyint(nm[3 * i + k] * 127.0f);
          q = std::min(127.0f, std::max(-127.0f, q));
          r[9 + k] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
        float q7 = std::nearbyint(cf[i] * 127.0f);
        q7 = std::min(127.0f, std::max(0.0f, q7));
        r[11] = static_cast<uint8_t>(static_cast<uint8_t>(q7) | (nm[3 * i + 2] < 0.0f ? 0x80 : 0));
      }
    });
  }
  std::memcpy(vmin.mutable_data(), bmin, sizeof(bmin));
  std::memcpy(vmax.mutable_data(), bmax, sizeof(bmax));
  return py::make_tuple(vmin, vmax, rec);
}

}  // namespace wp3ck

void register_cloud_kernels(py::module_& m) {
  m.def("stitch_cloud", &wp3ck::stitch_cloud, "Multi-core C++ MultiViewEnvironmentStitcher CPU path");
  m.def("encode_wp3c_records", &wp3ck::encode_wp3c_records, "WP3C v2 record packing");
  m.def("dot3_probe", [](py::array_t<float, py::array::c_style | py::array::forcecast> x,
                         py::array_t<float, py::array::c_style | py::array::forcecast> y, int code) {
    const py::ssize_t n = x.shape(0);
    py::array_t<float> out(n);
    for (py::ssize_t i = 0; i < n; ++i) out.mutable_data()[i] = wp3ck::dot3(x.data() + 3 * i, y.data(), code);
    return out;
  }, "dot3 of each row of x (N,3) with y (3,) using order code");
}
