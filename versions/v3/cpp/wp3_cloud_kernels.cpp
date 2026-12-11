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
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace wp3ck {

// Persistent worker pool: the stitcher calls parallel_for several times per frame, and creating threads each
// time costs ~0.1 ms per call in a VM. Workers sleep on a condition variable between calls.
class ThreadPool {
 public:
  static ThreadPool& get() {
    static ThreadPool* p = new ThreadPool();   // never destroyed: workers may still be parked at exit
    return *p;
  }
  void run(int n_tasks, int n_threads, const std::function<void(int)>& fn) {
    std::lock_guard<std::mutex> call_lock(call_mu_);   // one parallel_for at a time
    const int helpers = n_threads - 1;
    {
      std::lock_guard<std::mutex> lk(mu_);
      while (static_cast<int>(threads_.size()) < helpers) {
        const int id = static_cast<int>(threads_.size());
        threads_.emplace_back([this, id] { loop(id); });
        threads_.back().detach();
      }
      fn_ = &fn;
      n_tasks_ = n_tasks;
      next_.store(0);
      helpers_ = helpers;
      pending_ = helpers;
      ++gen_;
    }
    cv_.notify_all();
    work();
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return pending_ == 0; });
    fn_ = nullptr;
  }

 private:
  void work() {
    for (int t = next_.fetch_add(1); t < n_tasks_; t = next_.fetch_add(1)) (*fn_)(t);
  }
  void loop(int id) {
    uint64_t seen = 0;
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      cv_.wait(lk, [&] { return gen_ != seen; });
      seen = gen_;
      if (id >= helpers_) continue;
      lk.unlock();
      work();
      lk.lock();
      if (--pending_ == 0) done_cv_.notify_one();
    }
  }
  std::mutex call_mu_, mu_;
  std::condition_variable cv_, done_cv_;
  std::vector<std::thread> threads_;
  const std::function<void(int)>* fn_ = nullptr;
  int n_tasks_ = 0, helpers_ = 0, pending_ = 0;
  uint64_t gen_ = 0;
  std::atomic<int> next_{0};
};

template <typename F>
void parallel_for(int n_tasks, int n_threads, F&& fn) {
  n_threads = std::max(1, std::min(n_threads, n_tasks));
  if (n_threads == 1) {
    for (int t = 0; t < n_tasks; ++t) fn(t);
    return;
  }
  const std::function<void(int)> f = std::forward<F>(fn);
  ThreadPool::get().run(n_tasks, n_threads, f);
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

struct Prod { float w, x, y, z, r, g, b, nx, ny, nz; };   // float32 weighted products, as NumPy forms them

// One voxel tier's output of one band task: keys and products in input order.
struct TierBuf {
  std::vector<int64_t> key;
  std::vector<Prod> prod;
  size_t n = 0;
  int64_t lo = std::numeric_limits<int64_t>::max(), hi = std::numeric_limits<int64_t>::min();
  void reset(size_t cap) {
    if (key.size() < cap) { key.resize(cap); prod.resize(cap); }   // grows once, then reused frame to frame
    n = 0;
    lo = std::numeric_limits<int64_t>::max(); hi = std::numeric_limits<int64_t>::min();
  }
};
struct TaskBuf { TierBuf ws, bg; size_t extracted = 0, masked = 0; };

struct FuseParams {
  const float* ebmin; const float* ebmax;     // extraction bounds
  const float* bmin;                          // voxel grid origin (full bounds)
  const float* rmin; const float* rmax;       // workspace ROI
  const std::vector<Capsule>* caps;
  float vox_ws, vox_bg;
  bool include_background, split_normals;
  int gemm_code, gemv_code;
};

inline bool capsule_masked(float px, float py, float pz, const std::vector<Capsule>& caps, int gemv_code) {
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
    if (!(d2 > c.r2)) return true;
  }
  return false;
}

// voxel key of _voxel_fuse_tier: floor((p - bmin) / voxel) packed, optionally x6 for the dominant normal axis/sign
inline int64_t voxel_key(float x, float y, float z, float nx, float ny, float nz, const float* bmin, float vox, bool split) {
  const int64_t q0 = static_cast<int64_t>(std::floor((x - bmin[0]) / vox));
  const int64_t q1 = static_cast<int64_t>(std::floor((y - bmin[1]) / vox));
  const int64_t q2 = static_cast<int64_t>(std::floor((z - bmin[2]) / vox));
  int64_t key = q0 * 1048576 + q1 * 1024 + q2;
  if (split) {
    const float a0 = std::fabs(nx), a1 = std::fabs(ny), a2 = std::fabs(nz);
    int axis = 0; float best = a0;          // argmax: first maximum
    if (a1 > best) { axis = 1; best = a1; }
    if (a2 > best) { axis = 2; }
    const float comp = axis == 0 ? nx : (axis == 1 ? ny : nz);
    key = key * 6 + axis * 2 + (comp < 0.0f ? 1 : 0);
  }
  return key;
}

inline void push_tier(TierBuf& t, int64_t key, float x, float y, float z, float nx, float ny, float nz, float wc,
                      uint8_t r, uint8_t g, uint8_t b) {
  const float w = std::max(wc, 0.05f);
  Prod& p = t.prod[t.n];
  p.w = w; p.x = x * w; p.y = y * w; p.z = z * w;
  p.r = static_cast<float>(r) * w; p.g = static_cast<float>(g) * w; p.b = static_cast<float>(b) * w;
  p.nx = nx * w; p.ny = ny * w; p.nz = nz * w;
  t.key[t.n++] = key;
  t.lo = std::min(t.lo, key); t.hi = std::max(t.hi, key);
}

template <int CODE>
inline float dot3c(float x0, float x1, float x2, float y0, float y1, float y2) {
  const float x[3] = {x0, x1, x2}, y[3] = {y0, y1, y2};
  if constexpr (CODE <= 0) {
    return (x[0] * y[0] + x[1] * y[1]) + x[2] * y[2];
  } else {
    constexpr int pi = (CODE - 1) >> 1, v = (CODE - 1) & 1;
    constexpr int i = kPerm[pi][0], j = kPerm[pi][1], k = kPerm[pi][2];
    if constexpr (v == 0) return std::fma(x[k], y[k], std::fma(x[j], y[j], x[i] * y[i]));
    else return std::fma(x[k], y[k], x[i] * y[i] + x[j] * y[j]);
  }
}

// One band of subsampled rows [r0, r1) of a view, all per-point work in one pass:
// MultiViewEnvironmentStitcher._extract_view (rows i-1, i, i+1 kept in rolling buffers, so each pixel's point is
// computed once with the same float32 ray * depth products as NumPy), then the robot capsule mask, the
// workspace/context split and the voxel key + weighted products of the tier the point goes to.
// Each row runs in two loops: a branch-free one over all pixels (depth/edge tests, transform, normal; the
// compiler vectorises it, and IEEE add/mul/div/sqrt/fma give the same bits in SIMD lanes), then a scalar one
// over the accepted pixels only. GC is the BLAS dot-product order, fixed at compile time so the loop has no switch.
// Loop 1 of extract_fuse_band_t: branch-free over one row (restrict parameters so GCC vectorises it).
template <int GC>
void row_geometry(int w, const float* __restrict Du, const float* __restrict Dc, const float* __restrict Dd,
                  const float* __restrict Xu, const float* __restrict Xc, const float* __restrict Xd,
                  const float* __restrict Yu, const float* __restrict Yc, const float* __restrict Yd,
                  const float* __restrict Zu, const float* __restrict Zc, const float* __restrict Zd,
                  const float* __restrict Rm, const float* __restrict tv, const float* __restrict bmin,
                  const float* __restrict bmax, float* __restrict qx_, float* __restrict qy_, float* __restrict qz_,
                  float* __restrict nx_, float* __restrict ny_, float* __restrict nz_, float* __restrict cv_,
                  int32_t* __restrict ok_) {
  const float jump = 0.018f;
  const float R0 = Rm[0], R1 = Rm[1], R2 = Rm[2], R3 = Rm[3], R4 = Rm[4], R5 = Rm[5], R6 = Rm[6], R7 = Rm[7], R8 = Rm[8];
  const float t0 = tv[0], t1 = tv[1], t2 = tv[2];
  const float bx0 = bmin[0], by0 = bmin[1], bz0 = bmin[2];
  const float bx1 = bmax[0], by1 = bmax[1], bz1 = bmax[2];
  for (int j = 1; j < w - 1; ++j) {
    const float c = Dc[j];
    // the accept mask is built as int32 so every lane has one width (bool chains block GCC's vectoriser)
    int32_t okm = (c > 0.14f) ? 1 : 0; okm &= (c < 1.85f) ? 1 : 0; okm &= (std::fabs(c) <= std::numeric_limits<float>::max()) ? 1 : 0;
    float md = std::fabs(c - Du[j]);
    float e = std::fabs(c - Dd[j]); md = md < e ? e : md;       // std::max(md, e)
    e = std::fabs(c - Dc[j - 1]); md = md < e ? e : md;
    e = std::fabs(c - Dc[j + 1]); md = md < e ? e : md;
    const float px = Xc[j], py = Yc[j], pz = Zc[j];
    const float qx = dot3c<GC>(px, py, pz, R0, R1, R2) + t0;
    const float qy = dot3c<GC>(px, py, pz, R3, R4, R5) + t1;
    const float qz = dot3c<GC>(px, py, pz, R6, R7, R8) + t2;
    okm &= (qx >= bx0) ? 1 : 0; okm &= (qx <= bx1) ? 1 : 0; okm &= (qy >= by0) ? 1 : 0;
    okm &= (qy <= by1) ? 1 : 0; okm &= (qz >= bz0) ? 1 : 0; okm &= (qz <= bz1) ? 1 : 0;
    const float dx0 = Xc[j + 1] - Xc[j - 1], dx1 = Yc[j + 1] - Yc[j - 1], dx2 = Zc[j + 1] - Zc[j - 1];
    const float dy0 = Xd[j] - Xu[j], dy1 = Yd[j] - Yu[j], dy2 = Zd[j] - Zu[j];
    float c0 = dy1 * dx2 - dy2 * dx1;
    float c1 = dy2 * dx0 - dy0 * dx2;
    float c2 = dy0 * dx1 - dy1 * dx0;
    const float nrm = std::sqrt((c0 * c0 + c1 * c1) + c2 * c2) + 1e-6f;
    c0 = c0 / nrm; c1 = c1 / nrm; c2 = c2 / nrm;
    const bool flip = c2 > 0.0f;
    c0 = flip ? -c0 : c0; c1 = flip ? -c1 : c1; c2 = flip ? -c2 : c2;
    float cosv = -c2;
    cosv = cosv < 0.0f ? 0.0f : cosv;                            // std::max(0, .)
    cosv = 1.0f < cosv ? 1.0f : cosv;                            // std::min(1, .)
    qx_[j] = qx; qy_[j] = qy; qz_[j] = qz;
    nx_[j] = dot3c<GC>(c0, c1, c2, R0, R1, R2);
    ny_[j] = dot3c<GC>(c0, c1, c2, R3, R4, R5);
    nz_[j] = dot3c<GC>(c0, c1, c2, R6, R7, R8);
    cv_[j] = cosv;
    okm &= (md < jump) ? 1 : 0; okm &= (cosv > 0.25f) ? 1 : 0;
    ok_[j] = okm;
  }
}

template <int GC>
void extract_fuse_band_t(const View& v, int s, int r0, int r1, const FuseParams& fp, TaskBuf& tb) {
  tb.extracted = 0; tb.masked = 0;
  const int h = (v.H + s - 1) / s, w = (v.W + s - 1) / s;
  const int i0 = std::max(1, r0), i1 = std::min(h - 1, r1);
  const size_t cap = (h < 3 || w < 3 || i0 >= i1) ? 0 : static_cast<size_t>(i1 - i0) * static_cast<size_t>(w);
  tb.ws.reset(cap);
  tb.bg.reset(fp.include_background ? cap : 0);
  if (cap == 0) return;    // NumPy: no inner pixels -> the edge mask is all False
  thread_local std::vector<float> buf;
  const size_t W = static_cast<size_t>(w);
  if (buf.size() < 26 * W) buf.resize(26 * W);
  float* D[3] = {buf.data(), buf.data() + W, buf.data() + 2 * W};
  float* PX[3] = {buf.data() + 3 * W, buf.data() + 4 * W, buf.data() + 5 * W};
  float* PY[3] = {buf.data() + 6 * W, buf.data() + 7 * W, buf.data() + 8 * W};
  float* PZ[3] = {buf.data() + 9 * W, buf.data() + 10 * W, buf.data() + 11 * W};
  float* QX = buf.data() + 12 * W; float* QY = buf.data() + 13 * W; float* QZ = buf.data() + 14 * W;
  float* NX = buf.data() + 15 * W; float* NY = buf.data() + 16 * W; float* NZ = buf.data() + 17 * W;
  float* CV = buf.data() + 18 * W;
  int32_t* OK = reinterpret_cast<int32_t*>(buf.data() + 19 * W);   // one int32 per pixel (same width as float lanes)
  auto load = [&](int i, float* __restrict Dr, float* __restrict Px, float* __restrict Py, float* __restrict Pz) {
    const size_t base = static_cast<size_t>(i) * s * v.W;
    const float sc = v.scale;
    if (v.depth_f) {
      for (int j = 0; j < w; ++j) Dr[j] = v.depth_f[base + static_cast<size_t>(j) * s];
    } else {
      const uint16_t* dp = v.depth + base;
      for (int j = 0; j < w; ++j) Dr[j] = static_cast<float>(dp[static_cast<size_t>(j) * s]) * sc;
    }
    const float* ray = v.rays + base * 3;
    for (int j = 0; j < w; ++j) {
      const float d = Dr[j];
      const float* r = ray + static_cast<size_t>(j) * s * 3;
      Px[j] = r[0] * d; Py[j] = r[1] * d; Pz[j] = r[2] * d;
    }
  };
  load(i0 - 1, D[0], PX[0], PY[0], PZ[0]);
  load(i0, D[1], PX[1], PY[1], PZ[1]);
  const bool any_caps = !fp.caps->empty();
  size_t extracted = 0, masked = 0;
  for (int i = i0; i < i1; ++i) {
    load(i + 1, D[2], PX[2], PY[2], PZ[2]);
    // loop 1: branch-free over the row
    row_geometry<GC>(w, D[0], D[1], D[2], PX[0], PX[1], PX[2], PY[0], PY[1], PY[2], PZ[0], PZ[1], PZ[2], v.R, v.t,
                     fp.ebmin, fp.ebmax, QX, QY, QZ, NX, NY, NZ, CV, OK);
    const int32_t* ok_ = OK;
    const float* qx_ = QX; const float* qy_ = QY; const float* qz_ = QZ;
    const float* nx_ = NX; const float* ny_ = NY; const float* nz_ = NZ; const float* cv_ = CV;
    // loop 2: accepted pixels only
    const uint8_t* crow = v.rgb + static_cast<size_t>(i) * s * v.W * 3;
    for (int j = 1; j < w - 1; ++j) {
      if (!ok_[j]) continue;
      ++extracted;
      const float qx = qx_[j], qy = qy_[j], qz = qz_[j];
      if (any_caps && capsule_masked(qx, qy, qz, *fp.caps, fp.gemv_code)) { ++masked; continue; }
      const float nx = nx_[j], ny = ny_[j], nz = nz_[j];
      const float cosv = cv_[j];
      const float wc = cosv * std::sqrt(cosv);
      const uint8_t* col = crow + static_cast<size_t>(j) * s * 3;
      const bool in_roi = !fp.include_background ||
                          (qx >= fp.rmin[0] && qx <= fp.rmax[0] && qy >= fp.rmin[1] && qy <= fp.rmax[1] &&
                           qz >= fp.rmin[2] && qz <= fp.rmax[2]);
      if (in_roi)
        push_tier(tb.ws, voxel_key(qx, qy, qz, nx, ny, nz, fp.bmin, fp.vox_ws, fp.split_normals),
                  qx, qy, qz, nx, ny, nz, wc, col[0], col[1], col[2]);
      else
        push_tier(tb.bg, voxel_key(qx, qy, qz, nx, ny, nz, fp.bmin, fp.vox_bg, false),
                  qx, qy, qz, nx, ny, nz, wc, col[0], col[1], col[2]);
    }
    std::swap(D[0], D[1]); std::swap(D[1], D[2]);
    std::swap(PX[0], PX[1]); std::swap(PX[1], PX[2]);
    std::swap(PY[0], PY[1]); std::swap(PY[1], PY[2]);
    std::swap(PZ[0], PZ[1]); std::swap(PZ[1], PZ[2]);
  }
  tb.extracted = extracted;
  tb.masked = masked;
}

void extract_fuse_band(const View& v, int s, int r0, int r1, const FuseParams& fp, TaskBuf& tb) {
  switch (fp.gemm_code) {
    case 1: return extract_fuse_band_t<1>(v, s, r0, r1, fp, tb);
    case 2: return extract_fuse_band_t<2>(v, s, r0, r1, fp, tb);
    case 3: return extract_fuse_band_t<3>(v, s, r0, r1, fp, tb);
    case 4: return extract_fuse_band_t<4>(v, s, r0, r1, fp, tb);
    case 5: return extract_fuse_band_t<5>(v, s, r0, r1, fp, tb);
    case 6: return extract_fuse_band_t<6>(v, s, r0, r1, fp, tb);
    case 7: return extract_fuse_band_t<7>(v, s, r0, r1, fp, tb);
    case 8: return extract_fuse_band_t<8>(v, s, r0, r1, fp, tb);
    case 9: return extract_fuse_band_t<9>(v, s, r0, r1, fp, tb);
    case 10: return extract_fuse_band_t<10>(v, s, r0, r1, fp, tb);
    case 11: return extract_fuse_band_t<11>(v, s, r0, r1, fp, tb);
    case 12: return extract_fuse_band_t<12>(v, s, r0, r1, fp, tb);
    default: return extract_fuse_band_t<0>(v, s, r0, r1, fp, tb);
  }
}

struct Fused {
  std::vector<float> x, y, z, nx, ny, nz, cf;
  std::vector<uint8_t> r, g, b;
  size_t size() const { return x.size(); }
};

struct FuseScratch { std::vector<uint64_t> a, b; std::vector<uint32_t> hist; };

// MultiViewEnvironmentStitcher._voxel_fuse_tier (NumPy branch) over one tier, whose points are the band tasks'
// buffers in task order (= NumPy's view/row input order).
// np.unique sorts the voxel keys and np.bincount sums each voxel in input order. Each point gets one 64-bit
// word (key - min_key) << idx_bits | input_position; sorting those words gives exactly that order (key
// ascending, input order inside a voxel), and an LSD radix sort over the key bits does it in a few linear
// passes. Runs of equal keys are summed in float64 in input order, as np.bincount does, split across threads
// at run boundaries. The result does not depend on the thread count.
// limit >= 0 applies _sample_points (indices k * m // limit) inside the fusion: voxels that would be dropped
// are skipped instead of summed, and out holds only the kept voxels, in order.
void fuse_tier(std::vector<TaskBuf>& tbs, size_t n_tasks, bool background, int n_threads, long long limit,
               FuseScratch& S, Fused& out) {
  auto tier = [&](size_t t) -> TierBuf& { return background ? tbs[t].bg : tbs[t].ws; };
  out = Fused();
  std::vector<size_t> off(n_tasks + 1, 0);
  int64_t key_lo = std::numeric_limits<int64_t>::max(), key_hi = std::numeric_limits<int64_t>::min();
  for (size_t t = 0; t < n_tasks; ++t) {
    const TierBuf& tb = tier(t);
    off[t + 1] = off[t] + tb.n;
    if (tb.n) { key_lo = std::min(key_lo, tb.lo); key_hi = std::max(key_hi, tb.hi); }
  }
  const size_t n = off[n_tasks];
  if (n == 0) return;
  const int T = std::max(1, n_threads);
  const uint64_t span = static_cast<uint64_t>(key_hi) - static_cast<uint64_t>(key_lo);
  // the low bits hold (task, position in task): ordered like the input, and they address the task's own
  // product buffer directly, so the products are never copied into one array
  size_t max_local = 1;
  for (size_t t = 0; t < n_tasks; ++t) max_local = std::max(max_local, tier(t).n);
  int local_bits = 1, task_bits = 1;
  while ((size_t{1} << local_bits) < max_local) ++local_bits;
  while ((size_t{1} << task_bits) < n_tasks) ++task_bits;
  const int idx_bits = local_bits + task_bits;
  int key_bits = 0;
  while (key_bits < 64 && (span >> key_bits) != 0) ++key_bits;
  if (idx_bits + key_bits > 64) throw std::runtime_error("voxel_fuse: key range too large");
  if (S.a.size() < n) { S.a.resize(n); S.b.resize(n); }
  uint64_t* a = S.a.data();
  uint64_t* b = S.b.data();
  std::vector<const Prod*> tprod(n_tasks);
  for (size_t t = 0; t < n_tasks; ++t) tprod[t] = tier(t).prod.data();
  parallel_for(static_cast<int>(n_tasks), T, [&](int t) {
    const TierBuf& tb = tier(t);
    const size_t o = off[t];
    const uint64_t tag = static_cast<uint64_t>(t) << local_bits;
    for (size_t l = 0; l < tb.n; ++l)
      a[o + l] = ((static_cast<uint64_t>(tb.key[l]) - static_cast<uint64_t>(key_lo)) << idx_bits) | tag | l;
  });
  // LSD radix over the key bits (stable passes, so input order survives inside equal keys)
  const int n_pass = std::max(0, (key_bits + 10) / 11);
  const int RB = n_pass ? (key_bits + n_pass - 1) / n_pass : 1;   // spread the bits evenly over the passes
  const int RN = 1 << RB;
  const int sc = static_cast<int>(std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(T) * 4, (n + 8191) / 8192)));
  const size_t sch = (n + sc - 1) / sc;
  if (S.hist.size() < static_cast<size_t>(sc) * RN) S.hist.resize(static_cast<size_t>(sc) * RN);
  uint32_t* hist = S.hist.data();
  for (int p = 0; p < n_pass; ++p) {
    const int shift = idx_bits + p * RB;
    parallel_for(sc, T, [&](int c) {
      uint32_t* h = hist + static_cast<size_t>(c) * RN;
      std::fill(h, h + RN, 0u);
      const size_t k0 = c * sch, k1 = std::min(n, k0 + sch);
      for (size_t k = k0; k < k1; ++k) ++h[(a[k] >> shift) & (RN - 1)];
    });
    uint32_t run = 0;                                       // digit-major, chunk-minor exclusive prefix
    for (int d = 0; d < RN; ++d)
      for (int c = 0; c < sc; ++c) { uint32_t& h = hist[static_cast<size_t>(c) * RN + d]; const uint32_t v = h; h = run; run += v; }
    parallel_for(sc, T, [&](int c) {
      uint32_t* h = hist + static_cast<size_t>(c) * RN;
      const size_t k0 = c * sch, k1 = std::min(n, k0 + sch);
      for (size_t k = k0; k < k1; ++k) { const uint64_t v = a[k]; b[h[(v >> shift) & (RN - 1)]++] = v; }
    });
    std::swap(a, b);
  }
  // runs of equal keys -> voxels. Chunk c owns the runs whose first element lies in it.
  const uint64_t local_mask = (uint64_t{1} << local_bits) - 1;
  const uint64_t task_mask = (uint64_t{1} << task_bits) - 1;
  auto prod_at = [&](uint64_t v) -> const Prod& { return tprod[(v >> local_bits) & task_mask][v & local_mask]; };
  std::vector<size_t> runs(sc, 0);
  parallel_for(sc, T, [&](int c) {
    const size_t k0 = c * sch, k1 = std::min(n, k0 + sch);
    size_t r = 0;
    for (size_t k = k0; k < k1; ++k) r += (k == 0 || (a[k] >> idx_bits) != (a[k - 1] >> idx_bits));
    runs[c] = r;
  });
  std::vector<size_t> roff(sc + 1, 0);
  for (int c = 0; c < sc; ++c) roff[c + 1] = roff[c] + runs[c];
  const size_t m = roff[sc];
  const bool thin = limit >= 0 && static_cast<size_t>(limit) < m;
  const uint64_t L = thin ? static_cast<uint64_t>(limit) : m;
  // voxel ordinal q is kept iff q == (k * m) // L for k = ceil(q * L / m); it goes to output slot k
  auto slot_of = [&](uint64_t q) -> int64_t {
    if (!thin) return static_cast<int64_t>(q);
    const uint64_t k = (q * L + m - 1) / m;
    return (k < L && (k * m) / L == q) ? static_cast<int64_t>(k) : -1;
  };
  const size_t m_out = static_cast<size_t>(L);
  out.x.resize(m_out); out.y.resize(m_out); out.z.resize(m_out); out.nx.resize(m_out); out.ny.resize(m_out);
  out.nz.resize(m_out); out.cf.resize(m_out); out.r.resize(m_out); out.g.resize(m_out); out.b.resize(m_out);
  parallel_for(sc, T, [&](int c) {
    const size_t k0 = c * sch, k1 = std::min(n, k0 + sch);
    size_t k = k0;
    while (k < k1 && k != 0 && (a[k] >> idx_bits) == (a[k - 1] >> idx_bits)) ++k;   // run started earlier
    size_t q = roff[c];
    while (k < k1) {
      const uint64_t kk = a[k] >> idx_bits;
      const int64_t slot = slot_of(q);
      if (slot < 0) {                                   // dropped by the point cap: skip the run
        do { ++k; } while (k < n && (a[k] >> idx_bits) == kk);
        ++q;
        continue;
      }
      double ws = 0, px = 0, py = 0, pz = 0, cr = 0, cg = 0, cb = 0, nx = 0, ny = 0, nz = 0;
      do {
        if (k + 8 < n) __builtin_prefetch(&prod_at(a[k + 8]));
        const Prod& pr = prod_at(a[k]);
        ws += pr.w; px += pr.x; py += pr.y; pz += pr.z; cr += pr.r; cg += pr.g; cb += pr.b;
        nx += pr.nx; ny += pr.ny; nz += pr.nz;
        ++k;
      } while (k < n && (a[k] >> idx_bits) == kk);
      const float wsum = static_cast<float>(ws);
      const float inv_w = 1.0f / std::max(wsum, 1e-6f);
      out.x[slot] = static_cast<float>(px) * inv_w;
      out.y[slot] = static_cast<float>(py) * inv_w;
      out.z[slot] = static_cast<float>(pz) * inv_w;
      auto u8 = [&](double sum) {
        double v = sum * static_cast<double>(inv_w);
        v = std::min(255.0, std::max(0.0, v));
        return static_cast<uint8_t>(v);
      };
      out.r[slot] = u8(cr); out.g[slot] = u8(cg); out.b[slot] = u8(cb);
      const float n0 = static_cast<float>(nx), n1 = static_cast<float>(ny), n2 = static_cast<float>(nz);
      const float nn = std::max(std::sqrt((n0 * n0 + n1 * n1) + n2 * n2), 1e-6f);
      out.nx[slot] = n0 / nn; out.ny[slot] = n1 / nn; out.nz[slot] = n2 / nn;
      out.cf[slot] = std::min(1.0f, std::max(0.1f, wsum * 0.5f));
      ++q;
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

  double t_ms[5] = {0, 0, 0, 0, 0};
  auto clk = [] { return std::chrono::steady_clock::now(); };
  auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  std::vector<size_t> view_counts(vs.size(), 0);
  Fused ws_f, bg_f;
  size_t masked = 0, total = 0;
  std::vector<uint32_t> ws_sel, bg_sel;
  {
    py::gil_scoped_release release;
    // Buffers persist between frames (no page faults or zero-fills on the hot path). One stitch at a time.
    static std::mutex scratch_mu;
    static std::vector<TaskBuf>* tbs_p = new std::vector<TaskBuf>();
    static FuseScratch* S = new FuseScratch();
    std::lock_guard<std::mutex> scratch_lock(scratch_mu);
    std::vector<TaskBuf>& tbs = *tbs_p;
    // A: extraction + robot mask + tier split + voxel keys, (view, row band) tasks in view/row order
    const int band = 16;
    struct Task { int v, r0, r1; };
    std::vector<Task> tasks;
    for (int vi = 0; vi < static_cast<int>(vs.size()); ++vi) {
      const int h = (vs[vi].H + stride - 1) / stride;
      for (int r0 = 0; r0 < h; r0 += band) tasks.push_back(Task{vi, r0, std::min(h, r0 + band)});
    }
    if (tbs.size() < tasks.size()) tbs.resize(tasks.size());
    FuseParams fp{ebmin, ebmax, bmin, rmin, rmax, &caps, static_cast<float>(voxel_roi_m), static_cast<float>(voxel_env_m),
                  include_background, split_normals, gemm_code, gemv_code};
    auto c0 = clk();
    parallel_for(static_cast<int>(tasks.size()), n_threads, [&](int t) {
      extract_fuse_band(vs[tasks[t].v], stride, tasks[t].r0, tasks[t].r1, fp, tbs[t]);
    });
    for (size_t t = 0; t < tasks.size(); ++t) {
      view_counts[tasks[t].v] += tbs[t].extracted;
      masked += tbs[t].masked;
      total += tbs[t].extracted;
    }
    auto c1 = clk();
    t_ms[0] = ms(c0, c1);
    // B: voxel fusion per tier (workspace keeps the split-normal keys; context never splits)
    fuse_tier(tbs, tasks.size(), false, n_threads, ws_limit, *S, ws_f);
    ws_sel = sample_indices(ws_f.size(), -1);
    auto c2 = clk();
    t_ms[2] = ms(c1, c2);
    if (include_background) {
      fuse_tier(tbs, tasks.size(), true, n_threads, bg_limit, *S, bg_f);
      bg_sel = sample_indices(bg_f.size(), -1);
    }
    t_ms[3] = ms(c2, clk());
  }
  const py::ssize_t n_out = static_cast<py::ssize_t>(ws_sel.size() + bg_sel.size());
  py::array_t<float> pts({n_out, static_cast<py::ssize_t>(3)}), nrm({n_out, static_cast<py::ssize_t>(3)});
  py::array_t<uint8_t> rgb({n_out, static_cast<py::ssize_t>(3)});
  py::array_t<float> conf({n_out});
  float* pp = pts.mutable_data();
  float* np_ = nrm.mutable_data();
  uint8_t* cp = rgb.mutable_data();
  float* fp = conf.mutable_data();
  {
    py::gil_scoped_release release;
    const size_t n_ws = ws_sel.size(), n_all = static_cast<size_t>(n_out);
    constexpr size_t OCH = 16384;
    parallel_for(static_cast<int>((n_all + OCH - 1) / OCH), n_threads, [&](int t) {
      const size_t o0 = static_cast<size_t>(t) * OCH, o1 = std::min(n_all, o0 + OCH);
      for (size_t o = o0; o < o1; ++o) {
        const bool ws = o < n_ws;
        const Fused& f = ws ? ws_f : bg_f;
        const uint32_t i = ws ? ws_sel[o] : bg_sel[o - n_ws];
        pp[3 * o] = f.x[i]; pp[3 * o + 1] = f.y[i]; pp[3 * o + 2] = f.z[i];
        np_[3 * o] = f.nx[i]; np_[3 * o + 1] = f.ny[i]; np_[3 * o + 2] = f.nz[i];
        cp[3 * o] = f.r[i]; cp[3 * o + 1] = f.g[i]; cp[3 * o + 2] = f.b[i];
        fp[o] = f.cf[i];
      }
    });
  }
  py::dict per_view;
  for (size_t k = 0; k < roles.size(); ++k) per_view[py::str(roles[k])] = static_cast<long long>(view_counts[k]);
  py::dict timing;
  timing["extract_ms"] = t_ms[0];
  timing["mask_split_ms"] = t_ms[1];   // merged into extract_ms (one pass per pixel)
  timing["fuse_workspace_ms"] = t_ms[2];
  timing["fuse_context_ms"] = t_ms[3];
  timing["input_points"] = static_cast<long long>(total);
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
    // per-chunk min/max in parallel (stitched points are finite, so min/max order does not matter)
    const int mc = static_cast<int>((n + 32767) / 32768);
    std::vector<float> cmin(3 * mc), cmax(3 * mc);
    parallel_for(mc, n_threads, [&](int t) {
      const py::ssize_t i0 = static_cast<py::ssize_t>(t) * 32768, i1 = std::min<py::ssize_t>(n, i0 + 32768);
      float lo[3] = {p[3 * i0], p[3 * i0 + 1], p[3 * i0 + 2]}, hi[3] = {lo[0], lo[1], lo[2]};
      for (py::ssize_t i = i0 + 1; i < i1; ++i)
        for (int k = 0; k < 3; ++k) {
          const float v = p[3 * i + k];
          if (v < lo[k]) lo[k] = v;
          if (v > hi[k]) hi[k] = v;
        }
      for (int k = 0; k < 3; ++k) { cmin[3 * t + k] = lo[k]; cmax[3 * t + k] = hi[k]; }
    });
    for (int k = 0; k < 3; ++k) { bmin[k] = cmin[k]; bmax[k] = cmax[k]; }
    for (int t = 1; t < mc; ++t)
      for (int k = 0; k < 3; ++k) {
        if (cmin[3 * t + k] < bmin[k]) bmin[k] = cmin[3 * t + k];
        if (cmax[3 * t + k] > bmax[k]) bmax[k] = cmax[3 * t + k];
      }
    for (int k = 0; k < 3; ++k) { bmax[k] = std::max(bmax[k], bmin[k] + 1e-3f); span[k] = bmax[k] - bmin[k]; }
    parallel_for(static_cast<int>((n + 8191) / 8192), n_threads, [&](int t) {
      const py::ssize_t i0 = static_cast<py::ssize_t>(t) * 8192, i1 = std::min<py::ssize_t>(n, i0 + 8192);
      for (py::ssize_t i = i0; i < i1; ++i) {
        uint8_t* r = out + 12 * i;
        for (int k = 0; k < 3; ++k) {
          float q = std::rint((p[3 * i + k] - bmin[k]) / span[k] * 65535.0f);
          q = std::min(65535.0f, std::max(0.0f, q));
          const uint16_t u = static_cast<uint16_t>(q);
          r[2 * k] = static_cast<uint8_t>(u & 0xFF);
          r[2 * k + 1] = static_cast<uint8_t>(u >> 8);
        }
        r[6] = c[3 * i]; r[7] = c[3 * i + 1]; r[8] = c[3 * i + 2];
        for (int k = 0; k < 2; ++k) {
          float q = std::rint(nm[3 * i + k] * 127.0f);
          q = std::min(127.0f, std::max(-127.0f, q));
          r[9 + k] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
        float q7 = std::rint(cf[i] * 127.0f);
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
