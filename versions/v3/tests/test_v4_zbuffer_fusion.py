"""Synthetic occlusion tests for Z-buffered 2D->3D YOLOE mask fusion and batched [tripod, third] inference.

Pure NumPy/OpenCV: no ROS, no ROCm, no Ultralytics weights.
"""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from wp3_live.gpu_object_detector import GPUObjectDetector, YOLOESemanticEngine

W, H = 320, 240
BLOCK_SIZE = (0.075, 0.025, 0.015)


def _look_at(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    z_c = target - cam_pos
    z_c = z_c / np.linalg.norm(z_c)
    up = np.array([0.0, 1.0, 0.0]) if abs(z_c[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    x_c = np.cross(z_c, up)
    x_c /= np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)
    T = np.eye(4)
    T[:3, :3] = np.column_stack((x_c, y_c, z_c))
    T[:3, 3] = cam_pos
    return T


def _view(role: str, cam_pos, *, float_depth: bool = False) -> SimpleNamespace:
    """Calibrated camera over a flat table with one Jenga block at the origin; depth is a true z-buffer."""
    fx = fy = 310.0
    K = np.array([[fx, 0.0, W / 2], [0.0, fy, H / 2], [0.0, 0.0, 1.0]])
    T_tc = _look_at(np.asarray(cam_pos, float), np.zeros(3))
    T_ct = np.linalg.inv(T_tc)
    gx, gy = np.meshgrid(np.linspace(-0.2, 0.2, 200), np.linspace(-0.2, 0.2, 200))
    gz = np.zeros_like(gx)
    gz[(np.abs(gx) <= BLOCK_SIZE[0] / 2) & (np.abs(gy) <= BLOCK_SIZE[1] / 2)] = BLOCK_SIZE[2]
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    pc = pts @ T_ct[:3, :3].T + T_ct[:3, 3]
    u = np.rint(fx * pc[:, 0] / pc[:, 2] + W / 2).astype(int)
    v = np.rint(fy * pc[:, 1] / pc[:, 2] + H / 2).astype(int)
    ok = (pc[:, 2] > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    depth = np.full((H, W), np.inf)
    np.minimum.at(depth, (v[ok], u[ok]), pc[ok, 2])
    for _ in range(3):  # fill projection holes
        hole = ~np.isfinite(depth)
        if not hole.any():
            break
        filled = cv2.erode(np.where(np.isfinite(depth), depth, 1e9).astype(np.float32), np.ones((3, 3), np.uint8))
        depth[hole] = np.where(filled[hole] < 1e8, filled[hole], np.inf)
    depth[~np.isfinite(depth)] = 0.0
    depth_raw = depth.astype(np.float32) if float_depth else np.rint(depth * 1000.0).astype(np.uint16)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    rays = np.stack(((uu - W / 2) / fx, (vv - H / 2) / fy, np.ones_like(uu)), axis=-1).astype(np.float32)
    cam = SimpleNamespace(rays_f32=rays, depth_scale_m=0.001, K_f64=K, D_f64=np.zeros(5), width=W, height=H)
    return SimpleNamespace(role=role, cam=cam, rgb_img=np.full((H, W, 3), 128, np.uint8),
                           depth_raw=depth_raw, T_table_cam=T_tc)


def _block_cloud(n: int = 200) -> np.ndarray:
    rng = np.random.default_rng(3)
    xy = rng.uniform([-0.036, -0.011], [0.036, 0.011], (n, 2))
    return np.hstack((xy, np.full((n, 1), BLOCK_SIZE[2]))).astype(np.float32)


def _project(view, pts):
    T_ct = np.linalg.inv(view.T_table_cam)
    pc = pts.astype(np.float64) @ T_ct[:3, :3].T + T_ct[:3, 3]
    K = view.cam.K_f64
    u = np.rint(K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
    v = np.rint(K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
    return u, v, pc[:, 2]


def _paint_mask(view, pts, pad: int = 3) -> np.ndarray:
    u, v, _ = _project(view, pts)
    m = np.zeros((H, W), bool)
    for uu, vv in zip(u, v):
        m[max(0, vv - pad):vv + pad + 1, max(0, uu - pad):uu + pad + 1] = True
    return m


def _occlude(view, pts, nearer_m: float, pad: int = 3) -> None:
    """Put a foreground surface `nearer_m` in front of `pts` along each camera ray (a hand/tool in front)."""
    u, v, z = _project(view, pts)
    scale = 1.0 if np.issubdtype(view.depth_raw.dtype, np.floating) else 1000.0
    for uu, vv, zz in zip(u, v, z):
        val = (zz - nearer_m) * scale
        view.depth_raw[max(0, vv - pad):vv + pad + 1, max(0, uu - pad):uu + pad + 1] = (
            val if scale == 1.0 else int(round(val)))


def _block_row(res):
    rows = [d for d in res['detections'] if d.get('geometry_class') == 'jenga_block']
    assert len(rows) == 1, res['detections']
    return rows[0]


def _detector(pred, **kw):
    eng = YOLOESemanticEngine(predictor_fn=pred, min_conf=0.35, min_period_s=0.0)
    return GPUObjectDetector(use_gpu=False, semantic_engine=eng, **kw)


# ---------------------------------------------------------------- zbuffer_visible unit checks
@pytest.mark.parametrize('float_depth', [False, True])
def test_zbuffer_visible_tolerance_boundary(float_depth):
    view = _view('tripod', (0.30, 0.20, 0.40), float_depth=float_depth)
    uu = np.array([100, 101, 102, 103])
    vv = np.array([120, 120, 120, 120])
    z_px = 0.500
    view.depth_raw[vv, uu] = z_px if float_depth else int(z_px * 1000)
    view.depth_raw[120, 103] = 0  # invalid depth -> no occlusion evidence
    z_pts = np.array([0.505, 0.511, 0.520, 0.900])  # +5 mm, +11 mm, +20 mm (hidden), invalid pixel
    vis = GPUObjectDetector.zbuffer_visible(z_pts, uu, vv, view, tol_m=0.012)
    assert vis.tolist() == [True, True, False, True]


def test_zbuffer_visible_without_depth_keeps_all():
    view = _view('tripod', (0.30, 0.20, 0.40))
    view.depth_raw = None
    vis = GPUObjectDetector.zbuffer_visible(np.array([1.0, 2.0]), np.array([1, 2]), np.array([1, 2]), view)
    assert vis.all()


# ---------------------------------------------------------------- end-to-end synthetic occlusion
def test_foreground_hand_mask_does_not_bleed_onto_background_block():
    tripod = _view('tripod', (0.32, 0.24, 0.38))
    third = _view('third', (0.0, -0.40, 0.36))
    blk = _block_cloud()
    # A hand hovers 10 cm in front of the block along the tripod rays; YOLOE masks that hand in tripod.
    _occlude(tripod, blk, nearer_m=0.10)
    hand_mask = _paint_mask(tripod, blk)

    def pred(role, _rgb, _p):
        return [{'prompt': 'human hand', 'confidence': 0.93, 'mask': hand_mask}] if role == 'tripod' else []

    rgb = np.full((len(blk), 3), 150, np.uint8)
    views = {'tripod': tripod, 'third': third}

    # Old behaviour (z-test off): the hand's 2D mask relabels the Jenga block as a human hand.
    res_old = _detector(pred, zbuffer_tol_m=None).detect_from_points_and_views(blk, rgb, views=views)
    assert _block_row(res_old)['class_name'] == 'human_hand'

    # Z-buffered: the block's projected points are behind the hand's depth, so the mask hit is rejected.
    res = _detector(pred).detect_from_points_and_views(blk, rgb, views=views)
    row = _block_row(res)
    assert row['class_name'] == 'jenga_block'
    assert row['method'] == 'geometry_footprint_v1'
    assert 'semantic_class' not in row
    # The hand itself is still reported (back-projected from its own depth), so caution is not lost.
    assert res['workspace_intrusion']['human_hand'] is True


def test_visible_block_mask_still_corroborates():
    tripod = _view('tripod', (0.32, 0.24, 0.38))
    third = _view('third', (0.0, -0.40, 0.36))
    blk = _block_cloud()
    m_tri, m_thd = _paint_mask(tripod, blk), _paint_mask(third, blk)

    def pred(role, _rgb, _p):
        return [{'prompt': 'jenga block', 'confidence': 0.9, 'mask': m_tri if role == 'tripod' else m_thd}]

    res = _detector(pred).detect_from_points_and_views(
        blk, np.full((len(blk), 3), 150, np.uint8), views={'tripod': tripod, 'third': third})
    row = _block_row(res)
    assert row['semantic_class'] == 'jenga_block'
    assert row['semantic_views'] == ['third', 'tripod']
    assert row['tier'] == 'geometry_semantic_corroborated'


def test_occluded_in_one_view_still_fused_from_the_other():
    tripod = _view('tripod', (0.32, 0.24, 0.38))
    third = _view('third', (0.0, -0.40, 0.36))
    blk = _block_cloud()
    _occlude(tripod, blk, nearer_m=0.08)               # tool in front of the block, tripod only
    tool_mask = _paint_mask(tripod, blk)
    blk_mask_third = _paint_mask(third, blk)

    def pred(role, _rgb, _p):
        if role == 'tripod':
            return [{'prompt': 'tool', 'confidence': 0.95, 'mask': tool_mask}]
        return [{'prompt': 'jenga block', 'confidence': 0.80, 'mask': blk_mask_third}]

    res = _detector(pred).detect_from_points_and_views(
        blk, np.full((len(blk), 3), 150, np.uint8), views={'tripod': tripod, 'third': third})
    row = _block_row(res)
    assert row['class_name'] == 'jenga_block'
    assert row['semantic_class'] == 'jenga_block'
    assert row['semantic_views'] == ['third']


def test_invalid_depth_falls_back_to_plain_projection():
    tripod = _view('tripod', (0.32, 0.24, 0.38))
    tripod.depth_raw[:] = 0                            # depth dropout: no evidence either way
    blk = _block_cloud()
    m = _paint_mask(tripod, blk)

    def pred(role, _rgb, _p):
        return [{'prompt': 'jenga block', 'confidence': 0.9, 'mask': m}] if role == 'tripod' else []

    res = _detector(pred).detect_from_points_and_views(
        blk, np.full((len(blk), 3), 150, np.uint8), views={'tripod': tripod})
    assert _block_row(res)['semantic_views'] == ['tripod']


# ---------------------------------------------------------------- batched [tripod, third] inference
class _T:
    def __init__(self, a):
        self._a = np.asarray(a)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._a


class _Boxes:
    cls, conf, xyxy = _T([0]), _T([0.9]), _T([[10, 10, 50, 50]])

    def __len__(self):
        return 1


def _fake_result(mask_hw):
    return SimpleNamespace(
        boxes=_Boxes(),
        masks=SimpleNamespace(data=_T(mask_hw[None].astype(np.float32))),
        names={0: 'jenga block'},
    )


class _FakeModel:
    def __init__(self, fail_batch=False):
        self.calls = []
        self.fail_batch = fail_batch

    def predict(self, src, **_kw):
        batch = isinstance(src, list)
        self.calls.append(len(src) if batch else 1)
        if batch and self.fail_batch:
            raise RuntimeError('HIP batch OOM')
        imgs = src if batch else [src]
        out = []
        for im in imgs:
            m = np.zeros(im.shape[:2], bool)
            m[: int(im[0, 0, 0])] = True              # encode which image this was via first pixel value
            out.append(_fake_result(m))
        return out


def _engine_with(model):
    eng = YOLOESemanticEngine(weights_path='')
    eng._model, eng.available, eng.min_period_s, eng.prompts = model, True, 0.0, ['jenga block']
    return eng


def _rgb(tag):
    im = np.zeros((H, W, 3), np.uint8)
    im[0, 0, :] = tag
    return im


@pytest.mark.parametrize('fail_batch', [False, True])
def test_batched_inference_maps_results_back_to_roles(fail_batch):
    model = _FakeModel(fail_batch=fail_batch)
    eng = _engine_with(model)
    out = eng.infer_views({'tripod': {'rgb_img': _rgb(7)}, 'third': {'rgb_img': _rgb(13)}}, now_mono=1.0)
    assert model.calls == ([2, 1, 1] if fail_batch else [2])
    assert eng.last_batch_size == (1 if fail_batch else 2)
    assert set(out) == {'tripod', 'third'}
    # RGB->BGR flip keeps channel 0 tag (all channels equal), so the mask height identifies the source image
    assert int(out['tripod'][0].mask_hw.any(axis=1).sum()) == 7
    assert int(out['third'][0].mask_hw.any(axis=1).sum()) == 13
    assert out['tripod'][0].canonical_class == 'jenga_block'
    assert eng.status_dict()['last_batch_size'] == eng.last_batch_size


def test_batching_can_be_disabled():
    model = _FakeModel()
    eng = _engine_with(model)
    eng.batch_views = False
    eng.infer_views({'tripod': {'rgb_img': _rgb(5)}, 'third': {'rgb_img': _rgb(9)}}, now_mono=1.0)
    assert model.calls == [1, 1]
