"""Offline tests for the display-only 16-vertex YOLOE mask outlines (`semantic_masks` in /wp3_live/gpu_detections)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np

from wp3_live.gpu_object_detector import GPUObjectDetector, SemanticMaskObs, YOLOESemanticEngine
from wp3_live.semantic_contours import CONTOUR_POINTS, mask_to_polygon, summarize_semantic_masks


def _rect_mask(h=240, w=320, x0=100, y0=60, x1=180, y1=120):
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1 + 1, x0:x1 + 1] = True
    return m


def test_rectangle_outline_has_16_points_on_its_border():
    poly = mask_to_polygon(_rect_mask())
    assert poly is not None and len(poly) == CONTOUR_POINTS
    for x, y in poly:
        assert 100 <= x <= 180 and 60 <= y <= 120
        # every vertex lies on the rectangle's border (within rounding)
        assert min(abs(x - 100), abs(x - 180), abs(y - 60), abs(y - 120)) <= 1
    # the four corners are covered by the outline extent
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    assert max(xs) - min(xs) >= 75 and max(ys) - min(ys) >= 55


def test_circle_outline_is_round_and_evenly_spaced():
    m = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(m, (100, 90), 40, 1, -1)
    poly = np.asarray(mask_to_polygon(m.astype(bool)), dtype=np.float64)
    r = np.linalg.norm(poly - np.array([100.0, 90.0]), axis=1)
    assert np.all(np.abs(r - 40.0) < 2.5)
    gaps = np.linalg.norm(np.diff(np.vstack([poly, poly[:1]]), axis=0), axis=1)
    assert gaps.max() / max(gaps.min(), 1e-6) < 1.6     # equal arc-length resampling


def test_empty_and_degenerate_masks():
    assert mask_to_polygon(np.zeros((10, 10), dtype=bool)) is None
    assert mask_to_polygon(np.zeros((0, 0), dtype=bool)) is None
    one = np.zeros((10, 10), dtype=bool)
    one[4, 5] = True
    poly = mask_to_polygon(one)
    assert poly is not None and len(poly) == CONTOUR_POINTS and all(p == [5, 4] for p in poly)


def test_largest_blob_wins():
    m = _rect_mask(x0=10, y0=10, x1=20, y1=20) | _rect_mask(x0=150, y0=100, x1=250, y1=200)
    xs = [p[0] for p in mask_to_polygon(m)]
    assert min(xs) >= 150


def test_summary_sorts_caps_and_is_json_ready():
    obs = [
        SemanticMaskObs('tool', 'tool', 0.5, _rect_mask(x0=10, y0=10, x1=40, y1=40), [10, 10, 40, 40], 'tripod'),
        SemanticMaskObs('checkerboard', 'calibration checkerboard', 0.9, _rect_mask(), [100, 60, 180, 120], 'tripod'),
        SemanticMaskObs('box', 'box', 0.7, np.zeros((240, 320), dtype=bool), [0, 0, 0, 0], 'tripod'),
    ]
    rows = summarize_semantic_masks({'tripod': obs, 'third': []}, max_per_view=2)
    assert [r['class_name'] for r in rows] == ['checkerboard', 'tool']   # empty mask skipped, sorted by conf
    assert rows[0]['image_wh'] == [320, 240] and rows[0]['camera_role'] == 'tripod'
    assert len(rows[0]['contour']) == CONTOUR_POINTS
    capped = summarize_semantic_masks({'tripod': obs}, max_per_view=1)
    assert len(capped) == 1
    assert len(json.dumps(rows)) < 1200                                   # lightweight on the wire
    assert summarize_semantic_masks(None) == [] and summarize_semantic_masks({}) == []


def _down_view(role, w=320, h=240):
    fx = fy = 300.0
    K = np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]], dtype=np.float64)
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])                                 # camera 0.5 m above, looking down
    T[:3, 3] = [0.0, 0.0, 0.5]
    rays = np.zeros((h, w, 3), dtype=np.float32)
    cam = SimpleNamespace(rays_f32=rays, depth_scale_m=0.001, K_f64=K, D_f64=np.zeros(5), width=w, height=h)
    return SimpleNamespace(role=role, cam=cam, rgb_img=np.full((h, w, 3), 120, np.uint8),
                           depth_raw=np.zeros((h, w), np.uint16), T_table_cam=T)


def test_detector_payload_carries_semantic_masks():
    board = _rect_mask(x0=60, y0=40, x1=260, y1=200)

    def _pred(role, _rgb, _prompts):
        return [{'prompt': 'calibration checkerboard', 'confidence': 0.91, 'mask': board}] if role == 'tripod' else []

    eng = YOLOESemanticEngine(predictor_fn=_pred, min_conf=0.35, min_period_s=0.0)
    det = GPUObjectDetector(use_gpu=False, semantic_engine=eng)
    res = det.detect_from_points_and_views(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8),
                                           views={'tripod': _down_view('tripod')})
    rows = res['semantic_masks']
    assert len(rows) == 1
    assert rows[0]['class_name'] == 'checkerboard' and rows[0]['camera_role'] == 'tripod'
    assert len(rows[0]['contour']) == CONTOUR_POINTS
    json.dumps(res)                                                         # still serialisable for the String topic


def test_detector_without_semantics_has_empty_masks():
    det = GPUObjectDetector(use_gpu=False)
    res = det.detect_from_points_and_views(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), views=None)
    assert res['semantic_masks'] == []
