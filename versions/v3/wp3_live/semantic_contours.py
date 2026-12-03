"""Lightweight 2D outlines of YOLOE instance masks for display (digital-twin GUI camera tiles).

Each `SemanticMaskObs` carries a full-resolution boolean mask, which is far too heavy to publish at 5-15 Hz.
`summarize_semantic_masks` reduces every mask to a fixed 16-vertex polygon (largest outer contour, resampled at
equal arc length) in that camera's native pixel coordinates, plus the image size so a consumer can rescale.

Display-only: nothing here feeds geometry, collision boxes or motion. Pure NumPy + OpenCV (no ROS, no torch).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import cv2
import numpy as np

CONTOUR_POINTS = 16
MAX_MASKS_PER_VIEW = 12


def mask_to_polygon(mask: np.ndarray, n_points: int = CONTOUR_POINTS) -> list[list[int]] | None:
    """Largest outer contour of a boolean (H, W) mask, resampled to `n_points` vertices at equal arc length.

    Returns [[x, y], ...] in pixel coordinates (clockwise as OpenCV traces it), or None for an empty mask.
    """
    m = np.asarray(mask)
    if m.ndim != 2 or m.size == 0:
        return None
    m8 = (m > 0).astype(np.uint8)
    if not m8.any():
        return None
    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=lambda k: (cv2.contourArea(k), len(k))).reshape(-1, 2).astype(np.float64)
    n = max(3, int(n_points))
    if len(c) == 1:
        return [[int(c[0, 0]), int(c[0, 1])]] * n
    closed = np.vstack([c, c[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 0.0:
        return [[int(c[0, 0]), int(c[0, 1])]] * n
    targets = np.arange(n, dtype=np.float64) * (total / n)
    xs = np.interp(targets, cum, closed[:, 0])
    ys = np.interp(targets, cum, closed[:, 1])
    return [[int(round(x)), int(round(y))] for x, y in zip(xs, ys)]


def _field(obs: Any, name: str, default: Any = None) -> Any:
    if isinstance(obs, Mapping):
        return obs.get(name, default)
    return getattr(obs, name, default)


def summarize_semantic_masks(
    sem_by_role: Mapping[str, Sequence[Any]] | None,
    *,
    n_points: int = CONTOUR_POINTS,
    max_per_view: int = MAX_MASKS_PER_VIEW,
) -> list[dict[str, Any]]:
    """JSON-ready outline rows for every semantic mask, highest confidence first, capped per camera view."""
    rows: list[dict[str, Any]] = []
    for role, obs_list in (sem_by_role or {}).items():
        ranked = sorted(obs_list or (), key=lambda o: -float(_field(o, 'confidence', 0.0) or 0.0))
        kept = 0
        for obs in ranked:
            if kept >= max_per_view:
                break
            mask = _field(obs, 'mask_hw')
            if mask is None:
                continue
            mask = np.asarray(mask)
            poly = mask_to_polygon(mask, n_points)
            if poly is None:
                continue
            h, w = int(mask.shape[0]), int(mask.shape[1])
            rows.append({
                'camera_role': str(_field(obs, 'camera_role', role) or role),
                'class_name': str(_field(obs, 'canonical_class', 'unknown_obstacle')),
                'raw_prompt': str(_field(obs, 'raw_prompt', '')),
                'confidence': round(float(_field(obs, 'confidence', 0.0) or 0.0), 3),
                'bbox_xyxy': [int(v) for v in (_field(obs, 'bbox_xyxy') or [0, 0, 0, 0])],
                'image_wh': [w, h],
                'contour': poly,
            })
            kept += 1
    return rows
