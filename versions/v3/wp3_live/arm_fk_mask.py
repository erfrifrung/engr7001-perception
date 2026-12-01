"""Real-time 6-DOF robot-arm capsule self-masking for multi-view RGB-D stitching (zero actuation imports)."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# 6-DOF manipulator DH-equivalent link offsets: (x, y, z, roll_rad)
_ARM_KIN = (
    (0.0, 0.0, 0.267, 0.0),
    (0.0, 0.0, 0.0, -math.pi / 2.0),
    (0.0535, -0.2845, 0.0, 0.0),
    (0.0775, 0.3425, 0.0, -math.pi / 2.0),
    (0.0, 0.0, 0.0, math.pi / 2.0),
    (0.076, 0.097, 0.0, -math.pi / 2.0),
)


def _rotx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rotz4(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def compute_arm_capsules(
    q6: Sequence[float] | None,
    *,
    T_target_world: np.ndarray | None = None,
    drive_joint: float = 0.0,
    pad_m: float = 0.014,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Return list of (p0, p1, radius_m) capsules in target frame covering arm links, F/T collar, wrist cam, and gripper."""
    if q6 is None or len(q6) < 6:
        return []
    m = np.eye(4, dtype=np.float64)
    pts_w = [np.zeros(3, dtype=np.float64)]
    for (x, y, z, roll), qi in zip(_ARM_KIN, q6[:6]):
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] = _rotx(roll)
        t[:3, 3] = (x, y, z)
        m = m @ t @ _rotz4(float(qi))
        pts_w.append(m[:3, 3].copy())

    R_f = m[:3, :3]
    p_f = m[:3, 3]
    # Wrist stack: F/T sensor cylinder (0..0.066 m), wrist camera offset (+0.068 m on +X_eef), gripper + fingers (0.066..0.242 m)
    z_ax = R_f[:, 2]
    x_ax = R_f[:, 0]
    y_ax = R_f[:, 1]
    grip_r = 0.064 - 0.015 * max(0.0, min(1.0, float(drive_joint) / 0.85))
    cam_a = p_f + 0.068 * x_ax + 0.060 * z_ax - 0.045 * y_ax
    cam_b = p_f + 0.068 * x_ax + 0.060 * z_ax + 0.045 * y_ax

    caps_w = [
        (np.array([0.0, 0.0, 0.0]), pts_w[1], 0.072 + pad_m),          # base + shoulder
        (pts_w[1], pts_w[3], 0.068 + pad_m),                           # upper arm
        (pts_w[3], pts_w[4], 0.058 + pad_m),                           # elbow-forearm
        (pts_w[4], p_f, 0.054 + pad_m),                                # wrist roll
        (p_f, p_f + 0.066 * z_ax, 0.046 + pad_m),                      # F/T cylinder
        (p_f + 0.066 * z_ax, p_f + 0.240 * z_ax, grip_r + pad_m),      # gripper housing + fingers
        (cam_a, cam_b, 0.032 + pad_m),                                 # wrist D435i + bracket
    ]

    if T_target_world is None:
        return [(a.astype(np.float32), b.astype(np.float32), float(r)) for a, b, r in caps_w]

    T = np.asarray(T_target_world, dtype=np.float64).reshape(4, 4)
    R_t, t_t = T[:3, :3], T[:3, 3]
    return [
        ((R_t @ a + t_t).astype(np.float32), (R_t @ b + t_t).astype(np.float32), float(r))
        for a, b, r in caps_w
    ]


def filter_points_outside_capsules_np(
    pts_xyz: np.ndarray,
    capsules: list[tuple[np.ndarray, np.ndarray, float]],
) -> np.ndarray:
    """Return boolean mask True for points strictly outside all manipulator capsules."""
    if len(pts_xyz) == 0 or not capsules:
        return np.ones(len(pts_xyz), dtype=bool)
    keep = np.ones(len(pts_xyz), dtype=bool)
    for a, b, r in capsules:
        ab = b - a
        ab_len2 = float(np.dot(ab, ab))
        if ab_len2 < 1e-12:
            d2 = np.sum((pts_xyz - a[None, :]) ** 2, axis=1)
        else:
            ap = pts_xyz - a[None, :]
            t = np.clip((ap @ ab) / ab_len2, 0.0, 1.0)
            proj = a[None, :] + t[:, None] * ab[None, :]
            d2 = np.sum((pts_xyz - proj) ** 2, axis=1)
        keep &= d2 > (r * r)
    return keep


def filter_points_outside_capsules_torch(pts_xyz_t, capsules: list[tuple[np.ndarray, np.ndarray, float]]):
    """ROCm/CPU PyTorch tensor capsule self-masking (zero CUDA-only calls)."""
    import torch

    n = pts_xyz_t.shape[0]
    if n == 0 or not capsules:
        return torch.ones(n, dtype=torch.bool, device=pts_xyz_t.device)
    keep = torch.ones(n, dtype=torch.bool, device=pts_xyz_t.device)
    for a, b, r in capsules:
        at = torch.as_tensor(a, dtype=pts_xyz_t.dtype, device=pts_xyz_t.device)
        bt = torch.as_tensor(b, dtype=pts_xyz_t.dtype, device=pts_xyz_t.device)
        ab = bt - at
        ab_len2 = float(torch.dot(ab, ab).item())
        if ab_len2 < 1e-12:
            d2 = ((pts_xyz_t - at[None, :]) ** 2).sum(dim=1)
        else:
            ap = pts_xyz_t - at[None, :]
            t = torch.clamp((ap @ ab) / ab_len2, 0.0, 1.0)
            proj = at[None, :] + t[:, None] * ab[None, :]
            d2 = ((pts_xyz_t - proj) ** 2).sum(dim=1)
        keep &= d2 > (r * r)
    return keep
