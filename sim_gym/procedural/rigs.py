"""Camera rigs for the procedural scene gym.

Two rigs, both in the `jenga_table` frame that WP3 works in:

* ``calib_4dec`` (default): camera extrinsics from the 4 Dec 2026 board calibration
  (``data/calib_4dec_board_tf_STALE.json``). Source: engr7001-digital-twin branch
  ``claude/project-thread-rbpp9b`` @ e46ad91,
  ``recovery/lab_pc_11dec/drive_only/calibration_4dec_STALE/wp3_board_20261204_130001/current_board_tf.json``.
  Label: MEASURED on 4 Dec, STALE (the tripod moved 19 mm and the third camera 9 mm on 10 Dec).
* ``p2_1dec``: the look-at poses hard-coded in ``study/sensor_model_p2.make_lab_calibrated_cameras``
  (1 Dec board extrinsics, rounded). Kept so results can be compared with the P2/P3 study runs.

Intrinsics for both come from ``make_lab_calibrated_cameras``: recorded 2 Dec CameraInfo fx/fy at 1280x720,
scaled to the chosen resolution. Principal point = image centre and zero distortion are ASSUMED there.
The IR focal length (MinZ, noise) is RGB fx x 0.7235 (ESTIMATED, see study/P2_AUDIT.md).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ._paths import ensure_paths

ensure_paths()
from sensor_model_p2 import make_lab_calibrated_cameras  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
CALIB_4DEC_PATH = DATA_DIR / "calib_4dec_board_tf_STALE.json"

# ROS camera_link (x fwd, y left, z up) -> optical frame (x right, y down, z fwd).
# Same constant as study/build_sheet_chain.R_LINK_OPTICAL.
R_LINK_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

RIGS = ("calib_4dec", "p2_1dec")
RESOLUTIONS = {"424x240": (424, 240), "640x480": (640, 480), "848x480": (848, 480), "1280x720": (1280, 720)}


def load_board_tf(path: str | Path = CALIB_4DEC_PATH) -> dict[str, np.ndarray]:
    """Board-calibration camera_link poses -> optical-frame T_table_cam per role (copy of build_sheet_chain logic)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("parent") != "jenga_table":
        raise RuntimeError(f"{path}: parent frame is {raw.get('parent')!r}, expected 'jenga_table'")
    out = {}
    for role in ("wrist", "tripod", "third"):
        T_link = np.asarray(raw["transforms"][f"{role}_link"], dtype=np.float64)
        T_opt = T_link.copy()
        T_opt[:3, :3] = T_link[:3, :3] @ R_LINK_OPTICAL
        out[role] = T_opt
    return out


def build_rig(rig: str, res: str, wrist_z_m: float | None = None) -> dict[str, tuple[Any, Any, np.ndarray]]:
    """Return {role: (CameraModel, RecordedCameraIntrinsics, T_table_cam_true)}.

    wrist_z_m moves only the wrist camera height (the calibration pose with z changed), as build_sheet_chain does.
    """
    if rig not in RIGS:
        raise ValueError(f"unknown rig {rig!r}; choose from {RIGS}")
    wh = RESOLUTIONS[res]
    base_z = 0.481 if wrist_z_m is None else float(wrist_z_m)
    cams = make_lab_calibrated_cameras(wrist_height_m=base_z, wrist_res=wh, side_res=wh, include_third=True)
    if rig == "p2_1dec":
        return cams
    board = load_board_tf()
    out = {}
    for role, (cm, intr, _T) in cams.items():
        T = board[role].copy()
        if role == "wrist" and wrist_z_m is not None:
            T[2, 3] = float(wrist_z_m)
        out[role] = (cm, intr, T)
    return out
