"""4 Dec 2026 (twin lab): the stitched cloud's point budget goes to the workspace ROI first."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_point_budget_prefers_the_workspace(monkeypatch):
    monkeypatch.setenv("WP3_STITCH_MAX_POINTS", "5000")
    from wp3_live.gpu_env_stitcher import MultiViewEnvironmentStitcher
    st = MultiViewEnvironmentStitcher(use_gpu=False, stride=1)
    assert st.max_points == 5000
    rng = np.random.default_rng(1)
    roi = np.column_stack((rng.uniform(-0.15, 0.15, 4000), rng.uniform(-0.15, 0.15, 4000), np.full(4000, 0.01)))
    env = np.column_stack((rng.uniform(0.3, 0.9, 20000), rng.uniform(-0.5, 0.5, 20000), np.full(20000, 0.01)))
    pts = np.vstack([roi, env]).astype(np.float32)
    n = len(pts)

    class V:                                    # bypass camera extraction: feed points straight in
        pass
    st._extract_view = lambda v, workspace_only=False: (pts, np.zeros((n, 3), np.float32), np.tile([0, 0, 1.0], (n, 1)).astype(np.float32),
                                  np.ones(n, np.float32))
    st.voxel_roi_m = st.voxel_env_m = 1e-4      # keep points distinct
    out = st.stitch({"tripod": V()})
    p = out.pts_xyz
    in_roi = np.all((p >= st.roi_min) & (p <= st.roi_max), axis=1)
    assert 4990 <= len(p) <= 5000
    assert in_roi.sum() >= 3995, in_roi.sum()            # every workspace point kept (bar voxel merges)
    assert 990 <= (~in_roi).sum() <= 1005                  # the environment fills the rest
