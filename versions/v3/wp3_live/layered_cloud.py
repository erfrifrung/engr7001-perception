"""Fresh RGB-D frame selection and a two-rate display cloud, independent of pose tracking."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np

from .gpu_env_stitcher import MultiViewEnvironmentStitcher, StitchedEnvironment, WP3C_MAX_POINTS


def depth_frame_matches(color_frame: str, depth_frame: str) -> bool:
    """Accept the same camera's header on its aligned-to-color depth topic."""
    suffix = '_color_optical_frame'
    return (not depth_frame or depth_frame == color_frame or (
        color_frame.endswith(suffix) and depth_frame == color_frame[:-len(suffix)] + '_depth_optical_frame'
    ))


def select_cloud_pairs(
    candidates: Mapping[str, Sequence[dict[str, Any]]],
    now_ns: int,
    *,
    max_age_ns: int,
    view_skew_ns: int,
    preferred_anchor: str = 'tripod',
) -> tuple[int, dict[str, dict[str, Any]]]:
    """Pick the best-covered coherent set around the preferred camera."""
    earliest = max(1, now_ns - max_age_ns)
    pairs_by_role = {
        role: [pair for pair in pairs if earliest <= min(pair['h_rgb'], pair['h_dep'])
               and max(pair['h_rgb'], pair['h_dep']) <= now_ns]
        for role, pairs in candidates.items()
    }
    newest = max((pair['h_dep'] for pairs in pairs_by_role.values() for pair in pairs), default=0)
    if newest == 0:
        return 0, {}
    preferred = max((pair['h_dep'] for pair in pairs_by_role.get(preferred_anchor, ())), default=0)
    anchor_ns = preferred if preferred and newest - preferred <= view_skew_ns else newest
    def closest(pairs):
        return min(pairs, key=lambda pair: (abs(pair['h_dep'] - anchor_ns), -pair['h_dep'], pair['pair_skew_ms']),
                   default=None)

    nearby = {role: [pair for pair in pairs if abs(pair['h_dep'] - anchor_ns) <= view_skew_ns]
              for role, pairs in pairs_by_role.items()}
    greedy = {role: closest(pairs) for role, pairs in nearby.items() if pairs}
    stamps = [pair['h_dep'] for pair in greedy.values()]
    if max(stamps) - min(stamps) <= view_skew_ns:
        return anchor_ns, greedy

    # A slightly less close frame can retain a view without widening the span.
    starts = {pair['h_dep'] for pairs in nearby.values() for pair in pairs if pair['h_dep'] <= anchor_ns}
    best = {}
    best_score = None
    for start in sorted(starts):
        selected = {role: match for role, pairs in nearby.items()
                    if (match := closest(pair for pair in pairs if start <= pair['h_dep'] <= start + view_skew_ns))}
        stamps = [pair['h_dep'] for pair in selected.values()]
        score = (len(selected), -sum(abs(stamp - anchor_ns) for stamp in stamps), sum(stamps))
        if best_score is None or score > best_score:
            best, best_score = selected, score
    return anchor_ns, best


def _point_arrays(environment: StitchedEnvironment) -> tuple[np.ndarray, ...]:
    return environment.pts_xyz, environment.rgb_u8, environment.normals, environment.conf_f32


class LayeredCloud:
    """Replace the workspace on every exposure and cache a coarser background.

    The workspace never contains points from prior epochs. The background is a
    bounded-age snapshot outside the workspace, refreshed with fixed-view support.
    """

    def __init__(
        self,
        stitcher: MultiViewEnvironmentStitcher,
        *,
        background_period_ns: int,
        background_ttl_ns: int,
        workspace_points: int,
        background_points: int,
    ) -> None:
        if not 0 < background_period_ns < background_ttl_ns:
            raise ValueError('background TTL must exceed the positive refresh period')
        if workspace_points < 1 or background_points < 1 or workspace_points + background_points > WP3C_MAX_POINTS:
            raise ValueError('point budgets must be positive and fit in one WP3C packet')
        self.stitcher = stitcher
        self.background_period_ns = background_period_ns
        self.background_ttl_ns = background_ttl_ns
        self.workspace_points = workspace_points
        self.background_points = background_points
        self.reset()

    def reset(self) -> None:
        self._epoch: str | None = None
        self._background: tuple[np.ndarray, ...] | None = None
        self.background_stamp_ns: int | None = None
        self.background_refreshed = False
        self.live_count = 0
        self.background_count = 0

    def stitch(
        self,
        views: Mapping[str, Any],
        stamp_ns: int,
        epoch: str,
        *,
        refresh_background: bool,
        frame_id: str,
        world_transform: np.ndarray | None = None,
        joints: Sequence[float] | None = None,
        drive_joint: float = 0.0,
    ) -> StitchedEnvironment:
        if self._epoch != epoch or (
            self.background_stamp_ns is not None and stamp_ns < self.background_stamp_ns
        ):
            self.reset()
            self._epoch = epoch
        if self.background_stamp_ns is not None and stamp_ns - self.background_stamp_ns > self.background_ttl_ns:
            self._background = None
            self.background_stamp_ns = None
        refresh = refresh_background and (
            self.background_stamp_ns is None or stamp_ns - self.background_stamp_ns >= self.background_period_ns
        )
        environment = self.stitcher.stitch(
            views, q6=joints, drive_joint=drive_joint, T_frame_world=world_transform, frame_id=frame_id,
            include_background=refresh, split_normals=True, batch_readback=True,
            workspace_point_limit=self.workspace_points, background_point_limit=self.background_points,
        )
        self.background_refreshed = refresh
        arrays = _point_arrays(environment)
        if refresh:
            split = environment.workspace_count
            self._background = tuple(array[split:] for array in arrays)
            self.background_stamp_ns = stamp_ns
            arrays = tuple(array[:split] for array in arrays)
        self.live_count = len(arrays[0])
        self.background_count = 0 if self._background is None else len(self._background[0])
        if self.background_count:
            arrays = tuple(np.concatenate((live, static)) for live, static in zip(arrays, self._background))
        return replace(environment, pts_xyz=arrays[0], rgb_u8=arrays[1], normals=arrays[2], conf_f32=arrays[3],
                       workspace_count=self.live_count)
