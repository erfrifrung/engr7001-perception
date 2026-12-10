import numpy as np
import pytest

from wp3_live.gpu_env_stitcher import (
    MultiViewEnvironmentStitcher, _readback_cloud_tensors, decode_wp3c_binary, encode_wp3c_binary,
)
from wp3_live.layered_cloud import LayeredCloud, depth_frame_matches, select_cloud_pairs


def test_pairs_hold_full_view_window_and_drop_stale_or_future_frames():
    def pair(depth, rgb=None):
        return {'h_dep': depth, 'h_rgb': depth if rgb is None else rgb, 'pair_skew_ms': 0.0}

    anchor, selected = select_cloud_pairs(
        {'tripod': [pair(900)], 'wrist': [pair(915), pair(905)],
         'third': [pair(877)], 'future': [pair(908, 931)], 'stale': [pair(840)]},
        930, max_age_ns=70, view_skew_ns=25,
    )
    assert anchor == 900
    assert {role: value['h_dep'] for role, value in selected.items()} == {'tripod': 900, 'wrist': 905}

    anchor, selected = select_cloud_pairs(
        {'tripod': [pair(860)], 'wrist': [pair(909)]}, 930, max_age_ns=80, view_skew_ns=25,
    )
    assert anchor == 909
    assert set(selected) == {'wrist'}
    assert select_cloud_pairs({'tripod': [pair(900, 999)]}, 930, max_age_ns=70, view_skew_ns=25) == (0, {})


def test_pair_selection_uses_second_nearest_frame_to_retain_tripod_and_both_other_views():
    def pair(stamp):
        return {'h_dep': stamp, 'h_rgb': stamp, 'pair_skew_ms': 0.0}

    anchor, selected = select_cloud_pairs(
        {'tripod': [pair(900)], 'wrist': [pair(894), pair(910)], 'third': [pair(921)]},
        930, max_age_ns=70, view_skew_ns=25,
    )
    assert anchor == 900
    assert {role: value['h_dep'] for role, value in selected.items()} == {
        'tripod': 900, 'wrist': 910, 'third': 921,
    }


def test_aligned_depth_can_retain_the_same_cameras_depth_header():
    color = 'tripod_color_optical_frame'
    assert depth_frame_matches(color, color)
    assert depth_frame_matches(color, 'tripod_depth_optical_frame')
    assert not depth_frame_matches(color, 'wrist_depth_optical_frame')
    assert not depth_frame_matches(color, 'tripod_link')


def _top_view(block_present=True):
    y, x = np.indices((90, 100), dtype=np.float32)
    rays = np.stack(((x - 50) / 90, (y - 45) / 90, np.ones_like(x)), axis=-1)
    depth = np.full(x.shape, 600, dtype=np.uint16)
    if block_present:
        depth[36:54, 43:57] = 460
    transform = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    transform[2, 3] = 0.6
    return {'rays_f32': rays, 'depth_raw': depth, 'rgb_img': np.full((*depth.shape, 3), 180, dtype=np.uint8),
            'T_table_cam': transform}


def test_removed_block_leaves_no_live_ghost_and_background_expires_or_resets(monkeypatch):
    monkeypatch.delenv('WP3_STITCH_STRIDE', raising=False)
    mapper = LayeredCloud(
        MultiViewEnvironmentStitcher(use_gpu=False, stride=1, max_points=120_000, roi_max=(.18, .18, .55)),
        background_period_ns=100, background_ttl_ns=300, workspace_points=450, background_points=200,
    )

    def render(stamp, have_block=True, epoch='a', refresh=True):
        return mapper.stitch({'tripod': _top_view(have_block)}, stamp, epoch, refresh_background=refresh,
                             frame_id='jenga_table')

    original = render(100)
    assert np.max(original.pts_xyz[:, 2]) > 0.10
    assert original.workspace_count == mapper.live_count == 450
    assert mapper.background_count == 200
    removed = render(110, have_block=False)
    assert np.max(removed.pts_xyz[:, 2]) < 0.01
    np.testing.assert_array_equal(removed.pts_xyz[removed.workspace_count:], original.pts_xyz[original.workspace_count:])
    wire = decode_wp3c_binary(encode_wp3c_binary(removed, seq=9, stamp_ns=110, calib_epoch=7))
    assert wire['seq'] == 9
    assert len(wire['pts_xyz']) == len(removed.pts_xyz)
    expired = render(401, refresh=False)
    assert mapper.background_stamp_ns is None and len(expired.pts_xyz) == expired.workspace_count
    render(410)
    assert mapper.background_count
    reset = render(411, epoch='b', refresh=False)
    assert len(reset.pts_xyz) == reset.workspace_count and mapper.background_stamp_ns is None


def test_workspace_voxels_preserve_incompatible_surface_normals():
    mapper = MultiViewEnvironmentStitcher(use_gpu=False)
    points = np.array([[0, 0, .1000], [0, 0, .1001]], dtype=np.float32)
    normals = np.array([[0, 0, 1], [1, 0, 0]], dtype=np.float32)
    rgb = np.repeat(np.array([[200, 120, 130]], dtype=np.uint8), 2, axis=0)
    weights = np.ones(2, dtype=np.float32)
    assert len(mapper._voxel_fuse_tier(points, rgb, normals, weights, .01)[0]) == 1
    separated = mapper._voxel_fuse_tier(points, rgb, normals, weights, .01, split_normals=True)
    assert len(separated[0]) == 2
    assert {tuple(normal) for normal in separated[2]} == {(0., 0., 1.), (1., 0., 0.)}


def test_preclipped_workspace_matches_full_stitch_with_independent_budgets(monkeypatch):
    monkeypatch.delenv('WP3_STITCH_STRIDE', raising=False)
    stitcher = MultiViewEnvironmentStitcher(use_gpu=False, stride=2, max_points=120_000)
    views = {'tripod': _top_view()}
    full = stitcher.stitch(views, workspace_point_limit=100, background_point_limit=40, split_normals=True)
    workspace = stitcher.stitch(views, include_background=False, workspace_point_limit=100, split_normals=True)
    assert full.workspace_count == workspace.workspace_count == 100
    assert len(full.pts_xyz) == 140
    assert len(workspace.pts_xyz) == 100
    for name in ('pts_xyz', 'normals', 'rgb_u8', 'conf_f32'):
        np.testing.assert_array_equal(getattr(full, name)[:100], getattr(workspace, name))


def test_torch_preclip_projection_retains_previous_workspace_points(monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.delenv('WP3_STITCH_STRIDE', raising=False)
    stitcher = MultiViewEnvironmentStitcher(use_gpu=False, stride=2)
    stitcher._torch, stitcher._device = torch, torch.device('cpu')
    for name in ('bounds_min', 'bounds_max', 'roi_min', 'roi_max'):
        setattr(stitcher, f'_{name}_t', torch.as_tensor(getattr(stitcher, name)))
    image = _top_view()
    full = stitcher._extract_view_torch('tripod', image)
    live = stitcher._extract_view_torch('tripod', image, workspace_only=True)
    in_roi = torch.all((full[0] >= stitcher._roi_min_t) & (full[0] <= stitcher._roi_max_t), dim=1)
    assert 0 < len(live[0]) < len(full[0])
    for original, clipped in zip(full, live):
        torch.testing.assert_close(original[in_roi], clipped, rtol=0, atol=0)


@pytest.mark.parametrize('count', [0, 5])
def test_batched_tensor_readback_keeps_types_shapes_and_values(count):
    torch = pytest.importorskip('torch')
    values = (torch.zeros((count, 3)), torch.ones((count, 3), dtype=torch.uint8),
              torch.arange(count * 3, dtype=torch.float32).reshape(count, 3), torch.arange(count, dtype=torch.float32))
    for original, actual in zip(values, _readback_cloud_tensors(torch, values)):
        assert actual.dtype == original.numpy().dtype
        assert actual.flags.aligned
        np.testing.assert_array_equal(actual, original.numpy())
