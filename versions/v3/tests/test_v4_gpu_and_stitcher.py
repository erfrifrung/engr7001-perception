"""Offline tests for WP3 V4 GPU/CPU perception modules & checkerboard thickness compensation."""
from __future__ import annotations

import math
from types import SimpleNamespace

import cv2
import numpy as np

from scripts.register_board import fit_board_camera_single_frame
from wp3_live.arm_fk_mask import (
    compute_arm_capsules,
    filter_points_outside_capsules_np,
    filter_points_outside_capsules_torch,
)
from wp3_live.gpu_boundary_generator import GPUBoundaryGenerator
from wp3_live.gpu_env_stitcher import (
    MultiViewEnvironmentStitcher,
    WP3C_HEADER_BYTES,
    WP3C_V2_HEADER_BYTES,
    decode_wp3c_binary,
    encode_wp3c_binary,
)
from wp3_live.gpu_object_detector import GEOMETRY_CLASSES, GPUObjectDetector, load_model_manifest
from wp3_live.rocm_venv_bridge import maybe_attach_rocm_site_packages, probe_gpu_environment

HOME_Q = [-0.0086, -0.9809, -0.9284, 0.0141, 1.9111, -0.0140]


def _make_synthetic_view(role: str, cam_pos_tbl: np.ndarray, look_at: np.ndarray,
                         block_center=(0.0, 0.0), block_size=(0.075, 0.025, 0.015),
                         arm_blob_tbl=None, w: int = 320, h: int = 240):
    fx = fy = 310.0
    cx, cy = w * 0.5, h * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)

    z_c = (look_at - cam_pos_tbl)
    z_c = z_c / np.linalg.norm(z_c)
    up_hint = np.array([0.0, 1.0, 0.0]) if abs(z_c[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    x_c = np.cross(z_c, up_hint)
    x_c = x_c / np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)
    R_tc = np.column_stack((x_c, y_c, z_c))
    T_tc = np.eye(4, dtype=np.float64)
    T_tc[:3, :3] = R_tc
    T_tc[:3, 3] = cam_pos_tbl
    T_ct = np.linalg.inv(T_tc)

    # Sample synthetic tabletop + block surface points on a dense table grid and project to image
    xs = np.linspace(-0.20, 0.20, 140)
    ys = np.linspace(-0.20, 0.20, 140)
    gx, gy = np.meshgrid(xs, ys)
    gz = np.zeros_like(gx)
    rgb = np.full((gx.size, 3), 210, dtype=np.uint8)

    bx, by = block_center
    hx, hy, hz = block_size[0] * 0.5, block_size[1] * 0.5, block_size[2]
    in_blk = (np.abs(gx - bx) <= hx) & (np.abs(gy - by) <= hy)
    gz[in_blk] = hz
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    rgb[in_blk.ravel()] = np.array([185, 130, 82], dtype=np.uint8)  # warm wood

    if arm_blob_tbl is not None:
        pts = np.vstack((pts, arm_blob_tbl))
        blob_rgb = np.tile(np.array([[240, 240, 240]], dtype=np.uint8), (len(arm_blob_tbl), 1))
        rgb = np.vstack((rgb, blob_rgb))

    p_cam = (pts @ T_ct[:3, :3].T) + T_ct[:3, 3]
    valid_z = p_cam[:, 2] > 0.15
    p_cam = p_cam[valid_z]
    rgb = rgb[valid_z]
    u = np.rint(fx * (p_cam[:, 0] / p_cam[:, 2]) + cx).astype(np.int32)
    v = np.rint(fy * (p_cam[:, 1] / p_cam[:, 2]) + cy).astype(np.int32)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, d_m, col = u[inside], v[inside], p_cam[inside, 2], rgb[inside]

    depth_u16 = np.zeros((h, w), dtype=np.uint16)
    rgb_img = np.zeros((h, w, 3), dtype=np.uint8)
    order = np.argsort(-d_m)
    for idx in order:
        uu, vv = int(u[idx]), int(v[idx])
        depth_u16[vv, uu] = int(round(d_m[idx] * 1000.0))
        rgb_img[vv, uu] = col[idx]

    # Fill tiny projection holes via 3x3 dilation so neighbor finite-difference normals succeed
    k3 = np.ones((3, 3), dtype=np.uint8)
    for _ in range(2):
        zero_m = depth_u16 == 0
        dil = cv2.dilate(depth_u16, k3)
        depth_u16[zero_m] = dil[zero_m]
        for ch in range(3):
            cdil = cv2.dilate(rgb_img[:, :, ch], k3)
            rgb_img[:, :, ch][zero_m] = cdil[zero_m]

    uu_grid, vv_grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    rays = np.stack(((uu_grid - cx) / fx, (vv_grid - cy) / fy, np.ones_like(uu_grid)), axis=-1).astype(np.float32)

    cam = SimpleNamespace(rays_f32=rays, depth_scale_m=0.001, K_f64=K, D_f64=D, width=w, height=h)
    return SimpleNamespace(role=role, cam=cam, rgb_img=rgb_img, depth_raw=depth_u16, T_table_cam=T_tc)


def test_arm_fk_mask_separates_robot_from_table_blocks():
    T_table_world = np.eye(4, dtype=np.float64)
    T_table_world[:3, 3] = np.array([-0.30, 0.0, 0.008])
    caps = compute_arm_capsules(HOME_Q, T_target_world=T_table_world, drive_joint=0.0, pad_m=0.015)
    assert len(caps) == 7

    # Midpoint of gripper/FT capsule should be masked out; a cube at table center should be kept
    c_mid = 0.5 * (caps[4][0] + caps[4][1])
    pts = np.vstack([
        c_mid[None, :],
        c_mid[None, :] + np.array([[0.005, -0.004, 0.002]], dtype=np.float32),
        np.array([[0.0, 0.0, 0.020], [0.05, -0.04, 0.015]], dtype=np.float32),
    ])
    keep_np = filter_points_outside_capsules_np(pts, caps)
    assert keep_np.tolist() == [False, False, True, True]
    try:
        import torch
        keep_t = filter_points_outside_capsules_torch(torch.from_numpy(pts), caps).cpu().numpy()
        assert keep_t.tolist() == [False, False, True, True]
    except ImportError:
        pass


def test_multiview_stitcher_splats_mesh_and_wp3c_roundtrip():
    T_table_world = np.eye(4, dtype=np.float64)
    T_table_world[:3, 3] = np.array([-0.30, 0.0, 0.008])
    caps = compute_arm_capsules(HOME_Q, T_target_world=T_table_world, drive_joint=0.0)
    # Create a continuous planar patch inside gripper capsule caps[5] so depth finite-difference normals remain valid
    c5 = 0.5 * (caps[5][0] + caps[5][1])
    gx_a, gy_a = np.meshgrid(np.linspace(-0.025, 0.025, 16), np.linspace(-0.025, 0.025, 16))
    arm_blob = np.column_stack((gx_a.ravel() + c5[0], gy_a.ravel() + c5[1], np.full(gx_a.size, c5[2])))

    v_wrist = _make_synthetic_view('wrist', np.array([0.02, 0.02, 0.45]), np.array([0.0, 0.0, 0.0]))
    v_tripod = _make_synthetic_view('tripod', np.array([0.32, 0.25, 0.35]), np.array([0.0, 0.0, 0.0]))
    # The third camera must actually SEE the gripper capsule (at home it is ~0.41 m up): aim between table and gripper
    v_third = _make_synthetic_view('third', np.array([0.0, -0.45, 0.28]), 0.7 * c5, arm_blob_tbl=arm_blob)
    views = {'wrist': v_wrist, 'tripod': v_tripod, 'third': v_third}

    stitcher = MultiViewEnvironmentStitcher(use_gpu=True, stride=2, voxel_roi_m=0.004, voxel_env_m=0.008)
    env = stitcher.stitch(views, q6=HOME_Q, drive_joint=0.0, T_frame_world=T_table_world, frame_id='jenga_table', mode='splats')
    assert len(env.pts_xyz) > 200
    assert env.masked_robot_points > 0
    assert set(env.per_view_counts.keys()) == {'wrist', 'tripod', 'third'}

    pkt = encode_wp3c_binary(env, seq=41, stamp_ns=1_764_590_000_123_456_789, calib_epoch=3)
    assert WP3C_HEADER_BYTES == 40 and WP3C_V2_HEADER_BYTES == 60
    assert len(pkt) == WP3C_V2_HEADER_BYTES + len(env.pts_xyz) * 12
    dec = decode_wp3c_binary(pkt)
    assert dec['version'] == 2 and dec['seq'] == 41 and dec['calib_epoch'] == 3
    assert dec['stamp_ns'] == 1_764_590_000_123_456_789
    assert dec['active_views'] == ['wrist', 'tripod', 'third'] and dec['dropped_views'] == 0
    assert dec['mode'] == 'splats'
    assert dec['frame_id'] == 'jenga_table'
    # truncated payloads are rejected, not read past the end
    try:
        decode_wp3c_binary(pkt[:-7])
        raise AssertionError('truncated WP3C accepted')
    except ValueError:
        pass
    assert np.max(np.abs(dec['pts_xyz'] - env.pts_xyz)) < 0.0005

    env_mesh = stitcher.stitch(views, q6=HOME_Q, drive_joint=0.0, T_frame_world=T_table_world, frame_id='world', mode='mesh')
    assert env_mesh.mode == 'mesh'
    assert len(env_mesh.triangles_u32) > 10
    pkt_m = encode_wp3c_binary(env_mesh)
    dec_m = decode_wp3c_binary(pkt_m)
    assert dec_m['mode'] == 'mesh'
    assert dec_m['frame_id'] == 'world'
    assert dec_m['triangles_u32'].shape == env_mesh.triangles_u32.shape


def test_gpu_detector_and_boundary_generator_and_non_cuda_fallback():
    # Two synthetic objects: one block at (0.04, 0.02) corroborated by track, one uncorroborated block at (-0.06, -0.05)
    rng = np.random.default_rng(42)
    b1_xy = rng.uniform([-0.037, -0.012], [0.037, 0.012], (180, 2)) + np.array([0.04, 0.02])
    b1_z = np.full((180, 1), 0.015)
    b2_xy = rng.uniform([-0.022, -0.022], [0.022, 0.022], (180, 2)) + np.array([-0.06, -0.05])
    b2_z = np.full((180, 1), 0.040)
    pts_tbl = np.vstack((np.hstack((b1_xy, b1_z)), np.hstack((b2_xy, b2_z)))).astype(np.float32)
    rgb_u8 = np.tile(np.array([[185, 130, 82]], dtype=np.uint8), (len(pts_tbl), 1))

    track1 = SimpleNamespace(
        track_id=1,
        block_name='jenga_block_1',
        state='CONFIRMED',
        fit=SimpleNamespace(xy_m=(0.04, 0.02), z_top_m=0.015, z_center_m=0.0075, yaw_rad=0.0),
    )
    amb1 = SimpleNamespace(xy_m=(0.10, 0.0), span_mm=(50.0, 50.0), top_z_m=0.02, n_est=2)

    det = GPUObjectDetector(use_gpu=True)
    assert 'cuda' not in det.backend.lower() or 'rocm' in det.backend.lower() or 'gpu' in det.backend.lower()
    det_res = det.detect_from_points_and_views(pts_tbl, rgb_u8, tracks=[track1])
    assert det_res['count'] >= 2
    classes = {d['class_name'] for d in det_res['detections']}
    assert 'jenga_block' in classes
    assert 'wooden_cube' in classes
    corrob_flags = [d['corroborated'] for d in det_res['detections']]
    assert True in corrob_flags and False in corrob_flags
    # Honest capability reporting: only geometry-method classes, learned path unavailable without verified weights
    assert classes <= set(GEOMETRY_CLASSES)
    assert det_res['learned']['available'] is False and det_res['learned']['reason'] == 'no_weights_configured'
    assert all(d['method'] == 'geometry_footprint_v1' for d in det_res['detections'])
    assert det_res['advisory_only'] is True
    assert load_model_manifest('/nonexistent/model.onnx')[0] is None

    bgen = GPUBoundaryGenerator(use_gpu=True, shell_margins_mm=(5.0, 15.0))
    bnd = bgen.generate(
        pts_tbl,
        tracks=[track1],
        gpu_detections=det_res['detections'],
        ambiguous_clusters=[amb1],
    )
    tiers = {o['tier'] for o in bnd['objects']}
    assert 'geometry_proven' in tiers
    assert 'ambiguous_cluster' in tiers
    assert 'gpu_detected' in tiers
    proven = [o for o in bnd['objects'] if o['tier'] == 'geometry_proven'][0]
    assert 'shell_5mm_xyz' in proven['safety_shells']
    assert 'shell_15mm_xyz' in proven['safety_shells']
    assert len(proven['grasp_axes']) == 2
    assert len(proven['footprint_xyz']) >= 3


def test_rocm_probe_graceful_fallback():
    probe = probe_gpu_environment('/nonexistent/rocm/venv')
    assert probe['rocm_venv_present'] is False
    assert isinstance(probe['gpu_available'], bool)
    assert maybe_attach_rocm_site_packages('/nonexistent/rocm/venv') in (True, False)


def test_register_board_thickness_offset():
    # Render a sharp synthetic 8x6 checkerboard (9x7 squares, 20 mm pitch) at known T_table_cam
    pitch = 0.020
    sq = 24
    board_img = np.full((7 * sq + 40, 9 * sq + 40, 3), 240, dtype=np.uint8)
    for r in range(7):
        for c in range(9):
            if (r + c) % 2 == 0:
                y0, x0 = 20 + r * sq, 20 + c * sq
                board_img[y0:y0 + sq, x0:x0 + sq] = 20

    w, h = 640, 480
    K = np.array([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    # Place checkerboard in front of camera (+Z = 0.60 m), facing camera
    R_cb = np.diag([1.0, 1.0, 1.0])
    T_cb = np.eye(4, dtype=np.float64)
    T_cb[:3, :3] = R_cb
    T_cb[:3, 3] = np.array([0.0, 0.0, 0.60])

    # Project full planar image of checkerboard onto camera frame
    bw, bh = 9 * pitch, 7 * pitch
    # Note: UNIT_GRID center corresponds to inner-corner center
    img_corners_m = np.array([
        [-bw * 0.5 - 20 * pitch / sq, -bh * 0.5 - 20 * pitch / sq, 0.0],
        [ bw * 0.5 + 20 * pitch / sq, -bh * 0.5 - 20 * pitch / sq, 0.0],
        [ bw * 0.5 + 20 * pitch / sq,  bh * 0.5 + 20 * pitch / sq, 0.0],
        [-bw * 0.5 - 20 * pitch / sq,  bh * 0.5 + 20 * pitch / sq, 0.0],
    ], dtype=np.float64)
    uv_dst, _ = cv2.projectPoints(img_corners_m, np.zeros(3), T_cb[:3, 3], K, D)
    uv_src = np.array([[0, 0], [board_img.shape[1], 0], [board_img.shape[1], board_img.shape[0]], [0, board_img.shape[0]]], dtype=np.float32)
    H_mat = cv2.getPerspectiveTransform(uv_src, uv_dst.reshape(4, 2).astype(np.float32))
    rgb = cv2.warpPerspective(board_img, H_mat, (w, h), borderValue=(220, 220, 220))
    depth_u16 = np.full((h, w), 600, dtype=np.uint16)

    T_bc_seed = np.linalg.inv(T_cb)
    res_keep = fit_board_camera_single_frame(rgb, depth_u16, K, D, pitch_m=pitch, seed_board_from_optical=T_bc_seed, board_thickness_m=0.0)
    res_shift = fit_board_camera_single_frame(rgb, depth_u16, K, D, pitch_m=pitch, seed_board_from_optical=T_bc_seed, board_thickness_m=0.006)
    T_tc_keep = np.array(res_keep[1], dtype=np.float64)
    T_tc_shift = np.array(res_shift[1], dtype=np.float64)
    # Shifting table frame down along board Z by 6 mm shifts camera Z coordinate in table frame up by +6 mm
    assert abs((T_tc_shift[2, 3] - T_tc_keep[2, 3]) - 0.006) < 0.0005
