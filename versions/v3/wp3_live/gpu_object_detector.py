"""Lightweight GPU/CPU multi-view object detector & ROCm YOLOE-26s-seg semantic classifier.

Architecture:
  * Geometry floor (always active, authoritative for 3D footprints):
    Fused 3-camera tabletop point cloud -> 3 mm occupancy grid -> OBB footprint -> dimension classifier
    (`geometry_footprint_v1`). Runs on PyTorch (ROCm HIP / GPU) when available, else vectorized NumPy.
  * Learned semantic layer (optional, advisory-only, never deletes 3D obstacles):
    `YOLOESemanticEngine` runs `yoloe-26s-seg` on PyTorch ROCm (or CPU fallback) with startup-cached
    pre-encoded text prompts (`set_classes` + `get_text_pe`) or 1-2 lab visual prompts (`YOLOEVPSegPredictor`),
    projects 3D cluster points into multi-view 2D instance masks (`tripod`, `third`) to upgrade
    `unknown_obstacle` blobs (`tool`, `box`, `wooden_cube`, `human_hand`, `robot_gripper`, `checkerboard`),
    and back-projects `"human hand"` depth masks directly into `jenga_table` for workspace intrusion caution.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from wp3_live.rocm_venv_bridge import maybe_attach_rocm_site_packages
from wp3_live.semantic_contours import summarize_semantic_masks


@dataclass
class GPUDetection:
    det_id: int
    class_name: str               # jenga_block | wooden_cube | jenga_tower | checkerboard | human_hand | robot_gripper | tool | box | unknown_obstacle
    material: str                 # wood_like | non_wood_colour | skin_obstacle | unknown
    confidence: float
    xyz_m: list[float]            # 3D centroid in jenga_table frame
    dims_m: list[float]           # [L, W, H] estimate
    yaw_rad: float
    bbox_2d: list[int]            # [x0, y0, x1, y1] in primary camera
    camera_role: str
    corroborated: bool = False


@dataclass
class SemanticMaskObs:
    canonical_class: str
    raw_prompt: str
    confidence: float
    mask_hw: np.ndarray           # bool (H, W)
    bbox_xyxy: list[int]
    camera_role: str


GEOMETRY_METHOD = 'geometry_footprint_v1'
SEMANTIC_FUSED_METHOD = 'geometry+yoloe_seg_v1'
SEMANTIC_HAND_BACKPROJ_METHOD = 'yoloe_depth_backproj_v1'

# Classes supported from fused 3D footprints alone (dimensions + height).
GEOMETRY_CLASSES = ('jenga_block', 'wooden_cube', 'jenga_tower', 'checkerboard', 'unknown_obstacle')

# Default open-vocabulary prompts pre-encoded once at startup for YOLOE-26s-seg.
DEFAULT_SEMANTIC_PROMPTS: tuple[str, ...] = (
    'jenga block',
    'wooden block',
    'human hand',
    'robot gripper',
    'calibration checkerboard',
    'tool',
    'box',
)

PROMPT_TO_CANONICAL: dict[str, str] = {
    'jenga block': 'jenga_block',
    'jenga_block': 'jenga_block',
    'printed block': 'jenga_block',
    '3d printed block': 'jenga_block',
    'wooden block': 'wooden_cube',
    'wooden_cube': 'wooden_cube',
    'wood cube': 'wooden_cube',
    'human hand': 'human_hand',
    'hand': 'human_hand',
    'person hand': 'human_hand',
    'arm': 'human_hand',
    'robot gripper': 'robot_gripper',
    'gripper': 'robot_gripper',
    'robot arm': 'robot_gripper',
    'calibration checkerboard': 'checkerboard',
    'checkerboard': 'checkerboard',
    'chessboard': 'checkerboard',
    'tool': 'tool',
    'screwdriver': 'tool',
    'caliper': 'tool',
    'box': 'box',
}

SEMANTIC_CLASSES: tuple[str, ...] = (
    'jenga_block',
    'wooden_cube',
    'jenga_tower',
    'checkerboard',
    'human_hand',
    'robot_gripper',
    'tool',
    'box',
    'unknown_obstacle',
)


def canonicalize_prompt_label(label: str) -> str:
    norm = str(label or '').strip().lower()
    if norm in PROMPT_TO_CANONICAL:
        return PROMPT_TO_CANONICAL[norm]
    for key, val in PROMPT_TO_CANONICAL.items():
        if key in norm:
            return val
    return norm.replace(' ', '_') or 'unknown_obstacle'


def parse_prompt_list(prompts: Sequence[str] | str | None) -> list[str]:
    if prompts is None:
        return list(DEFAULT_SEMANTIC_PROMPTS)
    if isinstance(prompts, str):
        s = prompts.strip()
        if not s:
            return list(DEFAULT_SEMANTIC_PROMPTS)
        if s.startswith('['):
            try:
                arr = json.loads(s)
                if isinstance(arr, list) and arr:
                    return [str(x).strip() for x in arr if str(x).strip()]
            except Exception:
                pass
        out = [p.strip() for p in s.split(',') if p.strip()]
        return out or list(DEFAULT_SEMANTIC_PROMPTS)
    out = [str(p).strip() for p in prompts if str(p).strip()]
    return out or list(DEFAULT_SEMANTIC_PROMPTS)


def load_model_manifest(weights_path: str) -> tuple[dict | None, str]:
    """A learned model is only usable with `<weights>.manifest.json`: {model_id, sha256, licence, classes:
    {index: name}}; the file hash must match. Returns (manifest, '') or (None, reason)."""
    if not weights_path:
        return None, 'no_weights_configured'
    if not os.path.isfile(weights_path):
        return None, f'weights_missing:{weights_path}'
    mpath = weights_path + '.manifest.json'
    if not os.path.isfile(mpath):
        return None, 'manifest_missing (model_id, sha256, licence, class map required)'
    try:
        with open(mpath, encoding='utf-8') as f:
            man = json.loads(f.read())
    except Exception as exc:
        return None, f'manifest_unreadable:{exc}'
    for k in ('model_id', 'sha256', 'licence', 'classes'):
        if k not in man:
            return None, f'manifest_missing_{k}'
    h = hashlib.sha256()
    with open(weights_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    if h.hexdigest() != str(man['sha256']).lower():
        return None, 'weights_hash_mismatch'
    return man, ''


class YOLOESemanticEngine:
    """Startup-preencoded YOLOE-26s-seg semantic segmenter on PyTorch ROCm (with CPU & mock support)."""

    def __init__(
        self,
        *,
        weights_path: str | None = None,
        manifest: dict[str, Any] | None = None,
        use_gpu: bool = True,
        prompts: Sequence[str] | str | None = None,
        visual_prompts_path: str | None = None,
        min_conf: float = 0.35,
        min_period_s: float = 0.15,
        imgsz: int = 640,
        batch_views: bool = True,
        predictor_fn: Callable[[str, np.ndarray, list[str]], Sequence[Mapping[str, Any]]] | None = None,
    ) -> None:
        self.weights_path = weights_path or ''
        self.manifest = manifest
        self.prompts = parse_prompt_list(prompts)
        self.visual_prompts_path = visual_prompts_path or ''
        self.min_conf = float(min_conf)
        self.min_period_s = max(0.0, float(min_period_s))
        self.imgsz = int(imgsz)
        self.batch_views = bool(batch_views)
        self.last_batch_size = 0
        self._predictor_fn = predictor_fn
        self._model = None
        self._device_str = 'cpu'
        self.backend = 'none'
        self.prompt_mode = 'none'
        self.available = False
        self.reason = 'not_configured'
        self.model_id: str | None = None
        self._last_infer_mono = 0.0
        self._cached_obs: dict[str, list[SemanticMaskObs]] = {}
        self.last_infer_ms = 0.0

        # Deterministic offline test hook (no .pt weights needed)
        if self._predictor_fn is not None:
            self.available = True
            self.reason = ''
            self.backend = 'mock_yoloe'
            self.prompt_mode = 'text_preencoded'
            self.model_id = (manifest or {}).get('model_id', 'mock-yoloe-26s-seg')
            return

        if not self.weights_path:
            self.reason = 'no_weights_configured'
            return

        if self.manifest is None:
            self.manifest, why = load_model_manifest(self.weights_path)
            if self.manifest is None:
                self.reason = why
                return

        maybe_attach_rocm_site_packages()
        if importlib.util.find_spec('ultralytics') is None:
            self.reason = 'no_runtime (ultralytics not installed)'
            return

        try:
            import torch
            if use_gpu and torch.cuda.is_available():
                self._device_str = 'cuda:0'
                self.backend = 'ultralytics_rocm' if getattr(torch.version, 'hip', None) else 'ultralytics_gpu'
            else:
                self._device_str = 'cpu'
                self.backend = 'ultralytics_cpu'
        except Exception:
            self._device_str = 'cpu'
            self.backend = 'ultralytics_cpu'

        try:
            import ultralytics
            cls_loader = getattr(ultralytics, 'YOLOE', None) or getattr(ultralytics, 'YOLO')
            model = cls_loader(self.weights_path)
            model.to(self._device_str)
            self._configure_prompts_once(model)
            self._model = model
            self.model_id = str(self.manifest.get('model_id', Path(self.weights_path).stem))
            self.available = True
            self.reason = ''
        except Exception as exc:
            self._model = None
            self.available = False
            self.reason = f'ultralytics_init_failed:{exc}'

    def _configure_prompts_once(self, model: Any) -> None:
        """Pre-encode visual and/or fixed text prompts ONCE at startup so per-frame inference skips CLIP."""
        vp_ok = False
        if self.visual_prompts_path and os.path.isfile(self.visual_prompts_path):
            try:
                from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPSegPredictor
                import torch
                cfg_dir = Path(self.visual_prompts_path).resolve().parent
                with open(self.visual_prompts_path, encoding='utf-8') as f:
                    vp_spec = json.loads(f.read())
                entries = vp_spec.get('prompts', vp_spec) if isinstance(vp_spec, dict) else vp_spec
                vpe_list = []
                names_list: list[str] = []
                for entry in entries:
                    name = str(entry['name']).strip()
                    img_p = Path(entry['image'])
                    if not img_p.is_absolute():
                        img_p = cfg_dir / img_p
                    if not img_p.is_file():
                        continue
                    bboxes = np.asarray(entry['bboxes'], dtype=np.float64).reshape(-1, 4)
                    cls_idx = np.zeros((len(bboxes),), dtype=np.int32)
                    model.predict(
                        str(img_p),
                        visual_prompts={'bboxes': bboxes, 'cls': cls_idx},
                        predictor=YOLOEVPSegPredictor,
                        return_vpe=True,
                        device=self._device_str,
                        verbose=False,
                    )
                    vpe = getattr(getattr(model, 'predictor', None), 'vpe', None)
                    if vpe is not None:
                        vpe_list.append(vpe)
                        names_list.append(name)
                    model.predictor = None
                if vpe_list:
                    # Append pre-encoded text embeddings for any remaining standard prompts (e.g. human hand)
                    extra_text = [p for p in self.prompts if p not in names_list]
                    if extra_text and hasattr(model, 'get_text_pe'):
                        t_pe = model.get_text_pe(extra_text)
                        all_pe = torch.cat([*vpe_list, t_pe], dim=1) if vpe_list[0].ndim == 3 else torch.cat([*vpe_list, t_pe], dim=0)
                        names_list.extend(extra_text)
                    else:
                        all_pe = torch.cat(vpe_list, dim=1) if vpe_list[0].ndim == 3 else torch.cat(vpe_list, dim=0)
                    model.set_classes(names_list, all_pe)
                    self.prompts = names_list
                    self.prompt_mode = 'visual+text_preencoded'
                    vp_ok = True
            except Exception:
                model.predictor = None
                vp_ok = False

        if not vp_ok:
            if hasattr(model, 'get_text_pe') and hasattr(model, 'set_classes'):
                pe = model.get_text_pe(list(self.prompts))
                model.set_classes(list(self.prompts), pe)
                self.prompt_mode = 'text_preencoded'
            elif hasattr(model, 'set_classes'):
                model.set_classes(list(self.prompts))
                self.prompt_mode = 'set_classes'
            else:
                self.prompt_mode = 'closed_set_manifest'

    def status_dict(self) -> dict[str, Any]:
        return {
            'available': self.available,
            'reason': self.reason,
            'model_id': self.model_id,
            'backend': self.backend if self.available else None,
            'prompt_mode': self.prompt_mode if self.available else None,
            'prompts': list(self.prompts) if self.available else [],
            'last_infer_ms': round(self.last_infer_ms, 2),
            'last_batch_size': int(self.last_batch_size),
        }

    def _parse_mock_preds(self, role: str, rgb: np.ndarray, raw_preds: Sequence[Mapping[str, Any]] | None) -> list[SemanticMaskObs]:
        h, w = rgb.shape[:2]
        obs_list: list[SemanticMaskObs] = []
        for item in raw_preds or ():
            conf = float(item.get('confidence', 0.0))
            if conf < self.min_conf:
                continue
            raw_lbl = str(item.get('prompt') or item.get('class_name') or 'unknown_obstacle')
            mask = np.asarray(item['mask'], dtype=bool)
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            ys, xs = np.where(mask)
            bbox = list(item.get('bbox_xyxy') or ([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else [0, 0, 0, 0]))
            obs_list.append(SemanticMaskObs(
                canonical_class=canonicalize_prompt_label(raw_lbl),
                raw_prompt=raw_lbl,
                confidence=conf,
                mask_hw=mask,
                bbox_xyxy=[int(v) for v in bbox],
                camera_role=role,
            ))
        return obs_list

    def _parse_ultralytics_result(self, role: str, r0: Any, h: int, w: int) -> list[SemanticMaskObs]:
        obs_list: list[SemanticMaskObs] = []
        boxes = getattr(r0, 'boxes', None)
        masks = getattr(r0, 'masks', None)
        names_map = getattr(r0, 'names', {}) or {}
        if boxes is None or len(boxes) == 0:
            return obs_list
        cls_arr = boxes.cls.detach().cpu().numpy().astype(int)
        conf_arr = boxes.conf.detach().cpu().numpy().astype(float)
        xyxy_arr = boxes.xyxy.detach().cpu().numpy().astype(int)
        mask_arr = masks.data.detach().cpu().numpy() if (masks is not None and getattr(masks, 'data', None) is not None) else None
        for idx in range(len(cls_arr)):
            conf = float(conf_arr[idx])
            if conf < self.min_conf:
                continue
            c_idx = int(cls_arr[idx])
            if isinstance(names_map, Mapping):
                raw_lbl = str(names_map.get(c_idx, self.prompts[c_idx] if c_idx < len(self.prompts) else c_idx))
            elif c_idx < len(names_map):
                raw_lbl = str(names_map[c_idx])
            else:
                raw_lbl = str(c_idx)
            x0, y0, x1, y1 = [int(v) for v in xyxy_arr[idx]]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            if mask_arr is not None and idx < len(mask_arr):
                m_raw = mask_arr[idx]
                if m_raw.shape != (h, w):
                    m_bool = cv2.resize((m_raw > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                else:
                    m_bool = m_raw > 0.5
            else:
                m_bool = np.zeros((h, w), dtype=bool)
                m_bool[y0:y1, x0:x1] = True
            obs_list.append(SemanticMaskObs(
                canonical_class=canonicalize_prompt_label(raw_lbl),
                raw_prompt=raw_lbl,
                confidence=conf,
                mask_hw=m_bool,
                bbox_xyxy=[x0, y0, x1, y1],
                camera_role=role,
            ))
        return obs_list

    def infer_views(self, views: Mapping[str, Any] | None, *, now_mono: float | None = None) -> dict[str, list[SemanticMaskObs]]:
        """Run YOLOE segmentation on fixed views (throttled by min_period_s) and return per-view masks."""
        if not self.available or not views:
            return {}
        now = time.monotonic() if now_mono is None else float(now_mono)
        if self._cached_obs and (now - self._last_infer_mono) < self.min_period_s:
            return self._cached_obs

        # Prefer fixed cameras (`tripod`, `third`) that observe the full tabletop and approaching hands;
        # fall back to `wrist` only when neither fixed camera is present.
        roles = [r for r in ('tripod', 'third') if views.get(r) is not None]
        if not roles and views.get('wrist') is not None:
            roles = ['wrist']
        if not roles:
            return {}

        t0 = time.perf_counter()
        out: dict[str, list[SemanticMaskObs]] = {}
        rgb_by_role: dict[str, np.ndarray] = {}
        for role in roles:
            vi = views[role]
            rgb = vi['rgb_img'] if isinstance(vi, Mapping) else getattr(vi, 'rgb_img', None)
            if rgb is None or rgb.ndim != 3:
                continue
            rgb_by_role[role] = rgb

        if self._predictor_fn is not None:
            for role, rgb in rgb_by_role.items():
                obs_list = self._parse_mock_preds(role, rgb, self._predictor_fn(role, rgb, list(self.prompts)))
                if obs_list:
                    out[role] = obs_list
        elif self._model is not None and rgb_by_role:
            batch_roles = list(rgb_by_role)
            # WP3 ViewInput stores RGB; Ultralytics numpy array path expects BGR
            bgr_list = [np.ascontiguousarray(rgb_by_role[r][:, :, ::-1]) for r in batch_roles]
            results_by_role: dict[str, Any] = {}
            if self.batch_views and len(bgr_list) > 1:
                # One batched forward pass for [tripod, third] instead of two sequential HIP launches.
                try:
                    results = self._model.predict(
                        bgr_list, conf=self.min_conf, imgsz=self.imgsz, device=self._device_str, verbose=False,
                    )
                    if results is not None and len(results) == len(batch_roles):
                        results_by_role = dict(zip(batch_roles, results))
                        self.last_batch_size = len(batch_roles)
                except Exception:
                    results_by_role = {}
            if not results_by_role:
                self.last_batch_size = 1
                for role, bgr in zip(batch_roles, bgr_list):
                    results = self._model.predict(
                        bgr, conf=self.min_conf, imgsz=self.imgsz, device=self._device_str, verbose=False,
                    )
                    if results:
                        results_by_role[role] = results[0]
            for role in batch_roles:
                r0 = results_by_role.get(role)
                if r0 is None:
                    continue
                h, w = rgb_by_role[role].shape[:2]
                obs_list = self._parse_ultralytics_result(role, r0, h, w)
                if obs_list:
                    out[role] = obs_list

        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        self._last_infer_mono = now
        self._cached_obs = out
        return out


class GPUObjectDetector:
    """Object proposals from the fused 3-camera cloud + optional ROCm YOLOE-26s-seg semantic fusion.

    * Geometry path (always available): occupancy-grid clusters -> OBB footprint -> class by measured dimensions
      (`method: geometry_footprint_v1`). Runs on torch (ROCm/CUDA) when available, else NumPy.
    * Learned path (optional, advisory): when verified `yoloe-26s-seg` weights + manifest (or test engine) are
      configured, projects 3D cluster points into 2D segmentation masks across `tripod`/`third` to upgrade
      `unknown_obstacle` classes and detect `human_hand` workspace intrusions without ever dropping 3D obstacles.
    """

    def __init__(
        self,
        *,
        weights_path: str | None = None,
        use_gpu: bool = True,
        min_conf: float = 0.40,
        prompts: Sequence[str] | str | None = None,
        visual_prompts_path: str | None = None,
        semantic_min_period_s: float = 0.15,
        semantic_engine: YOLOESemanticEngine | None = None,
        zbuffer_tol_m: float | None = 0.012,
    ) -> None:
        self.weights_path = weights_path or ''
        # Z-buffered mask fusion: a projected cluster point only counts toward a 2D mask hit when
        # z_point <= z_depth_pixel + zbuffer_tol_m in that view. None disables the test.
        self.zbuffer_tol_m = None if zbuffer_tol_m is None else float(zbuffer_tol_m)
        self.min_conf = float(min_conf)
        self._torch = None
        self._device = None
        self.backend = 'cpu_numpy'

        maybe_attach_rocm_site_packages()
        if use_gpu and importlib.util.find_spec('torch') is not None:
            try:
                import torch
                self._torch = torch
                if torch.cuda.is_available():
                    self._device = torch.device('cuda')
                    self.backend = 'torch_rocm' if getattr(torch.version, 'hip', None) else 'torch_gpu'
                else:
                    self._device = torch.device('cpu')
                    self.backend = 'torch_cpu'
            except Exception:
                self._torch = None

        if semantic_engine is not None:
            self.manifest = semantic_engine.manifest
            self._semantic = semantic_engine
        else:
            self.manifest, why = load_model_manifest(self.weights_path)
            if self.manifest is not None:
                self._semantic = YOLOESemanticEngine(
                    weights_path=self.weights_path,
                    manifest=self.manifest,
                    use_gpu=use_gpu,
                    prompts=prompts,
                    visual_prompts_path=visual_prompts_path,
                    min_conf=min(0.35, self.min_conf),
                    min_period_s=semantic_min_period_s,
                )
            else:
                self._semantic = YOLOESemanticEngine(weights_path='')
                self._semantic.reason = why

        self.learned = self._semantic.status_dict()

    @staticmethod
    def _classify_material_and_class(rgb_patch: np.ndarray, dims_m: tuple[float, float, float], z_top_m: float) -> tuple[str, str, float]:
        """Geometry classification by measured footprint/height; colour gives only a material ATTRIBUTE.
        `conf` is a dimension-fit score in [0, 1], not a calibrated probability."""
        dx, dy, dz = sorted((dims_m[0], dims_m[1]), reverse=True) + [dims_m[2]]
        mat = 'unknown'
        if len(rgb_patch):
            hsv = cv2.cvtColor(rgb_patch.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
            h_med, s_med = float(np.median(hsv[:, 0])), float(np.median(hsv[:, 1]))
            mat = 'wood_like' if (10 <= h_med <= 28 and 35 <= s_med <= 150) else 'non_wood_colour'
        if z_top_m > 0.055 and dx < 0.13:
            return 'jenga_tower', mat, 0.70
        if 0.034 <= dx <= 0.060 and 0.032 <= dy <= 0.060 and dz >= 0.028:
            return 'wooden_cube', mat, 0.80
        if 0.055 <= dx <= 0.095 and 0.016 <= dy <= 0.042:
            return 'jenga_block', mat, (0.85 if (0.065 <= dx <= 0.085 and 0.018 <= dy <= 0.032) else 0.65)
        if dx > 0.11 and dz < 0.012:
            return 'checkerboard', mat, 0.60
        return 'unknown_obstacle', mat, 0.50

    @staticmethod
    def _project_points_to_view(
        pts_tbl: np.ndarray, view: Any, *, return_z: bool = False,
    ) -> tuple[np.ndarray, ...] | None:
        """Project table-frame points into a view. Returns (u, v, inside) or, with `return_z`, (u, v, inside, z_cam_m)."""
        T_tc = view.get('T_table_cam') if isinstance(view, Mapping) else getattr(view, 'T_table_cam', None)
        cam = view.get('cam') if isinstance(view, Mapping) else getattr(view, 'cam', None)
        if T_tc is None or cam is None or len(pts_tbl) == 0:
            return None
        T_ct = np.linalg.inv(np.asarray(T_tc, dtype=np.float64))
        p_cam = (pts_tbl.astype(np.float64) @ T_ct[:3, :3].T) + T_ct[:3, 3]
        valid = p_cam[:, 2] > 0.08
        if not np.any(valid):
            return None
        K = cam.K_f64
        u = np.rint(K[0, 0] * (p_cam[:, 0] / np.maximum(p_cam[:, 2], 1e-6)) + K[0, 2]).astype(np.int32)
        v = np.rint(K[1, 1] * (p_cam[:, 1] / np.maximum(p_cam[:, 2], 1e-6)) + K[1, 2]).astype(np.int32)
        inside = valid & (u >= 0) & (u < int(cam.width)) & (v >= 0) & (v < int(cam.height))
        if return_z:
            return u, v, inside, p_cam[:, 2]
        return u, v, inside

    @staticmethod
    def zbuffer_visible(
        z_pts_m: np.ndarray, uu: np.ndarray, vv: np.ndarray, view: Any, *, tol_m: float = 0.012,
    ) -> np.ndarray:
        """Z-buffer test: True where a projected point is not hidden behind something nearer in the depth image.

        A point is visible when `z_point <= z_depth_pixel + tol_m`. Pixels with no valid depth (0 / NaN) give
        no occlusion evidence, so their points stay visible (same behaviour as before the z-test).
        """
        depth_raw = view.get('depth_raw') if isinstance(view, Mapping) else getattr(view, 'depth_raw', None)
        cam = view.get('cam') if isinstance(view, Mapping) else getattr(view, 'cam', None)
        vis = np.ones(len(uu), dtype=bool)
        if depth_raw is None or cam is None or len(uu) == 0:
            return vis
        d = np.asarray(depth_raw)
        if d.ndim != 2:
            return vis
        if np.issubdtype(d.dtype, np.floating):
            z_px = d[vv, uu].astype(np.float64)        # 32FC1 depth already in metres
        else:
            z_px = d[vv, uu].astype(np.float64) * float(getattr(cam, 'depth_scale_m', 0.001))
        has_depth = np.isfinite(z_px) & (z_px > 0.0)
        vis[has_depth] = np.asarray(z_pts_m, dtype=np.float64)[has_depth] <= z_px[has_depth] + float(tol_m)
        return vis

    def _fuse_cluster_semantics(
        self,
        cluster_pts_list: list[np.ndarray],
        detections: list[GPUDetection],
        views: Mapping[str, Any] | None,
        sem_by_role: Mapping[str, list[SemanticMaskObs]],
    ) -> dict[int, dict[str, Any]]:
        """Project each 3D cluster's points into 2D YOLOE masks and compute multi-view class votes."""
        meta_by_id: dict[int, dict[str, Any]] = {}
        if not views or not sem_by_role or not detections:
            return meta_by_id

        for pc, det in zip(cluster_pts_list, detections):
            # Subsample up to 256 points per cluster for fast (<0.2 ms) multi-view projection
            pts_sub = pc[::max(1, len(pc) // 256)]
            votes: dict[str, float] = {}
            best_conf: dict[str, float] = {}
            matched_roles: set[str] = set()
            for role, obs_list in sem_by_role.items():
                vi = views.get(role)
                if vi is None or not obs_list:
                    continue
                proj = self._project_points_to_view(pts_sub, vi, return_z=True)
                if proj is None:
                    continue
                u, v, inside, z_cam = proj
                if int(np.count_nonzero(inside)) < 4:
                    continue
                uu, vv, zz = u[inside], v[inside], z_cam[inside]
                # Z-buffer: drop cluster points hidden behind a nearer surface (e.g. a hand or tool in front of
                # a background block) so the occluder's 2D mask cannot bleed its label onto this cluster.
                if self.zbuffer_tol_m is not None:
                    vis = self.zbuffer_visible(zz, uu, vv, vi, tol_m=self.zbuffer_tol_m)
                    uu, vv = uu[vis], vv[vis]
                n_in = int(len(uu))
                if n_in < 4:
                    continue
                for obs in obs_list:
                    overlap = float(np.count_nonzero(obs.mask_hw[vv, uu])) / float(n_in)
                    if overlap >= 0.25:
                        score = overlap * obs.confidence
                        cls = obs.canonical_class
                        votes[cls] = votes.get(cls, 0.0) + score
                        best_conf[cls] = max(best_conf.get(cls, 0.0), obs.confidence * min(1.0, overlap + 0.25))
                        matched_roles.add(role)
            if votes:
                winner = max(votes.items(), key=lambda kv: kv[1])[0]
                conf = round(min(0.99, float(best_conf[winner])), 3)
                meta_by_id[det.det_id] = {
                    'semantic_class': winner,
                    'semantic_conf': conf,
                    'semantic_views': sorted(matched_roles),
                }
        return meta_by_id

    def _detect_hand_intrusion_from_masks(
        self,
        views: Mapping[str, Any] | None,
        sem_by_role: Mapping[str, list[SemanticMaskObs]],
        existing_dets: list[GPUDetection],
        next_det_id: int,
    ) -> tuple[dict[str, Any], list[GPUDetection]]:
        """Back-project valid depth inside `'human_hand'` masks to catch workspace hand intrusions immediately."""
        intrusion: dict[str, Any] = {'human_hand': False}
        extra: list[GPUDetection] = []
        if not views or not sem_by_role:
            return intrusion, extra

        for role, obs_list in sem_by_role.items():
            vi = views.get(role)
            if vi is None:
                continue
            T_tc = vi.get('T_table_cam') if isinstance(vi, Mapping) else getattr(vi, 'T_table_cam', None)
            cam = vi.get('cam') if isinstance(vi, Mapping) else getattr(vi, 'cam', None)
            depth_raw = vi.get('depth_raw') if isinstance(vi, Mapping) else getattr(vi, 'depth_raw', None)
            if T_tc is None or cam is None or depth_raw is None or getattr(cam, 'rays_f32', None) is None:
                continue
            T_tc_arr = np.asarray(T_tc, dtype=np.float32)
            scale = float(getattr(cam, 'depth_scale_m', 0.001))

            for obs in obs_list:
                if obs.canonical_class != 'human_hand' or obs.confidence < self.min_conf:
                    continue
                # Erode 1 px to avoid flying edge depth pixels around hand silhouette
                eroded = cv2.erode(obs.mask_hw.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool)
                mask_use = eroded if int(np.count_nonzero(eroded)) >= 16 else obs.mask_hw
                ys, xs = np.where(mask_use)
                if len(xs) < 16:
                    continue
                step = max(1, len(xs) // 512)
                ys_s, xs_s = ys[::step], xs[::step]
                d_m = depth_raw[ys_s, xs_s].astype(np.float32) * scale
                valid = (d_m >= 0.12) & (d_m <= 1.50)
                if int(np.count_nonzero(valid)) < 12:
                    continue
                rays = cam.rays_f32[ys_s[valid], xs_s[valid]]
                p_cam = rays * d_m[valid, None]
                p_tbl = (p_cam @ T_tc_arr[:3, :3].T) + T_tc_arr[:3, 3]
                in_ws = (
                    (np.abs(p_tbl[:, 0]) <= 0.35)
                    & (np.abs(p_tbl[:, 1]) <= 0.35)
                    & (p_tbl[:, 2] >= 0.005)
                    & (p_tbl[:, 2] <= 0.40)
                )
                pts_ws = p_tbl[in_ws]
                if len(pts_ws) < 10:
                    continue
                med = np.median(pts_ws, axis=0)
                lo = np.percentile(pts_ws, 10, axis=0)
                hi = np.percentile(pts_ws, 90, axis=0)
                dims = np.maximum(0.025, hi - lo)
                xyz = [round(float(med[0]), 4), round(float(med[1]), 4), round(float(med[2]), 4)]
                intrusion = {
                    'human_hand': True,
                    'xyz_m': xyz,
                    'confidence': round(float(obs.confidence), 3),
                    'camera_role': role,
                    'point_count': int(len(pts_ws)),
                }
                already = any(
                    d.class_name == 'human_hand' and math.hypot(d.xyz_m[0] - xyz[0], d.xyz_m[1] - xyz[1]) < 0.08
                    for d in (*existing_dets, *extra)
                )
                if not already:
                    extra.append(GPUDetection(
                        det_id=next_det_id + len(extra),
                        class_name='human_hand',
                        material='skin_obstacle',
                        confidence=round(float(obs.confidence), 3),
                        xyz_m=xyz,
                        dims_m=[round(float(dims[0]), 4), round(float(dims[1]), 4), round(float(dims[2]), 4)],
                        yaw_rad=0.0,
                        bbox_2d=list(obs.bbox_xyxy),
                        camera_role=role,
                        corroborated=False,
                    ))
                return intrusion, extra
        return intrusion, extra

    def detect_from_points_and_views(
        self,
        pts_tbl: np.ndarray,
        rgb_u8: np.ndarray,
        *,
        views: Mapping[str, Any] | None = None,
        tracks: Sequence[Any] = (),
        grid_step_m: float = 0.003,
        min_height_m: float = 0.006,
        max_height_m: float = 0.25,
    ) -> dict[str, Any]:
        """Run fast 2D/3D object proposal + classification and correlate with geometric tracks & YOLOE masks."""
        t0 = time.perf_counter()
        detections: list[GPUDetection] = []
        cluster_pts_list: list[np.ndarray] = []

        if len(pts_tbl) >= 12:
            above = (pts_tbl[:, 2] >= min_height_m) & (pts_tbl[:, 2] <= max_height_m)
            # Restrict to tabletop ROI [-0.22..0.22, -0.22..0.22]
            roi = above & (np.abs(pts_tbl[:, 0]) <= 0.22) & (np.abs(pts_tbl[:, 1]) <= 0.22)
            p = pts_tbl[roi]
            c = rgb_u8[roi]
            if len(p) >= 8:
                x0, y0 = -0.22, -0.22
                n = int(round(0.44 / grid_step_m)) + 1
                if self._torch is not None and self._device is not None and self._device.type == 'cuda':
                    torch = self._torch
                    dev = self._device
                    pt = torch.as_tensor(p, dtype=torch.float32, device=dev)
                    ix = torch.clamp(((pt[:, 0] - x0) / grid_step_m).to(torch.int64), 0, n - 1)
                    iy = torch.clamp(((pt[:, 1] - y0) / grid_step_m).to(torch.int64), 0, n - 1)
                    occ_t = torch.zeros((n, n), dtype=torch.uint8, device=dev)
                    occ_t[iy, ix] = 1
                    occ = occ_t.cpu().numpy()
                else:
                    ix = np.clip(((p[:, 0] - x0) / grid_step_m).astype(np.int32), 0, n - 1)
                    iy = np.clip(((p[:, 1] - y0) / grid_step_m).astype(np.int32), 0, n - 1)
                    occ = np.zeros((n, n), dtype=np.uint8)
                    occ[iy, ix] = 1

                occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
                n_lbl, labels = cv2.connectedComponents(occ)
                if self._torch is not None and self._device is not None and self._device.type == 'cuda':
                    ix_np = ix.cpu().numpy()
                    iy_np = iy.cpu().numpy()
                else:
                    ix_np, iy_np = ix, iy

                pt_lbls = labels[iy_np, ix_np]
                track_xy = []
                for tr in tracks:
                    xy = getattr(getattr(tr, 'fit', None), 'xy_m', None)
                    if xy is not None:
                        track_xy.append((float(xy[0]), float(xy[1])))

                det_id = 1
                for cid in range(1, n_lbl):
                    m = pt_lbls == cid
                    if int(np.count_nonzero(m)) < 10:
                        continue
                    pc = p[m]
                    cc = c[m]
                    rect = cv2.minAreaRect(pc[:, :2].astype(np.float32))
                    (cx, cy), (w_r, h_r), ang_deg = rect
                    if w_r < h_r:
                        w_r, h_r = h_r, w_r
                        ang_deg += 90.0
                    z_top = float(np.percentile(pc[:, 2], 95))
                    dz = max(0.012, z_top)
                    cls_name, mat, conf = self._classify_material_and_class(cc, (float(w_r), float(h_r), dz), z_top)
                    if conf < self.min_conf:
                        continue
                    corrob = any(math.hypot(cx - tx, cy - ty) < 0.030 for tx, ty in track_xy)
                    detections.append(GPUDetection(
                        det_id=det_id,
                        class_name=cls_name,
                        material=mat,
                        confidence=round(conf, 3),
                        xyz_m=[round(float(cx), 4), round(float(cy), 4), round(float(z_top * 0.5), 4)],
                        dims_m=[round(float(w_r), 4), round(float(h_r), 4), round(float(dz), 4)],
                        yaw_rad=round(float(math.radians(ang_deg)), 4),
                        bbox_2d=[0, 0, 0, 0],
                        camera_role='multi_view',
                        corroborated=corrob,
                    ))
                    cluster_pts_list.append(pc)
                    det_id += 1

        # Optional 2D projection & YOLOE semantic mask fusion on camera views
        sem_by_role = self._semantic.infer_views(views) if self._semantic.available else {}
        sem_meta = self._fuse_cluster_semantics(cluster_pts_list, detections, views, sem_by_role)
        self.learned = self._semantic.status_dict()

        if views:
            primary_role = 'wrist' if views.get('wrist') is not None else ('third' if views.get('third') is not None else 'tripod')
            pv = views.get(primary_role)
            if pv is not None:
                T_tc = pv.get('T_table_cam') if isinstance(pv, Mapping) else pv.T_table_cam
                cam = pv.get('cam') if isinstance(pv, Mapping) else getattr(pv, 'cam', None)
                if T_tc is not None and cam is not None and detections:
                    T_ct = np.linalg.inv(np.asarray(T_tc, dtype=np.float64))
                    rvec, _ = cv2.Rodrigues(T_ct[:3, :3])
                    tvec = T_ct[:3, 3]
                    for d in detections:
                        hx, hy, hz = d.dims_m[0] * 0.5, d.dims_m[1] * 0.5, d.dims_m[2] * 0.5
                        c_arr = np.array([
                            [d.xyz_m[0] + sx * hx, d.xyz_m[1] + sy * hy, d.xyz_m[2] + sz * hz]
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
                        ], dtype=np.float64)
                        uv, _ = cv2.projectPoints(c_arr, rvec, tvec, cam.K_f64, cam.D_f64)
                        uv = uv.reshape(-1, 2)
                        x0_b = max(0, int(np.floor(uv[:, 0].min())))
                        y0_b = max(0, int(np.floor(uv[:, 1].min())))
                        x1_b = min(cam.width, int(np.ceil(uv[:, 0].max())))
                        y1_b = min(cam.height, int(np.ceil(uv[:, 1].max())))
                        d.bbox_2d = [x0_b, y0_b, x1_b, y1_b]
                        d.camera_role = primary_role

        out_dets = []
        for d in detections:
            geom_cls = d.class_name
            s_info = sem_meta.get(d.det_id)
            method = GEOMETRY_METHOD
            tier = 'geometry_corroborated' if d.corroborated else 'geometry_uncorroborated'
            if s_info is not None:
                s_cls = s_info['semantic_class']
                s_conf = float(s_info['semantic_conf'])
                if (geom_cls == 'unknown_obstacle' or s_cls in ('human_hand', 'robot_gripper')) and s_conf >= self.min_conf:
                    d.class_name = s_cls
                    if s_cls == 'human_hand':
                        d.material = 'skin_obstacle'
                    d.confidence = s_conf
                    method = SEMANTIC_FUSED_METHOD
                    tier = 'semantic_enriched'
                elif s_cls == geom_cls and s_conf >= self.min_conf:
                    tier = 'geometry_semantic_corroborated'
            row = dict(d.__dict__)
            row['geometry_class'] = geom_cls
            row['method'] = method
            row['tier'] = tier
            if s_info is not None:
                row['semantic_class'] = s_info['semantic_class']
                row['semantic_conf'] = s_info['semantic_conf']
                row['semantic_views'] = s_info['semantic_views']
            row['provenance'] = {'source': 'fused_cloud', 'views': sorted(k for k, v in (views or {}).items() if v is not None)}
            out_dets.append(row)

        intrusion, extra_hands = self._detect_hand_intrusion_from_masks(
            views, sem_by_role, detections, next_det_id=len(detections) + 1
        )
        # Also mark intrusion if an existing 3D tabletop cluster was classified as human_hand
        if not intrusion.get('human_hand'):
            for r in out_dets:
                if r['class_name'] == 'human_hand':
                    intrusion = {
                        'human_hand': True,
                        'xyz_m': list(r['xyz_m']),
                        'confidence': float(r['confidence']),
                        'camera_role': r.get('camera_role', 'multi_view'),
                        'point_count': 0,
                    }
                    break

        for hd in extra_hands:
            h_row = dict(hd.__dict__)
            h_row['geometry_class'] = 'unclustered_depth_mask'
            h_row['method'] = SEMANTIC_HAND_BACKPROJ_METHOD
            h_row['tier'] = 'semantic_intrusion'
            h_row['semantic_class'] = 'human_hand'
            h_row['semantic_conf'] = hd.confidence
            h_row['semantic_views'] = [hd.camera_role]
            h_row['provenance'] = {'source': 'yoloe_depth_mask', 'views': [hd.camera_role]}
            out_dets.append(h_row)

        supported = list(SEMANTIC_CLASSES) if self._semantic.available else list(GEOMETRY_CLASSES)
        return {
            'schema': 'wp3_gpu_detections_v1',
            'frame_id': 'jenga_table',
            'units': 'm, rad',
            'backend': self.backend,
            'geometry_method': GEOMETRY_METHOD,
            'supported_classes': supported,
            'learned': dict(self.learned),
            'workspace_intrusion': intrusion,
            'latency_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            'count': len(out_dets),
            'detections': out_dets,
            # display-only 16-vertex outlines of each YOLOE mask, in each camera's native pixels
            'semantic_masks': summarize_semantic_masks(sem_by_role),
            'advisory_only': True,
        }


class AsyncDetectorWorker:
    """Bounded 1-slot asynchronous detector worker (never stalls 15 Hz control/perception)."""

    def __init__(self, detector: GPUObjectDetector) -> None:
        self.detector = detector
        self._q: queue.Queue[tuple[int, str, np.ndarray, np.ndarray, dict, tuple]] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, name='wp3_async_gpu_detector', daemon=True)
        self._thr.start()

    def submit(self, epoch_id: int, calib_epoch: str, pts_tbl: np.ndarray, rgb_u8: np.ndarray, views: dict, tracks: tuple) -> None:
        item = (int(epoch_id), str(calib_epoch), pts_tbl.copy(), rgb_u8.copy(), views, tracks)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(item)
            except queue.Full:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                ep, calib, pts, rgb, views, tracks = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            res = self.detector.detect_from_points_and_views(pts, rgb, views=views, tracks=tracks)
            res['epoch_id'] = ep
            res['calib_epoch'] = calib
            with self._lock:
                self._latest = res

    def poll(self, calib_epoch: str) -> dict[str, Any] | None:
        with self._lock:
            res = self._latest
        if res is None or res.get('calib_epoch') != calib_epoch:
            return None
        return res

    def stop(self) -> None:
        self._stop.set()
        if self._thr.is_alive():
            self._thr.join(timeout=0.5)
