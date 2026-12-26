#!/usr/bin/env python3
"""Download/verify YOLOE-26s-seg for AMD ROCm (or CPU fallback) and write its verified manifest.

Usage on the Ubuntu 24.04 AMD Radeon RX 7650 GRE machine:
  # 1) Install ultralytics + mobileclip inside your ROCm venv (once):
  "${WP3_ROCM_VENV:-$HOME/wp3-lab-staging/gpu-check/.venv}/bin/pip" install -U ultralytics

  # 2) Download yoloe-26s-seg.pt, benchmark ROCm HIP inference, and write manifest:
  python3 versions/v3/scripts/prepare_yoloe_rocm.py --model yoloe-26s-seg.pt --out-dir ~/wp3_models
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

IMPL_ROOT = Path(__file__).resolve().parents[1]
if str(IMPL_ROOT) not in sys.path:
    sys.path.insert(0, str(IMPL_ROOT))

from wp3_live.gpu_object_detector import DEFAULT_SEMANTIC_PROMPTS, YOLOESemanticEngine, load_model_manifest  # noqa: E402
from wp3_live.rocm_venv_bridge import DEFAULT_ROCM_VENV, maybe_attach_rocm_site_packages, select_gpu_backend  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='yoloe-26s-seg.pt', help='Model filename or path (default: yoloe-26s-seg.pt)')
    ap.add_argument('--out-dir', default=os.path.expanduser('~/wp3_models'), help='Directory to store weights + manifest')
    ap.add_argument('--rocm-venv', default=DEFAULT_ROCM_VENV, help='Path to PyTorch ROCm virtualenv')
    ap.add_argument('--prompts', default=','.join(DEFAULT_SEMANTIC_PROMPTS), help='Comma-separated open-vocab prompts')
    ap.add_argument('--visual-prompts', default='', help='Optional visual prompts JSON specification')
    ap.add_argument('--gpu', choices=('auto', 'on', 'off'), default='auto')
    args = ap.parse_args()

    maybe_attach_rocm_site_packages(args.rocm_venv)
    gpu_rep = select_gpu_backend(args.gpu, venv_dir=args.rocm_venv)
    print(f"[prepare_yoloe] GPU backend report: {json.dumps({k: v for k, v in gpu_rep.items() if k != 'probe'})}")
    if not gpu_rep.get('ok'):
        print(f"[prepare_yoloe] ERROR: GPU required (--gpu on) but unavailable: {gpu_rep.get('reason')}", file=sys.stderr)
        return 1

    try:
        import ultralytics
    except ImportError:
        print(
            f"[prepare_yoloe] ERROR: 'ultralytics' is not installed.\n"
            f"Install it into your ROCm venv first:\n"
            f"  {args.rocm_venv}/bin/pip install -U ultralytics",
            file=sys.stderr,
        )
        return 1

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target_w = out_dir / Path(args.model).name

    cls_loader = getattr(ultralytics, 'YOLOE', None) or getattr(ultralytics, 'YOLO')
    src_arg = str(target_w) if target_w.is_file() else args.model
    print(f"[prepare_yoloe] Loading {src_arg} via {cls_loader.__name__}...")
    raw_model = cls_loader(src_arg)

    # Locate downloaded weight file if Ultralytics cached it in CWD
    ckpt_path = Path(getattr(raw_model, 'ckpt_path', '') or src_arg)
    if ckpt_path.is_file() and ckpt_path.resolve() != target_w:
        shutil.copy2(ckpt_path, target_w)

    if not target_w.is_file():
        print(f"[prepare_yoloe] ERROR: expected weight file at {target_w}", file=sys.stderr)
        return 1

    prompts = [p.strip() for p in args.prompts.split(',') if p.strip()]
    digest = sha256_file(target_w)
    manifest = {
        'model_id': target_w.stem,
        'sha256': digest,
        'licence': 'AGPL-3.0 (Ultralytics YOLOE pretrained research/academic)',
        'classes': {str(i): name for i, name in enumerate(prompts)},
        'prompts': prompts,
    }
    mpath = Path(str(target_w) + '.manifest.json')
    mpath.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    ok_man, why = load_model_manifest(str(target_w))
    assert ok_man is not None, f'manifest self-check failed: {why}'
    print(f"[prepare_yoloe] Wrote verified manifest: {mpath} (sha256={digest[:16]}...)")

    # Warmup & timing check through YOLOESemanticEngine
    eng = YOLOESemanticEngine(
        weights_path=str(target_w),
        manifest=ok_man,
        use_gpu=bool(gpu_rep.get('use_gpu')),
        prompts=prompts,
        visual_prompts_path=args.visual_prompts or None,
        min_period_s=0.0,
    )
    if not eng.available:
        print(f"[prepare_yoloe] ERROR: engine init failed: {eng.reason}", file=sys.stderr)
        return 1

    dummy_rgb = np.full((480, 640, 3), 180, dtype=np.uint8)
    eng.infer_views({'tripod': {'rgb_img': dummy_rgb}}, now_mono=1.0)
    times_ms = []
    for k in range(5):
        t0 = time.perf_counter()
        eng.infer_views({'tripod': {'rgb_img': dummy_rgb}}, now_mono=10.0 + k)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    print(
        f"[prepare_yoloe] READY: backend={eng.backend} mode={eng.prompt_mode} "
        f"median_ms={float(np.median(times_ms)):.2f} min_ms={min(times_ms):.2f}"
    )
    print(f"[prepare_yoloe] Launch live with: bash twin.sh --live --gpu auto --semantic-weights {target_w}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
