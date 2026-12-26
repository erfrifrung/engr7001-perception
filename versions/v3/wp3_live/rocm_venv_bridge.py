"""ROCm virtual-environment discovery & ABI-safe GPU/CPU backend selector."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from typing import Any

DEFAULT_ROCM_VENV = os.environ.get('WP3_ROCM_VENV', str(Path.home() / 'wp3-lab-staging/gpu-check/.venv'))


def probe_gpu_environment(venv_dir: str = DEFAULT_ROCM_VENV) -> dict[str, Any]:
    """Detect ROCm PyTorch / ONNX Runtime availability without CUDA-only assumptions."""
    in_proc_torch = importlib.util.find_spec('torch') is not None
    gpu_avail = False
    device_name = ''
    hip_ver = None
    if in_proc_torch:
        try:
            import torch
            gpu_avail = bool(torch.cuda.is_available())
            hip_ver = getattr(torch.version, 'hip', None)
            if gpu_avail:
                device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            gpu_avail = False

    ort_providers: list[str] = []
    if importlib.util.find_spec('onnxruntime') is not None:
        try:
            import onnxruntime as ort
            ort_providers = list(ort.get_available_providers())
        except Exception:
            ort_providers = []

    venv_py = Path(venv_dir) / 'bin' / 'python'
    return {
        'in_process_torch': in_proc_torch,
        'gpu_available': gpu_avail,
        'hip_version': hip_ver,
        'device_name': device_name,
        'onnxruntime_providers': ort_providers,
        'rocm_venv_present': venv_py.is_file(),
        'rocm_venv_python': str(venv_py) if venv_py.is_file() else '',
    }


def select_gpu_backend(mode: str, venv_dir: str = DEFAULT_ROCM_VENV) -> dict[str, Any]:
    """Resolve --gpu auto|on|off to an ACTIVE backend, proven by a timed on-device computation.

    on   : GPU required. ok=False (caller must refuse to start) unless torch sees a device AND a 2048x2048
           matmul + voxel-style index_add complete on it with finite results.
    auto : same probe; falls back to the vectorised CPU path with fallback=True and the reason.
    off  : CPU path, no probe.
    The report never claims AMD acceleration from a package import alone."""
    import time
    mode = (mode or 'auto').lower()
    if mode not in ('auto', 'on', 'off'):
        return {'mode': mode, 'ok': False, 'active': 'none', 'reason': f'bad gpu mode {mode!r}'}
    if mode == 'off':
        return {'mode': mode, 'ok': True, 'active': 'cpu_numpy', 'use_gpu': False, 'fallback': False, 'reason': 'gpu off'}
    maybe_attach_rocm_site_packages(venv_dir)
    probe = probe_gpu_environment(venv_dir)
    rep = {'mode': mode, 'probe': probe, 'use_gpu': False, 'active': 'cpu_numpy', 'fallback': mode == 'auto'}
    reason = ''
    if not probe['in_process_torch']:
        reason = 'torch not importable (no ROCm venv attached)'
    elif not probe['gpu_available']:
        reason = 'torch.cuda.is_available() is False (no HIP/CUDA device visible)'
    else:
        try:
            import torch
            dev = torch.device('cuda')
            a = torch.randn(2048, 2048, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                b = a @ a
            idx = torch.randint(0, 4096, (200_000,), device=dev)
            acc = torch.zeros(4096, device=dev).index_add_(0, idx, torch.ones(200_000, device=dev))
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            if not bool(torch.isfinite(b).all()) or int(acc.sum().item()) != 200_000:
                reason = 'device computation returned wrong results'
            else:
                rep.update(use_gpu=True, fallback=False, bench_ms=round(ms, 2),
                           active=('torch_rocm' if probe.get('hip_version') else 'torch_gpu'),
                           device=probe.get('device_name', ''))
        except Exception as exc:
            reason = f'device computation failed: {exc}'
    rep['reason'] = reason
    rep['ok'] = rep['use_gpu'] or mode == 'auto'
    return rep


def maybe_attach_rocm_site_packages(venv_dir: str = DEFAULT_ROCM_VENV) -> bool:
    """Attach compatible pure/ABI-matching ROCm venv site-packages onto sys.path if torch is missing."""
    if importlib.util.find_spec('torch') is not None:
        return True
    py_tag = f'python{sys.version_info.major}.{sys.version_info.minor}'
    sp = Path(venv_dir) / 'lib' / py_tag / 'site-packages'
    if sp.is_dir() and str(sp) not in sys.path:
        sys.path.insert(0, str(sp))
        os.environ.setdefault('ROCM_PATH', '/opt/rocm')
        return True
    return False
