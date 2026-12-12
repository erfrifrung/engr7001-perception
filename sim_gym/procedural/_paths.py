"""Put WP3 (versions/v3) and the P2 sensor model (study/) on sys.path without modifying either.

Set WP3_ROOT to test a different WP3 checkout (for example the lab branch claude/lab-10dec-v3.3):
WP3_ROOT must point at the directory that contains ``wp3_live/``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = REPO_ROOT / "study"
DEFAULT_WP3_ROOT = REPO_ROOT / "versions" / "v3"


def wp3_root() -> Path:
    return Path(os.environ.get("WP3_ROOT", str(DEFAULT_WP3_ROOT))).resolve()


def ensure_paths() -> None:
    for p in (str(wp3_root()), str(STUDY_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
