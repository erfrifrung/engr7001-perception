#!/usr/bin/env python3
"""Deterministic DEV (Set A) and HELD-OUT (Set B) seed generator and cryptographic lock.

Rigour rule:
- DEV (Set A, 100 tower seeds; G1 smoke = first 10 seeds): used for building, debugging, and G1 smoke checks.
- HELD-OUT (Set B, 500 tower seeds): locked and SHA256-hashed now; executed ONCE at Gate G3 (18 Dec) after freeze.
- P3_CHAIN (Thursday 42-burst real tower chain seed): deterministic build-sheet chain generator seed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


STUDY_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = STUDY_DIR / "seeds_manifest.json"


def _derive_seeds(tag: str, count: int) -> list[int]:
    seeds: list[int] = []
    seen: set[int] = set()
    idx = 0
    while len(seeds) < count:
        digest = hashlib.sha256(f"UKRMW2027_D2P20::{tag}::{idx}".encode("utf-8")).digest()
        val = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
        if val > 0 and val not in seen:
            seen.add(val)
            seeds.append(val)
        idx += 1
    return seeds


def generate_and_lock_seeds(out_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    set_a = _derive_seeds("DEV_SET_A", 100)
    set_b = _derive_seeds("HELDOUT_SET_B", 500)
    assert set(set_a).isdisjoint(set(set_b)), "DEV Set A and HELD-OUT Set B must be strictly disjoint!"

    hash_a = hashlib.sha256(json.dumps(set_a).encode("utf-8")).hexdigest()
    hash_b = hashlib.sha256(json.dumps(set_b).encode("utf-8")).hexdigest()
    p3_seed = _derive_seeds("P3_THURSDAY_CHAIN_V1", 1)[0]

    payload: dict[str, Any] = {
        "schema": "ukrmw2027_d2p20_seeds_v1",
        "dev_set_a": {
            "label": "DEV (Set A)",
            "count": len(set_a),
            "g1_smoke_count": 10,
            "sha256": hash_a,
            "seeds": set_a,
        },
        "heldout_set_b": {
            "label": "HELD-OUT (Set B - DO NOT RUN BEFORE G3 FREEZE)",
            "count": len(set_b),
            "sha256": hash_b,
            "seeds": set_b,
        },
        "p3_thursday_chain": {
            "label": "P3 42-Burst Incremental Build-Sheet Chain",
            "seed": p3_seed,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_seeds(split: str = "g1_dev10", manifest_path: Path = MANIFEST_PATH) -> tuple[list[int], str]:
    if not manifest_path.is_file():
        data = generate_and_lock_seeds(manifest_path)
    else:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))

    if split == "g1_dev10":
        return list(data["dev_set_a"]["seeds"][:10]), str(data["dev_set_a"]["sha256"])
    if split == "dev_a":
        return list(data["dev_set_a"]["seeds"]), str(data["dev_set_a"]["sha256"])
    if split == "heldout_b":
        raise RuntimeError(
            "GUARDRAIL BLOCK: HELD-OUT Set B is locked until G3 freeze (18 Dec). "
            "Pass --allow-heldout-g3 explicitly only during the single G3 held-out run."
        )
    raise ValueError(f"Unknown seed split: {split}")


if __name__ == "__main__":
    m = generate_and_lock_seeds()
    print(f"Locked DEV Set A (n={m['dev_set_a']['count']}, sha256={m['dev_set_a']['sha256'][:16]}...)")
    print(f"Locked HELD-OUT Set B (n={m['heldout_set_b']['count']}, sha256={m['heldout_set_b']['sha256'][:16]}...)")