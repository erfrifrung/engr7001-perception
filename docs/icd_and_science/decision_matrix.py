#!/usr/bin/env python3
"""Weighted concept decision matrices for CONCEPT_DECISION_MATRIX.md, with a weight-sensitivity check.

Scores are 1 (worst) .. 5 (best) per criterion; the evidence for every score is in CONCEPT_DECISION_MATRIX.md.
Sensitivity: weights are re-drawn from a Dirichlet centred on the baseline (concentration K) and we report how often
each option ranks first. A recommendation is called robust when it wins >= 80 % of draws.

Run:  python3 decision_matrix.py      (prints the tables as Markdown and writes decision_matrix_results.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CRITERIA = (
    # key, label, weight (sums to 1.0)
    ("accuracy", "Accuracy / wrong-pose safety", 0.30),
    ("latency", "Latency vs 150 ms age bound", 0.20),
    ("occlusion", "Occlusion resilience", 0.15),
    ("cost", "BOM cost per cell", 0.10),
    ("energy", "GPU energy", 0.10),
    ("licence", "Licensing (AGPL-3.0 / NVIDIA)", 0.10),
    ("maturity", "Integration maturity / risk", 0.05),
)

PIPELINES = {
    "CPU geometry (V2 tuned, M1 default)": dict(accuracy=4, latency=5, occlusion=2, cost=5, energy=5, licence=5,
                                                maturity=5),
    "V3 region solver (prove/adaptive)": dict(accuracy=5, latency=3, occlusion=3, cost=5, energy=5, licence=5,
                                              maturity=3),
    "ROCm YOLOE-26s-seg (advisory layer)": dict(accuracy=2, latency=2, occlusion=3, cost=4, energy=2, licence=2,
                                                maturity=2),
    "FoundationPose (CUDA, model-based)": dict(accuracy=2, latency=1, occlusion=3, cost=1, energy=1, licence=1,
                                               maturity=1),
}

CAMERAS = {
    "2 cameras (wrist + tripod)": dict(accuracy=3, latency=5, occlusion=2, cost=5, energy=5, licence=5, maturity=5),
    "3 cameras (+ third, 40.6 deg)": dict(accuracy=4, latency=4, occlusion=4, cost=3, energy=4, licence=5,
                                          maturity=3),
}


def weights() -> np.ndarray:
    return np.array([w for _, _, w in CRITERIA], dtype=float)


def score_matrix(options: dict[str, dict[str, int]]) -> tuple[list[str], np.ndarray]:
    names = list(options)
    keys = [k for k, _, _ in CRITERIA]
    M = np.array([[options[n][k] for k in keys] for n in names], dtype=float)
    if np.any((M < 1) | (M > 5)):
        raise ValueError("scores must be 1..5")
    return names, M


def totals(options: dict[str, dict[str, int]], w: np.ndarray | None = None) -> dict[str, float]:
    names, M = score_matrix(options)
    w = weights() if w is None else np.asarray(w, dtype=float)
    w = w / w.sum()
    return {n: float(v) for n, v in zip(names, M @ w)}


def win_rates(options: dict[str, dict[str, int]], n: int = 20000, concentration: float = 50.0,
              seed: int = 7) -> dict[str, float]:
    """Share of Dirichlet weight draws (mean = baseline weights) in which each option scores highest."""
    names, M = score_matrix(options)
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(weights() * concentration, size=n)
    best = np.argmax(W @ M.T, axis=1)
    return {nm: float(np.mean(best == i)) for i, nm in enumerate(names)}


def weights_with(criterion: str, w_c: float) -> np.ndarray:
    """Baseline weights with `criterion` set to w_c and the others rescaled to keep the sum at 1."""
    keys = [k for k, _, _ in CRITERIA]
    w = weights().copy()
    i = keys.index(criterion)
    rest = 1.0 - w[i]
    w = w * ((1.0 - w_c) / rest)
    w[i] = w_c
    return w


def breakeven_weight(options: dict[str, dict[str, int]], criterion: str, a: str, b: str) -> float | None:
    """Weight on `criterion` (others rescaled) at which options a and b tie; None if they never tie in [0, 1]."""
    def diff(wc: float) -> float:
        t = totals(options, weights_with(criterion, wc))
        return t[a] - t[b]
    lo, hi = 0.0, 1.0
    dlo, dhi = diff(lo), diff(hi)
    if dlo == 0.0:
        return 0.0
    if dlo * dhi > 0:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        dm = diff(mid)
        if dm == 0.0:
            return mid
        lo, hi, dlo = (mid, hi, dm) if dlo * dm > 0 else (lo, mid, dlo)
    return 0.5 * (lo + hi)


def markdown_table(options: dict[str, dict[str, int]]) -> str:
    names, M = score_matrix(options)
    tot = totals(options)
    wr = win_rates(options)
    head = "| Criterion | Weight | " + " | ".join(names) + " |"
    sep = "|---|---|" + "---|" * len(names)
    rows = [head, sep]
    for j, (_, label, w) in enumerate(CRITERIA):
        rows.append(f"| {label} | {w:.2f} | " + " | ".join(f"{int(M[i, j])}" for i in range(len(names))) + " |")
    rows.append("| **Weighted total (of 5)** | 1.00 | " + " | ".join(f"**{tot[n]:.2f}**" for n in names) + " |")
    rows.append("| Wins under weight perturbation | | " + " | ".join(f"{100*wr[n]:.0f} %" for n in names) + " |")
    return "\n".join(rows)


def main() -> None:
    cams = list(CAMERAS)
    out = {"criteria": CRITERIA,
           "camera_breakeven_occlusion_weight": breakeven_weight(CAMERAS, "occlusion", cams[1], cams[0]),
           "camera_breakeven_cost_weight": breakeven_weight(CAMERAS, "cost", cams[1], cams[0]),
           "pipelines": {"totals": totals(PIPELINES), "win_rates": win_rates(PIPELINES)},
           "cameras": {"totals": totals(CAMERAS), "win_rates": win_rates(CAMERAS)}}
    Path(__file__).with_name("decision_matrix_results.json").write_text(
        json.dumps(out, indent=1, default=list) + "\n", encoding="utf-8")
    print(markdown_table(CAMERAS))
    print()
    print(markdown_table(PIPELINES))


if __name__ == "__main__":
    main()
