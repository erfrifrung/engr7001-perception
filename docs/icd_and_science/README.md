# ICD, error model and decision matrix

Code-verified against `v4-gpu-twin-v6` @ `308f663` (this repo) and `engr7001-digital-twin` `main` @ `739d23a`.

| File | What it is |
|---|---|
| [`ICD_WP3_TWIN_CONTROL.md`](ICD_WP3_TWIN_CONTROL.md) | Topics, QoS, frame tree, units, rates, `STALE` / identity / `calibration_epoch` semantics, the gyro-recording root cause, and interface defects found while verifying |
| [`error_budget_model.py`](error_budget_model.py) | First-principles models: stereo σz(z), oblique plane bias vs the 7.5 mm free-space threshold, xArm6 wrist FK lever arm, board-plane projection, yaw quantisation |
| [`error_budget_results.json`](error_budget_results.json), [`figures/`](figures/) | Model outputs (vector SVG and PDF) |
| [`CONCEPT_DECISION_MATRIX.md`](CONCEPT_DECISION_MATRIX.md), [`decision_matrix.py`](decision_matrix.py) | 2 vs 3 cameras; CPU geometry vs V3 solver vs ROCm YOLOE-26s-seg vs FoundationPose, with weight sensitivity |

```bash
python3 docs/icd_and_science/error_budget_model.py     # regenerates JSON + figures (needs numpy, matplotlib)
python3 docs/icd_and_science/decision_matrix.py        # prints the tables, writes decision_matrix_results.json
python3 -m pytest -q docs/icd_and_science              # 48 tests, incl. a check that every cited constant still matches its file:line
```

Nothing here changes runtime code. Fixes proposed in ICD §8 belong in separate PRs.
