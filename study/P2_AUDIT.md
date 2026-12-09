# P2 sensor-model audit (9 Dec 2026)

**Audited:** `study/sensor_model_p2.py`, `results/p2_fit_12nov.json`, `results/p2_val_2dec.json`, `results/p2_validation_summary.csv`, `results/p2_minz_predictions_table.csv`. These are the files as Carbon left them in commit 3264fe6.

**Auditor:** Claude, reading the code and the result files. Nothing was re-run. Astra should still recompute the headline numbers from the raw bag statistics without seeing this note.

## Summary

| Claim in Carbon's status message | What the files show | Label to use |
|---|---|---|
| "±18.7–24.8% σZ accuracy" on held-out 2 Dec | The projector-scaled model **under**-predicts σZ on all three cameras (−24.8% wrist, −18.7% tripod, −23.3% third). That is a consistent low bias, not scatter. The textbook constant-pixel model is −49 to −55%. | **[REAL] σZ biased low by 19–25% at an unseen resolution.** Not "accurate within ±25%". |
| "+4.1–5.0 mm MinZ cutoff agreement" | `observed_min_valid_z` is just the nearest valid depth anywhere in the scene. Nothing was placed near MinZ in either bag. In the fit bag the wrist value is 373 mm against a predicted 88 mm. On 2 Dec the third camera is 355 vs 263 mm. The wrist/tripod 259–260 mm values are whatever happened to be nearest. | **NOT TESTED.** Wednesday's MinZ ladder is the first real test. |
| Pass criteria "locked BEFORE evaluating 2 Dec" | The ±30% / ±pp criteria are a dict in the same file, written in the same session as the run. Nothing was committed before the run, so there is no timestamp, commit or hash that proves the order. | Criteria were **self-declared**. Report the raw gaps and drop the word PASS. |
| Oblique-incidence bias "fitted strictly on 12 Nov" | `beta_oblique_optical = 0.00177` is a **literal constant** (`fit_d435_model_on_12nov`, line ~389). No bag statistic enters it. `p_flying_pixel = 0.08` and `stereo_window_half_px = 4` are literals too. | **ASSUMED, not fitted, not validated.** See "Why β matters" below. |
| Stereo shadow model | Predicted shadow widths are too narrow by 73% (tripod) and 55% (third); the wrist is −15.5%. | **[REAL] shadow model fails on the oblique cameras.** |
| MinZ prediction table | `fx_ir` is never read from a depth `camera_info`. It is RGB fx × 0.7297 (an OV2740→OV9282 focal ratio). For 640×480 that gives fx 442 px, against a typical native ~384 px: MinZ 175 vs ~152 mm. For 1280×720 it gives 665 vs ~640 px: MinZ 264 vs ~254 mm. | **Estimated.** Replace with native `<cam>/depth/camera_info` fx from Wednesday. |

## Other limits worth stating

- **The resolution exponent is not really fitted.** γ = 0.69 comes from exactly two resolutions (424×240 and 640×480), so it has no residual degrees of freedom. The held-out 1280×720 bag is a genuine extrapolation test, and the −19…−25% gap is its honest result.
- **Different objects.** Both bags are 45 mm wooden cubes. Thursday uses 75×25×15 mm Jenga blocks of a different wood and finish. Agreement on cubes says nothing yet about block side faces.
- **Loose criteria on invalid fractions.** The invalid-pixel criteria are ±pp windows wide enough that a model off by 13 pp (third camera, near-edge) "passes".

## Why β matters: it alone decides the P3 facade predictions

With β = 0.00177 the bias term is β·Z²/B·sinθ·tanθ. At the tripod's ~56° incidence on the tower's tripod-facing faces at Z ≈ 0.63 m, that is about 17 mm, clipped by the model to 14 mm. WP3's facade check compares measured depth with the expected face. A uniform +14 mm makes almost every flush block's rays look like they pass straight through the slot.

A short preview of the P3 chain shows the effect: the first 7 primary bursts, 1 noise seed each, 84 facade and 21 top-layer slot claims:

| Simulator variant | Facade slots | Top-layer slots |
|---|---|---|
| β = 0.00177 (as built) | 3 correct, 41 *false_empty* (flush block called empty), 33 abstain, 7 push errors | 18 correct, 3 abstain |
| β = 0 | 45 correct, 3 false_empty, 2 false_present, 2 push errors, 32 abstain | 21 correct |

Because no data supports either value, `build_sheet_chain.py` v2 freezes **both** variants. Thursday's real facade claims choose between them. The comparison is pre-registered: per-slot agreement with McNemar, neither variant favoured. β can also be measured directly from Wednesday's metrology bags: the tripod sees block side faces at known poses on the A4 template. Do that only after Thursday's predictions are frozen, so it can't leak into them.

## Relabelled rows

`results/p2_validation_summary_audited.csv` is the original table with an `audit_label` column added. The original file is unchanged.
