# sim_gym: lab-free WP3 evaluation gyms

`sim_gym/procedural/` is design option B from `DESIGN_A_vs_B.md`: a procedural scene gym that renders thousands
of randomised block scenes and short motion clips through the P2 D435 sensor model, runs the **unmodified** WP3
detector (`versions/v3/wp3_live.run_perception_epoch`, preset `printed_jenga`, policy `merged_corroborated`) and
scores every frame against ground truth. Nothing under `versions/v3/` or `study/` is changed; the gym only imports.

## Run

```bash
# from the repo root; needs numpy, opencv-python-headless, scipy, pandas
python -m pytest sim_gym/tests -q                                  # ~30 s self-test
python -m sim_gym.procedural.run_batch --out runs/pilot --static 200 --sequences 20
python -m sim_gym.procedural.summarize --out runs/pilot             # -> runs/pilot/SUMMARY.md
python -m sim_gym.procedural.run_batch --out runs/pilot --replay s1_0000042   # images for one scene
```

Unattended on Colab: `sim_gym/colab/procedural_scene_gym.ipynb` (Run all; resumable; writes to Drive
`ENGR7001/sim_gym_runs/`). To test another WP3 checkout, set `WP3_ROOT=/path/to/versions/v3`.

## What one scene is

`scene_gen.py` samples, from `(campaign_seed, index)` only:

| Factor | Levels | Why |
|---|---|---|
| family | scatter, cluster_flush, stack, tower (static); seq_slide, seq_pick (10-frame clips) | layouts the lab uses |
| dims | jenga_nominal, jenga_jitter (+/-0.3 mm, ASSUMED), cube45, mixed_boxes | shape-agnostic gap |
| gap_mm | 0, 0.5, 1, 2, 5 (cluster_flush) | flush pairs |
| occluder | none, hand_above, forearm, gripper (upright boxes, sizes ASSUMED) | hands/arm |
| rig | calib_4dec (4 Dec board calibration, STALE), p2_1dec (P2 study poses) | real poses |
| res | 848x480, 1280x720, 640x480 | lab modes |
| wrist_z_m | uniform 0.40-0.60 | wrist height |
| calib_rot_deg / calib_trans_mm | 0-1.0 deg / 0-4 mm RMS, applied only to the pose WP3 is given | calibration error |
| sensor_beta | as_built (0.00177), zero | P2 oblique bias is unvalidated |
| noise_scale | 1, 2 | 10 Dec lab saw ~2x model noise |
| photometric | none, dim, bright, colour_cast, noisy | lighting |
| block_colour | wood_light, wood_dark, printed_mixed | appearance |
| cameras | all3, no_third, wrist_only, side_only | camera loss |
| fps, skew_ms, speed_mps | 15/30, 0-70 ms, 0.02-0.2 m/s (clips) | multi-camera time skew |

`--overrides '{"dims": ["jenga_nominal"]}'` forces levels for a campaign without changing the rest of each scene.

## Scoring (`evaluate.py`)

Hungarian match of WP3 poses to ground-truth block centres (25 mm gate). A block "should be detected" when at
least 50 % of its top face is visible to at least one camera (clean-depth visibility test) and at least 90 % of
its top face has no block above it (WP3 poses exposed tops; tower facades are scored by the P3 study, not here).
Each frame gets one `fail_mode`, worst first: phantom (pose with no block), miss (detectable block neither posed
nor flagged), abstain (not posed but inside a WP3 ambiguous cluster), xy (> 5 mm), yaw (> 5 deg, mod 180 or 90
for squares), ztop (> 5 mm), or ok. `block_recall` = posed detectable blocks / detectable blocks. The
5 mm / 5 deg / 5 mm grasp thresholds are ASSUMED until grasp tolerance is measured.

## Known limits (read before quoting numbers)

* Renderer: upright boxes only (yaw, no tilt/fall), flat-shaded RGB, no IR texture/albedo effects.
* P2 noise is biased low by 19-25 % on the held-out 2 Dec bag; stereo shadows too narrow by 55-73 % on the
  oblique cameras; the oblique bias, flying-pixel and window terms are literals (study/P2_AUDIT.md).
* Camera poses are 4 Dec (STALE); intrinsics use image-centre principal point and zero distortion (ASSUMED).
* Use the gym to **rank** conditions and find failure modes, then confirm the top ones on real data.
