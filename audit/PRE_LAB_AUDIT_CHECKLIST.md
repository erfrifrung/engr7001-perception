# Pre-lab audit checklist (for the session after 3 Dec 2026)

Derived from `audit/CROSS_PR_AUDIT.md` (findings A1 to A10) and `audit/mc_results/MONTE_CARLO_RESULTS.md`. Tick
each item on the day. The numbers come from `python3 audit/monte_carlo_lab_risks.py` (seed 7001, WP3 `308f663`).

## Before anything moves

- [ ] **Board thickness, measured and passed to WP3 (A1).** Measure the checkerboard plus its backing with
      calipers, at 3 points. Pass the value to **`register_board.py --board-thickness-mm <t>`**, not only to
      `twin.sh`: the twin drops its own value once the board JSON has a `board_thickness_m` key.
      Check: `jq .board_thickness_m current_board_tf.json` shows the measured value (in m), not `0.0`.
      Why: `TablePlaneCheck` cannot see an error of ≤5 mm (100 % "ok" in the Monte Carlo). At 2 mm, half the blocks
      break `Z ≤ 2 mm`, and 84 % of place-on-block moves press the block into its support.
- [ ] **Z spot check after Stage A.** Put one printed block flat in the middle of the table. The published
      `z_top_table_rel_m` should be 15.0 ± 1.0 mm. A consistent shortfall equal to the board thickness means A1 was
      missed.
- [ ] **Health-caution decision for the real arm (A2).** With twin PR #3 merged, the arm runs at 0.40x whenever it
      moves, because WP3 reports `side_only` while the wrist moves. Pick one option before the lab, and write it in
      the run log:
      - [ ] Keep it. This is slower but fails safe; plan for the extra time.
      - [ ] Run `twin.sh ... --no-health-caution` for the timed trials.
- [ ] **Blocks laid across the row axis (A3).** Do not place a block at exactly 90° to the row axis for pick trials, unless the
      grasp yaw is held from the first read: the published yaw flips sign on about half of the reads. An offset
      of ≥5° from the fold gives 0 % flips at σ ≤ 1° and 1.3 % at σ = 2°.
- [ ] **Merge order on the RC build:** add twin PR #4's `CHANGES.md` section below PR #2's (the only text
      conflict). All other PRs in both repositories stack cleanly in any order.
- [ ] **Run `python3 audit/probe_wizard_cancel.py` once on the lab PC (A5).**
      If `as_in_calib_wizard.grandchild_survived_cancel` is `true`, check for and stop a stray `register_board.py`
      after every Recalibrate → Cancel (`pgrep -af register_board`).
- [ ] **OpenCV version on the lab PC is 4.x** (`python3 -c "import cv2; print(cv2.__version__)"`).
      `test_self_calib.py` fails with 5.1.

## During trials

- [ ] **Arm-occlusion trials (A4).** Expect that a flush same-height pair seen only by the wrist stays an ambiguous
      cluster: its tracks are STALE after 1.8 s and kept for 60 s. Log each STALE interval. The Monte Carlo predicts
      STALE in 65 % of reach-ins (median 4 s occlusion), and retirement in 0.1 %.
- [ ] **Record `/wp3_live/health` and `/twin/state`** so A2's speed cap (`wp3_health_caution`) can be seen in the
      bag.
- [ ] **After every Recalibrate → Cancel:** run `pgrep -af "calib_wizard|register_board"` and expect it to be
      empty within 10 s.
- [ ] **After `twin.sh` stops:** run `pgrep -af calib_wizard` and expect it to be empty. The wizard is outside
      `twin.sh`'s process groups.

## Known and accepted for this session

- The wrist camera tile has no YOLOE mask outlines while a side camera is up (A8): YOLOE runs on tripod and third.
- The hand caution is single-frame, with no hold (A9). The fix is in Thread 5's PR, not here.
- The first touch-off has no previous epoch to catch a 180° corner-label flip (A10). Check the overlay PNG corner
  labels by eye.
