# Case study: "0 wrong in 168 synthetic scenes" vs a ~7 cm shift on the real arm (2 Dec 2026)

Author: Shadi (WP3). Blameless post-mortem. Citation format as in [REQUIREMENTS_MATRIX.md](REQUIREMENTS_MATRIX.md).

## 1. Summary

On 2 Dec, with the real xArm 6 and three RealSense cameras, jogging J2 +13° away from Home moved two cubes seen by the wrist camera **~7 cm** in the twin and put them into MoveIt's collision scene (commit `2e774b4` message). The same perception code had given **0 wrong poses** on the 168-scene / 312-block synthetic held-out set (`a0d0177`; Ryzen re-run: 0 wrong across all methods, `P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:54`).

Both results are true. The synthetic suite tests the solver *inside* the table frame and assumes every camera's extrinsics are right. The real fault was one level up, in the TF tree: the wrist camera was published as a **fixed** child of the board, so its extrinsics were only right while the arm stood at Home. The fix (`2e774b4`) hangs the wrist camera on `link_eef`; after it, the same cubes stayed within **~7 mm** of their at-Home positions. That is a 10× improvement and still more than twice the 3 mm requirement (TR-1), which is why a ground-truth check is planned for 4 Dec (section 7).

## 2. Timeline (UTC, from commit times)

| Time | Event | Evidence |
|---|---|---|
| 25 Nov 23:51 | V3.1 held-out synthetic: prove 155 / 0 wrong on 168 scenes | `a0d0177` |
| 26 Nov | Lab: board reprojection 0.17–0.20 px for all three cameras; stationary cube σ_xy ≈ 0.1 mm over 2068 frames. Arm unreachable, so no moving-wrist data | `P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:20`, `P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:29`, `P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:42` |
| 1 Dec 16:18 | V4: WP3 looks the wrist up at each image stamp when `/joint_states` is live | `5fc2074`, restated in `2e774b4` |
| 2 Dec 16:48 | Twin v8.2 merged; live mode publishes camera TF through WP3's `publish_board_tf.py` | `7bf1bec` |
| 2 Dec (lab) | J2 +13° from Home ⇒ cubes ~7 cm off and in the collision scene | `2e774b4` message |
| 2 Dec 19:16 | Fix: `wrist_mount_tf.py`; calibration chosen by file time; verified on the real arm: ~7 mm; all three cameras pass the plane check | `2e774b4` |
| 2 Dec 19:46 | Red-team audit quantifies the residual (F7, F8) | T PR #6, P PR #5 |
| 4 Dec | Caliper ground-truth trials (planned, section 7) | — |

## 3. What happened, mechanically

**The publisher.** `publish_board_tf.py` expects exactly three camera links from the board fit and broadcasts each one as a **static** child of `jenga_table` (`P@308f663:versions/v3/scripts/publish_board_tf.py:20-22`, `P@308f663:versions/v3/scripts/publish_board_tf.py:47-60`). That is right for the tripod and third cameras, which are bolted down. It is wrong for the wrist camera, which rides on the arm.

**The consumer.** Since V4, WP3 looks up the wrist transform at each image stamp (`5fc2074`). With a static `jenga_table → wrist_link`, the lookup always returned the Home pose. Every wrist point was therefore projected as if the camera were still where Stage A had seen it.

**Why the twin's own depth path was not hit the same way.** `depth_objects.py` already gated the wrist out when the arm left `HOME_Q` under a static wrist TF (Trap T2, `T@739d23a:ros/depth_objects.py:79`, described in `T@739d23a:docs/MERGE_REPORT_v8_2.md:74`). WP3's tracker had no equivalent gate. A second, separate bug meant the twin's stamped wrist lookups threw a `TypeError` (wrong `Duration` type), so its wrist showed "NO POSITION"; that one is fixed in T PR #4 (head `3c1fdf8`).

**Order of magnitude check (my calculation, not a measurement).** A rigid rotation Δθ about a joint moves a point at distance r from the joint axis by about r·Δθ. With Δθ = 13° = 0.227 rad and the observed ~0.07 m shift, r ≈ 0.07 / 0.227 ≈ 0.31 m. That is a plausible lever between J2's axis and the cubes in the wrist camera's view, so the size of the error is what a frozen wrist TF predicts. It does not need any solver error to explain it.

**Contributing factor: wrong calibration file.** The v5 launcher chose a calibration by *folder* time. A later run wrote into a 27 Nov folder, so it beat the 1 Dec fit; the two differ by **22.5 mm / 5.7°** on the tripod (`2e774b4`). Now: `WP3_BOARD_TF`, else `last_camera_cal.txt`, else newest `current_board_tf.json` by file time (`T@739d23a:twin.sh:331-336`).

## 4. Why the synthetic suite could not catch it

| Synthetic held-out assumption | Real rig on 2 Dec |
|---|---|
| Camera extrinsics exact and constant | Wrist extrinsics change with every joint move |
| Scene rendered in `jenga_table`; no TF tree | Poses go through a live TF tree with static and dynamic edges |
| Error measured as solver output vs rendered truth | Error appears between two processes (WP3 publisher, WP3 consumer) and the twin |
| 0 wrong at the 5 mm / 5° / 3 mm-Z gate | ~70 mm before the fix, ~7 mm after |

The synthetic score measured what it was built to measure: given correct geometry, does the solver ever certify a wrong partition? It is not evidence about the integration seam. My portfolio previously used "0 wrong / 168" next to accuracy claims; from now on it is reported as **solver soundness**, and TR-1–TR-3 stay Partial until physical ground truth exists ([decision D19](DECISION_LOG_25NOV_3DEC.md)).

## 5. Root causes (5 whys)

1. Cubes were 7 cm off ⇒ wrist points were projected from the wrong camera pose.
2. Wrong pose ⇒ the TF tree held a static `jenga_table → wrist_link` edge.
3. Static edge ⇒ the board-fit publisher treats all three cameras alike (`P@308f663:versions/v3/scripts/publish_board_tf.py:20-22`).
4. Never questioned ⇒ until V4 the wrist was mostly used parked at Home, where the static edge is right; the 26 Nov session could not move the arm (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:29`).
5. Not caught before the lab ⇒ no test moved the wrist, and the WP3 ↔ twin TF contract named frames but not which edges are dynamic (`P@308f663:versions/v3/docs/INTERFACE_SPEC_V1.md:51` names only `world ← jenga_table`).

**Root cause:** an unstated assumption at the WP3–twin seam (the wrist edge is static), with no test that moves the arm.

## 6. The fix and what is still open

`2e774b4` adds `ros/wrist_mount_tf.py`:

- `link_eef → wrist_link = FK(HOME_Q)⁻¹ · (world → jenga_table) · (jenga_table → wrist_link)` (`T@739d23a:ros/wrist_mount_tf.py:14`, `T@739d23a:ros/wrist_mount_tf.py:106-108`);
- refuses a mount more than 0.30 m from `link_eef` (`T@739d23a:ros/wrist_mount_tf.py:46`, `T@739d23a:ros/wrist_mount_tf.py:118-125`);
- `twin.sh` refuses to start while `publish_board_tf.py` runs, so two `wrist_link` publishers cannot fight (`T@739d23a:twin.sh:327-338`);
- 8 offline tests (`ros/test_wrist_mount.py`); DH FK matches `link_base → link_eef` to 0.01 mm / 0.000° on the lab arm (`2e774b4`).

**Residual error budget (~7 mm observed).** The red-team audit gives two mechanisms of the right size:

| Source | Size | Evidence | Status |
|---|---|---|---|
| F7: Stage A assumed exactly at `HOME_Q`; joints not recorded | 0.5° joint error ⇒ ~6 mm (p95 ~13 mm) at 0.35 m | T PR #6 report (head `9112847`) | Open: record `q` in `register_board` |
| F8: a world→table error cancels at Home but not away from it | wrist vs fixed cameras ~3 mm (p95 ~6 mm) on the same block | T PR #6 report | Open, by design |
| v5 mount reproduced with v5 inputs | 2.6 mm / 0.57° | `2e774b4` | Explains the CAD-vs-measured gap |
| Oblique depth bias (fixed cameras) | +4.8 / +6.8 mm normal to the board | `P@308f663:versions/v3/docs/FAULT_MATRIX.md:42` | Open |

These are not independent and I have not separated them on data yet. The 4 Dec trials are designed to do that.

## 7. Planned validation, 4 Dec (not yet run)

Ground truth: a caliper-checked stop jig if one has been printed, otherwise a 1:1 paper template with a 100.0 mm check bar (verify the print scale with the caliper before use). Printed blocks 75 × 25 × 15 mm.

| Step | Arm pose | Measure | Pass |
|---|---|---|---|
| 1 | Home | Each block at 0 / 30 / 45 / 60 / 90° pockets, ≥ 5 placements each; WP3 pose vs jig pose | XY ≤ 3 mm, yaw ≤ 2° (TR-1, TR-3) |
| 2 | J2 +13° (the 2 Dec pose) and two other poses | Same blocks, unchanged | shift vs step 1 ≤ 3 mm |
| 3 | Re-run Stage A with joints recorded | Repeat step 2 | quantifies F7 |
| 4 | Stack of 2 and 3 blocks, caliper height | top-face z | \|Δz\| ≤ 2 mm (TR-2) |
| 5 | Arm occludes a block for ≥ 10 s | track state | stays `STALE`, never removed (TR-7) |

Record every miss with its frame and add it as a regression test before anything else (`P@308f663:versions/v3/docs/THURSDAY_PREDICTIONS.md:62`).

## 8. Lessons

1. **Synthetic soundness and physical accuracy are different claims.** Report them in separate rows.
2. **Write down which TF edges are dynamic** in the interface spec, not only frame names.
3. **Every calibration artefact needs the robot state it was taken in.**
4. **A test must move the arm.** A replay with joint states, or a fake-hardware run with a moving wrist, would have shown this before the lab. No recorded bag has joint states yet (`T@739d23a:ARCHITECTURE_AND_CALIBRATION.md:279`).
