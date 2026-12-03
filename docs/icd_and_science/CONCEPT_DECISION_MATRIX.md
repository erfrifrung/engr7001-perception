# Concept decision matrix: camera count and perception pipeline

| | |
|---|---|
| Revision | 1, 3 Dec 2026 |
| Evidence base | `engr7001-perception` `v4-gpu-twin-v6` @ `308f663`; `engr7001-digital-twin` `main` @ `739d23a`; `docs/icd_and_science/error_budget_model.py` (this folder) |
| Scores and totals | computed by `decision_matrix.py`; `decision_matrix_results.json`; tested by `test_decision_matrix.py` |
| Requirements scored against | XY ≤ 3 mm, Z ≤ 2 mm, yaw ≤ 2° (`versions/v3/docs/INTERFACE_SPEC_V1.md:69-70`); WP5 freshness `age ≤ 150 ms` (proposed, `INTERFACE_SPEC_V1.md:82`) |

Scores run 1 (worst) to 5 (best). A score is only as strong as the evidence cell next to it. **"Not measured"** marks scores taken from datasheets or the model rather than from our own runs.

## 1. Criteria and weights

| Criterion | Weight | Why this weight |
|---|---|---|
| Accuracy / wrong-pose safety | 0.30 | A wrong pose sent as a target or a missing obstacle is the hazard the whole WP3 contract is built around (`INTERFACE_SPEC_V1.md` §5). Scored on wrong poses first, coverage second. |
| Latency vs the 150 ms age bound | 0.20 | Capture → bridge p50 is already 110–150 ms, most of it USB/driver receive lag (`versions/v3/docs/THURSDAY_PREDICTIONS.md:40-41`), so compute headroom is small. |
| Occlusion resilience | 0.15 | The arm covers the tower during every grasp; the wrist view is disqualified while the arm moves (`versions/v3/wp3_live/policies.py:128,137-147`). |
| BOM cost per cell | 0.10 | Commercial transfer is a stated constraint, but a lab cell is not cost-critical. |
| GPU energy | 0.10 | Continuous 15 Hz operation; matters for the commercial case and thermals of the lab desktop. |
| Licensing | 0.10 | AGPL-3.0 network-use obligations and NVIDIA non-commercial terms constrain any product or spin-out. |
| Integration maturity / risk | 0.05 | What already runs end to end in `twin.sh --live`. |

## 2. Two vs three cameras

| Criterion | 2 cameras (wrist + tripod) | Evidence | 3 cameras (+ third) | Evidence |
|---|---|---|---|---|
| Accuracy | 3 | Heightmap and free test come from the primary view only (`policies.py:652,1018`). With the arm moving, the only geometry is the oblique tripod (`side_only`, `policies.py:144-145`), whose depth plane was 4.6–4.9° off its calibration (`versions/v3/wp3_live/calib_check.py:80-82`); the model shows the 7.5 mm free threshold is exceeded beyond 93 mm from the pivot (`error_budget_results.json` `free_space`). | 4 | The third view adds seam checks / V3 cuts (`versions/v3/scripts/launch_live.sh:17`, `cut_status` `live_node.py:672`) and a second fixed plane check. It is itself oblique (0.81 m, 40.6°, twin `ros/fixtures/third_cam_lab_20261126.json`), so per-pixel σz is 1.55 mm (`error_budget_results.json` `sigma_z_mm`). It does not remove the free-space hazard by itself, because heights are not fused across views. |
| Latency | 5 | — | 4 | Each RealSense driver with `align_depth=true` costs 15.7–17.7 % of a core vs 5.4–6.2 % without (`THURSDAY_PREDICTIONS.md:56`); the third adds one more decode/align and a cross-view skew gate. Not measured as end-to-end age. |
| Occlusion | 2 | Arm over the tower leaves one oblique view; 12 Nov bag: dual view fell from 12/47 to 2/54 epochs when the tripod was rejected (`versions/v3/README.md:17`). | 4 | Two independent fixed views; 3-camera stitched cloud for the twin (`5fc2074`, `T:ARCHITECTURE_AND_CALIBRATION.md:22`). |
| Cost | 5 | 2 × D435 | 3 | + 1 camera, mount, USB 3 port. RS UK lists the D435 at £408.29 ex VAT, back-ordered; CDW lists the D435i as discontinued on 8 Oct 2025 (both read 3 Dec 2026). |
| Energy | 5 | no GPU needed | 4 | more CPU (above); no GPU needed |
| Licence | 5 | — | 5 | — |
| Maturity | 5 | M1 default | 3 | third is off unless `--third-ns` is passed (`launch_live.sh:56,159`); third-camera calibration poses `sim_validated_not_physically_reviewed` (`T:ARCHITECTURE_AND_CALIBRATION.md:195`) |
| **Total** | **3.95** | | **3.95** | |

**Result: a tie at the baseline weights.** `decision_matrix.py` finds the break-even occlusion weight at exactly 0.15 (`camera_breakeven_occlusion_weight`): any weight on occlusion above 0.15, or on cost below 0.10, picks three cameras. Weight perturbation (Dirichlet, K = 50) splits 50 / 50.

**Recommendation: keep three cameras, conditional on one code change.** The tie means the decision rests on whether the third camera's occlusion benefit reaches the safety contract. Today it mostly does not: the free-space test uses the primary view's heightmap only. If the free test is changed to require agreement from a view whose plane check is `ok` (ICD §8 item 1), the third camera becomes the view that can veto a false "free" while the arm hides the wrist, and the accuracy score for three cameras rises to 5 (total 4.25). Without that change, two cameras are as good on these weights and cheaper.

## 3. Pipeline options

| Criterion | CPU geometry (V2 tuned) | V3 region solver | ROCm YOLOE-26s-seg | FoundationPose |
|---|---|---|---|---|
| **Accuracy** | **4.** 0 wrong poses (5 mm / 5° / 3 mm Z) on 168 synthetic scenes × 3 rounds; coverage 86/312 blocks (cov5 0.276) (`THURSDAY_PREDICTIONS.md:51,54`). Low coverage is safe (abstains) but limits throughput. | **5.** 0 wrong poses on the same set; coverage 190/312 (cov5 0.609), `adaptive` identical (`THURSDAY_PREDICTIONS.md:52-54`). | **2.** Not a pose estimator: masks only, `advisory_only: true` (`versions/v3/wp3_live/gpu_object_detector.py:853`), never inserted into MoveIt (`T:ros/wp3_scene_bridge.py:210`). Its role is semantic (hand, arm), not block pose. No accuracy measured on our blocks. | **2.** Model-based 6D pose needs a CAD model (a 75×25×15 mm cuboid is trivial to supply) (`NVlabs/FoundationPose` README). But identical 180°-symmetric cuboids give it the same yaw and identity ambiguity our tracker already handles, and it was never run on our data. **Not measured.** |
| **Latency** | **5.** p50 / p95 33.0 / 41.6 ms, one Ryzen 5 5600 core (`THURSDAY_PREDICTIONS.md:51`); bag replay p50 5.4–11.6 ms (`:55`). | **3.** p50 / p95 68.6 / 114.9 ms, max 172.8 ms; 54 % of frames over 66.7 ms (`:52`). At a 45 ms budget `prove` times out on 150/168 regions (`versions/v3/docs/LAB_RUNBOOK.md:76`). | **2.** Runs asynchronously, but ROCm latency on the RX 7650 GRE is **not measured** ("pending lab", `T:ARCHITECTURE_AND_CALIBRATION.md:22`). The ~2.5–4 ms MIGraphX figure in `T:docs/YOLOE_ROCM_INTEGRATION_PLAN.md:112` is a projection. | **1.** Render-and-compare refinement per object per frame; no number on our hardware. Scored on the architecture only. |
| **Occlusion** | **2.** Abstains under occlusion; relies on tracker holds (`STALE`) | **3.** Adds view carving of UNKNOWN cells and robot capsules as unknown (`versions/v3/wp3_live/config.py:176-178`) | **3.** Can label the arm/hand so they are not mistaken for blocks; multi-view mask fusion (`308f663`, PR #4) | **3.** Tracking mode survives partial occlusion in its published benchmarks; not tested here |
| **Cost / cell** | **5.** CPU only | **5.** CPU only | **4.** Uses the existing Radeon RX 7650 GRE (`versions/v3/scripts/prepare_yoloe_rocm.py:4`) | **1.** CUDA-only build (PyTorch CUDA, NVDiffRast, PyTorch3D; README install steps 2-3): needs an NVIDIA GPU added to an AMD cell |
| **GPU energy** | **5.** none | **5.** none | **2.** RX 7650 GRE rated 170 W (TechPowerUp spec page, read 3 Dec 2026); actual draw at 15 Hz not measured | **1.** dedicated NVIDIA GPU, render-and-compare per frame |
| **Licence** | **5.** own code | **5.** own code | **2.** Ultralytics is AGPL-3.0, enterprise licence for closed commercial use (`ultralytics/ultralytics` `LICENSE`, README "AGPL-3.0 License" / "Enterprise License"); our manifest records `AGPL-3.0` (`prepare_yoloe_rocm.py:91`). Network use of a modified AGPL program obliges source release. Weights kept out of Git. | **1.** NVIDIA Source Code License: use "non-commercially", defined as "research or evaluation purposes only" (`NVlabs/FoundationPose` `LICENSE` §3.3). Blocks any commercial cell. |
| **Maturity** | **5.** Live M1 default (`config.py:173-174`) | **3.** opt-in (`launch_live.sh:58`, `--v3 on`) | **2.** merged in `308f663`, live only on CPU fallback so far (`308f663` message: "status ok on CPU fallback") | **1.** not integrated |
| **Total** | **4.25** | **4.20** | **2.35** | **1.60** |
| Wins under weight perturbation | 60 % | 40 % | 0 % | 0 % |

### Reading the result

- **CPU geometry and the V3 solver are effectively tied** (4.25 vs 4.20, 60/40 under perturbation). That matches the repository's own choice: V2 is the live M1 default and V3 is opt-in (`config.py:172-174`). The trade is coverage (0.609 vs 0.276) against p95 latency (115 vs 42 ms). Because the end-to-end age p50 is already 110–150 ms, mostly USB receive lag (`THURSDAY_PREDICTIONS.md:40-41`), V3's extra ~70 ms at p95 pushes most targets past a 150 ms bound. Recommendation: keep V2 as the safety baseline; run V3 `adaptive` where a target is needed and the age budget allows, and renegotiate D2 (the 150 ms bound) with WP5 using measured `rx_minus_hdr_ms`.
- **YOLOE is not a competitor to the geometry path; it is a semantic layer.** It loses on every pose criterion by design. Its value is the hand speed cap and keeping the arm out of block hypotheses, so it should be judged by a separate hazard criterion (hand detection recall at distance), which this matrix does not score. Before any commercial use the AGPL-3.0 question must be settled (enterprise licence, or a permissively licensed segmenter).
- **FoundationPose is excluded** on licence (non-commercial only) and hardware (CUDA-only on an AMD cell) before accuracy is even tested. Its one theoretical advantage, full 6D pose, does not apply to planar Jenga blocks whose roll and pitch are always reported invalid by contract (`versions/v3/wp3_live/contract.py:49-50`).

## 4. Error-budget check of the chosen concept (from `error_budget_model.py`)

| Requirement | Wrist at Home (0.45 m, 0°) | Third (0.81 m, 40.6°) | Comment |
|---|---|---|---|
| Z ≤ 2 mm | 0.60 mm RSS | 1.53 mm RSS | dominated by a 0.1 px disparity offset (ASSUMPTION); top-face noise is only 0.05 / 0.35 mm |
| Z with 6 mm uncompensated board | 6.03 mm | 6.19 mm | fails: board thickness must be entered (`register_board.py --board-thickness-mm`) |
| XY ≤ 3 mm | 2.06 mm RSS | 0.58 mm RSS | wrist: TF skew 50 ms at the dwell limit 0.010 rad/s = 1.19 mm, mount rotation 0.2° = 1.57 mm |
| XY with 6 mm board, ray-plane lifting | — | 5.18 mm | fails for any mask lifted to a plane from the third view |
| yaw ≤ 2° | 0.25° (quantisation), 0.50° with 1 mm edge noise | same | passes with margin |

Values from `error_budget_results.json` `budget`. They depend on the ASSUMPTION rows in `error_budget_model.py` (subpixel 0.08 px, disparity offset 0.1 px, mount error 0.2°), which should be replaced by lab measurements.

## 5. Sources outside the repositories (read 3 Dec 2026)

- NVlabs/FoundationPose, `LICENSE` §3.3 and `readme.md` (install and licence sections), `main` branch on GitHub.
- ultralytics/ultralytics, `LICENSE` (GNU AGPL v3) and `README.md` licence section, `main` branch on GitHub.
- TechPowerUp GPU database, "AMD Radeon RX 7650 GRE": TDP 170 W, 8 GB GDDR6, FP16 44.15 TFLOPS. The page marks the card's data as subject to change.
- RS Components UK, RealSense D435 (stock no. 172-0981): £408.29 ex VAT, back order. CDW, D435i (82635D435IDK5P): "discontinued on October 08, 2025".
