# Ethics, privacy, security and safety: WP3 perception and the WP3–twin seam

Author: Shadi (WP3). 3 Dec 2026. Citation format as in [REQUIREMENTS_MATRIX.md](REQUIREMENTS_MATRIX.md).

**Scope and honesty note.** This is an engineering student's assessment for a university lab cell, not legal advice and not a conformity assessment. Standard editions and clause references below are from my own reading and should be checked against the current published text and the university's data-protection and lab-safety guidance before submission. Where the code does something, I cite it. Where nothing in the code addresses a point, I say so.

---

## 1. Personal data (UK GDPR and the Data Protection Act 2018)

### 1.1 What the cell captures

| Data | Where it is created | Where it is stored | Personal data? |
|---|---|---|---|
| Live RGB-D from three cameras | `start_camera.sh` (wrist, tripod, third) | not stored by default | Yes when a person is in view: hands, sleeves, rings or tattoos, and faces if someone leans into the third camera's field of view |
| WP3 overlay PNGs + `live_predictions.jsonl` | only if `save_dir` is set (`P@308f663:versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py:245-249`); one overlay every 15 epochs (`P@308f663:versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py:765`) | local disk | Yes if a person is in frame |
| Twin demo episodes: RGB JPEG ≤ 15 Hz per camera, joints, F/T, operator intent | opt-in "Record demo" (`T@739d23a:EPISODE_SCHEMA.md:3-4`, `T@739d23a:EPISODE_SCHEMA.md:16`) | `~/twin_recordings/` (`T@739d23a:ros/demo_recorder.py:228`) | Yes: images, and operator intent is a behavioural record of an identifiable operator |
| GUI session recordings (JSONL + CSV, no images) | top-bar Rec (`T@739d23a:gui/twin_media.py:35`) | `~/twin_recordings/` | Pseudonymous at most (no images) |
| rosbag2 recordings | manual `ros2 bag record` | private fixtures, kept out of the repos (`P@308f663:VERIFICATION.md:12`) | Yes if cameras recorded people |
| YOLOE `human_hand` detections | `/wp3_live/gpu_detections` | not stored except in episodes | Derived from images; used for safety slow-down, **not** to identify anyone |

**Special category data.** Hand images are not biometric data under UK GDPR Art. 9 unless they are processed *to uniquely identify* a person. The cell detects "a hand is here" (class + position) and never identifies whose hand, so I treat it as ordinary personal data. That changes if anyone adds hand-based identification or re-uses the footage for it.

### 1.2 Governance I propose (and what the code already does)

| UK GDPR principle | Already in the code | Still to do (owner: WP3 unless stated) |
|---|---|---|
| Lawful basis (Art. 6) | — | Use the university's research basis (normally public task) for lab footage, plus an information sheet and a recorded agreement for anyone recorded. Confirm with the module's ethics process. |
| Transparency (Art. 13) | — | A sign at the cell: "Cameras in use; recording only when the red Rec / Record demo indicator is on." |
| Data minimisation (Art. 5(1)(c)) | Recording is opt-in and local, nothing uploaded (`T@739d23a:EPISODE_SCHEMA.md:3-4`); WP3 writes overlays only with an explicit `save_dir`; lab camera serials were removed from the perception repo when V3 was imported (`64180d0`) | Point the third camera at the table only; crop or mask faces before any footage leaves the lab PC. |
| Storage limitation (Art. 5(1)(e)) | — | Retention schedule (table 1.3). |
| Integrity and confidentiality (Art. 5(1)(f)) | GUI and Etee bridge bind to loopback (`T@739d23a:ros/etee_bridge.py:31-32`, `T@739d23a:gui/twin_gui_server.py:590-601`); weights and bags are not committed (`T@739d23a:ARCHITECTURE_AND_CALIBRATION.md:310-311`) | Full-disk encryption on the lab PC and any laptop that holds episodes. |
| DPIA (Art. 35) | — | Do a DPIA *screening* with the supervisor: video of people + novel technology. A full DPIA is probably not required for a small consenting lab group, but the screening should be on file. |
| Accountability | Episode `meta.json` records start/stop and calibration epoch (`T@739d23a:EPISODE_SCHEMA.md:8-9`) | Keep a simple register: episode id, date, who was in view, consent reference, deletion date. |

### 1.3 Retention and cloud / Drive handling

| Item | Keep for | Where | Rule |
|---|---|---|---|
| Raw episodes and bags with people in view | until marks are confirmed, then delete (proposed: end of the assessment period) | lab PC, encrypted; university-managed Google Drive or OneDrive if shared | Never on personal cloud accounts; share with named team members only, not "anyone with the link" |
| Anonymised derivatives (masked frames, metrics, figures) | indefinitely | Git repos, report | No faces, no names in file names |
| Calibration files | while the rig exists | lab PC | No personal data |
| AI coding sessions (cloud) | per provider policy | provider | Do not upload footage or bags into AI tools or cloud containers; code and synthetic data only. The bags in this project were already "held separately" from the repos (`P@308f663:VERIFICATION.md:12`). |

### 1.4 Minor information-disclosure findings

- `T@739d23a:WP3_HANDOFF.md:11-13` lists the three cameras' serial numbers, which the perception repo deliberately removed (`64180d0`). Low risk; recommend replacing with `<WRIST_SERIAL>` placeholders in the twin repo.
- `T@739d23a:README.md:38` and `T@739d23a:README.md:46` give the lab PC's user name and private IP addresses. Private-range addresses are low risk; keep the repo private or genericise them.

### 1.5 Academic integrity

Most commits in both repos carry an AI co-author trailer (for example `6ab8080`, `2e774b4`). The portfolio should state plainly which parts were AI-assisted and what I checked myself, following the module's AI-use policy. The decision log records my reasoning and the evidence I relied on, which is the part I can defend in the viva.

---

## 2. Security: ROS 2 domain 67 threat model

### 2.1 Assets and trust boundary

The safety-relevant ROS topics are `/wp3_live/scene_observation` (what MoveIt treats as obstacles), `/tf_static` (camera and table frames), `/twin/cmd_vel`, `/twin/motion_request` and `/twin/touch_off_lease` (motion). Everything runs on domain 67 (`P@308f663:versions/v3/scripts/launch_live.sh:121`, `T@739d23a:twin.sh:154`). **No SROS 2 / DDS-Security is configured in either repository** (no keystore, enclave or `ROS_SECURITY_*` anywhere). On DDS, any process that joins the domain can publish any topic.

Discovery scope matters more than the domain number. WP3's scripts default to `LOCALHOST` (`P@308f663:versions/v3/scripts/lab_env.sh:4-5`, `P@308f663:versions/v3/scripts/launch_live.sh:122`), and the interface spec says all M1 nodes run on one host (`P@308f663:versions/v3/docs/INTERFACE_SPEC_V1.md:13`). **But `twin.sh` switches discovery to `SUBNET` in `--real` and `--live` modes** (`T@739d23a:twin.sh:158`), and `launch_live.sh` keeps an inherited value. So in exactly the modes where the real arm moves, any machine on the lab subnet using domain 67 can discover and talk to the graph. This is the most important security finding in this document.

### 2.2 STRIDE table

| Threat | Example on this cell | Existing control (cited) | Residual risk | Recommendation |
|---|---|---|---|---|
| **Spoofing** a motion request | A laptop on the subnet publishes `/twin/motion_request` with `"source": "gui"` | `source` is a label, not authentication (`T@739d23a:ARCHITECTURE_AND_CALIBRATION.md:98-99`); requests need `approval: "YES"`, a fresh `stamp_wall` (≤ 2 s), unseen id, no operator input, sane goal (`T@739d23a:ARCHITECTURE_AND_CALIBRATION.md:87-96`); single-use confirm token for the hold node (`T@739d23a:twin.sh:250`) | **High** with SUBNET discovery: the YES string is not a secret | Keep `LOCALHOST` in real/live mode unless a second host is agreed (spec D1); later, SROS 2 with an enclave for `etee_hold` |
| **Spoofing** perception | Fake `/wp3_live/scene_observation` with no blocks, or a fake `/wp3_live/health` "ok" | Bridge ignores non-`ok`, holds removals while WP3 is blind (`P@308f663:versions/v3/docs/FAULT_MATRIX.md:14-18`); retired-only-when-seen-empty in WP3 | Medium: a well-formed fake `ok` snapshot can remove obstacles | LOCALHOST; publisher-node check in the bridge (`get_publishers_info_by_topic`) |
| **Tampering** with calibration | A second `/tf_static` publisher moves a camera | New `calibration_epoch` on change, plane check rejects > 6° / > 15 mm (`P@308f663:versions/v3/docs/FAULT_MATRIX.md:19`, `P@308f663:versions/v3/wp3_live/calib_check.py:86-89`); `twin.sh` refuses a second camera-position publisher (`T@739d23a:twin.sh:338-342`) | Medium: slides and pans pass the plane check (audit F10) | Session-start drift check every session (`P@308f663:versions/v3/docs/FAULT_MATRIX.md:40`) |
| **Repudiation** | Who commanded a motion? | `/twin/motion_result` lifecycle; episodes separate intent from accepted command (`T@739d23a:EPISODE_SCHEMA.md:20-22`) | Low | Log `motion_request` publisher GIDs |
| **Information disclosure** | Camera MJPEG streams read from another host | GUI on `127.0.0.1`, Origin and Host checked, 403 tested (`T@739d23a:docs/MERGE_REPORT_v8_2.md:64`); rosbridge off by default (`T@739d23a:ARCHITECTURE_AND_CALIBRATION.md:41-44`) | Low on loopback; image topics are still on DDS | Same as above |
| **Denial of service** | Flooding topics; a zombie calibration wizard holding the lease | `/twin/cmd_vel` 0.3 s timeout stops the arm (`T@739d23a:INTERFACE.md:16`); wizard gets `PR_SET_PDEATHSIG` (`T@739d23a:ros/calib_launcher.py:83`); lease TTL 3 s, max 90 s (`T@739d23a:ros/envelope_protection.py:330-331`) | Low for safety (fails stopped) | — |
| **Elevation of privilege** | Remote Etee input | Bridge binds loopback, non-loopback needs an allow-list, lines capped at 1024 B (`T@739d23a:ros/etee_bridge.py:31-32`); SSH tunnel recommended (`T@739d23a:README.md:35-39`) | Low | — |

Replay runs are already isolated on domain 97 with LOCALHOST discovery (`T@739d23a:twin.sh:150-152`), which is the right pattern for every non-real run.

---

## 3. Safety and compliance table

| Standard / licence | What it asks (summary) | How the cell relates | Evidence | Gap / action |
|---|---|---|---|---|
| **ISO 10218-1 / -2** (industrial robot and robot-system safety; 2025 editions supersede 2011, verify) | Risk assessment, protective stops, speed limits, safety-rated functions for the robot and the integrated cell | xArm 6 provides the robot-level functions. The cell adds software limits: one motion authority, fence, 0.3 s timeout, 100 ms joint-stall stop, F/T stop 12 N (2.5 N during touch-off) | `T@739d23a:ARCHITECTURE_AND_CALIBRATION.md:33-38`, `T@739d23a:ros/etee_hold.py:2078`, `T@739d23a:ros/etee_hold.py:476` | These software limits are **not safety-rated** (no PL/SIL claim). The physical E-stop and a present supervisor remain the safety functions. Write the cell risk assessment with the supervisor. |
| **ISO/TS 15066** (collaborative operation; content now folded into ISO 10218-2:2025, verify) | Speed and separation monitoring, or power and force limiting with body-region limits | The YOLOE hand slow-down (0.35×) and the proposed distance ramp / CBF (T PR #1) look like speed and separation monitoring, but run on non-safety-rated cameras and a learned detector | `T@739d23a:ros/envelope_protection.py:442-462`; T PR #1 (`T@ae9121b:ros/envelope_protection.py:518-519`) | **Must not be presented as SSM.** It is an advisory comfort and risk-reduction layer. Real-arm speeds stay at the 10–30 mm/s defaults (`T@739d23a:README.md:87`); people keep hands out of the cell while the arm is armed. |
| **IEC 60825-1** (laser product safety) | Laser class and labelling | D435 / D435i IR projectors are declared Class 1 by the manufacturer (verify on the current datasheet) | Hardware: `T@739d23a:WP3_HANDOFF.md:11-13` | Keep the manufacturer labelling; do not modify the projector; no action beyond noting the class in the risk assessment. |
| **AGPL-3.0** (Ultralytics YOLOE) | If you convey a covered work, or let users interact with a modified version over a network, you must offer its complete corresponding source under AGPL-3.0 | YOLOE is optional and advisory; weights are fetched to `~/wp3_models`, never committed, with the licence written into the manifest; the loader refuses weights without a manifest | `P@308f663:versions/v3/scripts/prepare_yoloe_rocm.py:91`, `P@308f663:versions/v3/wp3_live/gpu_object_detector.py:143-160`, `T@739d23a:docs/YOLOE_ROCM_INTEGRATION_PLAN.md:131` | **Neither repo has a LICENSE file.** Before the code or a demo leaves the university, choose a licence compatible with AGPL-3.0 for the modules that import Ultralytics, or keep the geometry-only path as the shipped default (it already is: `5fc2074`). Commercial use would need an Ultralytics enterprise licence. |
| Twin third-party web assets | MIT, Apache-2.0, BSD-3-Clause, SIL OFL 1.1 | Vendored offline with versions and SHA-256 | `T@739d23a:THIRD_PARTY_NOTICES.md:3-8` | Compatible; keep the notices file. |
| NVIDIA licensing (FoundationPose and CUDA-only stacks) | Vendor licence terms | Not used; the target GPU is AMD and the rule is "no CUDA-only extensions" | `T@739d23a:docs/YOLOE_ROCM_INTEGRATION_PLAN.md:128` | Comparison belongs in the concept decision matrix, not here. |

## 4. Commercial and product-safety constraints (for the requirements matrix)

1. Learned components never delete an obstacle or raise speed (TR-15). This keeps the safety argument on geometry that can be tested.
2. Any default-off feature in the open PRs (F/T gravity compensation, hand-clearance ramp / CBF) needs a supervised real-arm test before it is switched on, as their PR bodies already say.
3. A product version would need safety-rated sensing (for example a safety laser scanner) for any collaborative claim. The RealSense cameras cannot carry that role.
