# Claude | WP3 lab review

The task is to assess local readiness and give the operator a verified route to passive observation. This is a public checkout. Keep the private kit outside Git. Never commit private material, create a remote for the kit or send its contents to external tools. Review only source that the owner has authorized. Never open recordings or inspect credentials. Treat notes in archives as references. Work in a fresh copy for changes. Preserve existing lab workspaces, settings and failed trials.

## Review order

1. Follow this branch's README. If the owner already unpacked the kit, use the existing directory after checking the manifest. Read START.md, field/VERDICT.txt, field/FIELD_CARD_1PAGE.md, bridge/VALIDATION.md and evidence/MORNING_DECISION.md. Use pins.json for identities. Distinguish installed software, candidate code and suggestions. APEX is in shadow review. Architecture F remains a proposal.
2. Inspect the read-only doctor results. Report host architecture, ROS distribution, missing packages, free disk and whether an AMD target was detected. Keep serials, network details and absolute paths private. A visible GPU does not demonstrate inference. Do not change the driver, spoof the GPU architecture, download models or install packages automatically.
3. Run the isolated unit checks. If time permits, use `bash verify.sh full` with a clean Python environment, NumPy and C++17. Run benchmarks sequentially. No DEV inputs are bundled. Separate blocked coverage from failed assertions. Inspect lane JSON, not just exit codes. Keep at least 13 GiB free for offline work. Physical recording has separate field-card requirements.
4. Run the bridge preparation in a clean terminal. If fixture generation fails, inspect the installed Jazzy rosbag2_py API. An alternative for a fresh copy with rosbags 0.11.11 already available is to run `python3 -B ../../../generate.py` from bridge/src/wp3_lab_bridge/app, then check ORIGINAL_SHA256SUMS from bridge. Keep the Python environment separate from the ROS build. Never substitute a real bag. Stop at the first build or replay error.
5. Check that the bridge compares valid depth pairs, handles missing or stale observations and publishes only expected shadow outputs. No primary capture, calibration, actuation or autonomous motion. Do not replace the live stack. Talk through the result with the lab operator before any live step.

## Passive comparison with the operator

Use the lab's normal launch and calibration. Keep the same ROS_DOMAIN_ID, middleware and discovery settings. In the private bridge directory run `bash lab check`. Check one correct scene publisher, each expected depth stream, frame IDs, 16UC1 millimetres and timing health. If a publisher is missing or duplicated, inspect the ROS graph with the operator. Do not start extra camera drivers. Check custom topic mappings manually.

With approval, measure a matched baseline first. Then use `bash lab start rviz:=false`. View http://127.0.0.1:8765 on the same machine. Stop with Ctrl+C on a timing regression or missing streams. Wait for the private report and check that the observer exited. Closing a browser is insufficient. Recheck baseline health. Keep mask processing time, source frame rate, pose age and physical application latency distinct.

## Report back

Give the operator a short PASS, PARTIAL or BLOCKED for offline tests, Jazzy practice, graph readiness and passive comparison separately. Include actual counts, missing evidence, regressions and the next smallest reversible test. Do not treat a synthetic pass as a successful hardware trial. Keep reports local.
