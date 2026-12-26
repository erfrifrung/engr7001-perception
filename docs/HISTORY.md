# How it developed

Two touching blocks can produce one continuous surface in a depth image. The first question was where to split it. The next was whether that split was reliable enough to send to the digital twin.

## November 2026 · Finding the join

The [recording tools](../prototypes/WP3-Offline-Analysis-2026-11-12/tools/) let me revisit the same scene from the [wrist camera](../prototypes/WP3-One-Camera-2026-11-18/). Its [height map](../prototypes/WP3-Heightmap-2026-11-18/) showed the top faces clearly, but two level faces could merge into a single patch.

[V1](../versions/v1/) used colour to suggest a join and a side view to check it. [V2](../versions/v2/) compared complete layouts. Adding a [third view](../versions/v2-three-view/) recovered two blocks in a [controlled case](ITERATIONS.md#what-the-evidence-shows) where the extra camera could see the edge. The [next version](../versions/v2-three-view-handoff/) kept that evidence in replay and diagnostics.

I tried a wider search over [possible layouts](../versions/v3/wp3_live/v3_regions.py) in V3. It found more blocks in the synthetic comparison, but the search time varied enough that I kept it optional for live use. I also tried using the measured block width directly. A 25 mm block came out at 30.3–30.7 mm, so I reverted that change. [Decision log, D1 and D4](portfolio_pack/DECISION_LOG_25NOV_3DEC.md#L13-L16)

On 26 November, a check intended to catch a moved camera rejected a valid tripod view. The depth image showed an apparent table tilt of 4.7°, above the 2.5° limit. I changed the check to measure the height offset at the centre of the workspace, warn at 2.5° and reject at 6°. [Decision D11](portfolio_pack/DECISION_LOG_25NOV_3DEC.md#L23) and the [V3.2 replay notes](../versions/v3/README.md) record the change.

## December · Keeping the twin aligned

On 2 December, a 13° change at the second joint shifted the displayed cubes by about 7 cm. The wrist camera was moving with the arm while its transform stayed fixed. I attached the camera frame to the end of the arm and changed how the system selected the latest calibration. [Case study](portfolio_pack/DISCREPANCY_CASE_STUDY_2DEC.md) · [Decision D16](portfolio_pack/DECISION_LOG_25NOV_3DEC.md#L28)

The V4 display combined the camera point clouds. I kept the image model advisory so that geometry still determined the obstacles sent to the twin. See `308f663`, `8c9d4d0` and [decisions D12–D14](portfolio_pack/DECISION_LOG_25NOV_3DEC.md#L24-L26).

On 8 December, the [integration tests](WP3_TWIN_CONTRACT_AND_QUICKSTART.md) checked the handoff to the twin with the 3D display in a separate process. Perception `6a9f57f` and twin `9ca42cc` identify a rebuild reference. The test report does not identify the exact installed binaries.

## 8–11 December · Processing three views

The team kept the [V3.4 experiments](../versions/v3/wp3_live/v34_research.py) separate from the [default configuration](../versions/v3/wp3_live/config.py#L154-L157). They tested depth bias correction, rejection of outlying points, evidence of empty space and smoothing of position and angle.

[C++](CPP.md) took over repeated pixel calculations and added an optional image receiver. The 10 December comparison used `429a704`. Later changes paired the fixed views to the wrist timestamp (`5f3f410`) and updated the foreground more frequently than the background (`9fa5f16`).

The next changes (`bf6c8d1` and `bd1e7c9`) let more work overlap. In a short comparison, the system produced more updates per second but used older pictures. The [30-minute run](RESULTS.md#camera-timing-and-scene-timing) used a simulated arm and stationary blocks. The current [V3 folder](../versions/v3/) includes the later camera health and recovery changes from `c6962bc`. There is no recorded lab run for that exact revision.

## Later December · Offline experiments

The [depth comparison](FAILURES.md#depth-returned-nothing-in-ordinary-scenes) found no fitted blocks on selected steady frames. Starting from a known complete tower, a separate [offline replay](TOWER.md) used changes over time to rank possible gaps. It remains a development result on one recorded game.

The next physical test is to compare the position a controller actually receives with an independently measured block position at the same time and in the same coordinate frame.
