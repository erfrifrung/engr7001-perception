# From a camera image to an obstacle

![Two simulated blocks touching, seen in colour, as table points and in a height cross-section](../media/wp3-synthetic-point-clouds.png)

The height profile across these two blocks is almost flat. To find the left block, the detector has to decide whether the line through the middle is a real join.

## 1. Choose the images

[The ROS 2 node](../versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py#L980-L1060) pairs colour with depth for each camera. When a fresh wrist image arrives, the node looks for the closest fixed-camera timestamps in its buffer. An older image may match better than the latest one.

The [launch file](../versions/v3/ros2_ws/src/wp3_live_perception/launch/wp3_live.launch.py#L51) allows 70 ms between views, while the [configuration class](../versions/v3/wp3_live/config.py#L103-L104) defaults to 80 ms. The cameras can still expose at different times.

[The wrist check](../versions/v3/wp3_live/dwell_gate.py#L66-L122) uses joint motion, camera rotation and image sharpness. If it fails, [the selection rule](../versions/v3/wp3_live/policies.py#L252-L278) prefers a usable fixed view. A lone wrist view can carry a warning, although the rotation check can pass with fewer than three gyroscope samples.

## 2. Locate the table

[Registration](../versions/v3/scripts/register_board.py#L91-L147) uses the corners of a printed board to place each camera relative to the table. The twin relates that table to the robot using measured corner touches. If one step uses the top of the board and the other uses the bare table, the board thickness shifts every height.

[The geometry code](../versions/v3/wp3_live/geometry_cache.py#L578-L699) converts each depth pixel into a point in table coordinates and crops the points to the workspace. It can also [exclude points on the arm](../versions/v3/wp3_live/policies.py#L794-L802).

## 3. Fit a block

[The height map](../versions/v3/wp3_live/heightmap_core.py#L56-L134) keeps the highest point in each [2 mm square](../versions/v3/wp3_live/config.py#L64). Neighbouring squares near the expected top height form a patch. In this example, one patch can span both blocks.

[The fitter](../versions/v3/wp3_live/proposals.py#L151-L287) tries rectangles at several angles and checks their size and coverage. The rectangle centre gives the horizontal position. Subtracting half the block thickness from the top height gives the centre height. The long edge gives the angle seen from above, or yaw. A square has no unique long edge.

## 4. Check the join

When one block cannot explain the patch, the detector [compares possible layouts](../versions/v3/wp3_live/proposals.py#L786). A visible step in depth can confirm a cut. On level tops, a colour line alone can be misleading, as the [painted stripe example](../README.md#run-the-synthetic-demo) shows.

The [second-view method](../versions/v3/wp3_live/policies.py#L405-L466) checks whether [a fixed camera](../versions/v3/wp3_live/side_verifier.py#L134-L215) also sees a change at the exposed end. If the evidence is insufficient, the detector can report one unresolved group instead of publishing individual positions.

## 5. Update the twin

[The tracker](../versions/v3/wp3_live/fusion_tracker.py#L236-L420) matches the left block to its previous observation. When the block disappears, its ID can persist while the time of its last sighting stays fixed. [By default](../versions/v3/wp3_live/config.py#L177-L180), three consecutive decisions that its footprint is empty, or more than 60 seconds unseen, can retire the track. Several decisions can use the same image.

[The scene message](../versions/v3/wp3_live/contract.py#L38-L81) reports table coordinates, the source of the size estimate, the observation time and which coordinates are usable. A failed wrist check invalidates height, although a missing check can pass. The robot-base field stays empty.

The [bridge](WP3_TWIN_CONTRACT_AND_QUICKSTART.md) adds the block as an obstacle in MoveIt, the motion planner. An older observation can still be useful for avoiding a possible obstacle. Using that position for a pick requires [independent checks of its error and age](RESULTS.md).
