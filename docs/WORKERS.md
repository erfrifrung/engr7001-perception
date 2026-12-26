# What happens when a frame is late?

The default is to process the scene in order. The [live node](../versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py#L81-L85) also has two optional workers. Turning both on stops startup.

| Choice | What changes |
|---|---|
| Serial | Keep both worker options off. Use this as the comparison. |
| `shm_tick` | The [earlier worker](../versions/v3/wp3_live/shm_tick.py) sends a scene through shared memory to a separate process. |
| `WP3_ASYNC_TICK=1` | The [alternative worker](../versions/v3/wp3_live/async_tick.py) reads the selected camera slots directly while the node finishes the previous result. |

## What gets checked

The alternative worker needs the C++ camera input and access to its shared memory. [Startup checks](../versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py#L772-L810) keep the serial path for incompatible in-process display or detection options. Calibration checks, when enabled, run inline. The worker does not render the overlay.

Suppose a fresh wrist image arrives with an old depth map. Looking at the newest timestamp would miss the delay. The [result check](../versions/v3/wp3_live/async_tick.py#L217-L278) checks every selected colour and depth timestamp, including the primary exposure. It also checks that the job, camera process and calibration still match. A paused camera clock cannot hide a long wait for a reply.

The node [checks again before publishing](../versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py#L1507-L1522). If a frame expires while building the scene, the tracker may already have used it. The node withholds that scene. The [receiver still needs its own expiry check](TEAMMATES.md#how-old-is-the-observation). Silence leaves the last message in the receiver.

If the worker stops or times out, the [fallback](../versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py#L911-L947) drops the pending work and returns to serial processing. Check the active path in the log before comparing timings. [Stage timings](../versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py#L1210-L1237) on `/wp3_live/tick_profile` describe processing inside the node. They do not measure when a controller used the data.

## Check without the robot

After [setting up the demo](../README.md#run-the-synthetic-demo), run this from `versions/v3`.

```bash
python3 -m pytest -q -rs tests/test_async_tick.py tests/test_async_tick_guard.py tests/test_async_tick_paths.py tests/test_ingest_health_11dec.py
```

The [synthetic replay](../versions/v3/tests/test_async_tick.py#L295-L339) compares the serial and worker poses and track IDs. The [node tests](../versions/v3/tests/test_async_tick_paths.py) replace ROS with stand-ins. Some cases require Linux shared memory. The [separate ROS test](../versions/v3/tests/test_async_tick_node.py) needs an isolated test domain and explicit opt-in. A pass on synthetic data cannot establish physical timing or pose error.
