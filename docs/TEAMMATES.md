# From WP3 cameras to the twin and controller

**Hazem and Ant, the main thing I need to check is which position the controller actually reads.** Here’s what the [perception code](../versions/README.md) sends and what happens in [the version of the twin I checked](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/ros/wp3_scene_bridge.py#L193-L253). The [interface agreement](../versions/v3/docs/INTERFACE_SPEC_V1.md) remains a draft. I’d keep a block as an obstacle even when its position is too uncertain for a pick.

## What I send

WP3 [publishes](../versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py#L1509-L1522) one JSON snapshot on [`/wp3_live/scene_observation`](../versions/v3/ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py#L435), as a ROS 2 string.

| Read this | Meaning and recommended handling |
|---|---|
| [Schema, status, frame and calibration](../versions/v3/wp3_live/contract.py#L112-L137) | Expect `wp3_scene_observation_v2.1` and normally [`jenga_table`](../versions/v3/wp3_live/config.py#L124). Reject an unexpected frame or invalid status for targeting. Rebuild associations after a calibration change. A [reset can reuse an ID](../versions/v3/wp3_live/fusion_tracker.py#L179-L183). |
| [Tracks](../versions/v3/wp3_live/contract.py#L38-L82) | Centre and top height use metres. Size uses millimetres. Yaw uses radians. Check the symmetry, validity mask and dimension source. Thickness is configured. The base-frame pose is empty. The twin owns the table-to-base transform. |
| [Ambiguous groups and slot evidence](../versions/v3/wp3_live/contract.py#L84-L110) | A joined patch may remain unresolved. Missing evidence cannot establish free space. The separate [tower experiment](TOWER.md) does not feed this channel. |

## How old is the observation?

Measure **at use** on the same clock. Subtract the track’s `observation_stamp_ns` from the current ROS time in nanoseconds, then divide by one million for milliseconds. A held track keeps [its older stamp](../versions/v3/wp3_live/fusion_tracker.py#L368-L386). The enclosing message can be newer. Publication is stamped before serialisation and transport. If [optional reuse](../versions/v3/wp3_live/policies.py#L672-L690) is active, a [cache hit can carry earlier geometry under a new timestamp](../versions/v3/wp3_live/temporal_cache.py#L272-L294). Check `evidence.temporal_cache_hit`.

The [stationary lab soak](RESULTS.md#camera-timing-and-scene-timing) had a camera-to-publication p95 of 129 ms. That excludes receipt, planning and controller use. The [proposed 150 ms limit](../versions/v3/docs/INTERFACE_SPEC_V1.md#L82) remains unsigned. Confirm the applicable endpoint and bound.

In the pinned twin’s JSON mode, the [receipt clock check](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/ros/wp3_link.py#L261-L275) uses the snapshot stamp. The [age limit defaults to off](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/ros/wp3_scene_bridge.py#L354-L365) in the receiver’s argument parser. An [unknown age raises a warning and can still pass](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/ros/wp3_scene_bridge.py#L208-L221). Check the active launcher and mode before relying on a guard.

## When to withhold a target

- Withhold on silence, missing or inconsistent time, new calibration, an unqualified view, an invalid required component, reused geometry without a known original time or age beyond the agreed limit.
- Require a confirmed, fresh, unambiguous `MEASURED` track with `snapshot_commit_eligible` and suitable geometry. [How eligibility is set](../versions/v3/wp3_live/fusion_tracker.py#L329-L365). An eligible bit alone cannot check the calibration or the controller’s clock.
- A `DISPLACED` or identity-ambiguous observation can still be an obstacle. A retained `OCCLUDED` or `STALE` record is a reminder to check, with no new pose. The [bridge distinguishes these states](https://github.com/erfrifrung/engr7001-digital-twin/blob/e46ad919fa4adc23fa82643c9e2a1e7fa5dc0415/ros/wp3_scene_bridge.py#L222-L253). Keep target withdrawal separate from obstacle deletion.

## When one block loses a side view

Keep two blocks still. Take away the side evidence for the second block for one update, then put it back. Both IDs can stay the same while the list of eligible targets changes twice.

I passed [synthetic fits](evidence/target-changes.csv) straight into the [V3 tracker](../versions/v3/wp3_live/fusion_tracker.py#L329-L365). In [all 12 layouts with this dropout](evidence/layout-check.csv), the list changed twice with no ID changes. The other block stayed eligible in the example. The test bypassed the cameras and ROS. It didn’t run WP5.

I’d repeat that input at the receiver and log whether work on the unaffected block restarts. Check that the other block can still be kept as an obstacle when its target is withdrawn.

## What WP3 needs back

**Hazem (WP2)** · Which twin revision and input mode are you running? Can you confirm the clock, age check and where you’ve set zero height on the board? Log receipt, application, reset and obstacle retention on a good snapshot, a stale one, a camera loss and a changed calibration.

**Ant (WP5)** · Do you read the WP3 message directly or the MoveIt copy? Where can I withdraw a target? Let’s agree the position, angle and age limits at that point and log each acceptance or refusal with the time, track ID and calibration version.

**First test together** · Keep the robot disconnected. Send a valid target, then withdraw it. Check a missing timestamp and a fresh message carrying an old track. Arrange independent position and orientation measurements before claiming physical performance.
