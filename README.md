# WP3 · Block perception for the xArm 6

I work on perception for Lancaster’s ENGR7001 Project 7. The wrist camera looks down at the blocks. Two fixed cameras help me check where one block ends and the next starts. For the xArm 6 digital twin I need each block’s position, angle and size, and a way to flag what I can’t see.

[![Side, wrist and tripod views alongside a tower model that remembers the first two gaps and checks the new positions on top](media/tower-memory.gif)](docs/TOWER.md)

Replay of the 17 December game.

[All six pulls · 41-second GIF](docs/TOWER.md) · [Full resolution MP4](media/tower-memory.mp4) · [Digital twin](#the-same-three-blocks-from-two-angles) · [Run the example](#run-the-synthetic-demo) · [Results](docs/RESULTS.md) · [Where it fails](docs/FAILURES.md)

## The same three blocks from two angles

I used a 12 November lab recording for these views. The dots show the table and blocks in 3D, with the colour reconstructed offline. The orange boxes show where the detector put each block.

**Front view** · The xArm 6 is shown in its home pose for reference.

[![Front view of the xArm 6 above the recorded point cloud. Orange boxes mark B01, B02 and B03 around the calibration board.](media/wp3-twin-front.png)](media/wp3-twin-front.png)

[![Top view of the same point cloud. B03 is on the left, B01 on the right and B02 sits at an angle below the checkerboard.](media/wp3-twin-top.png)](media/wp3-twin-top.png)

The positions are relative to the table. I still need to check the alignment with the robot base before using them for a pick. [What goes to the twin](docs/TEAMMATES.md)

## What the cameras measured

- **Live lab run.** With the blocks still and the arm simulated, the same four IDs lasted [30 minutes](docs/RESULTS.md#camera-timing-and-scene-timing). The views still disagreed by about 27 mm. Before I’d use a position for a pick, I’d check it against a separate measurement in the robot’s frame.
- **Recording.** The earlier detector counted [three touching blocks in 135 of 141 frames](docs/RESULTS.md#front-page-results) and was unsure in the other six. I used that clip for tuning. [Watch a separate stationary replay](docs/RESULTS.md#three-touching-blocks).
- **Software test.** The twin received [all 25 active observations](docs/RESULTS.md#front-page-results). We still need to measure how old a position is when the controller actually uses it.

## Tower tracker · offline development on one recorded game

If I add a block on top and keep its old position as well, I’ve counted it twice. The hard part is working out which position to clear.

For the [tower replay](docs/TOWER.md) I start with a full set and keep track of what’s in the tower, in the hand and on the table. The tracker uses saved detections and changes in the side views to work out which slot emptied.

Its first choice matched [all six reference labels](docs/TOWER.md#which-source-ranked-first) on the game used for development. Choosing the slot with the biggest image change matched three. There’s no separate human move log for this game, and the last release is unclear. In a [separate simulation](docs/TOWER.md#how-often-did-it-answer-on-new-simulated-moves) the tracker left over half the single pulls unanswered. The tower replay runs separately from the demo.

[What goes to the twin](docs/TEAMMATES.md) · [How it works](docs/HOW_IT_WORKS.md) · [Which version to run](versions/README.md) · [C++ build](docs/CPP.md) · [Changelog](CHANGELOG.md) · [All guides](docs/README.md)
