# Three things that went wrong

## The still image missed every gap

**Recording.** The first figure that stood out was [zero false gaps in 337 occupied positions](evidence/hole-totals.csv). On its own that looks good. Then I checked how many actual gaps it found.

[None of the 17 labelled gap observations](evidence/holes.csv). The detector called eight of them wood and gave no answer for the other nine. Those 17 observations cover 15 different positions. Leaving out the provisional label gave the same problem, 0 of 16.

This was a colour test on Free Play and Composite. The test kept the row being checked out of training in both films and supplied the row count and direction. For a game that starts full, I’d [follow the changes](TOWER.md) instead of trying to reconstruct every gap from one picture.

## A moved block became two remembered positions

**Synthetic test and simulation.** Stack three rows of three. Pull a lower block out while it’s hidden, then put it on top. The old memory added the new position and kept the old one.

That gave **ten positions for nine blocks** in [all six tests with supplied fits and all five rendered towers](evidence/before-transfer.csv). A test where nothing moves would miss this completely.

Keep the number of blocks separate from the list of places they could be. Check the hand and table first. If the move leaves one gap, keep one gap and list the possible slots. Wait for two separate signs to agree before naming a hidden slot.

In a separate offline version I supplied the starting total. The height map counted [all 216 placements across 24 simulated towers](evidence/after-transfer.csv) and kept nine blocks after every transfer. Each gap still had six possible locations. It never guessed which one.

The count can still be wrong while the block is in the hand. In [one synthetic six-move sequence](evidence/during-lift.csv), both memories missed every hidden lift without a hand count. With the hand count supplied, both matched all six. The two runs use the same moves. The V3 demo doesn’t run this separate experiment.

## Depth returned nothing in ordinary scenes

**Recording.** On [16 selected groups of images](evidence/depth.csv) from Composite, C6R, Hardened and Bounded each returned no block positions. Across the full 7,195 groups they returned at least one position in 361, 365 and 365 groups respectively. The selected scenes show what went wrong. Use the full recording to see how often a build returned anything.

Some blocks crossed the edge of the search area. Part of the wrist image had very little usable depth. The calibration also needed checking. There’s no single confirmed cause.

An empty result can mean the camera missed a block. Before using it to clear an obstacle, I’d check the crop, missing depth and calibration separately.
