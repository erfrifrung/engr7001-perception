# Where did the block come from?

The first example is an offline replay of one recorded game of Free Play. The simulation below tests different moves. The [V3 demo](../README.md#run-the-synthetic-demo) tests a different question about touching blocks.

![Three camera views and a model of six pulls from the tower. Five positions settle on top. The last stays purple because the release is unclear.](../media/tower-memory-full.gif)

[Full resolution MP4](../media/tower-memory.mp4) · [Short three-camera GIF](../media/tower-memory.gif) · [Frame times for the placements](evidence/settling.csv)

Watch the gaps as the hand comes back. Red means a camera saw the gap. Amber means the tracker inferred it. Purple is a position still being checked. The [first five placements](evidence/settling.csv) turn green. The last stays purple because I can’t tell when the fingers let go.

The model starts from an assumed full tower. It remembers occupied positions. It can’t prove that the block in your hand is the one that came out of a particular slot.

## Follow one move

At [140.2 seconds](evidence/inventory.csv) the tracker starts with a provisional count of 54 blocks. The cameras couldn’t confirm whether the hand was empty. That starting count matters. It lets me account for a hidden move even when the camera can’t see every face. Starting halfway through a game would need a different check.

At [167.0 seconds](evidence/inventory.csv) there’s a new block on top. Two slots could explain it. Row 3, slot 2 and row 12, slot 1 both fit what the cameras saw. The tracker records **one gap with two possible locations**. At 167.5 seconds the next comparison favours row 3, slot 2.

A new block on top doesn’t always mean a new gap. If it was already in the hand or on the table, the tracker moves it out of that count first.

## Which source ranked first?

The replay uses saved detections. It compares each slot in the side views with its last settled image, discounts changes in lighting across the scene and checks for movement out of the slot.

I compared that ranking with the simplest alternative, taking the slot with the biggest image change at the same time. The [six reference labels](evidence/pulls.csv) came from a separate automated reading of the footage without access to the tracker’s predictions. There was no independent human move log.

Rows start at the table. R5S1 means row 5, slot 1.

| Pull | Reference label | Tracker’s first choice | Biggest image change |
|---|---|---|---|
| A | R5S1 | R5S1 | R5S1 |
| B | R7S1 | R7S1 | R18S2 |
| C | R4S2 | R4S2 | R4S2 |
| D | R3S2 | R3S2, initially unresolved | R12S1 |
| E | R8S1 | R8S1 | R18S2 |
| F | R14S2 | R14S2 | R14S2 |

The tracker agreed on **6 of 6** pulls. Image change alone agreed on **3 of 6**. Both used the same decision times. That comparison tells us how the choices ranked once a pull had been flagged. It doesn’t tell us whether either method would find the pulls in a new game.

This is the recording used to develop the tracker. None of the six pulls was from slot 3.

## Why a balanced total can be wrong

At [178.0 seconds](evidence/inventory.csv), the account was 54 original positions, minus six gaps, plus five new positions on top. That leaves **53 in the tower and one in the hand**. The cameras gave direct evidence for two gaps. The other four were inferred. No loose piece was confirmed on the table.

The last block looked lined up on top. The footage didn’t clearly show when the hand let go, so the last confirmed hand state stayed in the count. The interruption warning was still on.

That total would still add up if the tracker picked the wrong slot. My next test would use a new game, a separate human move log and pulls from every slot. I’d include returns and loose blocks, then count wrong choices and unanswered moves as well as matches. [What happened when the tracker only had a still image](FAILURES.md#the-still-image-missed-every-gap).

## When did the player let go?

Look at [move C](evidence/settling.csv). The tracker placed the block on top at 154.6 s. The fingers appeared to release it at 157.2 s. A second check waited for the block to stay still in clear views and reported it settled at 157.7 s. The first estimate would have been early by 2.6 seconds if I’d used it as a release signal.

On [the same recording](evidence/carry.csv), keeping a possible carry alongside the original count took the hand matches from 1 to 5 out of 6, and the inventory matches from 8 to 12 out of 13. The extra check still missed the grip on D. The [settling check](evidence/settling.csv) marked five placements settled after their reviewed releases and withheld F. These are visual comparisons on the game used to tune the checks. They can’t establish contact or continuous block identity.

## How often did it answer on new simulated moves?

I froze the source tracker before a single run on new scenes from the same simulator. On [240 single pulls](evidence/transfer-scores.csv), it named the right gap 106 times, named the wrong gap twice and left 132 unanswered. That includes provisional choices. Counting just the moves it named would hide over half the test.

Across [424 simulated episodes](evidence/inventory-scores.csv), 413 totals balanced. Only 392 allocations were right. The source slots and allocation were both right in 186 episodes, including 69 controls.

A separate [development test](evidence/transfer-scores.csv) asked **where the block landed**. Requiring supporting evidence gave 171 right, none wrong and 69 withheld on 240 single moves. One of 112 controls briefly produced a false landing, though none did at the end. The source and landing numbers come from different tests. They can’t tell us how often an entire move was tracked correctly.

[How to read the tables](evidence/README.md) · [What happened during a hidden lift](FAILURES.md#a-moved-block-became-two-remembered-positions)
