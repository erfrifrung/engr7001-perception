"""Cross-view pairing: pick the buffered frame nearest the wrist exposure, bounded by the skew budget."""
from wp3_live.shm_ingest_client import select_nearest_stamp

P = int(1e9 / 15)  # 15 fps frame period


def test_newest_frame_one_period_ahead_pairs_with_previous_frame():
    wrist = 1_000_000_000
    third = [wrist + 5_000_000 - k * P for k in range(4)]  # third newest is 5 ms ahead -> fine already
    assert select_nearest_stamp(third, wrist, 70_000_000) == wrist + 5_000_000
    third = [wrist + P + 5_000_000 - k * P for k in range(4)]  # newest is 71.7 ms ahead -> was cross_view_skew
    assert select_nearest_stamp(third, wrist, 70_000_000) == wrist + 5_000_000


def test_never_goes_back_further_than_budget():
    wrist = 1_000_000_000
    third = [wrist + 2 * P + 5_000_000 - k * P for k in range(4)]  # 138 ms ahead; matching frame is 2 periods back
    got = select_nearest_stamp(third, wrist, 70_000_000)
    assert got == wrist + P + 5_000_000  # only one period back allowed; skew still > budget -> still refused


def test_behind_target_keeps_newest_and_tie_prefers_newer():
    wrist = 1_000_000_000
    third = [wrist - 80_000_000 - k * P for k in range(4)]  # genuinely late stream: newest stays selected
    assert select_nearest_stamp(third, wrist, 70_000_000) == wrist - 80_000_000
    assert select_nearest_stamp([wrist - 10, wrist + 10], wrist, None) == wrist + 10
    assert select_nearest_stamp([], wrist, None) is None


def test_dict_key():
    items = [{"h_rgb": 100}, {"h_rgb": 200}, {"h_rgb": 300}]
    assert select_nearest_stamp(items, 190, 150, key=lambda d: d["h_rgb"])["h_rgb"] == 200
    assert select_nearest_stamp(items, 90, 150, key=lambda d: d["h_rgb"])["h_rgb"] == 200
