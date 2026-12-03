"""Synthetic tests: honest-uncertainty scoring, risk-coverage, camera ablation, deferred overlay writer, gyro QoS overrides."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest

IMPL_ROOT = Path(__file__).resolve().parents[1]
for p in (IMPL_ROOT, IMPL_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_honest_uncertainty_and_views as ev  # noqa: E402
from wp3_live.io_worker import AsyncIOArtifactWriter  # noqa: E402

GT_BLOCKS = [(0.30, 0.00, 0.0075, 10.0), (0.36, 0.05, 0.0075, 95.0), (0.25, -0.08, 0.0225, 45.0), (0.40, -0.06, 0.0075, 0.0)]
T0_NS = 1_700_000_000_000_000_000


def write_labels(path: Path, t_end: float = 10.0, empty_window: tuple[float, float] | None = None) -> Path:
    rows = ["annotation_id,t_start_s,t_end_s,x_m,y_m,z_m,yaw_deg,scorable"]
    for i, (x, y, z, yaw) in enumerate(GT_BLOCKS):
        rows.append(f"B{i},0.0,{t_end},{x},{y},{z},{yaw},True")
    if empty_window:
        rows.append(f"EMPTY,{empty_window[0]},{empty_window[1]},,,,,True")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def live_payload(t: float, tracks: list[dict], amb: list[dict] | None = None) -> dict:
    return {"schema_version": "wp3_scene_observation_v2.1", "observation_stamp_ns": T0_NS + int(t * 1e9),
            "publish_stamp_ns": T0_NS + int(t * 1e9) + 5_000_000, "tracks": tracks, "ambiguous_clusters": amb or []}


def track(x, y, z, yaw, state="MEASURED", ambiguous=False, mds=1.0, bid="b"):
    return {"block_id": bid, "state": state, "identity_ambiguous": ambiguous, "mds_score": mds,
            "pose_table_m": [x, y, z], "yaw_deg_mod": yaw, "validity_mask": {"yaw": True}}


def synth_honest_session(rng: np.random.Generator, n_frames: int = 60, honest: bool = True) -> list[dict]:
    """Valid tracks are accurate; flagged tracks carry most of the error (if honest=True)."""
    out = []
    for k in range(n_frames):
        t = 0.1 + 0.15 * k
        trs = []
        for i, (x, y, z, yaw) in enumerate(GT_BLOCKS):
            mode = rng.choice(["valid", "uncertain", "stale"], p=[0.7, 0.15, 0.15])
            bad = mode != "valid" if honest else rng.random() < 0.3
            sig = 0.008 if bad else 0.0006
            dx, dy = rng.normal(0, sig, 2)
            dyaw = rng.normal(0, 8.0 if bad else 0.4)
            trs.append(track(x + dx, y + dy, z + rng.normal(0, 0.0004), (yaw + dyaw) % 180,
                             state="STALE" if mode == "stale" else "MEASURED", ambiguous=mode == "uncertain",
                             mds=float(rng.random()), bid=f"B{i}"))
        out.append(live_payload(t, trs))
    return out


def write_jsonl(path: Path, recs: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return path


# ------------------------------------------------------------------ RQ1

def test_categorize_track():
    assert ev.categorize_track({"state": "MEASURED"}) == "valid"
    assert ev.categorize_track({"state": "DISPLACED"}) == "valid"
    assert ev.categorize_track({"state": "MEASURED", "identity_ambiguous": True}) == "uncertain_id"
    assert ev.categorize_track({"state": "STALE"}) == "stale"
    assert ev.categorize_track({"state": "OCCLUDED"}) == "stale"
    assert ev.categorize_track({"state": "UNKNOWN"}) == "other"


def test_exact_poses_are_all_correct_and_tolerances_bite(tmp_path):
    labels = ev.load_ground_truth_labels(write_labels(tmp_path / "l.csv"))
    tr = [track(x, y, z, yaw) for x, y, z, yaw in GT_BLOCKS]
    tr[0]["pose_table_m"][0] += 0.0035          # 3.5 mm XY -> wrong at 3 mm tolerance
    tr[1]["pose_table_m"][2] += 0.0025          # 2.5 mm Z  -> wrong at 2 mm tolerance
    tr[2]["yaw_deg_mod"] = (45.0 + 179.0) % 180  # 1 deg away modulo 180 -> still correct
    frames = ev.load_frames(write_jsonl(tmp_path / "p.jsonl", [live_payload(1.0, tr)]))
    assert frames[0].t == pytest.approx(0.0)    # t0 defaults to first frame
    frames = ev.load_frames(tmp_path / "p.jsonl", t0_ns=T0_NS)
    assert frames[0].t == pytest.approx(1.0)
    rep = ev.evaluate_frames(frames, labels, ev.Tolerances())
    v = rep["categories"]["valid"]
    assert v["n"] == 4 and v["n_wrong"] == 2
    assert rep["gt_valid_correct_rate"] == pytest.approx(0.5)
    loose = ev.evaluate_frames(frames, labels, ev.Tolerances(xy_mm=5.0, z_mm=3.0))
    assert loose["categories"]["valid"]["n_wrong"] == 0


def test_spurious_claim_empty_frame_and_abstention(tmp_path):
    labels = ev.load_ground_truth_labels(write_labels(tmp_path / "l.csv", t_end=5.0, empty_window=(6.0, 7.0)))
    tr = [track(x, y, z, yaw) for x, y, z, yaw in GT_BLOCKS[:3]]
    tr.append(track(0.10, 0.10, 0.0075, 0.0))   # nothing there
    amb = [{"envelope_xy_m": [GT_BLOCKS[3][0], GT_BLOCKS[3][1]], "span_mm": [90.0, 30.0]}]
    recs = [live_payload(1.0, tr, amb), live_payload(6.5, [track(0.3, 0.0, 0.0075, 10.0)])]
    frames = ev.load_frames(write_jsonl(tmp_path / "p.jsonl", recs), t0_ns=T0_NS)
    rep = ev.evaluate_frames(frames, labels, ev.Tolerances())
    assert rep["n_frames_scored"] == 2 and rep["empty_frames"] == 1
    assert rep["categories"]["valid"]["n_wrong"] == 2       # spurious claim + EMPTY-frame false positive
    assert rep["gt_total"] == 4 and rep["gt_abstained_rate"] == pytest.approx(0.25)
    assert rep["gt_missed_rate"] == pytest.approx(0.0)


def test_honest_labels_beat_dishonest_labels(tmp_path):
    labels = ev.load_ground_truth_labels(write_labels(tmp_path / "l.csv"))
    honest = ev.evaluate_frames(ev.load_frames(write_jsonl(tmp_path / "h.jsonl",
                                synth_honest_session(np.random.default_rng(1), honest=True)), T0_NS), labels, ev.Tolerances())
    liar = ev.evaluate_frames(ev.load_frames(write_jsonl(tmp_path / "d.jsonl",
                              synth_honest_session(np.random.default_rng(1), honest=False)), T0_NS), labels, ev.Tolerances())
    assert honest["n_claims"] == 60 * 4
    assert honest["p_wrong_given_valid"] < 0.05 < 0.8 < honest["p_wrong_given_flagged"]
    assert honest["honesty_gap"] > 0.75 and honest["flag_recall_on_errors"] > 0.9
    assert abs(liar["honesty_gap"]) < 0.15
    # risk-coverage: honest ranking is near the oracle; dishonest one is near random
    assert honest["e_aurc"] < 0.02 and liar["e_aurc"] > 0.1
    assert honest["aurc_oracle"] <= honest["aurc"] <= honest["overall_risk"] + 1e-9


def test_risk_coverage_shape():
    recs = [{"wrong": w, "rank": r, "score": 0.0} for w, r in [(False, 3), (False, 3), (True, 1), (False, 2), (True, 0)]]
    rc = ev.risk_coverage(recs)
    assert rc["coverage"][-1] == 1.0 and rc["risk"][-1] == pytest.approx(0.4)
    assert rc["risk"][:3] == [0.0, 0.0, 0.0]
    oracle = ev.risk_coverage(recs, key="oracle")
    assert oracle["aurc"] <= rc["aurc"]
    assert ev.risk_coverage([])["aurc"] is None


def test_honest_cli_writes_reports(tmp_path):
    lab = write_labels(tmp_path / "l.csv")
    pred = write_jsonl(tmp_path / "live_predictions.jsonl", synth_honest_session(np.random.default_rng(3), n_frames=10))
    out = tmp_path / "rq1"
    assert ev.main(["honest", "--pred", str(pred), "--labels", str(lab), "--out", str(out), "--t0-ns", str(T0_NS)]) == 0
    rep = json.loads((out / "honest_uncertainty.json").read_text())
    assert rep["n_claims"] == 40
    assert "| valid |" in (out / "honest_uncertainty.md").read_text()


# ------------------------------------------------------------------ RQ2

def synth_compare_dir(root: Path, rng: np.random.Generator) -> Path:
    """Fake compare_bag.py output: more cameras -> fewer misses and smaller errors."""
    pred = root / "predictions"
    pred.mkdir(parents=True)
    cfg = {"wrist": (0.55, 0.004), "side": (0.65, 0.003), "both": (0.85, 0.0012), "three": (0.97, 0.0006)}
    for view, (p_det, sig) in cfg.items():
        lines = []
        for k in range(40):
            poses, amb = [], []
            for x, y, z, yaw in GT_BLOCKS:
                if rng.random() < p_det:
                    poses.append({"xy_m": [x + rng.normal(0, sig), y + rng.normal(0, sig)], "z_m": z, "yaw_deg": yaw})
                elif rng.random() < 0.5:
                    amb.append({"xy_m": [x, y], "n_est": 2, "reason": "occluded"})
            lines.append({"t": 0.1 + 0.2 * k, "status": "ok", "poses": poses, "ambiguous": amb})
        write_jsonl(pred / f"{view}__merged_corroborated.jsonl", lines)
    (pred / "not_a_view__x.jsonl").write_text("", encoding="utf-8")
    return root


def test_view_ablation_orders_by_camera_count(tmp_path):
    labels = ev.load_ground_truth_labels(write_labels(tmp_path / "l.csv"))
    rep = ev.evaluate_views(synth_compare_dir(tmp_path / "cmp", np.random.default_rng(7)), labels, ev.Tolerances())
    runs = rep["runs"]
    assert set(runs) == {f"{v}__merged_corroborated" for v in ("wrist", "side", "both", "three")}
    assert runs["three__merged_corroborated"]["n_cameras"] == 3
    rates = [runs[f"{v}__merged_corroborated"]["gt_valid_correct_rate"] for v in ("wrist", "both", "three")]
    assert rates[0] < rates[1] < rates[2]
    d = rep["deltas"]
    assert d["merged_corroborated:3cam_vs_1cam"]["gt_valid_correct_rate"] > d["merged_corroborated:2cam_vs_1cam"]["gt_valid_correct_rate"] > 0
    md = ev.views_markdown(rep)
    assert "3cam_vs_1cam" in md and "| three__merged_corroborated | 3 |" in md


def test_views_cli_on_existing_dir_and_compare_bag_command(tmp_path):
    lab = write_labels(tmp_path / "l.csv")
    cmp_dir = synth_compare_dir(tmp_path / "cmp", np.random.default_rng(2))
    out = tmp_path / "rq2"
    assert ev.main(["views", "--compare-dir", str(cmp_dir), "--labels", str(lab), "--out", str(out)]) == 0
    assert json.loads((out / "view_ablation.json").read_text())["runs"]
    cmd = ev.compare_bag_command("bag01", tmp_path / "o", "l.csv", "wrist,both,three", ["--max-frames", "50"])
    assert cmd[1].endswith("scripts/compare_bag.py") and Path(cmd[1]).exists()
    assert cmd[2:] == ["bag01", "--out", str(tmp_path / "o"), "--labels", "l.csv", "--views", "wrist,both,three",
                       "--max-frames", "50"]


# ------------------------------------------------------------------ overlay writer + QoS overrides

def test_deferred_overlay_render_runs_off_caller_thread(tmp_path):
    writer = AsyncIOArtifactWriter(None, max_pending_png=2)
    caller = threading.get_ident()
    seen: list[int] = []
    gate = threading.Event()

    def slow_render():
        seen.append(threading.get_ident())
        gate.wait(2.0)
        return np.zeros((720, 3840, 3), dtype=np.uint8)

    t0 = time.perf_counter()
    ok = [writer.submit_png_render(tmp_path / f"ov_{i}.png", slow_render) for i in range(5)]
    submit_ms = (time.perf_counter() - t0) * 1000.0
    assert submit_ms < 50.0                      # caller never waits for render/encode/IO
    assert ok[:2] == [True, True] and not any(ok[2:])   # bounded: 2 pending, rest dropped
    assert writer.dropped_png == 3
    gate.set()
    writer.stop(timeout_s=5.0)
    assert seen and all(tid != caller for tid in seen)
    assert writer.written_png == 2 and (tmp_path / "ov_0.png").exists()
    # still accepts pre-rendered frames without an extra copy, and a failing render does not kill the thread
    w2 = AsyncIOArtifactWriter(None, max_pending_png=4)
    assert w2.submit_png_render(tmp_path / "bad.png", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert w2.write_png(tmp_path / "pre.png", np.zeros((8, 8, 3), np.uint8), copy=False)
    w2.stop(timeout_s=5.0)
    assert w2.failed_png == 1 and w2.written_png == 1 and (tmp_path / "pre.png").exists()


def test_live_node_defers_overlay_when_unsubscribed():
    src = (IMPL_ROOT / "ros2_ws/src/wp3_live_perception/wp3_live_perception/live_node.py").read_text(encoding="utf-8")
    assert "self._io_writer.submit_png_render(" in src
    assert "write_png(ov_path, bgr, copy=False)" in src


def test_qos_overrides_capture_wrist_gyro():
    yaml = pytest.importorskip("yaml")
    path = IMPL_ROOT / "ros2_ws/src/wp3_live_perception/config/qos_overrides.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    g = data["/perception/wrist/gyro/sample"]
    assert g["reliability"] == "best_effort"     # matches both best-effort and reliable publishers
    assert g["history"] == "keep_last" and int(g["depth"]) >= 1000
    allowed = {"history", "depth", "reliability", "durability", "deadline", "lifespan", "liveliness",
               "liveliness_lease_duration", "avoid_ros_namespace_conventions"}
    for topic, prof in data.items():
        assert topic.startswith("/") and set(prof) <= allowed, topic
        assert prof["reliability"] in ("reliable", "best_effort") and prof["durability"] in ("volatile", "transient_local")
