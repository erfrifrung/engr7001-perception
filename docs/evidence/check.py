"""Recount the published tables, optionally comparing a new synthetic run.

This reads CSV summaries. It cannot re-observe hidden blocks, replay camera
images or certify the physical state of the tower.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def synthetic(report):
    counts = {}
    for row in read("synthetic.csv"):
        key = (row["method"], row["scene"])
        require(key not in counts, f"Repeated method/scene: {key}")
        counts[key] = tuple(int(row[k]) for k in (
            "n_out", "n_amb", "scored_correct", "flagged_split_or_heading", "unresolved"
        ))
    methods = sorted({key[0] for key in counts})
    scenes = {key[1] for key in counts}
    require((len(methods), len(scenes), len(counts)) == (6, 9, 54), "Incomplete synthetic table")
    if report:
        actual = {}
        for method, results in json.loads(report.read_text(encoding="utf-8")).items():
            for result in results:
                key = (method, result["scenario"])
                require(key not in actual, f"Repeated run entry: {key}")
                actual[key] = tuple(int(result[k]) for k in (
                    "n_out", "n_amb", "ok_resolved", "false_confident", "abstained"
                ))
        missing = counts.keys() ^ actual.keys()
        require(not missing, f"Missing or extra run entries: {sorted(missing)}")
        for key, expected in counts.items():
            require(actual[key] == expected, f"{key}: expected {expected}, got {actual[key]}")
        print(f"Matched all {len(counts)} synthetic method/scene outputs, excluding timings.")
    for method in methods:
        rows = [value for key, value in counts.items() if key[0] == method]
        passed, flagged, unclear = (sum(row[i] for row in rows) for i in (2, 3, 4))
        print(f"{method}: scored {passed}/{len(rows)}, flagged {flagged}, unresolved {unclear}")


def recorded_game():
    pulls = read("pulls.csv")
    require("".join(row["pull"] for row in pulls) == "ABCDEF", "Missing or repeated pull")
    for field in ("rank_one", "largest_patch_change"):
        agreement = sum(row[field] == row["visual_source"] for row in pulls)
        print(f"Same game, {field}: {agreement}/{len(pulls)} agree with visual readings.")
    inventory = read("inventory.csv")
    require(len(inventory) == 7, "Missing inventory checkpoint")
    for row in inventory:
        total = sum(int(row[key]) for key in ("tower", "hand", "table", "unlocated"))
        require(total == 54, f"Count mismatch at {row['seconds']} s")
    print("Inventory balances at the listed times. The last release remains unconfirmed.")


def failures():
    holes = read("holes.csv")
    sites = {(r["film"], r["row"], r["slot"]) for r in holes}
    result = Counter(r["decision"] for r in holes)
    primary, = (r for r in read("hole-totals.csv") if r["variant"] == "primary")
    require((len(holes), len(sites)) == (17, 15), "Incomplete hole observations")
    require(len(holes) == int(primary["holes"]), "Hole total differs")
    for key, column in [("hole", "holes_found"), ("wood", "holes_called_wood"), ("unsure", "holes_unsure")]:
        require(result[key] == int(primary[column]), f"Hole summary differs for {key}")
    print(f"Still images: {len(sites)} sites, {result['hole']}/{len(holes)} hole observations found, "
          f"{result['wood']} called wood, {result['unsure']} withheld.")
    depth = read("depth.csv")
    require({r["build"] for r in depth} == {"C6R", "Hardened", "Bounded"}, "Depth build missing")
    for r in depth:
        require(int(r["all_groups_with_fits"]) + int(r["all_groups_without_fits"]) == int(r["all_groups"]),
                "Inconsistent coverage")
        print(f"{r['build']}: fits in {r['selected_groups_with_fits']}/{r['selected_groups']} selected groups.")
    before = read("before-transfer.csv")
    require(len(before) == 11, "Incomplete pre-fix regressions")
    errors = Counter(r["memory"] for r in before if int(r["remembered_count"]) > int(r["actual_count"]))
    print("Earlier memory overcounts:", dict(errors))


def transfers():
    """Check the published aggregates without pooling different experiments."""
    towers = read("after-transfer.csv")
    require([int(r["tower"]) for r in towers] == list(range(1, 25)), "Missing or repeated tower")
    require(all(int(r["actual_blocks"]) == int(r["remembered_after"]) == 9 and
                int(r["vacancies"]) == 1 and int(r["possible_sources"]) == 6 and
                r["source_in_list"] == "1" and r["source_named"] == "0" and
                int(r["placements_matched"]) == 9 for r in towers), "Inconsistent transfer")
    print(f"Simulation: {len(towers)} balanced towers, {sum(int(r['placements_matched']) for r in towers)} placements. No hidden source named.")

    lifts = read("during-lift.csv")
    require(Counter((r["memory"], r["input"]) for r in lifts) ==
            Counter((m, i) for m in ("StackMemory", "RobustTower") for i in ("no_signs", "hand_only")),
            "Missing or repeated lift condition")
    for r in lifts:
        require(int(r["moves"]) == int(r["matched_after_landing"]) == 6, "Incomplete lift sequence")
        expected = 6 if r["input"] == "hand_only" else 0
        require(int(r["matched_during_lift"]) == expected, "Inconsistent lift count")
    print("Synthetic sequence: both memories missed all six hidden lifts without the hand count.")

    rows = read("transfer-scores.csv")
    trials = {"Last": {"v34_single", "v34_all_including_singles"},
              "Practice": {"original", "all_hints", "supported", "settled"}}
    require(Counter((r["simulation"], r["method"]) for r in rows) ==
            Counter((group, method) for group, names in trials.items() for method in names),
            "Missing, duplicate or unexpected simulation result")
    for r in rows:
        frozen = r["simulation"] == "Last"
        counts = [int(r[k]) for k in ("right", "wrong", "withheld")]
        n = 366 if r["method"] == "v34_all_including_singles" else 240
        require(min(counts) >= 0 and sum(counts) == int(r["cases"]) == n, "Invalid denominator")
        require(r["question"] == ("source" if frozen else "destination"), "Mixed up source and destination")
        controls = int(r["controls"])
        final = int(r["final_false_controls"])
        require(controls == (76 if frozen else 112) and 0 <= final <= controls, "Invalid controls")
        if frozen:
            require(r["ever_false_controls"] == "", "Transient calls were not reported on Last")
        else:
            require(final <= int(r["ever_false_controls"]) <= controls, "Inconsistent transient calls")
        print(f"{r['simulation']} {r['question']} {r['method']}: {counts[0]} right, "
              f"{counts[1]} wrong, {counts[2]} withheld. Final false calls on {final}/{controls} controls.")
    inv, = read("inventory-scores.csv")
    fields = ("episodes", "balanced", "allocated_correctly", "source_set_and_allocation_correct",
              "including_controls_correct")
    totals = [int(inv[k]) for k in fields]
    require(inv["simulation"] == "Last" and totals[0] == 424 and min(totals) >= 0
            and totals == sorted(totals, reverse=True), "Inconsistent inventory totals")
    print(f"Last: {totals[1]} balanced, {totals[2]} correctly allocated out of {totals[0]}.")


def replay_and_handoff():
    times = read("settling.csv")
    require("".join(r["pull"] for r in times) == "ABCDEF", "Missing or repeated release")
    require(times[-1]["reviewed_release_s"] == "unclear" and times[-1]["settled_s"] == "none",
            "Final release has no confirmed time")
    delays = [float(r["settled_s"]) - float(r["reviewed_release_s"]) for r in times[:-1]]
    require(all(0 < d < 1 for d in delays), "Check release ordering")
    print(f"Recording: five settled locations {min(delays):.1f} to {max(delays):.1f} s after reviewed releases.")
    carry = read("carry.csv")
    require([r["check"] for r in carry] == ["hand", "allocation"], "Missing carry comparison")
    for r in carry:
        before, after, n = [int(r[k]) for k in ("committed_matches", "with_provisional_carry_matches", "observations")]
        require(0 <= before <= after <= n, "Invalid carry comparison")
        print(f"Recording: {r['check']} {before}/{n} committed, {after}/{n} with provisional carries.")

    examples = read("target-changes.csv")
    require(len({r["synthetic_input"] for r in examples}) == len(examples) == 5 and
            all(r["updates"] == "60" and r["first_block_always_eligible"] == "yes" for r in examples),
            "Incomplete two-block examples")
    subset, = read("layout-check.csv")
    flips = int(subset["layouts_with_two_set_changes_and_zero_id_changes"])
    layouts = int(subset["relevant_single_dropout_layouts"])
    require(0 <= flips <= layouts <= int(subset["synthetic_variations"]), "Invalid layout count")
    print(f"Synthetic fits: {flips}/{layouts} single dropouts changed eligibility twice with stable IDs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, help="generated printed_jenga_report.json")
    args = parser.parse_args()
    synthetic(args.report)
    recorded_game()
    failures()
    transfers()
    replay_and_handoff()
