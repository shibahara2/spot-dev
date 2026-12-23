"""Which part of a recorded run is shown at what speed, without Chrome or ffmpeg."""

import json
from pathlib import Path

import pytest

from screen.film import FPS, Cut, cuts, frames, map_cut
from screen.server import Recording
from screen.video import crate_after, share, shown_states, sources

EVENTS = [json.loads(line) for line in (Path(__file__).parent / "data/mission.jsonl").read_text().splitlines()]


def names(found, speed):
    return [c.caption for c in found if c.speed == speed]


def test_the_cuts_follow_each_other_without_a_gap():
    found = cuts(EVENTS)
    assert all(a.end == b.begin for a, b in zip(found, found[1:], strict=False)) and all(c.begin < c.end for c in found)
    assert found[-1].end == 805.562  # the report is made


def test_the_film_of_a_run_lasts_three_to_five_minutes():
    seconds = sum((c.end - c.begin) / c.speed for c in cuts(EVENTS)) + 13 + 10  # the map, and the report at the end
    assert 180 <= seconds <= 300


def at(t):
    return next(c for c in cuts(EVENTS) if c.begin <= t < c.end)


def test_what_matters_is_slow_and_what_is_seen_again_is_fast():
    assert at(30).speed == 1  # the first meter
    assert at(29.5).speed == 1 and "判断" in at(29.5).caption
    assert at(45).speed == 2 and at(125).speed == 8  # the first thermal picture, and the next
    assert at(510).speed == 2 and "異常" in at(510).caption
    assert at(200).speed == 2 and at(170).speed == 4  # the first ride; the second meter
    assert at(20).speed == 8 and at(80).speed == 4 and at(140).speed == 8  # the crate stands on the second walk
    assert "箱" in at(80).caption and "箱" not in at(140).caption
    assert at(700).speed == 16


def test_the_crate_is_not_mentioned_where_there_was_none():
    assert not any("箱" in c.caption for c in cuts(EVENTS, crate_after=None))


def test_a_ride_is_told_step_by_step():
    events = [dict(e) for e in EVENTS]
    i = next(i for i, e in enumerate(events) if e.get("name") == "change_floor")
    events[i + 1 : i + 1] = [{"event": "step", "step": s, "t": t} for s, t in (("call", 240.0), ("board", 260.0), ("ride", 280.0))]
    told = [c.caption for c in cuts(events) if 192.782 <= c.begin < 352]
    assert len(told) == 4 and len(set(told)) == 4 and "歩" in told[0]


def test_frames_name_the_state_the_speed_and_the_moment():
    states = [{"t": t / 10} for t in range(100)]
    shown = list(frames(states, [Cut(1.0, 3.0, 1, "a"), Cut(3.0, 9.0, 4, "b")]))
    assert len(shown) == round((2 + 6 / 4) * FPS)
    assert shown[0] == (10, {"caption": "a", "speed": 1}) and shown[-1][1] == {"caption": "b", "speed": 4}
    assert [i for i, _ in shown] == sorted(i for i, _ in shown) and shown[-1][0] in (87, 88, 89)


def test_the_map_is_shown_eight_times_as_fast():
    cut = map_cut([{"t": 5.0}, {"t": 400.0}])
    assert (cut.begin, cut.end, cut.speed) == (5.0, 400.0, 8)


def record(root, name, passed, states=({"t": 1.0}, {"t": 2.0, "report": True})):
    (root / f"{name}_screen").mkdir()
    (root / f"{name}_screen/states.jsonl").write_text("".join(json.dumps(s) + "\n" for s in states))
    (root / f"{name}.json").write_text(json.dumps({"passed": passed, "metrics": {}}))


def test_a_failed_run_is_not_made_into_a_film(tmp_path):
    record(tmp_path, "map", True)
    record(tmp_path, "bad", False)
    with pytest.raises(SystemExit, match="bad"):
        sources(tmp_path, "map", "bad")
    record(tmp_path, "good", True)
    assert len(sources(tmp_path, "map", "good")) == 2
    with pytest.raises(SystemExit, match="none"):
        sources(tmp_path, "map", "none")


def test_only_the_last_start_of_a_recording_is_shown(tmp_path):
    record(tmp_path, "a", True, [{"t": 1.0}, {"t": 5.0}, {"t": 0.5}, {"t": 0.6}, {"instruction": "x"}])
    assert [s.get("t") for s in Recording(tmp_path, "a").states] == [0.5, 0.6]


def test_the_film_begins_with_the_instruction():
    """The first pictures are taken before the mission has begun to write."""
    states = [{"t": 1.0, "instruction": None}, {"t": 2.0, "instruction": "見て"}, {"t": 3.0, "instruction": "見て", "report": True}]
    assert shown_states(states) == states[1:2]


def test_the_work_is_shared_without_losing_a_frame():
    parts = share(list(range(10)), 3)
    assert sum(parts, []) == list(range(10)) and len(parts) == 3 and max(map(len, parts)) - min(map(len, parts)) <= 1


def test_the_elevator_is_named_on_the_way_home_only_if_it_is_taken():
    assert "エレベーター" in at(700).caption
    stays = [e for e in EVENTS if not (e["event"] == "ride" and e["to"] == 1)]
    assert "エレベーター" not in next(c for c in cuts(stays) if c.speed == 16).caption


def test_a_run_without_a_crate_is_filmed_without_one(tmp_path):
    record(tmp_path, "none", True)
    (tmp_path / "none.json").write_text(json.dumps({"passed": True, "metrics": {"boxes": 0}}))
    assert crate_after(tmp_path, "none") is None
    (tmp_path / "none.json").write_text(json.dumps({"passed": True, "metrics": {"boxes": 1}}))
    assert crate_after(tmp_path, "none") == "transformer_1"
