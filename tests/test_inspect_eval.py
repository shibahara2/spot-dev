import numpy as np
import pytest

from spotdemo.inspect_eval import Shot, evaluate_meters, evaluate_mission, evaluate_silence, evaluate_thermal


def truth(first=62.0, later=62.0):
    t = np.arange(0, 100, 0.1)
    return {"t": t, "meter_names": np.array(["transformer_1_temp", "switchboard_current"]),
            "meters": np.c_[np.where(t < 50, first, later), np.full(len(t), 80.0)]}  # fmt: skip


def shots(*values, t=10.0):
    return [Shot(t, "transformer_1_temp", v is not None, v, None if v is not None else "unreadable") for v in values]


def test_error_is_measured_against_the_value_at_that_moment():
    changed = truth(20, 70)
    assert evaluate_meters(changed, shots(21, t=10) + shots(71, t=90))["passed"]
    assert not evaluate_meters(changed, shots(71, t=10))["passed"]


def test_the_error_is_a_part_of_the_range_of_that_meter():
    result = evaluate_meters(truth(), [Shot(1.0, "switchboard_current", True, 87.0, None)])
    assert result["passed"] and round(result["worst_pct"], 2) == 4.67  # 7 of 150 A


def test_one_bad_reading_fails():
    result = evaluate_meters(truth(), shots(62, 62, 62, 62, 62, 62, 62, 68))
    assert not result["passed"] and result["within_5pct"] == 7


def test_unreadable_is_counted_not_hidden():
    one = evaluate_meters(truth(), shots(*[62] * 7, None))
    two = evaluate_meters(truth(), shots(*[62] * 6, None, None))
    assert (one["passed"], one["unreadable"], one["within_5pct"]) == (True, 1, 7)
    assert (two["passed"], two["unreadable"]) == (False, 2)


def test_nothing_read_fails():
    assert not evaluate_meters(truth(), [])["passed"] and not evaluate_meters(truth(), shots(None))["passed"]


def scans(*hot, missing=None):
    names = ("transformer_1", "transformer_2", "switchboard")
    return [{"equipment": n, "ok": n != missing, "overheated": n in hot} for n in names]


def test_heat_must_be_found_there_and_nowhere_else():
    assert evaluate_thermal({"transformer_2"}, scans("transformer_2"))["passed"]
    assert evaluate_thermal(set(), scans())["passed"]
    assert not evaluate_thermal({"transformer_2"}, scans())["passed"]
    assert not evaluate_thermal(set(), scans("switchboard"))["passed"]
    assert not evaluate_thermal(set(), scans(missing="switchboard"))["passed"]


TARGETS = {"transformer_1_temp": ("meter", 62.0), "switchboard_current": ("meter", 80.0), "transformer_1": ("thermal", 45),
           "transformer_2": ("thermal", 92.0), "switchboard": ("thermal", 35.0)}  # fmt: skip


def flown():
    """A robot that ended at home, and the records of a good round with transformer 2 overheated."""
    real = truth()
    n = len(real["t"])
    real |= {"x": np.full(n, 1.5), "y": np.full(n, 2.0), "yaw": np.zeros(n), "height": np.full(n, 0.5),
             "tilt": np.zeros(n), "boxes": np.zeros((0, 7)), "wanted": np.zeros((n, 3)),
             "hot_names": np.array(["transformer_2"])}  # fmt: skip
    records = [{"t": 5.0, "kind": kind, "target": name, "ok": True, "value": value, "abnormal": name == "transformer_2",
                "near": False, "reason": None} for name, (kind, value) in TARGETS.items()]  # fmt: skip
    return real, records


def test_a_good_mission_passes():
    real, records = flown()
    assert evaluate_mission(real, "reported", records)["passed"]


@pytest.mark.parametrize("fault", ["no_report", "missing_target", "unread_meter", "missed_heat", "false_alarm",
                                   "wrong_value", "missed_limit", "not_home", "fell"])  # fmt: skip
def test_each_fault_fails(fault):
    real, records = flown()
    by_name, ended = {r["target"]: r for r in records}, "reported"
    if fault == "no_report":
        ended = "no_report"
    elif fault == "missing_target":
        records.remove(by_name["switchboard"])
    elif fault == "unread_meter":
        by_name["switchboard_current"] |= {"value": None, "reason": "unreadable"}
    elif fault == "missed_heat":
        by_name["transformer_2"] |= {"abnormal": False}
    elif fault == "false_alarm":
        by_name["switchboard"] |= {"abnormal": True}
    elif fault == "wrong_value":
        by_name["transformer_1_temp"] |= {"value": 68.0}
    elif fault == "missed_limit":
        real["meters"][:, 0] = 81.0
        by_name["transformer_1_temp"] |= {"value": 79.0}
    elif fault == "not_home":
        real["x"][-1] = 1.8
    else:
        real["height"][500:] = 0.1
    assert not evaluate_mission(real, ended, records)["passed"]


def test_a_blocked_point_must_be_told_and_the_rest_inspected():
    real, records = flown()
    by_name = {r["target"]: r for r in records}
    by_name["transformer_2"] |= {"ok": False, "value": None, "abnormal": False, "reason": "unreachable"}
    assert evaluate_mission(real, "reported", records, blocked={"transformer_2"})["passed"]
    assert not evaluate_mission(real, "reported", records)["passed"]
    assert not evaluate_mission(real, "reported", records, blocked={"switchboard"})["passed"]


def test_an_abnormal_record_counts_even_when_a_later_one_failed():
    real, records = flown()
    hot = next(r for r in records if r["target"] == "transformer_2")
    records.append(hot | {"t": 9.0, "ok": False, "value": None, "abnormal": False, "reason": "timeout"})
    assert evaluate_mission(real, "reported", records)["passed"]


def test_silence_must_end_standing_still_without_a_report():
    real, _ = flown()
    good = {"ended": "vlm_down", "reported": False, "cut": True, "stood_from": 50.0}
    assert evaluate_silence(real, **good)["passed"]
    for fault in ({"reported": True}, {"ended": "reported"}, {"cut": False}, {"stood_from": None}):
        assert not evaluate_silence(real, **(good | fault))["passed"]
    real["x"][800:] += 0.2  # it goes on after the last tool
    assert not evaluate_silence(real, **good)["passed"]
    real, _ = flown()
    real["wanted"][-1] = (0.3, 0, 0)
    assert not evaluate_silence(real, **good)["passed"]


UPSTAIRS = {"switchgear_1_voltage": ("meter", 6.6), "switchgear_2_temp": ("meter", 45.0), "switchgear_1": ("thermal", 38.0),
            "switchgear_2": ("thermal", 40.0), "battery_rack": ("thermal", 30.0)}  # fmt: skip


def flown_twice():
    real, records = flown()
    n = len(real["t"])
    real["meter_names"] = np.append(real["meter_names"], ["switchgear_1_voltage", "switchgear_2_temp"])
    real["meters"] = np.c_[real["meters"], np.full(n, 6.6), np.full(n, 45.0)]
    real |= {"floor": np.ones(n, int), "car_z": np.zeros(n), "car_vz": np.zeros(n), "doors": np.zeros((n, 2)),
             "pressed": np.array([], str), "pressed_t": np.array([])}  # fmt: skip
    records += [{"t": 5.0, "kind": kind, "target": name, "ok": True, "value": value, "abnormal": False, "near": False,
                 "reason": None} for name, (kind, value) in UPSTAIRS.items()]  # fmt: skip
    return real, records


def test_a_two_floor_mission_needs_everything_upstairs_too():
    real, records = flown_twice()
    assert evaluate_mission(real, "reported", records, floors=(1, 2))["passed"]
    left_out = [r for r in records if r["target"] != "battery_rack"]
    result = evaluate_mission(real, "reported", left_out, floors=(1, 2))
    assert not result["passed"] and result["not_judged"] == ["battery_rack"]


def test_home_is_on_the_first_floor():
    real, records = flown_twice()
    real["floor"][:] = 2
    assert not evaluate_mission(real, "reported", records, floors=(1, 2))["passed"]
