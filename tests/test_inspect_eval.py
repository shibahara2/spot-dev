import numpy as np

from spotdemo.inspect_eval import Shot, evaluate_meters, evaluate_thermal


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
