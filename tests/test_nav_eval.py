import numpy as np
import pytest

from spotdemo.building import FLOOR1, PATROL, POINTS
from spotdemo.nav_eval import Arrival, evaluate_patrol, motion_faults


def truth_through(points, extra=()):
    """The robot jumps from point to point, staying 10 s at each: enough to test the judging."""
    t, rows = 0.0, []
    for p in points:
        for _ in range(100):
            rows.append((t, p.x, p.y, p.yaw, 0.48, 0.03))
            t += 0.1
    t, x, y, yaw, height, tilt = np.array(rows).T
    return {"t": t, "x": x, "y": y, "yaw": yaw, "height": height, "tilt": tilt, "boxes": np.array(extra).reshape(-1, 7)}


def good():
    truth = truth_through([POINTS[n] for n in PATROL])
    return truth, [Arrival(n, True, None, 10.0 * i + 9.0) for i, n in enumerate(PATROL)]


def test_good_patrol_passes():
    result = evaluate_patrol(*good(), FLOOR1)
    assert result["passed"] and result["worst_position_error_m"] == pytest.approx(0)


def test_claimed_arrival_away_from_the_point_fails():
    truth, arrivals = good()
    truth["x"][300:400] += 0.25
    result = evaluate_patrol(truth, arrivals, FLOOR1)
    assert not result["passed"] and result["worst_position_error_m"] == pytest.approx(0.25)


def test_touching_a_cabinet_fails():
    truth, arrivals = good()
    truth["y"][105:110] = 5.0
    result = evaluate_patrol(truth, arrivals, FLOOR1)
    assert not result["passed"] and result["min_clearance_m"] <= 0


def test_falling_fails():
    truth, arrivals = good()
    truth["height"][400:] = 0.2
    assert not evaluate_patrol(truth, arrivals, FLOOR1)["passed"]


def test_missing_point_fails():
    truth, arrivals = good()
    assert not evaluate_patrol(truth, arrivals[:2] + arrivals[3:], FLOOR1)["passed"]


def test_failed_arrival_fails():
    truth, arrivals = good()
    arrivals[2] = Arrival("elevator", False, "timeout", arrivals[2].t)
    assert not evaluate_patrol(truth, arrivals, FLOOR1)["passed"]


def test_box_counts_only_after_it_appears():
    here = POINTS["transformer_1"]  # the robot stands here from t=10 to t=20
    box = (here.x, here.y, 0.4, 0.8, 0.8, 0.8)
    truth = truth_through([POINTS[n] for n in PATROL], extra=[(25.0, *box)])
    assert motion_faults(truth, FLOOR1)["min_clearance_m"] > 0
    truth["boxes"][0, 0] = 15.0
    assert motion_faults(truth, FLOOR1)["min_clearance_m"] <= 0
