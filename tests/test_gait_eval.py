import numpy as np
import pytest

from spotdemo.gait_eval import evaluate_walk

DT = 0.02


def make(vx_actual, wz_actual, height=0.5, tilt=0.0, drift=0.0):
    """Commanded 0.5 m/s for 8 s, 0.5 rad/s for 4 s, then stand for 10 s; the robot does what the arguments say."""
    n_walk, n_turn, n_stand = 400, 200, 500
    n = n_walk + n_turn + n_stand
    cmd = np.zeros((n, 3))
    cmd[:n_walk, 0] = 0.5
    cmd[n_walk : n_walk + n_turn, 2] = 0.5
    pos = np.zeros((n, 3))
    pos[:, 0] = np.cumsum(np.where(cmd[:, 0] > 0, vx_actual, 0.0)) * DT
    pos[-n_stand:, 1] = np.linspace(0, drift, n_stand)
    pos[:, 2] = height
    rpy = np.zeros((n, 3))
    rpy[:, 2] = np.cumsum(np.where(cmd[:, 2] > 0, wz_actual, 0.0)) * DT
    rpy[n // 2, 0] = tilt
    return np.arange(n) * DT, pos, rpy, cmd


def test_good_walk_passes():
    r = evaluate_walk(*make(0.5, 0.5))
    assert r["passed"] and not r["fell"]
    assert r["path_ratio"] == pytest.approx(1.0, abs=0.02)
    assert r["yaw_ratio"] == pytest.approx(1.0, abs=0.02)


def test_fall_fails_even_if_distance_is_right():
    r = evaluate_walk(*make(0.5, 0.5, height=0.2))
    assert r["fell"] and not r["passed"]


def test_tilt_counts_as_a_fall():
    assert evaluate_walk(*make(0.5, 0.5, tilt=0.8))["fell"]


def test_walking_in_place_fails():
    assert not evaluate_walk(*make(0.0, 0.5))["passed"]


def test_drift_while_standing_fails():
    assert not evaluate_walk(*make(0.5, 0.5, drift=0.3))["passed"]


def test_yaw_wraparound_is_handled():
    t, pos, rpy, cmd = make(0.5, 0.5)
    rpy = rpy.copy()
    rpy[:, 2] = (rpy[:, 2] + 3.0 + np.pi) % (2 * np.pi) - np.pi
    assert evaluate_walk(t, pos, rpy, cmd)["yaw_ratio"] == pytest.approx(1.0, abs=0.02)


def test_walking_backwards_fails():
    assert not evaluate_walk(*make(-0.5, 0.5))["passed"]


def test_walking_sideways_fails():
    t, pos, rpy, cmd = make(0.5, 0.5)
    assert not evaluate_walk(t, pos[:, [1, 0, 2]], rpy, cmd)["passed"]


def test_forward_is_judged_along_the_robots_heading():
    t, pos, rpy, cmd = make(0.5, 0.5)
    rpy = rpy.copy()
    rpy[:, 2] += np.pi / 2
    assert evaluate_walk(t, np.c_[-pos[:, 1], pos[:, 0], pos[:, 2]], rpy, cmd)["passed"]


def test_shift_while_turning_is_reported():
    t, pos, rpy, cmd = make(0.5, 0.5)
    pos = pos.copy()
    pos[400:600, 1] += np.linspace(0, 0.4, 200)
    pos[600:, 1] += 0.4
    assert evaluate_walk(t, pos, rpy, cmd)["turn_shift_m"] == pytest.approx(0.4, abs=0.01)
