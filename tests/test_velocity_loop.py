import numpy as np
import pytest

from spotdemo.building import Pose2D
from spotdemo.velocity_loop import VelocityLoop

DT = 0.02


def run_plant(phases, gain=(1, 1, 1), bias=(0, 0, 0)):
    """A stand-in robot with a 0.3 s lag, creeping by bias in its own frame. Returns its poses."""
    loop, v, pose, log = VelocityLoop(), np.zeros(3), Pose2D(0, 0, 0), []
    for seconds, wanted in phases:
        for _ in range(round(seconds / DT)):
            out = loop.update(np.array(wanted, float), pose, DT)
            v = v + (np.array(gain) * out + np.array(bias) - v) * DT / 0.3
            c, s = np.cos(pose.yaw), np.sin(pose.yaw)
            dx, dy = v[0] * c - v[1] * s, v[0] * s + v[1] * c
            pose = Pose2D(pose.x + dx * DT, pose.y + dy * DT, pose.yaw + v[2] * DT)
            log.append((pose.x, pose.y, pose.yaw))
    return np.array(log)


def test_turning_on_the_spot_stays_on_the_spot_despite_creep():
    log = run_plant([(8, (0, 0, 0.5))], gain=(1, 1, 0.8), bias=(0.1, -0.1, 0))
    assert np.linalg.norm(log[:, :2], axis=1).max() < 0.12
    assert log[-1, 2] == pytest.approx(4.0, rel=0.05)


def test_walking_too_fast_is_slowed_down():
    log = run_plant([(8, (0.4, 0, 0))], gain=(1.4, 1, 1))
    assert (log[-1, 0] - log[-101, 0]) / 2 == pytest.approx(0.4, abs=0.03)


def test_no_walk_back_when_a_fast_walk_becomes_a_turn():
    log = run_plant([(4, (0.4, 0, 0)), (4, (0, 0, 0.5))], gain=(1.4, 1, 1))
    turn = log[200:, :2]
    assert np.linalg.norm(turn - turn[0], axis=1).max() < 0.17  # the lag alone carries it 0.12 m on


def test_correction_is_bounded():
    loop = VelocityLoop()
    for _ in range(5000):
        out = loop.update(np.array([0.3, 0, 0.2]), Pose2D(0, 0, 0), DT)  # a robot that is stuck
    assert out[0] <= 0.3 + 0.25 + 1e-9 and out[2] <= 0.2 + 0.4 + 1e-9


def test_zero_command_stays_zero():
    loop = VelocityLoop()
    loop.update(np.array([0.3, 0, 0]), Pose2D(0, 0, 0), DT)
    assert np.all(loop.update(np.zeros(3), Pose2D(0.1, 0, 0), DT) == 0)
