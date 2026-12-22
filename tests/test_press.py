from types import SimpleNamespace

import numpy as np

from spotdemo.press import PressController

B = np.array([1.0, 0.0, 1.0])
N = np.array([-1.0, 0.0, 0.0])
DT = 0.02


def run(ctrl, wall_x, stiffness, blocked=False):
    """A fingertip that follows its target; beyond wall_x it feels stiffness * depth."""
    tip = B + 0.3 * N
    max_force = 0.0
    max_x = tip[0]
    for i in range(3000):
        force = stiffness * max(0.0, tip[0] - wall_x)
        max_force = max(max_force, force)
        max_x = max(max_x, tip[0])
        target = ctrl.update(i * DT, tip, force)
        if ctrl.state in ("DONE", "FAILED"):
            break
        if not blocked:
            step = target - tip
            tip = tip + step * min(1.0, 0.01 / max(np.linalg.norm(step), 1e-9))
    return SimpleNamespace(tip=tip, max_force=max_force, max_x=max_x, end_force=force)


def test_press_touches_and_retracts():
    c = PressController(B, N)
    out = run(c, wall_x=1.0, stiffness=2000)
    assert c.state == "DONE" and c.reason is None
    assert 5.0 <= out.max_force < 40.0
    assert np.linalg.norm(out.tip - (B + 0.10 * N)) < 0.02


def test_missing_button_gives_not_reached_and_retracts():
    c = PressController(B, N)
    out = run(c, wall_x=9.0, stiffness=2000)
    assert (c.state, c.reason) == ("FAILED", "not_reached")
    assert out.max_x <= 1.0 + 0.04 + 0.005
    assert np.linalg.norm(out.tip - (B + 0.10 * N)) < 0.02


def test_excess_force_aborts():
    c = PressController(B, N)
    run(c, wall_x=1.0, stiffness=2_000_000)
    assert (c.state, c.reason) == ("FAILED", "force_abort")


def test_arm_that_cannot_move_times_out():
    c = PressController(B, N)
    run(c, wall_x=1.0, stiffness=2000, blocked=True)
    assert (c.state, c.reason) == ("FAILED", "timeout")


def test_contact_during_approach_is_not_a_press():
    c = PressController(B, N)
    c.update(0.0, np.array([0.5, 0, 1.0]), 6.0)
    assert c.state == "APPROACH"


def test_obstacle_before_the_button_is_released_after_the_abort():
    c = PressController(B, N)
    out = run(c, wall_x=0.85, stiffness=2000)
    assert (c.state, c.reason) == ("FAILED", "force_abort")
    assert out.end_force == 0.0


def test_contact_well_before_the_button_is_not_a_press():
    c = PressController(B, N)
    out = run(c, wall_x=0.896, stiffness=2000)
    assert (c.state, c.reason) == ("FAILED", "early_contact")
    assert out.end_force == 0.0
