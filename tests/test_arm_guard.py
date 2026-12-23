import numpy as np
import pytest

from spotdemo.arm_guard import ArmGuard
from spotdemo.arm_kin import LOOK, STOW

DT = 0.02


def move(guard, q, seconds, planted=True, fallen=False):
    """An arm that follows its target at once; returns every target."""
    path = [np.array(q)]
    for _ in range(round(seconds / DT)):
        path.append(guard.update(path[-1], planted, fallen, DT))
    return np.array(path)


def test_the_arm_waits_until_the_feet_are_planted():
    guard = ArmGuard()
    guard.ask(LOOK)
    waiting = move(guard, STOW, 1.0, planted=False)
    assert np.allclose(waiting, STOW) and guard.busy  # busy: the robot must stand still for it
    assert np.allclose(move(guard, STOW, 4.0)[-1], LOOK)


def test_the_arm_is_never_faster_than_its_limit():
    guard = ArmGuard(max_speed=1.0)
    guard.ask(LOOK)
    assert np.abs(np.diff(move(guard, STOW, 4.0), axis=0)).max() == pytest.approx(1.0 * DT)


def test_busy_until_stowed_again():
    guard = ArmGuard()
    move(guard, STOW, 0.1)
    assert not guard.busy
    guard.ask(LOOK)
    out = move(guard, STOW, 4.0)[-1]
    guard.ask(STOW)
    halfway = move(guard, out, 1.0)[-1]
    assert guard.busy
    move(guard, halfway, 3.0)
    assert not guard.busy


def test_a_fallen_robot_does_not_move_its_arm():
    guard = ArmGuard()
    guard.ask(LOOK)
    assert np.allclose(move(guard, STOW, 1.0, fallen=True), STOW)


@pytest.mark.parametrize("goal", [LOOK[:5], [np.nan] * 6, [9.0, 0, 0, 0, 0, 0]])
def test_a_goal_the_arm_cannot_have_is_ignored(goal):
    guard = ArmGuard()
    guard.ask(goal)
    move(guard, STOW, 0.1)
    assert not guard.busy


def test_the_arm_gains_and_loses_speed_gently():
    """Jerked to a stop it shakes the whole body, by a centimetre when it is stowed."""
    guard = ArmGuard(max_speed=1.0, max_acceleration=2.0)
    guard.ask(LOOK)
    path = move(guard, STOW, 5.0)
    speed = np.diff(path, axis=0) / DT
    assert np.abs(np.diff(speed, axis=0)).max() <= 2.0 * DT + 1e-9
    assert np.allclose(path[-1], LOOK)
    assert np.all(path <= np.maximum(STOW, LOOK) + 1e-3) and np.all(path >= np.minimum(STOW, LOOK) - 1e-3)  # no overshoot


def test_a_goal_that_turns_back_is_followed_within_a_hair():
    """A push that meets the button asks for the way back at once."""
    guard = ArmGuard()
    q = STOW
    for i in range(50):  # as slowly as in a push
        guard.ask(STOW + 0.1 * DT * i)
        q = guard.update(q, True, False, DT)
    guard.ask(STOW)
    path = move(guard, q, 1.0)
    assert np.abs(path - q).max(axis=0).max() <= np.abs(q - STOW).max() + 0.003
    assert np.allclose(path[-1], STOW)
