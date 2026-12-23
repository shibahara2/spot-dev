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
