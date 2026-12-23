import numpy as np
import pytest

from spotdemo.stance import ENOUGH_ROOM_M, TRIES, Stance, room

DT = 0.02


def run(stance, seconds, moving=False, leg_speed=0.0, tilt=0.03, room_m=0.15):
    out = None
    for _ in range(round(seconds / DT)):
        out = stance.update(moving, leg_speed, tilt, DT, lambda: room_m)
    return out


def test_plants_once_the_legs_are_quiet():
    s = Stance()
    assert not run(s, 0.2)
    assert run(s, 0.5)


def test_never_plants_in_the_middle_of_a_step():
    s = Stance()
    assert not run(s, 5.0, leg_speed=2.0)
    assert not run(s, 0.2)  # quiet for a moment is not enough
    assert not run(s, 0.1, leg_speed=2.0)
    assert not run(s, 0.2)


def test_a_command_ends_it():
    s = Stance()
    assert run(s, 1.0)
    assert not run(s, DT, moving=True)


def test_leaning_over_gives_the_legs_back_for_a_while():
    s = Stance()
    assert run(s, 1.0)
    assert not run(s, DT, tilt=0.14)
    assert not run(s, 0.8)
    assert run(s, 1.0)


def test_does_not_plant_while_leaning():
    assert not run(Stance(), 3.0, tilt=0.2)


FEET = np.array([[0.35, 0.16], [0.35, -0.20], [-0.28, 0.15], [-0.24, -0.19]])  # fl, fr, hl, hr


def test_the_room_is_the_way_from_the_weight_to_the_nearest_edge_between_the_feet():
    assert room(np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]), np.array([0.0, 0.3])) == pytest.approx(0.7)
    assert room(FEET, np.zeros(2)) == pytest.approx(0.15, abs=0.01)
    assert room(FEET, np.array([0.0, 0.2])) < 0  # outside: it falls over


def test_feet_that_stand_badly_take_a_few_more_steps_before_they_are_planted():
    """The robot fell over in a demo when it raised its arm on such feet."""
    s = Stance()
    assert not run(s, 0.5, room_m=ENOUGH_ROOM_M - 0.01)
    assert s.stepping
    assert not run(s, 0.3, leg_speed=3.0, room_m=ENOUGH_ROOM_M + 0.01) and s.stepping
    assert run(s, 2.0, room_m=ENOUGH_ROOM_M + 0.01) and not s.stepping


def test_it_does_not_step_for_ever():
    s = Stance()
    assert run(s, 3.0 * (TRIES + 1), room_m=0.05) and not s.stepping


def test_a_command_ends_the_steps_too():
    s = Stance()
    run(s, 0.5, room_m=0.05)
    run(s, DT, moving=True)
    assert not s.stepping


def test_feet_once_planted_are_not_judged_again():
    s = Stance()
    assert run(s, 1.0)
    assert run(s, 1.0, room_m=0.05) and not s.stepping  # the arm is out: the weight moves
