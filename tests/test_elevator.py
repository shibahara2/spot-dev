import numpy as np
import pytest

from spotdemo.building import FLOORS
from spotdemo.elevator import DOOR_WIDTH_M, Elevator

DT = 0.02
BUTTONS = ("hall_1", "hall_2", "car_1", "car_2")


def run(lift, seconds, busy=False, until=None):
    """Seconds that passed until the condition held, or None."""
    for i in range(round(seconds / DT)):
        if until and until():
            return i * DT
        lift.step(DT, busy)
    return None if until else seconds


def is_open(lift, floor):
    return lambda: lift.opening[floor] >= DOOR_WIDTH_M


def is_shut(lift, floor):
    return lambda: lift.opening[floor] == 0


def test_a_call_brings_the_car_and_then_opens():
    lift = Elevator(floor=1)
    lift.press("hall_2")
    while lift.z < FLOORS[2].z:
        assert lift.opening == {1: 0, 2: 0}
        lift.step(DT, False)
    assert run(lift, 5, until=is_open(lift, 2)) == pytest.approx(2.0, abs=0.1)
    assert lift.opening[1] == 0


def pushed_at_random():
    for seed in range(100):
        rng = np.random.default_rng(seed)
        lift = Elevator(floor=int(rng.integers(1, 3)), dwell_s=float(rng.uniform(1, 30)))
        pushes = {int(i): BUTTONS[rng.integers(4)] for i in rng.integers(0, 10000, 12)}
        before = lift.z, lift.vz
        for i in range(10000):
            if i in pushes:
                lift.press(pushes[i])
            lift.step(DT, bool(i // 500 % 7 == seed % 7))
            yield lift, before
            before = lift.z, lift.vz


def test_the_car_and_its_doors_keep_the_rules():
    moved = opened = 0
    for lift, (z, vz) in pushed_at_random():
        for floor, width in lift.opening.items():
            assert 0 <= width <= DOOR_WIDTH_M
            if width > 0:
                opened += 1
                assert abs(lift.z - FLOORS[floor].z) < 1e-3 and lift.vz == 0 and lift.z == z
        assert abs(lift.vz) <= 0.5 + 1e-9 and abs(lift.vz - vz) <= 0.3 * DT + 1e-9
        assert abs(lift.z - z) <= 0.5 * DT + 1e-9
        moved += lift.z != z
    assert moved > 1000 and opened > 1000


def test_the_door_waits_thirty_seconds_or_three_after_a_car_button():
    lift = Elevator(floor=1)
    lift.press("hall_1")
    run(lift, 5, until=is_open(lift, 1))
    assert run(lift, 60, until=lambda: lift.opening[1] < DOOR_WIDTH_M) == pytest.approx(30, abs=0.1)
    lift.press("hall_1")
    run(lift, 5, until=is_open(lift, 1))
    lift.press("car_2")
    assert run(lift, 60, until=lambda: lift.opening[1] < DOOR_WIDTH_M) == pytest.approx(3, abs=0.1)


def test_it_takes_three_seconds_to_close():
    lift = Elevator(floor=1, dwell_s=1)
    lift.press("hall_1")
    run(lift, 5, until=is_open(lift, 1))
    run(lift, 5, until=lambda: lift.opening[1] < DOOR_WIDTH_M)
    assert run(lift, 5, until=is_shut(lift, 1)) == pytest.approx(3.0, abs=0.1)


def test_a_busy_doorway_keeps_the_door_open_and_opens_it_again():
    lift = Elevator(floor=1, dwell_s=2)
    lift.press("hall_1")
    run(lift, 5, until=is_open(lift, 1))
    run(lift, 20, busy=True)
    assert lift.opening[1] == DOOR_WIDTH_M
    assert run(lift, 10, until=lambda: lift.opening[1] < 0.6) is not None
    run(lift, 3, busy=True)
    assert lift.opening[1] == DOOR_WIDTH_M


def test_the_light_stays_until_the_door_begins_to_close():
    lift = Elevator(floor=1, dwell_s=2)
    lift.press("hall_2")
    assert lift.lit == {"hall_2"}
    run(lift, 30, until=is_open(lift, 2))
    lift.press("car_1")
    assert lift.lit == {"hall_2", "car_1"}
    run(lift, 10, until=lambda: lift.opening[2] < DOOR_WIDTH_M)
    assert lift.lit == {"car_1"}  # that one is still to be served
    run(lift, 30, until=is_open(lift, 1))
    assert lift.lit == {"car_1"}
    run(lift, 10, until=lambda: lift.opening[1] < DOOR_WIDTH_M)
    assert lift.lit == set()


def test_pressing_the_present_floor_reopens_the_door():
    lift = Elevator(floor=1, dwell_s=1)
    lift.press("hall_1")
    run(lift, 5, until=is_open(lift, 1))
    run(lift, 10, until=lambda: lift.opening[1] < 0.6)
    lift.press("hall_1")
    run(lift, 1.5)
    assert lift.opening[1] == DOOR_WIDTH_M


def test_both_floors_are_served_when_both_were_called():
    lift = Elevator(floor=1, dwell_s=2)
    lift.press("hall_1")
    lift.press("car_2")
    assert run(lift, 5, until=is_open(lift, 1)) is not None
    assert run(lift, 40, until=is_open(lift, 2)) is not None
