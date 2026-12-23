import numpy as np
import pytest

from spotdemo.building import FLOORS
from spotdemo.elevator import DOOR_WIDTH_M, IN_CAR, Elevator
from spotdemo.lift_eval import evaluate_rides, evaluate_trip, harm

DT = 0.1


def good_ride():
    """From floor 1 to floor 2, by the elevator's own rules; the robot jumps between its places."""
    lift, rows, pressed = Elevator(1), [], []
    hall = FLOORS[1].points["elevator"]

    def stand(at, seconds, floor=None, wanted=0.0):
        for _ in range(round(seconds / DT)):
            for _ in range(5):
                lift.step(DT / 5, False)
            level = floor if floor is not None else (lift.floor if lift.vz == 0 and lift.state != "moving" else 0)
            z = lift.z if floor is None else FLOORS[floor].z
            rows.append((len(rows) * DT, at.x, at.y, at.yaw, 0.5, 0.01, level, z + 0.5, lift.z, lift.vz, *lift.opening.values(), wanted))

    def press(name):
        pressed.append((len(rows) * DT, name))
        lift.press(name)

    stand(hall, 1, 1)
    press("hall_1")
    stand(hall, 4, 1)
    stand(IN_CAR, 2)
    press("car_2")
    stand(IN_CAR, 20)
    stand(hall, 5, 2)
    a = np.array(rows)
    truth = {"t": a[:, 0], "x": a[:, 1], "y": a[:, 2], "yaw": a[:, 3], "height": a[:, 4], "tilt": a[:, 5],
             "floor": a[:, 6].astype(int), "z": a[:, 7], "car_z": a[:, 8], "car_vz": a[:, 9], "doors": a[:, 10:12],
             "wanted": np.zeros((len(a), 3)), "force": np.zeros(len(a)), "boxes": np.zeros((0, 7)),
             "pressed_t": np.array([t for t, _ in pressed]), "pressed": np.array([n for _, n in pressed])}  # fmt: skip
    claim = {"from": 1, "to": 2, "reason": None, "begun": 0.5, "t": float(a[-1, 0]), "x": 14.65, "y": 5.05, "yaw": 0.0}
    return truth, [claim]


def test_a_good_ride_passes():
    truth, claims = good_ride()
    assert truth["doors"].max() == pytest.approx(DOOR_WIDTH_M)
    result = evaluate_rides(truth, claims)
    assert result["passed"], result


def spoil(name, truth, claims):
    riding = np.flatnonzero(truth["car_vz"] != 0)
    middle = riding[len(riding) // 2]
    if name == "wrong floor":
        truth["floor"][-30:] = 1
    if name == "hall button never pushed":
        truth["pressed"][0] = "hall_2"
    if name == "car button never pushed":
        truth["pressed_t"][1] = -5.0
    if name == "slid while riding":
        truth["x"][middle:] += 0.02
    if name == "told to walk while riding":
        truth["wanted"][middle, 0] = 0.1
    if name == "wrong idea of its place":
        claims[0]["x"] += 0.25
    if name == "fell":
        truth["tilt"][middle] = 1.2
    if name == "door ran into it":
        truth["x"][60:64], truth["doors"][60:64] = 15.9, (0.3, 0.0)  # two of the checks fall into 0.4 s
    if name == "failed":
        claims[0]["reason"] = "door_timeout"


@pytest.mark.parametrize("name", ["wrong floor", "hall button never pushed", "car button never pushed", "slid while riding",
                                  "told to walk while riding", "wrong idea of its place", "fell", "door ran into it",
                                  "failed"])  # fmt: skip
def test_every_single_fault_fails_it(name):
    truth, claims = good_ride()
    spoil(name, truth, claims)
    assert not evaluate_rides(truth, claims)["passed"]


def test_no_ride_is_no_pass():
    truth, _ = good_ride()
    assert not evaluate_rides(truth, [])["passed"]


def test_a_trip_needs_its_arrivals_and_its_number_of_rides():
    truth, claims = good_ride()
    there = [{"point": "elevator", "floor": 2, "ok": True, "reason": None, "t": claims[0]["t"]}]
    assert evaluate_trip(truth, claims, there, ["elevator"], rides=1)["passed"]
    assert not evaluate_trip(truth, claims, there, ["elevator", "home"], rides=1)["passed"]
    assert not evaluate_trip(truth, claims, there, ["elevator"], rides=2)["passed"]
    there[0]["floor"] = 1
    assert not evaluate_trip(truth, claims, there, ["elevator"], rides=1)["passed"]


def test_harm_looks_at_the_boxes_of_the_floor_it_is_on():
    truth, _ = good_ride()
    x, y, _ = FLOORS[2].boxes[-1].centre
    truth["boxes"] = np.array([[0.0, 14.6, 5.0, 0.4, 0.5, 0.5, 0.8]])
    assert harm(truth)["min_clearance_m"] < 0
    truth["x"][:], truth["y"][:], truth["floor"][:] = x, y, 1  # inside a locker of floor 2, but on floor 1
    truth["boxes"] = np.zeros((0, 7))
    assert harm(truth)["min_clearance_m"] > -0.5 and harm(truth)["min_clearance_m"] != harm(truth | {"floor": truth["floor"] + 1})["min_clearance_m"]
