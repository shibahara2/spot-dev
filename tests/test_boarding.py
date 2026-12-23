import numpy as np
import pytest

from spotdemo.boarding import DoorWatch, car_is_free, door_gap, hall_points, nudge, pose_in_car, steer, way_out_is_free
from spotdemo.building import FLOORS, Box, Pose2D, clearance
from spotdemo.elevator import CAR_WALLS, IN_CAR, door_box
from spotdemo.odometry import wrap
from spotdemo.ramp import ramp
from spotdemo.scan import ideal_scan

HALL = FLOORS[1].points["elevator"]
CRATE = Box("crate", (17.4, 5.0, 0.25), (0.5, 0.5, 0.5), (1, 1, 1))


def around(floor, width, *more, car=True):
    walls = [b for b in FLOORS[floor].boxes if b.name != "elevator_door"]
    return [*walls, door_box(width), *(CAR_WALLS if car else ()), *more]


def scan_at(pose, boxes, rng):
    return ideal_scan(pose, boxes) + rng.normal(0, 0.01, 720)


def off(pose, rng, metres, degrees):
    dx, dy = rng.uniform(-metres, metres, 2)
    return Pose2D(pose.x + dx, pose.y + dy, pose.yaw + np.radians(rng.uniform(-degrees, degrees)))


@pytest.mark.parametrize("width", [0.0, 0.4, 0.8, 1.2])
def test_the_gap_is_measured_from_wherever_the_robot_waits(width):
    rng = np.random.default_rng(0)
    for _ in range(25):
        at = off(HALL, rng, 0.2, 8)
        # seen at an angle, the thick wall hides some of a narrow gap
        assert width - 0.12 <= door_gap(scan_at(at, around(1, width), rng), at) <= width + 0.10


def test_a_door_that_begins_to_close_is_not_open():
    watch, seen = DoorWatch(), []
    widths = [0.0] * 5 + list(np.arange(0, 1.2, 0.06)) + [1.2] * 10 + list(np.arange(1.2, 0, -0.04)) + [0.0] * 3
    for i, width in enumerate(widths):
        seen.append(watch.update(i * 0.1, width + 0.01 * (-1) ** i))
    assert seen[4] == "closed" and seen[24] == "moving"  # wide open, but only just
    assert seen[34] == "open"
    assert "open" not in seen[37:]  # within two scans
    assert seen[-1] == "closed"


def test_a_door_that_opens_again_counts_after_half_a_second():
    watch = DoorWatch()
    states = [watch.update(i * 0.1, w) for i, w in enumerate([1.2] * 8 + [1.1, 1.0, 1.1] + [1.2] * 8)]
    assert states[7] == "open" and states[9] == states[12] == "moving" and states[-1] == "open"


def test_a_box_in_the_car_is_seen_and_the_walls_are_not_a_box():
    rng = np.random.default_rng(1)
    for _ in range(50):
        at = off(HALL, rng, 0.2, 8)
        believed = off(at, rng, 0.03, 1)
        assert car_is_free(scan_at(at, around(1, 1.2), rng), believed)
        assert not car_is_free(scan_at(at, around(1, 1.2, CRATE), rng), believed)


def test_an_empty_shaft_is_not_a_car():
    rng = np.random.default_rng(2)
    for _ in range(20):
        at = off(HALL, rng, 0.2, 8)
        assert pose_in_car(scan_at(at, around(1, 1.2, car=False), rng), at) is None
        assert pose_in_car(scan_at(at, around(1, 1.2), rng), off(at, rng, 0.1, 5)) is not None


@pytest.mark.parametrize("width", [0.0, 1.2])
def test_the_place_in_the_car_is_known_to_three_centimetres(width):
    rng = np.random.default_rng(3)
    for _ in range(50):
        at = off(IN_CAR, rng, 0.15, 8)
        found = pose_in_car(scan_at(at, around(2, width), rng), off(at, rng, 0.15, 8))
        assert np.hypot(found.x - at.x, found.y - at.y) < 0.03 and abs(wrap(found.yaw - at.yaw)) < np.radians(1.5)


@pytest.mark.parametrize(("start", "goal", "backwards"), [(HALL, IN_CAR, False), (IN_CAR, HALL, True)])
def test_steering_ends_near_the_goal_without_touching(start, goal, backwards):
    rng, dt = np.random.default_rng(4), 0.02
    near = [b for b in around(2, 1.2) if b.name.startswith(("car", "elevator", "wall_east"))]
    for _ in range(100):
        at, speed, asked = off(start, rng, 0.12, 5), np.zeros(3), np.zeros(3)
        for i in range(1500):
            if i % 5 == 0:
                told = steer(at, goal, backwards)
                asked = np.zeros(3) if told is None else np.array(told)
                assert abs(asked[0]) <= 0.3 and abs(asked[1]) <= 0.15 and abs(asked[2]) <= 0.3
            speed = ramp(speed, asked, np.array([0.5, 0.5, 1.0]), dt)
            c, s = np.cos(at.yaw), np.sin(at.yaw)
            at = Pose2D(at.x + (speed[0] * c - speed[1] * s) * dt, at.y + (speed[0] * s + speed[1] * c) * dt, at.yaw + speed[2] * dt)
            if i % 10 == 0:  # 6 mm apart
                assert clearance(at, near) > 0.08
            if told is None and not speed.any():
                break
        assert told is None and np.hypot(at.x - goal.x, at.y - goal.y) < 0.10


def test_what_lies_behind_the_door_is_not_part_of_the_hall():
    rng = np.random.default_rng(5)
    points = hall_points(scan_at(HALL, around(1, 1.2), rng), HALL)
    assert len(points) > 300 and (points[:, 0] + HALL.x < 15.95).all()


@pytest.mark.parametrize("width", [0.0, 0.8, 1.2])
def test_the_gap_is_also_measured_from_inside_the_car(width):
    rng = np.random.default_rng(6)
    for _ in range(25):
        at = off(IN_CAR, rng, 0.12, 8)
        assert width - 0.12 <= door_gap(scan_at(at, around(2, width), rng), at) <= width + 0.10


def test_nudging_brings_it_to_the_middle_of_the_car():
    rng, dt = np.random.default_rng(7), 0.02
    walls = [*CAR_WALLS, door_box(0.0)]
    for _ in range(50):
        at, speed, asked = off(IN_CAR, rng, 0.2, 12), np.zeros(3), np.zeros(3)
        for i in range(1000):
            if i % 5 == 0:
                told = nudge(at, IN_CAR)
                asked = np.zeros(3) if told is None else np.array(told)
                assert np.abs(asked).max() <= 0.3
            speed = ramp(speed, asked, np.array([0.5, 0.5, 1.0]), dt)
            c, s = np.cos(at.yaw), np.sin(at.yaw)
            at = Pose2D(at.x + (speed[0] * c - speed[1] * s) * dt, at.y + (speed[0] * s + speed[1] * c) * dt, at.yaw + speed[2] * dt)
        assert np.hypot(at.x - IN_CAR.x, at.y - IN_CAR.y) < 0.10 and abs(at.yaw) < np.radians(5)
        assert clearance(at, walls) > 0.05


def test_someone_behind_the_robot_is_seen_before_it_backs_out():
    rng = np.random.default_rng(8)
    person = Box("person", (14.9, 5.2, 0.9), (0.4, 0.4, 1.8), (1, 1, 1))
    for _ in range(20):
        at = off(IN_CAR, rng, 0.12, 5)
        assert way_out_is_free(scan_at(at, around(2, 1.2), rng), at)
        assert not way_out_is_free(scan_at(at, around(2, 1.2, person), rng), at)


def test_a_first_step_that_turns_the_body_does_not_look_like_a_closing_door():
    """As recorded in Isaac Sim: the odometry is up to 0.07 rad behind the scan for a moment."""
    rng = np.random.default_rng(8)
    for turn in (-0.07, 0.07):
        watch = DoorWatch()
        for i in range(12):
            at = Pose2D(14.55 + 0.003 * i, 5.07, 0.02 + (turn if i > 7 else 0.0))
            believed = Pose2D(at.x, at.y, 0.02)
            state = watch.update(i * 0.1, door_gap(scan_at(at, around(1, 1.2), rng), believed))
            assert i < 6 or state == "open", (turn, i)


def swept(boxes, before, now, rng):
    """A scan of a lidar that goes round clockwise from straight ahead while the body turns, in 36 steps."""
    seen = np.empty(720)
    for k in range(36):
        part = (k + 0.5) / 36
        at = Pose2D(now.x, now.y, before.yaw + part * (now.yaw - before.yaw))
        beams = (np.arange(k * 20, k * 20 + 20)[::-1] * -1 + 359) % 720
        seen[beams] = scan_at(at, boxes, rng)[beams]
    return seen


def first_steps(rng, closing):
    """States of the watch from standing to walking, swinging by 0.12 rad as recorded in Isaac Sim."""
    watch, states, yaws = DoorWatch(), [], [0.0] * 8 + [0.03, 0.08, 0.09, 0.05, -0.01, -0.03] + [-0.03] * 6
    for i in range(1, len(yaws)):
        before, now = Pose2D(14.55, 5.05, yaws[i - 1]), Pose2D(14.55, 5.05, yaws[i])
        width = 1.2 - (0.04 * max(0, i - 8) if closing else 0.0)
        gap = door_gap(swept(around(1, width), before, now, rng), now, before)
        states.append(watch.update(i * 0.1, gap))
    return states


def test_a_first_step_that_turns_the_body_does_not_smear_the_door_shut():
    for seed in range(20):
        assert set(first_steps(np.random.default_rng(seed), closing=False)[6:]) == {"open"}


def test_a_door_that_closes_during_the_first_step_is_still_noticed():
    for seed in range(20):
        states = first_steps(np.random.default_rng(seed), closing=True)
        assert "open" not in states[12:]  # half a second after it began, 20 cm of 120 gone


def test_a_better_idea_of_the_place_is_not_a_closing_door():
    """Seen from another place the same door is a little narrower; what counts is how it goes on from there."""
    watch = DoorWatch()
    for i in range(8):
        watch.update(i * 0.1, 1.21)
    watch.seen_from_elsewhere(1.17)
    assert watch.update(0.8, 1.14) == "open" and watch.update(0.9, 1.09) == "moving"


def test_noise_does_not_close_a_door_that_stays_open():
    """Measured in Isaac Sim: 1.5 cm of noise, and a slow drift because the robot's idea of its place is a little off."""
    for seed in range(200):
        rng, watch = np.random.default_rng(seed), DoorWatch()
        states = [watch.update(i * 0.1, 1.18 - 0.0008 * i + rng.normal(0, 0.012)) for i in range(45)]
        assert set(states[10:]) == {"open"}, seed


def test_through_the_noise_a_closing_door_is_noticed_within_three_scans():
    for seed in range(200):
        rng, watch = np.random.default_rng(seed), DoorWatch()
        states = [watch.update(i * 0.1, 1.18 - 0.04 * max(0, i - 30) + rng.normal(0, 0.012)) for i in range(45)]
        assert "open" not in states[33:], seed
