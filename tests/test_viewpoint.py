import numpy as np
import pytest

from spotdemo.building import FLOORS, Pose2D
from spotdemo.elevator import IN_CAR
from spotdemo.viewpoint import blocked, viewpoint

PLACES = [(n, name, p) for n, f in FLOORS.items() for name, p in f.points.items()]


@pytest.mark.parametrize("floor, name, at", PLACES, ids=[f"{n}-{name}" for n, name, _ in PLACES])
def test_the_arm_at_work_is_seen_from_close_by(floor, name, at):
    eye, target, _ = viewpoint(at, FLOORS[floor].boxes, arm_out=True, in_car=False, last=None)
    assert np.hypot(eye[0] - at.x, eye[1] - at.y) < 1.8 and eye[2] < 2.0
    assert not blocked(eye, target, FLOORS[floor].boxes)


def along(route, step=0.1):
    for (x0, y0), (x1, y1) in zip(route, route[1:]):
        yaw = np.arctan2(y1 - y0, x1 - x0)
        for part in np.arange(0, 1, step / np.hypot(x1 - x0, y1 - y0)):
            yield Pose2D(x0 + part * (x1 - x0), y0 + part * (y1 - y0), yaw)


@pytest.mark.parametrize("floor", FLOORS)
def test_nothing_hides_the_walking_robot(floor):
    boxes, last, hidden, cuts, poses = FLOORS[floor].boxes, None, 0, 0, list(along(FLOORS[floor].mapping_route))
    for pose in poses:
        eye, _, side = viewpoint(pose, boxes, False, False, last)
        hidden += any(blocked(eye, (pose.x + d * np.cos(pose.yaw), pose.y + d * np.sin(pose.yaw), 0.6), boxes) for d in (-0.4, 0, 0.4))
        cuts, last = cuts + (last is not None and side != last), side
    assert hidden <= 0.02 * len(poses)
    assert cuts <= 12  # nobody can follow a camera that keeps jumping


def test_the_side_stays_while_it_is_free():
    at = Pose2D(12.0, 5.0, 0.0)
    for side in range(8):
        assert viewpoint(at, (), False, False, side)[2] == side


def test_the_car_is_seen_from_above():
    eye, target, _ = viewpoint(IN_CAR, FLOORS[1].boxes, arm_out=True, in_car=True, last=3)
    assert eye[2] > 6 and np.hypot(eye[0] - target[0], eye[1] - target[1]) < 2.5
