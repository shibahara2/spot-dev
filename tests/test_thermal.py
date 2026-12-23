from pathlib import Path

import numpy as np
import pytest

from spotdemo.arm_kin import ArmKinematics
from spotdemo.building import FLOOR1, FLOORS
from spotdemo.pose import to_matrix, to_quat
from spotdemo.thermal import CAMERA, EQUIPMENT, VIEW_FROM, overheated, scan_result, thermal_image, view_targets

KIN = ArmKinematics.from_json(Path(__file__).resolve().parents[1] / "spotdemo/arm_chain.json")
BOXES = {(f.number, b.name): b for f in FLOORS.values() for b in f.boxes}


def camera_at(position, target):
    forward = np.subtract(target, position) / np.linalg.norm(np.subtract(target, position))
    left = np.cross((0, 0, 1), forward)
    left = left / np.linalg.norm(left)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = np.c_[forward, left, np.cross(forward, left)], position
    return pose


def points_seen(camera, boxes=FLOOR1):
    """What the depth camera would tell, by marching along each ray: slow but independent of the code under test."""
    rays = (CAMERA.rays() @ camera[:3, :3].T).reshape(-1, 3)
    points, going = np.full(rays.shape, np.nan), np.arange(len(rays))
    low, high = (np.array([np.array(b.centre) + s * np.array(b.size) / 2 for b in boxes]) for s in (-1, 1))
    for depth in np.arange(0.2, 6.0, 0.02):
        p = camera[:3, 3] + rays[going] * depth
        hit = p[:, 2] <= 0
        for lo, hi in zip(low, high):
            hit |= ((p >= lo) & (p <= hi)).all(-1)
        points[going[hit]], going = p[hit], going[~hit]
    return points.reshape(CAMERA.height, CAMERA.width, 3)


def scan(name, cameras, hot, seed=0, boxes=FLOOR1):
    rng = np.random.default_rng(seed)
    return scan_result(EQUIPMENT[name], [(thermal_image(c, boxes, hot, rng), points_seen(c, boxes)) for c in cameras])


FACING_2 = camera_at((7.0, 6.45, 1.2), (7.1, 5.8, 1.4))


def test_hot_spot_is_seen_where_it_is():
    found = scan("transformer_2", [FACING_2], {"transformer_2": 92.0})
    assert found.max_c == pytest.approx(92, abs=3) and overheated(found, EQUIPMENT["transformer_2"])
    assert np.linalg.norm(np.subtract(found.at, (7.3, 5.8, 1.5))) < 0.10


def test_a_hot_neighbour_is_not_blamed_on_this_equipment():
    # past the corner of transformer 1, the glowing side of transformer 2 is in the picture
    camera = camera_at((3.5, 6.8, 1.4), (5.23, 5.8, 1.4))
    image = thermal_image(camera, FLOOR1, {"transformer_2": 300.0}, np.random.default_rng(0))
    assert image.max() > 60
    found = scan("transformer_1", [camera], {"transformer_2": 300.0})
    assert found.max_c == pytest.approx(45, abs=2)


def test_a_wall_hides_heat():
    from spotdemo.building import Box

    screen = Box("screen", (7.0, 6.1, 1.25), (3.0, 0.05, 2.5), (1, 1, 1))
    image = thermal_image(FACING_2, [*FLOOR1, screen], {"transformer_2": 92.0}, np.random.default_rng(0))
    assert image.max() < 26


@pytest.mark.parametrize("name", EQUIPMENT)
def test_normal_equipment_is_below_the_limit(name):
    floor = FLOORS[EQUIPMENT[name].floor]
    box, point = BOXES[floor.number, name], floor.points[name]
    camera = camera_at((point.x, point.y, 1.2), (box.centre[0], box.centre[1], 1.2))
    points, rng = points_seen(camera, floor.boxes), np.random.default_rng(5)
    for _ in range(20):
        found = scan_result(EQUIPMENT[name], [(thermal_image(camera, floor.boxes, {}, rng), points)])
        assert not overheated(found, EQUIPMENT[name])
        assert found.max_c == pytest.approx(EQUIPMENT[name].surface_c, abs=2)


def test_too_little_seen_is_no_verdict():
    assert scan("transformer_2", [FACING_2], {}).seen_fraction < 0.8


@pytest.mark.parametrize("name", EQUIPMENT)
def test_six_views_cover_the_front_wherever_the_robot_stops(name):
    floor = FLOORS[EQUIPMENT[name].floor]
    rng, point = np.random.default_rng(2), floor.points[name]
    for _ in range(3):
        dx, dy = rng.uniform(-0.17, 0.17, 2)
        body = to_matrix((point.x + dx, point.y + dy, 0.504), to_quat(0, 0, point.yaw + rng.uniform(-0.22, 0.22)))
        cameras = []
        for target in view_targets(EQUIPMENT[name]):
            seen_from_body = (np.linalg.inv(body) @ np.r_[target, 1])[:3]
            q = KIN.look(VIEW_FROM, seen_from_body - VIEW_FROM)
            assert q is not None
            cameras.append(body @ KIN.camera(q))
        assert scan(name, cameras, {}, boxes=floor.boxes).seen_fraction >= 0.8
