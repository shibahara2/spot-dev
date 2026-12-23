import numpy as np

from spotdemo.boarding import hall_points
from spotdemo.building import FLOORS, Pose2D
from spotdemo.elevator import CAR_WALLS, door_box
from spotdemo.floor_match import share
from spotdemo.scan import ideal_scan

RESOLUTION, ORIGIN = 0.05, Pose2D(-1.0, -1.0, 0.0)


def drawn(floor):
    """A map as SLAM makes it, with the door shut."""
    grid = np.zeros((240, 380), dtype=np.int8)
    y, x = np.mgrid[:240, :380] * RESOLUTION + RESOLUTION / 2 - 1.0
    for b in floor.boxes:
        inside = (abs(x - b.centre[0]) <= b.size[0] / 2) & (abs(y - b.centre[1]) <= b.size[1] / 2)
        grid[inside] = 100
    return grid


def test_the_right_floor_matches_better_than_the_other():
    maps, rng = {n: drawn(f) for n, f in FLOORS.items()}, np.random.default_rng(0)
    for i in range(60):
        number = 1 + i % 2
        boxes = [b for b in FLOORS[number].boxes if b.name != "elevator_door"] + [door_box(1.2), *CAR_WALLS]
        at = Pose2D(14.6 + rng.uniform(-0.3, 0.3), 5.0 + rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2))
        scan = ideal_scan(at, boxes) + rng.normal(0, 0.01, 720)
        points = hall_points(scan, at)
        fits = {n: share(points, at, grid, RESOLUTION, ORIGIN) for n, grid in maps.items()}
        assert fits[number] >= 0.85 and fits[number] >= fits[3 - number] + 0.1


def test_nothing_seen_matches_nothing():
    assert share(np.empty((0, 2)), Pose2D(0, 0, 0), drawn(FLOORS[1]), RESOLUTION, ORIGIN) == 0.0


def test_points_outside_the_map_do_not_match():
    points = np.array([[500.0, 0.0], [0.0, -500.0]])
    assert share(points, Pose2D(0, 0, 0), drawn(FLOORS[1]), RESOLUTION, ORIGIN) == 0.0
