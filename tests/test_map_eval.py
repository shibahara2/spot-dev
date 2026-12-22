import numpy as np

from spotdemo.building import FLOOR1, POINTS, Pose2D
from spotdemo.map_eval import _outlines, evaluate_map, fit_pose

RES, HOME = 0.05, POINTS["home"]
ORIGIN = Pose2D(-2.0, -2.5, 0.0)  # of the grid, in the map frame, whose zero is the home pose


def draw(boxes=FLOOR1, shift=(0.0, 0.0)):
    """Occupancy grid (0 free, 100 occupied, -1 unknown) with the outlines of the boxes; row 0 is the lowest y."""
    grid = np.zeros((240, 380), dtype=np.int8)
    for b in boxes:
        x0, y0 = np.array(b.centre[:2]) - np.array(b.size[:2]) / 2 + shift
        x1, y1 = np.array(b.centre[:2]) + np.array(b.size[:2]) / 2 + shift
        for x, y in [(x, y) for x in np.arange(x0, x1, 0.02) for y in (y0, y1)] + [
            (x, y) for y in np.arange(y0, y1, 0.02) for x in (x0, x1)
        ]:
            col, row = int((x - HOME.x - ORIGIN.x) / RES), int((y - HOME.y - ORIGIN.y) / RES)
            if 0 <= row < 240 and 0 <= col < 380:
                grid[row, col] = 100
    return grid


def test_perfect_map_passes():
    result = evaluate_map(draw(), RES, ORIGIN, FLOOR1, HOME)
    assert result["passed"] and result["accuracy"] > 0.99 and result["coverage"] > 0.99


def test_map_missing_a_room_fails():
    grid = draw()
    grid[:, int((10.2 - HOME.x - ORIGIN.x) / RES) :] = -1
    result = evaluate_map(grid, RES, ORIGIN, FLOOR1, HOME)
    assert not result["passed"] and result["coverage"] < 0.9


def test_map_with_a_doubled_wall_fails():
    result = evaluate_map(np.maximum(draw(), draw(shift=(0.4, 0.4))), RES, ORIGIN, FLOOR1, HOME)
    assert not result["passed"] and result["accuracy"] < 0.9


def test_empty_map_fails_without_crashing():
    result = evaluate_map(np.full((10, 10), -1, np.int8), RES, ORIGIN, FLOOR1, HOME)
    assert not result["passed"] and result["accuracy"] == 0.0


def test_fit_finds_where_the_map_began():
    rng = np.random.default_rng(0)
    true = Pose2D(1.42, 2.05, -0.1)
    building = _outlines(FLOOR1)[::3] + rng.normal(0, 0.02, (len(_outlines(FLOOR1)[::3]), 2))
    c, s = np.cos(true.yaw), np.sin(true.yaw)
    seen = (building - (true.x, true.y)) @ np.array([[c, -s], [s, c]])
    found = fit_pose(seen, FLOOR1, HOME)
    assert np.hypot(found.x - true.x, found.y - true.y) < 0.02 and abs(found.yaw - true.yaw) < 0.005
