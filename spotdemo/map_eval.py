"""Score a map made by SLAM against the known building. No simulator needed."""

from pathlib import Path

import numpy as np

from spotdemo.building import MAPPING_ROUTE, Pose2D

TOLERANCE_M = 0.10
MIN_SHARE = 0.90
STEP_M = 0.05


def load_map(yaml_path: Path) -> tuple[np.ndarray, float, Pose2D]:
    """Read a map saved by nav2_map_server: grid, resolution, origin.

    The grid holds 0 for free, 100 for occupied, -1 for unknown; row 0 has the lowest y.
    """
    fields = dict(line.split(":", 1) for line in Path(yaml_path).read_text().splitlines() if ":" in line)
    origin = Pose2D(*(float(v) for v in fields["origin"].strip(" []").split(",")))
    raw = (Path(yaml_path).parent / fields["image"].strip()).read_bytes()
    tokens, at = [], 0
    while len(tokens) < 4:  # P5, width, height, maximum, with comment lines in between
        end = raw.index(b"\n", at)
        tokens += raw[at:end].split(b"#")[0].split()
        at = end + 1
    width, height = int(tokens[1]), int(tokens[2])
    shade = np.frombuffer(raw, np.uint8, width * height, at).reshape(height, width)[::-1].astype(int)
    grid = np.full(shade.shape, -1, dtype=np.int8)
    grid[(255 - shade) / 255 > float(fields["occupied_thresh"])] = 100
    grid[(255 - shade) / 255 < float(fields["free_thresh"])] = 0
    return grid, float(fields["resolution"]), origin


def _outlines(boxes) -> np.ndarray:
    """Points every STEP_M along the walls of every box, seen from above."""
    points = []
    for b in boxes:
        (cx, cy), (w, h) = b.centre[:2], b.size[:2]
        xs = np.linspace(cx - w / 2, cx + w / 2, max(2, round(w / STEP_M) + 1))
        ys = np.linspace(cy - h / 2, cy + h / 2, max(2, round(h / STEP_M) + 1))
        points += [np.c_[xs, np.full_like(xs, y)] for y in (cy - h / 2, cy + h / 2)]
        points += [np.c_[np.full_like(ys, x), ys] for x in (cx - w / 2, cx + w / 2)]
    return np.vstack(points)


def _visible(points: np.ndarray, boxes, eyes: np.ndarray) -> np.ndarray:
    """Which points can be seen from at least one eye, without a box in between."""
    seen = np.zeros(len(points), dtype=bool)
    for eye in eyes:
        way = points - eye
        way[way == 0] = 1e-9
        blocked = np.zeros(len(points), dtype=bool)
        for b in boxes:
            low = (np.array(b.centre[:2]) - np.array(b.size[:2]) / 2 - eye) / way
            high = (np.array(b.centre[:2]) + np.array(b.size[:2]) / 2 - eye) / way
            enter, leave = np.minimum(low, high).max(1), np.maximum(low, high).min(1)
            blocked |= (enter < leave) & (enter > 0) & (enter < 1 - 0.02 / np.linalg.norm(way, axis=1))
        seen |= ~blocked
    return seen


def _nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each point of a to the nearest point of b."""
    if not len(b):
        return np.full(len(a), np.inf)
    parts = [part for part in np.array_split(a, 20) if len(part)]
    return np.concatenate([np.linalg.norm(part[:, None] - b, axis=-1).min(1) for part in parts])


def distance_to_boxes(points: np.ndarray, boxes) -> np.ndarray:
    """From each point to the nearest wall of any box, seen from above."""
    return _nearest(points, _outlines(boxes))


def fit_pose(points: np.ndarray, boxes, guess: Pose2D, rounds: int = 60) -> Pose2D:
    """Lay points seen from an unknown pose over the floor plan and return that pose in building coordinates.

    Matches every point with the nearest wall and moves the whole set, again and again (ICP). The guess must be
    within about half a metre and 10 degrees.
    """
    plan = _outlines(boxes)
    points = points[:: max(1, len(points) // 1500)]
    x, y, yaw = guess.x, guess.y, guess.yaw
    for i in range(rounds):
        c, s = np.cos(yaw), np.sin(yaw)
        moved = points @ np.array([[c, s], [-s, c]]) + (x, y)
        distance = np.linalg.norm(moved[:, None] - plan, axis=-1)
        nearest = distance.argmin(1)
        gap = distance[np.arange(len(points)), nearest]
        near = gap < max(0.1, 1.5 * 0.9**i)  # start generous, end strict
        a, b = points[near], plan[nearest[near]]
        ac, bc = a.mean(0), b.mean(0)
        u, v = a - ac, b - bc
        yaw = float(np.arctan2((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum(), (u * v).sum()))
        c, s = np.cos(yaw), np.sin(yaw)
        x, y = bc - np.array([[c, -s], [s, c]]) @ ac
    return Pose2D(float(x), float(y), yaw)


def occupied_points(grid: np.ndarray, resolution: float, origin: Pose2D) -> np.ndarray:
    """Centres of the occupied cells in the map frame."""
    row, col = np.nonzero(grid == 100)
    return np.c_[origin.x + (col + 0.5) * resolution, origin.y + (row + 0.5) * resolution]


def evaluate_map(grid: np.ndarray, resolution: float, origin: Pose2D, boxes, start: Pose2D,
                 route=MAPPING_ROUTE) -> dict:  # fmt: skip
    """The map frame's zero is the pose `start` in building coordinates, where mapping began."""
    x, y = occupied_points(grid, resolution, origin).T
    c, s = np.cos(start.yaw), np.sin(start.yaw)
    occupied = np.c_[start.x + x * c - y * s, start.y + x * s + y * c]
    route = np.array(route)
    eyes = np.vstack([np.linspace(a, b, 6) for a, b in zip(route, route[1:])])
    surface = _outlines(boxes)
    surface = surface[_visible(surface, boxes, eyes)]
    accuracy = float((_nearest(occupied, _outlines(boxes)) <= TOLERANCE_M).mean()) if len(occupied) else 0.0
    coverage = float((_nearest(surface, occupied) <= TOLERANCE_M).mean())
    return {"passed": accuracy >= MIN_SHARE and coverage >= MIN_SHARE, "accuracy": accuracy, "coverage": coverage}
