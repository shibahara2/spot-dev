"""Floor 1 of the demo substation: its geometry, the inspection points, and distances to it. No simulator needed.

Metres; the origin is the inner south-west corner, x points east, y north.
"""

from dataclasses import dataclass

import numpy as np

Triple = tuple[float, float, float]


@dataclass(frozen=True)
class Box:
    name: str
    centre: Triple
    size: Triple
    colour: Triple


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float


WALL, INNER = (0.72, 0.74, 0.76), (0.62, 0.66, 0.70)


def _on_floor(name: str, xy: tuple[float, float], size: Triple, colour: Triple) -> Box:
    return Box(name, (*xy, size[2] / 2), size, colour)


FLOOR1: tuple[Box, ...] = (
    _on_floor("wall_west", (-0.1, 5.0), (0.2, 10.4, 2.5), WALL),
    _on_floor("wall_east", (16.1, 5.0), (0.2, 10.4, 2.5), WALL),
    _on_floor("wall_south", (8.0, -0.1), (16.0, 0.2, 2.5), WALL),
    _on_floor("wall_north", (8.0, 10.1), (16.0, 0.2, 2.5), WALL),
    _on_floor("partition_south", (10.0, 0.75), (0.2, 1.5, 2.5), INNER),
    _on_floor("partition_middle", (10.0, 5.0), (0.2, 3.0, 2.5), INNER),
    _on_floor("partition_north", (10.0, 9.25), (0.2, 1.5, 2.5), INNER),
    _on_floor("transformer_1", (3.5, 5.0), (2.0, 1.6, 1.8), (0.22, 0.42, 0.32)),
    _on_floor("transformer_2", (7.0, 5.0), (2.0, 1.6, 2.0), (0.22, 0.42, 0.32)),
    _on_floor("switchboard", (4.0, 9.65), (3.0, 0.7, 2.0), (0.80, 0.78, 0.66)),
    _on_floor("control_panel", (8.0, 0.3), (1.6, 0.6, 2.0), (0.80, 0.78, 0.66)),
    _on_floor("pillar", (13.0, 8.0), (0.5, 0.5, 2.5), WALL),
    _on_floor("bench", (12.5, 0.3), (1.5, 0.5, 0.5), (0.45, 0.30, 0.18)),
    _on_floor("elevator_door", (15.95, 5.0), (0.1, 1.2, 2.1), (0.35, 0.45, 0.60)),
)

POINTS: dict[str, Pose2D] = {
    "home": Pose2D(1.5, 2.0, 0.0),
    "transformer_1": Pose2D(3.5, 3.2, np.pi / 2),
    "elevator": Pose2D(14.6, 5.0, 0.0),
    "transformer_2": Pose2D(7.0, 6.8, -np.pi / 2),
    "switchboard": Pose2D(4.0, 8.2, np.pi / 2),
}
PATROL: tuple[str, ...] = ("home", "transformer_1", "elevator", "transformer_2", "switchboard", "home")
MAPPING_ROUTE: tuple[tuple[float, float], ...] = (
    (1.5, 2.0), (8.5, 2.5), (12.0, 2.5), (14.5, 3.0), (14.5, 7.0), (12.0, 7.2), (8.5, 7.5), (1.5, 7.5), (1.5, 2.0),
)  # fmt: skip

# The robot seen from above in its body frame; the back includes the arm as it is carried.
FOOTPRINT = np.array([[0.55, 0.28], [-0.75, 0.28], [-0.75, -0.28], [0.55, -0.28]])


def _corners(pose: Pose2D) -> np.ndarray:
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    return FOOTPRINT @ np.array([[c, s], [-s, c]]) + (pose.x, pose.y)


def _to_segments(points: np.ndarray, polygon: np.ndarray) -> float:
    a, d = polygon, np.roll(polygon, -1, axis=0) - polygon
    along = np.clip(((points[:, None] - a) * d).sum(-1) / (d * d).sum(-1), 0, 1)
    return float(np.linalg.norm(points[:, None] - (a + along[..., None] * d), axis=-1).min())


def _distance(p: np.ndarray, q: np.ndarray) -> float:
    """Distance between convex polygons; minus the smallest overlap when they intersect."""
    edges = np.vstack([np.roll(poly, -1, axis=0) - poly for poly in (p, q)])
    normals = np.c_[-edges[:, 1], edges[:, 0]] / np.linalg.norm(edges, axis=1)[:, None]
    pp, qq = p @ normals.T, q @ normals.T
    gap = np.maximum(qq.min(0) - pp.max(0), pp.min(0) - qq.max(0)).max()
    return float(gap) if gap <= 0 else min(_to_segments(p, q), _to_segments(q, p))


def clearance(pose: Pose2D, boxes) -> float:
    """Shortest distance from the robot's outline to any box; zero or negative when they touch."""
    outline = _corners(pose)
    signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) / 2
    return min((_distance(outline, signs * b.size[:2] + b.centre[:2]) for b in boxes), default=float("inf"))
