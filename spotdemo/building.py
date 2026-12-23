"""The demo substation: the geometry of its two floors, the inspection points, and distances. No simulator needed.

Metres; the origin is the inner south-west corner, x points east, y north. Both floors share x and y.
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


STEEL, CABINET = (0.22, 0.42, 0.32), (0.80, 0.78, 0.66)
FLOOR_HEIGHT_M = 3.5  # from floor 1 to floor 2, which lies right above it


@dataclass(frozen=True)
class Floor:
    """One storey. Its boxes and points count from its own floor, which is at z in the building."""

    number: int
    z: float
    boxes: tuple[Box, ...]
    points: dict[str, Pose2D]
    mapping_route: tuple[tuple[float, float], ...]


SHELL: tuple[Box, ...] = (  # the outer walls with the way into the elevator, the same on every floor
    _on_floor("wall_west", (-0.1, 5.0), (0.2, 10.4, 2.5), WALL),
    _on_floor("wall_east_south", (16.1, 2.1), (0.2, 4.6, 2.5), WALL),
    _on_floor("wall_east_north", (16.1, 7.9), (0.2, 4.6, 2.5), WALL),
    Box("elevator_lintel", (16.1, 5.0, 2.3), (0.2, 1.2, 0.4), WALL),
    _on_floor("wall_south", (8.0, -0.1), (16.0, 0.2, 2.5), WALL),
    _on_floor("wall_north", (8.0, 10.1), (16.0, 0.2, 2.5), WALL),
    _on_floor("elevator_door", (15.95, 5.0), (0.1, 1.2, 2.1), (0.35, 0.45, 0.60)),  # closed
)
AT_THE_ELEVATOR = {"elevator": Pose2D(14.6, 5.0, 0.0), "elevator_call": Pose2D(15.05, 6.0, 0.0)}
SERVICE_POINTS = {"elevator_call"}  # the robot goes there by itself; nobody sends it

_FLOOR1 = Floor(
    1,
    0.0,
    (
        *SHELL,
        _on_floor("partition_south", (10.0, 0.75), (0.2, 1.5, 2.5), INNER),
        _on_floor("partition_middle", (10.0, 5.0), (0.2, 3.0, 2.5), INNER),
        _on_floor("partition_north", (10.0, 9.25), (0.2, 1.5, 2.5), INNER),
        _on_floor("transformer_1", (3.5, 5.0), (2.0, 1.6, 1.8), STEEL),
        _on_floor("transformer_2", (7.0, 5.0), (2.0, 1.6, 2.0), STEEL),
        _on_floor("switchboard", (4.0, 9.65), (3.0, 0.7, 2.0), CABINET),
        _on_floor("control_panel", (8.0, 0.3), (1.6, 0.6, 2.0), CABINET),
        _on_floor("pillar", (13.0, 8.0), (0.5, 0.5, 2.5), WALL),
        _on_floor("bench", (12.5, 0.3), (1.5, 0.5, 0.5), (0.45, 0.30, 0.18)),
    ),
    {
        "home": Pose2D(1.5, 2.0, 0.0),
        "transformer_1": Pose2D(3.5, 3.2, np.pi / 2),
        "elevator": AT_THE_ELEVATOR["elevator"],
        "transformer_2": Pose2D(7.0, 6.8, -np.pi / 2),
        "switchboard": Pose2D(4.0, 8.2, np.pi / 2),
        "elevator_call": AT_THE_ELEVATOR["elevator_call"],
    },
    ((1.5, 2.0), (8.5, 2.5), (12.0, 2.5), (14.5, 3.0), (14.5, 7.0), (12.0, 7.2), (8.5, 7.5), (1.5, 7.5), (1.5, 2.0)),
)
_FLOOR2 = Floor(
    2,
    FLOOR_HEIGHT_M,
    (
        *SHELL,
        _on_floor("partition_south", (9.0, 2.0), (0.2, 4.0, 2.5), INNER),
        _on_floor("partition_north", (9.0, 8.75), (0.2, 2.5, 2.5), INNER),
        _on_floor("switchgear_1", (2.6, 9.65), (3.0, 0.7, 2.2), CABINET),
        _on_floor("switchgear_2", (6.8, 9.65), (3.0, 0.7, 2.2), CABINET),
        _on_floor("battery_rack", (4.5, 3.0), (3.0, 1.0, 1.6), (0.35, 0.38, 0.45)),
        _on_floor("pillar", (12.0, 2.5), (0.5, 0.5, 2.5), WALL),
        _on_floor("locker", (13.5, 9.7), (1.2, 0.6, 1.9), CABINET),
    ),
    {
        "switchgear_1": Pose2D(2.6, 8.2, np.pi / 2),
        "switchgear_2": Pose2D(6.8, 8.2, np.pi / 2),
        "battery_rack": Pose2D(4.5, 4.5, -np.pi / 2),
        **AT_THE_ELEVATOR,
    },
    ((14.6, 5.0), (14.4, 7.6), (11.5, 7.6), (10.8, 5.75), (7.2, 5.75), (6.8, 7.6), (1.4, 7.6), (1.4, 5.5), (1.4, 1.2),
     (7.2, 1.2), (7.3, 5.75), (10.8, 5.75), (10.6, 1.4), (13.8, 1.3), (14.6, 3.2), (14.6, 5.0)),
)  # fmt: skip
FLOORS: dict[int, Floor] = {f.number: f for f in (_FLOOR1, _FLOOR2)}
FLOOR1, POINTS, MAPPING_ROUTE = _FLOOR1.boxes, _FLOOR1.points, _FLOOR1.mapping_route
PATROL: tuple[str, ...] = ("home", "transformer_1", "elevator", "transformer_2", "switchboard", "home")

# The robot seen from above in its body frame; the back includes the arm as it is carried.
ROBOT_HEIGHT_M = 1.3  # with the lidar; also up to where scans look
FOOTPRINT = np.array([[0.55, 0.28], [-0.75, 0.28], [-0.75, -0.28], [0.55, -0.28]])


def outline(pose: Pose2D) -> np.ndarray:
    """The robot's four corners seen from above."""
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


def in_the_way(box: Box) -> bool:
    """Whether the box reaches down to the height of the robot."""
    return box.centre[2] - box.size[2] / 2 < ROBOT_HEIGHT_M


def clearance(pose: Pose2D, boxes) -> float:
    """Shortest distance from the robot's outline to any box; zero or negative when they touch."""
    corners = outline(pose)
    signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) / 2
    return min((_distance(corners, signs * b.size[:2] + b.centre[:2]) for b in filter(in_the_way, boxes)), default=float("inf"))
