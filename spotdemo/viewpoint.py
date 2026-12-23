"""Where the audience's camera stands. No simulator needed; heights count from the floor of the storey.

It is for the picture only: the robot knows nothing of it.
"""

import numpy as np

from spotdemo.building import Box, Pose2D

SIDES = 8  # directions around the robot from which it may be watched
AWAY_M, HEIGHT_M = 1.8, 3.6  # while it walks: over the walls, which are 2.5 m high
NEAR_M, NEAR_HEIGHT_M = 1.6, 1.5  # while it uses its arm: from beside it
EAST_END_M = 15.8  # the shaft of the elevator begins here, and it is higher than the walls
Point = tuple[float, float, float]


def blocked(eye, target, boxes) -> bool:
    """Whether a box is on the straight line between two points."""
    eye, way = np.asarray(eye, dtype=float), np.subtract(target, eye).astype(float)
    way = np.where(np.abs(way) < 1e-9, 1e-9, way)
    for box in boxes:
        half = np.asarray(box.size) / 2
        a, b = (np.asarray(box.centre) - half - eye) / way, (np.asarray(box.centre) + half - eye) / way
        if max(np.minimum(a, b).max(), 0.0) < min(np.maximum(a, b).min(), 1.0):
            return True
    return False


def _beside(pose: Pose2D, ahead: float, left: float, height: float) -> Point:
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    return pose.x + ahead * c - left * s, pose.y + ahead * s + left * c, height


def viewpoint(pose: Pose2D, boxes: tuple[Box, ...], arm_out: bool, in_car: bool,
              last: int | None) -> tuple[Point, Point, int | None]:  # fmt: skip
    """Eye, target, and the side it looks from, which goes in as last the next time: it changes only when it must."""
    middle = (pose.x, pose.y, 0.4)
    above = (pose.x - 1.6, pose.y - 1.6, 6.5)
    if in_car:
        return above, middle, last
    if arm_out:
        hand = _beside(pose, 0.6, 0.0, 0.9)
        for left in (-NEAR_M, NEAR_M):
            eye = _beside(pose, 0.3, left, NEAR_HEIGHT_M)
            if not blocked(eye, hand, boxes):
                return eye, hand, last
    behind = (pose.yaw + np.pi) / (2 * np.pi / SIDES)
    sides = sorted(range(SIDES), key=lambda i: abs((i - behind + SIDES / 2) % SIDES - SIDES / 2))
    for side in ([] if last is None else [last]) + sides:
        angle = side * 2 * np.pi / SIDES
        eye = (pose.x + AWAY_M * np.cos(angle), pose.y + AWAY_M * np.sin(angle), HEIGHT_M)
        whole = (_beside(pose, ahead, 0.0, 0.5) for ahead in (-0.4, 0.0, 0.4))
        if eye[0] < EAST_END_M and not any(blocked(eye, part, boxes) for part in whole):
            return eye, middle, side
    return above, middle, None
