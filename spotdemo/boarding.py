"""Getting in and out of the elevator by what the lidar sees. No simulator needed.

Scans are those of spotdemo.scan: 720 ranges from the robot's footprint frame. Poses are in building coordinates.
"""

from collections import deque

import numpy as np

from spotdemo.building import Box, Pose2D
from spotdemo.elevator import CAR_X, CAR_Y, DOOR_X, DOOR_Y
from spotdemo.map_eval import distance_to_boxes, fit_pose
from spotdemo.odometry import wrap
from spotdemo.scan import scan_points

SILL_X = 16.2  # the far side of the wall; a beam that gets past it went through
ASIDE_M = 0.25  # a wrong heading moves the gap aside by so much; what is there otherwise is wall
OPEN_M, SHUT_M, SHRUNK_M, STEADY_S = 1.1, 0.1, 0.05, 0.5
WALL_MARGIN_M = 0.10
HALL_X = 13.75  # the robot's tail gets no further when it backs out to its place before the elevator
MIN_POINTS, MIN_SHARE, FITS_M = 20, 0.6, 0.05
SPEED, MAX_SIDEWAYS, MAX_TURN = 0.3, 0.15, 0.3
STOP_M = 0.08  # it coasts so far
CLOSE_M, CLOSE_RAD = 0.05, 0.05  # nudging ends here
LANE_M = 0.40  # to each side of the way out

_INSIDE = (  # the faces of the car's walls that can be seen
    Box("back", (CAR_X[1], sum(CAR_Y) / 2, 1.0), (0.0, CAR_Y[1] - CAR_Y[0], 2.0), (0, 0, 0)),
    *(Box("side", (sum(CAR_X) / 2, y, 1.0), (CAR_X[1] - CAR_X[0], 0.0, 2.0), (0, 0, 0)) for y in CAR_Y),
)


def to_building(points: np.ndarray, pose: Pose2D) -> np.ndarray:
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    return points @ np.array([[c, s], [-s, c]]) + (pose.x, pose.y)


def door_gap(scan: np.ndarray, pose: Pose2D, before: Pose2D | None = None) -> float:
    """Width of the widest gap in the doorway, for a robot in front of it or in the car.

    before is the pose one scan earlier, for a robot that moves. The lidar goes round clockwise in the time between, and
    its first and last beams meet straight ahead: without this, a turn smears one side of the doorway by centimetres.
    """
    beam = -np.pi + np.arange(len(scan)) * 2 * np.pi / len(scan)
    before = before or pose
    since = np.where(beam < 0, -beam, 2 * np.pi - beam) / (2 * np.pi)  # 0: as old as before, 1: as new as pose
    x, y = before.x + since * (pose.x - before.x), before.y + since * (pose.y - before.y)
    angle = beam + before.yaw + since * wrap(pose.yaw - before.yaw)
    inwards = pose.x < SILL_X
    towards = np.cos(angle) if inwards else -np.cos(angle)
    depth = SILL_X - x if inwards else x - DOOR_X
    ahead = towards > 0.2
    angle, towards, depth, y, seen = angle[ahead], towards[ahead], depth[ahead], y[ahead], scan[ahead]
    # where a beam leaves the doorway: there the wall's thickness hides nothing more
    crossing = y + depth * np.sin(angle) / towards
    order = np.argsort(crossing)
    crossing, through = crossing[order], (seen * towards > depth + 0.05)[order]
    inside = (crossing > DOOR_Y[0] - ASIDE_M) & (crossing < DOOR_Y[1] + ASIDE_M)
    crossing, through = crossing[inside], through[inside]
    widest, begin = 0.0, None
    step = float(np.median(np.diff(crossing))) if len(crossing) > 1 else 0.0
    for i, clear in enumerate(through):
        if clear:
            begin = crossing[i] if begin is None else begin
            widest = max(widest, float(crossing[i] - begin) + step)
        else:
            begin = None
    return widest


class DoorWatch:
    """Tells an open door from one that moves. Anything that gets narrower is not open, however wide it still is."""

    def __init__(self) -> None:
        self._gaps: deque[float] = deque(maxlen=10)  # of the last second. Their median, as noise makes the widest grow
        self._wide_since: float | None = None

    def update(self, t: float, gap: float) -> str:
        if gap < OPEN_M or (self._gaps and gap < np.median(self._gaps) - SHRUNK_M):
            self._gaps.clear()
            self._wide_since = None
            return "closed" if gap < SHUT_M else "moving"
        self._gaps.append(gap)
        if self._wide_since is None:
            self._wide_since = t
        return "open" if t - self._wide_since >= STEADY_S else "moving"

    def seen_from_elsewhere(self, gap: float) -> None:
        """The same door measured again, with a better idea of where the robot is."""
        self._gaps.clear()
        self._gaps.append(gap)


def _in_car(scan: np.ndarray, pose: Pose2D, margin: float) -> np.ndarray:
    """Points of the scan, in the robot's frame, that lie in the car made larger by this margin on every side."""
    points = scan_points(scan)
    at = to_building(points, pose)
    inside = (at[:, 0] > CAR_X[0] - margin) & (at[:, 0] < CAR_X[1] + margin)
    return points[inside & (at[:, 1] > CAR_Y[0] - margin) & (at[:, 1] < CAR_Y[1] + margin)]


def car_is_free(scan: np.ndarray, pose: Pose2D) -> bool:
    """Whether nothing stands in the car, seen from the hall."""
    return len(_in_car(scan, pose, -WALL_MARGIN_M)) < 3


def pose_in_car(scan: np.ndarray, guess: Pose2D) -> Pose2D | None:
    """Where the robot is by the car's walls, from inside or through the open door; None when there is no car."""
    found = guess
    for margin in (0.4, 0.15):  # seen from the hall, a wrong heading moves the car's back wall far
        points = _in_car(scan, found, margin)
        if len(points) < MIN_POINTS:
            return None
        found = fit_pose(points, _INSIDE, found)
    fits = distance_to_boxes(to_building(points, found), _INSIDE) <= FITS_M
    back = to_building(points[fits], found)[:, 0] > CAR_X[1] - WALL_MARGIN_M
    return found if fits.mean() >= MIN_SHARE and back.sum() >= MIN_POINTS else None


def hall_points(scan: np.ndarray, pose: Pose2D) -> np.ndarray:
    """What belongs to the floor, in the robot's frame; without the car behind the open door."""
    points = scan_points(scan)
    return points[to_building(points, pose)[:, 0] < DOOR_X]


def way_out_is_free(scan: np.ndarray, pose: Pose2D) -> bool:
    """Whether nothing stands where the robot is about to back out to, seen from the car."""
    at = to_building(scan_points(scan), pose)
    behind = (at[:, 0] > HALL_X) & (at[:, 0] < DOOR_X - 0.15)
    return int((behind & (np.abs(at[:, 1] - sum(DOOR_Y) / 2) < LANE_M)).sum()) < 3


def nudge(at: Pose2D, goal: Pose2D) -> tuple[float, float, float] | None:
    """A slow velocity straight to a goal that is near, whichever way; None once it is reached."""
    dx, dy, turn = goal.x - at.x, goal.y - at.y, wrap(goal.yaw - at.yaw)
    away = float(np.hypot(dx, dy))
    if away <= CLOSE_M and abs(turn) <= CLOSE_RAD:
        return None
    c, s = np.cos(at.yaw), np.sin(at.yaw)
    pace = min(MAX_SIDEWAYS, max(0.06, away)) / max(away, 1e-6) if away > CLOSE_M else 0.0
    return (float((dx * c + dy * s) * pace), float((dy * c - dx * s) * pace), float(np.clip(1.5 * turn, -MAX_TURN, MAX_TURN)))


def steer(at: Pose2D, goal: Pose2D, backwards: bool) -> tuple[float, float, float] | None:
    """Velocity towards the goal, facing the way the goal does; None once the robot should stop."""
    c, s = np.cos(goal.yaw), np.sin(goal.yaw)
    dx, dy = goal.x - at.x, goal.y - at.y
    ahead, left = dx * c + dy * s, dy * c - dx * s  # of the robot, in the goal's frame
    if (-ahead if backwards else ahead) <= STOP_M:
        return None
    turn = wrap(goal.yaw - at.yaw)
    along, sideways = (-SPEED if backwards else SPEED), float(np.clip(left, -MAX_SIDEWAYS, MAX_SIDEWAYS))
    c, s = np.cos(turn), np.sin(turn)
    vx, vy = along * c - sideways * s, along * s + sideways * c
    return (float(np.clip(vx, -SPEED, SPEED)), float(np.clip(vy, -MAX_SIDEWAYS, MAX_SIDEWAYS)),
            float(np.clip(1.5 * turn, -MAX_TURN, MAX_TURN)))  # fmt: skip
