"""Decide from recorded motion whether the robot walked as commanded. No simulator needed."""

import numpy as np

MIN_HEIGHT_M = 0.30
MAX_TILT_RAD = 0.60
RATIO_RANGE = (0.7, 1.3)
MAX_SIDEWAYS_RATIO = 0.3
MAX_STAND_DRIFT_M = 0.10


def _ratio(actual: float, commanded: float) -> float:
    return float(actual / commanded) if commanded > 1e-9 else 1.0


def evaluate_walk(t: np.ndarray, pos: np.ndarray, rpy: np.ndarray, cmd: np.ndarray) -> dict:
    """Compare base motion with the commands [vx, vy, wz], all sampled at the times t."""
    dt = np.diff(t, prepend=2 * t[0] - t[1])
    linear = np.linalg.norm(cmd[:, :2], axis=1)
    moving = linear > 0
    turning = np.abs(cmd[:, 2]) > 0

    # Progress counts along the commanded direction, as seen from the robot, so walking backwards is negative.
    yaw = np.unwrap(rpy[:, 2])
    step = np.diff(pos[:, :2], axis=0, prepend=pos[:1, :2])
    cos, sin = np.cos(yaw), np.sin(yaw)
    ahead, left = step[:, 0] * cos + step[:, 1] * sin, step[:, 1] * cos - step[:, 0] * sin
    way = cmd[moving, :2] / linear[moving, None]
    travelled = float((ahead[moving] * way[:, 0] + left[moving] * way[:, 1]).sum())
    strayed = float(abs((left[moving] * way[:, 0] - ahead[moving] * way[:, 1]).sum()))

    turned, turn_shift = 0.0, 0.0
    edges = np.flatnonzero(np.diff(np.r_[0, turning.astype(int), 0]))
    for start, stop in zip(edges[::2], edges[1::2]):
        turned += (yaw[stop - 1] - yaw[max(start - 1, 0)]) * np.sign(cmd[start, 2])
        spot = pos[start:stop, :2][~moving[start:stop]]  # the part spent turning in place
        if len(spot):
            turn_shift = max(turn_shift, float(np.linalg.norm(spot - spot[0], axis=1).max()))

    min_height = float(pos[:, 2].min())
    max_tilt = float(np.abs(rpy[:, :2]).max())
    fell = min_height < MIN_HEIGHT_M or max_tilt > MAX_TILT_RAD
    path_ratio = _ratio(travelled, float((linear * dt).sum()))
    sideways_ratio = _ratio(strayed, float((linear * dt).sum())) if moving.any() else 0.0
    yaw_ratio = _ratio(turned, float((np.abs(cmd[:, 2]) * dt).sum()))

    busy = np.flatnonzero(moving | turning)
    stand = pos[(busy[-1] + 1 if busy.size else 0) :, :2]
    drift = float(np.linalg.norm(stand - stand[0], axis=1).max()) if len(stand) else 0.0

    low, high = RATIO_RANGE
    on_course = low <= path_ratio <= high and low <= yaw_ratio <= high and sideways_ratio <= MAX_SIDEWAYS_RATIO
    passed = not fell and on_course and drift <= MAX_STAND_DRIFT_M
    return {
        "passed": bool(passed),
        "fell": bool(fell),
        "min_height_m": min_height,
        "max_tilt_rad": max_tilt,
        "path_ratio": path_ratio,
        "yaw_ratio": yaw_ratio,
        "sideways_ratio": sideways_ratio,
        "turn_shift_m": turn_shift,  # reported, not judged
        "stand_drift_m": drift,
    }
