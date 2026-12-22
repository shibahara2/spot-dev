"""Decide from recorded motion whether the robot walked as commanded. No simulator needed."""

import numpy as np

MIN_HEIGHT_M = 0.30
MAX_TILT_RAD = 0.60
RATIO_RANGE = (0.7, 1.3)
MAX_STAND_DRIFT_M = 0.10


def _ratio(actual: float, commanded: float) -> float:
    return float(actual / commanded) if commanded > 1e-9 else 1.0


def evaluate_walk(t: np.ndarray, pos: np.ndarray, rpy: np.ndarray, cmd: np.ndarray) -> dict:
    """Compare base motion with the commands [vx, vy, wz], all sampled at the times t."""
    dt = np.diff(t, prepend=2 * t[0] - t[1])
    linear = np.linalg.norm(cmd[:, :2], axis=1)
    moving = linear > 0
    turning = np.abs(cmd[:, 2]) > 0

    # Path length is taken over 0.5 s chords, so body sway does not count as progress.
    stride = max(1, int(round(0.5 / np.median(dt))))
    travelled = 0.0
    turned = 0.0
    yaw = np.unwrap(rpy[:, 2])
    for mask, is_turn in ((moving, False), (turning, True)):
        edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
        for start, stop in zip(edges[::2], edges[1::2]):
            first = max(start - 1, 0)
            if is_turn:
                turned += (yaw[stop - 1] - yaw[first]) * np.sign(cmd[start, 2])
            else:
                samples = np.r_[np.arange(first, stop - 1, stride), stop - 1]
                travelled += np.linalg.norm(np.diff(pos[samples, :2], axis=0), axis=1).sum()

    min_height = float(pos[:, 2].min())
    max_tilt = float(np.abs(rpy[:, :2]).max())
    fell = min_height < MIN_HEIGHT_M or max_tilt > MAX_TILT_RAD
    path_ratio = _ratio(travelled, float((linear * dt).sum()))
    yaw_ratio = _ratio(turned, float((np.abs(cmd[:, 2]) * dt).sum()))

    busy = np.flatnonzero(moving | turning)
    stand = pos[(busy[-1] + 1 if busy.size else 0) :, :2]
    drift = float(np.linalg.norm(stand - stand[0], axis=1).max()) if len(stand) else 0.0

    low, high = RATIO_RANGE
    passed = not fell and low <= path_ratio <= high and low <= yaw_ratio <= high and drift <= MAX_STAND_DRIFT_M
    return {
        "passed": bool(passed),
        "fell": bool(fell),
        "min_height_m": min_height,
        "max_tilt_rad": max_tilt,
        "path_ratio": path_ratio,
        "yaw_ratio": yaw_ratio,
        "stand_drift_m": drift,
    }
