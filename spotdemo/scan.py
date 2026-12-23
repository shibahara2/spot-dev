"""Turn a 3D lidar cloud into the flat scan that mapping and navigation use. No simulator needed."""

import numpy as np

from spotdemo.building import FOOTPRINT, Pose2D, in_the_way

SELF_MARGIN_M = 0.05


def cloud_to_scan(
    points: np.ndarray, to_footprint: np.ndarray, bins: int = 720, z_range=(0.15, 1.3), max_range: float = 20.0
) -> np.ndarray:
    """Nearest range in each direction from -pi to pi, seen from the footprint frame; inf where nothing is.

    to_footprint is the 4x4 lidar pose in the level footprint frame. It undoes the body's tilt, so the floor
    stays below z_range.
    """
    scan = np.full(bins, np.inf)
    points = points[np.isfinite(points).all(axis=1)]
    p = points @ to_footprint[:3, :3].T + to_footprint[:3, 3]
    low, high = FOOTPRINT.min(0) - SELF_MARGIN_M, FOOTPRINT.max(0) + SELF_MARGIN_M
    own = ((p[:, :2] >= low) & (p[:, :2] <= high)).all(axis=1)
    p = p[~own & (p[:, 2] >= z_range[0]) & (p[:, 2] <= z_range[1])]
    distance = np.hypot(p[:, 0], p[:, 1])
    near = distance <= max_range
    # Bin i is centred on -pi + i * (2 pi / bins).
    index = np.round((np.arctan2(p[near, 1], p[near, 0]) + np.pi) * bins / (2 * np.pi)).astype(int) % bins
    np.minimum.at(scan, index, distance[near])
    return scan


def scan_points(scan: np.ndarray) -> np.ndarray:
    """(n, 2) points in the frame of the scan, without the directions in which nothing was."""
    angle = -np.pi + np.arange(len(scan)) * 2 * np.pi / len(scan)
    seen = np.isfinite(scan)
    return np.c_[np.cos(angle), np.sin(angle)][seen] * scan[seen][:, None]


def ideal_scan(pose: Pose2D, boxes, bins: int = 720) -> np.ndarray:
    """What cloud_to_scan would return at this pose if the lidar were perfect."""
    angle = pose.yaw - np.pi + np.arange(bins) * 2 * np.pi / bins
    way = np.c_[np.cos(angle), np.sin(angle)]
    way[np.abs(way) < 1e-9] = 1e-9
    scan = np.full(bins, np.inf)
    for b in filter(in_the_way, boxes):
        centre, half = np.array(b.centre[:2]) - (pose.x, pose.y), np.array(b.size[:2]) / 2
        low, high = (centre - half) / way, (centre + half) / way
        enter, leave = np.minimum(low, high).max(1), np.maximum(low, high).min(1)
        hit = (enter < leave) & (enter > 0)
        scan[hit] = np.minimum(scan[hit], enter[hit])
    return scan
