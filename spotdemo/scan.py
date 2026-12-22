"""Turn a 3D lidar cloud into the flat scan that mapping and navigation use. No simulator needed."""

import numpy as np

from spotdemo.building import FOOTPRINT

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
