"""How well a scan fits a map: tells one floor from the other. No simulator needed."""

import cv2
import numpy as np

from spotdemo.boarding import to_building
from spotdemo.building import Pose2D

NEAR_M = 0.15


def share(points: np.ndarray, pose: Pose2D, grid: np.ndarray, resolution: float, origin: Pose2D) -> float:
    """Part of the points, seen by a robot at this pose in the map's frame, that lie on something in the map."""
    if not len(points):
        return 0.0
    away = cv2.distanceTransform((grid != 100).astype(np.uint8), cv2.DIST_L2, 5) * resolution
    column, row = np.floor((to_building(points, pose) - (origin.x, origin.y)) / resolution).astype(int).T
    inside = (row >= 0) & (row < grid.shape[0]) & (column >= 0) & (column < grid.shape[1])
    return float((away[row[inside], column[inside]] <= NEAR_M).sum() / len(points))
