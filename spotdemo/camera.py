"""The hand camera's geometry. No simulator needed. Camera frame: x forward, y left, z up."""

from dataclasses import dataclass

import numpy as np

CAMERA_IN_WRIST = (0.10, 0.0, 0.06)  # just above the gripper, looking where the wrist points


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    focal_px: float

    def project(self, point) -> tuple[float, float]:
        """Column and row of a point in the camera frame."""
        x, y, z = point
        return self.width / 2 - self.focal_px * y / x, self.height / 2 - self.focal_px * z / x

    def rays(self) -> np.ndarray:
        """(height, width, 3): a point at depth 1 for every pixel."""
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        left, up = (self.width / 2 - u) / self.focal_px, (self.height / 2 - v) / self.focal_px
        return np.stack([np.ones_like(left), left, up], axis=-1)

    def points(self, depth: np.ndarray) -> np.ndarray:
        """(height, width, 3) points in the camera frame; depth is measured along x."""
        return self.rays() * depth[..., None]


HAND = Camera(640, 480, 549.7)  # 18 mm lens on a 20.955 mm wide sensor
PHOTO = Camera(1920, 1080, 1649.1)  # the same camera, for single pictures: as wide, but less high
