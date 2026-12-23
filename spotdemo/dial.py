"""Find a round dial in a picture near where it should be, and cut it out. No simulator needed."""

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

DARK = 60  # of 255; the rim is black
ROUND = 0.85  # seen from up to 30 degrees aside
MARGIN = 1.1  # half the side of the crop, in dial radii


@dataclass(frozen=True)
class Dial:
    u: float
    v: float
    radius_px: float


def find_dial(rgb: np.ndarray, near: tuple[float, float], radius_px: float) -> Dial | None:
    """The round black rim closest to near, of about the expected radius; None if none is within two diameters."""
    dark = (rgb.max(axis=-1) < DARK).astype(np.uint8)
    outlines, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    found = []
    for outline in outlines:
        if len(outline) < 2 * radius_px:  # a circle of 0.6 of the radius has more
            continue
        (u, v), axes, _ = cv2.fitEllipse(outline)
        radius = max(axes) / 2
        area = cv2.contourArea(cv2.convexHull(outline))
        whole = min(axes) >= ROUND * max(axes) and area >= ROUND * np.pi * axes[0] * axes[1] / 4
        if whole and 0.6 <= radius / radius_px <= 1.5 and np.hypot(u - near[0], v - near[1]) <= 4 * radius_px:
            found.append(Dial(u, v, radius))
    return min(found, key=lambda d: np.hypot(d.u - near[0], d.v - near[1]), default=None)


def crop_dial(rgb: np.ndarray, dial: Dial, size: int = 1024) -> bytes | None:
    """The dial as a square PNG; None when it is not wholly in the picture."""
    height, width = rgb.shape[:2]
    if min(dial.u, dial.v, width - dial.u, height - dial.v) < dial.radius_px:
        return None
    half = dial.radius_px * MARGIN
    box = (dial.u - half, dial.v - half, dial.u + half, dial.v + half)
    picture = Image.fromarray(rgb).transform((size, size), Image.Transform.EXTENT, box, Image.Resampling.BICUBIC)
    out = io.BytesIO()
    picture.save(out, "PNG")
    return out.getvalue()
