"""Find a round dial in a picture near where it should be, and cut it out. No simulator needed."""

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

MARGIN = 1.1  # half the side of the crop, in dial radii


@dataclass(frozen=True)
class Dial:
    u: float
    v: float
    radius_px: float


def find_dial(rgb: np.ndarray, near: tuple[float, float], radius_px: float) -> Dial | None:
    """The circle closest to near, of about the expected radius; None when there is none within two diameters."""
    grey = cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 5)
    smallest, largest = round(radius_px * 0.6), round(radius_px * 1.5)
    found = cv2.HoughCircles(grey, cv2.HOUGH_GRADIENT, dp=1.5, minDist=radius_px / 4, param1=150, param2=60,
                             minRadius=smallest, maxRadius=largest)  # fmt: skip
    if found is None:
        return None
    circles = [Dial(*map(float, c[:3])) for c in found.reshape(-1, found.shape[-1])]
    close = [c for c in circles if np.hypot(c.u - near[0], c.v - near[1]) <= 4 * radius_px]
    if not close:
        return None
    best = min(close, key=lambda c: np.hypot(c.u - near[0], c.v - near[1]))
    # The rim has two edges and the numbers form circles too: of those around one centre take the outermost.
    same = [c for c in close if np.hypot(c.u - best.u, c.v - best.v) < 0.15 * best.radius_px]
    return max(same, key=lambda c: c.radius_px)


def crop_dial(rgb: np.ndarray, dial: Dial, size: int = 512) -> bytes | None:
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
