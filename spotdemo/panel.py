"""The elevator's button panels: what they look like, finding them in a picture, and whether a lamp is on.

No simulator needed. Features alone would accept a wrong panel, because the panels share most of their print; so every
registered panel is laid over the picture, and only the most similar one counts.
"""

from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spotdemo.building import FLOORS, Triple

SIZE_M = (0.20, 0.30)
BUTTON_RADIUS_M = 0.02
PX_PER_M = 2000
INK, METAL = (20, 24, 30), (196, 200, 204)
HALF, QUARTER = 2, 4  # the drawing is shrunk so much for features, and for the comparison
RATIO, RANSAC_PX, MIN_INLIERS = 0.75, 3.0, 12
MIN_SEEN, MIN_ALIKE = 0.6, 0.6
GREENER = 1.3


@dataclass(frozen=True)
class Panel:
    name: str
    title: str
    mark: str  # one large numeral, or nothing
    centre: Triple  # x and y as in the building; z from the floor it is on, or from the car's
    buttons: dict[str, tuple[float, float]]  # metres to the right of the centre and up, as the reader sees it
    words: dict[str, str]  # printed beside each button


PANELS: dict[str, Panel] = {
    p.name: p
    for p in (
        Panel("hall_1", "HALL", "1", (16.0, 6.0, 1.0), {"hall_1": (-0.03, 0.0)}, {"hall_1": "UP"}),
        Panel("hall_2", "HALL", "2", (16.0, 6.0, 1.0), {"hall_2": (-0.03, 0.0)}, {"hall_2": "DOWN"}),
        Panel("car", "CAR", "", (18.15, 5.0, 1.0), {"car_2": (-0.03, 0.05), "car_1": (-0.03, -0.05)},
              {"car_2": "2F", "car_1": "1F"}),
    )
}  # fmt: skip
assert len(FLOORS) == 2  # a third floor needs a panel, too


def draw_panel(panel: Panel) -> Image.Image:
    width, height = (round(s * PX_PER_M) for s in SIZE_M)
    image = Image.new("RGB", (width, height), METAL)
    pen, font = ImageDraw.Draw(image), ImageFont.load_default
    pen.rectangle((6, 6, width - 7, height - 7), outline=(40, 44, 50), width=6)
    pen.text((30, 24), panel.title, font=font(52), fill=INK)
    pen.line((30, 92, width - 30, 92), fill=INK, width=4)
    ring = (BUTTON_RADIUS_M + 0.006) * PX_PER_M
    for name, (x, y) in panel.buttons.items():
        cx, cy = width / 2 + x * PX_PER_M, height / 2 - y * PX_PER_M
        pen.ellipse((cx - ring, cy - ring, cx + ring, cy + ring), fill=(235, 235, 235), outline=(30, 30, 30), width=6)
        pen.text((cx + ring + 18, cy - 30), panel.words[name], font=font(56), fill=INK)
    pen.text((30, height - 70), "SPOT DEMO EV-01", font=font(34), fill=INK)
    if panel.mark:
        pen.text((width - 40, height - 90), panel.mark, font=font(170), fill=INK, anchor="rs")
    return image


def _grey(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _stretched(grey: np.ndarray) -> np.ndarray:
    """From black to white, whatever the light: in the car with its door shut hardly any corner stands out."""
    low, high = np.percentile(grey, (0.5, 99.5))
    return np.clip((grey - low) * (255.0 / max(high - low, 1.0)), 0, 255).astype(np.uint8)


@cache
def _registered(name: str) -> tuple:
    """Corner points and descriptors of a panel's drawing at half size, and the drawing at quarter size."""
    face = np.asarray(draw_panel(PANELS[name]))
    half, quarter = (cv2.resize(face, None, fx=1 / n, fy=1 / n, interpolation=cv2.INTER_AREA) for n in (HALF, QUARTER))
    points, descriptors = cv2.SIFT_create().detectAndCompute(_grey(half), None)
    return np.float32([p.pt for p in points]), descriptors, cv2.GaussianBlur(_grey(quarter).astype(np.float32), (0, 0), 2)


def _lay_over(points: np.ndarray, descriptors, name: str) -> np.ndarray | None:
    """The homography from the half-size drawing to the picture."""
    known, known_descriptors, _ = _registered(name)
    if descriptors is None or len(points) < 2:
        return None
    pairs = [p for p in cv2.BFMatcher().knnMatch(known_descriptors, descriptors, k=2) if len(p) == 2]
    pairs = [a for a, b in pairs if a.distance < RATIO * b.distance]
    if len(pairs) < MIN_INLIERS:
        return None
    source, target = known[[a.queryIdx for a in pairs]], points[[a.trainIdx for a in pairs]]
    laid, good = cv2.findHomography(source, target, cv2.RANSAC, RANSAC_PX)
    return laid if laid is not None and good.sum() >= MIN_INLIERS else None


def _alike(grey: np.ndarray, laid: np.ndarray, name: str) -> float:
    """Correlation of the drawing and the part of the picture where it would be; 0 when too little of it is visible."""
    known = _registered(name)[2]
    size, back = known.shape[::-1], np.linalg.inv(laid @ np.diag([QUARTER / HALF, QUARTER / HALF, 1.0]))
    seen = cv2.warpPerspective(np.full(grey.shape, 255, np.uint8), back, size) > 0
    if seen.mean() < MIN_SEEN:
        return 0.0
    part = cv2.GaussianBlur(cv2.warpPerspective(grey, back, size).astype(np.float32), (0, 0), 2)
    a, b = part[seen] - part[seen].mean(), known[seen] - known[seen].mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def locate(rgb: np.ndarray, panel: Panel) -> dict[str, tuple[float, float]] | None:
    """Column and row of each button, when the picture shows this panel and not another."""
    grey = _stretched(_grey(rgb))
    points, descriptors = cv2.SIFT_create().detectAndCompute(grey, None)
    points = np.float32([p.pt for p in points]).reshape(-1, 2)
    laid = {name: _lay_over(points, descriptors, name) for name in PANELS}
    alike = {name: _alike(grey, h, name) for name, h in laid.items() if h is not None}
    if not alike or max(alike, key=alike.get) != panel.name or alike[panel.name] < MIN_ALIKE:
        return None
    middle, scale = np.array(SIZE_M) / 2, PX_PER_M / HALF
    found = {}
    for name, (x, y) in panel.buttons.items():
        u, v, w = laid[panel.name] @ ((middle[0] + x) * scale, (middle[1] - y) * scale, 1.0)
        found[name] = (float(u / w), float(v / w))
    return found


def is_lit(rgb: np.ndarray, at: tuple[float, float], radius_px: float) -> bool:
    """Whether the middle of the button is clearly green."""
    rows, columns = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
    inside = (columns - at[0]) ** 2 + (rows - at[1]) ** 2 <= (radius_px / 2) ** 2
    if not inside.any():
        return False
    red, green, blue = rgb[inside].mean(0)
    return bool(green > GREENER * max(red, blue))
