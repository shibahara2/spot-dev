"""Surface temperatures of the equipment, the simulated thermal picture, and the verdict. No simulator needed.

The picture is not a physical simulation: every surface has a temperature given here, and one spot can be hot.
"""

import io
from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spotdemo.building import FLOORS, Box, Triple
from spotdemo.camera import HAND, Camera

AMBIENT_C = 22.0
NOISE_C = 0.5
CAMERA = Camera(HAND.width // 4, HAND.height // 4, HAND.focal_px / 4)
VIEW_FROM = np.array([0.32, 0.0, 0.66])  # the hand camera in the base frame; from here the arm reaches every view
ON_IT_M = 0.15  # a point this close to the equipment counts as part of it
CELL_M = 0.10
ENOUGH = 0.8  # of the front must have been seen for a verdict


@dataclass(frozen=True)
class Equipment:
    name: str  # also the point to stand at, and the box in the building
    label: str
    surface_c: float
    limit_c: float
    floor: int = 1

    @property
    def point(self) -> str:
        return self.name


@dataclass(frozen=True)
class HotSpot:
    centre: Triple
    sigma_m: float


@dataclass(frozen=True)
class Scan:
    max_c: float
    at: Triple | None  # building coordinates
    seen_fraction: float  # of the front
    image: np.ndarray  # the picture with the highest temperature


EQUIPMENT: dict[str, Equipment] = {
    e.name: e
    for e in (
        Equipment("transformer_1", "変圧器1", 45.0, 75.0),
        Equipment("transformer_2", "変圧器2", 48.0, 75.0),
        Equipment("switchboard", "配電盤", 35.0, 75.0),
        Equipment("switchgear_1", "開閉装置1", 38.0, 75.0, floor=2),
        Equipment("switchgear_2", "開閉装置2", 40.0, 75.0, floor=2),
        Equipment("battery_rack", "蓄電池", 30.0, 75.0, floor=2),
    )
}
HOT_SPOTS: dict[str, HotSpot] = {
    "transformer_1": HotSpot((3.5, 4.2, 0.9), 0.08),
    "transformer_2": HotSpot((7.3, 5.8, 1.5), 0.08),
    "switchboard": HotSpot((4.0, 9.3, 1.0), 0.08),
    "switchgear_1": HotSpot((3.1, 9.3, 1.0), 0.08),
    "switchgear_2": HotSpot((6.3, 9.3, 0.8), 0.08),
    "battery_rack": HotSpot((4.9, 3.5, 0.9), 0.08),
}
_BOXES = {e.name: next(b for b in FLOORS[e.floor].boxes if b.name == e.name) for e in EQUIPMENT.values()}


def equipment_on(floors: Iterable[int]) -> dict[str, Equipment]:
    return {name: e for name, e in EQUIPMENT.items() if e.floor in floors}


def _front(equipment: Equipment) -> tuple[Box, float, float]:
    """The box, the y of the face that the robot stands before, and which way that face looks (+1 or -1)."""
    box = _BOXES[equipment.name]
    side = float(np.sign(FLOORS[equipment.floor].points[equipment.point].y - box.centre[1]))
    return box, box.centre[1] + side * box.size[1] / 2, side


def view_targets(equipment: Equipment) -> list[np.ndarray]:
    """Six points on the front to look at, in building coordinates; one row and then back along the other."""
    box, y, _ = _front(equipment)
    across = [box.centre[0] + box.size[0] * part for part in (-1 / 3, 0, 1 / 3)]
    return [np.array([x, y, box.size[2] * h]) for h, row in ((0.75, across), (0.30, across[::-1])) for x in row]


def thermal_image(camera: np.ndarray, boxes, hot: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """(120, 160) degrees Celsius as seen from a 4x4 camera pose; hot names equipment and its hot spot's temperature."""
    eye, rays = camera[:3, 3], CAMERA.rays() @ camera[:3, :3].T
    rays = np.where(np.abs(rays) < 1e-9, 1e-9, rays)
    nearest = np.where(rays[..., 2] < 0, -eye[2] / rays[..., 2], np.inf)  # the floor
    picture = np.full(rays.shape[:2], AMBIENT_C)
    for box in boxes:
        a, b = ((np.array(box.centre) + s * np.array(box.size) / 2 - eye) / rays for s in (-1, 1))
        enter, leave = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
        hit = (enter > 0) & (enter < leave) & (enter < nearest)
        nearest[hit] = enter[hit]
        known = EQUIPMENT.get(box.name)
        picture[hit] = known.surface_c if known else AMBIENT_C
        if known and box.name in hot:
            spot = HOT_SPOTS[box.name]
            away = np.linalg.norm(eye + rays[hit] * enter[hit][:, None] - spot.centre, axis=-1)
            picture[hit] += (hot[box.name] - known.surface_c) * np.exp(-0.5 * (away / spot.sigma_m) ** 2)
    return (picture + rng.normal(0, NOISE_C, picture.shape)).astype(np.float32)


def scan_result(equipment: Equipment, views: list[tuple[np.ndarray, np.ndarray]]) -> Scan:
    """The hottest point that lies on this equipment. Each view is a thermal picture and (120, 160, 3) points."""
    box, y, _ = _front(equipment)
    low = np.array([box.centre[0] - box.size[0] / 2, 0.0])
    cells = np.zeros([max(1, round(n / CELL_M)) for n in (box.size[0], box.size[2])], dtype=bool)
    best = Scan(-np.inf, None, 0.0, np.zeros((CAMERA.height, CAMERA.width), np.float32))
    for picture, points in views:
        on_it = (np.abs(points - box.centre) <= np.array(box.size) / 2 + ON_IT_M).all(-1)  # False for NaN
        on_front = on_it & (np.abs(points[..., 1] - y) <= ON_IT_M)
        i = np.floor((points[on_front][:, [0, 2]] - low) / CELL_M).astype(int)
        i = i[((i >= 0) & (i < cells.shape)).all(-1)]
        cells[i[:, 0], i[:, 1]] = True
        if not on_it.any():
            continue
        smooth = np.where(on_it, cv2.medianBlur(picture.astype(np.float32), 3), -np.inf)
        v, u = np.unravel_index(smooth.argmax(), smooth.shape)
        if smooth[v, u] > best.max_c:
            best = Scan(float(smooth[v, u]), tuple(map(float, points[v, u])), 0.0, picture)
    return Scan(best.max_c, best.at, float(cells.mean()), best.image)


def overheated(scan: Scan, equipment: Equipment) -> bool:
    return scan.max_c >= equipment.limit_c


def thermal_png(image: np.ndarray, max_c: float) -> bytes:
    """A picture for people. The words are in English because the robot's computer has no Japanese font."""
    scaled = np.clip((image - 20.0) / 80.0 * 255, 0, 255).astype(np.uint8)
    colour = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    picture = Image.fromarray(colour).resize((HAND.width, HAND.height), Image.Resampling.BILINEAR)
    pen = ImageDraw.Draw(picture)
    pen.rectangle([0, 0, HAND.width, 34], fill="black")
    pen.text((8, 6), f"SIMULATED thermal image, 20-100 °C, max {max_c:.1f} °C", font=ImageFont.load_default(20), fill="white")
    out = io.BytesIO()
    picture.save(out, "PNG")
    return out.getvalue()
