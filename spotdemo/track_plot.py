"""Draw where the robot really walked onto the map it made. No simulator needed."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from spotdemo.building import FOOTPRINT, POINTS, Pose2D
from spotdemo.map_eval import load_map
from spotdemo.pose import to_map

BLUE, ORANGE, GREEN = (30, 100, 220), (240, 140, 40), (20, 140, 70)


def draw_track(map_yaml: Path, truth: dict, out: Path, scale: int = 4) -> None:
    """The map in grey, the boxes that were put in the way in orange, the points in green, the track in blue."""
    map_yaml = Path(map_yaml)
    grid, resolution, corner = load_map(map_yaml)
    origin = Pose2D(**json.loads(map_yaml.with_name(map_yaml.stem + "_origin.json").read_text()))
    shade = np.where(grid == 100, 0, np.where(grid == 0, 254, 205)).astype(np.uint8)[::-1]
    size = (shade.shape[1] * scale, shade.shape[0] * scale)
    picture = Image.fromarray(shade).convert("RGB").resize(size, Image.Resampling.NEAREST)
    pen = ImageDraw.Draw(picture)

    def pixel(x: float, y: float) -> tuple[float, float]:
        p = to_map(Pose2D(x, y, 0.0), origin)
        return (p.x - corner.x) / resolution * scale, size[1] - 1 - (p.y - corner.y) / resolution * scale

    for _, x, y, _, w, h, _ in truth["boxes"]:
        pen.polygon([pixel(x + i * w / 2, y + j * h / 2) for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))], fill=ORANGE)
    for name, p in POINTS.items():
        c, s = np.cos(p.yaw), np.sin(p.yaw)
        pen.polygon([pixel(p.x + a * c - b * s, p.y + a * s + b * c) for a, b in FOOTPRINT], outline=GREEN)
        if scale > 1:
            pen.text(pixel(p.x - 0.5, p.y + 0.1), name, fill=GREEN)
    pen.line([pixel(x, y) for x, y in zip(truth["x"], truth["y"])], fill=BLUE, width=max(1, scale // 2))
    picture.save(out)
