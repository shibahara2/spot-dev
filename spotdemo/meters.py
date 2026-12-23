"""The meters: where they hang, what their dials look like. No simulator needed.

The VLM reads dials with a number at every tenth or so of the range reliably, and coarser ones not.
"""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spotdemo.building import Triple

DIAL_M = 0.20  # diameter of the rim
RIM = 0.46  # radius of the rim in a picture of the face, as a part of its side
START_DEG, SWEEP_DEG = 225.0, 270.0


@dataclass(frozen=True)
class Meter:
    name: str
    label: str
    point: str  # where the robot stands to read it; also the equipment it belongs to
    centre: Triple
    yaw: float  # the direction the dial faces
    low: float
    high: float
    major: float  # between numbers
    minor: float  # between ticks
    unit: str
    limit: float  # more than this is abnormal
    usual: float
    floor: int = 1

    @property
    def span(self) -> float:
        return self.high - self.low


METERS: dict[str, Meter] = {
    m.name: m
    for m in (
        Meter("transformer_1_temp", "変圧器1 温度計", "transformer_1", (3.5, 4.17, 1.2), -math.pi / 2,
              0, 100, 10, 2, "°C", 80, 62),
        Meter("switchboard_current", "配電盤 電流計", "switchboard", (4.0, 9.27, 1.2), -math.pi / 2,
              0, 150, 10, 5, "A", 120, 80),
        Meter("switchgear_1_voltage", "開閉装置1 電圧計", "switchgear_1", (2.6, 9.27, 1.2), -math.pi / 2,
              0, 10, 1, 0.2, "kV", 7.5, 6.6, floor=2),
        Meter("switchgear_2_temp", "開閉装置2 温度計", "switchgear_2", (6.8, 9.27, 1.2), -math.pi / 2,
              0, 100, 10, 2, "°C", 80, 45, floor=2),
    )
}  # fmt: skip


def meters_on(floors: Iterable[int]) -> dict[str, Meter]:
    return {name: m for name, m in METERS.items() if m.floor in floors}


def sweep(meters: dict[str, Meter], seed: int, steps: int = 8) -> Iterator[dict[str, float]]:
    """Values to try the reading with: each part of every range once, in an order of the seed."""
    rng = np.random.default_rng(seed)
    orders = {name: rng.permutation(steps) for name in meters}
    for i in range(steps):
        yield {name: float(m.low + m.span * (0.03 + 0.94 * (orders[name][i] + rng.uniform()) / steps))
               for name, m in meters.items()}  # fmt: skip


def needle_angle(meter: Meter, value: float) -> float:
    """Seen from the front: 0 points right, counterclockwise is positive."""
    return math.radians(START_DEG - SWEEP_DEG * (value - meter.low) / meter.span)


def _towards(size: int, angle: float, part: float) -> tuple[float, float]:
    """A point at this part of the white face's radius."""
    r = size * RIM * 0.93 * part
    return size / 2 + r * math.cos(angle), size / 2 - r * math.sin(angle)


def _font(size: float):
    return ImageFont.load_default(round(size))


def draw_face(meter: Meter, size: int = 1024) -> Image.Image:
    image = Image.new("RGB", (size, size), (90, 95, 100))
    pen, c = ImageDraw.Draw(image), size / 2
    for radius, colour in ((size * RIM, (30, 30, 30)), (size * RIM * 0.93, "white")):
        pen.ellipse([c - radius, c - radius, c + radius, c + radius], fill=colour)
    for i in range(round(meter.span / meter.minor) + 1):
        value = meter.low + i * meter.minor
        angle, numbered = needle_angle(meter, value), i % round(meter.major / meter.minor) == 0
        ends = [_towards(size, angle, 0.95), _towards(size, angle, 0.82 if numbered else 0.89)]
        pen.line(ends, fill="black", width=max(1, round(size * (0.009 if numbered else 0.004))))
        if numbered:
            pen.text(_towards(size, angle, 0.68), f"{value:g}", font=_font(size * 0.05), fill="black", anchor="mm")
    pen.text((c, c + size * RIM * 0.42), meter.unit, font=_font(size * 0.07), fill="black", anchor="mm")
    return image


def draw_dial(meter: Meter, value: float, size: int = 1024) -> Image.Image:
    """The face with its needle, for trying things out without the simulator."""
    image = draw_face(meter, size)
    pen, c, angle = ImageDraw.Draw(image), size / 2, needle_angle(meter, value)
    side = size * 0.012
    dx, dy = side * math.sin(angle), side * math.cos(angle)
    pen.polygon([_towards(size, angle, 0.86), (c + dx, c + dy), _towards(size, angle, -0.18), (c - dx, c - dy)],
                fill=(200, 20, 20))  # fmt: skip
    pen.ellipse([c - size * 0.03, c - size * 0.03, c + size * 0.03, c + size * 0.03], fill="black")
    return image
