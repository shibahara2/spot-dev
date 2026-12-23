import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from spotdemo.dial import Dial, crop_dial, find_dial
from spotdemo.meters import METERS, RIM, draw_dial

METER = METERS["transformer_1_temp"]


def scene(u, v, diameter=200):
    """A grey cabinet with a dial whose rim has this diameter, centred at (u, v)."""
    picture = Image.new("RGB", (640, 480), (90, 95, 100))
    side = round(diameter / (2 * RIM))
    picture.paste(draw_dial(METER, 40).resize((side, side), Image.LANCZOS), (round(u - side / 2), round(v - side / 2)))
    return np.asarray(picture)


def test_finds_the_dial():
    dial = find_dial(scene(350, 220), near=(320, 240), radius_px=110)
    assert abs(dial.u - 350) <= 4 and abs(dial.v - 220) <= 4 and abs(dial.radius_px - 100) <= 5


def test_ignores_a_circle_somewhere_else():
    assert find_dial(scene(530, 240, 100), near=(130, 240), radius_px=50) is None


def test_ignores_a_circle_of_another_size():
    picture = Image.new("RGB", (640, 480), (90, 95, 100))
    ImageDraw.Draw(picture).ellipse([300, 220, 340, 260], fill="white")
    assert find_dial(np.asarray(picture), near=(320, 240), radius_px=100) is None


def test_blank_picture():
    assert find_dial(np.full((480, 640, 3), 90, np.uint8), near=(320, 240), radius_px=100) is None


def test_the_crop_shows_the_whole_dial():
    crop = np.asarray(Image.open(io.BytesIO(crop_dial(scene(350, 220), Dial(350, 220, 100)))))
    assert crop.shape == (1024, 1024, 3)
    dark = np.nonzero((crop < 60).all(-1))
    assert 20 < dark[1].min() < 80 and 944 < dark[1].max() < 1004  # the rim, with a little around it


def test_a_dial_cut_by_the_edge_is_not_cropped():
    assert crop_dial(scene(350, 220), Dial(50, 240, 100)) is None


@pytest.mark.parametrize("name", ["transformer_1_temp", "switchboard_current"])
@pytest.mark.parametrize("near", [(320, 240), (260, 280)])
def test_the_dial_is_centred_in_pictures_from_the_simulator(name, near):
    """These two misled an earlier version by up to half a radius. The camera looked straight at the dial."""
    rgb = np.asarray(Image.open(Path(__file__).parent / f"data/{name}.png").convert("RGB"))
    dial = find_dial(rgb, near, radius_px=157)
    assert np.hypot(dial.u - 319.5, dial.v - 239.5) < 0.05 * dial.radius_px  # 8 degrees aside, the 3 cm thick rim shows its side


def test_a_dial_partly_covered_is_not_taken_for_a_whole_one():
    picture = scene(320, 240).copy()
    picture[:, 330:] = (120, 90, 60)
    assert find_dial(picture, near=(320, 240), radius_px=100) is None
