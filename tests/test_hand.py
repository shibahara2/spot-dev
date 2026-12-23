"""The hand camera's photos, with the ROS libraries replaced: they exist only in the container."""

import io
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from spotdemo.arm_kin import STOW

ROS = "rclpy rclpy.qos sensor_msgs sensor_msgs.msg std_msgs std_msgs.msg".split()


def message(t, grey=0):
    out = io.BytesIO()
    Image.new("RGB", (192, 108), (grey, grey, grey)).save(out, "JPEG")
    stamp = SimpleNamespace(sec=int(t), nanosec=round(t % 1 * 1e9))
    return SimpleNamespace(header=SimpleNamespace(stamp=stamp), data=out.getvalue())


@pytest.fixture
def hand(monkeypatch):
    for name in ROS:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.delitem(sys.modules, "mission.hand", raising=False)
    from mission import hand as module

    h = module.Hand()
    h._q, h.script = STOW, []

    def spin_once(*_, **__):
        """A tenth of a second passes, and what is due arrives."""
        h._t += 0.1
        for m in [m for m in h.script if m[0] <= h._t]:
            h.script.remove(m)
            h._on_photo(m[1])

    module.rclpy.spin_once = spin_once
    yield h
    sys.modules.pop("mission.hand", None)


def test_an_old_photo_is_not_taken_for_a_new_one(hand):
    hand._on_photo(message(0.0, 10))
    asked_about = hand._t + 1.0  # by then the hand has asked
    hand.script = [(asked_about, message(0.05, 20)), (asked_about + 1, message(asked_about + 0.9, 200))]
    rgb, q = hand.photo()
    assert rgb.shape == (108, 192, 3) and abs(int(rgb.mean()) - 200) < 5
    assert np.array_equal(q, STOW)


def test_a_photo_that_never_comes_is_given_up(hand):
    assert hand.photo() is None
