"""Can the hand camera look at a dial from wherever the robot comes to stand?"""

from pathlib import Path

import numpy as np
import pytest

from spotdemo.arm_kin import LOOK, ArmKinematics
from spotdemo.gaze import view

KIN = ArmKinematics.from_json(Path(__file__).resolve().parents[1] / "spotdemo/arm_chain.json")


@pytest.fixture(scope="module")
def looks():
    """(dial, normal, joint angles) in the base frame, for 100 arrivals up to 17 cm and 13 degrees off."""
    rng, found = np.random.default_rng(0), []
    for i in range(100):
        dx, dy = rng.uniform(-0.17, 0.17, 2)
        turn = np.radians(rng.uniform(-13, 13))
        c, s = np.cos(turn), np.sin(turn)
        ahead, aside = rng.choice([0.97, 1.07]) - dx, -dy
        dial = np.array([c * ahead + s * aside, -s * ahead + c * aside, 1.2 - 0.504])
        normal = np.array([-c, s, 0.0])
        found.append((dial, normal, KIN.look(*view(dial, normal, (0.35, 0.25)[i % 2]))))
    return found


def test_look_reaches_the_dial_from_wherever_the_robot_stops(looks):
    for dial, normal, q in looks:
        assert q is not None
        camera, tip = KIN.camera(q), KIN.fk(q)[:3, 3]
        ahead = np.linalg.inv(camera) @ np.r_[dial, 1]
        assert abs(ahead[1] / ahead[0]) < 0.06 and abs(ahead[2] / ahead[0]) < 0.1  # near the middle of the picture
        assert (tip - dial) @ normal >= 0.05


def test_the_picture_stays_upright(looks):
    assert all(KIN.camera(q)[2, 2] > 0.97 for _, _, q in looks)


def test_look_says_when_it_cannot():
    assert KIN.look((2.0, 0.0, 0.7), (1.0, 0.0, 0.0)) is None


def test_the_resting_look_is_ahead():
    camera = KIN.camera(LOOK)
    assert camera[:3, 3] == pytest.approx([0.35, 0, 0.70], abs=0.005) and camera[0, 0] > 0.999
