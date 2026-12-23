"""Finding a meter with the hand camera, on pictures drawn for wherever the camera really is."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mission.robot import STANDS_M, Frame, SpotRobot, inspect_meter
from nav.watch import GoResult
from spotdemo.arm_kin import LOOK, STOW, ArmKinematics
from spotdemo.building import FLOOR1
from spotdemo.camera import HAND, PHOTO
from spotdemo.gaze import view
from spotdemo.meters import METERS, RIM, draw_dial
from spotdemo.thermal import EQUIPMENT, overheated, thermal_image
from tests.fakes import ScriptedVlm

KIN = ArmKinematics.from_json(Path(__file__).resolve().parents[1] / "spotdemo/arm_chain.json")
METER = METERS["transformer_1_temp"]


def base(x=3.5, y=3.2, degrees=90.0):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0.504], [0, 0, 0, 1.0]])


class Hand:
    """Sees one dial at a true place, from a robot at a true place."""

    fallen, no_photo, photos, sag = False, False, 0, 0.0

    def __init__(self, robot_at, dial_at=METER.centre):
        self._base, self._dial, self.q, self.asked, self.stuck = robot_at, np.array(dial_at), STOW, [], False
        self._t = 0.0

    def now(self):
        self._t += 0.5
        return self._t

    def bring(self, q):
        self.asked.append(np.array(q))
        if not self.stuck:
            self.q = np.array(q) + (0, 0, self.sag, 0, 0, 0)
        return not self.stuck

    def _picture(self, lens):
        rgb = Image.new("RGB", (lens.width, lens.height), (56, 107, 82))
        at = np.linalg.inv(self._base @ KIN.camera(self.q)) @ np.r_[self._dial, 1]
        if at[0] > 0.05:
            u, v = lens.project(at[:3])
            side = round(lens.focal_px * 0.2 / at[0] / (2 * RIM))
            rgb.paste(draw_dial(METER, 40).resize((side, side)), (round(u - side / 2), round(v - side / 2)))
        return np.asarray(rgb), at[0]

    def frame(self):
        rgb, ahead = self._picture(HAND)
        return Frame(self._t, rgb, np.full((480, 640), ahead if ahead > 0.05 else 5.0, np.float32), self.q)

    def photo(self):
        self.photos += 1
        return None if self.no_photo else (self._picture(PHOTO)[0], self.q)


class Navigator:
    def __init__(self, believed):
        self._believed, self.went = believed, []

    def body_in_building(self):
        return self._believed

    def go_to(self, point):
        self.went.append(point)
        return GoResult(True, None, 1.0)


def robot(true=None, believed=None, **hand):
    return SpotRobot(Navigator(base() if believed is None else believed), Hand(base() if true is None else true, **hand))


@pytest.mark.parametrize("true, believed", [
    (base(), base()),
    (base(3.62, 3.08, 101), base(3.55, 3.12, 98)),  # arrived badly, and the localization is off, too
    (base(3.38, 3.3, 80), base(3.45, 3.22, 84)),
])  # fmt: skip
def test_the_meter_is_found_and_photographed_whole(true, believed):
    for stand in STANDS_M:
        r = robot(true, believed)
        assert r.aim(METER, stand) is None
        assert r.dial_photo() is not None


@pytest.mark.parametrize("sag", [0.035, 0.05])
def test_an_arm_that_sags_still_puts_the_whole_dial_in_the_photo(sag):
    """In the simulator the dial appears 3 cm above the middle; from the nearer stand that cut it off."""

    def aside(r):
        return (np.linalg.inv(r.hand._base @ KIN.camera(r.hand.q)) @ np.r_[METER.centre, 1])[1:3]

    for stand in STANDS_M:
        r = robot()
        r.hand.sag = sag
        r.bring(*view((np.linalg.inv(base()) @ np.r_[METER.centre, 1])[:3], (-1, 0, 0), stand))
        assert 0.025 < aside(r)[1] < 0.05  # it does sag as much as in the simulator, or more
        assert r.aim(METER, stand) is None and np.hypot(*aside(r)) < 0.015
        assert r.dial_photo() is not None


def test_a_reading_uses_two_different_full_hd_photos():
    r, vlm = robot(), ScriptedVlm(dials=[(40, "°C"), (40, "°C")])
    reading, _ = inspect_meter(r, vlm, METER)
    assert reading.value == 40 and r.hand.photos == 2


def test_no_photo_gives_no_value():
    r = robot()
    r.hand.no_photo = True
    reading, photo = inspect_meter(r, ScriptedVlm(), METER)
    assert (reading.ok, reading.value, photo) == (False, None, None) and reading.reason


def test_a_round_thing_in_the_wrong_place_is_not_the_meter():
    r = robot(dial_at=(3.5, 3.67, 1.2))  # half a metre in front of the cabinet
    assert r.aim(METER, 0.35) == "not_found" and r.dial_photo() is None


def test_a_missing_meter_is_looked_for_to_both_sides():
    r = robot(dial_at=(9.0, 9.0, 1.2))
    assert r.aim(METER, 0.35) == "not_found"
    sides = [np.sign(np.round(KIN.camera(q)[1, 0], 1)) for q in r.hand.asked]
    assert {-1, 0, 1} <= set(sides)


def test_an_arm_that_does_not_move_is_told():
    r = robot()
    r.hand.stuck = True
    assert r.aim(METER, 0.35) == "arm_failed"


def test_it_stows_the_arm_before_walking_and_stays_when_it_cannot():
    r = robot()
    r.hand.q = LOOK
    r.aim(METER, 0.35)
    assert r.go_to("switchboard").ok and np.allclose(r.hand.asked[-1], STOW) and r.at == "switchboard"
    r.aim(METER, 0.35)
    r.hand.stuck = True
    result = r.go_to("home")
    assert (result.ok, result.reason) == (False, "arm_failed") and r.navigator.went == ["switchboard"]


class ThermalHand(Hand):
    """Sees a wall of 48 degrees with one hot spot, wherever it looks at transformer 2."""

    blind = False

    def frame(self, thermal=False):
        camera = self._base @ KIN.camera(self.q)
        rays = HAND.rays() @ camera[:3, :3].T
        depth = (5.8 - camera[1, 3]) / rays[..., 1]  # the front lies in the plane y = 5.8
        depth = np.where((depth > 0) & (depth < 5), depth, np.inf).astype(np.float32)
        image = thermal_image(camera, FLOOR1, {"transformer_2": 92.0}, np.random.default_rng(0))
        frame = Frame(self._t, np.zeros((480, 640, 3), np.uint8), depth, self.q, image)
        return None if self.blind else frame


def test_a_scan_finds_the_heat_by_the_robots_own_estimate():
    r = SpotRobot(Navigator(base(7.03, 6.75, -88)), ThermalHand(base(7.0, 6.8, -90)))
    scan = r.scan_thermal(EQUIPMENT["transformer_2"])
    assert overheated(scan, EQUIPMENT["transformer_2"])
    assert np.linalg.norm(np.subtract(scan.at, (7.3, 5.8, 1.5))) < 0.2
    assert np.allclose(r.hand.q, STOW)


def test_a_front_that_was_hardly_seen_gets_no_verdict():
    r = SpotRobot(Navigator(base(7.0, 6.8, -90)), ThermalHand(base(7.0, 6.8, -90), dial_at=(0, 0, 0)))
    r.hand.blind = True
    assert r.scan_thermal(EQUIPMENT["transformer_2"]) == "camera_down"
    r = SpotRobot(Navigator(base(7.0, 8.4, -90)), ThermalHand(base(7.0, 6.8, -90)))  # quite lost
    assert r.scan_thermal(EQUIPMENT["transformer_2"]) == "not_seen"


class Photographer:
    """Finds the meter at once and hands out these photos, one after the other."""

    def __init__(self, *photos):
        self.photos = list(photos)

    def aim(self, meter, stand_m):
        return None

    def dial_photo(self):
        return self.photos.pop(0)

    def stow(self):
        return True


def test_one_photo_never_counts_as_two():
    reading, _ = inspect_meter(Photographer(b"a", None, None), ScriptedVlm(), METER)
    assert not reading.ok
    # Two photos that disagree, and then no new one from closer: the old one must not be read again.
    vlm = ScriptedVlm(dials=[(20, "°C"), (62, "°C"), (62, "°C")])
    reading, photo = inspect_meter(Photographer(b"a", b"b", None, None), vlm, METER)
    assert not reading.ok and photo == b"b"  # which the report still shows
