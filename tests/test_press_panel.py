"""The hand here is a model: it goes where it is told, touches what is there, and photographs the drawn panel."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from mission.press import press_button
from mission.robot import Frame, SpotRobot
from spotdemo.arm_kin import STOW, ArmKinematics
from spotdemo.building import FLOORS
from spotdemo.camera import HAND
from spotdemo.elevator import IN_CAR
from spotdemo.panel import PANELS, SIZE_M, draw_panel
from spotdemo.pose import to_matrix, to_quat

KIN = ArmKinematics.from_json(Path(__file__).resolve().parents[1] / "spotdemo/arm_chain.json")
CALL = FLOORS[1].points["elevator_call"]
PROUD_M = 0.02


class FakeNavigator:
    def __init__(self, believed):
        self._body = to_matrix((believed.x, believed.y, 0.504), to_quat(0, 0, believed.yaw))

    def body_in_building(self):
        return self._body


class FakeHand:
    """Stands at `at`. Buttons light when they are pushed with 3 N, unless they are dead."""

    def __init__(self, at, panel="hall_1", lit=(), dead=(), obstacle_m=0.0, breaks=None):
        self.body = to_matrix((at.x, at.y, 0.504), to_quat(0, 0, at.yaw))
        self.panel, self.lit, self.dead = panel, set(lit), set(dead)
        self._obstacle, self._breaks = obstacle_m, breaks  # something so far in front of the panel
        self.fallen, self.t, self.q = False, 0.0, STOW.copy()
        self.pushes, self._touching, self.deepest = 0, False, -1.0

    def now(self):
        self.t += 0.02
        return self.t

    def _tip(self):
        return (self.body @ KIN.fk(self.q))[:3, 3]

    def _button_under(self, tip):
        panel = PANELS[self.panel]
        for name, (right, up) in panel.buttons.items():
            at = np.array([panel.centre[0] - PROUD_M, panel.centre[1] - right, panel.centre[2] + up])
            if np.hypot(*(tip - at)[1:]) < 0.02:
                return name, tip[0] - at[0]
        return None, tip[0] - panel.centre[0]

    def force(self):
        name, depth = self._button_under(self._tip())
        if self._obstacle:
            name, depth = None, self._tip()[0] - (PANELS[self.panel].centre[0] - self._obstacle)
        self.deepest = max(self.deepest, depth)
        push = max(0.0, 600.0 * depth)
        if push > 3.0 and not self._touching:
            self.pushes += 1
            if name and name not in self.dead:
                self.lit.add(name)
        self._touching = push > 3.0
        return push

    def bring(self, q):
        if self._breaks == "arm" and not np.allclose(q, STOW):
            return False
        self.q = np.array(q, dtype=float)
        self.t += 1.0
        return not self.fallen

    def follow(self, q):
        if self._breaks == "fall":
            self.fallen = True
        if self._breaks == "crash":
            raise RuntimeError("the arm's driver is gone")
        self.q = self.q + np.clip(np.asarray(q) - self.q, -0.02, 0.02)
        self.t += 0.02

    def joints(self):
        self.t += 0.0
        return self.t, self.q.copy()

    def frame(self, thermal=False):
        if self._breaks == "camera":
            return None
        panel = PANELS.get(self.panel)
        rgb = np.full((HAND.height, HAND.width, 3), (184, 189, 194), np.uint8)
        camera = np.linalg.inv(self.body @ KIN.camera(self.q))
        face = np.asarray(draw_panel(panel)).copy()
        h, w = face.shape[:2]
        for name in self.lit & panel.buttons.keys():
            x, y = panel.buttons[name]
            cv2.circle(face, (round((SIZE_M[0] / 2 + x) * 2000), round((SIZE_M[1] / 2 - y) * 2000)), 40, (60, 230, 80), -1)
        if self._breaks == "covered":
            face[: int(0.6 * h)] = (190, 140, 75)
        x, y, z = panel.centre
        half = SIZE_M[0] / 2, SIZE_M[1] / 2
        corners = [(y + half[0], z + half[1]), (y - half[0], z + half[1]), (y - half[0], z - half[1]), (y + half[0], z - half[1])]
        seen = [(camera @ (x, cy, cz, 1))[:3] for cy, cz in corners]
        if min(p[0] for p in seen) > 0.1:
            warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32([HAND.project(p) for p in seen]))
            face = cv2.GaussianBlur(face, (0, 0), 1.5)
            rgb = cv2.warpPerspective(face, warp, (HAND.width, HAND.height), dst=rgb, borderMode=cv2.BORDER_TRANSPARENT)
        rays = HAND.rays() @ np.linalg.inv(camera)[:3, :3].T
        eye = np.linalg.inv(camera)[:3, 3]
        depth = (x - PROUD_M - eye[0]) / np.where(np.abs(rays[..., 0]) < 1e-6, 1e-6, rays[..., 0])
        return Frame(self.t, rgb, np.where(depth > 0, depth, np.inf).astype(np.float32), self.q.copy())


def robot(at=CALL, believed=None, **hand):
    return SpotRobot(FakeNavigator(believed or at), FakeHand(at, **hand))


def stowed(r):
    return np.allclose(r.hand.q, STOW)


def test_a_press_that_lights_the_button_succeeds():
    rng = np.random.default_rng(0)
    for i in range(6):
        button = ("hall_1", "car_1", "car_2")[i % 3]
        place, panel = (CALL, "hall_1") if button == "hall_1" else (IN_CAR, "car")
        dx, dy = rng.uniform(-0.1, 0.1, 2)
        at = type(place)(place.x + dx, place.y + dy, np.radians(rng.uniform(-8, 8)))
        believed = type(place)(at.x + 0.04, at.y - 0.04, at.yaw + 0.02)
        r = robot(at, believed, panel=panel)
        assert press_button(r, button) is None
        assert r.hand.lit == {button} and r.hand.pushes == 1 and stowed(r)
        assert r.hand.deepest < 0.012  # nor did it bump into the panel on its way


def test_a_lit_button_is_not_pressed_again():
    r = robot(lit={"hall_1"})
    assert press_button(r, "hall_1") is None
    assert r.hand.pushes == 0 and stowed(r)


def test_a_dead_button_is_tried_three_times():
    r = robot(dead={"hall_1"})
    assert press_button(r, "hall_1") == "button_failed"
    assert r.hand.pushes == 3 and stowed(r)


def test_something_in_front_of_the_button_ends_the_push():
    r = robot(obstacle_m=0.08)
    assert press_button(r, "hall_1") == "button_failed"
    assert r.hand.deepest < 0.03 and stowed(r)  # it gave way as soon as it felt something


@pytest.mark.parametrize(("breaks", "reason"), [("arm", "arm_failed"), ("camera", "camera_down"), ("covered", "panel_not_found")])
def test_the_arm_is_stowed_whatever_happens(breaks, reason):
    r = robot(breaks=breaks)
    assert press_button(r, "hall_1") == reason
    assert r.hand.pushes == 0 and stowed(r)


def test_the_arm_is_stowed_when_the_program_breaks():
    r = robot(breaks="crash")
    with pytest.raises(RuntimeError):
        press_button(r, "hall_1")
    assert stowed(r)


def test_another_floors_panel_is_not_pressed():
    r = robot(panel="hall_2")
    assert press_button(r, "hall_1") == "panel_not_found"
    assert r.hand.pushes == 0


def test_a_fall_is_told():
    assert press_button(robot(breaks="fall"), "hall_1") == "fell"


def test_a_lost_robot_does_not_press():
    r = robot()
    r.navigator.body_in_building = lambda: None
    assert press_button(r, "hall_1") == "localization_lost"


def test_joint_angles_that_stop_coming_end_the_push():
    r = robot()
    r.hand.follow = lambda q: None  # and the time stands still
    assert press_button(r, "hall_1") == "arm_failed"
    assert stowed(r)


@pytest.mark.parametrize("button", ["hall_1", "car_1", "car_2"])
def test_the_button_is_reached_wherever_the_robot_stops(button):
    """27 places: up to 17 cm off in both directions and 13 degrees, as for the meters."""
    place, panel = (CALL, "hall_1") if button == "hall_1" else (IN_CAR, "car")
    for dx in (-0.17, 0.0, 0.17):
        for dy in (-0.17, 0.0, 0.17):
            for degrees in (-13, 0, 13):
                r = robot(type(place)(place.x + dx, place.y + dy, np.radians(degrees)), panel=panel)
                assert press_button(r, button) is None, (dx, dy, degrees)
                assert r.hand.deepest < 0.012


def test_in_the_car_a_better_idea_of_the_place_is_used():
    """Measured in Isaac Sim: in the car, which is not on its map, the navigation was 28 cm off."""
    at = type(IN_CAR)(17.32, 4.94, 0.0)
    r = robot(at, type(IN_CAR)(17.04, 4.93, -0.01), panel="car")
    assert press_button(r, "car_2") == "panel_not_found"
    r = robot(at, type(IN_CAR)(17.04, 4.93, -0.01), panel="car")
    assert press_button(r, "car_2", at) is None
