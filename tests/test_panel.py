import cv2
import numpy as np
import pytest

from spotdemo.camera import HAND
from spotdemo.panel import PANELS, SIZE_M, draw_panel, is_lit, locate

LAMP = (60, 230, 80)


def photo(panel, rng, lit=(), cover=0.0):
    """The panel as the hand camera sees it from somewhere in front, and where its buttons are in the picture."""
    face = np.asarray(draw_panel(panel)).copy()
    h, w = face.shape[:2]
    scale = w / SIZE_M[0]
    for name in lit:
        x, y = panel.buttons[name]
        cv2.circle(face, (round(w / 2 + x * scale), round(h / 2 - y * scale)), round(0.02 * scale), LAMP, -1)
    face[: round(h * cover)] = (190, 140, 75)  # a box in front of it
    yaw, pitch = np.radians(rng.uniform(-20, 20)), np.radians(rng.uniform(-6, 6))
    across, up, away = *rng.uniform(-0.05, 0.05, 2), rng.uniform(0.35, 0.65)
    turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    turn = turn @ np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])

    def seen(x, y):
        return HAND.project(np.array([away, across, up]) + turn @ np.array([0, -x, y]))

    sx, sy = SIZE_M[0] / 2, SIZE_M[1] / 2
    corners = np.float32([seen(-sx, sy), seen(sx, sy), seen(sx, -sy), seen(-sx, -sy)])
    warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), corners)
    picture = np.full((HAND.height, HAND.width, 3), (184, 189, 194), np.uint8)
    # OpenCV 4.6 has no antialiasing when it shrinks a picture this way, so blur it first
    face = cv2.GaussianBlur(face, (0, 0), 0.4 * scale * away / HAND.focal_px)
    picture = cv2.warpPerspective(face, warp, (HAND.width, HAND.height), dst=picture, borderMode=cv2.BORDER_TRANSPARENT)
    noisy = cv2.GaussianBlur(picture, (0, 0), rng.uniform(0.4, 1.0)) * rng.uniform(0.5, 1.2) + rng.normal(0, 4, picture.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), {n: seen(*at) for n, at in panel.buttons.items()}, away


@pytest.fixture(scope="module")
def photos():
    rng, out = np.random.default_rng(0), []
    for i in range(60):
        panel = list(PANELS.values())[i % 3]
        lit = list(panel.buttons)[:1] if i % 2 else []
        out.append((panel, lit, *photo(panel, rng, lit)))
    return out


def test_every_button_is_found_to_two_millimetres(photos):
    for panel, _, rgb, real, away in photos:
        found = locate(rgb, panel)
        assert found is not None and found.keys() == panel.buttons.keys()
        for name, at in found.items():
            assert np.hypot(*np.subtract(at, real[name])) * away / HAND.focal_px < 0.002


def test_no_panel_is_taken_for_another(photos):
    for panel, _, rgb, _, _ in photos:
        assert all(locate(rgb, other) is None for other in PANELS.values() if other is not panel)


def test_a_bare_wall_has_no_panel():
    wall = np.clip(np.random.default_rng(0).normal(180, 4, (480, 640, 3)), 0, 255).astype(np.uint8)
    assert all(locate(wall, panel) is None for panel in PANELS.values())


def test_light_is_told_from_dark(photos):
    for panel, lit, rgb, real, away in photos:
        for name, at in real.items():
            assert is_lit(rgb, at, 0.02 * HAND.focal_px / away) == (name in lit)


def test_a_covered_panel_is_not_found():
    rng = np.random.default_rng(3)
    for panel in PANELS.values():
        rgb, _, _ = photo(panel, rng, cover=0.6)
        assert locate(rgb, panel) is None


def test_a_panel_is_found_in_the_dark_car(photos):
    """With the door shut the wall is at 40 of 255, and the print at 15."""
    rng = np.random.default_rng(4)
    for panel, lit, rgb, real, away in photos:
        dark = np.clip(rgb * 0.12 + 15 + rng.normal(0, 0.7, rgb.shape), 0, 255).astype(np.uint8)
        found = locate(dark, panel)
        assert found is not None
        assert all(np.hypot(*np.subtract(at, real[name])) * away / HAND.focal_px < 0.004 for name, at in found.items())
        assert all(locate(dark, other) is None for other in PANELS.values() if other is not panel)
