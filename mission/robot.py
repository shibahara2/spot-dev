"""What Spot can do for an inspection: walk to a point, find a meter with the hand camera, photograph it.

No ROS here: walking is nav.navigator.Navigator, the arm and the camera are mission.hand.Hand.
"""

import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from nav.watch import GoResult
from spotdemo.arm_kin import STOW, ArmKinematics
from spotdemo.camera import HAND, PHOTO
from spotdemo.dial import Dial, crop_dial, find_dial
from spotdemo.gaze import view
from spotdemo.meters import DIAL_M, METERS, Meter
from spotdemo.thermal import (
    ENOUGH,
    EQUIPMENT,
    VIEW_FROM,
    Equipment,
    Scan,
    scan_result,
    thermal_png,
    view_targets,
)
from vlm.client import VlmClient
from vlm.reader import Reading, read_meter

SAME_PLACE_M = 0.30  # a round thing further than this from the registered place is something else
PANS_DEG = (0.0, 25.0, -25.0)
AIM_S = 60.0
CENTRED_M = 0.01  # the dial is in the middle of the picture when it is no further aside
SCAN_S = 90.0
STANDS_M = (0.45, 0.40)  # first, and once more from closer; nearer the dial would not fit the photo


@dataclass(frozen=True)
class Frame:
    t: float
    rgb: np.ndarray
    depth: np.ndarray  # metres along the viewing direction
    q: np.ndarray  # arm joint angles
    thermal: np.ndarray | None = None  # degrees Celsius, a quarter of the size


def _about_z(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def png(rgb: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "PNG")
    return out.getvalue()


class SpotRobot:
    def __init__(self, navigator, hand, leaving: Callable[[str], None] = lambda point: None) -> None:
        """leaving(point) is called when the robot sets off from a point."""
        self.navigator, self.hand, self._leaving = navigator, hand, leaving
        self.at: str | None = "home"  # a point of this floor, or "car"
        self.floor: int | None = 1  # None: it does not know
        self.kin = ArmKinematics.from_json(Path(__file__).resolve().parents[1] / "spotdemo/arm_chain.json")
        self._out = False
        self._dial: np.ndarray | None = None  # the dial found by aim(), in the base frame

    def now(self) -> float:
        return self.hand.now()

    def go_to(self, point: str) -> GoResult:
        if self.at == "car":
            return GoResult(False, "in_car", 0.0)
        if self.floor is None:
            return GoResult(False, "localization_lost", 0.0)
        if not self.stow():
            return GoResult(False, "fell" if self.hand.fallen else "arm_failed", 0.0)
        if self.at is not None:
            self._leaving(self.at)
        result = self.navigator.go_to(point)
        self.at = point if result.ok else None
        return result

    def stow(self) -> bool:
        self._dial = None
        if self._out and self.hand.bring(STOW):
            self._out = False
        return not self._out

    def bring(self, position, direction) -> bool:
        """Hold the hand camera there, looking that way (base frame)."""
        q = self.kin.look(position, direction)
        if q is None:
            return False
        self._out = True
        return self.hand.bring(q)

    def _find(self, frame: Frame, expected: np.ndarray) -> tuple[Dial, np.ndarray] | None:
        """The dial in the picture and its centre in the base frame, given roughly where it is."""
        camera = self.kin.camera(frame.q)
        ahead = (np.linalg.inv(camera) @ np.r_[expected, 1])[:3]
        if ahead[0] < 0.1:
            return None
        dial = find_dial(frame.rgb, HAND.project(ahead), HAND.focal_px * DIAL_M / 2 / ahead[0])
        if dial is None:
            return None
        reach = max(2, round(dial.radius_px / 3))
        u, v = round(dial.u), round(dial.v)
        patch = frame.depth[max(v - reach, 0) : v + reach, max(u - reach, 0) : u + reach]
        patch = patch[np.isfinite(patch) & (patch > 0)]
        if patch.size == 0:
            return None
        left, up = (HAND.width / 2 - dial.u) / HAND.focal_px, (HAND.height / 2 - dial.v) / HAND.focal_px
        centre = (camera @ np.r_[np.array([1, left, up]) * np.median(patch), 1])[:3]
        return (dial, centre) if np.linalg.norm(centre - expected) <= SAME_PLACE_M else None

    def aim(self, meter: Meter, stand_m: float) -> str | None:
        """Point the hand camera at a meter. Returns why not: not_found, arm_failed, camera_down, timeout, fell."""
        self._dial, end = None, self.now() + AIM_S
        body = self.navigator.body_in_building()
        if body is None:
            return "localization_lost"
        expected = (np.linalg.inv(body) @ np.r_[meter.centre, 1])[:3]
        normal = body[:3, :3].T @ (np.cos(meter.yaw), np.sin(meter.yaw), 0.0)
        for pan in PANS_DEG:
            position, direction = view(expected, normal, stand_m)
            found = self._look(position, _about_z(pan) @ direction, expected)
            if isinstance(found, str):
                return found
            if found is not None:  # go again to where the dial really is
                closer = self._look(*view(found[1], normal, stand_m), found[1])
                if isinstance(closer, str):
                    return closer
                if closer is not None:
                    self._dial = closer[1]
                    return self._centre(*view(found[1], normal, stand_m))
            if self.now() > end:
                return "timeout"
        return "not_found"

    def _centre(self, position, direction) -> str | None:
        """The outstretched arm sags: move the camera by what the dial is still aside, or the photo may cut it off."""
        camera = self.kin.camera(self._seen_from)
        aside = (np.linalg.inv(camera) @ np.r_[self._dial, 1])[:3] * (0, 1, 1)
        moved = position + camera[:3, :3] @ aside
        if np.linalg.norm(aside) < CENTRED_M or self.kin.look(moved, direction) is None:
            return None
        better = self._look(moved, direction, self._dial)
        if isinstance(better, str):
            return better
        self._dial = better[1] if better else self._dial
        return None

    def _look(self, position, direction, expected) -> tuple[Dial, np.ndarray] | str | None:
        if not self.bring(position, direction):
            return "fell" if self.hand.fallen else "arm_failed"
        frame = self.hand.frame()
        if frame is None:
            return "camera_down"
        self._seen_from = frame.q
        return self._find(frame, expected)

    def dial_photo(self) -> bytes | None:
        """A new Full HD photo of the dial that aim() found, cut out."""
        taken = self.hand.photo() if self._dial is not None else None
        if taken is None:
            return None
        rgb, q = taken
        ahead = (np.linalg.inv(self.kin.camera(q)) @ np.r_[self._dial, 1])[:3]
        if ahead[0] < 0.1:
            return None
        (u, v), radius = PHOTO.project(ahead), PHOTO.focal_px * DIAL_M / 2 / ahead[0]
        dial = find_dial(rgb, (u, v), radius)
        if dial is None or np.hypot(dial.u - u, dial.v - v) > radius:
            return None
        return crop_dial(rgb, dial)

    def scan_thermal(self, equipment: Equipment) -> Scan | str:
        """Look over the front of the equipment with the thermal camera, or say why there is no verdict."""
        self._dial, end, views = None, self.now() + SCAN_S, []
        body = self.navigator.body_in_building()
        if body is None:
            return "localization_lost"
        try:
            for target in view_targets(equipment):
                at = (np.linalg.inv(body) @ np.r_[target, 1])[:3]
                if not self.bring(VIEW_FROM, at - VIEW_FROM):
                    return "fell" if self.hand.fallen else "arm_failed"
                frame = self.hand.frame(thermal=True)
                if frame is None:
                    return "camera_down"
                camera = body @ self.kin.camera(frame.q)
                depth = frame.depth[2::4, 2::4]
                rays = HAND.rays()[2::4, 2::4]
                points = np.where(np.isfinite(depth), depth, np.nan)[..., None] * rays @ camera[:3, :3].T + camera[:3, 3]
                views.append((frame.thermal, points))
                if self.now() > end:
                    return "timeout"
        finally:
            self.stow()
        scan = scan_result(equipment, views)
        return scan if scan.seen_fraction >= ENOUGH else "not_seen"

    def photograph(self, target: str, kind: str) -> bytes | str:
        """A picture of a meter or of equipment for the report, or the reason why there is none."""
        body = self.navigator.body_in_building()
        if body is None:
            return "localization_lost"
        meter = METERS.get(target)
        middle = meter.centre if meter else view_targets(EQUIPMENT[target])[1]
        try:
            at = (np.linalg.inv(body) @ np.r_[middle, 1])[:3]
            if not self.bring(VIEW_FROM, at - VIEW_FROM):
                return "fell" if self.hand.fallen else "arm_failed"
            frame = self.hand.frame(thermal=kind == "thermal")
            if frame is None:
                return "camera_down"
            return thermal_png(frame.thermal, float(frame.thermal.max())) if kind == "thermal" else png(frame.rgb)
        finally:
            self.stow()


def inspect_meter(robot: SpotRobot, client: VlmClient, meter: Meter) -> tuple[Reading, bytes | None]:
    """Find a meter and have it read; if that fails, once more from closer. Also returns the last photo of it."""
    photo = None

    def take() -> bytes | None:
        nonlocal photo
        new = robot.dial_photo()
        photo = new or photo  # for the report; the VLM must never get the same one twice
        return new

    try:
        for stand in STANDS_M:
            reason = robot.aim(meter, stand)
            if reason in ("arm_failed", "fell", "camera_down", "localization_lost"):
                return Reading(False, None, meter.unit, [], reason), photo
            reading = Reading(False, None, meter.unit, [], reason) if reason else read_meter(client, meter, take)
            if reading.ok:
                break
        return reading, photo
    finally:
        robot.stow()
