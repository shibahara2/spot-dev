"""Press a button of the elevator: find its panel with the hand camera, push until it gives, look whether it is lit."""

import numpy as np

from mission.robot import Frame, SpotRobot
from spotdemo.building import Pose2D
from spotdemo.camera import HAND
from spotdemo.gaze import view
from spotdemo.panel import BUTTON_RADIUS_M, PANELS, Panel, is_lit, locate
from spotdemo.pose import to_matrix, to_quat
from spotdemo.press import PressController

# Distance from the panel and height of the camera. From above: the arm cannot fold up far enough to look level at a
# near button. The search for the angles sometimes gets stuck, never for all four (750 places tried).
LOOK_FROM = ((0.40, 0.65), (0.45, 0.65), (0.40, 0.60), (0.35, 0.65))
SAME_PLACE_M = 0.30  # a panel further than this from the registered place is something else
TRIES = 3
ELBOW_UP = np.array([0.0, -1.6, 1.8, 0.0, -0.2, 0.0])  # where the search for the angles below begins
BEFORE_M = 0.16  # the fingertip waits so far in front of the button, clear of the standoff of a push
FACING = np.array([-1.0, 0.0, 0.0])  # all panels look west
SAG_M = 0.05  # the arm hangs lower than asked; at most this much is made up for
LAMP_S = 0.5


def panel_of(button: str) -> Panel:
    return next(p for p in PANELS.values() if button in p.buttons)


def _place(frame: Frame, camera: np.ndarray, at: tuple[float, float]) -> np.ndarray | None:
    """Where the button's front is, by the depth picture; in the base frame."""
    u, v = round(at[0]), round(at[1])
    if not (0 <= u < HAND.width and 0 <= v < HAND.height):
        return None
    patch = frame.depth[max(v - 3, 0) : v + 4, max(u - 3, 0) : u + 4]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    if not patch.size:
        return None
    ray = np.array([1.0, (HAND.width / 2 - at[0]) / HAND.focal_px, (HAND.height / 2 - at[1]) / HAND.focal_px])
    return (camera @ np.r_[ray * np.median(patch), 1.0])[:3]


def _look(robot: SpotRobot, button: str, expected: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, bool] | str:
    """The button's front in the base frame and whether it is lit, or why not."""
    panel = panel_of(button)
    places = [np.r_[view(expected, normal, away)[0][:2], height] for away, height in LOOK_FROM]
    position = next((at for at in places if robot.kin.look(at, expected - at) is not None), None)
    if position is None or not robot.bring(position, expected - position):
        return "fell" if robot.hand.fallen else "arm_failed"
    frame = robot.hand.frame()
    if frame is None:
        return "camera_down"
    found = locate(frame.rgb, panel)
    if found is None:
        return "panel_not_found"
    camera = robot.kin.camera(frame.q)
    place = _place(frame, camera, found[button])
    if place is None or np.linalg.norm(place - expected) > SAME_PLACE_M:
        return "panel_not_found"
    away = (np.linalg.inv(camera) @ np.r_[place, 1.0])[0]
    return place, is_lit(frame.rgb, found[button], BUTTON_RADIUS_M * HAND.focal_px / away)


def _ready(kin, place: np.ndarray, normal: np.ndarray) -> np.ndarray | None:
    """Arm angles with the fingertip in front of the button, pointing at it."""
    q, goal = ELBOW_UP, place + BEFORE_M * normal
    for _ in range(300):
        q = kin.ik_step(q, goal, -normal)
        if np.linalg.norm(kin.fk(q)[:3, 3] - goal) < 0.005:
            return q
    return None


def _push(robot: SpotRobot, place: np.ndarray, normal: np.ndarray) -> str | None:
    """One push. The robot stands still, so the base frame does for a fixed one. Returns why it failed."""
    hand, kin = robot.hand, robot.kin
    ready = _ready(kin, place, normal)
    if ready is None or not hand.bring(ready):
        return "fell" if hand.fallen else "arm_failed"
    press, lead = PressController(place, normal), np.zeros(3)
    target, last = ready, None
    while press.state not in ("DONE", "FAILED"):
        if hand.fallen:
            return "fell"
        t, q = hand.joints()
        if t == last:  # nothing comes from the arm any more
            return "arm_failed"
        last = t
        tip = kin.fk(q)[:3, 3]
        goal = press.update(t, tip, hand.force())
        lead = np.clip(lead + 0.05 * (goal - tip), -SAG_M, SAG_M)
        target = kin.ik_step(target, goal + lead, -normal)
        hand.follow(target)
    return press.reason


def _on_the_floor(x: float, y: float, yaw: float) -> np.ndarray:
    return to_matrix((x, y, 0.0), to_quat(0, 0, yaw))


def press_button(robot: SpotRobot, button: str, at: Pose2D | None = None) -> str | None:
    """Press until the lamp is on, three times at most. None means that it is on; otherwise the reason.

    The panel is looked for again after every push: the lamp decides, not the push. at is where the robot stands, if that
    is known better than by the navigation, whose map knows no car.
    """
    body = robot.navigator.body_in_building()
    if body is None:
        return "localization_lost"
    if at is not None:
        x, y, yaw = body[0, 3], body[1, 3], np.arctan2(body[1, 0], body[0, 0])
        body = _on_the_floor(at.x, at.y, at.yaw) @ np.linalg.inv(_on_the_floor(x, y, yaw)) @ body  # keeps height and tilt
    panel = panel_of(button)
    right, up = panel.buttons[button]
    registered = np.array([panel.centre[0], panel.centre[1] - right, panel.centre[2] + up])
    expected, normal = (np.linalg.inv(body) @ np.r_[registered, 1.0])[:3], body[:3, :3].T @ FACING
    try:
        reason = None
        for attempt in range(TRIES + 1):
            seen = _look(robot, button, expected, normal)
            if isinstance(seen, str):
                reason = seen
                if seen != "panel_not_found":
                    return seen
                continue
            place, lit = seen
            if lit:
                return None
            reason = "button_failed"
            failure = _push(robot, place, normal) if attempt < TRIES else None
            if failure in ("fell", "arm_failed"):
                return failure
        return reason
    finally:
        robot.stow()
