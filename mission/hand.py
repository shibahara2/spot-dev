"""Spot's arm and hand camera over ROS 2. Runs in the ROS container."""

import io
import time

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from PIL import Image as Picture
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import Bool, Empty, Float32

from mission.robot import Frame
from spotdemo.arm_guard import LOWER, UPPER
from spotdemo.arm_kin import ARM_JOINTS
from spotdemo.camera import HAND

ARRIVED_RAD = 0.03
STILL_RAD, STILL_S = 0.003, 0.3
SAG_RAD = 0.15  # the arm hangs this much lower than asked at most; the next request makes up for it
ARM_S, FRAME_S = 15.0, 5.0  # simulated seconds
SILENCE_S = 30.0  # real seconds without any message


def _seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec / 1e9


def _floats(message: Image | None) -> np.ndarray | None:
    return message and np.frombuffer(message.data, np.float32).reshape(message.height, message.width)


class Hand:
    def __init__(self) -> None:
        self.node = rclpy.create_node("spot_hand")
        self.fallen, self._t, self._q = False, 0.0, None
        self._latest: dict[str, tuple[float, Image]] = {}
        self._wrong_camera: str | None = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._goal = self.node.create_publisher(JointState, "arm/goal", 1)
        self.node.create_subscription(JointState, "joint_states", self._on_joints, 1)
        self.node.create_subscription(Bool, "robot/fallen", self._on_fallen, latched)
        self.node.create_subscription(CameraInfo, "hand/camera_info", self._on_info, 1)
        self._push = 0.0
        self.node.create_subscription(Float32, "hand/force", self._on_force, 1)
        self._photo: tuple[float, bytes] = (0.0, b"")
        self._ask_photo = self.node.create_publisher(Empty, "hand/photo/request", 1)
        self.node.create_subscription(CompressedImage, "hand/photo", self._on_photo, 1)
        for kind in ("rgb", "depth", "thermal"):
            self.node.create_subscription(Image, f"hand/{kind}", lambda m, kind=kind: self._on_image(kind, m), 1)

    def _on_joints(self, message: JointState) -> None:
        self._t, self._q = _seconds(message.header.stamp), np.array(message.position)

    def _on_fallen(self, message: Bool) -> None:
        self.fallen = message.data

    def _on_info(self, message: CameraInfo) -> None:
        if abs(message.k[0] / HAND.focal_px - 1) > 0.01 or (message.width, message.height) != (HAND.width, HAND.height):
            self._wrong_camera = f"focal length {message.k[0]:.1f}, {message.width}x{message.height}"

    def _on_force(self, message: Float32) -> None:
        self._push = message.data

    def _on_photo(self, message: CompressedImage) -> None:
        self._photo = (_seconds(message.header.stamp), bytes(message.data))

    def _on_image(self, kind: str, message: Image) -> None:
        self._latest[kind] = (_seconds(message.header.stamp), message)

    def _until(self, done, seconds: float) -> bool:
        """Listen until done(), for so many simulated seconds at most."""
        silent_since, seen = time.monotonic(), self._t
        end = None
        while not done():
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if self._t != seen:
                silent_since, seen = time.monotonic(), self._t
                end = end or self._t + seconds
            if (end is not None and self._t > end) or time.monotonic() - silent_since > SILENCE_S:
                return False
        return True

    def now(self) -> float:
        """Simulation time, not older than a message."""
        self._refresh()
        return self._t

    def _refresh(self) -> None:
        for _ in range(9):  # one waiting message for each subscription, and then a new one
            rclpy.spin_once(self.node, timeout_sec=0)
        last = self._t
        self._until(lambda: self._t > last, 2.0)

    def ready(self) -> str | None:
        """Wait for the first pictures. Returns what is wrong with the camera."""
        if not self._until(lambda: {"rgb", "depth"} <= self._latest.keys() and self._q is not None, 20.0):
            return "camera_down"
        self._until(lambda: False, 0.5)
        return self._wrong_camera

    def _settle(self, goal: np.ndarray, end: float) -> bool:
        """Ask for joint angles, and wait until the arm has stopped near them."""
        still_since, last, asked = None, None, 0.0
        while self._t < end and not self.fallen:
            if time.monotonic() - asked > 0.2:  # the simulator takes no goal while the robot still walks
                self._goal.publish(JointState(name=list(ARM_JOINTS), position=goal.tolist()))
                asked = time.monotonic()
            before = self._t
            if not self._until(lambda: self._t > before, 2.0):
                return False
            if last is None or np.abs(self._q - last).max() > STILL_RAD:
                still_since, last = self._t, self._q
            elif self._t - still_since >= STILL_S and np.abs(self._q - goal).max() < SAG_RAD:
                return True
        return False

    def bring(self, q) -> bool:
        """Move the arm to these joint angles and wait until it is still."""
        self._refresh()
        q, end = np.asarray(q, dtype=float), self._t + ARM_S
        goal = q
        for _ in range(3):
            if not self._settle(goal, end):
                return False
            if np.abs(self._q - q).max() < ARRIVED_RAD:
                return True
            goal = np.clip(goal + (q - self._q), LOWER, UPPER)
        return bool(np.abs(self._q - q).max() < 2 * ARRIVED_RAD)

    def force(self) -> float:
        """Newtons at the hand, as of the last joints()."""
        return self._push

    def joints(self) -> tuple[float, np.ndarray]:
        """Wait for the next joint angles, and return them with their time."""
        before = self._t
        self._until(lambda: self._t > before, 2.0)
        return self._t, self._q.copy()

    def follow(self, q) -> None:
        """Send joint angles without waiting for the arm."""
        self._goal.publish(JointState(name=list(ARM_JOINTS), position=np.asarray(q, dtype=float).tolist()))

    def frame(self, thermal: bool = False) -> Frame | None:
        """A picture and its depth, and on request the thermal picture, all taken after this call."""
        self._refresh()
        since, wanted = self._t, ("rgb", "depth", "thermal") if thermal else ("rgb", "depth")
        if not self._until(lambda: all(self._latest.get(k, (0,))[0] > since for k in wanted), FRAME_S):
            return None
        (t, rgb), (_, depth) = self._latest["rgb"], self._latest["depth"]
        channels = rgb.step // rgb.width
        colour = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, channels)[..., :3]
        if rgb.encoding.startswith("bgr"):
            colour = colour[..., ::-1]
        metres, heat = (_floats(m) for m in (depth, self._latest["thermal"][1] if thermal else None))
        return Frame(t, np.ascontiguousarray(colour), metres, self._q, heat)

    def photo(self) -> tuple[np.ndarray, np.ndarray] | None:
        """One Full HD picture taken after this call, and the joint angles at that time.

        The camera sends these only on request: all the time they would fill the link to the robot.
        """
        self._refresh()
        since = self._t
        self._ask_photo.publish(Empty())
        if not self._until(lambda: self._photo[0] > since, FRAME_S):
            return None
        return np.asarray(Picture.open(io.BytesIO(self._photo[1])).convert("RGB")), self._q
