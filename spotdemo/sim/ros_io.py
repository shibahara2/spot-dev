"""The simulated robot's ROS 2 interface: odometry, transforms, velocity commands, events.

Import only after SimulationApp has started and attach_sensors() has enabled the ROS bridge.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from isaacsim.core.simulation_manager import SimulationManager
from nav_msgs.msg import Odometry as OdometryMsg
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import Bool, Empty, Float32, String
from tf2_msgs.msg import TFMessage

from spotdemo.arm_guard import ArmGuard
from spotdemo.arm_kin import ARM_JOINTS
from spotdemo.pose import to_quat, to_rpy
from spotdemo.sim.drive import Drive
from spotdemo.sim.sensors import LIDAR_POSITION

COMMAND_TIMEOUT_S = 0.4  # with the time to react, slowing starts within 0.5 s
TILT_NOISE = 0.005  # rad; stands in for the robot's own attitude and height estimate
HEIGHT_NOISE = 0.005  # m
FORCE_NOISE = 0.2  # N


def _transform(stamp, parent: str, child: str, xyz, xyzw) -> TransformStamped:
    t = TransformStamped()
    t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
    v, q = t.transform.translation, t.transform.rotation
    v.x, v.y, v.z = map(float, xyz)
    q.x, q.y, q.z, q.w = map(float, xyzw)
    return t


class RosIO:
    def __init__(self, rig, seed: int, force=None) -> None:
        """force, when given, has read(): the newtons at the hand."""
        self._rig, self._force = rig, force
        self.force = 0.0  # newtons at the hand, exact
        self.drive = Drive(rig, seed)
        self.arm = ArmGuard()
        self._rng = np.random.default_rng(seed + 1000)
        self._last_command: float | None = None
        self._events: list[str] = []
        self.command_times: list[float] = []
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node("spot_sim")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._odom = self._node.create_publisher(OdometryMsg, "odom", 10)
        self._tf = self._node.create_publisher(TFMessage, "tf", 100)
        self._tf_static = self._node.create_publisher(TFMessage, "tf_static", latched)
        self._fallen = self._node.create_publisher(Bool, "robot/fallen", latched)
        self._node.create_subscription(Twist, "cmd_vel", self._on_command, 1)
        self._node.create_subscription(String, "demo/event", lambda m: self._events.append(m.data), 10)
        self._joints = self._node.create_publisher(JointState, "joint_states", 10)
        self._node.create_subscription(JointState, "arm/goal", self._on_arm_goal, 1)
        self._push = self._node.create_publisher(Float32, "hand/force", 10) if force else None
        self._thermal = self._node.create_publisher(Image, "hand/thermal", 1)
        self._photo = self._node.create_publisher(CompressedImage, "hand/photo", 1)
        self._node.create_subscription(Empty, "hand/photo/request", self._on_photo_request, 1)
        self._photo_wanted = False
        self._view = self._node.create_publisher(CompressedImage, "demo/view", 1)
        self._told: bool | None = None
        fixed = _transform(self._stamp(), "base_link", "lidar", LIDAR_POSITION, (0, 0, 0, 1))
        self._tf_static.publish(TFMessage(transforms=[fixed]))

    @staticmethod
    def now() -> float:
        return float(SimulationManager.get_simulation_time())

    def _stamp(self):
        return Time(nanoseconds=round(self.now() * 1e9)).to_msg()

    def _on_command(self, message: Twist) -> None:
        self._last_command = self.now()
        self.command_times.append(self._last_command)
        self.drive.request(message.linear.x, message.linear.y, message.angular.z)

    def _on_arm_goal(self, message: JointState) -> None:
        if tuple(message.name) == ARM_JOINTS:
            self.arm.ask(message.position)

    def _on_photo_request(self, _message: Empty) -> None:
        self._photo_wanted = True

    def photo_wanted(self) -> bool:
        """True once for every request."""
        wanted, self._photo_wanted = self._photo_wanted, False
        return wanted

    def publish_photo(self, jpeg: bytes) -> None:
        message = CompressedImage(format="jpeg", data=jpeg)
        message.header.stamp, message.header.frame_id = self._stamp(), "hand_camera"
        self._photo.publish(message)

    def publish_view(self, jpeg: bytes) -> None:
        """What the audience sees; no use to the robot."""
        message = CompressedImage(format="jpeg", data=jpeg)
        message.header.stamp = self._stamp()
        self._view.publish(message)

    def events(self) -> list[str]:
        """Events from the patrol since the last call, such as "leaving:transformer_1"."""
        events, self._events = self._events, []
        return events

    def publish_thermal(self, image: np.ndarray) -> None:
        message = Image(height=image.shape[0], width=image.shape[1], encoding="32FC1", step=4 * image.shape[1])
        message.header.stamp, message.header.frame_id = self._stamp(), "hand_camera"
        message.data = image.astype(np.float32).tobytes()
        self._thermal.publish(message)

    def step(self, dt: float) -> None:
        """Call once per frame."""
        for _ in range(5):
            rclpy.spin_once(self._node, timeout_sec=0)
        if self._last_command is not None and self.now() - self._last_command > COMMAND_TIMEOUT_S:
            self.drive.request(0.0, 0.0, 0.0)  # whoever steered has gone silent
            self._last_command = None
        angles = self._rig.arm_q()
        self._rig.set_arm(self.arm.update(angles, self.drive.planted, self.drive.fallen, dt))
        self.drive.hold = self.arm.busy
        self.drive.step(dt)

        stamp, odom = self._stamp(), self.drive.odom
        heading = to_quat(0, 0, odom.yaw)
        pos, quat = self._rig.base_pose()
        roll, pitch, _ = to_rpy(quat)
        roll, pitch = np.array([roll, pitch]) + self._rng.normal(0, TILT_NOISE, 2)
        height = pos[2] - self.drive.ground + self._rng.normal(0, HEIGHT_NOISE)
        self._tf.publish(
            TFMessage(
                transforms=[
                    _transform(stamp, "odom", "base_footprint", (odom.x, odom.y, 0), heading),
                    _transform(stamp, "base_footprint", "base_link", (0, 0, height), to_quat(roll, pitch, 0)),
                ]
            )
        )
        message = OdometryMsg()
        message.header.stamp, message.header.frame_id, message.child_frame_id = stamp, "odom", "base_footprint"
        p, q, v = message.pose.pose.position, message.pose.pose.orientation, message.twist.twist
        p.x, p.y = odom.x, odom.y
        q.x, q.y, q.z, q.w = heading
        v.linear.x, v.linear.y, v.angular.z = map(float, self.drive.wanted)  # the raw differences are too noisy
        self._odom.publish(message)
        joints = JointState(name=list(ARM_JOINTS), position=angles.tolist())
        joints.header.stamp = stamp
        self._joints.publish(joints)
        if self._push:
            self.force = self._force.read()
            self._push.publish(Float32(data=max(0.0, self.force + float(self._rng.normal(0, FORCE_NOISE)))))
        if self.drive.fallen != self._told:
            self._told = self.drive.fallen
            self._fallen.publish(Bool(data=self._told))
