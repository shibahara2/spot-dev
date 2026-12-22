"""ROS 2 node: /points (3D cloud) to /scan (flat, level). Runs in the ROS container."""

import sys
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spotdemo.scan import cloud_to_scan

BINS = 720
MAX_RANGE = 20.0


def matrix(transform) -> np.ndarray:
    q, t = transform.rotation, transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), t.x],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), t.y],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), t.z],
            [0, 0, 0, 1],
        ]
    )


def points_xyz(msg: PointCloud2) -> np.ndarray:
    offset = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
    return np.stack([raw[:, offset[a] : offset[a] + 4].copy().view("<f4")[:, 0] for a in "xyz"], 1).astype(float)


class ScanNode(Node):
    def __init__(self) -> None:
        super().__init__("cloud_to_scan", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self._tf = Buffer(cache_time=Duration(seconds=10))
        self._listener = TransformListener(self._tf, self)
        self._waiting: deque[PointCloud2] = deque(maxlen=5)
        self._publisher = self.create_publisher(LaserScan, "scan", 10)
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(PointCloud2, "points", self._on_cloud, qos)
        self.create_timer(0.02, self._work)

    def _on_cloud(self, msg: PointCloud2) -> None:
        self._waiting.append(msg)
        self._work()

    def _work(self) -> None:
        while self._waiting:  # a cloud waits here until the transform for its moment has arrived
            msg = self._waiting[0]
            try:
                moment = Time.from_msg(msg.header.stamp)
                found = self._tf.lookup_transform("base_footprint", msg.header.frame_id, moment)
            except TransformException:
                return
            self._waiting.popleft()
            scan = LaserScan()
            scan.header.stamp, scan.header.frame_id = msg.header.stamp, "base_footprint"
            scan.angle_min, scan.angle_increment = -np.pi, 2 * np.pi / BINS
            scan.angle_max = np.pi - scan.angle_increment
            scan.range_min, scan.range_max, scan.scan_time = 0.1, MAX_RANGE, 0.1
            ranges = cloud_to_scan(points_xyz(msg), matrix(found.transform), BINS, max_range=MAX_RANGE)
            scan.ranges = ranges.astype(np.float32).tolist()
            self._publisher.publish(scan)


def main() -> None:
    rclpy.init()
    try:
        rclpy.spin(ScanNode())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
