"""Stage 0, check 3 (ROS side, run in the container): are the sensor topics alive and meaningful?"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import rclpy
from PIL import Image as Picture
from sensor_msgs.msg import CameraInfo, Image, PointCloud2

from spotdemo.result import write_result
from spotdemo.topic_eval import evaluate_topic

SPAN_S = 10.0  # simulated seconds to record
GIVE_UP_S = 90.0  # real seconds
MIN_HZ = 8.0


def points_xyz(msg) -> np.ndarray:
    offsets = [next(f.offset for f in msg.fields if f.name == axis) for axis in "xyz"]
    raw = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
    return np.stack([raw[:, o : o + 4].copy().view(np.float32)[:, 0] for o in offsets], axis=1)


def valid_points(msg) -> float:
    xyz = points_xyz(msg)
    if not len(xyz):
        return 0.0
    return float(np.mean(np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 0.3)))


def valid_depth(msg) -> float:
    depth = np.frombuffer(msg.data, np.float32)
    return float(np.mean(np.isfinite(depth) & (depth > 0))) if depth.size else 0.0


def rgb_array(msg) -> np.ndarray:
    return np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(
        msg.height, msg.width, 3
    )


def valid_rgb(msg) -> float:
    return float(np.mean(rgb_array(msg).max(axis=2) > 10)) if msg.data else 0.0


TOPICS = {
    "/points": (PointCloud2, valid_points),
    "/hand/rgb": (Image, valid_rgb),
    "/hand/depth": (Image, valid_depth),
    "/hand/camera_info": (CameraInfo, lambda msg: float(msg.k[0] > 0)),
}


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("check_topics")
    seen = {name: ([], []) for name in TOPICS}
    last_rgb, first_cloud = [], []

    def listen(name, kind, usable):
        def on_message(msg):
            stamps, valid = seen[name]
            stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            valid.append(usable(msg))
            if name == "/hand/rgb":
                last_rgb[:] = [msg]
            if name == "/points" and not first_cloud:
                first_cloud.append(msg)

        return node.create_subscription(kind, name, on_message, 10)  # reliable: lost packets are resent

    subscriptions = [listen(name, *spec) for name, spec in TOPICS.items()]
    deadline = time.monotonic() + GIVE_UP_S
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
        if all(stamps and stamps[-1] - stamps[0] >= SPAN_S for stamps, _ in seen.values()):
            break
    metrics = {name: evaluate_topic(*data, min_hz=MIN_HZ) for name, data in seen.items()}
    if last_rgb:
        Picture.fromarray(rgb_array(last_rgb[0])).save("results/hand_rgb.png")
    if first_cloud:
        np.save("results/points.npy", points_xyz(first_cloud[0]))
    del subscriptions
    return write_result("sensors", all(m["passed"] for m in metrics.values()), metrics)


sys.exit(main())
