"""Stage 1 check in the ROS container: is /scan right at the start, and does Spot stop when /cmd_vel goes silent?

Run beside stage1/sim.py. The second half is judged on the host from the simulator's record (stage1/run.py io).
"""

import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import LaserScan

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spotdemo.building import FLOOR1, POINTS
from spotdemo.map_eval import fit_pose
from spotdemo.result import write_result
from spotdemo.scan import ideal_scan


def main() -> int:
    rclpy.init()
    node = Node("check_io", parameter_overrides=[Parameter("use_sim_time", value=True)])
    scans, lags = [], []

    def on_odom(m) -> None:
        lags.append(node.get_clock().now().nanoseconds / 1e9 - m.header.stamp.sec - m.header.stamp.nanosec / 1e9)

    node.create_subscription(LaserScan, "scan", scans.append, 10)
    node.create_subscription(Odometry, "odom", on_odom, 10)
    publisher = node.create_publisher(Twist, "cmd_vel", 1)
    end = time.monotonic() + 60
    while len(scans) < 30 and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    if len(scans) < 30:
        return write_result("check_scan", False, {"scans": len(scans)})
    stamps = [s.header.stamp.sec + s.header.stamp.nanosec / 1e9 for s in scans]
    measured = np.median([np.array(s.ranges) for s in scans], axis=0)
    # The robot shifts a little as it lands at the start, so first find where it really stands.
    angle, seen = scans[0].angle_min + np.arange(len(measured)) * scans[0].angle_increment, np.isfinite(measured)
    ends = np.c_[measured * np.cos(angle), measured * np.sin(angle)][seen]
    ideal = ideal_scan(fit_pose(ends, FLOOR1, POINTS["home"]), FLOOR1, len(measured))
    # At the edges of things one beam may land on either side, so they are left out.
    smooth = np.abs(np.roll(ideal, 2) - ideal) + np.abs(np.roll(ideal, -2) - ideal) < 0.2
    error = np.abs(measured - ideal)[smooth & seen]
    np.savez("results/check_scan.npz", measured=measured, ideal=ideal)
    result = {
        "hz": (len(stamps) - 1) / (stamps[-1] - stamps[0]),
        "median_error_m": float(np.median(error)),
        "p90_error_m": float(np.percentile(error, 90)),
        "seen": float(seen.mean()),
        "median_odom_lag_s": float(np.median(lags)),
    }
    start = node.get_clock().now().nanoseconds
    while node.get_clock().now().nanoseconds - start < 3e9:
        command = Twist()
        command.linear.x = 0.3
        publisher.publish(command)
        rclpy.spin_once(node, timeout_sec=0.02)
        time.sleep(0.03)
    passed = result["hz"] >= 8 and result["p90_error_m"] <= 0.05 and result["seen"] > 0.95
    return write_result("check_scan", passed, result)


sys.exit(main())
