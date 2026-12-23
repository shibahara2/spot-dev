"""Take the arm out, try to walk, stow it, walk. Runs in the ROS container; stage2/run.py judges the outcome."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spotdemo.arm_kin import ARM_JOINTS, LOOK, STOW


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("check_arm", parameter_overrides=[Parameter("use_sim_time", value=True)])
    angles: list = [None]
    node.create_subscription(JointState, "joint_states", lambda m: angles.__setitem__(0, np.array(m.position)), 10)
    goals, commands = node.create_publisher(JointState, "arm/goal", 1), node.create_publisher(Twist, "cmd_vel", 1)

    def now() -> float:
        return node.get_clock().now().nanoseconds / 1e9

    def bring(goal) -> float | None:
        start, wall = now(), time.monotonic()
        while time.monotonic() - wall < 60:
            goals.publish(JointState(name=list(ARM_JOINTS), position=goal.tolist()))
            end = time.monotonic() + 0.1
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.02)
            if angles[0] is not None and np.abs(angles[0] - goal).max() < 0.08:
                return now() - start
        return None

    def walk(seconds: float) -> tuple[float, float]:
        start, message = now(), Twist()
        message.linear.x = 0.3
        while now() - start < seconds:
            commands.publish(message)
            rclpy.spin_once(node, timeout_sec=0.05)
        return start, now()

    while now() == 0 or angles[0] is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    time.sleep(3)
    out = {"out_s": bring(LOOK), "angles": angles[0].tolist()}
    out |= {"arm_out": walk(5.0), "stow_s": bring(STOW), "arm_in": walk(4.0)}
    Path(f"results/{sys.argv[1]}_steps.json").write_text(json.dumps(out) + "\n")
    return 0


sys.exit(main())
