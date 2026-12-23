"""Press one button from where the robot stands, by an idea of its place that is a little wrong. Runs in the ROS container."""

import json
import sys
import time
from pathlib import Path

import rclpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mission.hand import Hand
from mission.press import press_button
from mission.robot import SpotRobot
from spotdemo.pose import to_matrix, to_quat


class Standing:
    """In place of the navigation: the robot does not walk here."""

    def __init__(self, x: float, y: float, yaw: float) -> None:
        self._body = to_matrix((x, y, 0.5), to_quat(0, 0, yaw))

    def body_in_building(self):
        return self._body


def main() -> int:
    name, button, x, y, yaw = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:6])
    rclpy.init()
    hand = Hand()
    problem = hand.ready()
    if problem:
        raise SystemExit(f"hand camera: {problem}")
    time.sleep(3)
    begun = hand.now()
    reason = press_button(SpotRobot(Standing(x, y, yaw), hand), button)
    out = {"reason": reason, "seconds": hand.now() - begun, "arm": hand.joints()[1].tolist()}
    Path(f"results/{name}_steps.json").write_text(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
