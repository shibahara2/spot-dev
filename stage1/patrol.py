"""Walk a round of the registered points and write down what the navigation claims. Runs in the ROS container."""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import rclpy
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nav.navigator import Navigator
from spotdemo.building import PATROL, POINTS, Pose2D
from spotdemo.nav_eval import Arrival


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="patrol")
    parser.add_argument("--route", nargs="+", default=list(PATROL))
    parser.add_argument("--start-error", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "DEG"),
                        help="error of the initial position given to the localization")  # fmt: skip
    args = parser.parse_args()
    rclpy.init()
    robot = Navigator()
    events = robot.node.create_publisher(String, "demo/event", 10)
    home, (dx, dy, degrees) = POINTS["home"], args.start_error
    robot.start(Pose2D(home.x + dx, home.y + dy, home.yaw + math.radians(degrees)))
    arrivals, previous = [], None
    for point in args.route:
        if previous is not None:
            events.publish(String(data=f"leaving:{previous}"))
        result = robot.go_to(point)
        arrivals.append(asdict(Arrival(point, result.ok, result.reason, robot.now())) | {"seconds": result.seconds})
        print(f"patrol: {point}: {result}", flush=True)
        if not result.ok:
            break
        previous = point
        time.sleep(0.5)
    Path(f"results/{args.name}_arrivals.json").write_text(json.dumps(arrivals, indent=2) + "\n")
    print("patrol: done", flush=True)
    return 0


sys.exit(main())
