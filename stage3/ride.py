"""Visit points on both floors without a VLM, taking the elevator in between. Runs in the ROS container."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mission.lift import Lift
from spotdemo.building import FLOORS
from stage2.tour import start_robot


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="ride")
    parser.add_argument("--visit", nargs="+", default=["2:switchgear_1", "1:home"], metavar="FLOOR:POINT")
    args = parser.parse_args()
    robot, arrivals = start_robot(), []
    lift = Lift(robot)
    for stop in args.visit:
        floor, point = int(stop.split(":")[0]), stop.split(":")[1]
        assert point in FLOORS[floor].points
        if robot.floor != floor:
            reason = lift.change_floor(floor)
            print(f"ride: {lift.rides[-1]}", flush=True)
            if reason:
                break
        result = robot.go_to(point)
        arrivals.append({"point": point, "floor": floor, "ok": result.ok, "reason": result.reason, "t": robot.now()})
        print(f"ride: {arrivals[-1]}", flush=True)
        if not result.ok:
            break
    where = {"at": robot.at, "floor": robot.floor}
    Path(f"results/{args.name}_steps.json").write_text(json.dumps({"rides": lift.rides, "arrivals": arrivals} | where, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
