"""Inspect in a fixed order, to measure the readings. Runs in the ROS container."""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import rclpy
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mission.hand import Hand
from mission.robot import SpotRobot, inspect_meter
from nav.navigator import Navigator
from spotdemo.building import POINTS
from spotdemo.meters import METERS, meters_on
from spotdemo.thermal import equipment_on, overheated, thermal_png
from vlm.client import VlmClient


def start_robot() -> SpotRobot:
    rclpy.init()
    navigator = Navigator()
    hand = Hand()
    events = navigator.node.create_publisher(String, "demo/event", 10)
    navigator.start(POINTS["home"])
    problem = hand.ready()
    if problem:
        raise SystemExit(f"hand camera: {problem}")
    return SpotRobot(navigator, hand, lambda point: events.publish(String(data=f"leaving:{point}")))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="meters")
    parser.add_argument("--meters", nargs="+", default=list(meters_on((1,))))
    parser.add_argument("--times", type=int, default=4)
    parser.add_argument("--thermal", action="store_true", help="look for heat instead")
    args = parser.parse_args()
    calls, arrivals, shots, scans = [], [], [], []
    client = VlmClient.from_env(on_call=calls.append)
    robot = start_robot()
    folder = Path("results") / args.name
    folder.mkdir(parents=True, exist_ok=True)
    for equipment in equipment_on((1,)).values() if args.thermal else ():
        result = robot.go_to(equipment.point)
        arrivals.append({"point": equipment.point, "ok": result.ok, "reason": result.reason, "t": robot.now()})
        if not result.ok:
            print(f"tour: {equipment.point}: {result}", flush=True)
            break
        t, scan = robot.now(), robot.scan_thermal(equipment)
        row = {"equipment": equipment.name, "ok": not isinstance(scan, str), "seconds": robot.now() - t}
        if row["ok"]:
            row |= {"overheated": overheated(scan, equipment), "max_c": scan.max_c, "at": scan.at, "seen": scan.seen_fraction}
            (folder / f"{equipment.name}_thermal.png").write_bytes(thermal_png(scan.image, scan.max_c))
        else:
            row |= {"overheated": False, "reason": scan}
        scans.append(row)
        print(f"tour: {row}", flush=True)
    for meter in () if args.thermal else (METERS[name] for name in args.meters):
        result = robot.go_to(meter.point)
        arrivals.append({"point": meter.point, "ok": result.ok, "reason": result.reason, "t": robot.now()})
        print(f"tour: {meter.point}: {result}", flush=True)
        if not result.ok:
            break
        for i in range(args.times):
            t = robot.now()
            reading, photo = inspect_meter(robot, client, meter)
            if photo:
                (folder / f"{meter.name}_{i}.png").write_bytes(photo)
            shots.append({"t": t, "meter": meter.name, "ok": reading.ok, "value": reading.value,
                          "reason": reading.reason, "answers": reading.answers, "seconds": robot.now() - t})  # fmt: skip
            print(f"tour: {meter.name}: {reading}", flush=True)
            time.sleep(0.5)
    out = {"arrivals": arrivals, "shots": shots, "scans": scans, "calls": [asdict(c) for c in calls]}
    Path(f"results/{args.name}_steps.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
