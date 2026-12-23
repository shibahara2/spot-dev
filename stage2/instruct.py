"""Give the VLM one instruction and let it inspect the floor. Runs in the ROS container."""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mission.lift import Lift
from mission.loop import run
from mission.report import render
from mission.tools import Toolbox
from stage2.tour import start_robot
from vlm.client import VlmClient


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="mission")
    parser.add_argument("--say", required=True)
    parser.add_argument("--floors", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    base, calls = f"results/{args.name}", []
    diary = open(f"{base}_mission.jsonl", "w", buffering=1)  # noqa: SIM115 - open until the end

    def log(event: dict) -> None:
        line = json.dumps(event | {"clock": time.time()}, ensure_ascii=False)
        diary.write(line + "\n")
        print(line, flush=True)

    def on_call(call) -> None:
        calls.append(call)
        log({"event": "vlm"} | asdict(call))

    client = VlmClient.from_env(on_call=on_call)
    robot, floors = start_robot(), tuple(args.floors)
    lift = None
    if len(floors) > 1:
        lift = Lift(robot, on_step=lambda step: log({"event": "step", "step": step, "t": robot.now()}))
    toolbox = Toolbox(robot, client, log, floors, lift)
    try:
        run(args.say, client, toolbox, log)
    finally:
        records = [{k: v for k, v in asdict(r).items() if k != "picture"} for r in toolbox.records]
        Path(f"{base}_records.json").write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n")
        Path(f"{base}_calls.json").write_text(json.dumps([asdict(c) for c in calls], ensure_ascii=False, indent=1) + "\n")
    if toolbox.reported:
        page = render(toolbox.records, toolbox.findings, toolbox.note, calls, client.place, floors)
        Path(f"{base}_report.html").write_text(page)
        print(f"report: {base}_report.html", flush=True)
    time.sleep(3)  # whatever the robot does now is still on the record
    return 0


if __name__ == "__main__":
    sys.exit(main())
