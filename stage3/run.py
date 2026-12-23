"""Stage 3: start the simulator with both floors, let the robot take the elevator, judge the outcome, stop everything.

  python stage3/run.py ride --seed 71                       up to floor 2 and home again (R7)
  python stage3/run.py press --button car_2 --offset 0.1 -0.1 8
  python stage3/run.py ride --dead-button car_2 --expect button_failed
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from spotdemo.arm_kin import STOW
from spotdemo.building import FLOORS
from spotdemo.elevator import IN_CAR
from spotdemo.lift_eval import evaluate_trip
from spotdemo.nav_eval import load_truth
from spotdemo.result import write_result
from stage1.run import Session, SessionError, exit_cleanly_when_terminated, start_simulator

RESULTS = REPO / "results"


def ride(args) -> int:
    setting = ["--elevator", "--camera", "--car-at", str(args.car_at), "--dwell", str(args.dwell)]
    setting += [word for name in args.dead_button for word in ("--dead-button", name)]
    setting += ["--in-car-box"] if args.in_car_box else []
    with Session(args.name, args.domain) as session:
        session.start_ros("nav", ["ros2", "launch", "nav/nav.launch.py"])
        start_simulator(session, "--seed", str(args.seed), *setting, gui=args.gui)
        session.start_ros("ride", ["python3", "stage3/ride.py", "--name", args.name, "--visit", *args.visit])
        session.wait("ride", args.timeout)
        time.sleep(5)  # whatever the robot does now is still on the record
        session.stop("sim")
    steps = json.loads((RESULTS / f"{args.name}_steps.json").read_text())
    truth = load_truth(RESULTS / f"{args.name}_truth.npz")
    floors = [1, *(int(stop.split(":")[0]) for stop in args.visit)]
    rides = sum(a != b for a, b in zip(floors, floors[1:]))
    result = evaluate_trip(truth, steps["rides"], steps["arrivals"], [s.split(":")[1] for s in args.visit], rides)
    standing = bool((truth["wanted"][-1] == 0).all())
    reason = steps["rides"][-1]["reason"] if steps["rides"] else None
    if args.expect and not (result["passed"] and "none" in args.expect):
        unhurt = not result["fell"] and result["min_clearance_m"] > 0
        result["passed"] = reason in args.expect and standing and unhurt
    extra = {"seed": args.seed, "car_at": args.car_at, "standing": standing, "ended_at": steps["at"], "ended_on": steps["floor"],
             "last_reason": reason, "pushed": truth["pressed"].tolist(), "simulated_s": float(truth["t"][-1] - truth["t"][0]),
             "realtime_factor": float(truth["realtime_factor"])}  # fmt: skip
    return write_result(args.name, result.pop("passed"), result | extra)


def press(args) -> int:
    """The robot stands somewhere near the panel, and believes to stand 5 cm and 1.5 degrees from there."""
    place, (dx, dy, degrees) = IN_CAR if args.button.startswith("car") else FLOORS[1].points["elevator_call"], args.offset
    setting = ["--elevator", "--camera", "--start-at", str(place.x + dx), str(place.y + dy), str(degrees)]
    setting += [word for name in args.dead_button for word in ("--dead-button", name)]
    with Session(args.name, args.domain) as session:
        start_simulator(session, "--seed", str(args.seed), *setting, gui=args.gui)
        believed = [place.x + dx + 0.03, place.y + dy - 0.04, math.radians(degrees + 1.5)]
        session.start_ros("press", ["python3", "stage3/check_press.py", args.name, args.button, *map(str, believed)])
        session.wait("press", 300)
        session.stop("sim")
    steps = json.loads((RESULTS / f"{args.name}_steps.json").read_text())
    truth = load_truth(RESULTS / f"{args.name}_truth.npz")
    pushed, force = truth["pressed"].tolist(), float(truth["force"].max())
    stowed = bool(np.abs(np.array(steps["arm"]) - STOW).max() < 0.10)
    wanted = args.expect[0] if args.expect else None
    fell = bool((truth["height"] < 0.3).any())
    passed = steps["reason"] == wanted and set(pushed) == {args.button} and force < 40 and stowed and not fell
    result = {"pushed": pushed, "max_force_n": force, "stowed": stowed, "fell": fell, "offset": args.offset}
    return write_result(args.name, passed, steps | result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["ride", "press"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--domain", type=int, default=42)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--name", default="ride")
    parser.add_argument("--visit", nargs="+", default=["2:switchgear_1", "1:home"], metavar="FLOOR:POINT")
    parser.add_argument("--car-at", type=int, default=1, choices=[1, 2])
    parser.add_argument("--dwell", type=float, default=30.0)
    parser.add_argument("--dead-button", action="append", default=[], metavar="NAME")
    parser.add_argument("--button", default="hall_1", choices=["hall_1", "car_1", "car_2"])
    parser.add_argument("--offset", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "DEG"))
    parser.add_argument("--in-car-box", action="store_true")
    parser.add_argument("--expect", nargs="+", help="pass if the last ride ends with one of these; none allows success, too")
    parser.add_argument("--timeout", type=float, default=1800, help="real seconds a run may take")
    args = parser.parse_args()
    exit_cleanly_when_terminated()
    for ending in (".json", "_truth.npz", "_steps.json"):  # a run that breaks must not leave an earlier outcome behind
        (RESULTS / f"{args.name}{ending}").unlink(missing_ok=True)
    try:
        return {"ride": ride, "press": press}[args.mode](args)
    except SessionError as error:
        return write_result(args.name, False, {"error": str(error)}, RESULTS)


if __name__ == "__main__":
    sys.exit(main())
