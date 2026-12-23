"""Stage 2: start the simulator, the navigation and the inspection together, judge the outcome, stop everything.

  python stage2/run.py arm                   the arm moves only while standing, and nothing walks with it out
  python stage2/run.py meters --seed 21       read the meters eight times while their values change (R5)
  python stage2/run.py thermal --hot transformer_2=92    look for the overheated spot (R6)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from spotdemo.building import FLOOR1
from spotdemo.inspect_eval import Shot, evaluate_meters, evaluate_thermal
from spotdemo.nav_eval import Arrival, evaluate_patrol, load_truth, motion_faults
from spotdemo.result import write_result
from stage1.run import Session, SessionError, exit_cleanly_when_terminated, start_simulator

RESULTS = REPO / "results"


def moved(truth: dict, span) -> float:
    i, j = (int(np.abs(truth["t"] - t).argmin()) for t in span)
    return float(np.hypot(truth["x"][j] - truth["x"][i], truth["y"][j] - truth["y"][i]))


def check_arm(args) -> int:
    with Session(args.name, args.domain) as session:
        start_simulator(session, "--seed", str(args.seed), "--camera", gui=args.gui)
        session.start_ros("arm", ["python3", "stage2/check_arm.py", args.name])
        session.wait("arm", 180)
        session.stop("sim")
    steps = json.loads((RESULTS / f"{args.name}_steps.json").read_text())
    truth = load_truth(RESULTS / f"{args.name}_truth.npz")
    faults = motion_faults(truth, FLOOR1)
    out, walked = moved(truth, steps["arm_out"]), moved(truth, steps["arm_in"])
    times = [steps["out_s"], steps["stow_s"]]
    passed = None not in times and max(times) <= 10 and out < 0.05 and walked > 0.5 and not faults["fell"]
    return write_result(args.name, passed, steps | faults | {"moved_arm_out_m": out, "moved_arm_in_m": walked})


def tour(args) -> int:
    boxes = [word for box in args.box for word in ("--box", *box)]
    if args.mode == "thermal":
        setting, args.tour = [word for hot in args.hot for word in ("--hot", hot)], ["--thermal", *args.tour]
    else:
        setting = ["--meter-sweep", str(args.seed)]
    with Session(args.name, args.domain) as session:
        session.start_ros("nav", ["ros2", "launch", "nav/nav.launch.py"])
        start_simulator(session, "--seed", str(args.seed), "--camera", *setting, *boxes, gui=args.gui)
        session.start_ros("tour", ["python3", "stage2/tour.py", "--name", args.name, *args.tour])
        session.wait("tour", args.timeout)
        session.stop("sim")
    steps = json.loads((RESULTS / f"{args.name}_steps.json").read_text())
    truth = load_truth(RESULTS / f"{args.name}_truth.npz")
    arrivals = [Arrival(a["point"], a["ok"], a["reason"], a["t"]) for a in steps["arrivals"]]
    route = tuple(a.point for a in arrivals)
    walk = evaluate_patrol(truth, arrivals, FLOOR1, route=route, boxes_wanted=len(args.box))
    if args.mode == "thermal":
        rows = steps["scans"]
        result = evaluate_thermal(set(truth["hot_names"].tolist()), rows) | {"rows": rows}
    else:
        rows = steps["shots"]
        result = evaluate_meters(truth, [Shot(*(s[k] for k in ("t", "meter", "ok", "value", "reason"))) for s in rows])
    passed = result.pop("passed") and walk.pop("passed")
    seconds = [s["seconds"] for s in rows]
    extra = {"seed": args.seed, "seconds_each": seconds, "realtime_factor": float(truth["realtime_factor"])}
    return write_result(args.name, passed, result | walk | extra)


def discard_results(name: str) -> None:
    """A run that breaks must not leave the outcome of an earlier one behind."""
    for ending in (".json", "_truth.npz", "_steps.json"):
        (RESULTS / f"{name}{ending}").unlink(missing_ok=True)


MODES = {"arm": check_arm, "meters": tour, "thermal": tour}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--domain", type=int, default=42)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--name", default=None)
    parser.add_argument("--hot", action="append", default=[], metavar="EQUIPMENT=CELSIUS")
    parser.add_argument("--timeout", type=float, default=1500, help="real seconds a run may take")
    parser.add_argument("--box", nargs=7, action="append", default=[], metavar="V", help="see stage1/sim.py")
    parser.add_argument("--tour", nargs=argparse.REMAINDER, default=[], help="the rest goes to stage2/tour.py")
    args = parser.parse_args()
    args.name = args.name or args.mode
    exit_cleanly_when_terminated()
    discard_results(args.name)
    try:
        return MODES[args.mode](args)
    except SessionError as error:
        return write_result(args.name, False, {"error": str(error)}, RESULTS)


if __name__ == "__main__":
    sys.exit(main())
