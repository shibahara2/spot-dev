"""Stage 2: start the simulator, the navigation and the inspection together, judge the outcome, stop everything.

  python stage2/run.py arm                   the arm moves only while standing, and nothing walks with it out
  python stage2/run.py meters --seed 21       read the meters eight times while their values change (R5)
  python stage2/run.py thermal --hot transformer_2=92    look for the overheated spot (R6)
  python stage2/run.py mission --hot transformer_2=92    one sentence in, a report out (R8)
"""

import argparse
import json
import os
import shutil
import socket
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from spotdemo.building import FLOOR1
from spotdemo.inspect_eval import (
    Shot,
    evaluate_meters,
    evaluate_mission,
    evaluate_silence,
    evaluate_thermal,
)
from spotdemo.lift_eval import evaluate_rides
from spotdemo.nav_eval import Arrival, evaluate_patrol, load_truth, motion_faults
from spotdemo.result import write_result
from stage1.run import (
    Session,
    SessionError,
    add_screen_options,
    exit_cleanly_when_terminated,
    start_screen,
    start_simulator,
    with_fresh_starts,
)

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


class Relay:
    """Passes TCP connections on to the VLM server until it is cut: a server that vanishes, without touching the real one."""

    def __init__(self, url: str) -> None:
        there = urlsplit(url)
        self._there, self._open, self._cut = (there.hostname, there.port or 80), [], False
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}{there.path}"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                here, _ = self._listener.accept()
                if self._cut:  # it came while the listener was being closed
                    here.close()
                    return
                there = socket.create_connection(self._there)
            except OSError:
                return
            self._open += [here, there]
            for a, b in ((here, there), (there, here)):
                threading.Thread(target=self._pass, args=(a, b), daemon=True).start()

    @staticmethod
    def _pass(a: socket.socket, b: socket.socket) -> None:
        try:
            while data := a.recv(65536):
                b.sendall(data)
            b.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def cut(self) -> None:
        self._cut = True
        for s in (self._listener, *self._open):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            s.close()


def cut_when(relay, used, over, timeout: float) -> bool:
    """Cut the relay as soon as used() says so; False if over() came first."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if used():
            relay.cut()
            return True
        if over():
            break
        time.sleep(0.2)
    return False


def mission(args) -> int:
    words = [w for flag, values in (("--hot", args.hot), ("--meter", args.meter)) for v in values for w in (flag, v)]
    words += [word for box in args.box for word in ("--box", *box)]
    words += [] if args.push_after is None else ["--push-after", str(args.push_after)]
    relay, cut, diary = None, False, RESULTS / f"{args.name}_mission.jsonl"
    if args.cut_vlm_at:
        relay = Relay(os.environ.get("VLM_URL") or "http://localhost:8080/v1")
        os.environ["VLM_URL"] = relay.url
    words += ["--elevator", "--car-at", str(args.car_at)] if len(args.floors) > 1 else []
    words += ["--view"] if args.screen or args.view else []
    with Session(args.name, args.domain) as session:
        session.start_ros("nav", ["ros2", "launch", "nav/nav.launch.py"])
        if args.screen:
            start_screen(session, args.name, args.port, args.record)
        start_simulator(session, "--seed", str(args.seed), "--camera", *words, gui=args.gui)
        if args.gui:
            rviz = ["rviz2", "-d", "nav/patrol.rviz", "--ros-args", "-p", "use_sim_time:=true"]
            session.start_ros("rviz", rviz, gui=True)
        program = session.start_ros("mission", ["python3", "stage2/instruct.py", "--name", args.name, "--say", args.say,
                                                "--floors", *map(str, args.floors)])  # fmt: skip
        if relay:
            mark = f'"event": "tool", "name": "{args.cut_vlm_at}"'
            cut = cut_when(relay, lambda: diary.exists() and mark in diary.read_text(),
                           lambda: session.check() or program.poll() is not None, args.timeout)  # fmt: skip
        session.wait("mission", args.timeout)
        session.stop("sim")
    events = [json.loads(line) for line in diary.read_text().splitlines()]
    ended, truth = events[-1]["ended"], load_truth(RESULTS / f"{args.name}_truth.npz")
    report = RESULTS / f"{args.name}_report.html"
    records = json.loads((RESULTS / f"{args.name}_records.json").read_text())
    calls = json.loads((RESULTS / f"{args.name}_calls.json").read_text())
    if args.cut_vlm_at:
        stood_from = max((e["t"] for e in events if "t" in e), default=None)
        result = evaluate_silence(truth, ended, report.exists(), cut, stood_from)
    else:
        result = evaluate_mission(truth, ended, records, set(args.blocked), tuple(args.floors))
        if len(args.floors) > 1:  # every floor is reached and left again, so there are two rides or more
            rides = evaluate_rides(truth, [e for e in events if e["event"] == "ride"])
            result |= {"passed": result["passed"] and rides["passed"] and len(rides["rides"]) >= 2, "rides": rides["rides"]}
        result["boxes"] = len(truth["boxes"])
        result["passed"] = result["passed"] and report.exists() and result["boxes"] == len(args.box)
    if args.push_after is not None:
        result["passed"] = ended == "reported" and result["fell"] and "転倒" in report.read_text()
    seconds = [c["seconds"] for c in calls if not c["error"]]
    extra = {
        "seed": args.seed,
        "starts": args.starts,
        "tools": [e["name"] for e in events if e["event"] == "tool"],
        "vlm_place": events[0]["place"],
        "vlm_calls": len(calls),
        "vlm_median_s": float(np.median(seconds)) if seconds else None,
        "vlm_slowest_s": max(seconds, default=None),
        "vlm_sent_kb": sum(c["sent_bytes"] for c in calls) / 1024,
        "vlm_received_kb": sum(c["received_bytes"] for c in calls) / 1024,
        "simulated_s": float(truth["t"][-1] - truth["t"][0]),
        "realtime_factor": float(truth["realtime_factor"]),
    }
    return write_result(args.name, result.pop("passed"), result | extra)


def discard_results(name: str) -> None:
    """A run that breaks must not leave the outcome of an earlier one behind."""
    for ending in (".json", "_truth.npz", "_steps.json", "_report.html", "_mission.jsonl", "_records.json", "_calls.json"):
        (RESULTS / f"{name}{ending}").unlink(missing_ok=True)
    shutil.rmtree(RESULTS / f"{name}_screen", ignore_errors=True)


MODES = {"arm": check_arm, "meters": tour, "thermal": tour, "mission": mission}


def execute(args) -> int:
    """Run the mode that was asked for and write its result, whatever happens."""

    def attempt(start: int) -> int:
        args.starts = start
        return MODES[args.mode](args)

    try:
        return with_fresh_starts(attempt)
    except SessionError as error:
        if args.mode == "mission":
            tell_the_screen(args.name)
        return write_result(args.name, False, {"error": str(error), "starts": args.starts}, RESULTS)


def tell_the_screen(name: str) -> None:
    """The mission can no longer write its end itself; without it the screen would go on as if the robot worked."""
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}_mission.jsonl", "a") as diary:
        diary.write('\n{"event": "end", "ended": "broken", "detail": null}\n')  # the line before may be unfinished


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--domain", type=int, default=42)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--name", default=None)
    parser.add_argument("--hot", action="append", default=[], metavar="EQUIPMENT=CELSIUS")
    parser.add_argument("--meter", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--say", default="1階の計器と設備を確認して、異常があれば報告して", help="the instruction")
    parser.add_argument("--floors", type=int, nargs="+", default=[1], help="1 2: both, with the elevator")
    parser.add_argument("--car-at", type=int, default=1, choices=[1, 2], help="the floor where the car waits")
    parser.add_argument("--push-after", type=float, help="knock the robot over; passes if the report says so")
    parser.add_argument("--cut-vlm-at", metavar="TOOL", help="lose the VLM once this tool is used; passes if it stops")
    parser.add_argument("--blocked", nargs="+", default=[], metavar="EQUIPMENT", help="must be reported as not reached")
    parser.add_argument("--timeout", type=float, default=1500, help="real seconds a run may take")
    parser.add_argument("--box", nargs=7, action="append", default=[], metavar="V", help="see stage1/sim.py")
    add_screen_options(parser)
    parser.add_argument("--view", action="store_true", help="pictures for a page that is served by somebody else")
    parser.add_argument("--tour", nargs=argparse.REMAINDER, default=[], help="the rest goes to stage2/tour.py")
    args = parser.parse_args(argv)
    args.name = args.name or args.mode
    return args


def main() -> int:
    args = arguments()
    exit_cleanly_when_terminated()
    discard_results(args.name)
    return execute(args)


if __name__ == "__main__":
    sys.exit(main())
