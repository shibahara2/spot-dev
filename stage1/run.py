"""Start the simulator and the ROS containers together, judge the outcome, and stop everything again.

  python stage1/run.py map --seed 1          make the map of floor 1; --floor 2 for the other
  python stage1/run.py patrol                walk the round of floor 1
  python stage1/run.py silence               kill Nav2 while the robot walks
  python stage1/run.py io                    check /scan and the /cmd_vel watchdog
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

START_TIMEOUT_S = 120.0  # Isaac Sim once hung while starting


class SessionError(RuntimeError):
    pass


class StartError(SessionError):
    """The simulator failed before it was ready: nothing has been done yet, so it may be tried again."""


class Session:
    """Runs programs side by side; leaving the with block stops every one of them, and nothing else."""

    def __init__(self, name: str, domain: int, log_root: Path = REPO / "results/logs") -> None:
        self.name, self.domain = name, domain
        self.logs = Path(log_root) / name
        self.logs.mkdir(parents=True, exist_ok=True)
        self._running: dict[str, subprocess.Popen] = {}
        self._containers: dict[str, str] = {}
        self._extras: set[str] = set()  # what may end without ending the run
        self.patience_s = 20.0  # that a program has to end by itself

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *_) -> None:
        with held_signals():  # Ctrl+C now must not leave the rest running
            for role in reversed(list(self._running)):
                self.stop(role)

    def start(self, role: str, argv: list[str], env: dict | None = None, vital: bool = True) -> subprocess.Popen:
        if not vital:
            self._extras.add(role)
        with open(self.logs / f"{role}.log", "wb") as log, held_signals():
            process = subprocess.Popen(
                argv,
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=os.environ | {"ROS_DOMAIN_ID": str(self.domain), "PYTHONUNBUFFERED": "1"} | (env or {}),
                start_new_session=True,  # so that its children can be stopped with it
            )
            self._running[role] = process
        return process

    def start_ros(self, role: str, argv: list[str], gui: bool = False, vital: bool = True) -> subprocess.Popen:
        self._containers[role] = f"spotdemo-{self.domain}-{role}"
        env = {"ROS_CONTAINER": self._containers[role]} | ({"ROS_GUI": "1"} if gui else {})
        return self.start(role, ["scripts/ros.sh", *argv], env, vital)

    def stop(self, role: str) -> None:
        """If this is interrupted, the role is still known, and leaving the with block stops it."""
        process, container = self._running[role], self._containers.get(role)
        if container and process.poll() is None:
            subprocess.run(["docker", "stop", "-t", "5", container], capture_output=True, check=False)
        for number in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, number)
            except ProcessLookupError:
                break
            try:
                process.wait(self.patience_s)
            except subprocess.TimeoutExpired:
                continue
            if number == signal.SIGTERM:
                time.sleep(0.1)  # then make sure that no child outlives it
        process.wait()
        self._running.pop(role)
        self._containers.pop(role, None)

    def kill(self, role: str) -> None:
        """End a container without giving it a chance to say goodbye."""
        subprocess.run(["docker", "kill", self._containers[role]], capture_output=True, check=True)
        self._running.pop(role).wait()
        self._containers.pop(role)

    def log(self, role: str) -> str:
        return (self.logs / f"{role}.log").read_text(errors="replace")

    def check(self) -> None:
        for role, process in self._running.items():
            if process.poll() not in (None, 0) and role not in self._extras:
                raise SessionError(f"{role} ended with exit code {process.returncode}; see {self.logs / role}.log")

    def _until(self, done, problem: str, timeout: float) -> None:
        end = time.monotonic() + timeout
        while not done():
            self.check()
            if time.monotonic() > end:
                raise SessionError(f"{problem} within {timeout:.0f} s; see {self.logs}")
            time.sleep(0.1)

    def wait(self, role: str, timeout: float) -> int:
        """Wait for a program to end and return its exit code. Raises when any program fails."""
        process = self._running[role]
        self._until(lambda: process.poll() is not None, f"{role} did not end", timeout)
        self.check()
        return process.returncode

    def wait_for_line(self, role: str, text: str, timeout: float) -> None:
        self._until(lambda: text in self.log(role), f"{role} did not print {text!r}", timeout)


ENDINGS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)  # the last one: the terminal was closed


def exit_cleanly_when_terminated() -> None:
    def leave(*_) -> None:
        for number in ENDINGS:  # a second signal must not interrupt the cleaning up
            signal.signal(number, signal.SIG_IGN)
        raise SystemExit(1)  # unwinds the with block

    for number in ENDINGS:
        if number != signal.SIGHUP or signal.getsignal(number) != signal.SIG_IGN:  # nohup stays in force
            signal.signal(number, leave)


@contextmanager
def held_signals():
    """A signal to end waits until this block is over, so that a program just started is known and can be stopped."""
    came: list[int] = []
    before = {number: signal.signal(number, lambda n, _: came.append(n)) for number in ENDINGS}
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
        for number in came[:1]:
            os.kill(os.getpid(), number)


def start_simulator(session: Session, *arguments: str, gui: bool = False) -> None:
    command = f'source scripts/env.sh && exec uv run --no-sync python stage1/sim.py {"" if gui else "--headless"} "$@"'
    session.start("sim", ["bash", "-c", command, "sim", "--name", session.name, *arguments])
    try:
        session.wait_for_line("sim", "sim: ready", START_TIMEOUT_S)
    except SessionError as error:
        raise StartError(str(error)) from error


def with_fresh_starts(run: Callable[[int], int], tries: int = 3) -> int:
    """run(start) is told how many starts there have been. It must stop everything it started before it raises."""
    for start in range(1, tries + 1):
        try:
            return run(start)
        except StartError as error:
            print(f"start {start} of {tries} failed: {error}", flush=True)
            if start == tries:
                raise
    raise ValueError("tries must be at least 1")


def start_screen(session: Session, name: str, port: int, record: bool = False, mapping: bool = False) -> None:
    """The page for the audience; the simulator needs --view for it. The run goes on without it if it fails."""
    extra = (["--record"] if record else []) + (["--mapping"] if mapping else [])
    session.start_ros("screen", ["python3", "screen/node.py", "--name", name, "--port", str(port), *extra], vital=False)


def stop_delay(truth: dict) -> dict:
    """How soon after the last command the robot was told to slow down, and to stand."""
    last, t, speed = truth["command_times"][-1], truth["t"], np.linalg.norm(truth["wanted"], axis=1)
    after = t > last
    slower = t[after & (speed < speed[t <= last][-1] - 1e-6)]
    still = t[after & (speed == 0)]
    return {
        "slowing_after_s": float(slower[0] - last) if len(slower) else None,
        "standing_after_s": float(still[0] - last) if len(still) else None,
    }


def check_io(args) -> int:
    from spotdemo.nav_eval import load_truth
    from spotdemo.result import write_result

    with Session(args.name, args.domain) as session:
        session.start_ros("scan", ["python3", "nav/scan_node.py"])
        start_simulator(session, "--seed", str(args.seed), gui=args.gui)
        session.start_ros("check", ["python3", "stage1/check_io.py"])
        session.wait("check", 120)
        time.sleep(6)
        session.stop("sim")
    delay = stop_delay(load_truth(REPO / f"results/{args.name}_truth.npz"))
    passed = None not in delay.values() and delay["slowing_after_s"] <= 0.5 and delay["standing_after_s"] <= 1.2
    return write_result(args.name, passed, delay)


def make_map(args) -> int:
    from spotdemo.building import FLOORS
    from spotdemo.map_eval import evaluate_map, fit_pose, load_map, occupied_points
    from spotdemo.nav_eval import load_truth, motion_faults
    from spotdemo.result import write_result

    with Session(args.name, args.domain) as session:
        session.start_ros("slam", ["ros2", "launch", "nav/slam.launch.py"])
        if args.screen:
            start_screen(session, args.name, args.port, args.record, mapping=True)
        above = ["--view"] if args.screen else []
        above += ["--elevator", "--start-floor", str(args.floor)] if args.floor > 1 else []
        start_simulator(session, "--seed", str(args.seed), "--drive-map", *above, gui=args.gui)
        session.wait_for_line("sim", "sim: route finished", 900)
        time.sleep(5)  # the map is redrawn every 2 s
        target = f"/workspace/results/{args.name}_map"
        saver = ["ros2", "run", "nav2_map_server", "map_saver_cli", "-f", target]
        # by default it gives up after 2 s, no longer than the map takes to be redrawn
        saver += ["--ros-args", "-p", "use_sim_time:=true", "-p", "save_map_timeout:=20.0"]
        session.start_ros("saver", saver)
        session.wait("saver", 60)
        session.stop("sim")
    truth, floor = load_truth(REPO / f"results/{args.name}_truth.npz"), FLOORS[args.floor]
    drawn = load_map(REPO / f"results/{args.name}_map.yaml")
    # Lay the map over the floor plan once, as one would on site; the points of the patrol come from the plan.
    start = fit_pose(occupied_points(*drawn), floor.boxes, floor.points["home" if args.floor == 1 else "elevator"])
    (REPO / f"results/{args.name}_map_origin.json").write_text(json.dumps(asdict(start)) + "\n")
    result = evaluate_map(*drawn, floor.boxes, start, floor.mapping_route)
    faults = motion_faults(truth, floor.boxes)
    passed = result.pop("passed") and not faults["fell"] and faults["min_clearance_m"] > 0
    return write_result(args.name, passed, result | faults | {"seed": args.seed})


def check_boxes(boxes, route) -> None:
    for name, *_, trigger in boxes:
        if trigger not in route[:-1]:
            raise SystemExit(f"box {name} waits for the robot to leave {trigger}, which this route never does")


def patrol(args) -> int:
    from spotdemo.building import FLOOR1, PATROL
    from spotdemo.nav_eval import Arrival, evaluate_patrol, expected_failure, load_truth
    from spotdemo.result import write_result
    from spotdemo.track_plot import draw_track

    route = args.route or list(PATROL)
    check_boxes(args.box, route)
    boxes = [word for box in args.box for word in ("--box", *box)]
    with Session(args.name, args.domain) as session:
        session.start_ros("nav", ["ros2", "launch", "nav/nav.launch.py"])
        push = [] if args.push_after is None else ["--push-after", str(args.push_after)]
        start_simulator(session, "--seed", str(args.seed), *boxes, *push, gui=args.gui)
        command = ["python3", "stage1/patrol.py", "--name", args.name, "--route", *route]
        command += ["--start-error", *map(str, args.start_error)]
        if args.gui:
            rviz = ["rviz2", "-d", "nav/patrol.rviz", "--ros-args", "-p", "use_sim_time:=true"]
            session.start_ros("rviz", rviz, gui=True)
        session.start_ros("patrol", command)
        session.wait("patrol", args.timeout)
        session.stop("sim")
    arrivals = [
        Arrival(a["point"], a["ok"], a["reason"], a["t"])
        for a in json.loads((REPO / f"results/{args.name}_arrivals.json").read_text())
    ]
    truth = load_truth(REPO / f"results/{args.name}_truth.npz")
    result = evaluate_patrol(truth, arrivals, FLOOR1, route=route, boxes_wanted=len(args.box))
    if args.expect:
        standing = bool((truth["wanted"][-1] == 0).all())
        result["passed"] = expected_failure(result, arrivals, route, args.expect, standing)
    walked = float(np.hypot(np.diff(truth["x"]), np.diff(truth["y"])).sum())
    draw_track(REPO / "maps/floor1.yaml", truth, REPO / f"results/{args.name}_track.png")
    extra = {"seed": args.seed, "realtime_factor": float(truth["realtime_factor"]), "walked_m": walked}
    return write_result(args.name, result.pop("passed"), result | extra)


def lose_navigation(args) -> int:
    """Kill Nav2 outright while the robot walks: it must stop by itself."""
    from spotdemo.building import FLOOR1
    from spotdemo.nav_eval import load_truth, motion_faults
    from spotdemo.result import write_result

    with Session(args.name, args.domain) as session:
        session.start_ros("nav", ["ros2", "launch", "nav/nav.launch.py"])
        start_simulator(session, "--seed", str(args.seed), gui=args.gui)
        session.start_ros("patrol", ["python3", "stage1/patrol.py", "--name", args.name, "--route", "home", "elevator"])
        session.wait_for_line("patrol", "patrol: home", 120)
        time.sleep(15)
        session.kill("nav")
        session.wait("patrol", 120)  # go_to must notice, too
        session.stop("sim")
    told = json.loads((REPO / f"results/{args.name}_arrivals.json").read_text())[-1]["reason"]
    truth = load_truth(REPO / f"results/{args.name}_truth.npz")
    delay, faults = stop_delay(truth), motion_faults(truth, FLOOR1)
    walking = float(np.linalg.norm(truth["wanted"][truth["t"] <= truth["command_times"][-1]][-1]))
    stopped = None not in delay.values() and delay["standing_after_s"] <= 1.2
    told_so = told == "navigation_down"
    passed = told_so and stopped and walking > 0.1 and not faults["fell"] and faults["min_clearance_m"] > 0
    return write_result(args.name, passed, delay | faults | {"speed_when_killed": walking, "reason": told})


def discard_results(name: str, root: Path) -> None:
    """A run that breaks must not leave the outcome of an earlier one behind."""
    for ending in (".json", "_truth.npz", "_arrivals.json", "_track.png", "_map.pgm", "_map.yaml", "_map_origin.json"):
        (root / f"{name}{ending}").unlink(missing_ok=True)
    shutil.rmtree(root / f"{name}_screen", ignore_errors=True)


def add_screen_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--screen", action="store_true", help="serve the page for the audience")
    parser.add_argument("--record", action="store_true", help="keep what the page shows, to make a film of it")
    parser.add_argument("--port", type=int, default=8765)


def run_mode(mode, args, root: Path = REPO / "results") -> int:
    from spotdemo.result import write_result

    discard_results(args.name, root)
    try:
        return mode(args)
    except SessionError as error:
        return write_result(args.name, False, {"error": str(error)}, root)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["map", "io", "patrol", "silence"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--floor", type=int, default=1, choices=[1, 2], help="the floor to map")
    parser.add_argument("--domain", type=int, default=42)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--name", default=None)
    parser.add_argument("--timeout", type=float, default=2400, help="real seconds a patrol may take")
    parser.add_argument("--route", nargs="+", help="points to visit instead of the whole round")
    parser.add_argument("--start-error", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "DEG"))
    parser.add_argument("--box", nargs=7, action="append", default=[], metavar="V", help="see stage1/sim.py")
    parser.add_argument("--push-after", type=float, help="see stage1/sim.py")
    parser.add_argument("--expect", nargs="+", help="pass only if the patrol ends with one of these failures")
    add_screen_options(parser)
    args = parser.parse_args()
    args.name = args.name or args.mode
    exit_cleanly_when_terminated()
    return run_mode({"map": make_map, "io": check_io, "patrol": patrol, "silence": lose_navigation}[args.mode], args)


if __name__ == "__main__":
    sys.exit(main())
