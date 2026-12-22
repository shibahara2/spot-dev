"""Stage 0, check 2: Spot carrying its arm walks, turns, and stands under the official policy."""

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--no-arm", action="store_true")
parser.add_argument("--speed", type=float, default=0.5)
parser.add_argument("--name", default=None, help="result name, so several runs can go side by side")
args = parser.parse_args()
app = SimulationApp({"headless": args.headless})

import numpy as np

from spotdemo.arm_kin import STOW
from spotdemo.gait_eval import evaluate_walk
from spotdemo.result import write_result
from spotdemo.sim.rig import SpotRig
from spotdemo.sim.shot import Observer
from spotdemo.sim.world import FRAME_DT, World

PHASES = [(2, 0.0, 0.0), (8, args.speed, 0.0), (4, 0.0, 0.5), (4, args.speed, 0.0), (10, 0.0, 0.0)]


def to_rpy(quat) -> np.ndarray:
    w, x, y, z = quat
    return np.array(
        [
            np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
            np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ]
    )


def main() -> int:
    name = args.name or ("walk_no_arm" if args.no_arm else "walk")
    world = World(app)
    rig = SpotRig(with_arm=not args.no_arm)
    world.add_rig(rig)
    observer = Observer()
    world.play()
    log, arm_error = [], 0.0
    wall, sim = time.monotonic(), world.time
    for seconds, vx, wz in PHASES:
        rig.set_command(vx, 0.0, wz)
        for _ in range(round(seconds / FRAME_DT)):
            world.frame()
            pos, quat = rig.base_pose()
            log.append((world.time, pos, to_rpy(quat), rig.command()))
            if rig.with_arm:
                arm_error = max(arm_error, float(np.abs(rig.arm_q() - STOW).max()))
            observer.look(pos + np.array([-1.8, -2.2, 0.9]), pos)
            if len(log) % 150 == 0:
                observer.save(f"results/{name}_{len(log) // 150:02d}.png")
    factor = (world.time - sim) / (time.monotonic() - wall)
    t, pos, rpy, cmd = (np.array(column) for column in zip(*log))
    Path("results").mkdir(exist_ok=True)
    np.savez(f"results/{name}.npz", t=t, pos=pos, rpy=rpy, cmd=cmd)
    metrics = evaluate_walk(t, pos, rpy, cmd)
    passed = metrics.pop("passed") and arm_error <= 0.10
    metrics |= {"arm_error_rad": arm_error, "realtime_factor": factor, "speed": args.speed, "with_arm": rig.with_arm}
    return write_result(name, passed, metrics)


try:
    code = main()
except Exception:  # noqa: BLE001 - report the failure as an exit code
    traceback.print_exc()
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)  # app.close() can end the process with status 0
