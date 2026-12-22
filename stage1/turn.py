"""Stage 1: how far does Spot wander while it turns on the spot?"""

import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--wz", type=float, default=0.5)
parser.add_argument("--lead", type=float, default=0.4, help="speed of the 2 s walk before the turn")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--name", default="turn")
args = parser.parse_args()
app = SimulationApp({"headless": True})

import numpy as np

from spotdemo.gait_eval import evaluate_walk
from spotdemo.pose import to_rpy
from spotdemo.result import write_result
from spotdemo.sim.drive import Drive
from spotdemo.sim.rig import SpotRig
from spotdemo.sim.world import FRAME_DT, World

MAX_SHIFT_M = 0.15
YAW_RANGE = (0.9, 1.1)


def main() -> int:
    world = World(app)
    rig = SpotRig()
    world.add_rig(rig)
    world.play()
    drive = Drive(rig, args.seed)
    log = []
    for seconds, vx, wz in ((1.5, 0, 0), (2, args.lead, 0), (4, 0, args.wz), (2, 0, 0)):
        drive.request(vx, 0.0, wz)
        for _ in range(round(seconds / FRAME_DT)):
            world.frame()
            drive.step(FRAME_DT)
            pos, quat = rig.base_pose()
            log.append((world.time, pos, to_rpy(quat), drive.wanted))
    t, pos, rpy, cmd = (np.array(column) for column in zip(*log))
    np.savez(f"results/{args.name}.npz", t=t, pos=pos, rpy=rpy, cmd=cmd)
    m = evaluate_walk(t, pos, rpy, cmd)
    passed = not m["fell"] and m["turn_shift_m"] <= MAX_SHIFT_M and YAW_RANGE[0] <= m["yaw_ratio"] <= YAW_RANGE[1]
    m.pop("passed")
    return write_result(args.name, passed, m | {"wz": args.wz, "lead": args.lead})


try:
    code = main()
except Exception:  # noqa: BLE001 - report the failure as an exit code
    traceback.print_exc()
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
