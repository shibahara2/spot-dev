"""Stage 1: does Spot keep stepping at one steady, possibly very slow velocity?"""

import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--try", dest="tries", nargs=3, type=float, action="append", required=True, metavar="V")
parser.add_argument("--seconds", type=float, default=8.0, help="for each velocity")
parser.add_argument("--no-arm", action="store_true")
parser.add_argument("--raw", action="store_true", help="send the velocity to the policy as it is, without Drive")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--name", default="crawl")
args = parser.parse_args()
app = SimulationApp({"headless": True})

import numpy as np

from spotdemo.pose import to_rpy
from spotdemo.result import write_result
from spotdemo.sim.drive import Drive
from spotdemo.sim.rig import SpotRig
from spotdemo.sim.world import FRAME_DT, World

MAX_TILT_RAD = 0.15


def main() -> int:
    world = World(app)
    rig = SpotRig(with_arm=not args.no_arm)
    world.add_rig(rig)
    world.play()
    drive = Drive(rig, args.seed)

    def run(seconds, v):
        log = []
        drive.request(*v)
        for _ in range(round(seconds / FRAME_DT)):
            world.frame()
            if args.raw:
                rig.set_command(*v)
            else:
                drive.step(FRAME_DT)
            pos, quat = rig.base_pose()
            log.append((*pos, *to_rpy(quat)))
        return np.array(log)

    run(2.0, (0, 0, 0))
    rows = []
    for v in args.tries:
        log = run(args.seconds, v)
        late = log[len(log) // 2 :]
        c, s = np.cos(late[0, 5]), np.sin(late[0, 5])
        dx, dy = (late[-1, :2] - late[0, :2]) / (args.seconds / 2)
        got = [dx * c + dy * s, dy * c - dx * s, (np.unwrap(late[:, 5])[-1] - late[0, 5]) / (args.seconds / 2)]
        rows.append({"asked": v, "got": np.round(got, 3), "tilt_rad": float(np.abs(log[:, 3:5]).max())})
        print("crawl:", rows[-1], flush=True)
        if rows[-1]["tilt_rad"] > 0.6:
            break
        run(1.5, (0, 0, 0))
    worst = max(r["tilt_rad"] for r in rows)
    passed = worst <= MAX_TILT_RAD and len(rows) == len(args.tries)
    return write_result(args.name, passed, {"tilt_rad": worst, "rows": rows})


try:
    code = main()
except Exception:  # noqa: BLE001 - report the failure as an exit code
    traceback.print_exc()
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
