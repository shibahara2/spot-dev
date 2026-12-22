"""Stage 0, check 3 (simulator side): publish lidar and hand camera while Spot stands, then walks."""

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
parser.add_argument("--seconds", type=float, default=60.0, help="simulated seconds to run")
args = parser.parse_args()
app = SimulationApp({"headless": args.headless})

import numpy as np

from spotdemo.result import write_result
from spotdemo.sim.rig import SpotRig
from spotdemo.sim.sensors import attach_sensors
from spotdemo.sim.world import World

LOOK_AHEAD = np.array([0.0, -1.6, 1.8, 0.0, -0.2, 0.0])
STAND_S = 20.0


def main() -> int:
    world = World(app, "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd")
    rig = SpotRig()
    world.add_rig(rig)
    keep = attach_sensors(rig)  # noqa: F841 - the publishers stop when these are collected
    world.play()
    world.frame()
    rig.set_arm(LOOK_AHEAD)
    print("sensors: publishing", flush=True)
    start = time.monotonic()
    lowest = np.inf
    while world.time < args.seconds:
        rig.set_command(0.3 if world.time > STAND_S else 0.0, 0.0, 0.0)
        world.frame()
        lowest = min(lowest, rig.base_pose()[0][2])
    factor = world.time / (time.monotonic() - start)
    return write_result("sensors_sim", lowest > 0.30, {"realtime_factor": factor, "min_height_m": lowest})


try:
    code = main()
except Exception:  # noqa: BLE001 - report the failure as an exit code
    traceback.print_exc()
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
