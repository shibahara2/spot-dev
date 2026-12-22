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
parser.add_argument("--seconds", type=float, default=26.0, help="simulated seconds to run")
args = parser.parse_args()
app = SimulationApp({"headless": args.headless})  # "enable_motion_bvh" hangs at startup on GB10

import numpy as np
import omni.usd
from pxr import Gf, UsdGeom, UsdPhysics

from spotdemo.arm_kin import STOW
from spotdemo.result import write_result
from spotdemo.sim.rig import SpotRig
from spotdemo.sim.sensors import attach_sensors
from spotdemo.sim.world import World

LOOK_AHEAD = np.array([0.0, -1.6, 1.8, 0.0, -0.2, 0.0])
STAND_S = 16.0  # arm out and feet planted until then; the ROS check records 10 s


# centre, size, colour: a room with a few things in it
ROOM = [
    ((3.0, 4.0, 1.25), (12.0, 0.1, 2.5), (0.7, 0.7, 0.75)),
    ((3.0, -4.0, 1.25), (12.0, 0.1, 2.5), (0.7, 0.7, 0.75)),
    ((9.0, 0.0, 1.25), (0.1, 8.0, 2.5), (0.75, 0.7, 0.6)),
    ((-3.0, 0.0, 1.25), (0.1, 8.0, 2.5), (0.75, 0.7, 0.6)),
    ((7.0, 1.0, 0.9), (0.8, 1.0, 1.8), (0.2, 0.5, 0.3)),
    ((6.0, -1.2, 0.4), (0.8, 0.8, 0.8), (0.8, 0.3, 0.1)),
    ((8.9, -0.5, 1.6), (0.1, 0.5, 0.3), (0.1, 0.2, 0.9)),
]


def build_room() -> None:
    stage = omni.usd.get_context().get_stage()
    for i, (centre, size, colour) in enumerate(ROOM):
        box = UsdGeom.Cube.Define(stage, f"/World/Room/box_{i}")
        box.GetSizeAttr().Set(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*centre))
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        box.GetDisplayColorAttr().Set([Gf.Vec3f(*colour)])
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())


def main() -> int:
    world = World(app)
    build_room()
    rig = SpotRig()
    world.add_rig(rig)
    keep = attach_sensors(rig)  # noqa: F841 - the publishers stop when these are collected
    world.play()
    for _ in range(50):
        world.frame()
    rig.plant()
    for i in range(1, 101):
        rig.set_arm(STOW + (LOOK_AHEAD - STOW) * i / 100)
        world.frame()
    print("sensors: publishing", flush=True)
    start, begun = time.monotonic(), world.time
    lowest, walking, beat = np.inf, False, -1.0
    while world.time < args.seconds:
        if world.time > STAND_S:  # put the arm away over 2 s, then walk
            rig.set_arm(LOOK_AHEAD + (STOW - LOOK_AHEAD) * min(1.0, (world.time - STAND_S) / 2.0))
        if world.time > STAND_S + 3.0 and not walking:
            walking = True
            rig.unplant()
            rig.set_command(0.3, 0.0, 0.0)
        world.frame()
        if world.time - beat > 0.5:
            beat = world.time
            Path("results/sensors_alive").touch()  # stage0/load_test.py checks that this keeps changing
        lowest = min(lowest, rig.base_pose()[0][2])
    factor = (world.time - begun) / (time.monotonic() - start)
    return write_result("sensors_sim", lowest > 0.30, {"realtime_factor": factor, "min_height_m": lowest})


try:
    code = main()
except Exception:  # noqa: BLE001 - report the failure as an exit code
    traceback.print_exc()
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
