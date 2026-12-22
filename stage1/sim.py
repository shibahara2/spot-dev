"""Stage 1 simulator: Spot on floor 1, steered over ROS 2 or by the stand-in operator who makes the map.

Writes results/<name>_truth.npz for the evaluation. The true pose never goes to a ROS topic.
"""

import argparse
import os
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--seed", type=int, default=1, help="odometry errors")
parser.add_argument("--seconds", type=float, default=1200.0, help="simulated seconds at most")
parser.add_argument("--name", default="sim")
parser.add_argument("--drive-map", action="store_true", help="walk the mapping route, then stop")
parser.add_argument(
    "--box",
    nargs=7,
    action="append",
    default=[],
    metavar=("NAME", "X", "Y", "SX", "SY", "SZ", "TRIGGER"),
    help="a box that appears when the robot sets off from the point TRIGGER",
)
parser.add_argument("--push-after", type=float, default=None, help="knock the robot over so long after it first walks")
args = parser.parse_args()
app = SimulationApp({"headless": args.headless})

import numpy as np

from spotdemo.building import FLOOR1, MAPPING_ROUTE, POINTS, Box, clearance
from spotdemo.pose import flat, to_rpy
from spotdemo.sim.building import add_box, build
from spotdemo.sim.rig import SpotRig
from spotdemo.sim.sensors import attach_sensors
from spotdemo.sim.world import FRAME_DT, World
from stage1.drive_map import Operator

MIN_BOX_DISTANCE_M = 1.0
SETTLE_S = 1.0
PUSH_N = 6000.0  # half a metre above the body, for one physics step (2 ms) per frame during 0.4 s


def main() -> int:
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.rendering_manager import ViewportManager

    world = World(app)
    build(FLOOR1)
    home = POINTS["home"]
    rig = SpotRig(position=[home.x, home.y, 0.8])
    world.add_rig(rig)
    keep = attach_sensors(rig, camera=False)  # noqa: F841 - the publishers stop when these are collected
    from spotdemo.sim.ros_io import RosIO  # needs the ROS bridge that attach_sensors enables

    world.play()
    for _ in range(round(SETTLE_S / FRAME_DT)):
        world.frame()
    io = RosIO(rig, args.seed)
    waiting = [(Box(n, (float(x), float(y), float(sz) / 2), (float(sx), float(sy), float(sz)), (0.75, 0.55, 0.3)), t)
               for n, x, y, sx, sy, sz, t in args.box]  # fmt: skip
    operator = Operator(MAPPING_ROUTE) if args.drive_map else None
    body = RigidPrim(rig.base_link_path) if args.push_after is not None else None
    stop: list[int] = []
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda n, _: stop.append(n))

    log, placed, walking_since, finished = [], [], None, None
    wall, begun = time.monotonic(), io.now()
    print("sim: ready", flush=True)
    while not stop and io.now() - begun < args.seconds and app.is_running():
        now, pose = io.now(), flat(*rig.base_pose())
        if operator is not None and now - begun > 5.0:  # SLAM has had time to start
            io.drive.request(*operator.command(pose))
            if operator.done and finished is None:
                finished = now
                print("sim: route finished", flush=True)
        for event in io.events():
            for box, trigger in [w for w in waiting if event == f"leaving:{w[1]}"]:
                if clearance(pose, [box]) < MIN_BOX_DISTANCE_M:
                    raise RuntimeError(f"box {box.name} would appear within {MIN_BOX_DISTANCE_M} m of the robot")
                add_box(box)
                placed.append((now, *box.centre, *box.size))
                waiting.remove((box, trigger))
                print(f"sim: placed {box.name} at t={now:.1f}", flush=True)
        if walking_since is None and np.any(io.drive.wanted):
            walking_since = now
        if body is not None and walking_since is not None and 0 <= now - walking_since - args.push_after < 0.4:
            high = rig.base_pose()[0] + (0.0, 0.0, 0.5)
            body.apply_forces_and_torques_at_pos(forces=np.array([[0.0, PUSH_N, 0.0]]), positions=high[None])
        io.step(FRAME_DT)
        if not args.headless:  # follow the robot from above and behind the south wall's side
            ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[pose.x - 2.6, pose.y - 2.6, 3.4],
                                            target=[pose.x + 0.6, pose.y + 0.6, 0.4])  # fmt: skip
        world.frame()
        pos, quat = rig.base_pose()
        rpy = to_rpy(quat)
        log.append((io.now(), pos[0], pos[1], rpy[2], pos[2], np.abs(rpy[:2]).max(), *io.drive.wanted, *rig.command()))
    factor = (io.now() - begun) / (time.monotonic() - wall)
    t, x, y, yaw, height, tilt, *commands = np.array(log).T
    Path("results").mkdir(exist_ok=True)
    np.savez(f"results/{args.name}_truth.npz", t=t, x=x, y=y, yaw=yaw, height=height, tilt=tilt,
             wanted=np.array(commands[:3]).T, sent=np.array(commands[3:]).T, command_times=np.array(io.command_times),
             boxes=np.array(placed).reshape(-1, 7), realtime_factor=factor)  # fmt: skip
    print(f"sim: saved, realtime factor {factor:.2f}", flush=True)
    return 0


try:
    code = main()
except Exception:  # noqa: BLE001 - report the failure as an exit code
    traceback.print_exc()
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
