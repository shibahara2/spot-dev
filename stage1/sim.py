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
parser.add_argument("--camera", action="store_true", help="publish the hand camera, too")
parser.add_argument("--meter", action="append", default=[], metavar="NAME=VALUE", help="what a meter shows")
parser.add_argument("--meter-sweep", type=int, default=None, metavar="SEED",
                    help="give every meter another value each time the arm is stowed")
parser.add_argument("--hot", action="append", default=[], metavar="EQUIPMENT=CELSIUS", help="an overheated spot")
parser.add_argument("--elevator", action="store_true", help="floor 2 and the elevator, too")
parser.add_argument("--start-floor", type=int, default=1, choices=[1, 2])
parser.add_argument("--start-at", type=float, nargs=3, metavar=("X", "Y", "DEG"), help="instead of the usual place")
parser.add_argument("--car-at", type=int, default=1, choices=[1, 2], help="the floor where the car waits")
parser.add_argument("--dwell", type=float, default=30.0, help="seconds that the elevator's door stays open")
parser.add_argument("--dead-button", action="append", default=[], metavar="NAME", help="a button that does nothing")
parser.add_argument("--view", action="store_true", help="publish pictures for the audience, too")
parser.add_argument("--in-car-box", action="store_true", help="something stands in the car")
args = parser.parse_args()
app = SimulationApp({"headless": args.headless})

import numpy as np

from spotdemo.arm_kin import ArmKinematics
from spotdemo.building import FLOOR1, FLOORS, Box, Pose2D, clearance
from spotdemo.elevator import CAR_X, Elevator
from spotdemo.meters import meters_on, sweep
from spotdemo.pose import flat, to_matrix, to_rpy
from spotdemo.sim.building import add_box, build
from spotdemo.sim.elevator import HandForce, SimElevator, build_floors
from spotdemo.sim.meters import Dials
from spotdemo.sim.rig import SpotRig
from spotdemo.sim.sensors import PhotoCamera, attach_sensors
from spotdemo.sim.shot import Observer
from spotdemo.sim.world import FRAME_DT, World
from spotdemo.thermal import equipment_on, thermal_image
from spotdemo.viewpoint import viewpoint
from stage1.drive_map import Operator

MIN_BOX_DISTANCE_M = 1.0
SETTLE_S = 1.0
THERMAL_EVERY = 25  # frames, twice a second
VIEW_EVERY = 5  # frames, ten a second
VIEW_SIZE = (1280, 720)
PUSH_N = 6000.0  # half a metre above the body, for one physics step (2 ms) per frame during 0.4 s


def main() -> int:
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.rendering_manager import ViewportManager

    world = World(app)
    lift = force = None
    if args.elevator:
        build_floors()
        lift = SimElevator(Elevator(args.car_at, args.dwell), set(args.dead_button), args.in_car_box)
    else:
        build(FLOOR1)
    floors = tuple(FLOORS) if args.elevator else (1,)
    meters, equipment = meters_on(floors), equipment_on(floors)
    dials = Dials(meters)
    for name, value in (setting.split("=") for setting in args.meter):
        dials.set(name, float(value))
    hot = {name: float(value) for name, value in (setting.split("=") for setting in args.hot)}
    if not hot.keys() <= equipment.keys():
        raise SystemExit(f"--hot knows only {list(equipment)}")
    values = iter(()) if args.meter_sweep is None else sweep(meters, args.meter_sweep)
    begin = FLOORS[args.start_floor]
    home = begin.points["home" if args.start_floor == 1 else "elevator"]
    if args.start_at:
        home = Pose2D(*args.start_at[:2], np.radians(args.start_at[2]))
    rig = SpotRig(position=[home.x, home.y, 0.8 + begin.z], yaw=home.yaw)
    world.add_rig(rig)
    if lift:
        force = HandForce(rig.wrist_link_path)
    keep = attach_sensors(rig, camera=args.camera)  # noqa: F841 - the publishers stop when these are collected
    photos = PhotoCamera(rig) if args.camera else None
    from spotdemo.sim.ros_io import RosIO  # needs the ROS bridge that attach_sensors enables

    watcher = Observer(size=VIEW_SIZE) if args.view else None
    world.play()
    for _ in range(round(SETTLE_S / FRAME_DT)):
        world.frame()
    io = RosIO(rig, args.seed, force)
    io.drive.ground = begin.z
    waiting = [(Box(n, (float(x), float(y), float(sz) / 2), (float(sx), float(sy), float(sz)), (0.75, 0.55, 0.3)), t)
               for n, x, y, sx, sy, sz, t in args.box]  # fmt: skip
    operator = Operator(begin.mapping_route) if args.drive_map else None
    body = RigidPrim(rig.base_link_path) if args.push_after is not None else None
    stop: list[int] = []
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda n, _: stop.append(n))

    def change_meters() -> None:
        for name, value in next(values, {}).items():
            dials.set(name, value)

    kin = ArmKinematics.from_json(Path(__file__).resolve().parents[1] / "spotdemo/arm_chain.json")
    noise, present = np.random.default_rng(args.seed + 2000), {n: list(FLOORS[n].boxes) for n in floors}
    ground, floor, side = begin.z, begin.number, None

    change_meters()
    rode: list[tuple] = []
    log, shown, arm_out, placed, walking_since, finished = [], [], False, [], None, None
    wall, begun = time.monotonic(), io.now()
    print("sim: ready", flush=True)
    while not stop and io.now() - begun < args.seconds and app.is_running():
        now, pose = io.now(), flat(*rig.base_pose())
        if lift:
            lift.step(FRAME_DT, now, pose, rig.base_pose()[0][2])
            ground, floor = lift.under(pose, rig.base_pose()[0][2])
            io.drive.ground = ground
        if operator is not None and now - begun > 5.0:  # SLAM has had time to start
            io.drive.request(*operator.command(pose))
            if operator.done and finished is None:
                finished = now
                print("sim: route finished", flush=True)
        for event in io.events():
            for box, trigger in [w for w in waiting if event == f"leaving:{w[1]}"]:
                if clearance(pose, [box]) < MIN_BOX_DISTANCE_M:
                    raise RuntimeError(f"box {box.name} would appear within {MIN_BOX_DISTANCE_M} m of the robot")
                add_box(box, ground)
                present[floor].append(box)
                placed.append((now, *box.centre[:2], box.centre[2] + ground, *box.size))
                waiting.remove((box, trigger))
                print(f"sim: placed {box.name} at t={now:.1f}", flush=True)
        if walking_since is None and np.any(io.drive.wanted):
            walking_since = now
        if body is not None and walking_since is not None and 0 <= now - walking_since - args.push_after < 0.4:
            high = rig.base_pose()[0] + (0.0, 0.0, 0.5)
            body.apply_forces_and_torques_at_pos(forces=np.array([[0.0, PUSH_N, 0.0]]), positions=high[None])
        io.step(FRAME_DT)
        if arm_out and not io.arm.busy:
            change_meters()
        arm_out = io.arm.busy
        if args.camera and arm_out and len(log) % THERMAL_EVERY == 0:
            at, (w, *xyz) = rig.base_pose()
            at = at - (0.0, 0.0, ground)
            io.publish_thermal(thermal_image(to_matrix(at, (*xyz, w)) @ kin.camera(rig.arm_q()), present[floor or 1], hot, noise))
        if watcher or not args.headless:
            in_car = lift is not None and pose.x > CAR_X[0]
            *places, side = viewpoint(pose, present[floor or 1], arm_out, in_car, side)
            eye, target = ([x, y, z + ground] for x, y, z in places)
            if not args.headless:
                ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=eye, target=target)
            if watcher:
                if len(log) % VIEW_EVERY == 0 and (picture := watcher.jpeg()):
                    io.publish_view(picture)
                watcher.look(eye, target)
        if photos and io.photo_wanted():
            photos.take()
        world.frame()
        if photos and (picture := photos.step()):
            io.publish_photo(picture)
        pos, quat = rig.base_pose()
        rpy = to_rpy(quat)
        shown.append(list(dials.values().values()))
        rode.append((floor, pos[2], io.force, *((lift.logic.z, lift.logic.vz, *lift.logic.opening.values()) if lift else ())))
        log.append((io.now(), pos[0], pos[1], rpy[2], pos[2] - ground, np.abs(rpy[:2]).max(), *io.drive.wanted, *rig.command()))
    factor = (io.now() - begun) / (time.monotonic() - wall)
    t, x, y, yaw, height, tilt, *commands = np.array(log).T
    Path("results").mkdir(exist_ok=True)
    stood = np.array(rode, dtype=float)
    ride = {"floor": stood[:, 0].astype(int), "z": stood[:, 1]}
    if lift:
        ride |= {"car_z": stood[:, 3], "car_vz": stood[:, 4], "doors": stood[:, 5:], "force": stood[:, 2]}
        ride |= {"pressed_t": np.array([t for t, _ in lift.pressed]), "pressed": np.array([n for _, n in lift.pressed], dtype=str)}
    np.savez(f"results/{args.name}_truth.npz", t=t, x=x, y=y, yaw=yaw, height=height, tilt=tilt,
             wanted=np.array(commands[:3]).T, sent=np.array(commands[3:]).T, command_times=np.array(io.command_times),
             boxes=np.array(placed).reshape(-1, 7), realtime_factor=factor,
             hot_names=np.array(sorted(hot), dtype=str), meter_names=np.array(list(dials.values())), meters=np.array(shown), **ride)  # fmt: skip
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
