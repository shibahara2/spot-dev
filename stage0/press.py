"""Stage 0, check 4: standing Spot presses a spring-loaded button with its arm. No VLA involved.

The button position comes from the simulator here; finding it with the camera is stage 3 work.
The contact force is the button's contact sensor; a real Spot would use its hand force estimate.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--no-button", action="store_true", help="press at thin air; passes if it gives up cleanly")
parser.add_argument("--offset", type=float, nargs=3, default=(0.0, 0.0, 0.0), help="move the button by x y z metres")
parser.add_argument("--name", default=None)
args = parser.parse_args()
app = SimulationApp({"headless": args.headless})

import numpy as np
import omni.usd
from isaacsim.sensors.experimental.physics import Contact, ContactSensor
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

from spotdemo.arm_kin import STOW, ArmKinematics
from spotdemo.press import PressController
from spotdemo.result import write_result
from spotdemo.sim.rig import SpotRig
from spotdemo.sim.shot import Observer
from spotdemo.sim.world import FRAME_DT, World

READY = np.array([0.0, -1.6, 1.8, 0.0, -0.2, 0.0])
BUTTON = np.array([0.90, 0.0, 0.90]) + args.offset  # centre of the button's front face, in the world
OUTWARD = np.array([-1.0, 0.0, 0.0])
TRAVEL_M, LIT_M = 0.010, 0.005
RADIUS, THICKNESS = 0.02, 0.03


class Button:
    """A cylinder on a sprung slide in front of a wall; it lights when pushed in by 5 mm."""

    def __init__(self) -> None:
        self._stage = stage = omni.usd.get_context().get_stage()
        wall = UsdGeom.Cube.Define(stage, "/World/Wall")
        wall.GetSizeAttr().Set(1.0)
        wall.AddTranslateOp().Set(Gf.Vec3d(BUTTON[0] + THICKNESS + 0.05, 0.0, 0.75))
        wall.AddScaleOp().Set(Gf.Vec3f(0.06, 1.5, 1.5))
        wall.GetDisplayColorAttr().Set([Gf.Vec3f(0.6, 0.6, 0.65)])
        UsdPhysics.CollisionAPI.Apply(wall.GetPrim())

        self._path = "/World/Button"
        self._rest = Gf.Vec3d(BUTTON[0] + THICKNESS / 2, BUTTON[1], BUTTON[2])
        self._shape = shape = UsdGeom.Cylinder.Define(stage, self._path)
        shape.GetAxisAttr().Set("X")
        shape.GetRadiusAttr().Set(RADIUS)
        shape.GetHeightAttr().Set(THICKNESS)
        shape.AddTranslateOp().Set(self._rest)
        self._colour(0.7, 0.1, 0.1)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(shape.GetPrim())
        UsdPhysics.MassAPI.Apply(shape.GetPrim()).GetMassAttr().Set(0.05)

        slide = UsdPhysics.PrismaticJoint.Define(stage, "/World/ButtonSlide")
        slide.GetBody1Rel().SetTargets([Sdf.Path(self._path)])
        slide.GetLocalPos0Attr().Set(Gf.Vec3f(self._rest))  # body0 is the world
        slide.GetAxisAttr().Set("X")
        slide.GetLowerLimitAttr().Set(0.0)
        slide.GetUpperLimitAttr().Set(TRAVEL_M)
        spring = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
        spring.GetStiffnessAttr().Set(600.0)  # 5 mm needs 3 N, so the 5 N contact threshold lights it
        spring.GetDampingAttr().Set(5.0)
        spring.GetTargetPositionAttr().Set(0.0)
        self._contact = ContactSensor(
            Contact.create(f"{self._path}/contact", min_threshold=0, max_threshold=1e6, radius=-1.0)
        )
        self.lit = False

    def _colour(self, *rgb) -> None:
        self._shape.GetDisplayColorAttr().Set([Gf.Vec3f(*rgb)])

    def read(self) -> float:
        """Update the lamp and return the contact force in newtons."""
        depth = omni.usd.get_world_transform_matrix(self._shape.GetPrim()).ExtractTranslation()[0] - self._rest[0]
        if depth >= LIT_M and not self.lit:
            self.lit = True
            self._colour(0.1, 1.0, 0.2)
        reading = self._contact.get_sensor_reading()  # get_data() would repeat stale values
        return float(reading.value) if reading.is_valid else 0.0


def rotation(quat) -> np.ndarray:
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def main() -> int:
    name = args.name or ("press_no_button" if args.no_button else "press")
    world = World(app)
    rig = SpotRig(position=[0.0, 0.0, 0.5])
    world.add_rig(rig)
    button = None if args.no_button else Button()
    observer = Observer()
    observer.look((0.55, -1.5, 1.2), (0.6, 0.0, 0.8))
    kin = ArmKinematics.from_json(Path(__file__).resolve().parents[1] / "spotdemo" / "arm_chain.json")
    world.play()

    seen = {"force": 0.0, "low": np.inf, "miss": np.inf}

    def frame() -> float:
        world.frame()
        force = button.read() if button else 0.0
        seen["force"] = max(seen["force"], force)
        seen["low"] = min(seen["low"], rig.base_pose()[0][2])
        return force

    def sweep(goal, seconds) -> None:
        start = rig.arm_q()
        steps = round(seconds / FRAME_DT)
        for i in range(1, steps + 1):
            rig.set_arm(start + (goal - start) * i / steps)
            frame()

    for _ in range(round(3 / FRAME_DT)):
        frame()
    home = rig.base_pose()[0]
    rig.plant()
    rig.set_command(0.3, 0.0, 0.0)  # must be ignored: a navigation stack may keep sending
    sweep(READY, 3.0)
    observer.save(f"results/{name}_ready.png")

    press = PressController(BUTTON, OUTWARD)
    target_q, force, last_state = rig.arm_q(), 0.0, ""
    lead = np.zeros(3)  # the arm sags under its own weight; this slowly takes up the difference
    while press.state not in ("DONE", "FAILED"):
        pos, quat = rig.base_pose()
        rot = rotation(quat)
        tip = pos + rot @ kin.fk(rig.arm_q())[:3, 3]
        goal = press.update(world.time, tip, force)
        lead = np.clip(lead + 0.05 * (goal - tip), -0.05, 0.05)
        # The body gives a little under load, so the world target is re-expressed in the base frame every tick.
        target_q = kin.ik_step(target_q, rot.T @ (goal + lead - pos), rot.T @ -OUTWARD)
        rig.set_arm(target_q)
        force = frame()
        if press.state != last_state:
            last_state = press.state
            print(f"press: {last_state} t={world.time:.2f} tip={np.round(tip, 3)} force={force:.1f}", flush=True)
            observer.save(f"results/{name}_{last_state.lower()}.png")
        seen["miss"] = min(seen["miss"], float(np.linalg.norm(tip - BUTTON)))
    sweep(STOW, 3.0)
    for _ in range(round(1 / FRAME_DT)):
        frame()
    stowed = bool(np.abs(rig.arm_q() - STOW).max() < 0.10)
    rig.unplant()  # the press only counts if the robot can walk away afterwards
    frame()
    stale = bool(np.any(rig.command()))
    rig.set_command(-0.3, 0.0, 0.0)
    before = rig.base_pose()[0]
    for _ in range(round(3 / FRAME_DT)):
        frame()
    backed_off = float(before[0] - rig.base_pose()[0][0])
    observer.save(f"results/{name}_end.png")

    fell = seen["low"] < 0.30
    lit = bool(button and button.lit)
    left = 0.4 <= backed_off <= 1.2 and not stale
    if args.no_button:
        passed = (press.state, press.reason) == ("FAILED", "not_reached") and stowed and left and not fell
    else:
        passed = press.state == "DONE" and lit and stowed and left and not fell
    return write_result(
        name,
        passed,
        {
            "button": BUTTON,
            "state": press.state,
            "reason": press.reason,
            "lit": lit,
            "max_force_n": seen["force"],
            "fell": fell,
            "stowed": stowed,
            "closest_tip_m": seen["miss"],
            "base_drift_m": float(np.linalg.norm((before - home)[:2])),
            "backed_off_m": backed_off,
            "stale_command": stale,
        },
    )


try:
    code = main()
except Exception:  # noqa: BLE001 - report the failure as an exit code
    traceback.print_exc()
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
