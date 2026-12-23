"""Spot (with arm) in Isaac Sim: spawning, walking by the official policy, arm position targets.

Import only after SimulationApp has started.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import omni.usd
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.robot.policy.examples import RobotPolicyRunner, get_spot_spec
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, UsdGeom, UsdPhysics

from spotdemo.arm_kin import ARM_JOINTS, GRIPPER_CLOSED, GRIPPER_JOINT, STOW
from spotdemo.ramp import ramp
from spotdemo.stance import room

LEG_JOINTS = tuple(f"{leg}_{joint}" for joint in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr"))
LEGS = ("fl", "fr", "hl", "hr")
FOOT_IN_SHIN = (0.0, 0.0, -0.3365)
ARM_STIFFNESS = 400.0
ARM_DAMPING = 40.0
# The policy was trained on a 31.6 kg robot; the arm makes it 39.1 kg. Leg gains in the same proportion restore the
# trained motion: with the original ones the body sags and lurches sideways in left turns. Torque limits are kept.
LEG_GAIN_SCALE = 39.07 / 31.60
STANCE_STIFFNESS = 500.0
STANCE_DAMPING = 20.0
MAX_ACCELERATION = np.array([0.5, 0.5, 1.0])  # m/s^2, m/s^2, rad/s^2


def _scale_leg_gains(config) -> None:
    """Scale the gains of the leg motor models that the runner builds from its policy configuration."""
    original = config.actuator_model_specs

    def scaled(joint_names):
        return [
            replace(
                spec,
                stiffness=tuple(k * LEG_GAIN_SCALE for k in spec.stiffness),
                damping=tuple(d * LEG_GAIN_SCALE for d in spec.damping),
            )
            for spec in original(joint_names)
        ]

    object.__setattr__(config, "actuator_model_specs", scaled)  # the official runner has no setting for it


def _use_trained_leg_shapes(stage, prim_path: str) -> None:
    """Give the arm model the leg collision shapes of spot.usd, the model the walking policy was trained on.

    The arm model ships with thicker thighs and cylindrical feet. Its legs touch each other while walking,
    and the robot falls over within seconds.
    """

    def add(shape, position, tilt_deg: float = 0.0) -> None:
        shape.AddTranslateOp().Set(Gf.Vec3d(*position))
        shape.AddRotateYOp().Set(tilt_deg)
        UsdGeom.Imageable(shape).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())

    for leg in LEGS:
        upper, lower = f"{prim_path}/{leg}_uleg", f"{prim_path}/{leg}_lleg"
        for link in (upper, lower):
            stage.GetPrimAtPath(f"{link}/collisions").SetActive(False)
        for path, radius, height, position, tilt in (
            (f"{upper}/trained_thigh", 0.035, 0.30, (0.0, 0.0, -0.115), 0.0),
            (f"{lower}/trained_shin", 0.015, 0.35, (0.0105, 0.0, -0.15), -2.58),
        ):
            capsule = UsdGeom.Capsule.Define(stage, path)
            capsule.GetAxisAttr().Set("Z")
            capsule.GetRadiusAttr().Set(radius)
            capsule.GetHeightAttr().Set(height)
            add(capsule, position, tilt)
        foot = UsdGeom.Sphere.Define(stage, f"{lower}/trained_foot")
        foot.GetRadiusAttr().Set(0.035)
        add(foot, FOOT_IN_SHIN)


FINGERTIP_RADIUS = 0.01


def _add_fingertip_shape(stage, wrist_path: str) -> None:
    """The arm model ships without any collision shapes. Give the closed fingertip one, so it can press things."""
    tip = json.loads((Path(__file__).resolve().parents[1] / "arm_chain.json").read_text())["tip"]
    ball = UsdGeom.Sphere.Define(stage, f"{wrist_path}/fingertip")
    ball.GetRadiusAttr().Set(FINGERTIP_RADIUS)
    ball.AddTranslateOp().Set(Gf.Vec3d(tip[0] - FINGERTIP_RADIUS, tip[1], tip[2]))
    UsdGeom.Imageable(ball).MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(ball.GetPrim())


def _add_arm_shapes(stage, prim_path: str) -> None:
    """Forearm and hand can touch the world, but not the robot itself: the carried arm lies on the body."""
    links = {"arm0_link_el0": ((0.02, 0.0, 0.04), (0.38, 0.0, 0.07), 0.05), "arm0_link_wr1": ((0.02, 0.0, 0.0), (0.16, 0.0, 0.0), 0.045)}
    others = [f"{prim_path}/base", *(f"{prim_path}/{leg}_{part}" for leg in LEGS for part in ("hip", "uleg", "lleg"))]
    others = [path for path in others if stage.GetPrimAtPath(path)]
    arm = [f"{prim_path}/{name}" for name in ("arm0_link_sh0", "arm0_link_sh1", *links)]
    for name, (start, end, radius) in links.items():
        path = f"{prim_path}/{name}"
        capsule = UsdGeom.Capsule.Define(stage, f"{path}/shape")
        capsule.GetAxisAttr().Set("X")
        capsule.GetRadiusAttr().Set(radius)
        capsule.GetHeightAttr().Set(end[0] - start[0])
        capsule.AddTranslateOp().Set(Gf.Vec3d(*((a + b) / 2 for a, b in zip(start, end, strict=True))))
        UsdGeom.Imageable(capsule).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
        apart = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(path)).GetFilteredPairsRel()
        apart.SetTargets([p for p in (*others, *arm) if p != path])


class SpotRig:
    def __init__(self, prim_path: str = "/World/Spot", with_arm: bool = True, position=None, yaw: float = 0.0) -> None:
        self.with_arm = with_arm
        self._prim_path = prim_path
        if with_arm:
            usd = get_assets_root_path() + "/Isaac/Robots/BostonDynamics/spot/spot_with_arm.usd"
            spec = get_spot_spec(usd_path=usd)
        else:
            spec = get_spot_spec()
        self._spec = spec
        turned = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))] if yaw else None  # wxyz
        self._runner = RobotPolicyRunner(spec, prim_path=prim_path, position=position, orientation=turned)
        self._command = np.zeros(3)
        self._wanted_command = np.zeros(3)
        self._sway = 0.0
        self._arm_target = STOW.copy()
        self._started = False
        self._planted = False
        self._arm_dofs: list[int] = []
        self._leg_dofs: list[int] = []
        self._links: RigidPrim | None = None

    @property
    def physics_dt(self) -> float:
        return self._runner.physics_dt

    @property
    def base_link_path(self) -> str:
        return f"{self._prim_path}/{'base' if self.with_arm else 'body'}"

    @property
    def wrist_link_path(self) -> str:
        return f"{self._prim_path}/arm0_link_wr1"

    def spawn(self) -> None:
        self._runner.spawn()
        if self.with_arm:
            # As shipped, PhysX picks the arm's shoulder as the root link. Poses and velocities would then be the
            # shoulder's, and placing the robot turns its body upside down. Name the body as the root instead.
            stage = omni.usd.get_context().get_stage()
            old, new = stage.GetPrimAtPath(self._prim_path), stage.GetPrimAtPath(self.base_link_path)
            old.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            UsdPhysics.ArticulationRootAPI.Apply(new)
            # The solver settings the policy was trained with are read from the root prim, so they move too.
            new.AddAppliedSchema("PhysxArticulationAPI")
            for attribute in old.GetAttributes():
                if attribute.GetName().startswith("physxArticulation:") and attribute.HasAuthoredValue():
                    new.CreateAttribute(attribute.GetName(), attribute.GetTypeName()).Set(attribute.Get())
            _use_trained_leg_shapes(stage, self._prim_path)
            _add_fingertip_shape(stage, self.wrist_link_path)
            _add_arm_shapes(stage, self._prim_path)
            self._runner = RobotPolicyRunner(
                self._spec, prim_path=self._prim_path, articulation=Articulation(self.base_link_path)
            )
            _scale_leg_gains(self._runner.env_config)

    def _start(self) -> None:
        self._runner.restart_from_default_state(self._command.astype(np.float32))
        root = self._runner.articulation.link_names[0]
        if root != self.base_link_path.rsplit("/", 1)[1]:
            raise RuntimeError(f"the robot's root link is {root}, not its body")
        names = list(self._runner.articulation.dof_names)
        wanted = LEG_JOINTS + ((*ARM_JOINTS, GRIPPER_JOINT) if self.with_arm else ())
        missing = [n for n in wanted if n not in names]
        if missing:
            raise RuntimeError(f"robot at {self._prim_path} lacks joints {missing}; it has {names}")
        self._leg_dofs = [names.index(n) for n in LEG_JOINTS]
        if self.with_arm:
            self._arm_dofs = [names.index(n) for n in (*ARM_JOINTS, GRIPPER_JOINT)]
            robot = self._runner.articulation
            full = np.r_[self._arm_target, GRIPPER_CLOSED].astype(np.float32)[None]
            robot.set_dof_gains(ARM_STIFFNESS, ARM_DAMPING, dof_indices=self._arm_dofs)
            robot.set_dof_positions(full, dof_indices=self._arm_dofs)  # initial placement only
            self._send_arm()
        self._started = True

    def _send_arm(self) -> None:
        full = np.r_[self._arm_target, GRIPPER_CLOSED].astype(np.float32)[None]
        self._runner.articulation.set_dof_position_targets(full, dof_indices=self._arm_dofs)

    def step(self, dt: float) -> None:
        """Call once per physics step."""
        if not self._started:
            self._start()
            return
        if self._planted:
            return
        self._command = ramp(self._command, self._wanted_command, MAX_ACCELERATION, dt)
        self._runner.step(dt, (self._command + (0.0, 0.0, self._sway)).astype(np.float32))

    def plant(self) -> None:
        """Keep all four feet down for arm work, as a real Spot does: the leg motors hold their present angles.

        The walking policy was trained without an arm and steps aside when the arm reaches out. The motors keep
        their normal torque limits. Call it while standing still, and unplant() before walking.
        """
        robot = self._runner.articulation
        held = robot.get_dof_positions(dof_indices=self._leg_dofs)
        self._runner._actuators.disable_auto_step_pre_physics()  # the official runner has no public pause
        robot.set_dof_efforts(np.zeros((1, len(LEG_JOINTS)), dtype=np.float32), dof_indices=self._leg_dofs)
        robot.set_dof_gains(STANCE_STIFFNESS, STANCE_DAMPING, dof_indices=self._leg_dofs)
        robot.set_dof_position_targets(held, dof_indices=self._leg_dofs)
        self._command = np.zeros(3)
        self._wanted_command = np.zeros(3)
        self._planted = True

    def unplant(self) -> None:
        """Give the legs back to the walking policy. Carry the arm in STOW first."""
        self._runner.articulation.set_dof_gains(0.0, 0.0, dof_indices=self._leg_dofs)
        self._runner.initialize()  # restarts the policy from the robot's present state
        self._planted = False

    def set_command(self, vx: float, vy: float, wz: float) -> None:
        """Ask for a body velocity; the robot is ramped towards it. Ignored while planted."""
        if self._planted:
            return  # kept, it would set the robot walking the moment it is unplanted
        self._wanted_command = np.array([vx, vy, wz], dtype=float)

    def set_sway(self, wz: float) -> None:
        """A quick turning rate on top of the command, exempt from the acceleration limit; see spotdemo/sway.py."""
        self._sway = wz

    def command(self) -> np.ndarray:
        """The ramped velocity command the policy is following now."""
        return self._command.copy()

    def set_arm(self, q: np.ndarray) -> None:
        self._arm_target = np.asarray(q, dtype=float).copy()
        if self._started:
            self._send_arm()

    def arm_q(self) -> np.ndarray:
        q = self._runner.articulation.get_dof_positions(dof_indices=self._arm_dofs[:-1])
        return q.numpy()[0].astype(float)

    def leg_speed(self) -> float:
        """Speed of the fastest leg joint, rad/s."""
        speeds = self._runner.articulation.get_dof_velocities(dof_indices=self._leg_dofs)
        return float(np.abs(speeds.numpy()).max())

    def room(self) -> float:
        """How far the centre of mass is from the nearest edge between the feet, in metres.

        A real robot knows this from its joint angles, the masses of its parts and its sense of the vertical.
        """
        if self._links is None:
            names = list(self._runner.articulation.link_names)
            self._links = RigidPrim([f"{self._prim_path}/{name}" for name in names])
            self._shins = [names.index(f"{leg}_lleg") for leg in LEGS]
            self._masses = self._links.get_masses().numpy().ravel()
            self._centres = self._links.get_coms()[0].numpy().reshape(-1, 3)
        places, turns = (x.numpy() for x in self._links.get_world_poses())

        def on(points: np.ndarray) -> np.ndarray:
            w, v = turns[:, :1], turns[:, 1:]
            return places + points + 2 * np.cross(v, np.cross(v, points) + w * points)

        feet = on(np.tile(FOOT_IN_SHIN, (len(places), 1)))[self._shins]
        return room(feet[:, :2], np.average(on(self._centres), axis=0, weights=self._masses)[:2])

    def base_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """World position and wxyz orientation of the base link."""
        pos, quat = self._runner.articulation.get_world_poses()
        return pos.numpy()[0].astype(float), quat.numpy()[0].astype(float)
