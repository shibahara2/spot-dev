"""The elevator on the stage: a car that carries what stands in it, sliding doors, sprung buttons with lamps.

Import only after SimulationApp has started, and create it before the simulation plays.
"""

import tempfile
from pathlib import Path

import omni.usd
from isaacsim.sensors.experimental.physics import Contact, ContactSensor
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

from spotdemo.building import FLOOR_HEIGHT_M, FLOORS, Box, Pose2D
from spotdemo.elevator import CAR_WALLS, CAR_X, CAR_Y, Elevator, door_box, ground_under, in_doorway
from spotdemo.panel import BUTTON_RADIUS_M, PANELS, SIZE_M, Panel, draw_panel
from spotdemo.sim.building import add_box, build, floor_root
from spotdemo.sim.paint import paint

CAR = "/World/Car"
SILL_M = 0.005  # the car's floor is so much higher, so that the ground below never carries the robot
CAR_KG, CAR_STIFFNESS, CAR_DAMPING = 800.0, 4e6, 2e5
TRAVEL_M, LIT_M, RELEASED_M = 0.010, 0.005, 0.002
THICKNESS_M, PROUD_M = 0.03, 0.02  # of a button, and how much of that sticks out of its panel
SPRING, SPRING_DAMPING = 600.0, 5.0  # 5 mm need 3 N, so the 5 N of a touch light it
DARK, LAMP = (0.85, 0.85, 0.85), (0.05, 1.0, 0.15)
GREY = (0.55, 0.57, 0.60)


def _stage():
    return omni.usd.get_context().get_stage()


class _Button:
    """A cylinder on a sprung slide along x. Its place is given in the frame of what carries it."""

    def __init__(self, path: str, place, carrier: str | None, start_z: float, wall: str | None) -> None:
        stage = _stage()
        self._path, self._rest_x = path, place[0]
        self._shape = shape = UsdGeom.Cylinder.Define(stage, path)
        shape.GetAxisAttr().Set("X")
        shape.GetRadiusAttr().Set(BUTTON_RADIUS_M)
        shape.GetHeightAttr().Set(THICKNESS_M)
        shape.AddTranslateOp().Set(Gf.Vec3d(place[0], place[1], place[2] + start_z))
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).GetMassAttr().Set(0.05)
        if wall:  # it is set into the wall
            UsdPhysics.FilteredPairsAPI.Apply(prim).GetFilteredPairsRel().SetTargets([Sdf.Path(wall)])
        slide = UsdPhysics.PrismaticJoint.Define(stage, f"{path}_slide")
        if carrier:
            slide.GetBody0Rel().SetTargets([Sdf.Path(carrier)])
        slide.GetBody1Rel().SetTargets([Sdf.Path(path)])
        slide.GetLocalPos0Attr().Set(Gf.Vec3f(place[0], place[1], place[2] + (0.0 if carrier else start_z)))
        slide.GetAxisAttr().Set("X")
        slide.GetLowerLimitAttr().Set(0.0)
        slide.GetUpperLimitAttr().Set(TRAVEL_M)
        spring = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
        spring.GetStiffnessAttr().Set(SPRING)
        spring.GetDampingAttr().Set(SPRING_DAMPING)
        spring.GetTargetPositionAttr().Set(0.0)
        self._down = False
        self._lit: bool | None = None
        self.light(False)

    def light(self, on: bool) -> None:
        if on != self._lit:
            self._lit = on
            self._shape.GetDisplayColorAttr().Set([Gf.Vec3f(*(LAMP if on else DARK))])

    def pushed(self) -> bool:
        """True once for every push."""
        depth = omni.usd.get_world_transform_matrix(self._shape.GetPrim()).ExtractTranslation()[0] - self._rest_x
        was, self._down = self._down, depth >= (RELEASED_M if self._down else LIT_M)
        return self._down and not was


def _add_panel(path: str, panel: Panel, z: float, pictures: Path) -> None:
    """The printed face, a millimetre in front of its wall, looking west."""
    picture = pictures / f"{panel.name}.png"
    draw_panel(panel).save(picture)
    x, y, middle = panel.centre
    w, h = SIZE_M[0] / 2, SIZE_M[1] / 2
    face = UsdGeom.Mesh.Define(_stage(), path)
    # The reader looks east, so their right is south. Counterclockwise as seen by the reader.
    corners = [(y + w, middle - h), (y - w, middle - h), (y - w, middle + h), (y + w, middle + h)]
    face.GetPointsAttr().Set([Gf.Vec3f(x - 0.001, cy, cz + z) for cy, cz in corners])
    face.GetFaceVertexCountsAttr().Set([4])
    face.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    face.GetNormalsAttr().Set([Gf.Vec3f(-1, 0, 0)] * 4)
    face.GetSubdivisionSchemeAttr().Set("none")
    st = UsdGeom.PrimvarsAPI(face).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
    paint(_stage(), face, path, str(picture))


def build_floors() -> None:
    """Both floors one above the other, with everything but the elevator's moving parts."""
    for floor in FLOORS.values():
        root = floor_root(floor.number)
        UsdGeom.Xform.Define(_stage(), root)
        for box in floor.boxes:
            if box.name != "elevator_door":
                add_box(box, floor.z, root)
    slab = Box("slab", (8.015, 5.0, -0.05), (16.43, 10.4, 0.1), GREY)  # it ends 2 cm before the car
    add_box(slab, FLOORS[2].z, floor_root(2))
    between = Box("above_the_door", (16.1, 5.0, (2.5 + FLOOR_HEIGHT_M) / 2), (0.2, 10.4, FLOOR_HEIGHT_M - 2.5 - 0.1), GREY)
    add_box(between, 0.0, "/World/Building/Shaft")
    build([])  # the light


class SimElevator:
    """Moves the stage as the logic says, and tells the logic what was pushed. Dead buttons do nothing."""

    def __init__(self, logic: Elevator, dead: set[str] = frozenset(), box_in_car: bool = False) -> None:
        self.logic, self._dead = logic, set(dead)
        self.pressed: list[tuple[float, str]] = []
        self._pictures = Path(tempfile.mkdtemp(prefix="spotdemo-panels-"))
        self._add_car(box_in_car)
        self._doors = {}
        for floor in FLOORS.values():
            path = add_box(door_box(0.0), floor.z, "/World/Building/Shaft/Doors" + str(floor.number))
            prim = _stage().GetPrimAtPath(path)
            UsdPhysics.RigidBodyAPI.Apply(prim).GetKinematicEnabledAttr().Set(True)
            self._doors[floor.number] = UsdGeom.Xformable(prim).GetOrderedXformOps()[0]
        self._buttons = {}
        for name, panel in PANELS.items():
            hall = int(name[-1]) if name.startswith("hall") else None
            z = FLOORS[hall].z if hall else 0.0
            carrier, start_z = (None, z) if hall else (CAR, logic.z)
            root = floor_root(hall) if hall else CAR
            _add_panel(f"{root}/panel", panel, z, self._pictures)
            for button, (right, up) in panel.buttons.items():
                x, y, middle = panel.centre
                place = (x - PROUD_M + THICKNESS_M / 2, y - right, middle + up)
                wall = f"{root}/wall_east_north" if hall else None
                self._buttons[button] = _Button(f"/World/Buttons/{button}", place, carrier, start_z, wall)
        self.show(None)

    def _add_car(self, with_box: bool) -> None:
        stage = _stage()
        car = UsdGeom.Xform.Define(stage, CAR)
        car.AddTranslateOp().Set(Gf.Vec3d(0, 0, self.logic.z))
        middle = (sum(CAR_X) / 2, sum(CAR_Y) / 2)
        floor = Box("floor", (*middle, SILL_M - 0.05), (CAR_X[1] - CAR_X[0], CAR_Y[1] - CAR_Y[0], 0.1), GREY)
        things = [Box("box", (17.4, 5.0, 0.25), (0.5, 0.5, 0.5), (0.75, 0.55, 0.3))] if with_box else []
        for box in (floor, *CAR_WALLS, *things):
            add_box(box, 0.0, CAR)
        prim = car.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).GetMassAttr().Set(CAR_KG)
        # At floor 1 its bottom is in the ground, which would push it up.
        ground = [p.GetPath() for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Environment"))
                  if p.HasAPI(UsdPhysics.CollisionAPI)]  # fmt: skip
        if not ground:
            raise RuntimeError("no ground found below /World/Environment")
        UsdPhysics.FilteredPairsAPI.Apply(prim).GetFilteredPairsRel().SetTargets(ground)
        slide = UsdPhysics.PrismaticJoint.Define(stage, "/World/CarSlide")
        slide.GetBody1Rel().SetTargets([Sdf.Path(CAR)])
        # In the middle of the car. At the building's origin, 17 m away, its weight would bend the joint by centimetres.
        for anchor in (slide.GetLocalPos0Attr(), slide.GetLocalPos1Attr()):
            anchor.Set(Gf.Vec3f(*middle, 0.0))
        slide.GetAxisAttr().Set("Z")
        slide.GetLowerLimitAttr().Set(-0.01)
        slide.GetUpperLimitAttr().Set(FLOOR_HEIGHT_M + 0.01)
        self._motor = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
        self._motor.GetStiffnessAttr().Set(CAR_STIFFNESS)
        self._motor.GetDampingAttr().Set(CAR_DAMPING)
        self._motor.GetTargetPositionAttr().Set(self.logic.z)
        self._motor.GetTargetVelocityAttr().Set(0.0)

    def show(self, floor: int | None) -> None:
        """Draw only this floor, or both. What is hidden still carries and stops things."""
        for number in FLOORS:
            attribute = UsdGeom.Imageable(_stage().GetPrimAtPath(floor_root(number))).GetVisibilityAttr()
            wanted = "inherited" if floor in (None, number) else "invisible"
            if attribute.Get() != wanted:
                attribute.Set(wanted)

    def under(self, robot: Pose2D, robot_z: float) -> tuple[float, int]:
        return ground_under(robot, robot_z, self.logic.z)

    def step(self, dt: float, now: float, robot: Pose2D, robot_z: float) -> None:
        """Call once per frame."""
        for name, button in self._buttons.items():
            if button.pushed():
                self.pressed.append((now, name))
                if name not in self._dead:
                    self.logic.press(name)
        ground, floor = self.under(robot, robot_z)
        level = abs(ground - self.logic.z) < 0.01
        self.logic.step(dt, level and in_doorway(robot))
        self._motor.GetTargetPositionAttr().Set(self.logic.z)
        self._motor.GetTargetVelocityAttr().Set(self.logic.vz)
        for number, slide in self._doors.items():
            centre = door_box(self.logic.opening[number]).centre
            place = Gf.Vec3d(centre[0], centre[1], centre[2] + FLOORS[number].z)
            if slide.Get() != place:
                slide.Set(place)
        for name, button in self._buttons.items():
            button.light(name in self.logic.lit)
        self.show(floor or None)


class HandForce:
    """What pushes against the hand: stands in for the force estimate of a real Spot's arm."""

    def __init__(self, wrist_path: str) -> None:
        self._sensor = ContactSensor(
            Contact.create(f"{wrist_path}/force", min_threshold=0, max_threshold=1e6, radius=-1.0)
        )

    def read(self) -> float:
        reading = self._sensor.get_sensor_reading()  # get_data() would repeat stale values
        return float(reading.value) if reading.is_valid else 0.0
