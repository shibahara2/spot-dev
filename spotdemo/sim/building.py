"""Put boxes with collision shapes on the stage. Import only after SimulationApp has started."""

import omni.usd
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

from spotdemo.building import Box


def add_box(box: Box, z: float = 0.0, root: str = "/World/Building") -> str:
    """z is the height of the floor that the box stands on."""
    stage = omni.usd.get_context().get_stage()
    cube = UsdGeom.Cube.Define(stage, f"{root}/{box.name}")
    cube.GetSizeAttr().Set(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(box.centre[0], box.centre[1], box.centre[2] + z))
    cube.AddScaleOp().Set(Gf.Vec3f(*map(float, box.size)))
    cube.GetDisplayColorAttr().Set([Gf.Vec3f(*box.colour)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return str(cube.GetPath())


def floor_root(number: int) -> str:
    """The parent of everything that belongs to one floor, so that it can be hidden as a whole."""
    return f"/World/Building/Floor{number}"


def build(boxes) -> None:
    for box in boxes:
        add_box(box)
    add_light()


def add_light() -> None:
    light = UsdLux.DomeLight.Define(omni.usd.get_context().get_stage(), "/World/Building/Light")
    light.GetIntensityAttr().Set(600.0)
