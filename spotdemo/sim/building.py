"""Put boxes with collision shapes on the stage. Import only after SimulationApp has started."""

import omni.usd
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

from spotdemo.building import Box


def add_box(box: Box) -> None:
    stage = omni.usd.get_context().get_stage()
    cube = UsdGeom.Cube.Define(stage, f"/World/Building/{box.name}")
    cube.GetSizeAttr().Set(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, box.centre)))
    cube.AddScaleOp().Set(Gf.Vec3f(*map(float, box.size)))
    cube.GetDisplayColorAttr().Set([Gf.Vec3f(*box.colour)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def build(boxes) -> None:
    for box in boxes:
        add_box(box)
    light = UsdLux.DomeLight.Define(omni.usd.get_context().get_stage(), "/World/Building/Light")
    light.GetIntensityAttr().Set(600.0)
