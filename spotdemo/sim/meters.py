"""Meters on the walls of the simulated building; their needles turn on request.

They have no collision shapes: 3 cm thick, they do not matter for walking. Import only after SimulationApp has started.
"""

import math
import tempfile
from pathlib import Path

import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from spotdemo.meters import DIAL_M, RIM, Meter, draw_face, needle_angle

SEGMENTS = 64
NEEDLE_RED = (0.6, 0.01, 0.01)


class Dials:
    def __init__(self, meters: dict[str, Meter]) -> None:
        self._stage = omni.usd.get_context().get_stage()
        self._pictures = Path(tempfile.mkdtemp(prefix="spotdemo-dials-"))
        self._meters, self._values, self._needles = meters, {}, {}
        for meter in meters.values():
            self._add(meter)
            self.set(meter.name, meter.usual)

    def _add(self, meter: Meter) -> None:
        path = f"/World/Meters/{meter.name}"
        root = UsdGeom.Xform.Define(self._stage, path)
        # Rows are the dial's axes: x to the right as seen by the reader, y up, z towards the reader.
        nx, ny = math.cos(meter.yaw), math.sin(meter.yaw)
        root.AddTransformOp().Set(Gf.Matrix4d(-ny, nx, 0, 0, 0, 0, 1, 0, nx, ny, 0, 0, *meter.centre, 1))

        radius = DIAL_M / 2
        body = UsdGeom.Cylinder.Define(self._stage, f"{path}/body")
        body.GetAxisAttr().Set("Z")
        body.GetRadiusAttr().Set(radius)
        body.GetHeightAttr().Set(0.028)
        body.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.015))
        body.GetDisplayColorAttr().Set([Gf.Vec3f(0.02, 0.02, 0.02)])

        face = UsdGeom.Mesh.Define(self._stage, f"{path}/face")
        circle = [(math.cos(2 * math.pi * i / SEGMENTS), math.sin(2 * math.pi * i / SEGMENTS)) for i in range(SEGMENTS)]
        face.GetPointsAttr().Set([Gf.Vec3f(x * radius, y * radius, 0) for x, y in circle])
        face.GetFaceVertexCountsAttr().Set([SEGMENTS])
        face.GetFaceVertexIndicesAttr().Set(list(range(SEGMENTS)))
        face.GetNormalsAttr().Set([Gf.Vec3f(0, 0, 1)] * SEGMENTS)
        face.GetSubdivisionSchemeAttr().Set("none")
        st = UsdGeom.PrimvarsAPI(face).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
        st.Set(Vt.Vec2fArray([Gf.Vec2f(0.5 + x * RIM, 0.5 + y * RIM) for x, y in circle]))
        self._paint(face, path, self._picture(meter))

        needle = UsdGeom.Xform.Define(self._stage, f"{path}/needle")
        self._needles[meter.name] = needle.AddRotateZOp()
        white = radius * 0.93
        hand = UsdGeom.Mesh.Define(self._stage, f"{path}/needle/hand")
        half = radius * 0.012 / RIM
        shape = [(white * 0.86, 0), (0, half), (-white * 0.18, 0), (0, -half)]
        hand.GetPointsAttr().Set([Gf.Vec3f(x, y, 0.004) for x, y in shape])
        hand.GetFaceVertexCountsAttr().Set([4])
        hand.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
        hand.GetSubdivisionSchemeAttr().Set("none")
        hand.GetDisplayColorAttr().Set([Gf.Vec3f(*NEEDLE_RED)])
        hub = UsdGeom.Cylinder.Define(self._stage, f"{path}/needle/hub")
        hub.GetAxisAttr().Set("Z")
        hub.GetRadiusAttr().Set(radius * 0.03 / RIM)
        hub.GetHeightAttr().Set(0.006)
        hub.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.003))
        hub.GetDisplayColorAttr().Set([Gf.Vec3f(0.01, 0.01, 0.01)])

    def _picture(self, meter: Meter) -> str:
        file = self._pictures / f"{meter.name}.png"
        draw_face(meter).save(file)
        return str(file)

    def _paint(self, face, path: str, picture: str) -> None:
        material = UsdShade.Material.Define(self._stage, f"{path}/paint")
        shader = UsdShade.Shader.Define(self._stage, f"{path}/paint/surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        reader = UsdShade.Shader.Define(self._stage, f"{path}/paint/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        texture = UsdShade.Shader.Define(self._stage, f"{path}/paint/texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(picture)
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
        material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        UsdShade.MaterialBindingAPI.Apply(face.GetPrim()).Bind(material)

    def set(self, name: str, value: float) -> None:
        self._needles[name].Set(math.degrees(needle_angle(self._meters[name], value)))
        self._values[name] = float(value)

    def values(self) -> dict[str, float]:
        return dict(self._values)
