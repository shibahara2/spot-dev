"""An outside camera that takes pictures. Import only after SimulationApp has started."""

import io
from pathlib import Path

import isaacsim.core.experimental.utils.app as app_utils
import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image
from pxr import Gf, UsdGeom


class Observer:
    def __init__(self, path: str = "/World/Observer", size: tuple[int, int] = (960, 540)) -> None:
        stage = omni.usd.get_context().get_stage()
        self._camera = UsdGeom.Camera.Define(stage, path)
        self._camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 1000.0))
        self._camera.GetFocalLengthAttr().Set(18.0)
        self._pose = UsdGeom.Xformable(self._camera).AddTransformOp()
        self._rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self._rgb.attach([rep.create.render_product(path, size)])
        app_utils.update_app(steps=5)  # without this, a picture taken after play() is always empty

    def look(self, eye, target) -> None:
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)), Gf.Vec3d(0, 0, 1))
        self._pose.Set(view.GetInverse())

    def _latest(self) -> np.ndarray | None:
        data = np.asarray(self._rgb.get_data())
        return data[..., :3].astype(np.uint8) if data.size else None

    def jpeg(self, quality: int = 80) -> bytes | None:
        """The latest rendered frame; None when there is none yet."""
        rgb, out = self._latest(), io.BytesIO()
        if rgb is None:
            return None
        Image.fromarray(rgb).save(out, "JPEG", quality=quality)
        return out.getvalue()

    def save(self, path) -> float:
        """Save the latest rendered frame and return its mean brightness (0-255); 0 when there is no frame."""
        rgb = self._latest()
        if rgb is None:
            return 0.0
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(path)
        return float(rgb.mean())
