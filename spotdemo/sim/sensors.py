"""Lidar and hand camera on Spot, published to ROS 2. Import only after SimulationApp has started."""

import io

import isaacsim.core.experimental.utils.app as app_utils
import numpy as np
import omni.graph.core as og
import omni.replicator.core as rep
import omni.usd
import usdrt.Sdf
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor
from PIL import Image
from pxr import Gf, Sdf, UsdGeom

from spotdemo.camera import CAMERA_IN_WRIST, HAND, PHOTO

LIDAR_POSITION = (-0.25, 0.14, 0.42)  # base link frame, beside and above the carried arm
SENSOR_HZ = 10.0
LIDAR_VARIANT = "OS1_REV6_32ch10hz1024res"  # an Ouster OS1 with 32 beams


def _hand_camera(path: str, lens=HAND) -> None:
    camera = UsdGeom.Camera.Define(omni.usd.get_context().get_stage(), path)
    camera.GetHorizontalApertureAttr().Set(20.955)
    camera.GetVerticalApertureAttr().Set(20.955 * lens.height / lens.width)
    camera.GetFocalLengthAttr().Set(18.0)  # about 60 degrees across
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
    # USD cameras look along -Z with +Y up; the wrist points along +X with +Z up. Rows are the camera's axes.
    pose = Gf.Matrix4d(0, -1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, *CAMERA_IN_WRIST, 1)
    UsdGeom.Xformable(camera).AddTransformOp().Set(pose)
    camera.GetPrim().CreateAttribute("omni:sensor:tickRate", Sdf.ValueTypeNames.Float).Set(SENSOR_HZ)


def attach_sensors(rig, camera: bool = True) -> list:
    """Publish /clock and /points, and with the camera /hand/rgb, /hand/depth and /hand/camera_info.

    Keep the returned objects alive.
    """
    app_utils.enable_extension("isaacsim.ros2.bridge")
    app_utils.update_app(steps=2)

    # tick_rate must equal the scan rate of the chosen configuration.
    lidar = Lidar.create(
        path=f"{rig.base_link_path}/lidar",
        config="OS1",
        variant=LIDAR_VARIANT,
        tick_rate=SENSOR_HZ,
        translations=np.array([LIDAR_POSITION]),
    )
    sensor = LidarSensor(lidar, annotators=[])
    sensor.attach_writer("RtxLidarROS2PublishPointCloud", topicName="points", frameId="lidar")

    keys = og.Controller.Keys
    og.Controller.edit(
        {"graph_path": "/World/ClockGraph", "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("Tick", "omni.graph.action.OnPlaybackTick"),
                ("SimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("Clock", "isaacsim.ros2.bridge.ROS2PublishClock"),
            ],
            keys.CONNECT: [
                ("Tick.outputs:tick", "Clock.inputs:execIn"),
                ("SimTime.outputs:simulationTime", "Clock.inputs:timeStamp"),
            ],
        },
    )
    if not camera:
        return [lidar, sensor]

    camera_path = f"{rig.wrist_link_path}/hand_camera"
    _hand_camera(camera_path)
    images = {"Rgb": ("rgb", "hand/rgb"), "Depth": ("depth", "hand/depth")}
    og.Controller.edit(
        {"graph_path": "/World/SensorGraph", "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("Tick", "omni.graph.action.OnPlaybackTick"),
                ("Render", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("Info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
                *((name, "isaacsim.ros2.bridge.ROS2CameraHelper") for name in images),
            ],
            keys.CONNECT: [
                ("Tick.outputs:tick", "Render.inputs:execIn"),
                *((f"Render.outputs:{o}", f"{n}.inputs:{i}") for n in ("Info", *images)
                  for o, i in (("execOut", "execIn"), ("renderProductPath", "renderProductPath"))),
            ],
            keys.SET_VALUES: [
                ("Render.inputs:cameraPrim", [usdrt.Sdf.Path(camera_path)]),
                ("Render.inputs:width", HAND.width),
                ("Render.inputs:height", HAND.height),
                ("Info.inputs:topicName", "hand/camera_info"),
                *((f"{n}.inputs:frameId", "hand_camera") for n in ("Info", *images)),
                *((f"{n}.inputs:type", kind) for n, (kind, _) in images.items()),
                *((f"{n}.inputs:topicName", topic) for n, (_, topic) in images.items()),
            ],
        },
    )
    return [lidar, sensor]


class PhotoCamera:
    """The hand camera's Full HD pictures. It renders only while one is being taken."""

    FRAMES = 8  # until the picture is sharp

    def __init__(self, rig) -> None:
        path = f"{rig.wrist_link_path}/photo_camera"
        _hand_camera(path, PHOTO)
        self._product = rep.create.render_product(path, (PHOTO.width, PHOTO.height))
        self._rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self._rgb.attach([self._product])
        self._left = 0
        self._render(False)

    def _render(self, on: bool) -> None:
        self._product.hydra_texture.set_updates_enabled(on)

    def take(self) -> None:
        """Begin a picture; one that is being taken begins anew."""
        self._left = self.FRAMES
        self._render(True)

    def step(self) -> bytes | None:
        """Call once after every frame. Returns the picture as a JPEG when it is ready."""
        if not self._left:
            return None
        self._left -= 1
        if self._left:
            return None
        rgb = np.asarray(self._rgb.get_data())[..., :3].astype(np.uint8)
        self._render(False)
        if not rgb.size:
            return None
        out = io.BytesIO()
        Image.fromarray(rgb).save(out, "JPEG", quality=95)
        return out.getvalue()
