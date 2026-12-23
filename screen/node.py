"""Listens to ROS and to the mission's diary, and serves the screen. Runs in the ROS container.

It only listens: nothing the robot does depends on it. The place it shows is the robot's own estimate.
"""

import argparse
import io
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from nav_msgs.msg import Path as PathMsg
from PIL import Image as Picture
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mission.tools import POINT_LABELS
from screen.server import Board, map_picture, serve
from spotdemo.building import FLOORS, SERVICE_POINTS, Pose2D
from spotdemo.pose import to_map, to_rpy
from spotdemo.thermal import thermal_png

LOOKING, HEAT = {"read_meter", "capture", "press_button"}, "check_thermal"  # tools that use the hand camera
PRESSING = {"call", "choose"}  # steps of a ride that do, too
HAND_EVERY_S = 0.2
PHOTO_S = 3.0  # so long a photo stays before the moving picture comes back
SPEED_OVER_S = 10.0
MAPPING = {
    "mapping": True,
    "instruction": "建物を歩いて地図を作る",
    "doing": "LiDARで地図を作る（SLAM）。操縦は人の代わりのプログラム",
    "where": "ロボット側",
}


def _seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec / 1e9


def points_on(floor: int) -> list[dict]:
    """The registered points in the coordinates of that floor's map."""
    origin = Pose2D(**json.loads((REPO / f"maps/floor{floor}_origin.json").read_text()))
    places = {n: to_map(p, origin) for n, p in FLOORS[floor].points.items() if n not in SERVICE_POINTS}
    return [{"x": p.x, "y": p.y, "label": POINT_LABELS[n]} for n, p in places.items()]


class Screen(Node):
    def __init__(self, board: Board, mapping: bool) -> None:
        super().__init__("demo_screen", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self._board, self._mapping = board, mapping
        self._tf = Buffer()
        self._listener = TransformListener(self._tf, self)
        self._floor: int | None = None
        self._watched, self._hand_seen, self._photo_until = None, 0.0, 0.0
        self._clocks: deque[tuple[float, float]] = deque()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, "map", self._on_map, latched)
        self.create_subscription(LaserScan, "scan", self._on_scan, 1)
        self.create_subscription(PathMsg, "plan", self._on_path, 1)
        self.create_subscription(CompressedImage, "demo/view", self._on_view, 1)
        self.create_subscription(CompressedImage, "hand/photo", self._on_photo, 1)
        self.create_subscription(Image, "hand/thermal", self._on_thermal, 1)
        if mapping:
            board.update(**MAPPING)

    def _place(self, frame: str) -> Pose2D | None:
        """Where a frame is on the map, by the latest estimate."""
        try:
            found = self._tf.lookup_transform("map", frame, Time()).transform
        except TransformException:
            return None
        q = found.rotation
        return Pose2D(found.translation.x, found.translation.y, float(to_rpy((q.w, q.x, q.y, q.z))[2]))

    def _on_map(self, msg: OccupancyGrid) -> None:
        cells = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        corner = msg.info.origin.position
        picture, corner, size = map_picture(cells, msg.info.resolution, (corner.x, corner.y))
        self._board.put_image("map", picture)
        self._board.update(map={"corner": corner, "size": size})

    def _on_scan(self, msg: LaserScan) -> None:
        at = self._place(msg.header.frame_id)
        if at is None:
            return
        far = np.array(msg.ranges, dtype=float)[::2]
        angle = at.yaw + msg.angle_min + 2 * msg.angle_increment * np.arange(len(far))
        good = np.isfinite(far) & (far > msg.range_min) & (far < msg.range_max)
        points = np.c_[at.x + far * np.cos(angle), at.y + far * np.sin(angle)][good]
        self._board.update(scan=points.round(2).tolist())

    def _on_path(self, msg: PathMsg) -> None:
        self._board.update(path=[[round(p.pose.position.x, 2), round(p.pose.position.y, 2)] for p in msg.poses[::4] + msg.poses[-1:]])

    def _on_view(self, msg: CompressedImage) -> None:
        self._board.put_image("view", bytes(msg.data))
        self._tell(_seconds(msg.header.stamp))
        self._board.record()

    def _tell(self, t: float) -> None:
        """Bring the state up to this moment of the simulation."""
        self._board.refresh()
        if self._clocks and t < self._clocks[-1][1]:  # the simulator was started again
            self._clocks.clear()
            self._hand_seen = self._photo_until = 0.0
        self._clocks.append((time.monotonic(), t))
        while self._clocks[-1][0] - self._clocks[0][0] > SPEED_OVER_S:
            self._clocks.popleft()
        (wall, first), (now, _) = self._clocks[0], self._clocks[-1]
        at, state = self._place("base_footprint"), self._board.state()
        self._board.update(t=t, speed=(t - first) / (now - wall) if now - wall > 2 else None,
                           pose=at and [round(at.x, 3), round(at.y, 3), round(at.yaw, 3)])  # fmt: skip
        if state["floor"] != self._floor and not self._mapping:
            self._floor = state["floor"]
            self._board.update(points=points_on(self._floor) if self._floor else [])
        if state["running"] not in ("go_to", "return_home") and state["step"] not in ("call", "board"):
            self._board.update(path=[])  # it is walking no path now
        self._watch_hand(state)

    def _watch_hand(self, state: dict) -> None:
        """Take the hand camera's pictures only while they are of interest: they are many and large."""
        wanted = state["running"] in LOOKING or state["step"] in PRESSING
        if wanted and self._watched is None:
            self._watched = self.create_subscription(Image, "hand/rgb", self._on_hand, 1)
        elif not wanted and self._watched is not None:
            self.destroy_subscription(self._watched)
            self._watched, self._photo_until = None, 0.0
        if not wanted and state["running"] != HEAT:
            self._board.drop_image("hand")

    def _on_hand(self, msg: Image) -> None:
        t = _seconds(msg.header.stamp)
        if t < max(self._hand_seen + HAND_EVERY_S, self._photo_until):
            return
        self._hand_seen = t
        channels = msg.step // msg.width
        rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, channels)[..., :3]
        out = io.BytesIO()
        Picture.fromarray(rgb[..., ::-1] if msg.encoding.startswith("bgr") else rgb).save(out, "JPEG", quality=80)
        self._board.update(hand_label="手先カメラ")
        self._board.put_image("hand", out.getvalue())

    def _on_photo(self, msg: CompressedImage) -> None:
        self._photo_until = _seconds(msg.header.stamp) + PHOTO_S
        self._board.update(hand_label="手先カメラの写真（フルHD）")
        self._board.put_image("hand", bytes(msg.data))

    def _on_thermal(self, msg: Image) -> None:
        if self._board.state()["running"] == HEAT:
            heat = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
            self._board.update(hand_label="擬似熱画像（シミュレーション）")
            self._board.put_image("hand", thermal_png(heat, float(heat.max())))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--record", action="store_true", help="keep everything shown in results/<name>_screen/")
    parser.add_argument("--mapping", action="store_true", help="a map is being made; there is no mission")
    args = parser.parse_args()
    board = Board(REPO / "results", args.name, args.record)
    server = serve(board, args.port)
    print(f"screen: http://127.0.0.1:{args.port}", flush=True)
    rclpy.init()
    node = Screen(board, args.mapping)
    seen = -math.inf
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() - seen > 0.5:  # the end of a mission shows even when the simulator has stopped
                seen = time.monotonic()
                board.refresh()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    server.shutdown()
    board.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
