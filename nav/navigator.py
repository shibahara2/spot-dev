"""Go to registered points by name, on the map, with Nav2. Runs in the ROS container."""

import itertools
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap, LoadMap
from nav2_simple_commander.robot_navigator import BasicNavigator
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformException, TransformListener

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from nav.watch import GoResult, Watch, after_stop, controller
from spotdemo.building import FLOORS, Pose2D
from spotdemo.pose import to_map, to_matrix, to_quat, to_rpy

STILL_S = 1.0  # standing this long counts as having stopped
START_SIGMA_M, START_SIGMA_RAD = 0.4, 0.25  # how rough the pose given to start() may be
RIDE_SIGMA_M, RIDE_SIGMA_RAD = 0.15, 0.10  # and the one given to use_floor()
ROUND_S = 0.1  # the lidar goes round once in this time
SCAN_S = 3.0  # simulated seconds without a scan
SILENCE_S = 30.0  # real seconds
COME_UP_S = 90.0  # real seconds for Nav2 to start
CATCH_UP_S = 2.0  # real seconds
MAPS = REPO / "maps"
SETTLE_S = 5.0
TF_ERRORS, LATE_TRIES = (102, 202), 3  # of nav2_msgs FollowPath and ComputePathToPose
ANSWER_S = 10.0  # real seconds Nav2 may take to answer; a dead one never does


class Navigator:
    def __init__(self) -> None:
        self.floor, self.origin = 1, self._origin(1)
        self._nav = BasicNavigator("spot_navigator")
        self._nav.set_parameters([Parameter("use_sim_time", value=True)])
        self._fallen, self._spread, self._still_since = False, 0.0, None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._initial = self._nav.create_publisher(PoseWithCovarianceStamped, "initialpose", 1)
        self._selector = self._nav.create_publisher(String, "controller_selector", latched)
        self._client = ActionClient(self._nav, NavigateToPose, "navigate_to_pose")
        self._tf = Buffer()
        self._listener = TransformListener(self._tf, self._nav)
        self._settle = self._nav.create_client(Empty, "request_nomotion_update")
        self._nav.create_subscription(Bool, "robot/fallen", self._on_fallen, latched)
        self._nav.create_subscription(PoseWithCovarianceStamped, "amcl_pose", self._on_estimate, latched)
        self._nav.create_subscription(Odometry, "odom", self._on_odom, 10)
        self._odoms: deque[tuple[float, Pose2D]] = deque(maxlen=100)
        self._scan: tuple[float, np.ndarray] | None = None
        self._nav.create_subscription(LaserScan, "scan", self._on_scan, 1)
        self._steer = self._nav.create_publisher(Twist, "cmd_vel", 1)
        self._load = self._nav.create_client(LoadMap, "map_server/load_map")
        self._clear = [self._nav.create_client(ClearEntireCostmap, f"{which}_costmap/clear_entirely_{which}_costmap")
                       for which in ("global", "local")]  # fmt: skip

    @staticmethod
    def _origin(floor: int) -> Pose2D:
        """Where the map of this floor has its zero, in the building."""
        return Pose2D(**json.loads((MAPS / f"floor{floor}_origin.json").read_text()))

    @property
    def node(self) -> BasicNavigator:
        return self._nav

    def now(self) -> float:
        return self._nav.get_clock().now().nanoseconds / 1e9

    def _on_fallen(self, msg: Bool) -> None:
        self._fallen = msg.data

    def _on_estimate(self, msg: PoseWithCovarianceStamped) -> None:
        self._spread = math.sqrt(max(msg.pose.covariance[0] + msg.pose.covariance[7], 0.0))

    @property
    def fallen(self) -> bool:
        return self._fallen

    def _on_scan(self, msg: LaserScan) -> None:
        self._scan = (Time.from_msg(msg.header.stamp).nanoseconds / 1e9, np.array(msg.ranges, dtype=float))

    def _on_odom(self, msg: Odometry) -> None:
        at, q = msg.pose.pose.position, msg.pose.pose.orientation
        stamp = Time.from_msg(msg.header.stamp).nanoseconds / 1e9
        self._odoms.append((stamp, Pose2D(at.x, at.y, to_rpy((q.w, q.x, q.y, q.z))[2])))
        v = msg.twist.twist
        if v.linear.x or v.linear.y or v.angular.z:
            self._still_since = None
        elif self._still_since is None:
            self._still_since = self.now()

    def _stamped(self, pose: Pose2D) -> PoseStamped:
        goal = PoseStamped()
        goal.header.frame_id, goal.header.stamp = "map", self._nav.get_clock().now().to_msg()
        goal.pose.position.x, goal.pose.position.y = pose.x, pose.y
        q = goal.pose.orientation
        q.x, q.y, q.z, q.w = to_quat(0, 0, pose.yaw)
        return goal

    def start(self, believed: Pose2D) -> None:
        """Tell the localization roughly where the robot is (building coordinates), and wait for Nav2."""
        while self.now() == 0:
            rclpy.spin_once(self._nav, timeout_sec=0.1)
        pose = self._stamped(to_map(believed, self.origin))
        end = time.monotonic() + COME_UP_S
        self._wait_until_active("amcl", end)
        while not self._nav.initial_pose_received:
            if time.monotonic() > end:
                raise RuntimeError("amcl takes no initial pose")
            self._nav.setInitialPose(pose)
            rclpy.spin_once(self._nav, timeout_sec=1.0)
        self._wait_until_active("bt_navigator", end)
        # That pose came without an uncertainty, as if it were exact. Say how rough it is, and let the localization
        # settle on the lidar while the robot still stands; otherwise it would believe an error until it has walked.
        self._settle_at(pose, START_SIGMA_M, START_SIGMA_RAD)

    def _wait_until_active(self, name: str, end: float) -> None:
        """Nav2's waitUntilNav2Active() asks once and waits for ever; an answer can get lost while programs find each other."""
        client = self._nav.create_client(GetState, f"{name}/get_state")
        while time.monotonic() < end:
            if client.wait_for_service(timeout_sec=1.0):
                answer = self._answer(client.call_async(GetState.Request()))
                if answer is not None and answer.current_state.label == "active":
                    return
                time.sleep(0.5)
        raise RuntimeError(f"{name} did not become active")

    def _settle_at(self, pose: PoseStamped, sigma_m: float, sigma_rad: float) -> None:
        rough = PoseWithCovarianceStamped(header=pose.header)
        rough.pose.pose = pose.pose
        for i, sigma in ((0, sigma_m), (7, sigma_m), (35, sigma_rad)):
            rough.pose.covariance[i] = sigma**2
        self._initial.publish(rough)
        self._look_around(SETTLE_S)

    def use_floor(self, floor: int, believed: Pose2D) -> str | None:
        """Change to the map of another floor, on which the robot stands about here (building coordinates)."""
        request = LoadMap.Request(map_url=str(MAPS / f"floor{floor}.yaml"))
        if not self._load.wait_for_service(timeout_sec=ANSWER_S):
            return "navigation_down"
        loaded = self._answer(self._load.call_async(request))
        if loaded is None or loaded.result != LoadMap.Response.RESULT_SUCCESS:
            return "navigation_down"
        self.floor, self.origin = floor, self._origin(floor)
        self._settle_at(self._stamped(to_map(believed, self.origin)), RIDE_SIGMA_M, RIDE_SIGMA_RAD)
        for clear in self._clear:  # what they remember is from the other floor and from the car
            if not clear.wait_for_service(timeout_sec=ANSWER_S) or self._answer(clear.call_async(ClearEntireCostmap.Request())) is None:
                return "navigation_down"
        self._look_around(1.0)
        return None

    def pose(self) -> Pose2D | None:
        """Where the robot believes to be, in the building."""
        body = self.body_in_building()
        return None if body is None else Pose2D(float(body[0, 3]), float(body[1, 3]), math.atan2(body[1, 0], body[0, 0]))

    def catch_up(self) -> None:
        """Bring the clock to the present after a time in which nobody listened: it moves only with the messages."""
        before, wall = self.now(), time.monotonic()
        while self.now() == before and time.monotonic() - wall < CATCH_UP_S:
            rclpy.spin_once(self._nav, timeout_sec=0.05)

    def scan(self) -> tuple[np.ndarray, Pose2D, Pose2D] | None:
        """The next flat scan, and the odometry of its end and of its beginning; None when the lidar is silent."""
        self._scan, waited, wall = None, 0.0, time.monotonic()
        while self._scan is None or not self._odoms:
            if waited > SCAN_S or time.monotonic() - wall > SILENCE_S:
                return None
            before = self.now()
            rclpy.spin_once(self._nav, timeout_sec=0.05)
            waited += min(self.now() - before, 0.5)  # a leap is time in which nobody listened, such as during a push
        t, ranges = self._scan
        end, begin = (min(self._odoms, key=lambda o: abs(o[0] - moment))[1] for moment in (t, t - ROUND_S))
        return ranges, end, begin

    def odometry(self) -> Pose2D:
        """Where the robot is by the latest odometry, for use after scan()."""
        return self._odoms[-1][1]

    def drive(self, vx: float, vy: float, wz: float) -> None:
        """Steer directly. The simulator stops the robot 0.4 s after the last command; Nav2 must have no goal."""
        command = Twist()
        command.linear.x, command.linear.y, command.angular.z = map(float, (vx, vy, wz))
        self._steer.publish(command)

    def _look_around(self, seconds: float) -> None:
        """Let the localization use the lidar although the robot does not move."""
        end = self.now() + seconds
        while self.now() < end:
            self._settle.call_async(Empty.Request())
            next_scan = self.now() + 0.2
            while self.now() < next_scan:
                rclpy.spin_once(self._nav, timeout_sec=0.05)

    def _distance_to(self, goal: Pose2D) -> float:
        """By the robot's own estimate."""
        try:
            at = self._tf.lookup_transform("map", "base_footprint", Time()).transform.translation
        except TransformException:
            return math.inf
        return math.hypot(at.x - goal.x, at.y - goal.y)

    def _hear_transforms(self) -> None:
        """Those of the time in which nobody listened come first."""
        self.catch_up()
        end = self.now() + 0.5
        while self.now() < end:
            rclpy.spin_once(self._nav, timeout_sec=0.05)

    def _choose_controller(self, goal: Pose2D) -> str:
        """For a new way. After a push at a button the place is unknown or old at first, and would look far away."""
        before = self._distance_to(goal)
        for _ in range(4):
            self._hear_transforms()
            distance = self._distance_to(goal)
            if math.isfinite(distance):
                break
        steering = controller(distance)
        print(f"navigator: {steering}, {distance:.2f} m to go ({before:.2f} m before listening)", flush=True)
        self._selector.publish(String(data=steering))
        return steering

    def body_in_building(self) -> np.ndarray | None:
        """4x4 pose of the body by the robot's own estimate, in building coordinates."""
        self._hear_transforms()
        try:
            found = self._tf.lookup_transform("map", "base_link", Time()).transform
        except TransformException:
            return None
        at, q = found.translation, found.rotation
        origin = to_matrix((self.origin.x, self.origin.y, 0.0), to_quat(0, 0, self.origin.yaw))
        return origin @ to_matrix((at.x, at.y, at.z), (q.x, q.y, q.z, q.w))

    def wait_until_still(self, patience_s: float = 10.0) -> bool:
        self._still_since, end = None, self.now() + patience_s
        while self.now() < end and not self._fallen:
            if self._still_since is not None and self.now() - self._still_since >= STILL_S:
                return True
            rclpy.spin_once(self._nav, timeout_sec=0.1)
        return False

    def go_to(self, point: str, timeout_s: float = 180.0) -> GoResult:
        """Walk to a registered point on this floor. ok means that the robot stands there, on its feet."""
        self.catch_up()
        start = self.now()
        points = FLOORS[self.floor].points
        if point not in points:
            return GoResult(False, "unknown_point", 0.0)
        goal, watch = to_map(points[point], self.origin), Watch(start, timeout_s)
        for attempt in itertools.count(1):
            reason = self._walk_to(goal, watch)
            still = self.wait_until_still()
            if reason is None:
                self._look_around(1.0)
                reason = "fell" if self._fallen else None if still else "still_moving"  # it may fall while stopping
            if reason is None:
                verdict = after_stop(self._distance_to(goal), attempt)
                if verdict == "again":
                    continue
                reason = None if verdict == "arrived" else verdict
            return GoResult(reason is None, reason, self.now() - start)

    def _walk_to(self, goal: Pose2D, watch: Watch) -> str | None:
        """Walk with Nav2; returns the reason if it fails. It gives up when a transform is a moment late: ask again then."""
        tries, nearest = LATE_TRIES, self._distance_to(goal)
        while tries:
            reason = self._try_to_walk(goal, watch)
            if reason != "transform_late":
                return reason
            self._look_around(0.5)
            away = self._distance_to(goal)
            tries = LATE_TRIES if away < nearest - 0.5 else tries - 1  # in a row, without getting nearer
            nearest = min(nearest, away)
        return "unreachable"

    def _try_to_walk(self, goal: Pose2D, watch: Watch) -> str | None:
        """One try with Nav2.

        BasicNavigator.goToPose and cancelTask would wait for ever for a Nav2 that has died.
        """
        if not self._client.wait_for_server(timeout_sec=ANSWER_S):
            return "navigation_down"
        steering = self._choose_controller(goal)
        handle = self._answer(self._client.send_goal_async(NavigateToPose.Goal(pose=self._stamped(goal))))
        if handle is None:
            return "navigation_down"
        if not handle.accepted:
            return "unreachable"
        outcome = handle.get_result_async()
        while not outcome.done():
            rclpy.spin_until_future_complete(self._nav, outcome, timeout_sec=0.1)
            if controller(self._distance_to(goal), steering) != steering:
                steering = "Approach"
                self._selector.publish(String(data=steering))
            reason = watch.problem(self.now(), self._fallen, self._spread)
            if reason is None and not outcome.done() and not self._client.server_is_ready():
                reason = "navigation_down"
            if reason:
                self._answer(handle.cancel_goal_async())
                return reason
        if outcome.result().status == GoalStatus.STATUS_SUCCEEDED:
            return None
        if self._fallen:
            return "fell"
        return "transform_late" if outcome.result().result.error_code in TF_ERRORS else "unreachable"

    def _answer(self, future):
        rclpy.spin_until_future_complete(self._nav, future, timeout_sec=ANSWER_S)
        return future.result() if future.done() else None
