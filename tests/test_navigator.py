"""go_to itself, with the ROS libraries replaced: they exist only in the container."""

import math
import sys
import types
from unittest.mock import MagicMock

import pytest

ROS = """lifecycle_msgs lifecycle_msgs.srv rclpy rclpy.action rclpy.parameter rclpy.qos rclpy.time geometry_msgs geometry_msgs.msg
nav2_msgs nav2_msgs.action nav2_msgs.srv nav2_simple_commander nav2_simple_commander.robot_navigator nav_msgs nav_msgs.msg std_msgs
std_msgs.msg std_srvs std_srvs.srv sensor_msgs sensor_msgs.msg action_msgs action_msgs.msg tf2_ros""".split()


@pytest.fixture
def robot(monkeypatch):
    for name in ROS:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setitem(sys.modules, "tf2_ros", types.SimpleNamespace(
        Buffer=MagicMock, TransformListener=lambda *_: MagicMock(), TransformException=RuntimeError))  # fmt: skip
    monkeypatch.delitem(sys.modules, "nav.navigator", raising=False)
    from nav.navigator import Navigator

    class Robot(Navigator):
        clock = 0.0

        def now(self):
            self.clock += 0.05
            return self.clock

        def _distance_to(self, goal):
            return 0.02

        def _look_around(self, seconds):
            pass

    yield Robot()
    sys.modules.pop("nav.navigator", None)


def test_falling_while_stopping_is_not_an_arrival(robot):
    robot._walk_to = lambda goal, watch: None
    robot.wait_until_still = lambda: setattr(robot, "_fallen", True) or True
    result = robot.go_to("home")
    assert (result.ok, result.reason) == (False, "fell")


def test_a_robot_that_never_stands_still_has_not_arrived(robot):
    robot._walk_to = lambda goal, watch: None  # and no odometry ever says that it stands
    result = robot.go_to("home")
    assert (result.ok, result.reason) == (False, "still_moving")


def test_standing_at_the_goal_is_an_arrival(robot):
    robot._walk_to = lambda goal, watch: None
    robot.wait_until_still = lambda: True
    assert robot.go_to("home").ok


def test_a_short_way_is_known_as_short_although_nobody_listened_before(robot):
    distances = iter([math.inf, math.inf, 1.1])
    robot._distance_to = lambda goal: next(distances)
    assert robot._choose_controller(None) == "Approach"
    assert robot._selector.publish.call_count == 1


def test_navigation_that_is_gone_is_reported_not_waited_for(robot):
    robot._client.wait_for_server.return_value = False
    robot.wait_until_still = lambda: True
    assert robot.go_to("home").reason == "navigation_down"


def test_navigation_that_never_answers_is_reported(robot):
    robot._client.wait_for_server.return_value = True
    robot._client.send_goal_async.return_value.done.return_value = False
    robot.wait_until_still = lambda: True
    assert robot.go_to("home").reason == "navigation_down"


def test_navigation_that_dies_on_the_way_is_reported(robot):
    robot._client.wait_for_server.return_value = True
    robot._client.server_is_ready.side_effect = [True, True, False]
    handle = robot._client.send_goal_async.return_value.result.return_value
    handle.get_result_async.return_value.done.return_value = False
    handle.cancel_goal_async.return_value.done.return_value = False
    robot.wait_until_still = lambda: True
    assert robot.go_to("home").reason == "navigation_down"


@pytest.fixture
def listening(robot):
    """The clock is only as new as the last message that was taken in; each spin takes one."""
    import nav.navigator as module

    inbox = []
    type(robot).now = lambda self: self.clock

    def spin(node, timeout_sec):
        if inbox:
            inbox.pop(0)()

    module.rclpy.spin_once = spin
    robot.inbox = inbox
    robot.tick = lambda t: inbox.append(lambda: setattr(robot, "clock", t))
    robot._odoms.append((66.0, "there"))
    return robot


def test_time_in_which_nobody_listened_is_not_silence_of_the_lidar(listening):
    listening.clock = 50.0
    listening.tick(66.0)  # the arm pressed a button for 16 s
    listening.tick(66.1)
    listening.inbox.append(lambda: setattr(listening, "_scan", (66.1, "ranges")))
    assert listening.scan() == ("ranges", "there", "there")


def test_a_silent_lidar_is_noticed(listening):
    listening.clock = 50.0
    for i in range(100):
        listening.tick(50.0 + 0.05 * i)
    assert listening.scan() is None and listening.clock < 54


def test_catching_up_brings_the_clock_to_the_present(listening):
    listening.clock = 50.0
    listening.inbox.append(lambda: None)
    listening.tick(66.0)
    listening.catch_up()
    assert listening.now() == 66.0


@pytest.mark.parametrize("codes, ok, reason", [([102, 0], True, None), ([202, 102, 0], True, None),
                                               ([102] * 9, False, "unreachable"), ([106, 0], False, "unreachable")])  # fmt: skip
def test_only_a_late_transform_is_tried_again(robot, codes, ok, reason):
    """Seen in Isaac Sim with three simulators at once: the goal was aborted although the way was free."""
    left = list(codes)
    robot._client.wait_for_server.return_value = True

    def outcome():
        code = left.pop(0)
        return types.SimpleNamespace(status="done" if code == 0 else "aborted", result=types.SimpleNamespace(error_code=code))

    import nav.navigator as module

    module.GoalStatus.STATUS_SUCCEEDED = "done"
    handle = robot._client.send_goal_async.return_value.result.return_value
    result = handle.get_result_async.return_value
    result.done.return_value, seen = True, []

    def get():
        seen.append(outcome())
        result.result = lambda: seen[-1]
        return result

    handle.get_result_async = get
    robot.wait_until_still = lambda: True
    arrived = robot.go_to("home")
    assert (arrived.ok, arrived.reason) == (ok, reason)


def test_late_transforms_far_apart_do_not_add_up(robot):
    """On the 14 m back home it happened three times, each time some metres further."""
    left = [13.0, 10.0, 7.0, 4.0, 1.0]
    robot._try_to_walk = lambda goal, watch: "transform_late" if len(left) > 1 and left.pop(0) else None
    robot._distance_to = lambda goal: left[0] if len(left) > 1 else 0.02
    robot.wait_until_still = lambda: True
    assert robot.go_to("home").ok


@pytest.fixture
def starting(robot, monkeypatch):
    """Nav2 that comes up while the robot asks: the first answers get lost."""
    import nav.navigator as module

    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    wall = iter(range(10**6))
    monkeypatch.setattr(module.time, "monotonic", lambda: next(wall))
    robot.asked, robot.lost = [], 2

    def answer(future):
        robot.asked.append(future)
        if len(robot.asked) <= robot.lost:
            return None
        return types.SimpleNamespace(current_state=types.SimpleNamespace(label="active"))

    robot._answer = answer
    robot._settle_at = lambda *_: None
    robot._nav.initial_pose_received = False
    robot._nav.setInitialPose.side_effect = lambda pose: setattr(robot._nav, "initial_pose_received", robot._nav.setInitialPose.call_count > 2)
    return robot


def test_a_lost_answer_at_the_start_is_asked_for_again(starting):
    """Nav2's own helper waits for the first one for ever: a ride stood still for half an hour."""
    starting.start(sys.modules["nav.navigator"].Pose2D(0, 0, 0))
    assert len(starting.asked) == 4  # two lost, then the localization and the navigation
    assert starting._nav.initial_pose_received
    starting._nav.waitUntilNav2Active.assert_not_called()


def test_navigation_that_never_comes_up_ends_the_start(starting):
    starting.lost = 10**6
    with pytest.raises(RuntimeError, match="amcl"):
        starting.start(sys.modules["nav.navigator"].Pose2D(0, 0, 0))
