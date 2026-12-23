"""go_to itself, with the ROS libraries replaced: they exist only in the container."""

import sys
import types
from unittest.mock import MagicMock

import pytest

ROS = """rclpy rclpy.action rclpy.parameter rclpy.qos rclpy.time geometry_msgs geometry_msgs.msg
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
