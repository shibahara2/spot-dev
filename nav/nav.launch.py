"""Localization on the saved map and navigation: only the Nav2 servers this robot uses."""

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

PARAMETERS = "/workspace/nav/nav2.yaml"
# Controller and recovery commands pass the smoother, which alone talks to the robot.
RAW = [("cmd_vel", "cmd_vel_nav")]


def generate_launch_description():
    def server(package, executable, name=None, remappings=()):
        return Node(
            package=package,
            executable=executable,
            name=name or executable,
            parameters=[PARAMETERS],
            remappings=list(remappings),
            output="screen",
        )

    return LaunchDescription(
        [
            ExecuteProcess(cmd=["python3", "/workspace/nav/scan_node.py"], output="screen"),
            server("nav2_map_server", "map_server"),
            server("nav2_amcl", "amcl"),
            server("nav2_controller", "controller_server", remappings=RAW),
            server("nav2_planner", "planner_server"),
            server("nav2_behaviors", "behavior_server", remappings=RAW),
            server("nav2_bt_navigator", "bt_navigator"),
            server("nav2_velocity_smoother", "velocity_smoother", remappings=[*RAW, ("cmd_vel_smoothed", "cmd_vel")]),
            server("nav2_lifecycle_manager", "lifecycle_manager"),
        ]
    )
