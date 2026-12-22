"""Map making: flat scans from the lidar cloud, and slam_toolbox."""

from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    slam = "/opt/ros/jazzy/share/slam_toolbox/launch/online_async_launch.py"
    return LaunchDescription(
        [
            ExecuteProcess(cmd=["python3", "/workspace/nav/scan_node.py"], output="screen"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(slam),
                launch_arguments={"slam_params_file": "/workspace/nav/slam.yaml", "use_sim_time": "true"}.items(),
            ),
        ]
    )
