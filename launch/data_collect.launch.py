from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params_file = LaunchConfiguration("params_file")

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution([
                FindPackageShare("lv_calibration"),
                "config",
                "cfg_ros2.yaml",
            ]),
            description="ROS 2 parameter file for data collection.",
        ),
        Node(
            package="lv_calibration",
            executable="data_collect",
            name="data_collect",
            output="screen",
            parameters=[params_file],
        ),
    ])
