from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params_file = LaunchConfiguration("params_file")
    data_path = LaunchConfiguration("data_path")
    visualize_result = LaunchConfiguration("visualize_result")

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution([
                FindPackageShare("lv_calibration"),
                "config",
                "cfg_ros2.yaml",
            ]),
            description="ROS 2 parameter file for offline calibration.",
        ),
        DeclareLaunchArgument(
            "data_path",
            default_value="",
            description="Directory containing paired N.png and N.pcd files.",
        ),
        DeclareLaunchArgument(
            "visualize_result",
            default_value="true",
            description="Open the PCL visualization window after ICP.",
        ),
        Node(
            package="lv_calibration",
            executable="lv_calibration5",
            name="lv_calibration5",
            output="screen",
            parameters=[
                params_file,
                {
                    "data_path": data_path,
                    "visualize_result": visualize_result,
                },
            ],
        ),
    ])
