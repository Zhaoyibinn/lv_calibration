from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params_file = LaunchConfiguration("params_file")
    depth_topic = LaunchConfiguration("depth_topic")
    rgbd_cloud_topic = LaunchConfiguration("rgbd_cloud_topic")
    enable_rgbd_cloud = LaunchConfiguration("enable_rgbd_cloud")
    rgbd_stride = LaunchConfiguration("rgbd_stride")

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution([
                FindPackageShare("lv_calibration"),
                "config",
                "cfg_ros2.yaml",
            ]),
            description="ROS 2 parameter file for online colorized cloud visualization.",
        ),
        DeclareLaunchArgument(
            "depth_topic",
            default_value="/camera/aligned_depth_to_color/image_raw",
            description="Aligned RealSense depth image topic used to build RGB-D color cloud.",
        ),
        DeclareLaunchArgument(
            "rgbd_cloud_topic",
            default_value="/realsense/color_cloud",
            description="Output topic for RealSense RGB-D color point cloud.",
        ),
        DeclareLaunchArgument(
            "enable_rgbd_cloud",
            default_value="true",
            description="Whether to publish RealSense RGB-D color point cloud.",
        ),
        DeclareLaunchArgument(
            "rgbd_stride",
            default_value="2",
            description="Pixel stride for RGB-D cloud generation. 1 is dense, 2/4 is lighter.",
        ),
        Node(
            package="lv_calibration",
            executable="test_lv",
            name="test_lv",
            output="screen",
            parameters=[
                params_file,
                {
                    "DepthTopic": depth_topic,
                    "RgbdCloudTopic": rgbd_cloud_topic,
                    "enable_rgbd_cloud": ParameterValue(enable_rgbd_cloud, value_type=bool),
                    "rgbd_stride": ParameterValue(rgbd_stride, value_type=int),
                },
            ],
        ),
    ])
