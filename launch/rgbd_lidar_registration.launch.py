from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params_file = LaunchConfiguration("params_file")
    data_path = LaunchConfiguration("data_path")
    output_dir = LaunchConfiguration("output_dir")
    use_gicp = LaunchConfiguration("use_gicp")
    visualize_result = LaunchConfiguration("visualize_result")
    save_merged_clouds = LaunchConfiguration("save_merged_clouds")
    voxel_leaf_size = LaunchConfiguration("voxel_leaf_size")
    max_correspondence_distance = LaunchConfiguration("max_correspondence_distance")
    icp_max_iterations = LaunchConfiguration("icp_max_iterations")

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution([
                FindPackageShare("lv_calibration"),
                "config",
                "cfg_ros2.yaml",
            ]),
            description="ROS 2 parameter file containing the initial LiDAR-camera extrinsic.",
        ),
        DeclareLaunchArgument(
            "data_path",
            default_value="",
            description="Directory containing paired N.pcd and N_rgbd.pcd files.",
        ),
        DeclareLaunchArgument(
            "output_dir",
            default_value="",
            description="Directory for registration result files. Defaults to data_path/rgbd_lidar_registration.",
        ),
        DeclareLaunchArgument(
            "use_gicp",
            default_value="true",
            description="Use GICP when true, otherwise use point-to-point ICP.",
        ),
        DeclareLaunchArgument(
            "visualize_result",
            default_value="false",
            description="Open a PCL viewer for each frame after registration.",
        ),
        DeclareLaunchArgument(
            "save_merged_clouds",
            default_value="false",
            description="Also save merged clouds for debugging.",
        ),
        DeclareLaunchArgument(
            "voxel_leaf_size",
            default_value="0.02",
            description="Voxel leaf size in meters for both merged clouds.",
        ),
        DeclareLaunchArgument(
            "max_correspondence_distance",
            default_value="0.15",
            description="Maximum correspondence distance in meters.",
        ),
        DeclareLaunchArgument(
            "icp_max_iterations",
            default_value="80",
            description="Maximum ICP/GICP iterations.",
        ),
        Node(
            package="lv_calibration",
            executable="rgbd_lidar_registration",
            name="rgbd_lidar_registration",
            output="screen",
            parameters=[
                params_file,
                {
                    "data_path": data_path,
                    "output_dir": output_dir,
                    "use_gicp": ParameterValue(use_gicp, value_type=bool),
                    "visualize_result": ParameterValue(visualize_result, value_type=bool),
                    "save_merged_clouds": ParameterValue(save_merged_clouds, value_type=bool),
                    "voxel_leaf_size": ParameterValue(voxel_leaf_size, value_type=float),
                    "max_correspondence_distance": ParameterValue(max_correspondence_distance, value_type=float),
                    "icp_max_iterations": ParameterValue(icp_max_iterations, value_type=int),
                },
            ],
        ),
    ])
