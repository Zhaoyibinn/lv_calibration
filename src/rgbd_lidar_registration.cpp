#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/common/transforms.h>
#include <pcl/filters/filter.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/registration/gicp.h>
#include <pcl/registration/icp.h>
#include <pcl/visualization/pcl_visualizer.h>

#include <rclcpp/rclcpp.hpp>

namespace fs = std::filesystem;

using PointT = pcl::PointXYZ;
using PointColorT = pcl::PointXYZRGB;
using CloudT = pcl::PointCloud<PointT>;
using CloudColorT = pcl::PointCloud<PointColorT>;
using CloudTPtr = CloudT::Ptr;
using CloudColorTPtr = CloudColorT::Ptr;

struct PairCloud {
  std::string base_name;
  CloudTPtr lidar;
  CloudTPtr rgbd;
};

CloudTPtr Downsample(const CloudTPtr &cloud, double leaf_size)
{
  CloudTPtr filtered(new CloudT);
  std::vector<int> indices;
  pcl::removeNaNFromPointCloud(*cloud, *filtered, indices);

  if (leaf_size <= 0.0) {
    return filtered;
  }

  pcl::VoxelGrid<PointT> voxel;
  voxel.setInputCloud(filtered);
  voxel.setLeafSize(static_cast<float>(leaf_size),
                    static_cast<float>(leaf_size),
                    static_cast<float>(leaf_size));
  CloudTPtr downsampled(new CloudT);
  voxel.filter(*downsampled);
  return downsampled;
}

template <typename SrcPointT>
bool LoadAsXyz(const std::string &path, CloudTPtr &cloud)
{
  pcl::PointCloud<SrcPointT> input;
  if (pcl::io::loadPCDFile<SrcPointT>(path, input) < 0) {
    return false;
  }

  cloud->reserve(cloud->size() + input.size());
  for (const auto &p : input.points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      continue;
    }
    PointT out;
    out.x = p.x;
    out.y = p.y;
    out.z = p.z;
    cloud->push_back(out);
  }
  return true;
}

void AppendColored(const CloudTPtr &cloud,
                   uint8_t r,
                   uint8_t g,
                   uint8_t b,
                   CloudColorTPtr &colored)
{
  colored->reserve(colored->size() + cloud->size());
  for (const auto &p : cloud->points) {
    PointColorT out;
    out.x = p.x;
    out.y = p.y;
    out.z = p.z;
    out.r = r;
    out.g = g;
    out.b = b;
    colored->push_back(out);
  }
  colored->width = static_cast<uint32_t>(colored->size());
  colored->height = 1;
  colored->is_dense = false;
}

void SavePerFrameVisualization(const std::string &output_dir,
                               const std::vector<PairCloud> &pairs,
                               const Eigen::Matrix4f &T_refine,
                               double voxel_leaf_size)
{
  const fs::path frames_dir = fs::path(output_dir) / "frames";
  fs::create_directories(frames_dir);

  for (const auto &pair : pairs) {
    const fs::path frame_dir = frames_dir / pair.base_name;
    fs::create_directories(frame_dir);

    CloudTPtr rgbd_aligned(new CloudT);
    pcl::transformPointCloud(*pair.rgbd, *rgbd_aligned, T_refine);

    pcl::io::savePCDFileBinaryCompressed((frame_dir / "livox_target.pcd").string(), *pair.lidar);
    pcl::io::savePCDFileBinaryCompressed((frame_dir / "rgbd_source_initial.pcd").string(), *pair.rgbd);
    pcl::io::savePCDFileBinaryCompressed((frame_dir / "rgbd_source_aligned.pcd").string(), *rgbd_aligned);

    CloudTPtr lidar_vis = Downsample(pair.lidar, voxel_leaf_size);
    CloudTPtr rgbd_initial_vis = Downsample(pair.rgbd, voxel_leaf_size);
    CloudTPtr rgbd_aligned_vis = Downsample(rgbd_aligned, voxel_leaf_size);

    CloudColorTPtr initial_overlay(new CloudColorT);
    AppendColored(lidar_vis, 255, 30, 30, initial_overlay);
    AppendColored(rgbd_initial_vis, 40, 120, 255, initial_overlay);
    pcl::io::savePCDFileBinaryCompressed(
        (frame_dir / "overlay_initial_livox_red_rgbd_blue.pcd").string(),
        *initial_overlay);

    CloudColorTPtr aligned_overlay(new CloudColorT);
    AppendColored(lidar_vis, 255, 30, 30, aligned_overlay);
    AppendColored(rgbd_aligned_vis, 40, 255, 80, aligned_overlay);
    pcl::io::savePCDFileBinaryCompressed(
        (frame_dir / "overlay_aligned_livox_red_rgbd_green.pcd").string(),
        *aligned_overlay);
  }

  std::cout << "Per-frame visualization clouds saved to: "
            << frames_dir.string() << std::endl;
}

void PrintMatrixAsConfig(const Eigen::Matrix4f &T_lidar_to_camera)
{
  const Eigen::Matrix3f R = T_lidar_to_camera.block<3, 3>(0, 0);
  const Eigen::Vector3f t = T_lidar_to_camera.block<3, 1>(0, 3);

  std::cout << "\nCorrected extrinsic for cfg_ros2.yaml:\n";
  std::cout << "init_tran: [" << t.x() << ", " << t.y() << ", " << t.z() << "]\n";
  std::cout << "init_rot: [" << R(0, 0) << ", " << R(0, 1) << ", " << R(0, 2) << ",\n"
            << "           " << R(1, 0) << ", " << R(1, 1) << ", " << R(1, 2) << ",\n"
            << "           " << R(2, 0) << ", " << R(2, 1) << ", " << R(2, 2) << "]\n";
}

void SaveResult(const std::string &output_dir,
                const Eigen::Matrix4f &T_refine,
                const Eigen::Matrix4f &T_camera_to_lidar_corrected,
                const Eigen::Matrix4f &T_lidar_to_camera_corrected,
                double fitness_score,
                bool converged)
{
  fs::create_directories(output_dir);
  std::ofstream ofs(fs::path(output_dir) / "rgbd_lidar_registration_result.yaml");
  ofs << "converged: " << (converged ? "true" : "false") << "\n";
  ofs << "fitness_score: " << fitness_score << "\n";
  ofs << "transform_refine_rgbd_initial_lidar_to_lidar:\n";
  for (int r = 0; r < 4; ++r) {
    ofs << "  - [" << T_refine(r, 0) << ", " << T_refine(r, 1) << ", "
        << T_refine(r, 2) << ", " << T_refine(r, 3) << "]\n";
  }
  ofs << "camera_to_lidar_corrected:\n";
  for (int r = 0; r < 4; ++r) {
    ofs << "  - [" << T_camera_to_lidar_corrected(r, 0) << ", "
        << T_camera_to_lidar_corrected(r, 1) << ", "
        << T_camera_to_lidar_corrected(r, 2) << ", "
        << T_camera_to_lidar_corrected(r, 3) << "]\n";
  }
  ofs << "lidar_to_camera_corrected:\n";
  for (int r = 0; r < 4; ++r) {
    ofs << "  - [" << T_lidar_to_camera_corrected(r, 0) << ", "
        << T_lidar_to_camera_corrected(r, 1) << ", "
        << T_lidar_to_camera_corrected(r, 2) << ", "
        << T_lidar_to_camera_corrected(r, 3) << "]\n";
  }

  const Eigen::Matrix3f R = T_lidar_to_camera_corrected.block<3, 3>(0, 0);
  const Eigen::Vector3f t = T_lidar_to_camera_corrected.block<3, 1>(0, 3);
  ofs << "cfg_ros2:\n";
  ofs << "  init_tran: [" << t.x() << ", " << t.y() << ", " << t.z() << "]\n";
  ofs << "  init_rot: [" << R(0, 0) << ", " << R(0, 1) << ", " << R(0, 2)
      << ", " << R(1, 0) << ", " << R(1, 1) << ", " << R(1, 2)
      << ", " << R(2, 0) << ", " << R(2, 1) << ", " << R(2, 2) << "]\n";
}

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>(
      "rgbd_lidar_registration",
      rclcpp::NodeOptions()
          .allow_undeclared_parameters(true)
          .automatically_declare_parameters_from_overrides(true));

  std::string data_path;
  std::string output_dir;
  bool use_gicp = true;
  bool visualize_result = true;
  bool save_merged_clouds = false;
  int max_iterations = 80;
  double voxel_leaf_size = 0.02;
  double max_correspondence_distance = 0.15;
  double transformation_epsilon = 1e-8;
  double euclidean_fitness_epsilon = 1e-6;
  std::vector<double> init_tran;
  std::vector<double> init_rot;

  node->get_parameter_or<std::string>("data_path", data_path, "");
  node->get_parameter_or<std::string>("output_dir", output_dir, "");
  node->get_parameter_or<bool>("use_gicp", use_gicp, true);
  node->get_parameter_or<bool>("visualize_result", visualize_result, true);
  node->get_parameter_or<bool>("save_merged_clouds", save_merged_clouds, false);
  node->get_parameter_or<int>("icp_max_iterations", max_iterations, 80);
  node->get_parameter_or<double>("voxel_leaf_size", voxel_leaf_size, 0.02);
  node->get_parameter_or<double>("max_correspondence_distance", max_correspondence_distance, 0.15);
  node->get_parameter_or<double>("transformation_epsilon", transformation_epsilon, 1e-8);
  node->get_parameter_or<double>("euclidean_fitness_epsilon", euclidean_fitness_epsilon, 1e-6);
  node->get_parameter_or<std::vector<double>>("init_tran", init_tran, std::vector<double>());
  node->get_parameter_or<std::vector<double>>("init_rot", init_rot, std::vector<double>());

  if (data_path.empty()) {
    std::cerr << "Please specify data_path." << std::endl;
    return 1;
  }
  if (!fs::exists(data_path)) {
    std::cerr << "Data path does not exist: " << data_path << std::endl;
    return 1;
  }
  if (init_tran.size() != 3 || init_rot.size() != 9) {
    std::cerr << "init_tran must have 3 values and init_rot must have 9 values." << std::endl;
    return 1;
  }
  if (output_dir.empty()) {
    output_dir = (fs::path(data_path) / "rgbd_lidar_registration").string();
  }

  Eigen::Matrix4f T_lidar_to_camera_init = Eigen::Matrix4f::Identity();
  T_lidar_to_camera_init.block<3, 3>(0, 0) =
      Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(init_rot.data()).cast<float>();
  T_lidar_to_camera_init.block<3, 1>(0, 3) =
      Eigen::Map<const Eigen::Vector3d>(init_tran.data()).cast<float>();
  const Eigen::Matrix4f T_camera_to_lidar_init = T_lidar_to_camera_init.inverse();

  CloudTPtr lidar_full(new CloudT);
  CloudTPtr rgbd_full(new CloudT);
  std::vector<std::string> base_names;
  std::vector<PairCloud> pairs;

  for (const auto &entry : fs::directory_iterator(data_path)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".pcd") {
      continue;
    }
    const std::string stem = entry.path().stem().string();
    if (stem.size() >= 5 && stem.substr(stem.size() - 5) == "_rgbd") {
      continue;
    }
    const fs::path rgbd_path = fs::path(data_path) / (stem + "_rgbd.pcd");
    if (fs::exists(rgbd_path)) {
      base_names.push_back(stem);
    }
  }
  std::sort(base_names.begin(), base_names.end());

  for (const auto &base_name : base_names) {
    const std::string lidar_path = (fs::path(data_path) / (base_name + ".pcd")).string();
    const std::string rgbd_path = (fs::path(data_path) / (base_name + "_rgbd.pcd")).string();
    CloudTPtr lidar_frame(new CloudT);
    CloudTPtr rgbd_frame(new CloudT);
    if (!LoadAsXyz<pcl::PointXYZI>(lidar_path, lidar_frame)) {
      std::cerr << "Failed to load lidar cloud: " << lidar_path << std::endl;
      continue;
    }
    if (!LoadAsXyz<pcl::PointXYZRGB>(rgbd_path, rgbd_frame)) {
      std::cerr << "Failed to load RGB-D cloud: " << rgbd_path << std::endl;
      continue;
    }
    *lidar_full += *lidar_frame;
    *rgbd_full += *rgbd_frame;
    pairs.push_back({base_name, lidar_frame, rgbd_frame});
  }

  std::cout << "Found " << pairs.size() << " RGBD/Livox cloud pairs." << std::endl;
  std::cout << "Raw lidar points: " << lidar_full->size()
            << ", raw RGB-D points: " << rgbd_full->size() << std::endl;

  if (lidar_full->empty() || rgbd_full->empty()) {
    std::cerr << "No usable paired clouds found. Expected N.pcd and N_rgbd.pcd." << std::endl;
    return 1;
  }

  CloudTPtr target = Downsample(lidar_full, voxel_leaf_size);
  CloudTPtr source = Downsample(rgbd_full, voxel_leaf_size);
  std::cout << "Downsampled lidar target: " << target->size()
            << ", RGB-D source: " << source->size() << std::endl;

  CloudT aligned;
  Eigen::Matrix4f T_refine = Eigen::Matrix4f::Identity();
  bool converged = false;
  double fitness_score = 0.0;

  if (use_gicp) {
    pcl::GeneralizedIterativeClosestPoint<PointT, PointT> reg;
    reg.setInputSource(source);
    reg.setInputTarget(target);
    reg.setMaximumIterations(max_iterations);
    reg.setMaxCorrespondenceDistance(max_correspondence_distance);
    reg.setTransformationEpsilon(transformation_epsilon);
    reg.setEuclideanFitnessEpsilon(euclidean_fitness_epsilon);
    reg.align(aligned, Eigen::Matrix4f::Identity());
    converged = reg.hasConverged();
    fitness_score = reg.getFitnessScore();
    T_refine = reg.getFinalTransformation();
  } else {
    pcl::IterativeClosestPoint<PointT, PointT> reg;
    reg.setInputSource(source);
    reg.setInputTarget(target);
    reg.setMaximumIterations(max_iterations);
    reg.setMaxCorrespondenceDistance(max_correspondence_distance);
    reg.setTransformationEpsilon(transformation_epsilon);
    reg.setEuclideanFitnessEpsilon(euclidean_fitness_epsilon);
    reg.align(aligned, Eigen::Matrix4f::Identity());
    converged = reg.hasConverged();
    fitness_score = reg.getFitnessScore();
    T_refine = reg.getFinalTransformation();
  }

  const Eigen::Matrix4f T_camera_to_lidar_corrected = T_refine * T_camera_to_lidar_init;
  const Eigen::Matrix4f T_lidar_to_camera_corrected = T_camera_to_lidar_corrected.inverse();

  std::cout << "\nRegistration method: " << (use_gicp ? "GICP" : "ICP") << std::endl;
  std::cout << "Converged: " << (converged ? "true" : "false")
            << ", fitness_score: " << fitness_score << std::endl;
  std::cout << "\nT_refine, maps initial RGB-D-in-lidar cloud to Livox cloud:\n"
            << T_refine << std::endl;
  PrintMatrixAsConfig(T_lidar_to_camera_corrected);

  SaveResult(output_dir, T_refine, T_camera_to_lidar_corrected,
             T_lidar_to_camera_corrected, fitness_score, converged);
  SavePerFrameVisualization(output_dir, pairs, T_refine, voxel_leaf_size);

  CloudTPtr aligned_full(new CloudT);
  pcl::transformPointCloud(*rgbd_full, *aligned_full, T_refine);
  if (save_merged_clouds) {
    pcl::io::savePCDFileBinaryCompressed((fs::path(output_dir) / "merged_lidar_target.pcd").string(), *lidar_full);
    pcl::io::savePCDFileBinaryCompressed((fs::path(output_dir) / "merged_rgbd_source_initial.pcd").string(), *rgbd_full);
    pcl::io::savePCDFileBinaryCompressed((fs::path(output_dir) / "merged_rgbd_source_aligned.pcd").string(), *aligned_full);
  }

  if (visualize_result) {
    for (const auto &pair : pairs) {
      CloudTPtr lidar_vis = Downsample(pair.lidar, voxel_leaf_size);
      CloudTPtr rgbd_aligned(new CloudT);
      pcl::transformPointCloud(*pair.rgbd, *rgbd_aligned, T_refine);
      CloudTPtr rgbd_aligned_vis = Downsample(rgbd_aligned, voxel_leaf_size);

      pcl::visualization::PCLVisualizer::Ptr viewer(
          new pcl::visualization::PCLVisualizer("RGBD Livox Registration " + pair.base_name));
      viewer->setBackgroundColor(0.02, 0.02, 0.02);
      viewer->addPointCloud<PointT>(lidar_vis, "livox_target");
      viewer->setPointCloudRenderingProperties(
          pcl::visualization::PCL_VISUALIZER_COLOR, 1.0, 0.1, 0.1, "livox_target");
      viewer->setPointCloudRenderingProperties(
          pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "livox_target");

      viewer->addPointCloud<PointT>(rgbd_aligned_vis, "rgbd_aligned");
      viewer->setPointCloudRenderingProperties(
          pcl::visualization::PCL_VISUALIZER_COLOR, 0.1, 0.9, 0.2, "rgbd_aligned");
      viewer->setPointCloudRenderingProperties(
          pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "rgbd_aligned");
      viewer->addCoordinateSystem(0.3);

      while (!viewer->wasStopped()) {
        viewer->spinOnce(100);
      }
    }
  }

  rclcpp::shutdown();
  return converged ? 0 : 2;
}
