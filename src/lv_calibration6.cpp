#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <execution>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include <rclcpp/rclcpp.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/registration/icp.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>

#include <opencv2/opencv.hpp>
#include <thread>

namespace fs = std::filesystem;

// PCL alias
using PointT = pcl::PointXYZI;
using PointN = pcl::PointXYZINormal;
using PointCloudT = pcl::PointCloud<PointT>;
using PointCloudN = pcl::PointCloud<PointN>;
using CloudTPtr = PointCloudT::Ptr;
using CloudNPtr = PointCloudN::Ptr;

// Camera Model
class CameraModel {
public:
  cv::Mat cameraMatrix;
  cv::Mat distCoeffs;
};

// Chessboard Model
class ChessboardModel {
public:
ChessboardModel() {}
ChessboardModel(cv::Size& _size, double _revolution) {
  size = _size;
  revolution = _revolution;
  objectPoints.reserve(size.width * size.height + 1);
  feature_pc.reserve(size.width * size.height + 1);
  int half_height = size.height / 2;
  int half_width = size.width / 2;
  
  for(int j = -half_height; j < size.height - half_height; j++) {
    for(int i = -half_width; i < size.width - half_width; i++) {
      cv::Point3f temp_p;
      temp_p.x = i * _revolution;
      temp_p.y = j * _revolution;
      temp_p.z = 0;
      objectPoints.push_back(temp_p);
      
      PointT pcl_p;
      pcl_p.x = temp_p.x;
      pcl_p.y = temp_p.y;
      pcl_p.z = temp_p.z;
      feature_pc.push_back(pcl_p);
    }
  }
}
    
public:
  cv::Size size;
  double revolution;
  std::vector<cv::Point3f> objectPoints;
  PointCloudT feature_pc;
};

// 求解的约束
struct R_t {
  Eigen::Matrix3d R;
  Eigen::Vector3d t;
};

struct Loss {
  R_t image_r_t;
  Eigen::Vector4d plane_coef;
};

// 全局变量
cv::Size chess_size(11, 8);  
double chess_revolution = 0.03;
CameraModel cmodel;
ChessboardModel cbmodel(chess_size, chess_revolution);

std::vector<Loss> loss_vec;
CloudTPtr vision_full_icp(new PointCloudT());
CloudTPtr lidar_full_icp(new PointCloudT());

// 参数：公开配置统一为 LiDAR -> camera:
// P_camera = init_R_rot_ * P_lidar + init_trans_
Eigen::Vector3d init_trans_;
Eigen::Matrix3d init_R_rot_;
Eigen::Matrix4d init_T_lidar_to_camera_ = Eigen::Matrix4d::Identity();
Eigen::Matrix4d init_T_camera_to_lidar_ = Eigen::Matrix4d::Identity();
std::string output_dir_;
bool visualize_result_ = false;

template <typename Derived>
void writeVector(std::ostream& os, const Eigen::MatrixBase<Derived>& v) {
  os << "[";
  for (int i = 0; i < v.size(); ++i) {
    os << std::setprecision(12) << v(i);
    if (i + 1 < v.size()) {
      os << ", ";
    }
  }
  os << "]";
}

template <typename Derived>
void writeMatrixRowMajor(std::ostream& os, const Eigen::MatrixBase<Derived>& m) {
  os << "[";
  for (int r = 0; r < m.rows(); ++r) {
    for (int c = 0; c < m.cols(); ++c) {
      os << std::setprecision(12) << m(r, c);
      if (r + 1 < m.rows() || c + 1 < m.cols()) {
        os << ", ";
      }
    }
  }
  os << "]";
}

void writeTransformYaml(const std::string& file,
                        const std::string& title,
                        const Eigen::Vector3d& t,
                        const Eigen::Matrix3d& R,
                        const std::string& status = "") {
  std::ofstream ofs(file);
  ofs << title << ":\n";
  if (!status.empty()) {
    ofs << "  status: \"" << status << "\"\n";
  }
  ofs << "  init_tran: ";
  writeVector(ofs, t);
  ofs << "\n  init_rot: ";
  writeMatrixRowMajor(ofs, R);
  ofs << "\n  transform_matrix:\n";
  ofs << "    - [" << R(0, 0) << ", " << R(0, 1) << ", " << R(0, 2) << ", " << t(0) << "]\n";
  ofs << "    - [" << R(1, 0) << ", " << R(1, 1) << ", " << R(1, 2) << ", " << t(1) << "]\n";
  ofs << "    - [" << R(2, 0) << ", " << R(2, 1) << ", " << R(2, 2) << ", " << t(2) << "]\n";
  ofs << "    - [0.0, 0.0, 0.0, 1.0]\n";
}

void ReadParam(const rclcpp::Node::SharedPtr& node) {
  std::vector<double> init_tran, init_rot;
  node->get_parameter_or<std::vector<double>>("init_tran", init_tran, std::vector<double>());
  node->get_parameter_or<std::vector<double>>("init_rot", init_rot, std::vector<double>());
  
  std::vector<double> camera_matrix_data, distortion_coefficients_data;
  node->get_parameter_or<std::vector<double>>("camera_info.camera_matrix.data", camera_matrix_data, std::vector<double>());
  node->get_parameter_or<std::vector<double>>("camera_info.distortion_coefficients.data", distortion_coefficients_data, std::vector<double>());
  node->get_parameter_or<bool>("visualize_result", visualize_result_, false);

  if (init_tran.size() != 3 || init_rot.size() != 9) {
    throw std::runtime_error("init_tran must have 3 values and init_rot must have 9 values");
  }
  if (camera_matrix_data.size() != 9 || distortion_coefficients_data.size() < 5) {
    throw std::runtime_error("camera_info.camera_matrix.data must have 9 values and camera_info.distortion_coefficients.data must have at least 5 values");
  }
  
  cmodel.cameraMatrix = cv::Mat(3, 3, CV_64F, camera_matrix_data.data()).clone();
  cmodel.distCoeffs = cv::Mat(5, 1, CV_64F, distortion_coefficients_data.data()).clone();
  
  init_trans_[0] = init_tran[0];
  init_trans_[1] = init_tran[1];
  init_trans_[2] = init_tran[2];
  init_R_rot_ = Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>(init_rot.data(), 3, 3);
  init_T_lidar_to_camera_.block<3, 3>(0, 0) = init_R_rot_;
  init_T_lidar_to_camera_.block<3, 1>(0, 3) = init_trans_;
  init_T_camera_to_lidar_ = init_T_lidar_to_camera_.inverse();
}


// RANSAC平面提取
void extractPlanePoints(const CloudTPtr& input_cloud, CloudTPtr& plane_cloud, 
                       CloudTPtr& non_plane_cloud, Eigen::Vector4d& coef, 
                       float distance_threshold = 0.02) 
{
  pcl::SACSegmentation<PointT> seg;
  seg.setOptimizeCoefficients(true);
  seg.setModelType(pcl::SACMODEL_PLANE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setDistanceThreshold(distance_threshold);
  seg.setInputCloud(input_cloud);
  
  pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients());
  pcl::PointIndices::Ptr inliers(new pcl::PointIndices());
  
  seg.segment(*inliers, *coefficients);
  
  if (inliers->indices.empty()) {
      std::cerr << "Could not estimate a planar model for the given dataset." << std::endl;
      return;
  }
  
  pcl::ExtractIndices<PointT> extract;
  extract.setInputCloud(input_cloud);
  extract.setIndices(inliers);
  
  extract.setNegative(false);
  extract.filter(*plane_cloud);
  
  extract.setNegative(true);
  extract.filter(*non_plane_cloud);
  
  coef[0] = coefficients->values[0];
  coef[1] = coefficients->values[1];
  coef[2] = coefficients->values[2];
  coef[3] = coefficients->values[3];
}

// 处理单对数据
bool processPair(const std::string& img_path, const std::string& pcd_path) {
  const std::string base_name = fs::path(img_path).stem().string();
  // 1. 加载图像
  cv::Mat image = cv::imread(img_path);
  if (image.empty()) {
    std::cerr << "Failed to load image: " << img_path << std::endl;
    return false;
  }
  
  // 2. 检测棋盘格
  std::vector<cv::Point2f> corners;
  bool pattern_found = cv::findChessboardCorners(image, chess_size, corners);
  
  if (!pattern_found) {
    std::cout << "Chessboard not found in: " << img_path << std::endl;
    return false;
  }
  
  // 3. 求解PnP
  cv::Mat rvec, tvec;
  cv::solvePnP(cbmodel.objectPoints, corners, cmodel.cameraMatrix, cmodel.distCoeffs, rvec, tvec);
  
  cv::Matx33d R;
  cv::Rodrigues(rvec, R);
  Eigen::Matrix3d eigenR;
  eigenR << R(0, 0), R(0, 1), R(0, 2),
            R(1, 0), R(1, 1), R(1, 2),
            R(2, 0), R(2, 1), R(2, 2);
  Eigen::Vector3d eigenT;
  eigenT << tvec.at<double>(0, 0),
            tvec.at<double>(1, 0),
            tvec.at<double>(2, 0);
  
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T.block<3, 3>(0, 0) = eigenR;
  T.block<3, 1>(0, 3) = eigenT;
  
  // 转换视觉特征点到相机坐标系
  PointCloudT vision_feature_pc;
  pcl::transformPointCloud(cbmodel.feature_pc, vision_feature_pc, T.cast<float>());
  
  // 4. 加载点云
  CloudTPtr lidar_pc(new PointCloudT());
  if (pcl::io::loadPCDFile<PointT>(pcd_path, *lidar_pc) == -1) {
    std::cerr << "Failed to load PCD file: " << pcd_path << std::endl;
    return false;
  }
  
  // 5. 找到雷达中对应的点
  pcl::KdTreeFLANN<PointT> kdtree;
  kdtree.setInputCloud(lidar_pc);
  std::set<int> added_indices;
  
  CloudTPtr lidar_pc_effect(new PointCloudT());
  for(auto v_p: vision_feature_pc.points) {
      Eigen::Vector3d eigen_v_p(v_p.x, v_p.y, v_p.z);
      // 配置是 LiDAR -> camera；这里为了在雷达点云中找棋盘格附近点，
      // 需要临时使用其逆变换 camera -> LiDAR。
      eigen_v_p = init_T_camera_to_lidar_.block<3, 3>(0, 0) * eigen_v_p +
                  init_T_camera_to_lidar_.block<3, 1>(0, 3);
      
      PointT v_p_in_lidar;
      v_p_in_lidar.x = eigen_v_p.x();
      v_p_in_lidar.y = eigen_v_p.y();
      v_p_in_lidar.z = eigen_v_p.z();
      
      int K = 10;
      std::vector<int> indices(K);
      std::vector<float> distances(K);
      
      if (kdtree.nearestKSearch(v_p_in_lidar, K, indices, distances) > 0) {
          for (int i = 0; i < K; ++i) {
              float distance = distances[i];
              if(distance < 0.05) {
                  int index = indices[i];
                  if (added_indices.find(index) == added_indices.end()) {
                      PointT nearest_point = lidar_pc->points[index];
                      lidar_pc_effect->push_back(nearest_point);
                      added_indices.insert(index);
                  }
              }
          }
      }
  }
  
  if(lidar_pc_effect->size() <= 5) {
      std::cout << "Not enough lidar points for: " << pcd_path << std::endl;
      return false;
  }
  
  // 6. RANSAC提取平面
  Eigen::Vector4d coef;
  CloudTPtr plane_cloud(new PointCloudT());
  CloudTPtr non_plane_cloud(new PointCloudT());
  extractPlanePoints(lidar_pc_effect, plane_cloud, non_plane_cloud, coef, 0.01);
  
  if(plane_cloud->size() <= 5) {
      std::cout << "Not enough plane points for: " << pcd_path << std::endl;
      return false;
  }
  
  // 7. 保存结果
  R_t image_r_t;
  image_r_t.R = eigenR;
  image_r_t.t = eigenT;
  loss_vec.push_back({image_r_t, coef});
  
  // 添加到ICP点云
  *vision_full_icp += vision_feature_pc;
  *lidar_full_icp += *plane_cloud;

  if (!output_dir_.empty()) {
    pcl::io::savePCDFileBinaryCompressed(output_dir_ + "/vision_" + base_name + ".pcd", vision_feature_pc);
    pcl::io::savePCDFileBinaryCompressed(output_dir_ + "/plane_" + base_name + ".pcd", *plane_cloud);

    std::ofstream pair_log(output_dir_ + "/pair_summary.csv", std::ios::app);
    pair_log << base_name << ","
             << img_path << ","
             << pcd_path << ","
             << corners.size() << ","
             << lidar_pc->size() << ","
             << lidar_pc_effect->size() << ","
             << plane_cloud->size() << ","
             << eigenT(0) << "," << eigenT(1) << "," << eigenT(2) << ","
             << eigenR(0, 0) << "," << eigenR(0, 1) << "," << eigenR(0, 2) << ","
             << eigenR(1, 0) << "," << eigenR(1, 1) << "," << eigenR(1, 2) << ","
             << eigenR(2, 0) << "," << eigenR(2, 1) << "," << eigenR(2, 2) << ","
             << coef(0) << "," << coef(1) << "," << coef(2) << "," << coef(3) << "\n";
  }
  
  std::cout << "Successfully processed pair: " << fs::path(img_path).filename() << std::endl;
  return true;
}

// 高斯牛顿优化
void performOptimization() {
  int max_iter = 500;
  // 原始平面约束在雷达坐标系下写得更自然；内部优化仍使用
  // camera -> LiDAR，但对外保存/打印时统一转回 LiDAR -> camera。
  Eigen::Vector3d _init_t = init_T_camera_to_lidar_.block<3, 1>(0, 3);
  Eigen::Matrix3d _init_R = init_T_camera_to_lidar_.block<3, 3>(0, 0);
  std::string gn_status = "finished";
  std::ofstream iter_log;
  if (!output_dir_.empty()) {
    iter_log.open(output_dir_ + "/gauss_newton_iterations.csv");
    iter_log << "iter,delta_tx,delta_ty,delta_tz,delta_rx,delta_ry,delta_rz,"
             << "current_tx,current_ty,current_tz,"
             << "r00,r01,r02,r10,r11,r12,r20,r21,r22,total_error_R,total_error_t\n";
  }
  
  auto skew = [](const Eigen::Vector3d& v) -> Eigen::Matrix3d {
      Eigen::Matrix3d skew_v;
      skew_v << 0, -v(2), v(1),
                v(2), 0, -v(0),
                -v(1), v(0), 0;
      return skew_v;
  };
  
  auto Exp = [skew](const Eigen::Vector3d& ang) -> Eigen::Matrix3d {
      double norm = ang.norm();
      Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
      if(norm > 1e-10) {
          Eigen::Vector3d r_ang = ang / norm;
          Eigen::Matrix3d K = skew(r_ang);
          return I + std::sin(norm) * K + (1.0 - std::cos(norm)) * K * K;
      }
      else {
          return I;
      }
  };
  
  Eigen::Matrix3d HR;
  Eigen::Matrix3d Ht;
  Eigen::Vector3d Je_R;
  Eigen::Vector3d Je_t;
  
  for(int i = 0; i < max_iter; i++) {
      HR.setZero();
      Ht.setZero();
      Je_R.setZero();
      Je_t.setZero();
      double total_error_R = 0.0;
      double total_error_t = 0.0;
      
      for(auto loss: loss_vec) {
          Eigen::Vector4d img2lidar_p = (_init_R * loss.image_r_t.t + _init_t).homogeneous();
          Eigen::Vector3d img_norm = loss.image_r_t.R.col(2);
          Eigen::Vector3d img2lidar_norm = _init_R * loss.image_r_t.R.col(2);
          Eigen::Vector3d lidar_norm = loss.plane_coef.head<3>();
          lidar_norm.normalize();
          
          double cos_theta = lidar_norm.transpose() * img2lidar_norm;
          if(cos_theta < 0) {
              lidar_norm = -lidar_norm;
              cos_theta = -cos_theta;
          }
          double error_R = 1 - cos_theta;
          double error_t = img2lidar_p.dot(loss.plane_coef);
          total_error_R += std::abs(error_R);
          total_error_t += std::abs(error_t);
          
          Eigen::Matrix<double, 1, 3> J_R = lidar_norm.transpose() * _init_R * skew(img_norm);
          Eigen::Matrix<double, 1, 3> J_t = lidar_norm.transpose();
          
          HR += J_R.transpose() * J_R;
          Ht += J_t.transpose() * J_t;
          Je_R -= J_R.transpose() * error_R;
          Je_t -= J_t.transpose() * error_t;
      }
      
      Eigen::Vector3d delta_R = HR.ldlt().solve(Je_R);
      Eigen::Vector3d delta_t = Ht.ldlt().solve(Je_t);

      if (iter_log.is_open()) {
          iter_log << i << ","
                   << delta_t(0) << "," << delta_t(1) << "," << delta_t(2) << ","
                   << delta_R(0) << "," << delta_R(1) << "," << delta_R(2) << ","
                   << _init_t(0) << "," << _init_t(1) << "," << _init_t(2) << ","
                   << _init_R(0, 0) << "," << _init_R(0, 1) << "," << _init_R(0, 2) << ","
                   << _init_R(1, 0) << "," << _init_R(1, 1) << "," << _init_R(1, 2) << ","
                   << _init_R(2, 0) << "," << _init_R(2, 1) << "," << _init_R(2, 2) << ","
                   << total_error_R << "," << total_error_t << "\n";
      }

      if (!delta_R.allFinite() || !delta_t.allFinite()) {
          gn_status = "diverged: non-finite update";
          std::cerr << "Gauss-Newton stopped: non-finite update." << std::endl;
          break;
      }
      if (delta_t.norm() > 1.0 || delta_R.norm() > 1.0) {
          gn_status = "diverged: update too large";
          std::cerr << "Gauss-Newton stopped: update too large. delta_t norm="
                    << delta_t.norm() << ", delta_R norm=" << delta_R.norm() << std::endl;
          break;
      }
      
      _init_R = _init_R * Exp(delta_R);
      _init_t += delta_t;

      if (!_init_R.allFinite() || !_init_t.allFinite() || _init_t.norm() > 10.0) {
          gn_status = "diverged: pose out of range";
          std::cerr << "Gauss-Newton stopped: pose out of range." << std::endl;
          break;
      }
      
      if(i % 50 == 0) {
          std::cout << "iter: " << i << " delta_t: " << delta_t.transpose() 
                    << "   delta_R: " << delta_R.transpose() << std::endl;
      }
  }
  
  std::cout << "\n=======================================================\n";
  std::cout << "Gauss-Newton Optimization Result:\n\n";
  Eigen::Matrix4d gn_T_camera_to_lidar = Eigen::Matrix4d::Identity();
  gn_T_camera_to_lidar.block<3, 3>(0, 0) = _init_R;
  gn_T_camera_to_lidar.block<3, 1>(0, 3) = _init_t;
  Eigen::Matrix4d gn_T_lidar_to_camera = gn_T_camera_to_lidar.inverse();
  Eigen::Matrix3d gn_R_lidar_to_camera = gn_T_lidar_to_camera.block<3, 3>(0, 0);
  Eigen::Vector3d gn_t_lidar_to_camera = gn_T_lidar_to_camera.block<3, 1>(0, 3);
  std::cout << "Convention: LiDAR -> camera" << std::endl;
  std::cout << "init_tran: [" << gn_t_lidar_to_camera[0] << ", " << gn_t_lidar_to_camera[1] << ", " << gn_t_lidar_to_camera[2] << "]" << std::endl;
  std::cout << "init_rot: [" << gn_R_lidar_to_camera(0, 0) << ", " << gn_R_lidar_to_camera(0, 1) << ", " << gn_R_lidar_to_camera(0, 2) << "," << std::endl;
  std::cout << "           " << gn_R_lidar_to_camera(1, 0) << ", " << gn_R_lidar_to_camera(1, 1) << ", " << gn_R_lidar_to_camera(1, 2) << "," << std::endl;
  std::cout << "           " << gn_R_lidar_to_camera(2, 0) << ", " << gn_R_lidar_to_camera(2, 1) << ", " << gn_R_lidar_to_camera(2, 2) << "]" << std::endl;
  std::cout << "status: " << gn_status << std::endl;
  std::cout << "=======================================================\n";

  if (!output_dir_.empty()) {
    writeTransformYaml(output_dir_ + "/gauss_newton_result.yaml",
                       "gauss_newton_result_lidar_to_camera",
                       gn_t_lidar_to_camera, gn_R_lidar_to_camera, gn_status);
  }
}


// ICP优化
void performICPOptimization() {
    pcl::IterativeClosestPoint<PointT, PointT> icp;
    icp.setMaximumIterations(100);
    icp.setMaxCorrespondenceDistance(0.1);
    icp.setTransformationEpsilon(1e-8);
    icp.setEuclideanFitnessEpsilon(1e-8);
    
    CloudTPtr unused_result(new PointCloudT());
    Eigen::Matrix4f init_T_icp = init_T_lidar_to_camera_.cast<float>();
    
    icp.setInputTarget(vision_full_icp);
    icp.setInputSource(lidar_full_icp);
    icp.align(*unused_result, init_T_icp);
    
    Eigen::Matrix4f final_T = icp.getFinalTransformation();
    Eigen::Matrix3d final_R = final_T.block<3, 3>(0, 0).cast<double>();
    Eigen::Vector3d final_t = final_T.block<3, 1>(0, 3).cast<double>();
    
    std::cout << "\n=======================================================\n";
    std::cout << "ICP Optimization Result:\n\n";
    std::cout << "Convention: LiDAR -> camera" << std::endl;
    std::cout << "init_tran: [" << final_T(0, 3) << ", " 
              << final_T(1, 3) << ", " 
              << final_T(2, 3) << "]" << std::endl;
    std::cout << "init_rot: [" << final_T(0, 0) << ", "
              << final_T(0, 1) << ", " 
              << final_T(0, 2) << "," << std::endl;
    std::cout << "           " << final_T(1, 0) << ", "
              << final_T(1, 1) << ", " 
              << final_T(1, 2) << "," << std::endl;   
    std::cout << "           " << final_T(2, 0) << ", "
              << final_T(2, 1) << ", " 
              << final_T(2, 2) << "]" << std::endl;
    std::cout << "ICP fitness score: " << icp.getFitnessScore() << std::endl;
    std::cout << "ICP converged: " << (icp.hasConverged() ? "true" : "false") << std::endl;
    std::cout << "=======================================================\n";
    
    PointCloudT::Ptr aligned_lidar(new PointCloudT());
    pcl::transformPointCloud(*lidar_full_icp, *aligned_lidar, icp.getFinalTransformation());

    if (!output_dir_.empty()) {
        const std::string status = icp.hasConverged() ? "converged" : "not converged";
        writeTransformYaml(output_dir_ + "/icp_result.yaml",
                           "icp_result_lidar_to_camera", final_t, final_R, status);
        std::ofstream ofs(output_dir_ + "/icp_metrics.txt");
        ofs << "fitness_score: " << icp.getFitnessScore() << "\n";
        ofs << "converged: " << (icp.hasConverged() ? "true" : "false") << "\n";
        ofs << "source_points: " << lidar_full_icp->size() << "\n";
        ofs << "target_points: " << vision_full_icp->size() << "\n";
        ofs << "aligned_points: " << aligned_lidar->size() << "\n";
        pcl::io::savePCDFileBinaryCompressed(output_dir_ + "/icp_vision_target.pcd", *vision_full_icp);
        pcl::io::savePCDFileBinaryCompressed(output_dir_ + "/icp_lidar_source.pcd", *lidar_full_icp);
        pcl::io::savePCDFileBinaryCompressed(output_dir_ + "/icp_lidar_aligned.pcd", *aligned_lidar);
        std::cout << "Saved calibration step results to: " << output_dir_ << std::endl;
    }

    if (visualize_result_) {
        // 可视化结果
        pcl::visualization::PCLVisualizer::Ptr viewer(new pcl::visualization::PCLVisualizer("Calibration Result"));
        viewer->setBackgroundColor(0, 0, 0);
        
        viewer->addPointCloud<PointT>(vision_full_icp, "vision_cloud");
        viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_COLOR,
                                             0.0, 1.0, 0.0, "vision_cloud");
        
        viewer->addPointCloud<PointT>(aligned_lidar, "aligned_lidar_cloud");
        viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_COLOR,
                                             1.0, 0.0, 0.0, "aligned_lidar_cloud");
        
        viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 3, "vision_cloud");
        viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 3, "aligned_lidar_cloud");
        
        viewer->addCoordinateSystem(0.3);
        
        while (!viewer->wasStopped()) {
            viewer->spinOnce(100);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>(
      "offline_lidar_camera_calibration",
      rclcpp::NodeOptions()
          .allow_undeclared_parameters(true)
          .automatically_declare_parameters_from_overrides(true));
  
  // 读取参数
  ReadParam(node);
  
  // 获取数据路径
  std::string data_path;
  node->get_parameter_or<std::string>("data_path", data_path, "");
  
  if(data_path.empty()) {
    std::cerr << "Please specify data_path in launch file!" << std::endl;
    return -1;
  }
  
  // 检查路径是否存在
  if(!fs::exists(data_path)) {
    std::cerr << "Data path does not exist: " << data_path << std::endl;
    return -1;
  }
  output_dir_ = (fs::path(data_path) / "calibration_steps").string();
  fs::create_directories(output_dir_);
  {
    std::ofstream pair_log(output_dir_ + "/pair_summary.csv");
    pair_log << "base_name,img_path,pcd_path,corners,raw_lidar_points,effective_lidar_points,"
             << "plane_points,pnp_tx,pnp_ty,pnp_tz,"
             << "pnp_r00,pnp_r01,pnp_r02,pnp_r10,pnp_r11,pnp_r12,pnp_r20,pnp_r21,pnp_r22,"
             << "plane_a,plane_b,plane_c,plane_d\n";
  }
  std::cout << "Calibration intermediate results will be saved to: " << output_dir_ << std::endl;
  
  // 获取所有的PNG文件
  std::vector<std::string> png_files;
  for(const auto& entry : fs::directory_iterator(data_path)) {
    if(entry.path().extension() == ".png") {
      png_files.push_back(entry.path().stem().string());
    }
  }
  
  // 排序
  std::sort(png_files.begin(), png_files.end());
  
  std::cout << "Found " << png_files.size() << " data pairs" << std::endl;
  
  // 处理每一对数据
  int success_count = 0;
  for(const auto& base_name : png_files) {
    std::string img_path = data_path + "/" + base_name + ".png";
    std::string pcd_path = data_path + "/" + base_name + ".pcd";
    
    // 检查PCD文件是否存在
    if(!fs::exists(pcd_path)) {
      std::cerr << "PCD file not found for: " << base_name << std::endl;
      continue;
    }
    
    if(processPair(img_path, pcd_path)) {
      success_count++;
    }
  }
  
  std::cout << "\nSuccessfully processed " << success_count << " pairs" << std::endl;
  
  if(success_count < 3) {
    std::cerr << "Not enough successful pairs for calibration!" << std::endl;
    return -1;
  }
  
  // 执行优化
  std::cout << "\nStarting calibration optimization..." << std::endl;
  performOptimization();
  
  // 执行ICP优化
  std::cout << "\nStarting ICP refinement..." << std::endl;
  performICPOptimization();
  
  rclcpp::shutdown();
  return 0;
}
