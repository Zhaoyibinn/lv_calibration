#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <execution>
#include <filesystem>
#include <chrono>
#include <stdexcept>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/registration/ndt.h>
#include <pcl/registration/icp.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/kdtree/kdtree_flann.h>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>

#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/visualization/cloud_viewer.h>

#include <livox_ros_driver2/msg/custom_msg.hpp>


// **********************************************************************
// 人工键入
#include <mutex>
#include <thread>
#include <stdio.h>
#include <termio.h>
#include <unistd.h>
#include <termios.h>
int kb_flag_ = 0;
bool kb_thread_flag = true;
std::mutex mut_;
int scanKeyboard()
{
  int input;
  struct termios new_settings;
  struct termios stored_settings;
  tcgetattr(0,&stored_settings);
  new_settings = stored_settings;
  new_settings.c_lflag &= (~ICANON);
  new_settings.c_cc[VTIME] = 0;
  tcgetattr(0,&stored_settings);
  new_settings.c_cc[VMIN] = 1;
  tcsetattr(0,TCSANOW,&new_settings);

  input = getchar();
  tcsetattr(0,TCSANOW,&stored_settings);
  return input;
}

void keyboardThread(){
  rclcpp::Rate loop(20);
  while (kb_thread_flag)
  {
    std::cout << " 输入1保存, 输入2结束: " << kb_flag_ << std::endl;
    mut_.lock();
    kb_flag_ = scanKeyboard();
    if(kb_flag_ == 50){
      mut_.unlock();
      break;
    }
    mut_.unlock();
    loop.sleep();
  }
}

// 人工键入
// **********************************************************************


using namespace std;
// **********************************************************************
// PCL alias
using PointT = pcl::PointXYZI;
using PointN = pcl::PointXYZINormal;
using PointC = pcl::PointXYZRGB;
using PointCloudT = pcl::PointCloud<PointT>;
using PointCloudN = pcl::PointCloud<PointN>;
using PointCloudC = pcl::PointCloud<PointC>;
using CloudTPtr = PointCloudT::Ptr;
using CloudNPtr = PointCloudN::Ptr;
using CloudCPtr = PointCloudC::Ptr;
using PointTVec = std::vector<PointT, Eigen::aligned_allocator<PointT>>;
using PointNVec = std::vector<PointN, Eigen::aligned_allocator<PointN>>;
using PointCVec = std::vector<PointC, Eigen::aligned_allocator<PointC>>;
// **********************************************************************



// **********************************************************************
// 参数
vector<double> init_tran;
vector<double> init_rot;
Eigen::Vector3d init_trans_;
Eigen::Matrix3d init_R_rot_;
Eigen::Matrix4d init_T_ = Eigen::Matrix4d::Identity();       // 相机在雷达坐标系下的 T
Eigen::Matrix4d init_T_inv_ = Eigen::Matrix4d::Identity();   // 雷达在相机坐标系下的 T
Eigen::Matrix4f extrinsic_camera_to_lidar = Eigen::Matrix4f::Identity();
Eigen::Matrix3f cameraMatrix_eigen = Eigen::Matrix3f::Identity();
cv::Mat cameraMatrix;
cv::Mat distCoeffs;
cv::Mat m_ud_map1, m_ud_map2;
string Topic1, Topic2, DepthTopic, LidarFrame;
double lidar_accumulate_time_ = 1.0;
double DepthScale = 0.001;
double DepthMin = 0.1;
double DepthMax = 10.0;
int RgbdStride = 2;
void ReadParam(const rclcpp::Node::SharedPtr& node){
  vector<double> camera_matrix_data;
  vector<double> distortion_coefficients_data;
  int image_width = 1280;
  int image_height = 720;

  node->get_parameter_or<string>("Camera_Topic", Topic1, "/calibration/vison/feature");
  node->get_parameter_or<string>("CameraTopic", Topic1, Topic1);
  node->get_parameter_or<string>("LidarTopic", Topic2, "/hesai_back/pandar");
  node->get_parameter_or<string>("DepthTopic", DepthTopic, "/camera/aligned_depth_to_color/image_raw");
  node->get_parameter_or<string>("LidarFrame", LidarFrame, "livox_frame");
  node->get_parameter_or<double>("depth_scale", DepthScale, 0.001);
  node->get_parameter_or<double>("depth_min", DepthMin, 0.1);
  node->get_parameter_or<double>("depth_max", DepthMax, 10.0);
  node->get_parameter_or<int>("rgbd_stride", RgbdStride, 2);
  node->get_parameter_or<double>("lidar_accumulate_time", lidar_accumulate_time_, 1.0);
  node->get_parameter_or<vector<double>>("init_tran", init_tran, vector<double>());
  node->get_parameter_or<vector<double>>("init_rot", init_rot, vector<double>());
  node->get_parameter_or<vector<double>>("camera_info.camera_matrix.data", camera_matrix_data, vector<double>());
  node->get_parameter_or<vector<double>>("camera_info.distortion_coefficients.data", distortion_coefficients_data, vector<double>());
  node->get_parameter_or<int>("camera_info.image_width", image_width, 1280);
  node->get_parameter_or<int>("camera_info.image_height", image_height, 720);

  if (init_tran.size() != 3 || init_rot.size() != 9) {
    throw std::runtime_error("init_tran must have 3 values and init_rot must have 9 values");
  }
  if (camera_matrix_data.size() != 9 || distortion_coefficients_data.size() < 5) {
    throw std::runtime_error("camera_info.camera_matrix.data must have 9 values and camera_info.distortion_coefficients.data must have at least 5 values");
  }

  init_trans_ = Eigen::Map<const Eigen::Vector3d>(init_tran.data());
  init_R_rot_ = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(init_rot.data());
  init_T_inv_.block<3, 3>(0, 0) = init_R_rot_;
  init_T_inv_.block<3, 1>(0, 3) = init_trans_;
  init_T_ = init_T_inv_.inverse();
  extrinsic_camera_to_lidar = init_T_.cast<float>();

  cameraMatrix = cv::Mat(3, 3, CV_64F, camera_matrix_data.data()).clone();
  distCoeffs = cv::Mat(5, 1, CV_64F, distortion_coefficients_data.data()).clone();
  cameraMatrix_eigen = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(camera_matrix_data.data()).cast<float>();
  cv::initUndistortRectifyMap(cameraMatrix, distCoeffs, cv::Mat(), cameraMatrix,
                              cv::Size(image_width, image_height), CV_16SC2,
                              m_ud_map1, m_ud_map2);

  if (lidar_accumulate_time_ <= 0.0) {
    RCLCPP_WARN(rclcpp::get_logger("data_collect"),
                "lidar_accumulate_time <= 0, reset to 1.0 second");
    lidar_accumulate_time_ = 1.0;
  }
  RgbdStride = std::max(1, RgbdStride);
  RCLCPP_INFO(rclcpp::get_logger("data_collect"),
              "CameraTopic: %s, DepthTopic: %s, LidarTopic: %s, lidar_accumulate_time: %.3f s",
              Topic1.c_str(), DepthTopic.c_str(), Topic2.c_str(), lidar_accumulate_time_);
  RCLCPP_INFO(rclcpp::get_logger("data_collect"),
              "RGB-D cloud save enabled, output frame: %s, depth_scale: %.6f, depth range: [%.3f, %.3f], stride: %d",
              LidarFrame.c_str(), DepthScale, DepthMin, DepthMax, RgbdStride);
}
// **********************************************************************


void BuildRgbdColorCloud(
    const cv::Mat &color_bgr,
    const cv::Mat &depth,
    const Eigen::Matrix3f &intrinsic,
    const Eigen::Matrix4f &camera_to_lidar,
    CloudCPtr &colored_cloud)
{
  colored_cloud->clear();

  if (color_bgr.empty() || depth.empty()) {
    return;
  }
  if (color_bgr.cols != depth.cols || color_bgr.rows != depth.rows) {
    RCLCPP_WARN(rclcpp::get_logger("data_collect"),
                "RGB-D image size mismatch. RGB is %dx%d, depth is %dx%d. Use aligned depth topic.",
                color_bgr.cols, color_bgr.rows, depth.cols, depth.rows);
    return;
  }

  const float fx = intrinsic(0, 0);
  const float fy = intrinsic(1, 1);
  const float cx = intrinsic(0, 2);
  const float cy = intrinsic(1, 2);
  colored_cloud->points.reserve((color_bgr.rows / RgbdStride + 1) *
                                (color_bgr.cols / RgbdStride + 1));

  for (int v = 0; v < depth.rows; v += RgbdStride) {
    for (int u = 0; u < depth.cols; u += RgbdStride) {
      float z = 0.0f;
      if (depth.type() == CV_16UC1) {
        const uint16_t raw_depth = depth.at<uint16_t>(v, u);
        if (raw_depth == 0) {
          continue;
        }
        z = static_cast<float>(raw_depth * DepthScale);
      } else if (depth.type() == CV_32FC1) {
        z = depth.at<float>(v, u);
      } else {
        RCLCPP_WARN(rclcpp::get_logger("data_collect"),
                    "Unsupported depth OpenCV type %d. Expected 16UC1 or 32FC1.",
                    depth.type());
        return;
      }

      if (!std::isfinite(z) || z < DepthMin || z > DepthMax) {
        continue;
      }

      const cv::Vec3b color = color_bgr.at<cv::Vec3b>(v, u);
      const float x = (static_cast<float>(u) - cx) * z / fx;
      const float y = (static_cast<float>(v) - cy) * z / fy;
      const Eigen::Vector4f p_lidar =
          camera_to_lidar * Eigen::Vector4f(x, y, z, 1.0f);

      PointC p;
      p.x = p_lidar.x();
      p.y = p_lidar.y();
      p.z = p_lidar.z();
      p.r = color[2];
      p.g = color[1];
      p.b = color[0];
      colored_cloud->points.push_back(p);
    }
  }

  colored_cloud->width = static_cast<uint32_t>(colored_cloud->points.size());
  colored_cloud->height = 1;
  colored_cloud->is_dense = false;
}


void livox2pcl(const livox_ros_driver2::msg::CustomMsg::ConstSharedPtr& msg, CloudTPtr& output)
{
  CloudTPtr cloud_full(new PointCloudT());
  CloudTPtr cloud_valid(new PointCloudT());
  cloud_full->clear();
  cloud_valid->clear();
  int plsize = msg->point_num;
  cloud_full->resize(plsize);
  cloud_valid->reserve(plsize);

  std::vector<bool> is_valid_pt(plsize, false);
  std::vector<uint> index(plsize - 1);
  for (int i = 0; i < plsize - 1; ++i) {
    index[i] = i + 1;
  }

  std::for_each(std::execution::par_unseq, index.begin(), index.end(), [&](const uint &i) {
    if((msg->points[i].line < 4) &&
       ((msg->points[i].tag & 0x30) == 0x10 || (msg->points[i].tag & 0x30) == 0x00))
    {
      {
        
        cloud_full->at(i).x = msg->points[i].x;
        cloud_full->at(i).y = msg->points[i].y;
        cloud_full->at(i).z = msg->points[i].z;
        cloud_full->at(i).intensity = msg->points[i].reflectivity;
        // cloud_full->at(i).intensity = msg->points[i].offset_time / float(1000000);

        if ((abs(cloud_full->at(i).x - cloud_full->at(i - 1).x) > 1e-7) ||
            (abs(cloud_full->at(i).y - cloud_full->at(i - 1).y) > 1e-7) ||
            (abs(cloud_full->at(i).z - cloud_full->at(i - 1).z) > 1e-7))
        {
          double normal_dis = cloud_full->at(i).x * cloud_full->at(i).x + 
                              cloud_full->at(i).y * cloud_full->at(i).y +
                              cloud_full->at(i).z * cloud_full->at(i).z;
          /// 这里根据标定的过程筛选距离，我筛选最大距离为2m
          if(normal_dis > 0.01 and normal_dis < 3){
            is_valid_pt[i] = true;
          }
        }
      }
    }
  });

  for (int i = 1; i < plsize; i++) {
    if (is_valid_pt[i]) {
      cloud_valid->points.push_back(cloud_full->at(i));
    }
  }

  output = cloud_valid;
}


std::string data_path_ROOT = std::string(ROOT);
std::string data_path_;
bool save_data_ = false;
bool save_one_pic_ = false;
int pair_count_ = -1;
bool collection_started_ = false;
std::chrono::steady_clock::time_point collection_start_time_;

//// 10 帧点云 合并成一帧点云
CloudTPtr lidar_pc_(new PointCloudT());
CloudCPtr rgbd_color_pc_(new PointCloudC());

void LivoxV_Handler(const livox_ros_driver2::msg::CustomMsg::ConstSharedPtr &lidar,
                    const sensor_msgs::msg::Image::ConstSharedPtr &vision,
                    const sensor_msgs::msg::Image::ConstSharedPtr &depth){
  
  if(!save_data_) return;

  if(save_one_pic_){
    save_one_pic_ = false;
    collection_started_ = false;
    pair_count_++;
    cv_bridge::CvImagePtr cv_ptr;
    try{
      cv_ptr = cv_bridge::toCvCopy(vision, sensor_msgs::image_encodings::BGR8);
    }catch (cv_bridge::Exception& e){
      RCLCPP_ERROR(rclcpp::get_logger("data_collect"), "cv_bridge exception: %s", e.what());
      return;
    }
    std::string img_name = data_path_ + std::to_string(pair_count_) + ".png";
    cv::imwrite(img_name, cv_ptr->image);  // Fixed line

    cv_bridge::CvImageConstPtr depth_ptr;
    try{
      depth_ptr = cv_bridge::toCvShare(depth, depth->encoding);
    }catch (cv_bridge::Exception& e){
      RCLCPP_ERROR(rclcpp::get_logger("data_collect"), "depth cv_bridge exception: %s", e.what());
      return;
    }

    cv::Mat image_undistort;
    cv::remap(cv_ptr->image, image_undistort, m_ud_map1, m_ud_map2, cv::INTER_LINEAR);
    BuildRgbdColorCloud(image_undistort, depth_ptr->image, cameraMatrix_eigen,
                        extrinsic_camera_to_lidar, rgbd_color_pc_);
    if(rgbd_color_pc_->empty()){
      RCLCPP_WARN(rclcpp::get_logger("data_collect"),
                  "RGB-D color cloud is empty, skip saving %d_rgbd.pcd",
                  pair_count_);
    }else{
      std::string rgbd_pcd_name = data_path_ + std::to_string(pair_count_) + "_rgbd.pcd";
      pcl::io::savePCDFileBinaryCompressed(rgbd_pcd_name, *rgbd_color_pc_);
      std::cout << "Saved RGB-D color cloud: " << rgbd_pcd_name
                << ", points: " << rgbd_color_pc_->size() << std::endl;
    }
  }



  CloudTPtr lidar_pc(new PointCloudT());
  livox2pcl(lidar, lidar_pc);
  if(lidar_pc->size() == 0){
    std::cout << "Lidar point cloud is empty, skip this frame." << std::endl;
    return;
  }

  if(!collection_started_) {
    collection_started_ = true;
    collection_start_time_ = std::chrono::steady_clock::now();
    std::cout << "Start accumulating lidar for "
              << lidar_accumulate_time_ << " seconds." << std::endl;
  }

  *lidar_pc_ += *lidar_pc;

  const auto now = std::chrono::steady_clock::now();
  const double elapsed =
      std::chrono::duration<double>(now - collection_start_time_).count();
  std::cout << "Accumulating lidar: " << elapsed << " / "
            << lidar_accumulate_time_ << " s, points: "
            << lidar_pc_->size() << std::endl;

  if(elapsed >= lidar_accumulate_time_){
    save_data_ = false;
    collection_started_ = false;
    /// 保存 PCD 文件
    std::string pcd_name = data_path_ + std::to_string(pair_count_) + ".pcd";
    pcl::io::savePCDFileBinaryCompressed(pcd_name, *lidar_pc_); 
    lidar_pc_->clear();
    std::cout << "Save data finished." << std::endl;
    std::cout << " 输入1保存, 输入2结束: " << std::endl;
  }
}


int main(int argc, char** argv){
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>(
      "lidar2vision",
      rclcpp::NodeOptions()
          .allow_undeclared_parameters(true)
          .automatically_declare_parameters_from_overrides(true));
  ReadParam(node);
  std::thread keyboard_thread(keyboardThread);

  data_path_ = data_path_ROOT + "/data/" + std::to_string((int)(node->now().seconds())) + "/";

  std::filesystem::remove_all(data_path_);
  std::filesystem::create_directories(data_path_);


  message_filters::Subscriber<livox_ros_driver2::msg::CustomMsg> mf_livox;
  message_filters::Subscriber<sensor_msgs::msg::Image> mf_vision;
  message_filters::Subscriber<sensor_msgs::msg::Image> mf_depth;

  typedef message_filters::sync_policies::ApproximateTime<livox_ros_driver2::msg::CustomMsg, sensor_msgs::msg::Image, sensor_msgs::msg::Image> VisionLivoxDepthPolicy;
  
  mf_livox.subscribe(node, Topic2, rmw_qos_profile_sensor_data);
  mf_vision.subscribe(node, Topic1, rmw_qos_profile_sensor_data);
  mf_depth.subscribe(node, DepthTopic, rmw_qos_profile_sensor_data);

  message_filters::Synchronizer<VisionLivoxDepthPolicy> livox_vision_sync(VisionLivoxDepthPolicy(30), mf_livox, mf_vision, mf_depth);
  livox_vision_sync.registerCallback(std::bind(&LivoxV_Handler,
                                               std::placeholders::_1,
                                               std::placeholders::_2,
                                               std::placeholders::_3));

  rclcpp::Rate loop(60);  /// fixme: loop 的频率不能太高，否则键盘的线程会刷掉有用的信息.
  while(rclcpp::ok()){
    rclcpp::spin_some(node);
    if(kb_flag_ == 49){
      kb_flag_ = 0;
      save_data_ = true;
      save_one_pic_ = true;
      collection_started_ = false;
      lidar_pc_->clear();
      std::cout << "Save data start." << std::endl;
      loop.sleep();
      continue;
    }

    if(kb_flag_ == 50){
      kb_flag_ = 0;
      kb_thread_flag = false;
      break;
    }

    loop.sleep();
  }

  kb_thread_flag = false;
  if (keyboard_thread.joinable()) {
    keyboard_thread.join();
  }
  rclcpp::shutdown();
  return 0;
}
