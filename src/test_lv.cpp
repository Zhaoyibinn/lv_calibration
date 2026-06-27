#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <execution>
#include <stdexcept>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <std_msgs/msg/header.hpp>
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

#include <livox_ros_driver2/msg/custom_msg.hpp>

#include "icp3d.hpp"


using namespace std;
using namespace std::chrono_literals;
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
// vision 
cv::Mat cameraMatrix = (cv::Mat_<double>(3, 3) << 
                        643.638019, 0.000000, 641.997757,
                        0.000000, 643.636015, 364.077191,
                        0.000000, 0.000000, 1.000000);
cv::Mat distCoeffs = (cv::Mat_<double>(5, 1) <<-0.046611, 
                                                0.038856, 
                                                -0.000602, 
                                                0.000277, 
                                                0.0);

Eigen::Matrix3f cameraMatrix_eigen;

cv::Mat m_ud_map1, m_ud_map2;
// vision
// **********************************************************************



// **********************************************************************

Eigen::Matrix4f extrinsic_lidar_to_camera = Eigen::Matrix4f::Identity();
Eigen::Matrix4f extrinsic_camera_to_lidar = Eigen::Matrix4f::Identity();
string Topic1, Topic2, DepthTopic, RgbdCloudTopic, LidarFrame;
bool EnableRgbdCloud = true;
double DepthScale = 0.001;  // RealSense 16UC1 depth is normally in millimeters.
double DepthMin = 0.1;
double DepthMax = 10.0;
int RgbdStride = 2;

void ReadParam(const rclcpp::Node::SharedPtr& node){
  vector<double> init_tran;
  vector<double> init_rot;
  vector<double> camera_matrix_data;
  vector<double> distortion_coefficients_data;
  int image_width = 1280;
  int image_height = 720;
  Eigen::Vector3f trans;
  Eigen::Matrix3f R_rot;

  node->get_parameter_or<string>("CameraTopic", Topic1, "/camera/color/image_raw");
  node->get_parameter_or<string>("Camera_Topic", Topic1, Topic1);
  node->get_parameter_or<string>("LidarTopic", Topic2, "/hesai_back/pandar");
  node->get_parameter_or<string>("DepthTopic", DepthTopic, "/camera/aligned_depth_to_color/image_raw");
  node->get_parameter_or<string>("RgbdCloudTopic", RgbdCloudTopic, "/realsense/color_cloud");
  node->get_parameter_or<string>("LidarFrame", LidarFrame, "livox_frame");
  node->get_parameter_or<bool>("enable_rgbd_cloud", EnableRgbdCloud, true);
  node->get_parameter_or<double>("depth_scale", DepthScale, 0.001);
  node->get_parameter_or<double>("depth_min", DepthMin, 0.1);
  node->get_parameter_or<double>("depth_max", DepthMax, 10.0);
  node->get_parameter_or<int>("rgbd_stride", RgbdStride, 2);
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

  trans[0] = static_cast<float>(init_tran[0]);
  trans[1] = static_cast<float>(init_tran[1]);
  trans[2] = static_cast<float>(init_tran[2]);
  R_rot = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(init_rot.data()).cast<float>();

  extrinsic_lidar_to_camera.block<3,3>(0,0) = R_rot;
  extrinsic_lidar_to_camera.block<3,1>(0,3) = trans;
  extrinsic_camera_to_lidar = extrinsic_lidar_to_camera.inverse();

  std::cout << "LiDAR -> camera extrinsic from config and used for coloring:\n"
            << extrinsic_lidar_to_camera << std::endl;
  std::cout << "Camera -> LiDAR extrinsic used to publish RGB-D cloud in "
            << LidarFrame << ":\n"
            << extrinsic_camera_to_lidar << std::endl;
  std::cout << "RGB-D color cloud: " << (EnableRgbdCloud ? "enabled" : "disabled")
            << ", RGB topic: " << Topic1
            << ", depth topic: " << DepthTopic
            << ", output topic: " << RgbdCloudTopic
            << ", output frame: " << LidarFrame
            << ", depth_scale: " << DepthScale
            << ", stride: " << RgbdStride << std::endl;

  cameraMatrix = cv::Mat(3, 3, CV_64F, camera_matrix_data.data()).clone();
  distCoeffs = cv::Mat(5, 1, CV_64F, distortion_coefficients_data.data()).clone();
  cameraMatrix_eigen = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(camera_matrix_data.data()).cast<float>();

  cv::initUndistortRectifyMap( cameraMatrix, distCoeffs, cv::Mat(), cameraMatrix, cv::Size(image_width, image_height),
                               CV_16SC2, m_ud_map1, m_ud_map2 );
}
// **********************************************************************



void AddColorToPointCloud(
    CloudTPtr cloud,                    // 输入点云
    const cv::Mat &image,               // 输入图像
    const Eigen::Matrix4f &extrinsic,   // 雷达到相机的外参
    const Eigen::Matrix3f &intrinsic,   // 相机的内参
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr &colored_cloud)   // 输出：有颜色的点云
{
  colored_cloud->clear();
  colored_cloud->points.reserve(cloud->points.size());

  for (const auto &point : cloud->points)
  {
    // 将点从雷达坐标系变换到相机光学坐标系
    Eigen::Vector4f transformed_point = extrinsic * Eigen::Vector4f(point.x, point.y, point.z, 1);
    if (transformed_point[2] <= 0.01f) {
      continue;
    }

    // RealSense optical frame: x right, y down, z forward.
    float x = transformed_point[0] / transformed_point[2];
    float y = transformed_point[1] / transformed_point[2];
    Eigen::Vector3f pixel = intrinsic * Eigen::Vector3f(x, y, 1);

    int px = static_cast<int>(pixel[0]);
    int py = static_cast<int>(pixel[1]);

    // 检查像素坐标是否在图像范围内
    if (px >= 0 && px < image.cols && py >= 0 && py < image.rows)
    {
      cv::Vec3b color = image.at<cv::Vec3b>(cv::Point(px, py));
      pcl::PointXYZRGB colored_point;
      colored_point.x = point.x;
      colored_point.y = point.y;
      colored_point.z = point.z;
      colored_point.r = color[2];
      colored_point.g = color[1];
      colored_point.b = color[0];

      colored_cloud->points.push_back(colored_point);
    }
  }
}

void BuildRgbdColorCloud(
    const cv::Mat &color_bgr,
    const cv::Mat &depth,
    const Eigen::Matrix3f &intrinsic,
    const Eigen::Matrix4f &camera_to_output,
    CloudCPtr &colored_cloud)
{
  colored_cloud->clear();

  if (color_bgr.empty() || depth.empty()) {
    return;
  }
  if (color_bgr.cols != depth.cols || color_bgr.rows != depth.rows) {
    static bool warned = false;
    if (!warned) {
      std::cerr << "RGB-D image size mismatch. RGB is "
                << color_bgr.cols << "x" << color_bgr.rows
                << ", depth is " << depth.cols << "x" << depth.rows
                << ". Use aligned depth topic, e.g. /camera/aligned_depth_to_color/image_raw."
                << std::endl;
      warned = true;
    }
    return;
  }

  const int stride = std::max(1, RgbdStride);
  const float fx = intrinsic(0, 0);
  const float fy = intrinsic(1, 1);
  const float cx = intrinsic(0, 2);
  const float cy = intrinsic(1, 2);
  colored_cloud->points.reserve((color_bgr.rows / stride + 1) * (color_bgr.cols / stride + 1));

  for (int v = 0; v < depth.rows; v += stride) {
    for (int u = 0; u < depth.cols; u += stride) {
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
        static bool warned = false;
        if (!warned) {
          std::cerr << "Unsupported depth encoding converted to OpenCV type "
                    << depth.type()
                    << ". Expected 16UC1 or 32FC1."
                    << std::endl;
          warned = true;
        }
        return;
      }

      if (!std::isfinite(z) || z < DepthMin || z > DepthMax) {
        continue;
      }

      const cv::Vec3b color = color_bgr.at<cv::Vec3b>(v, u);
      const float x = (static_cast<float>(u) - cx) * z / fx;
      const float y = (static_cast<float>(v) - cy) * z / fy;
      const Eigen::Vector4f p_camera(x, y, z, 1.0f);
      const Eigen::Vector4f p_output = camera_to_output * p_camera;

      pcl::PointXYZRGB p;
      p.x = p_output.x();
      p.y = p_output.y();
      p.z = p_output.z();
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
        cloud_full->at(i).intensity = msg->points[i].offset_time / float(1000000);

        if(cloud_full->at(i).x < 0){
          is_valid_pt[i] = false;
          return;
        }

        if ((abs(cloud_full->at(i).x - cloud_full->at(i - 1).x) > 1e-7) ||
            (abs(cloud_full->at(i).y - cloud_full->at(i - 1).y) > 1e-7) ||
            (abs(cloud_full->at(i).z - cloud_full->at(i - 1).z) > 1e-7))
        {
          double normal_dis = cloud_full->at(i).x * cloud_full->at(i).x + 
                              cloud_full->at(i).y * cloud_full->at(i).y +
                              cloud_full->at(i).z * cloud_full->at(i).z;
          if(normal_dis > 0.25 and normal_dis < 400){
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



// **********************************************************************
// vision 


void image_equalize(cv::Mat &img, int amp)
{
  cv::Mat img_temp;
  cv::Size eqa_img_size = cv::Size(std::max(img.cols * 32.0 / 640, 4.0), std::max(img.cols * 32.0 / 640, 4.0));
  cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(amp, eqa_img_size);
  // Equalize gray image.
  clahe->apply(img, img_temp);
  img = img_temp;
}

cv::Mat equalize_color_image_Ycrcb(cv::Mat &image)
{
  cv::Mat hist_equalized_image;
  cv::cvtColor(image, hist_equalized_image, cv::COLOR_BGR2YCrCb);

  //Split the image into 3 channels; Y, Cr and Cb channels respectively and store it in a std::vector
  std::vector<cv::Mat> vec_channels;
  cv::split(hist_equalized_image, vec_channels);

  // Equalize the histogram of only the Y channel
  // cv::equalizeHist(vec_channels[0], vec_channels[0]);
  image_equalize( vec_channels[0], 1 );
  cv::merge(vec_channels, hist_equalized_image);
  cv::cvtColor(hist_equalized_image, hist_equalized_image, cv::COLOR_YCrCb2BGR);
  return hist_equalized_image;
}

// vision
// **********************************************************************


sensor_msgs::msg::PointCloud2 lidar_msg;
sensor_msgs::msg::Image vision_msg;
std_msgs::msg::Header latest_rgb_header;
cv::Mat latest_rgb_undistort;
bool has_latest_rgb = false;
bool has_depth_image = false;
CloudTPtr lidar_pc(new PointCloudT());
CloudCPtr color_pc(new PointCloudC());
CloudCPtr rgbd_color_pc(new PointCloudC());
rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubColor, pubRaw, pubRgbdColor;

void LivoxV_Handler(const livox_ros_driver2::msg::CustomMsg::ConstSharedPtr &lidar,
                    const sensor_msgs::msg::Image::ConstSharedPtr &vision){
  
  livox2pcl(lidar, lidar_pc);
  vision_msg = *vision;

  cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(vision_msg, sensor_msgs::image_encodings::BGR8);
  cv::Mat image = cv_ptr->image;
  
  cv::Mat image_undistort;
  cv::remap( image, image_undistort, m_ud_map1, m_ud_map2, cv::INTER_LINEAR );

  cv::Mat img_gray;
  cv::cvtColor(image_undistort, img_gray, cv::COLOR_RGB2GRAY);

  cv::Mat image_undistort_equalize = equalize_color_image_Ycrcb(image_undistort);


  AddColorToPointCloud(lidar_pc, image_undistort, extrinsic_lidar_to_camera, cameraMatrix_eigen, color_pc);

  if(!color_pc->empty()){
    sensor_msgs::msg::PointCloud2 color_pc_msg;
    pcl::toROSMsg(*color_pc, color_pc_msg);
    color_pc_msg.header.frame_id = lidar->header.frame_id.empty() ? "livox_frame" : lidar->header.frame_id;
    color_pc_msg.header.stamp = vision->header.stamp;
    pubColor->publish(color_pc_msg);
  }

  if(1){
    cv::imshow("image", image);
    cv::imshow("image_undistort", image_undistort);
    cv::imshow("img_gray", img_gray);
    cv::imshow("image_undistort_equalize", image_undistort_equalize);
    cv::waitKey(1);
  }

}

void Rgbd_Handler(const sensor_msgs::msg::Image::ConstSharedPtr &rgb,
                  const sensor_msgs::msg::Image::ConstSharedPtr &depth)
{
  if (!EnableRgbdCloud || !pubRgbdColor) {
    return;
  }

  cv_bridge::CvImageConstPtr rgb_ptr;
  cv_bridge::CvImageConstPtr depth_ptr;
  try {
    rgb_ptr = cv_bridge::toCvShare(rgb, sensor_msgs::image_encodings::BGR8);
    depth_ptr = cv_bridge::toCvShare(depth, depth->encoding);
  } catch (const cv_bridge::Exception &e) {
    RCLCPP_WARN(rclcpp::get_logger("lidar2vision"), "RGB-D cv_bridge error: %s", e.what());
    return;
  }

  cv::Mat rgb_undistort;
  cv::remap(rgb_ptr->image, rgb_undistort, m_ud_map1, m_ud_map2, cv::INTER_LINEAR);

  BuildRgbdColorCloud(rgb_undistort, depth_ptr->image, cameraMatrix_eigen,
                      extrinsic_camera_to_lidar, rgbd_color_pc);
  if (rgbd_color_pc->empty()) {
    return;
  }

  sensor_msgs::msg::PointCloud2 cloud_msg;
  pcl::toROSMsg(*rgbd_color_pc, cloud_msg);
  cloud_msg.header.stamp = rgb->header.stamp;
  cloud_msg.header.frame_id = LidarFrame;
  pubRgbdColor->publish(cloud_msg);
}

void RgbCache_Handler(sensor_msgs::msg::Image::ConstSharedPtr rgb)
{
  if (!EnableRgbdCloud) {
    return;
  }

  try {
    cv_bridge::CvImagePtr rgb_ptr = cv_bridge::toCvCopy(rgb, sensor_msgs::image_encodings::BGR8);
    cv::remap(rgb_ptr->image, latest_rgb_undistort, m_ud_map1, m_ud_map2, cv::INTER_LINEAR);
    latest_rgb_header = rgb->header;
    has_latest_rgb = true;
  } catch (const cv_bridge::Exception &e) {
    RCLCPP_WARN(rclcpp::get_logger("lidar2vision"), "RGB cache cv_bridge error: %s", e.what());
  }
}

void Depth_Handler(sensor_msgs::msg::Image::ConstSharedPtr depth)
{
  has_depth_image = true;

  if (!EnableRgbdCloud || !pubRgbdColor || !has_latest_rgb) {
    return;
  }

  cv_bridge::CvImageConstPtr depth_ptr;
  try {
    depth_ptr = cv_bridge::toCvShare(depth, depth->encoding);
  } catch (const cv_bridge::Exception &e) {
    RCLCPP_WARN(rclcpp::get_logger("lidar2vision"), "Depth cv_bridge error: %s", e.what());
    return;
  }

  BuildRgbdColorCloud(latest_rgb_undistort, depth_ptr->image, cameraMatrix_eigen,
                      extrinsic_camera_to_lidar, rgbd_color_pc);
  if (rgbd_color_pc->empty()) {
    static int warn_count = 0;
    if (warn_count++ < 5) {
      RCLCPP_WARN(rclcpp::get_logger("lidar2vision"),
                  "RGB-D cloud is empty. Check depth encoding=%s, depth size=%ux%u, RGB size=%dx%d, depth_scale=%.6f",
                  depth->encoding.c_str(), depth->width, depth->height,
                  latest_rgb_undistort.cols, latest_rgb_undistort.rows, DepthScale);
    }
    return;
  }

  sensor_msgs::msg::PointCloud2 cloud_msg;
  pcl::toROSMsg(*rgbd_color_pc, cloud_msg);
  cloud_msg.header.stamp = depth->header.stamp;
  cloud_msg.header.frame_id = LidarFrame;
  pubRgbdColor->publish(cloud_msg);
}


int main(int argc, char** argv){
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>(
      "lidar2vision",
      rclcpp::NodeOptions()
          .allow_undeclared_parameters(true)
          .automatically_declare_parameters_from_overrides(true));
  ReadParam(node);

  pubColor = node->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar/color", rclcpp::QoS(1));
  pubRaw = node->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar/raw", rclcpp::QoS(1));
  pubRgbdColor = node->create_publisher<sensor_msgs::msg::PointCloud2>(RgbdCloudTopic, rclcpp::QoS(1));

  message_filters::Subscriber<livox_ros_driver2::msg::CustomMsg> mf_livox;
  message_filters::Subscriber<sensor_msgs::msg::Image> mf_vision;

  typedef message_filters::sync_policies::ApproximateTime<livox_ros_driver2::msg::CustomMsg, sensor_msgs::msg::Image> VisionLivoxPolicy;

  mf_vision.subscribe(node, Topic1, rmw_qos_profile_sensor_data);
  mf_livox.subscribe(node, Topic2, rmw_qos_profile_sensor_data);
  
  message_filters::Synchronizer<VisionLivoxPolicy> livox_vision_sync(VisionLivoxPolicy(10), mf_livox, mf_vision);
  livox_vision_sync.registerCallback(std::bind(&LivoxV_Handler, std::placeholders::_1, std::placeholders::_2));

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr rgb_sub;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub;
  rclcpp::TimerBase::SharedPtr rgbd_status_timer;
  if (EnableRgbdCloud) {
    auto sensor_qos = rclcpp::SensorDataQoS();
    rgb_sub = node->create_subscription<sensor_msgs::msg::Image>(
        Topic1, sensor_qos, RgbCache_Handler);
    depth_sub = node->create_subscription<sensor_msgs::msg::Image>(
        DepthTopic, sensor_qos, Depth_Handler);
    rgbd_status_timer = node->create_wall_timer(2s, []() {
      static int warn_count = 0;
      if (warn_count >= 5) {
        return;
      }
      if (!has_latest_rgb) {
        RCLCPP_WARN(rclcpp::get_logger("lidar2vision"),
                    "No RGB image received from %s yet.", Topic1.c_str());
        ++warn_count;
        return;
      }
      if (!has_depth_image) {
        RCLCPP_WARN(rclcpp::get_logger("lidar2vision"),
                    "No depth image received from %s yet. If using RealSense, launch with align_depth.enable:=true, "
                    "or set depth_topic:=/camera/depth/image_rect_raw for unaligned raw depth.",
                    DepthTopic.c_str());
        ++warn_count;
      }
    });
  }

  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
