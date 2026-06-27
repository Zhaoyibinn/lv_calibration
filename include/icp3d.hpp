#ifndef ICP3D_HPP
#define ICP3D_HPP

#include <iostream>


#include "eigen_types.h"
#include "ivox3d/ivox3d.hpp"
#include "sophus/se3.hpp"

#include <execution>

namespace Li2te {

using PointType = pcl::PointXYZI;
using CloudPtr = pcl::PointCloud<pcl::PointXYZI>::Ptr;
using IVoxType = IVox<3, PointType>;


template <typename S>
inline PointType ToPointType(const Eigen::Matrix<S, 3, 1>& pt) {
    PointType p;
    p.x = pt.x();
    p.y = pt.y();
    p.z = pt.z();
    return p;
}

template <typename S>
bool FitPlane(Eigen::Matrix<S, 4, 1>& plane_coeffs, std::vector<Eigen::Matrix<S, 3, 1>>& data, double eps = 1e-2) {
  if (data.size() < 3) {
    return false;
  }

  Eigen::MatrixXd A(data.size(), 4);
  for (int i = 0; i < data.size(); ++i) {
    A.row(i).head<3>() = data[i].transpose();
    A.row(i)[3] = 1.0;
  }

  Eigen::JacobiSVD svd(A, Eigen::ComputeThinV);
  plane_coeffs = svd.matrixV().col(3);

  // check error eps
  for (int i = 0; i < data.size(); ++i) {
    double err = plane_coeffs.template head<3>().dot(data[i]) + plane_coeffs[3];
    if (err * err > eps) {
      return false;
    }
  }

  return true;
}


class Icp3d{
public:
  struct Options {
    int max_iteration_ = 20;                 // 最大迭代次数
    double max_nn_distance_ = 1.0;           // 点到点最近邻查找时阈值
    double max_plane_distance_ = 0.05;       // 平面最近邻查找时阈值
    double max_line_distance_ = 0.5;         // 点线最近邻查找时阈值
    int min_effective_pts_ = 10;             // 最近邻点数阈值
    double eps_ = 1e-2;                      // 收敛判定条件
    bool use_initial_translation_ = true;    // 是否使用初始位姿中的平移估计
  };

  Icp3d() {}
  Icp3d(Options options) : options_(options) {}

  void SetTarget(CloudPtr target) {
    target_ = target;
    BuildTargetVoxel();
    // 计算点云中心
    target_center_ = std::accumulate(target->points.begin(), target_->points.end(), V3d::Zero().eval(),
                                    [](const V3d& c, const PointType& pt) -> V3d { return c + pt.getVector3fMap().cast<double>(); }) /
                      target_->size();
    // LOG(INFO) << "target center: " << target_center_.transpose();
  }

  void SetSource(CloudPtr source) {
    source_ = source;
    source_center_ = std::accumulate(source_->points.begin(), source_->points.end(), V3d::Zero().eval(),
                                     [](const V3d& c, const PointType& pt) -> V3d { return c + pt.getVector3fMap().cast<double>(); }) /
                      source_->size();
    // LOG(INFO) << "source center: " << source_center_.transpose();
  }

  void SetGroundTruth(const SE3& gt_pose) {
    gt_pose_ = gt_pose;
    gt_set_ = true;
  }

  /// 使用gauss-newton方法进行配准, 点到点
  bool AlignP2P(SE3& init_pose);

  /// 基于gauss-newton的点线ICP
  bool AlignP2Line(SE3& init_pose);

  /// 基于gauss-newton的点面ICP
  bool AlignP2Plane(SE3& init_pose);

private:
  // 建立目标点云的Kdtree
  void BuildTargetVoxel();

  IVoxType::Ptr ivox_ = nullptr;

  CloudPtr target_ = nullptr;
  CloudPtr source_ = nullptr;

  V3d target_center_ = V3d::Zero();
  V3d source_center_ = V3d::Zero();

  bool gt_set_ = false;  // 真值是否设置
  SE3 gt_pose_;

  Options options_;

};

void Icp3d::BuildTargetVoxel()
{
  IVoxType::Options ivox_options;
  double g_ivox_resolution = 0.5;
  int g_ivox_nearby = 4;           // nearby: 1->1, 2->6, 3->18, 4->26
  double g_capacity = 100000;
  ivox_options.resolution_ = g_ivox_resolution;
  ivox_options.inv_resolution_ = 1.0 / g_ivox_resolution;
  ivox_options.nearby_type_ = IVoxType::NearbyType(g_ivox_nearby);
  ivox_options.capacity_ = g_capacity;
  ivox_ = std::make_shared<IVoxType>(ivox_options);
  ivox_->AddPoints(target_->points);
}

bool Icp3d::AlignP2Plane(SE3& init_pose){
  assert(target_ != nullptr && source_ != nullptr);

  SE3 pose = init_pose;
  if (!options_.use_initial_translation_) {
    pose.translation() = target_center_ - source_center_;  // 设置平移初始值. 这里有最优传输的理论
  }

  std::vector<int> index(source_->points.size());
  for (int i = 0; i < index.size(); ++i) {
    index[i] = i;
  }

  std::vector<bool> effect_pts(index.size(), false);
  std::vector<Eigen::Matrix<double, 1, 6>> jacobians(index.size());
  std::vector<double> errors(index.size());

  for (int iter = 0; iter < options_.max_iteration_; ++iter) {
    // gauss-newton 迭代
    // 最近邻，可以并发
    std::for_each(std::execution::par_unseq, index.begin(), index.end(), [&](int idx) {
      auto q = source_->points[idx].getVector3fMap().cast<double>();
      V3d qs = pose * q;     // 转换之后的q
      std::vector<PointType, Eigen::aligned_allocator<PointType>> nn;
      ivox_->GetClosestPoint(ToPointType(qs), nn, 5);
      if (nn.size() > 3) {
        V4d n;

        std::vector<V3d> nn_eigen;
        for (int i = 0; i < nn.size(); ++i) {
          nn_eigen.emplace_back(nn[i].getVector3fMap().cast<double>());
        }

        if (!FitPlane(n, nn_eigen)) {
          effect_pts[idx] = false;
          return;
        }

        double dis = n.head<3>().dot(qs) + n[3];
        if (fabs(dis) > options_.max_plane_distance_) {
          // 点离的太远了不要
          effect_pts[idx] = false;
          return;
        }

        effect_pts[idx] = true;

        // build residual
        Eigen::Matrix<double, 1, 6> J;
        J.block<1, 3>(0, 0) = -n.head<3>().transpose() * pose.so3().matrix() * SO3::hat(q);
        J.block<1, 3>(0, 3) = n.head<3>().transpose();

        jacobians[idx] = J;
        errors[idx] = dis;
      } else {
        effect_pts[idx] = false;
      }
    });

    // 累加Hessian和error,计算dx
    // 原则上可以用reduce并发，写起来比较麻烦，这里写成accumulate
    double total_res = 0;
    int effective_num = 0;
    auto H_and_err = std::accumulate(
      index.begin(), index.end(), std::pair<M6d, V6d>(M6d::Zero(), V6d::Zero()),
      [&jacobians, &errors, &effect_pts, &total_res, &effective_num](const std::pair<M6d, V6d>& pre,
                                                                      int idx) -> std::pair<M6d, V6d> 
    {
      if (!effect_pts[idx]) {
        return pre;
      } else {
        total_res += errors[idx] * errors[idx];
        effective_num++;
        return std::pair<M6d, V6d>(pre.first + jacobians[idx].transpose() * jacobians[idx],
                                   pre.second - jacobians[idx].transpose() * errors[idx]);
      }
    });

    if (effective_num < options_.min_effective_pts_) {
      // LOG(WARNING) << "effective num too small: " << effective_num;
      return false;
    }

    M6d H = H_and_err.first;
    V6d err = H_and_err.second;

    V6d dx = H.inverse() * err;
    pose.so3() = pose.so3() * SO3::exp(dx.head<3>());
    pose.translation() += dx.tail<3>();

    // 更新
    // LOG(INFO) << "iter " << iter << " total res: " << total_res << ", eff: " << effective_num
    //           << ", mean res: " << total_res / effective_num << ", dxn: " << dx.norm();

    if (gt_set_) {
      double pose_error = (gt_pose_.inverse() * pose).log().norm();
      // LOG(INFO) << "iter " << iter << " pose error: " << pose_error;
    }

    if (dx.norm() < options_.eps_) {
      // LOG(INFO) << "converged, dx = " << dx.transpose();
      break;
    }
  }

  init_pose = pose;
  return true;
}

}

#endif