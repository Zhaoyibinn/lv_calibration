
#ifndef EIGEN_TYPES_H_H_
#define EIGEN_TYPES_H_H_

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>


#include "sophus/se2.hpp"
#include "sophus/se3.hpp"


namespace Li2te {
/// alias for eigen
using V2i = Eigen::Vector2i;
using V3i = Eigen::Vector3i;

using V2d = Eigen::Vector2d;
using V2f = Eigen::Vector2f;
using V3d = Eigen::Vector3d;
using V3f = Eigen::Vector3f;
using V4d = Eigen::Matrix<double, 4, 1>;
using V4f = Eigen::Matrix<float, 4, 1>;
using V5d = Eigen::Matrix<double, 5, 1>;
using V5f = Eigen::Matrix<float, 5, 1>;
using V6d = Eigen::Matrix<double, 6, 1>;
using V6f = Eigen::Matrix<float, 6, 1>;
using V15d = Eigen::Matrix<double, 15, 1>;

using VV3d = std::vector<V3d, Eigen::aligned_allocator<V3d>>;
using VV3f = std::vector<V3f, Eigen::aligned_allocator<V3f>>;
using VV4f = std::vector<V4f, Eigen::aligned_allocator<V4f>>;
using VV4d = std::vector<V4d, Eigen::aligned_allocator<V4d>>;
using VV5f = std::vector<V5f, Eigen::aligned_allocator<V5f>>;
using VV5d = std::vector<V5d, Eigen::aligned_allocator<V5d>>;

using M1d = Eigen::Matrix<double, 1, 1>;
using M3d = Eigen::Matrix3d;
using M3f = Eigen::Matrix3f;
using M4d = Eigen::Matrix4d;
using M4f = Eigen::Matrix4f;
using M5d = Eigen::Matrix<double, 5, 5>;
using M5f = Eigen::Matrix<float, 5, 5>;
using M6d = Eigen::Matrix<double, 6, 6>;
using M6f = Eigen::Matrix<float, 6, 6>;
using M15d = Eigen::Matrix<double, 15, 15>;

using Qd = Eigen::Quaterniond;
using Qf = Eigen::Quaternionf;


using SE2 = Sophus::SE2d;
using SE2f = Sophus::SE2f;
using SO2 = Sophus::SO2d;
using SE3 = Sophus::SE3d;
using SE3f = Sophus::SE3f;
using SO3 = Sophus::SO3d;


}  // namespace Li2te

#endif
