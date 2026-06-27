
#ifndef LIO_IVOX3D_H
#define LIO_IVOX3D_H


#include <list>
#include <mutex>
#include <cmath>
#include <vector>
#include <thread>
#include <execution>
#include <algorithm>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <glog/logging.h>
#include <pcl/common/centroid.h>

#include "eigen_types.h"

namespace Li2te {	
namespace pcl = ::pcl;
template <int N>
struct less_vec {
	inline bool operator()(const Eigen::Matrix<int, N, 1>& v1, const Eigen::Matrix<int, N, 1>& v2) const;
};

/// hash of vector
template <int N>
struct hash_vec {
	inline size_t operator()(const Eigen::Matrix<int, N, 1>& v) const;
};

/// implementation
template <>
inline bool less_vec<2>::operator()(const Eigen::Matrix<int, 2, 1>& v1, const Eigen::Matrix<int, 2, 1>& v2) const {
	return v1[0] < v2[0] || (v1[0] == v2[0] && v1[1] < v2[1]);
}

template <>
inline bool less_vec<3>::operator()(const Eigen::Matrix<int, 3, 1>& v1, const Eigen::Matrix<int, 3, 1>& v2) const {
	return v1[0] < v2[0] || (v1[0] == v2[0] && v1[1] < v2[1]) || (v1[0] == v2[0] && v1[1] == v2[1] && v1[2] < v2[2]);
}

/// vec 2 hash
/// @see Optimized Spatial Hashing for Collision Detection of Deformable Objects, Matthias Teschner et. al., VMV 2003
template <>
inline size_t hash_vec<2>::operator()(const Eigen::Matrix<int, 2, 1>& v) const {
	return size_t(((v[0]) * 73856093) ^ ((v[1]) * 471943)) % 10000000;
}

/// vec 3 hash
template <>
inline size_t hash_vec<3>::operator()(const Eigen::Matrix<int, 3, 1>& v) const {
	return size_t(((v[0]) * 73856093) ^ ((v[1]) * 471943) ^ ((v[2]) * 83492791)) % 10000000;
}

constexpr auto less_vec2i = [](const V2i& v1, const V2i& v2) {
    return v1[0] < v2[0] || (v1[0] == v2[0] && v1[1] < v2[1]);
};

// squared distance of two pcl points
template <typename PointT>
inline double distance2(const PointT& pt1, const PointT& pt2) {
	Eigen::Vector3f d = pt1.getVector3fMap() - pt2.getVector3fMap();
	return d.squaredNorm();
}

// convert from pcl point to eigen
template <typename T, int dim, typename PointType>
inline Eigen::Matrix<T, dim, 1> ToEigen(const PointType& pt) {
	return Eigen::Matrix<T, dim, 1>(pt.x, pt.y, pt.z);
}

template <>
inline Eigen::Matrix<float, 3, 1> ToEigen<float, 3, pcl::PointXYZ>(const pcl::PointXYZ& pt) {
	return pt.getVector3fMap();
}

template <>
inline Eigen::Matrix<float, 3, 1> ToEigen<float, 3, pcl::PointXYZI>(const pcl::PointXYZI& pt) {
	return pt.getVector3fMap();
}

template <>
inline Eigen::Matrix<float, 3, 1> ToEigen<float, 3, pcl::PointXYZINormal>(const pcl::PointXYZINormal& pt) {
	return pt.getVector3fMap();
}

template <typename PointT, int dim = 3>
class IVoxNode {
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

	struct DistPoint;

	IVoxNode() = default;
	IVoxNode(const PointT& center, const float& side_length) {}  /// same with phc

	void InsertPoint(const PointT& pt);

	inline bool Empty() const;

	inline std::size_t Size() const;

	inline PointT GetPoint(const std::size_t idx) const;

	int KNNPointByCondition(std::vector<DistPoint>& dis_points, const PointT& point, const int& K,
													const double& max_range);

private:
	std::vector<PointT> points_;
};

template <typename PointT, int dim>
struct IVoxNode<PointT, dim>::DistPoint {
	double dist = 0;
	IVoxNode* node = nullptr;
	int idx = 0;

	DistPoint() = default;
	DistPoint(const double d, IVoxNode* n, const int i) : dist(d), node(n), idx(i) {}

	PointT Get() { return node->GetPoint(idx); }

	inline bool operator()(const DistPoint& p1, const DistPoint& p2) { return p1.dist < p2.dist; }

	inline bool operator<(const DistPoint& rhs) { return dist < rhs.dist; }
};

template <typename PointT, int dim>
void IVoxNode<PointT, dim>::InsertPoint(const PointT& pt) {
	points_.template emplace_back(pt);
}

template <typename PointT, int dim>
bool IVoxNode<PointT, dim>::Empty() const {
	return points_.empty();
}

template <typename PointT, int dim>
std::size_t IVoxNode<PointT, dim>::Size() const {
	return points_.size();
}

template <typename PointT, int dim>
PointT IVoxNode<PointT, dim>::GetPoint(const std::size_t idx) const {
	return points_[idx];
}

template <typename PointT, int dim>
int IVoxNode<PointT, dim>::KNNPointByCondition(std::vector<DistPoint>& dis_points, const PointT& point, const int& K,
                                               const double& max_range) {
	std::size_t old_size = dis_points.size();
	for (const auto& pt : points_) {
		double d = distance2(pt, point);
		if (d < max_range * max_range) {
			dis_points.template emplace_back(DistPoint(d, this, &pt - points_.data()));
		}
	}

	// sort by distance
	if (old_size + K >= dis_points.size()) {
	} else {
		std::nth_element(dis_points.begin() + old_size, dis_points.begin() + old_size + K - 1, dis_points.end());
		dis_points.resize(old_size + K);
	}

	return dis_points.size();
}


template <int dim = 3, typename PointType = pcl::PointXYZ>
class IVox {
public:
	typedef std::shared_ptr<IVox> Ptr;
	using KeyType = Eigen::Matrix<int, dim, 1>;
	using PtType = Eigen::Matrix<float, dim, 1>;
	using NodeType = IVoxNode<PointType, dim>;
	using PointVector = std::vector<PointType, Eigen::aligned_allocator<PointType>>;
	using DistPoint = typename NodeType::DistPoint;

	enum class NearbyType {
		CENTER = 1,
		NEARBY6,
		NEARBY18,
		NEARBY26,
	};

	struct Options {
		float resolution_ = 0.5;                         // ivox resolution
		float inv_resolution_ = 2.0;                     // inverse resolution
		NearbyType nearby_type_ = NearbyType::NEARBY18;  // nearby range
		std::size_t capacity_ = 1000000;                 // capacity
	};

	/**
	 * constructor
	 * @param options  ivox options
	 */
	explicit IVox(Options options) : options_(options) {
		options_.inv_resolution_ = 1.0 / options_.resolution_;
		GenerateNearbyGrids();
	}

	/**
	 * add points
	 * @param points_to_add
	 */
	void AddPoints(const PointVector& points_to_add);

	/// get nn
	bool GetClosestPoint(const PointType& pt, PointType& closest_pt);

	/// get nn with condition
	bool GetClosestPoint(const PointType& pt, PointVector& closest_pt, std::size_t max_num = 5, double max_range = 5.0);

	/// get nn in cloud
	bool GetClosestPoint(const PointVector& cloud, PointVector& closest_cloud);

	/// get number of points
	size_t NumPoints() const;

	/// get number of valid grids
	size_t NumValidGrids() const;

	/// get statistics of the points
	std::vector<float> StatGridPoints() const;

	void reset();

private:
	/// generate the nearby grids according to the given options
	void GenerateNearbyGrids();

	/// position to grid
	KeyType Pos2Grid(const PtType& pt) const;

	Options options_;
	std::unordered_map<KeyType, typename std::list<std::pair<KeyType, NodeType>>::iterator, hash_vec<dim>>
			grids_map_;                                        // voxel hash map
	std::list<std::pair<KeyType, NodeType>> grids_cache_;  // voxel cache
	std::vector<KeyType> nearby_grids_;                    // nearbys
};

template <int dim, typename PointType>
void IVox<dim, PointType>::reset(){
	grids_map_.clear();
	grids_cache_.clear();
}

template <int dim, typename PointType>
bool IVox<dim, PointType>::GetClosestPoint(const PointType& pt, PointType& closest_pt) {
	std::vector<DistPoint> candidates;
	auto key = Pos2Grid(ToEigen<float, dim>(pt));
	std::for_each(nearby_grids_.begin(), nearby_grids_.end(), [&key, &candidates, &pt, this](const KeyType& delta) {
		auto dkey = key + delta;
		auto iter = grids_map_.find(dkey);
		if (iter != grids_map_.end()) {
			DistPoint dist_point;
			bool found = iter->second->second.NNPoint(pt, dist_point);
			if (found) {
				candidates.emplace_back(dist_point);
			}
		}
	});

	if (candidates.empty()) {
		return false;
	}

	auto iter = std::min_element(candidates.begin(), candidates.end());
	closest_pt = iter->Get();
	return true;
}

template <int dim,typename PointType>
bool IVox<dim, PointType>::GetClosestPoint(const PointType& pt, PointVector& closest_pt, std::size_t max_num,
																					 double max_range) {
	std::vector<DistPoint> candidates;
	candidates.reserve(max_num * nearby_grids_.size());

	auto key = Pos2Grid(ToEigen<float, dim>(pt));

	for (const KeyType& delta : nearby_grids_) {
		auto dkey = key + delta;
		auto iter = grids_map_.find(dkey);
		if (iter != grids_map_.end()) {
			iter->second->second.KNNPointByCondition(candidates, pt, max_num, max_range);
		}
	}
	if (candidates.empty()) {
		return false;
	}

	if (candidates.size() <= max_num) {
	} else {
		std::nth_element(candidates.begin(), candidates.begin() + max_num - 1, candidates.end());
		candidates.resize(max_num);
	}
	std::nth_element(candidates.begin(), candidates.begin(), candidates.end());

	closest_pt.clear();
	for (auto& it : candidates) {
		closest_pt.emplace_back(it.Get());
	}
	return closest_pt.empty() == false;
}

template <int dim,typename PointType>
size_t IVox<dim, PointType>::NumValidGrids() const {
	return grids_map_.size();
}

template <int dim, typename PointType>
void IVox<dim, PointType>::GenerateNearbyGrids() {
	if (options_.nearby_type_ == NearbyType::CENTER) {
		nearby_grids_.emplace_back(KeyType::Zero());
	} else if (options_.nearby_type_ == NearbyType::NEARBY6) {
		nearby_grids_ = {KeyType(0, 0, 0),  KeyType(-1, 0, 0), KeyType(1, 0, 0), KeyType(0, 1, 0),
											KeyType(0, -1, 0), KeyType(0, 0, -1), KeyType(0, 0, 1)};
	} else if (options_.nearby_type_ == NearbyType::NEARBY18) {
		nearby_grids_ = {KeyType(0, 0, 0),  KeyType(-1, 0, 0), KeyType(1, 0, 0),   KeyType(0, 1, 0),
											KeyType(0, -1, 0), KeyType(0, 0, -1), KeyType(0, 0, 1),   KeyType(1, 1, 0),
											KeyType(-1, 1, 0), KeyType(1, -1, 0), KeyType(-1, -1, 0), KeyType(1, 0, 1),
											KeyType(-1, 0, 1), KeyType(1, 0, -1), KeyType(-1, 0, -1), KeyType(0, 1, 1),
											KeyType(0, -1, 1), KeyType(0, 1, -1), KeyType(0, -1, -1)};
	} else if (options_.nearby_type_ == NearbyType::NEARBY26) {
		nearby_grids_ = {KeyType(0, 0, 0),   KeyType(-1, 0, 0),  KeyType(1, 0, 0),   KeyType(0, 1, 0),
											KeyType(0, -1, 0),  KeyType(0, 0, -1),  KeyType(0, 0, 1),   KeyType(1, 1, 0),
											KeyType(-1, 1, 0),  KeyType(1, -1, 0),  KeyType(-1, -1, 0), KeyType(1, 0, 1),
											KeyType(-1, 0, 1),  KeyType(1, 0, -1),  KeyType(-1, 0, -1), KeyType(0, 1, 1),
											KeyType(0, -1, 1),  KeyType(0, 1, -1),  KeyType(0, -1, -1), KeyType(1, 1, 1),
											KeyType(-1, 1, 1),  KeyType(1, -1, 1),  KeyType(1, 1, -1),  KeyType(-1, -1, 1),
											KeyType(-1, 1, -1), KeyType(1, -1, -1), KeyType(-1, -1, -1)};
	} else {
		// LOG(ERROR) << "Unknown nearby_type!";
	}
}

template <int dim, typename PointType>
bool IVox<dim, PointType>::GetClosestPoint(const PointVector& cloud, PointVector& closest_cloud) {
    std::vector<size_t> index(cloud.size());
    for (int i = 0; i < cloud.size(); ++i) {
			index[i] = i;
    }
    closest_cloud.resize(cloud.size());

    std::for_each(std::execution::par_unseq, index.begin(), index.end(), [&cloud, &closest_cloud, this](size_t idx) {
			PointType pt;
			if (GetClosestPoint(cloud[idx], pt)) {
				closest_cloud[idx] = pt;
			} else {
				closest_cloud[idx] = PointType();
			}
    });
    return true;
}

template <int dim, typename PointType>
void IVox<dim, PointType>::AddPoints(const PointVector& points_to_add) {
	std::for_each(std::execution::unseq, points_to_add.begin(), points_to_add.end(), [this](const auto& pt) {
		auto key = Pos2Grid(ToEigen<float, dim>(pt));

		auto iter = grids_map_.find(key);
		if (iter == grids_map_.end()) {
			PointType center;
			center.getVector3fMap() = key.template cast<float>() * options_.resolution_;

			grids_cache_.push_front({key, NodeType(center, options_.resolution_)});
			grids_map_.insert({key, grids_cache_.begin()});

			grids_cache_.front().second.InsertPoint(pt);

			if (grids_map_.size() >= options_.capacity_) {
				grids_map_.erase(grids_cache_.back().first);
				grids_cache_.pop_back();
			}
		} else {
			iter->second->second.InsertPoint(pt);
			grids_cache_.splice(grids_cache_.begin(), grids_cache_, iter->second);
			grids_map_[key] = grids_cache_.begin();
		}
	});
}

template <int dim, typename PointType>
Eigen::Matrix<int, dim, 1> IVox<dim, PointType>::Pos2Grid(const IVox::PtType& pt) const {
	return (pt * options_.inv_resolution_).array().round().template cast<int>();
}

template <int dim, typename PointType>
std::vector<float> IVox<dim, PointType>::StatGridPoints() const {
	int num = grids_cache_.size(), valid_num = 0, max = 0, min = 100000000;
	int sum = 0, sum_square = 0;
	for (auto& it : grids_cache_) {
		int s = it.second.Size();
		valid_num += s > 0;
		max = s > max ? s : max;
		min = s < min ? s : min;
		sum += s;
		sum_square += s * s;
	}
	float ave = float(sum) / num;
	float stddev = num > 1 ? sqrt((float(sum_square) - num * ave * ave) / (num - 1)) : 0;
	return std::vector<float>{valid_num, ave, max, min, stddev};
}

}

#endif
