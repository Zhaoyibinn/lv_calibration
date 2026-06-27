# 基于棋盘格标定板的雷达-视觉标定
## 采集数据

```
ros2 run lv_calibration data_collect --ros-args --params-file /home/pyh/zyb/slam/catkin_ws/install/lv_calibration/share/lv_calibration/config/cfg_ros2.yaml
```

按```1```保存一组数据时，会在```data/<timestamp>/```下保存```N.png```、```N.pcd```和```N_rgbd.pcd```。其中```N_rgbd.pcd```是由 RealSense RGB 图和对齐到彩色图的深度图计算出的彩色点云。所有的点云都是在livox坐标系下的。

## 标定数据
默认数据在```config/cfg_ros2.yaml```
```
ros2 launch lv_calibration lv_calibration5.launch.py data_path:=/home/pyh/zyb/slam/catkin_ws/src/depd/lv_calibration/data/1782370019 visualize_result:=false
```

## 点云配准修正
基于采集到的```N.pcd```和```N_rgbd.pcd```进一步配准修正外参：
```
ros2 launch lv_calibration rgbd_lidar_registration.launch.py data_path:=/home/pyh/zyb/slam/catkin_ws/src/depd/lv_calibration/data/1782370019 visualize_result:=false
```

配准结果保存在```data/<timestamp>/rgbd_lidar_registration/rgbd_lidar_registration_result.yaml```，把外参再放到```config/cfg_ros2.yaml```即可



## 可视化
看一下对齐的结果
```
ros2 launch lv_calibration test_lv.launch.py
```

运行之后打开rviz，fixed_frame为livox_frame。两个话题分别是/lidar/color和/realsense/color_cloud。理论上是对其的
