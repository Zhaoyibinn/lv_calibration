cmake_minimum_required(VERSION 3.5)
project(lv_calibration)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-O3 -Wall -Wextra -Wpedantic)
add_definitions(-DROOT=\"${CMAKE_CURRENT_SOURCE_DIR}/\")

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(message_filters REQUIRED)
find_package(livox_ros_driver2 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io registration visualization kdtree filters segmentation)
find_package(OpenCV 4 REQUIRED)
find_package(TBB REQUIRED)

include_directories(
  include
  ${PCL_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)

link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

set(ROS_DEPS
  rclcpp
  sensor_msgs
  cv_bridge
  pcl_conversions
  message_filters
  livox_ros_driver2
)

function(add_lv_node target source)
  add_executable(${target} ${source})
  ament_target_dependencies(${target} ${ROS_DEPS})
  target_link_libraries(${target}
    ${PCL_LIBRARIES}
    ${OpenCV_LIBRARIES}
    TBB::tbb
  )
  install(TARGETS ${target}
    DESTINATION lib/${PROJECT_NAME}
  )
endfunction()

add_lv_node(data_collect src/data_collect.cpp)
add_lv_node(test_lv src/test_lv.cpp)
add_lv_node(lv_calibration5 src/lv_calibration6.cpp)
add_lv_node(rgbd_lidar_registration src/rgbd_lidar_registration.cpp)

install(
  DIRECTORY launch rviz config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
