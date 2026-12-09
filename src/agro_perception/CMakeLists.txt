cmake_minimum_required(VERSION 3.8)
project(agro_perception)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(agro_interfaces REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(OpenCV REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(onnxruntime_vendor REQUIRED)
find_package(yaml_cpp_vendor REQUIRED)
find_package(yaml-cpp REQUIRED)

add_library(yolo_detector_component SHARED
  src/yolo_detector_node.cpp
)

target_include_directories(yolo_detector_component PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)

ament_target_dependencies(yolo_detector_component
  agro_interfaces
  cv_bridge
  geometry_msgs
  nav_msgs
  rclcpp
  rclcpp_components
  sensor_msgs
)

target_link_libraries(yolo_detector_component
  ${OpenCV_LIBS}
  onnxruntime::onnxruntime
  yaml-cpp::yaml-cpp
)

rclcpp_components_register_node(yolo_detector_component
  PLUGIN "agro_perception::YoloDetectorNode"
  EXECUTABLE yolo_detector_node
)

install(TARGETS yolo_detector_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY include/
  DESTINATION include
)

ament_package()
