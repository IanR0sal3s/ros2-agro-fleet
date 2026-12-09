#ifndef AGRO_PERCEPTION__YOLO_DETECTOR_NODE_HPP_
#define AGRO_PERCEPTION__YOLO_DETECTOR_NODE_HPP_

#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "agro_interfaces/msg/field_alert.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace agro_perception
{

struct Detection
{
  int class_id;
  float confidence;
  cv::Rect box;
  bool is_healthy;
};

struct LetterboxInfo
{
  cv::Mat image;
  float scale;
  int pad_x;
  int pad_y;
};

class YoloDetectorNode : public rclcpp::Node
{
public:
  explicit YoloDetectorNode(const rclcpp::NodeOptions & options);

private:
  void loadClasses(const std::string & classes_path);
  void loadModel(const std::string & model_path, bool use_gpu, int intra_op_threads);

  LetterboxInfo letterbox(const cv::Mat & src) const;
  std::vector<Detection> runInference(const cv::Mat & frame);

  void odomCallback(const nav_msgs::msg::Odometry::ConstSharedPtr msg);
  void imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg);

  Ort::Env ort_env_{ORT_LOGGING_LEVEL_WARNING, "agro_perception"};
  std::unique_ptr<Ort::Session> ort_session_;
  std::string input_name_;
  std::string output_name_;
  std::vector<std::string> class_names_;
  std::unordered_set<std::string> healthy_classes_;

  std::string target_type_{"pest"};
  int input_size_{416};
  float conf_threshold_{0.5f};
  float nms_threshold_{0.45f};
  double lateral_offset_{1.0};
  double target_z_{0.8};

  std::mutex odom_mutex_;
  geometry_msgs::msg::Point latest_robot_pos_;
  bool has_odom_{false};

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Publisher<agro_interfaces::msg::FieldAlert>::SharedPtr alert_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
};

}  // namespace agro_perception

#endif  // AGRO_PERCEPTION__YOLO_DETECTOR_NODE_HPP_
