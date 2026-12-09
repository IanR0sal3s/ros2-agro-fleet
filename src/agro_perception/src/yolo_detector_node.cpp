#include "agro_perception/yolo_detector_node.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <yaml-cpp/yaml.h>

namespace agro_perception
{

YoloDetectorNode::YoloDetectorNode(const rclcpp::NodeOptions & options)
: Node("yolo_detector_node", options)
{
  const auto model_path = this->declare_parameter<std::string>(
    "model_path", "/ros2_ws/models/diseases_yolov8s.onnx");
  const auto classes_path = this->declare_parameter<std::string>(
    "classes_path", "/ros2_ws/config/classes_diseases.yaml");
  target_type_ = this->declare_parameter<std::string>("target_type", "pest");
  input_size_ = this->declare_parameter<int>("input_size", 416);
  conf_threshold_ = static_cast<float>(this->declare_parameter<double>("confidence_threshold", 0.5));
  nms_threshold_ = static_cast<float>(this->declare_parameter<double>("nms_threshold", 0.45));
  const bool use_gpu = this->declare_parameter<bool>("use_gpu", false);
  const int intra_op_threads = this->declare_parameter<int>("intra_op_threads", 2);
  lateral_offset_ = this->declare_parameter<double>("lateral_offset", 1.0);
  target_z_ = this->declare_parameter<double>("target_z", 0.8);

  loadClasses(classes_path);
  loadModel(model_path, use_gpu, intra_op_threads);

  // Relative topic names so launch files can cleanly remap multiple instances
  alert_pub_ = this->create_publisher<agro_interfaces::msg::FieldAlert>("field_alert", 10);
  debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>("debug_image", 10);

  odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
    "/odom", 10,
    std::bind(&YoloDetectorNode::odomCallback, this, std::placeholders::_1));

  image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
    "image_raw", rclcpp::SensorDataQoS(),
    std::bind(&YoloDetectorNode::imageCallback, this, std::placeholders::_1));

  RCLCPP_INFO(
    this->get_logger(),
    "YoloDetectorNode [%s] ready | type=%s | model=%s | classes=%zu (%zu healthy) | imgsz=%d | conf=%.2f",
    this->get_name(), target_type_.c_str(), model_path.c_str(),
    class_names_.size(), healthy_classes_.size(), input_size_, conf_threshold_);
}

void YoloDetectorNode::loadClasses(const std::string & classes_path)
{
  const YAML::Node config = YAML::LoadFile(classes_path);
  if (!config["classes"] || !config["classes"].IsSequence()) {
    throw std::runtime_error("Missing 'classes' list in " + classes_path);
  }

  class_names_.clear();
  for (const auto & item : config["classes"]) {
    class_names_.push_back(item.as<std::string>());
  }

  healthy_classes_.clear();
  if (config["healthy_classes"] && config["healthy_classes"].IsSequence()) {
    for (const auto & item : config["healthy_classes"]) {
      healthy_classes_.insert(item.as<std::string>());
    }
  }
}

void YoloDetectorNode::loadModel(
  const std::string & model_path, bool use_gpu, int intra_op_threads)
{
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(std::max(1, intra_op_threads));
  session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

  if (use_gpu) {
    RCLCPP_WARN(
      this->get_logger(),
      "use_gpu=true requested, but this ONNX Runtime build is CPU-only. Falling back to CPU.");
  }

  ort_session_ = std::make_unique<Ort::Session>(ort_env_, model_path.c_str(), session_options);

  Ort::AllocatorWithDefaultOptions allocator;
  input_name_ = ort_session_->GetInputNameAllocated(0, allocator).get();
  output_name_ = ort_session_->GetOutputNameAllocated(0, allocator).get();

  RCLCPP_INFO(
    this->get_logger(), "ONNX Runtime session ready (CPU, %d threads) | in=%s | out=%s",
    std::max(1, intra_op_threads), input_name_.c_str(), output_name_.c_str());
}

LetterboxInfo YoloDetectorNode::letterbox(const cv::Mat & src) const
{
  const float scale = std::min(
    static_cast<float>(input_size_) / static_cast<float>(src.cols),
    static_cast<float>(input_size_) / static_cast<float>(src.rows));

  const int new_w = static_cast<int>(std::round(src.cols * scale));
  const int new_h = static_cast<int>(std::round(src.rows * scale));

  cv::Mat resized;
  if (new_w == src.cols && new_h == src.rows) {
    resized = src;
  } else {
    cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
  }

  const int pad_x = (input_size_ - new_w) / 2;
  const int pad_y = (input_size_ - new_h) / 2;

  cv::Mat padded(input_size_, input_size_, src.type(), cv::Scalar(114, 114, 114));
  resized.copyTo(padded(cv::Rect(pad_x, pad_y, new_w, new_h)));

  return {padded, scale, pad_x, pad_y};
}

std::vector<Detection> YoloDetectorNode::runInference(const cv::Mat & frame)
{
  const LetterboxInfo lb = letterbox(frame);

  cv::Mat blob = cv::dnn::blobFromImage(
    lb.image, 1.0 / 255.0, cv::Size(input_size_, input_size_), cv::Scalar(), true, false);

  const std::array<int64_t, 4> input_shape{1, 3, input_size_, input_size_};
  const Ort::MemoryInfo memory_info =
    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
    memory_info, blob.ptr<float>(), static_cast<size_t>(blob.total()),
    input_shape.data(), input_shape.size());

  const char * input_names[] = {input_name_.c_str()};
  const char * output_names[] = {output_name_.c_str()};
  auto outputs = ort_session_->Run(
    Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

  if (outputs.empty()) {
    return {};
  }

  // YOLOv8 output tensor: [1, 4 + num_classes, num_anchors] -> transpose to [num_anchors, 4 + num_classes]
  const auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
  const int channels = static_cast<int>(out_shape[1]);
  const int anchors = static_cast<int>(out_shape[2]);
  const int num_classes = channels - 4;
  float * out_data = outputs[0].GetTensorMutableData<float>();

  cv::Mat mat_2d(channels, anchors, CV_32F, out_data);
  cv::Mat preds;
  cv::transpose(mat_2d, preds);

  std::vector<cv::Rect> boxes;
  std::vector<float> confidences;
  std::vector<int> class_ids;

  for (int i = 0; i < preds.rows; ++i) {
    const float * row = preds.ptr<float>(i);
    cv::Mat scores(1, num_classes, CV_32F, const_cast<float *>(row + 4));

    cv::Point class_loc;
    double max_score = 0.0;
    cv::minMaxLoc(scores, nullptr, &max_score, nullptr, &class_loc);

    if (static_cast<float>(max_score) < conf_threshold_) {
      continue;
    }

    const float cx = (row[0] - lb.pad_x) / lb.scale;
    const float cy = (row[1] - lb.pad_y) / lb.scale;
    const float w = row[2] / lb.scale;
    const float h = row[3] / lb.scale;

    const int left = std::clamp(static_cast<int>(std::round(cx - 0.5f * w)), 0, frame.cols - 1);
    const int top = std::clamp(static_cast<int>(std::round(cy - 0.5f * h)), 0, frame.rows - 1);
    const int width = std::clamp(static_cast<int>(std::round(w)), 1, frame.cols - left);
    const int height = std::clamp(static_cast<int>(std::round(h)), 1, frame.rows - top);

    boxes.emplace_back(left, top, width, height);
    confidences.push_back(static_cast<float>(max_score));
    class_ids.push_back(class_loc.x);
  }

  std::vector<int> nms_indices;
  cv::dnn::NMSBoxes(boxes, confidences, conf_threshold_, nms_threshold_, nms_indices);

  std::vector<Detection> detections;
  detections.reserve(nms_indices.size());
  for (int idx : nms_indices) {
    const int cid = class_ids[idx];
    const bool healthy = (cid >= 0 && static_cast<size_t>(cid) < class_names_.size()) &&
      (healthy_classes_.count(class_names_[cid]) > 0);
    detections.push_back({cid, confidences[idx], boxes[idx], healthy});
  }

  return detections;
}

void YoloDetectorNode::odomCallback(const nav_msgs::msg::Odometry::ConstSharedPtr msg)
{
  std::lock_guard<std::mutex> lock(odom_mutex_);
  latest_robot_pos_ = msg->pose.pose.position;
  has_odom_ = true;
}

void YoloDetectorNode::imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg)
{
  cv_bridge::CvImageConstPtr cv_ptr;
  try {
    cv_ptr = cv_bridge::toCvShare(msg, "bgr8");
  } catch (const cv_bridge::Exception & e) {
    RCLCPP_ERROR(this->get_logger(), "cv_bridge conversion failed: %s", e.what());
    return;
  }

  const auto detections = runInference(cv_ptr->image);

  geometry_msgs::msg::Point robot_pos;
  {
    std::lock_guard<std::mutex> lock(odom_mutex_);
    robot_pos = latest_robot_pos_;
  }

  for (const auto & det : detections) {
    if (det.is_healthy) {
      continue;
    }

    const std::string class_name =
      (det.class_id >= 0 && static_cast<size_t>(det.class_id) < class_names_.size())
      ? class_names_[det.class_id]
      : ("class_" + std::to_string(det.class_id));

    auto alert = std::make_unique<agro_interfaces::msg::FieldAlert>();
    alert->header.stamp = msg->header.stamp;
    alert->header.frame_id = "map";
    alert->target_type = target_type_;
    alert->class_name = class_name;
    alert->confidence = det.confidence;
    alert->bbox = {
      static_cast<float>(det.box.x),
      static_cast<float>(det.box.y),
      static_cast<float>(det.box.width),
      static_cast<float>(det.box.height)
    };
    alert->estimated_position.x = robot_pos.x;
    alert->estimated_position.y = robot_pos.y + lateral_offset_;
    alert->estimated_position.z = target_z_;

    alert_pub_->publish(std::move(alert));
  }

  // Publish debug image on-demand (checks actual remapped topic automatically)
  if (debug_pub_->get_subscription_count() > 0) {
    cv::Mat debug_frame = cv_ptr->image.clone();
    const cv::Scalar alert_color =
      (target_type_ == "weed") ? cv::Scalar(0, 140, 255) : cv::Scalar(0, 0, 255);

    for (const auto & det : detections) {
      const std::string class_name =
        (det.class_id >= 0 && static_cast<size_t>(det.class_id) < class_names_.size())
        ? class_names_[det.class_id]
        : ("class_" + std::to_string(det.class_id));

      const cv::Scalar color = det.is_healthy ? cv::Scalar(0, 200, 0) : alert_color;
      cv::rectangle(debug_frame, det.box, color, 2);

      const std::string label =
        class_name + " " + std::to_string(static_cast<int>(det.confidence * 100)) + "%";
      const int text_y = std::max(det.box.y - 6, 14);
      cv::putText(
        debug_frame, label, cv::Point(det.box.x, text_y),
        cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv::LINE_AA);
    }

    auto debug_msg = cv_bridge::CvImage(msg->header, "bgr8", debug_frame).toImageMsg();
    debug_pub_->publish(*debug_msg);
  }
}

}  // namespace agro_perception

RCLCPP_COMPONENTS_REGISTER_NODE(agro_perception::YoloDetectorNode)
