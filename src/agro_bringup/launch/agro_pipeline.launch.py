import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, LoadComposableNodes, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    bringup_share = get_package_share_directory("agro_bringup")
    rviz_config = os.path.join(bringup_share, "config", "agro_demo.rviz")
    urdf_path = os.path.join(bringup_share, "urdf", "scout_rover.urdf")

    with open(urdf_path, "r", encoding="utf-8") as urdf_file:
        robot_description = urdf_file.read()

    disease_model_path = LaunchConfiguration("disease_model_path")
    disease_classes_path = LaunchConfiguration("disease_classes_path")
    weed_model_path = LaunchConfiguration("weed_model_path")
    weed_classes_path = LaunchConfiguration("weed_classes_path")
    enable_weed_detector = LaunchConfiguration("enable_weed_detector")
    input_size = LaunchConfiguration("input_size")
    confidence_threshold = LaunchConfiguration("confidence_threshold")
    use_gpu = LaunchConfiguration("use_gpu")
    use_rviz = LaunchConfiguration("use_rviz")

    # Multi-threaded container running both ONNX Runtime detectors in parallel
    perception_container = ComposableNodeContainer(
        name="agro_perception_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        composable_node_descriptions=[
            ComposableNode(
                package="agro_perception",
                plugin="agro_perception::YoloDetectorNode",
                name="disease_detector_node",
                parameters=[
                    {
                        "model_path": disease_model_path,
                        "classes_path": disease_classes_path,
                        "target_type": "pest",
                        "input_size": ParameterValue(input_size, value_type=int),
                        "confidence_threshold": ParameterValue(confidence_threshold, value_type=float),
                        "use_gpu": ParameterValue(use_gpu, value_type=bool),
                        "lateral_offset": 1.0,
                        "target_z": 0.8,
                        "intra_op_threads": 2,
                    }
                ],
                remappings=[
                    ("image_raw", "/camera/canopy/image_raw"),
                    ("field_alert", "/agro/pest_alert"),
                    ("debug_image", "/agro/pest_debug_image"),
                ],
                extra_arguments=[{"use_intra_process_comms": True}],
            )
        ],
        output="screen",
    )

    # Second detector instance (ground weeds), loaded conditionally into the same container
    load_weed_detector = LoadComposableNodes(
        target_container="agro_perception_container",
        condition=IfCondition(enable_weed_detector),
        composable_node_descriptions=[
            ComposableNode(
                package="agro_perception",
                plugin="agro_perception::YoloDetectorNode",
                name="weed_detector_node",
                parameters=[
                    {
                        "model_path": weed_model_path,
                        "classes_path": weed_classes_path,
                        "target_type": "weed",
                        "input_size": ParameterValue(input_size, value_type=int),
                        "confidence_threshold": ParameterValue(confidence_threshold, value_type=float),
                        "use_gpu": ParameterValue(use_gpu, value_type=bool),
                        "lateral_offset": 0.0,
                        "target_z": 0.05,
                        "intra_op_threads": 2,
                    }
                ],
                remappings=[
                    ("image_raw", "/camera/ground/image_raw"),
                    ("field_alert", "/agro/weed_alert"),
                    ("debug_image", "/agro/weed_debug_image"),
                ],
                extra_arguments=[{"use_intra_process_comms": True}],
            )
        ],
    )

    # Publishes Scout Rover 3D model (/robot_description) and static camera TFs from URDF
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="scout_state_publisher",
        parameters=[{"robot_description": robot_description}],
        output="screen",
    )

    coordinator_node = Node(
        package="agro_coordinator",
        executable="task_allocator_node",
        name="task_allocator_node",
        output="screen",
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config],
        condition=IfCondition(use_rviz),
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "disease_model_path",
                default_value="/ros2_ws/models/diseases_yolov8s.onnx",
                description="Path to canopy/fruit disease YOLOv8 ONNX model.",
            ),
            DeclareLaunchArgument(
                "disease_classes_path",
                default_value="/ros2_ws/config/classes_diseases.yaml",
                description="Path to disease class names YAML.",
            ),
            DeclareLaunchArgument(
                "weed_model_path",
                default_value="/ros2_ws/models/weeds_yolov8s.onnx",
                description="Path to ground weed YOLOv8 ONNX model.",
            ),
            DeclareLaunchArgument(
                "weed_classes_path",
                default_value="/ros2_ws/config/classes_weeds.yaml",
                description="Path to weed class names YAML.",
            ),
            DeclareLaunchArgument(
                "enable_weed_detector",
                default_value="true",
                description="Load the ground weed detector instance in the container.",
            ),
            DeclareLaunchArgument("input_size", default_value="416"),
            DeclareLaunchArgument("confidence_threshold", default_value="0.5"),
            DeclareLaunchArgument("use_gpu", default_value="false"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            robot_state_publisher,
            perception_container,
            load_weed_detector,
            coordinator_node,
            rviz_node,
        ]
    )
