import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def generate_launch_description() -> LaunchDescription:
    bringup_share = get_package_share_directory("agro_bringup")
    rviz_config = os.path.join(bringup_share, "config", "agro_demo.rviz")

    model_path = LaunchConfiguration("model_path")
    classes_path = LaunchConfiguration("classes_path")
    confidence_threshold = LaunchConfiguration("confidence_threshold")
    use_gpu = LaunchConfiguration("use_gpu")
    use_rviz = LaunchConfiguration("use_rviz")

    perception_container = ComposableNodeContainer(
        name="agro_perception_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container",
        composable_node_descriptions=[
            ComposableNode(
                package="agro_perception",
                plugin="agro_perception::PestDetectorNode",
                name="pest_detector_node",
                parameters=[
                    {
                        "model_path": model_path,
                        "classes_path": classes_path,
                        "confidence_threshold": confidence_threshold,
                        "use_gpu": use_gpu,
                    }
                ],
                extra_arguments=[{"use_intra_process_comms": True}],
            )
        ],
        output="screen",
    )

    camera_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="camera_static_tf",
        arguments=["--x", "0.3", "--y", "0.0", "--z", "0.6", "--frame-id", "base_link", "--child-frame-id", "camera_link"],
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
            DeclareLaunchArgument("model_path", default_value="/ros2_ws/models/plantdoc_yolov8n.onnx"),
            DeclareLaunchArgument("classes_path", default_value="/ros2_ws/config/classes_plantdoc.yaml"),
            DeclareLaunchArgument("confidence_threshold", default_value="0.5"),
            DeclareLaunchArgument("use_gpu", default_value="false"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            perception_container,
            camera_tf,
            coordinator_node,
            rviz_node,
        ]
    )
