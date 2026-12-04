from dataclasses import dataclass, field
import json
import math
from typing import List

from agro_interfaces.msg import PestAlert
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray


@dataclass
class SprayerRobot:
    name: str
    x: float
    y: float
    color_rgb: tuple
    assigned_tasks: List[int] = field(default_factory=list)


@dataclass
class SprayTask:
    task_id: int
    pest_class: str
    confidence: float
    x: float
    y: float
    z: float
    assigned_robot: str


class TaskAllocatorNode(Node):
    def __init__(self) -> None:
        super().__init__("task_allocator_node")

        self.dedup_radius = float(self.declare_parameter("dedup_radius_m", 1.5).value)

        self.robots: List[SprayerRobot] = [
            SprayerRobot("robot_sprayer_1", x=0.0, y=-2.0, color_rgb=(0.1, 0.5, 1.0)),
            SprayerRobot("robot_sprayer_2", x=25.0, y=-2.0, color_rgb=(1.0, 0.6, 0.0)),
        ]
        self.tasks: List[SprayTask] = []

        self.alert_sub = self.create_subscription(
            PestAlert, "/agro/pest_alert", self.alert_callback, 10
        )
        self.status_pub = self.create_publisher(String, "/agro/fleet_status", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/agro/task_markers", 10)

        self.marker_timer = self.create_timer(1.0, self.publish_markers)

        self.get_logger().info(
            f"TaskAllocatorNode ready | fleet={[r.name for r in self.robots]} | "
            f"dedup_radius={self.dedup_radius:.2f}m"
        )

    def alert_callback(self, msg: PestAlert) -> None:
        x = msg.estimated_position.x
        y = msg.estimated_position.y
        z = msg.estimated_position.z

        for existing in self.tasks:
            if math.hypot(x - existing.x, y - existing.y) < self.dedup_radius:
                return

        robot = min(self.robots, key=lambda r: math.hypot(x - r.x, y - r.y))
        task_id = len(self.tasks) + 1
        task = SprayTask(
            task_id=task_id,
            pest_class=msg.pest_class,
            confidence=msg.confidence,
            x=x,
            y=y,
            z=z,
            assigned_robot=robot.name,
        )
        self.tasks.append(task)
        robot.assigned_tasks.append(task_id)

        self.get_logger().info(
            f"Task #{task_id} ASSIGNED -> {robot.name} | "
            f"{task.pest_class} ({task.confidence * 100:.1f}%) at ({x:.1f}, {y:.1f})"
        )

        self.publish_status()
        self.publish_markers()

    def publish_status(self) -> None:
        payload = {
            "total_tasks": len(self.tasks),
            "fleet": {
                r.name: {"position": [r.x, r.y], "assigned_tasks": r.assigned_tasks}
                for r in self.robots
            },
        }
        out = String()
        out.data = json.dumps(payload)
        self.status_pub.publish(out)

    def publish_markers(self) -> None:
        now = self.get_clock().now().to_msg()
        markers = MarkerArray()

        for idx, robot in enumerate(self.robots):
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = now
            m.ns = "sprayer_robots"
            m.id = idx
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = robot.x
            m.pose.position.y = robot.y
            m.pose.position.z = 0.25
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = 0.8, 0.5, 0.5
            m.color.r, m.color.g, m.color.b, m.color.a = (*robot.color_rgb, 1.0)
            markers.markers.append(m)

            label = Marker()
            label.header.frame_id = "map"
            label.header.stamp = now
            label.ns = "robot_labels"
            label.id = idx
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = robot.x
            label.pose.position.y = robot.y
            label.pose.position.z = 0.9
            label.scale.z = 0.45
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            label.text = f"{robot.name} ({len(robot.assigned_tasks)})"
            markers.markers.append(label)

        robot_colors = {r.name: r.color_rgb for r in self.robots}
        for task in self.tasks:
            sphere = Marker()
            sphere.header.frame_id = "map"
            sphere.header.stamp = now
            sphere.ns = "pest_tasks"
            sphere.id = task.task_id
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x = task.x
            sphere.pose.position.y = task.y
            sphere.pose.position.z = task.z
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.45
            r, g, b = robot_colors[task.assigned_robot]
            sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = (r, g, b, 0.95)
            markers.markers.append(sphere)

            text = Marker()
            text.header.frame_id = "map"
            text.header.stamp = now
            text.ns = "task_labels"
            text.id = task.task_id
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position.x = task.x
            text.pose.position.y = task.y
            text.pose.position.z = task.z + 0.55
            text.scale.z = 0.35
            text.color.r = text.color.g = text.color.b = text.color.a = 1.0
            text.text = f"#{task.task_id} {task.pest_class}"
            markers.markers.append(text)

        self.marker_pub.publish(markers)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TaskAllocatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
