from dataclasses import dataclass
from enum import Enum
import json
import math
from typing import List, Optional

from agro_interfaces.msg import PestAlert
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray


class TaskState(str, Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"


class RobotState(str, Enum):
    IDLE = "IDLE"
    MOVING = "MOVING"
    SPRAYING = "SPRAYING"


@dataclass
class SprayerRobot:
    name: str
    short_tag: str
    x: float
    y: float
    yaw: float
    color_rgb: tuple
    state: RobotState = RobotState.IDLE
    current_task_id: Optional[int] = None
    spray_remaining_s: float = 0.0
    completed_count: int = 0


@dataclass
class SprayTask:
    task_id: int
    pest_class: str
    confidence: float
    x: float
    y: float
    z: float
    state: TaskState = TaskState.PENDING
    assigned_robot: Optional[str] = None


class TaskAllocatorNode(Node):
    def __init__(self) -> None:
        super().__init__("task_allocator_node")

        self.dedup_radius = float(self.declare_parameter("dedup_radius_m", 1.5).value)
        self.robot_speed = float(self.declare_parameter("robot_speed_mps", 2.5).value)
        self.spray_duration = float(self.declare_parameter("spray_duration_s", 2.0).value)
        self.sim_dt = 0.1

        self.robots: List[SprayerRobot] = [
            SprayerRobot("robot_sprayer_1", "R1", x=0.0, y=-2.0, yaw=0.0, color_rgb=(0.1, 0.5, 1.0)),
            SprayerRobot("robot_sprayer_2", "R2", x=25.0, y=-2.0, yaw=0.0, color_rgb=(1.0, 0.55, 0.0)),
        ]
        self.tasks: List[SprayTask] = []

        self.alert_sub = self.create_subscription(
            PestAlert, "/agro/pest_alert", self.alert_callback, 10
        )
        self.status_pub = self.create_publisher(String, "/agro/fleet_status", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/agro/task_markers", 10)

        self.sim_timer = self.create_timer(self.sim_dt, self.step_simulation)

        self.get_logger().info(
            f"TaskAllocatorNode ready | fleet={[r.name for r in self.robots]} | "
            f"dedup={self.dedup_radius:.1f}m | speed={self.robot_speed:.1f}m/s"
        )

    def alert_callback(self, msg: PestAlert) -> None:
        x = msg.estimated_position.x
        y = msg.estimated_position.y
        z = msg.estimated_position.z

        for existing in self.tasks:
            if math.hypot(x - existing.x, y - existing.y) < self.dedup_radius:
                return

        task = SprayTask(
            task_id=len(self.tasks) + 1,
            pest_class=msg.pest_class,
            confidence=msg.confidence,
            x=x,
            y=y,
            z=z,
        )
        self.tasks.append(task)
        self.get_logger().info(
            f"Task #{task.task_id} QUEUED | {task.pest_class} ({task.confidence * 100:.1f}%) at ({x:.1f}, {y:.1f})"
        )

        self.dispatch_pending_tasks()
        self.publish_status()

    def dispatch_pending_tasks(self) -> None:
        for robot in self.robots:
            if robot.state != RobotState.IDLE:
                continue

            pending = [t for t in self.tasks if t.state == TaskState.PENDING]
            if not pending:
                break

            nearest = min(pending, key=lambda t: math.hypot(t.x - robot.x, t.y - robot.y))
            nearest.state = TaskState.IN_PROGRESS
            nearest.assigned_robot = robot.name
            robot.state = RobotState.MOVING
            robot.current_task_id = nearest.task_id

            self.get_logger().info(
                f"Task #{nearest.task_id} ASSIGNED -> {robot.name} | {nearest.pest_class} at ({nearest.x:.1f}, {nearest.y:.1f})"
            )

    def step_simulation(self) -> None:
        status_changed = False
        task_by_id = {t.task_id: t for t in self.tasks}

        for robot in self.robots:
            if robot.state == RobotState.MOVING and robot.current_task_id is not None:
                task = task_by_id[robot.current_task_id]
                dx = task.x - robot.x
                dy = task.y - robot.y
                dist = math.hypot(dx, dy)
                step = self.robot_speed * self.sim_dt

                if dist <= step:
                    robot.x, robot.y = task.x, task.y
                    robot.state = RobotState.SPRAYING
                    robot.spray_remaining_s = self.spray_duration
                    status_changed = True
                    self.get_logger().info(f"{robot.name} SPRAYING Task #{task.task_id} ({task.pest_class})")
                else:
                    robot.yaw = math.atan2(dy, dx)
                    robot.x += (dx / dist) * step
                    robot.y += (dy / dist) * step

            elif robot.state == RobotState.SPRAYING and robot.current_task_id is not None:
                robot.spray_remaining_s -= self.sim_dt
                if robot.spray_remaining_s <= 0.0:
                    task = task_by_id[robot.current_task_id]
                    task.state = TaskState.COMPLETED
                    robot.completed_count += 1
                    robot.state = RobotState.IDLE
                    robot.current_task_id = None
                    status_changed = True
                    self.get_logger().info(f"Task #{task.task_id} COMPLETED by {robot.name}")

        if status_changed:
            self.dispatch_pending_tasks()
            self.publish_status()

        self.publish_markers()

    def publish_status(self) -> None:
        payload = {
            "tasks": {
                "total": len(self.tasks),
                "pending": sum(1 for t in self.tasks if t.state == TaskState.PENDING),
                "in_progress": sum(1 for t in self.tasks if t.state == TaskState.IN_PROGRESS),
                "completed": sum(1 for t in self.tasks if t.state == TaskState.COMPLETED),
            },
            "fleet": {
                r.name: {
                    "state": r.state.value,
                    "position": [round(r.x, 2), round(r.y, 2)],
                    "current_task": r.current_task_id,
                    "completed": r.completed_count,
                }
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
            m.pose.orientation.z = math.sin(robot.yaw * 0.5)
            m.pose.orientation.w = math.cos(robot.yaw * 0.5)
            m.scale.x, m.scale.y, m.scale.z = 0.9, 0.55, 0.45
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
            label.pose.position.z = 0.95
            label.scale.z = 0.45
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            task_suffix = f" #{robot.current_task_id}" if robot.current_task_id else ""
            label.text = f"{robot.short_tag} [{robot.state.value}{task_suffix}] ({robot.completed_count})"
            markers.markers.append(label)

        robot_by_name = {r.name: r for r in self.robots}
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

            if task.state == TaskState.COMPLETED:
                rgb = (0.15, 0.85, 0.25)
                tag = f"#{task.task_id} OK"
            elif task.state == TaskState.IN_PROGRESS and task.assigned_robot in robot_by_name:
                robot = robot_by_name[task.assigned_robot]
                rgb = robot.color_rgb
                tag = f"#{task.task_id} [{robot.short_tag}]"
            else:
                rgb = (1.0, 0.85, 0.1)
                tag = f"#{task.task_id}"

            sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = (*rgb, 0.95)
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
            text.text = tag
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
