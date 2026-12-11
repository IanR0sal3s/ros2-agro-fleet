from dataclasses import dataclass
from enum import Enum
import json
import math
from typing import List, Optional, Tuple

from agro_coordinator.rviz_markers import build_fleet_and_task_markers, build_orchard_scene
from agro_interfaces.msg import FieldAlert
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray


class TaskState(str, Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"


class RobotState(str, Enum):
    IDLE = "IDLE"
    MOVING = "MOVING"
    WORKING = "WORKING"


SPRAYER_COLOR = (0.15, 0.55, 1.0)  # Blue for canopy/fruit sprayers
WEEDER_COLOR = (1.0, 0.52, 0.08)   # Orange for ground weeders


@dataclass
class FleetRobot:
    name: str
    short_tag: str
    capability: str   # "pest" or "weed"
    action_label: str  # "SPRAY" or "WEED"
    x: float
    y: float
    yaw: float
    zone_x_min: float
    zone_x_max: float
    work_y: float
    idle_y: float
    color_rgb: Tuple[float, float, float]
    dimensions_xyz: Tuple[float, float, float]
    state: RobotState = RobotState.IDLE
    current_task_id: Optional[int] = None
    work_remaining_s: float = 0.0
    completed_count: int = 0


@dataclass
class FieldTask:
    task_id: int
    target_type: str  # "pest" or "weed"
    class_name: str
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
        self.row_length = float(self.declare_parameter("row_length_m", 48.0).value)
        self.tree_spacing = float(self.declare_parameter("tree_spacing_m", 2.4).value)
        self.robot_speed = float(self.declare_parameter("robot_speed_mps", 1.8).value)
        self.work_duration = float(self.declare_parameter("work_duration_s", 2.5).value)
        self.sim_dt = 0.1
        self.sim_tick = 0

        half_row = self.row_length * 0.5
        max_x = self.row_length + 2.0

        # Spatial partitioning (Sector A: [0, half_row), Sector B: [half_row, max_x)) + separate Y lanes
        self.robots: List[FleetRobot] = [
            FleetRobot(
                "robot_sprayer_1", "S1", "pest", "SPRAY",
                x=1.5, y=-1.8, yaw=0.0,
                zone_x_min=0.0, zone_x_max=half_row, work_y=0.35, idle_y=-1.8,
                color_rgb=SPRAYER_COLOR, dimensions_xyz=(0.90, 0.55, 0.36),
            ),
            FleetRobot(
                "robot_sprayer_2", "S2", "pest", "SPRAY",
                x=half_row + 1.5, y=-1.8, yaw=0.0,
                zone_x_min=half_row, zone_x_max=max_x, work_y=0.35, idle_y=-1.8,
                color_rgb=SPRAYER_COLOR, dimensions_xyz=(0.90, 0.55, 0.36),
            ),
            FleetRobot(
                "robot_weeder_1", "W1", "weed", "WEED",
                x=4.5, y=-3.2, yaw=0.0,
                zone_x_min=0.0, zone_x_max=half_row, work_y=-0.55, idle_y=-3.2,
                color_rgb=WEEDER_COLOR, dimensions_xyz=(0.85, 0.65, 0.22),
            ),
            FleetRobot(
                "robot_weeder_2", "W2", "weed", "WEED",
                x=half_row + 4.5, y=-3.2, yaw=0.0,
                zone_x_min=half_row, zone_x_max=max_x, work_y=-0.55, idle_y=-3.2,
                color_rgb=WEEDER_COLOR, dimensions_xyz=(0.85, 0.65, 0.22),
            ),
        ]
        self.tasks: List[FieldTask] = []
        self.scout_trail: List[Point] = []
        self._cached_scene: MarkerArray = build_orchard_scene(self.row_length, self.tree_spacing)
        self._initial_scene_sent = False

        self.pest_sub = self.create_subscription(FieldAlert, "/agro/pest_alert", self.alert_callback, 10)
        self.weed_sub = self.create_subscription(FieldAlert, "/agro/weed_alert", self.alert_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, "/odom", self.odom_callback, 10)

        self.status_pub = self.create_publisher(String, "/agro/fleet_status", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/agro/task_markers", 10)
        self.scene_pub = self.create_publisher(MarkerArray, "/agro/orchard_scene", 2)

        self.sim_timer = self.create_timer(self.sim_dt, self.step_simulation)
        self.scene_timer = self.create_timer(4.0, self.publish_orchard_scene)

        self.get_logger().info(
            f"TaskAllocatorNode ready | fleet={[r.short_tag + ':' + r.capability for r in self.robots]} | "
            f"row={self.row_length:.0f}m | dedup={self.dedup_radius:.1f}m | "
            f"speed={self.robot_speed:.1f}m/s | work={self.work_duration:.1f}s"
        )

    def odom_callback(self, msg: Odometry) -> None:
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        if self.scout_trail and x < self.scout_trail[-1].x - 2.0:
            self.scout_trail.clear()
        if not self.scout_trail or math.hypot(x - self.scout_trail[-1].x, y - self.scout_trail[-1].y) >= 0.4:
            self.scout_trail.append(Point(x=x, y=y, z=0.03))

    def alert_callback(self, msg: FieldAlert) -> None:
        target_type = msg.target_type.strip().lower() or "pest"
        x = msg.estimated_position.x
        y = msg.estimated_position.y
        z = msg.estimated_position.z

        # Associate canopy disease detections to the nearest mapped orchard tree
        if target_type == "pest" and self.tree_spacing > 0.0:
            x = round(x / self.tree_spacing) * self.tree_spacing
            x = max(0.0, min(self.row_length, x))
            z = 1.05

        for existing in self.tasks:
            if existing.target_type == target_type and math.hypot(x - existing.x, y - existing.y) < self.dedup_radius:
                return

        task = FieldTask(
            task_id=len(self.tasks) + 1,
            target_type=target_type,
            class_name=msg.class_name,
            confidence=msg.confidence,
            x=x,
            y=y,
            z=z,
        )
        self.tasks.append(task)
        self.get_logger().info(
            f"Task #{task.task_id} [{target_type.upper()}] QUEUED | "
            f"{task.class_name} ({task.confidence * 100:.1f}%) at ({x:.1f}, {y:.1f})"
        )

        self.dispatch_pending_tasks()
        self.publish_status()

    def dispatch_pending_tasks(self) -> None:
        for robot in self.robots:
            if robot.state != RobotState.IDLE:
                continue

            matching_pending = [
                t for t in self.tasks
                if t.state == TaskState.PENDING
                and t.target_type == robot.capability
                and robot.zone_x_min <= t.x < robot.zone_x_max
            ]
            if not matching_pending:
                continue

            nearest = min(matching_pending, key=lambda t: math.hypot(t.x - robot.x, t.y - robot.y))
            nearest.state = TaskState.IN_PROGRESS
            nearest.assigned_robot = robot.name
            robot.state = RobotState.MOVING
            robot.current_task_id = nearest.task_id

            self.get_logger().info(
                f"Task #{nearest.task_id} [{nearest.target_type.upper()}] ASSIGNED -> {robot.name} | "
                f"{nearest.class_name} at ({nearest.x:.1f}, {nearest.y:.1f})"
            )

    def step_simulation(self) -> None:
        self.sim_tick += 1
        if not self._initial_scene_sent and self.sim_tick >= 10:
            self.publish_orchard_scene()
            self._initial_scene_sent = True

        status_changed = False
        task_by_id = {t.task_id: t for t in self.tasks}
        step = self.robot_speed * self.sim_dt

        for robot in self.robots:
            if robot.state == RobotState.MOVING and robot.current_task_id is not None:
                task = task_by_id[robot.current_task_id]
                dx = task.x - robot.x
                dy = robot.work_y - robot.y
                dist = math.hypot(dx, dy)

                if dist <= step:
                    robot.x, robot.y = task.x, robot.work_y
                    robot.yaw = math.atan2(task.y - robot.y, task.x - robot.x)
                    robot.state = RobotState.WORKING
                    robot.work_remaining_s = self.work_duration
                    status_changed = True
                    self.get_logger().info(
                        f"{robot.name} {robot.action_label} Task #{task.task_id} ({task.class_name})"
                    )
                else:
                    robot.yaw = math.atan2(dy, dx)
                    robot.x += (dx / dist) * step
                    robot.y += (dy / dist) * step

            elif robot.state == RobotState.WORKING and robot.current_task_id is not None:
                robot.work_remaining_s -= self.sim_dt
                if robot.work_remaining_s <= 0.0:
                    task = task_by_id[robot.current_task_id]
                    task.state = TaskState.COMPLETED
                    robot.completed_count += 1
                    robot.state = RobotState.IDLE
                    robot.current_task_id = None
                    status_changed = True
                    self.get_logger().info(f"Task #{task.task_id} COMPLETED by {robot.name}")

            elif robot.state == RobotState.IDLE:
                dy_idle = robot.idle_y - robot.y
                if abs(dy_idle) > 0.05:
                    move_y = math.copysign(min(abs(dy_idle), step * 0.6), dy_idle)
                    robot.yaw = math.atan2(move_y, 0.0)
                    robot.y += move_y
                else:
                    robot.yaw = 0.0

        if status_changed:
            self.dispatch_pending_tasks()
            self.publish_status()

        self.publish_markers()

    def publish_status(self) -> None:
        payload = {
            "tasks": {
                "total": len(self.tasks),
                "pest_total": sum(1 for t in self.tasks if t.target_type == "pest"),
                "weed_total": sum(1 for t in self.tasks if t.target_type == "weed"),
                "pending": sum(1 for t in self.tasks if t.state == TaskState.PENDING),
                "in_progress": sum(1 for t in self.tasks if t.state == TaskState.IN_PROGRESS),
                "completed": sum(1 for t in self.tasks if t.state == TaskState.COMPLETED),
            },
            "fleet": {
                r.name: {
                    "capability": r.capability,
                    "state": r.action_label if r.state == RobotState.WORKING else r.state.value,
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

    def publish_orchard_scene(self) -> None:
        if self.scene_pub.get_subscription_count() > 0:
            self.scene_pub.publish(self._cached_scene)

    def publish_markers(self) -> None:
        if self.marker_pub.get_subscription_count() == 0:
            return
        now = self.get_clock().now().to_msg()
        self.marker_pub.publish(
            build_fleet_and_task_markers(self.robots, self.tasks, self.scout_trail, now, self.sim_tick)
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TaskAllocatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
