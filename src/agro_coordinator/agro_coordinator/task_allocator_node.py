from dataclasses import dataclass
from enum import Enum
import json
import math
from typing import List, Optional, Tuple

from agro_interfaces.msg import FieldAlert
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point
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
    WORKING = "WORKING"


SPRAYER_COLOR = (0.15, 0.55, 1.0)  # Blue for canopy/fruit sprayers
WEEDER_COLOR = (1.0, 0.52, 0.08)   # Orange for ground weeders


@dataclass
class FleetRobot:
    name: str
    short_tag: str
    capability: str  # "pest" or "weed"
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
        self.tree_spacing = float(self.declare_parameter("tree_spacing_m", 2.4).value)
        self.robot_speed = float(self.declare_parameter("robot_speed_mps", 1.8).value)
        self.work_duration = float(self.declare_parameter("work_duration_s", 3.0).value)
        self.sim_dt = 0.1

        # Spatial partitioning (Sector A: 0-24m, Sector B: 24-50m) + separate Y lanes prevent crowding
        self.robots: List[FleetRobot] = [
            FleetRobot(
                name="robot_sprayer_1",
                short_tag="S1",
                capability="pest",
                action_label="SPRAY",
                x=2.0,
                y=-1.8,
                yaw=0.0,
                zone_x_min=0.0,
                zone_x_max=24.0,
                work_y=0.35,
                idle_y=-1.8,
                color_rgb=SPRAYER_COLOR,
                dimensions_xyz=(0.90, 0.55, 0.50),
            ),
            FleetRobot(
                name="robot_sprayer_2",
                short_tag="S2",
                capability="pest",
                action_label="SPRAY",
                x=26.0,
                y=-1.8,
                yaw=0.0,
                zone_x_min=24.0,
                zone_x_max=50.0,
                work_y=0.35,
                idle_y=-1.8,
                color_rgb=SPRAYER_COLOR,
                dimensions_xyz=(0.90, 0.55, 0.50),
            ),
            FleetRobot(
                name="robot_weeder_1",
                short_tag="W1",
                capability="weed",
                action_label="WEED",
                x=2.0,
                y=-3.2,
                yaw=0.0,
                zone_x_min=0.0,
                zone_x_max=24.0,
                work_y=-0.55,
                idle_y=-3.2,
                color_rgb=WEEDER_COLOR,
                dimensions_xyz=(0.85, 0.65, 0.25),
            ),
            FleetRobot(
                name="robot_weeder_2",
                short_tag="W2",
                capability="weed",
                action_label="WEED",
                x=26.0,
                y=-3.2,
                yaw=0.0,
                zone_x_min=24.0,
                zone_x_max=50.0,
                work_y=-0.55,
                idle_y=-3.2,
                color_rgb=WEEDER_COLOR,
                dimensions_xyz=(0.85, 0.65, 0.25),
            ),
        ]
        self.tasks: List[FieldTask] = []

        self.pest_sub = self.create_subscription(
            FieldAlert, "/agro/pest_alert", self.alert_callback, 10
        )
        self.weed_sub = self.create_subscription(
            FieldAlert, "/agro/weed_alert", self.alert_callback, 10
        )
        self.status_pub = self.create_publisher(String, "/agro/fleet_status", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/agro/task_markers", 10)

        self.sim_timer = self.create_timer(self.sim_dt, self.step_simulation)

        self.get_logger().info(
            f"TaskAllocatorNode ready | fleet={[r.short_tag + ':' + r.capability for r in self.robots]} | "
            f"dedup={self.dedup_radius:.1f}m | speed={self.robot_speed:.1f}m/s"
        )

    def alert_callback(self, msg: FieldAlert) -> None:
        target_type = msg.target_type.strip().lower() or "pest"
        x = msg.estimated_position.x
        y = msg.estimated_position.y
        z = msg.estimated_position.z

        # Associate canopy disease detections to the nearest mapped orchard tree
        if target_type == "pest" and self.tree_spacing > 0.0:
            x = round(x / self.tree_spacing) * self.tree_spacing
            x = max(0.0, min(48.0, x))
            z = 1.05

        # Spatial deduplication scoped by target_type so canopy & ground targets don't suppress each other
        for existing in self.tasks:
            if existing.target_type != target_type:
                continue
            if math.hypot(x - existing.x, y - existing.y) < self.dedup_radius:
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
        status_changed = False
        task_by_id = {t.task_id: t for t in self.tasks}

        for robot in self.robots:
            step = self.robot_speed * self.sim_dt

            if robot.state == RobotState.MOVING and robot.current_task_id is not None:
                task = task_by_id[robot.current_task_id]
                # Stop at stand-off lane (robot.work_y) facing the target rather than driving onto it
                goal_x = task.x
                goal_y = robot.work_y
                dx = goal_x - robot.x
                dy = goal_y - robot.y
                dist = math.hypot(dx, dy)

                if dist <= step:
                    robot.x, robot.y = goal_x, goal_y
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
                # Gently return to staging lane when idle so active work lanes stay clear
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

    def _append_orchard_context(self, markers: MarkerArray, now) -> None:
        # Stylized high-density orchard row at y = +1.0 m spaced every tree_spacing_m (2.4 m)
        num_trees = int(round(48.0 / self.tree_spacing)) + 1
        for idx in range(num_trees):
            x_pos = idx * self.tree_spacing
            trunk = Marker()
            trunk.header.frame_id = "map"
            trunk.header.stamp = now
            trunk.ns = "orchard_trunks"
            trunk.id = idx
            trunk.type = Marker.CYLINDER
            trunk.action = Marker.ADD
            trunk.pose.position.x = float(x_pos)
            trunk.pose.position.y = 1.0
            trunk.pose.position.z = 0.45
            trunk.pose.orientation.w = 1.0
            trunk.scale.x = trunk.scale.y = 0.16
            trunk.scale.z = 0.90
            trunk.color.r, trunk.color.g, trunk.color.b, trunk.color.a = (0.42, 0.26, 0.12, 0.60)
            markers.markers.append(trunk)

            canopy = Marker()
            canopy.header.frame_id = "map"
            canopy.header.stamp = now
            canopy.ns = "orchard_canopies"
            canopy.id = idx
            canopy.type = Marker.SPHERE
            canopy.action = Marker.ADD
            canopy.pose.position.x = float(x_pos)
            canopy.pose.position.y = 1.0
            canopy.pose.position.z = 1.35
            canopy.pose.orientation.w = 1.0
            canopy.scale.x = canopy.scale.y = 1.25
            canopy.scale.z = 1.05
            canopy.color.r, canopy.color.g, canopy.color.b, canopy.color.a = (0.18, 0.52, 0.22, 0.28)
            markers.markers.append(canopy)

    def publish_markers(self) -> None:
        now = self.get_clock().now().to_msg()
        markers = MarkerArray()
        task_by_id = {t.task_id: t for t in self.tasks}

        self._append_orchard_context(markers, now)

        # Floating label anchored to the Scout Rover's base_link frame (stamp=0 uses latest TF)
        scout_label = Marker()
        scout_label.header.frame_id = "base_link"
        scout_label.header.stamp = Time(sec=0, nanosec=0)
        scout_label.ns = "scout_label"
        scout_label.id = 0
        scout_label.type = Marker.TEXT_VIEW_FACING
        scout_label.action = Marker.ADD
        scout_label.pose.position.x = 0.0
        scout_label.pose.position.y = 0.0
        scout_label.pose.position.z = 1.15
        scout_label.scale.z = 0.42
        scout_label.color.r = scout_label.color.g = scout_label.color.b = scout_label.color.a = 1.0
        scout_label.text = "SCOUT"
        markers.markers.append(scout_label)

        for idx, robot in enumerate(self.robots):
            sx, sy, sz = robot.dimensions_xyz

            body = Marker()
            body.header.frame_id = "map"
            body.header.stamp = now
            body.ns = "fleet_robots"
            body.id = idx
            body.type = Marker.CUBE
            body.action = Marker.ADD
            body.pose.position.x = robot.x
            body.pose.position.y = robot.y
            body.pose.position.z = sz * 0.5
            body.pose.orientation.z = math.sin(robot.yaw * 0.5)
            body.pose.orientation.w = math.cos(robot.yaw * 0.5)
            body.scale.x, body.scale.y, body.scale.z = sx, sy, sz
            body.color.r, body.color.g, body.color.b, body.color.a = (*robot.color_rgb, 1.0)
            markers.markers.append(body)

            label = Marker()
            label.header.frame_id = "map"
            label.header.stamp = now
            label.ns = "robot_labels"
            label.id = idx
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = robot.x
            label.pose.position.y = robot.y
            label.pose.position.z = sz + 0.38
            label.scale.z = 0.28
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            state_str = robot.action_label if robot.state == RobotState.WORKING else robot.state.value
            if robot.current_task_id:
                label.text = f"{robot.short_tag} {state_str} #{robot.current_task_id}"
            else:
                label.text = f"{robot.short_tag} IDLE ({robot.completed_count})"
            markers.markers.append(label)

            # Assignment / treatment beam linking active robot to its target
            line = Marker()
            line.header.frame_id = "map"
            line.header.stamp = now
            line.ns = "assignment_lines"
            line.id = idx
            line.type = Marker.LINE_LIST
            if (
                robot.state in (RobotState.MOVING, RobotState.WORKING)
                and robot.current_task_id in task_by_id
            ):
                target = task_by_id[robot.current_task_id]
                line.action = Marker.ADD
                line.scale.x = 0.10 if robot.state == RobotState.WORKING else 0.05
                line.color.r, line.color.g, line.color.b, line.color.a = (*robot.color_rgb, 0.85)
                line.points = [
                    Point(x=robot.x, y=robot.y, z=sz * 0.6),
                    Point(x=target.x, y=target.y, z=target.z),
                ]
            else:
                line.action = Marker.DELETE
            markers.markers.append(line)

        robot_by_name = {r.name: r for r in self.robots}
        for task in self.tasks:
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = now
            marker.ns = "field_tasks"
            marker.id = task.task_id
            marker.action = Marker.ADD
            marker.pose.position.x = task.x
            marker.pose.position.y = task.y
            marker.pose.position.z = task.z
            marker.pose.orientation.w = 1.0

            if task.target_type == "weed":
                marker.type = Marker.CYLINDER
                marker.scale.x, marker.scale.y, marker.scale.z = 0.55, 0.55, 0.08
            else:
                marker.type = Marker.SPHERE
                marker.scale.x = marker.scale.y = marker.scale.z = 0.45

            if task.state == TaskState.COMPLETED:
                rgb = (0.15, 0.85, 0.25)
                tag = f"#{task.task_id} OK"
            elif task.state == TaskState.IN_PROGRESS and task.assigned_robot in robot_by_name:
                robot = robot_by_name[task.assigned_robot]
                rgb = robot.color_rgb
                tag = f"#{task.task_id} [{robot.short_tag}]"
            else:
                rgb = (1.0, 0.85, 0.1) if task.target_type == "weed" else (0.95, 0.2, 0.2)
                tag = f"#{task.task_id}"

            marker.color.r, marker.color.g, marker.color.b, marker.color.a = (*rgb, 0.95)
            markers.markers.append(marker)

            text = Marker()
            text.header.frame_id = "map"
            text.header.stamp = now
            text.ns = "task_labels"
            text.id = task.task_id
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position.x = task.x
            text.pose.position.y = task.y
            text.pose.position.z = task.z + (0.30 if task.target_type == "weed" else 0.45)
            text.scale.z = 0.24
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
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
