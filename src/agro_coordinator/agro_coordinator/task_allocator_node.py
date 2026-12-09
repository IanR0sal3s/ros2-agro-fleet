from dataclasses import dataclass
from enum import Enum
import json
import math
from typing import List, Optional, Tuple

from agro_interfaces.msg import FieldAlert
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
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


def build_frustum_points(depth: float, half_w: float, half_h: float) -> List[Point]:
    """Wireframe pyramid along +X axis representing a camera's field of view."""
    origin = Point(x=0.0, y=0.0, z=0.0)
    c1 = Point(x=depth, y=half_w, z=half_h)
    c2 = Point(x=depth, y=-half_w, z=half_h)
    c3 = Point(x=depth, y=-half_w, z=-half_h)
    c4 = Point(x=depth, y=half_w, z=-half_h)
    return [
        origin, c1, origin, c2, origin, c3, origin, c4,
        c1, c2, c2, c3, c3, c4, c4, c1,
    ]


class TaskAllocatorNode(Node):
    def __init__(self) -> None:
        super().__init__("task_allocator_node")

        self.dedup_radius = float(self.declare_parameter("dedup_radius_m", 1.5).value)
        self.tree_spacing = float(self.declare_parameter("tree_spacing_m", 2.4).value)
        self.robot_speed = float(self.declare_parameter("robot_speed_mps", 1.8).value)
        self.work_duration = float(self.declare_parameter("work_duration_s", 2.5).value)
        self.sim_dt = 0.1
        self.sim_tick = 0

        # Spatial partitioning (Sector A: 0-24m, Sector B: 24-50m) + separate Y lanes prevent crowding
        self.robots: List[FleetRobot] = [
            FleetRobot(
                name="robot_sprayer_1",
                short_tag="S1",
                capability="pest",
                action_label="SPRAY",
                x=1.5,
                y=-1.8,
                yaw=0.0,
                zone_x_min=0.0,
                zone_x_max=24.0,
                work_y=0.35,
                idle_y=-1.8,
                color_rgb=SPRAYER_COLOR,
                dimensions_xyz=(0.90, 0.55, 0.36),
            ),
            FleetRobot(
                name="robot_sprayer_2",
                short_tag="S2",
                capability="pest",
                action_label="SPRAY",
                x=25.5,
                y=-1.8,
                yaw=0.0,
                zone_x_min=24.0,
                zone_x_max=50.0,
                work_y=0.35,
                idle_y=-1.8,
                color_rgb=SPRAYER_COLOR,
                dimensions_xyz=(0.90, 0.55, 0.36),
            ),
            FleetRobot(
                name="robot_weeder_1",
                short_tag="W1",
                capability="weed",
                action_label="WEED",
                x=4.5,
                y=-3.2,
                yaw=0.0,
                zone_x_min=0.0,
                zone_x_max=24.0,
                work_y=-0.55,
                idle_y=-3.2,
                color_rgb=WEEDER_COLOR,
                dimensions_xyz=(0.85, 0.65, 0.22),
            ),
            FleetRobot(
                name="robot_weeder_2",
                short_tag="W2",
                capability="weed",
                action_label="WEED",
                x=28.5,
                y=-3.2,
                yaw=0.0,
                zone_x_min=24.0,
                zone_x_max=50.0,
                work_y=-0.55,
                idle_y=-3.2,
                color_rgb=WEEDER_COLOR,
                dimensions_xyz=(0.85, 0.65, 0.22),
            ),
        ]
        self.tasks: List[FieldTask] = []
        self.scout_trail: List[Point] = []

        self.pest_sub = self.create_subscription(
            FieldAlert, "/agro/pest_alert", self.alert_callback, 10
        )
        self.weed_sub = self.create_subscription(
            FieldAlert, "/agro/weed_alert", self.alert_callback, 10
        )
        self.odom_sub = self.create_subscription(
            Odometry, "/odom", self.odom_callback, 10
        )

        self.status_pub = self.create_publisher(String, "/agro/fleet_status", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/agro/task_markers", 10)
        self.scene_pub = self.create_publisher(MarkerArray, "/agro/orchard_scene", 2)

        self.sim_timer = self.create_timer(self.sim_dt, self.step_simulation)
        # Low-rate timer (0.25 Hz) for static orchard scenery + camera FOV frustums to save CPU
        self.scene_timer = self.create_timer(4.0, self.publish_orchard_scene)
        self.initial_scene_sent = False

        self.get_logger().info(
            f"TaskAllocatorNode ready | fleet={[r.short_tag + ':' + r.capability for r in self.robots]} | "
            f"dedup={self.dedup_radius:.1f}m | speed={self.robot_speed:.1f}m/s | work={self.work_duration:.1f}s"
        )

    def odom_callback(self, msg: Odometry) -> None:
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        if self.scout_trail and x < self.scout_trail[-1].x - 2.0:
            # Bag looped back to start -> reset visual trail cleanly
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
            x = max(0.0, min(48.0, x))
            z = 1.05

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
        self.sim_tick += 1
        if not self.initial_scene_sent and self.sim_tick >= 10:
            self.publish_orchard_scene()
            self.initial_scene_sent = True

        status_changed = False
        task_by_id = {t.task_id: t for t in self.tasks}

        for robot in self.robots:
            step = self.robot_speed * self.sim_dt

            if robot.state == RobotState.MOVING and robot.current_task_id is not None:
                task = task_by_id[robot.current_task_id]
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
        """Publish static orchard scenery + camera FOV frustums at low rate (0.25 Hz) to save CPU."""
        now = self.get_clock().now().to_msg()
        zero_stamp = Time(sec=0, nanosec=0)
        markers = MarkerArray()

        # 1. Opaque ground strips above grid plane (Grid sits at z = -0.02)
        strips = [
            (0, 24.0, 1.0, 54.0, 1.8, (0.24, 0.38, 0.17, 1.0)),    # Tree row turf
            (1, 24.0, -0.45, 54.0, 1.3, (0.38, 0.30, 0.21, 1.0)),  # Inspection dirt aisle
            (2, 24.0, -2.55, 54.0, 2.9, (0.24, 0.26, 0.31, 1.0)),  # Fleet staging gravel
        ]
        for sid, cx, cy, sx, sy, rgba in strips:
            g = Marker()
            g.header.frame_id = "map"
            g.header.stamp = now
            g.ns = "orchard_ground"
            g.id = sid
            g.type = Marker.CUBE
            g.action = Marker.ADD
            g.pose.position.x = cx
            g.pose.position.y = cy
            g.pose.position.z = -0.008
            g.pose.orientation.w = 1.0
            g.scale.x, g.scale.y, g.scale.z = sx, sy, 0.014
            g.color.r, g.color.g, g.color.b, g.color.a = rgba
            markers.markers.append(g)

        # 2. Subtle Sector A | Sector B divider line at x = 24.0 m + ground labels
        div = Marker()
        div.header.frame_id = "map"
        div.header.stamp = now
        div.ns = "sector_divider"
        div.id = 0
        div.type = Marker.LINE_LIST
        div.action = Marker.ADD
        div.scale.x = 0.05
        div.color.r, div.color.g, div.color.b, div.color.a = (0.85, 0.85, 0.90, 0.45)
        for seg_idx in range(10):
            y0 = -3.8 + seg_idx * 0.60
            div.points.append(Point(x=24.0, y=y0, z=0.02))
            div.points.append(Point(x=24.0, y=y0 + 0.35, z=0.02))
        markers.markers.append(div)

        for idx, (label_x, text_str) in enumerate([(12.0, "SECTOR A"), (36.0, "SECTOR B")]):
            sl = Marker()
            sl.header.frame_id = "map"
            sl.header.stamp = now
            sl.ns = "sector_labels"
            sl.id = idx
            sl.type = Marker.TEXT_VIEW_FACING
            sl.action = Marker.ADD
            sl.pose.position.x = label_x
            sl.pose.position.y = -4.25
            sl.pose.position.z = 0.15
            sl.scale.z = 0.45
            sl.color.r, sl.color.g, sl.color.b, sl.color.a = (0.78, 0.82, 0.88, 0.65)
            sl.text = text_str
            markers.markers.append(sl)

        # 3. Trellis wire running along primary orchard row
        wire = Marker()
        wire.header.frame_id = "map"
        wire.header.stamp = now
        wire.ns = "trellis_wire"
        wire.id = 0
        wire.type = Marker.LINE_LIST
        wire.action = Marker.ADD
        wire.scale.x = 0.025
        wire.color.r, wire.color.g, wire.color.b, wire.color.a = (0.55, 0.55, 0.58, 0.45)
        wire.points = [Point(x=0.0, y=1.0, z=0.72), Point(x=48.0, y=1.0, z=0.72)]
        markers.markers.append(wire)

        # 4. Primary orchard row (y = +1.0 m, every 2.4 m) with 2-sphere organic canopies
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
            trunk.scale.x = trunk.scale.y = 0.15
            trunk.scale.z = 0.90
            trunk.color.r, trunk.color.g, trunk.color.b, trunk.color.a = (0.40, 0.25, 0.12, 0.85)
            markers.markers.append(trunk)

            # Main translucent canopy lobe
            c1 = Marker()
            c1.header.frame_id = "map"
            c1.header.stamp = now
            c1.ns = "orchard_canopies_a"
            c1.id = idx
            c1.type = Marker.SPHERE
            c1.action = Marker.ADD
            c1.pose.position.x = float(x_pos) - 0.12
            c1.pose.position.y = 1.05
            c1.pose.position.z = 1.32
            c1.pose.orientation.w = 1.0
            c1.scale.x, c1.scale.y, c1.scale.z = 1.15, 1.05, 0.98
            c1.color.r, c1.color.g, c1.color.b, c1.color.a = (0.18, 0.50, 0.20, 0.30)
            markers.markers.append(c1)

            # Secondary offset foliage lobe for organic silhouette
            c2 = Marker()
            c2.header.frame_id = "map"
            c2.header.stamp = now
            c2.ns = "orchard_canopies_b"
            c2.id = idx
            c2.type = Marker.SPHERE
            c2.action = Marker.ADD
            c2.pose.position.x = float(x_pos) + 0.22
            c2.pose.position.y = 0.95
            c2.pose.position.z = 1.48
            c2.pose.orientation.w = 1.0
            c2.scale.x, c2.scale.y, c2.scale.z = 0.92, 0.88, 0.84
            c2.color.r, c2.color.g, c2.color.b, c2.color.a = (0.24, 0.58, 0.25, 0.26)
            markers.markers.append(c2)

        # 5. Camera FOV wireframe frustums frame-locked to Scout Rover camera frames
        canopy_fov = Marker()
        canopy_fov.header.frame_id = "canopy_camera_link"
        canopy_fov.header.stamp = zero_stamp
        canopy_fov.frame_locked = True
        canopy_fov.ns = "camera_fov"
        canopy_fov.id = 0
        canopy_fov.type = Marker.LINE_LIST
        canopy_fov.action = Marker.ADD
        canopy_fov.scale.x = 0.02
        canopy_fov.color.r, canopy_fov.color.g, canopy_fov.color.b, canopy_fov.color.a = (0.20, 0.78, 1.0, 0.75)
        canopy_fov.points = build_frustum_points(depth=0.95, half_w=0.42, half_h=0.32)
        markers.markers.append(canopy_fov)

        ground_fov = Marker()
        ground_fov.header.frame_id = "ground_camera_link"
        ground_fov.header.stamp = zero_stamp
        ground_fov.frame_locked = True
        ground_fov.ns = "camera_fov"
        ground_fov.id = 1
        ground_fov.type = Marker.LINE_LIST
        ground_fov.action = Marker.ADD
        ground_fov.scale.x = 0.02
        ground_fov.color.r, ground_fov.color.g, ground_fov.color.b, ground_fov.color.a = (1.0, 0.62, 0.15, 0.75)
        ground_fov.points = build_frustum_points(depth=0.55, half_w=0.30, half_h=0.22)
        markers.markers.append(ground_fov)

        self.scene_pub.publish(markers)

    def publish_markers(self) -> None:
        now = self.get_clock().now().to_msg()
        markers = MarkerArray()
        task_by_id = {t.task_id: t for t in self.tasks}
        pulse = 0.5 + 0.5 * math.sin(self.sim_tick * 0.65)

        # Floating label frame-locked to the Scout Rover's base_link frame
        scout_label = Marker()
        scout_label.header.frame_id = "base_link"
        scout_label.header.stamp = Time(sec=0, nanosec=0)
        scout_label.frame_locked = True
        scout_label.ns = "scout_label"
        scout_label.id = 0
        scout_label.type = Marker.TEXT_VIEW_FACING
        scout_label.action = Marker.ADD
        scout_label.pose.position.x = 0.0
        scout_label.pose.position.y = 0.0
        scout_label.pose.position.z = 1.10
        scout_label.scale.z = 0.34
        scout_label.color.r = scout_label.color.g = scout_label.color.b = scout_label.color.a = 1.0
        scout_label.text = "SCOUT"
        markers.markers.append(scout_label)

        # Scout trajectory trail
        if len(self.scout_trail) >= 2:
            trail = Marker()
            trail.header.frame_id = "map"
            trail.header.stamp = now
            trail.ns = "scout_trail"
            trail.id = 0
            trail.type = Marker.LINE_STRIP
            trail.action = Marker.ADD
            trail.scale.x = 0.045
            trail.color.r, trail.color.g, trail.color.b, trail.color.a = (0.75, 0.92, 1.0, 0.55)
            trail.points = list(self.scout_trail)
            markers.markers.append(trail)

        for idx, robot in enumerate(self.robots):
            sx, sy, sz = robot.dimensions_xyz
            qz = math.sin(robot.yaw * 0.5)
            qw = math.cos(robot.yaw * 0.5)
            cos_y = math.cos(robot.yaw)
            sin_y = math.sin(robot.yaw)

            # Main chassis
            body = Marker()
            body.header.frame_id = "map"
            body.header.stamp = now
            body.ns = "fleet_robots"
            body.id = idx
            body.type = Marker.CUBE
            body.action = Marker.ADD
            body.pose.position.x = robot.x
            body.pose.position.y = robot.y
            body.pose.position.z = sz * 0.5 + 0.06
            body.pose.orientation.z = qz
            body.pose.orientation.w = qw
            body.scale.x, body.scale.y, body.scale.z = sx, sy, sz
            body.color.r, body.color.g, body.color.b, body.color.a = (*robot.color_rgb, 1.0)
            markers.markers.append(body)

            # Role-specific attachment (white tank for Sprayers, metallic weeding bar for Weeders)
            addon = Marker()
            addon.header.frame_id = "map"
            addon.header.stamp = now
            addon.ns = "fleet_addons"
            addon.id = idx
            addon.action = Marker.ADD
            addon.pose.orientation.z = qz
            addon.pose.orientation.w = qw
            if robot.capability == "pest":
                addon.type = Marker.CYLINDER
                addon.pose.position.x = robot.x - 0.10 * cos_y
                addon.pose.position.y = robot.y - 0.10 * sin_y
                addon.pose.position.z = sz + 0.18
                addon.scale.x = addon.scale.y = 0.34
                addon.scale.z = 0.26
                addon.color.r, addon.color.g, addon.color.b, addon.color.a = (0.92, 0.95, 0.98, 1.0)
            else:
                addon.type = Marker.CUBE
                addon.pose.position.x = robot.x + 0.48 * cos_y
                addon.pose.position.y = robot.y + 0.48 * sin_y
                addon.pose.position.z = 0.12
                addon.scale.x, addon.scale.y, addon.scale.z = 0.12, 0.78, 0.12
                addon.color.r, addon.color.g, addon.color.b, addon.color.a = (0.72, 0.76, 0.80, 1.0)
            markers.markers.append(addon)

            # Compact robot status label
            label = Marker()
            label.header.frame_id = "map"
            label.header.stamp = now
            label.ns = "robot_labels"
            label.id = idx
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = robot.x
            label.pose.position.y = robot.y
            label.pose.position.z = sz + (0.58 if robot.capability == "pest" else 0.40)
            label.scale.z = 0.27
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            state_str = robot.action_label if robot.state == RobotState.WORKING else robot.state.value
            if robot.current_task_id:
                label.text = f"{robot.short_tag} {state_str} #{robot.current_task_id}"
            else:
                label.text = f"{robot.short_tag} IDLE ({robot.completed_count})"
            markers.markers.append(label)

            # Assignment line (when MOVING)
            line = Marker()
            line.header.frame_id = "map"
            line.header.stamp = now
            line.ns = "assignment_lines"
            line.id = idx
            line.type = Marker.LINE_LIST
            if robot.state == RobotState.MOVING and robot.current_task_id in task_by_id:
                target = task_by_id[robot.current_task_id]
                line.action = Marker.ADD
                line.scale.x = 0.05
                line.color.r, line.color.g, line.color.b, line.color.a = (*robot.color_rgb, 0.80)
                line.points = [
                    Point(x=robot.x, y=robot.y, z=sz * 0.6 + 0.06),
                    Point(x=target.x, y=target.y, z=target.z),
                ]
            else:
                line.action = Marker.DELETE
            markers.markers.append(line)

            # Active work effect (ONLY during WORKING: cyan spray plume OR glowing ground ring)
            effect = Marker()
            effect.header.frame_id = "map"
            effect.header.stamp = now
            effect.ns = "work_effects"
            effect.id = idx
            if robot.state == RobotState.WORKING and robot.current_task_id in task_by_id:
                target = task_by_id[robot.current_task_id]
                effect.action = Marker.ADD
                if robot.capability == "pest":
                    effect.type = Marker.ARROW
                    effect.scale.x = 0.10 + 0.04 * pulse
                    effect.scale.y = 0.32 + 0.10 * pulse
                    effect.scale.z = 0.25
                    effect.color.r, effect.color.g, effect.color.b = (0.30, 0.85, 1.0)
                    effect.color.a = 0.35 + 0.35 * pulse
                    effect.points = [
                        Point(x=robot.x, y=robot.y, z=sz + 0.22),
                        Point(x=target.x, y=target.y, z=target.z),
                    ]
                else:
                    effect.type = Marker.LINE_STRIP
                    effect.scale.x = 0.06
                    effect.color.r, effect.color.g, effect.color.b = (1.0, 0.78, 0.15)
                    effect.color.a = 0.45 + 0.45 * pulse
                    radius = 0.36 + 0.08 * pulse
                    effect.points = [
                        Point(
                            x=target.x + radius * math.cos(2.0 * math.pi * k / 16),
                            y=target.y + radius * math.sin(2.0 * math.pi * k / 16),
                            z=0.10,
                        )
                        for k in range(17)
                    ]
            else:
                effect.action = Marker.DELETE
            markers.markers.append(effect)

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
                marker.scale.x, marker.scale.y, marker.scale.z = 0.50, 0.50, 0.07
            else:
                marker.type = Marker.SPHERE
                marker.scale.x = marker.scale.y = marker.scale.z = 0.42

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
            text.pose.position.z = task.z + (0.28 if task.target_type == "weed" else 0.45)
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
