"""RViz2 MarkerArray builders for the orchard environment and heterogeneous fleet."""

import math
from typing import Iterable, List, Optional, Sequence, Tuple

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray

ZERO_STAMP = Time(sec=0, nanosec=0)


def make_marker(
    ns: str,
    marker_id: int,
    marker_type: int,
    *,
    frame_id: str = "map",
    stamp: Optional[Time] = None,
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw: float = 0.0,
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    rgba: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    text: str = "",
    points: Optional[Sequence[Point]] = None,
    frame_locked: bool = False,
    action: int = Marker.ADD,
) -> Marker:
    m = Marker()
    m.header.frame_id = frame_id
    m.header.stamp = stamp if stamp is not None else ZERO_STAMP
    m.frame_locked = frame_locked
    m.ns = ns
    m.id = marker_id
    m.type = marker_type
    m.action = action
    if action == Marker.DELETE:
        return m

    m.pose.position.x, m.pose.position.y, m.pose.position.z = pos
    m.pose.orientation.z = math.sin(yaw * 0.5)
    m.pose.orientation.w = math.cos(yaw * 0.5)
    m.scale.x, m.scale.y, m.scale.z = scale
    m.color.r, m.color.g, m.color.b, m.color.a = rgba
    if text:
        m.text = text
    if points is not None:
        m.points = list(points)
    return m


def build_frustum_points(depth: float, half_w: float, half_h: float) -> List[Point]:
    """Wireframe pyramid along +X axis representing a camera's field of view."""
    o = Point(x=0.0, y=0.0, z=0.0)
    c1 = Point(x=depth, y=half_w, z=half_h)
    c2 = Point(x=depth, y=-half_w, z=half_h)
    c3 = Point(x=depth, y=-half_w, z=-half_h)
    c4 = Point(x=depth, y=half_w, z=-half_h)
    return [o, c1, o, c2, o, c3, o, c4, c1, c2, c2, c3, c3, c4, c4, c1]


def build_orchard_scene(row_length_m: float, tree_spacing_m: float) -> MarkerArray:
    """Build static orchard ground strips, trees, sector divider, and camera FOV frustums once."""
    markers = MarkerArray()
    half_row = row_length_m * 0.5
    strip_len = row_length_m + 6.0

    # 1. Opaque ground strips above grid plane (Grid sits at z = -0.02)
    strips = [
        (0, half_row, 1.0, strip_len, 1.8, (0.24, 0.38, 0.17, 1.0)),    # Tree row turf
        (1, half_row, -0.45, strip_len, 1.3, (0.38, 0.30, 0.21, 1.0)),  # Inspection dirt aisle
        (2, half_row, -2.55, strip_len, 2.9, (0.24, 0.26, 0.31, 1.0)),  # Fleet staging gravel
    ]
    for sid, cx, cy, sx, sy, rgba in strips:
        markers.markers.append(
            make_marker(
                "orchard_ground", sid, Marker.CUBE,
                pos=(cx, cy, -0.008), scale=(sx, sy, 0.014), rgba=rgba,
            )
        )

    # 2. Sector A | Sector B dashed divider + ground labels
    div_pts: List[Point] = []
    for seg in range(10):
        y0 = -3.8 + seg * 0.60
        div_pts.extend([Point(x=half_row, y=y0, z=0.02), Point(x=half_row, y=y0 + 0.35, z=0.02)])
    markers.markers.append(
        make_marker(
            "sector_divider", 0, Marker.LINE_LIST,
            scale=(0.05, 0.0, 0.0), rgba=(0.85, 0.85, 0.90, 0.45), points=div_pts,
        )
    )
    for idx, (lx, label) in enumerate([(half_row * 0.5, "SECTOR A"), (half_row * 1.5, "SECTOR B")]):
        markers.markers.append(
            make_marker(
                "sector_labels", idx, Marker.TEXT_VIEW_FACING,
                pos=(lx, -4.25, 0.15), scale=(0.0, 0.0, 0.45),
                rgba=(0.78, 0.82, 0.88, 0.65), text=label,
            )
        )

    # 3. Trellis wire along primary orchard row
    markers.markers.append(
        make_marker(
            "trellis_wire", 0, Marker.LINE_LIST,
            scale=(0.025, 0.0, 0.0), rgba=(0.55, 0.55, 0.58, 0.45),
            points=[Point(x=0.0, y=1.0, z=0.72), Point(x=row_length_m, y=1.0, z=0.72)],
        )
    )

    # 4. Primary orchard row (2-lobe organic translucent canopies)
    spacing = max(0.5, tree_spacing_m)
    num_trees = int(round(row_length_m / spacing)) + 1
    for idx in range(num_trees):
        x_pos = float(idx * spacing)
        markers.markers.append(
            make_marker(
                "orchard_trunks", idx, Marker.CYLINDER,
                pos=(x_pos, 1.0, 0.45), scale=(0.15, 0.15, 0.90), rgba=(0.40, 0.25, 0.12, 0.85),
            )
        )
        markers.markers.append(
            make_marker(
                "orchard_canopies_a", idx, Marker.SPHERE,
                pos=(x_pos - 0.12, 1.05, 1.32), scale=(1.15, 1.05, 0.98), rgba=(0.18, 0.50, 0.20, 0.30),
            )
        )
        markers.markers.append(
            make_marker(
                "orchard_canopies_b", idx, Marker.SPHERE,
                pos=(x_pos + 0.22, 0.95, 1.48), scale=(0.92, 0.88, 0.84), rgba=(0.24, 0.58, 0.25, 0.26),
            )
        )

    # 5. Frame-locked camera FOV frustums on Scout Rover camera links
    markers.markers.append(
        make_marker(
            "camera_fov", 0, Marker.LINE_LIST,
            frame_id="canopy_camera_link", frame_locked=True,
            scale=(0.02, 0.0, 0.0), rgba=(0.20, 0.78, 1.0, 0.75),
            points=build_frustum_points(depth=0.95, half_w=0.42, half_h=0.32),
        )
    )
    markers.markers.append(
        make_marker(
            "camera_fov", 1, Marker.LINE_LIST,
            frame_id="ground_camera_link", frame_locked=True,
            scale=(0.02, 0.0, 0.0), rgba=(1.0, 0.62, 0.15, 0.75),
            points=build_frustum_points(depth=0.55, half_w=0.30, half_h=0.22),
        )
    )

    return markers


def build_fleet_and_task_markers(
    robots: Iterable,
    tasks: Iterable,
    scout_trail: Sequence[Point],
    now: Time,
    sim_tick: int,
) -> MarkerArray:
    """Build dynamic markers for Scout trail/label, heterogeneous fleet, work effects, and tasks."""
    markers = MarkerArray()
    task_list = list(tasks)
    robot_list = list(robots)
    task_by_id = {t.task_id: t for t in task_list}
    robot_by_name = {r.name: r for r in robot_list}
    pulse = 0.5 + 0.5 * math.sin(sim_tick * 0.65)

    # Scout label (frame-locked to base_link) + trajectory trail
    markers.markers.append(
        make_marker(
            "scout_label", 0, Marker.TEXT_VIEW_FACING,
            frame_id="base_link", stamp=ZERO_STAMP, frame_locked=True,
            pos=(0.0, 0.0, 1.10), scale=(0.0, 0.0, 0.34), text="SCOUT",
        )
    )
    if len(scout_trail) >= 2:
        markers.markers.append(
            make_marker(
                "scout_trail", 0, Marker.LINE_STRIP, stamp=now,
                scale=(0.045, 0.0, 0.0), rgba=(0.75, 0.92, 1.0, 0.55), points=scout_trail,
            )
        )

    for idx, robot in enumerate(robot_list):
        sx, sy, sz = robot.dimensions_xyz
        cos_y, sin_y = math.cos(robot.yaw), math.sin(robot.yaw)

        # Chassis
        markers.markers.append(
            make_marker(
                "fleet_robots", idx, Marker.CUBE, stamp=now,
                pos=(robot.x, robot.y, sz * 0.5 + 0.06), yaw=robot.yaw,
                scale=(sx, sy, sz), rgba=(*robot.color_rgb, 1.0),
            )
        )

        # Role attachment: white chemical tank (Sprayers) or silver front weeding bar (Weeders)
        if robot.capability == "pest":
            markers.markers.append(
                make_marker(
                    "fleet_addons", idx, Marker.CYLINDER, stamp=now,
                    pos=(robot.x - 0.10 * cos_y, robot.y - 0.10 * sin_y, sz + 0.18),
                    yaw=robot.yaw, scale=(0.34, 0.34, 0.26), rgba=(0.92, 0.95, 0.98, 1.0),
                )
            )
        else:
            markers.markers.append(
                make_marker(
                    "fleet_addons", idx, Marker.CUBE, stamp=now,
                    pos=(robot.x + 0.48 * cos_y, robot.y + 0.48 * sin_y, 0.12),
                    yaw=robot.yaw, scale=(0.12, 0.78, 0.12), rgba=(0.72, 0.76, 0.80, 1.0),
                )
            )

        # Status label
        state_str = robot.action_label if robot.state == "WORKING" else robot.state.value
        label_txt = (
            f"{robot.short_tag} {state_str} #{robot.current_task_id}"
            if robot.current_task_id
            else f"{robot.short_tag} IDLE ({robot.completed_count})"
        )
        markers.markers.append(
            make_marker(
                "robot_labels", idx, Marker.TEXT_VIEW_FACING, stamp=now,
                pos=(robot.x, robot.y, sz + (0.58 if robot.capability == "pest" else 0.40)),
                scale=(0.0, 0.0, 0.27), text=label_txt,
            )
        )

        # Assignment line (MOVING)
        if robot.state == "MOVING" and robot.current_task_id in task_by_id:
            target = task_by_id[robot.current_task_id]
            markers.markers.append(
                make_marker(
                    "assignment_lines", idx, Marker.LINE_LIST, stamp=now,
                    scale=(0.05, 0.0, 0.0), rgba=(*robot.color_rgb, 0.80),
                    points=[
                        Point(x=robot.x, y=robot.y, z=sz * 0.6 + 0.06),
                        Point(x=target.x, y=target.y, z=target.z),
                    ],
                )
            )
        else:
            markers.markers.append(make_marker("assignment_lines", idx, Marker.LINE_LIST, stamp=now, action=Marker.DELETE))

        # Active treatment effect (WORKING): pulsing cyan spray plume or golden ground ring
        if robot.state == "WORKING" and robot.current_task_id in task_by_id:
            target = task_by_id[robot.current_task_id]
            if robot.capability == "pest":
                markers.markers.append(
                    make_marker(
                        "work_effects", idx, Marker.ARROW, stamp=now,
                        scale=(0.10 + 0.04 * pulse, 0.32 + 0.10 * pulse, 0.25),
                        rgba=(0.30, 0.85, 1.0, 0.35 + 0.35 * pulse),
                        points=[
                            Point(x=robot.x, y=robot.y, z=sz + 0.22),
                            Point(x=target.x, y=target.y, z=target.z),
                        ],
                    )
                )
            else:
                r = 0.36 + 0.08 * pulse
                ring = [
                    Point(
                        x=target.x + r * math.cos(2.0 * math.pi * k / 16),
                        y=target.y + r * math.sin(2.0 * math.pi * k / 16),
                        z=0.10,
                    )
                    for k in range(17)
                ]
                markers.markers.append(
                    make_marker(
                        "work_effects", idx, Marker.LINE_STRIP, stamp=now,
                        scale=(0.06, 0.0, 0.0), rgba=(1.0, 0.78, 0.15, 0.45 + 0.45 * pulse),
                        points=ring,
                    )
                )
        else:
            markers.markers.append(make_marker("work_effects", idx, Marker.ARROW, stamp=now, action=Marker.DELETE))

    # Detected tasks (canopy spheres / ground weed discs) + labels
    for task in task_list:
        is_weed = task.target_type == "weed"
        if task.state == "COMPLETED":
            rgb, tag = (0.15, 0.85, 0.25), f"#{task.task_id} OK"
        elif task.state == "IN_PROGRESS" and task.assigned_robot in robot_by_name:
            robot = robot_by_name[task.assigned_robot]
            rgb, tag = robot.color_rgb, f"#{task.task_id} [{robot.short_tag}]"
        else:
            rgb = (1.0, 0.85, 0.1) if is_weed else (0.95, 0.2, 0.2)
            tag = f"#{task.task_id}"

        markers.markers.append(
            make_marker(
                "field_tasks", task.task_id, Marker.CYLINDER if is_weed else Marker.SPHERE, stamp=now,
                pos=(task.x, task.y, task.z),
                scale=(0.50, 0.50, 0.07) if is_weed else (0.42, 0.42, 0.42),
                rgba=(*rgb, 0.95),
            )
        )
        markers.markers.append(
            make_marker(
                "task_labels", task.task_id, Marker.TEXT_VIEW_FACING, stamp=now,
                pos=(task.x, task.y, task.z + (0.28 if is_weed else 0.45)),
                scale=(0.0, 0.0, 0.24), text=tag,
            )
        )

    return markers
