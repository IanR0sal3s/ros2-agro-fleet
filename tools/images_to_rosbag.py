#!/usr/bin/env python3
"""Generate a synchronized ROS 2 rosbag2 from canopy and optional ground leaf/weed images.

Publishes synchronized:
  - /camera/canopy/image_raw (sensor_msgs/msg/Image, frame_id: canopy_camera_link)
  - /camera/ground/image_raw (sensor_msgs/msg/Image, frame_id: ground_camera_link) [optional]
  - /odom                    (nav_msgs/msg/Odometry, map -> base_link)
  - /tf                      (tf2_msgs/msg/TFMessage, map -> base_link)

Simulates a scouting rover driving along an orchard row inspecting both tree
canopies and the ground aisle simultaneously.
"""

import argparse
import random
import shutil
from pathlib import Path
from typing import List

import cv2
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
import rosbag2_py
from sensor_msgs.msg import Image
from tf2_msgs.msg import TFMessage

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert canopy (+ optional ground) image folders into a synchronized ROS 2 rosbag2."
    )
    parser.add_argument(
        "--images-dir",
        "--canopy-images-dir",
        dest="canopy_images_dir",
        type=Path,
        required=True,
        help="Directory containing canopy/leaf/fruit disease test images.",
    )
    parser.add_argument(
        "--canopy-clean-dir",
        type=Path,
        default=None,
        help="Optional directory containing healthy canopy leaf images to mix into the bag.",
    )
    parser.add_argument(
        "--canopy-positive-ratio",
        type=float,
        default=0.40,
        help="Fraction of diseased canopy frames when --canopy-clean-dir is provided (default: 0.40).",
    )
    parser.add_argument(
        "--ground-images-dir",
        type=Path,
        default=None,
        help="Optional directory containing ground weed test images.",
    )
    parser.add_argument(
        "--ground-clean-dir",
        type=Path,
        default=None,
        help="Optional directory containing weed-free ground/soil images to mix into the bag.",
    )
    parser.add_argument(
        "--ground-positive-ratio",
        type=float,
        default=0.35,
        help="Fraction of weed ground frames when --ground-clean-dir is provided (default: 0.35).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bags/orchard_dual_demo"),
        help="Output rosbag2 directory (default: bags/orchard_dual_demo).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=40,
        help="Maximum number of synchronized frames to include (default: 40).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Playback frame rate in Hz (default: 1.0).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.2,
        help="Simulated scout rover forward speed in m/s (default: 1.2).",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Deterministically shuffle images before slicing to get diverse classes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when --shuffle is enabled (default: 42).",
    )
    parser.add_argument(
        "--storage-id",
        type=str,
        default="mcap",
        choices=["mcap", "sqlite3"],
        help="rosbag2 storage backend (default: mcap).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output bag directory.",
    )
    return parser.parse_args()


def list_images(directory: Path, shuffle: bool, seed: int) -> List[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Images directory not found: {directory}")
    paths = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise RuntimeError(f"No images found in {directory}")
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(paths)
    return paths


def build_mixed_sequence(
    pos_paths: List[Path],
    neg_paths: List[Path],
    target_len: int,
    pos_ratio: float,
    seed: int,
) -> List[Path]:
    if not neg_paths:
        return pos_paths[:target_len]
    ratio = max(0.0, min(1.0, pos_ratio))
    n_pos = min(len(pos_paths), round(target_len * ratio))
    n_neg = target_len - n_pos
    selected = list(pos_paths[:n_pos])
    for i in range(n_neg):
        selected.append(neg_paths[i % len(neg_paths)])
    rng = random.Random(seed)
    rng.shuffle(selected)
    return selected


def to_ros_time(t_ns: int) -> Time:
    msg = Time()
    msg.sec = t_ns // 1_000_000_000
    msg.nanosec = t_ns % 1_000_000_000
    return msg


def build_image_msg(bgr_img, stamp: Time, frame_id: str) -> Image:
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = bgr_img.shape[:2]
    msg.encoding = "bgr8"
    msg.is_bigendian = False
    msg.step = msg.width * 3
    msg.data = bgr_img.tobytes()
    return msg


def build_odom_msg(x: float, speed: float, stamp: Time) -> Odometry:
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = "map"
    msg.child_frame_id = "base_link"
    msg.pose.pose.position.x = x
    msg.pose.pose.orientation.w = 1.0
    msg.twist.twist.linear.x = speed
    return msg


def build_tf_msg(x: float, stamp: Time) -> TFMessage:
    tf = TransformStamped()
    tf.header.stamp = stamp
    tf.header.frame_id = "map"
    tf.child_frame_id = "base_link"
    tf.transform.translation.x = x
    tf.transform.rotation.w = 1.0
    return TFMessage(transforms=[tf])


def register_topic(writer: rosbag2_py.SequentialWriter, topic_id: int, name: str, msg_type: str) -> None:
    metadata = rosbag2_py.TopicMetadata(
        id=topic_id,
        name=name,
        type=msg_type,
        serialization_format="cdr",
    )
    writer.create_topic(metadata)


def main() -> None:
    args = parse_args()

    canopy_pos = list_images(args.canopy_images_dir, args.shuffle, args.seed)
    canopy_neg = (
        list_images(args.canopy_clean_dir, True, args.seed + 11)
        if args.canopy_clean_dir is not None
        else []
    )
    canopy_paths = build_mixed_sequence(
        canopy_pos, canopy_neg, args.max_images, args.canopy_positive_ratio, args.seed + 23
    )

    ground_paths: List[Path] = []
    if args.ground_images_dir is not None:
        ground_pos = list_images(args.ground_images_dir, args.shuffle, args.seed + 101)
        ground_neg = (
            list_images(args.ground_clean_dir, True, args.seed + 113)
            if args.ground_clean_dir is not None
            else []
        )
        ground_paths = build_mixed_sequence(
            ground_pos, ground_neg, len(canopy_paths), args.ground_positive_ratio, args.seed + 127
        )
        num_frames = min(len(canopy_paths), len(ground_paths))
        canopy_paths = canopy_paths[:num_frames]
        ground_paths = ground_paths[:num_frames]

    if args.output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output path already exists: {args.output} (use --overwrite)")
        shutil.rmtree(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(args.output), storage_id=args.storage_id),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )

    topic_id = 0
    register_topic(writer, topic_id, "/camera/canopy/image_raw", "sensor_msgs/msg/Image")
    topic_id += 1
    if ground_paths:
        register_topic(writer, topic_id, "/camera/ground/image_raw", "sensor_msgs/msg/Image")
        topic_id += 1
    register_topic(writer, topic_id, "/odom", "nav_msgs/msg/Odometry")
    topic_id += 1
    register_topic(writer, topic_id, "/tf", "tf2_msgs/msg/TFMessage")

    dt_ns = int(1_000_000_000 / args.fps)
    step_m = args.speed / args.fps
    start_ns = 1_700_000_000_000_000_000

    written = 0
    for idx, canopy_path in enumerate(canopy_paths):
        canopy_bgr = cv2.imread(str(canopy_path))
        if canopy_bgr is None:
            print(f"[WARN] Skipping unreadable canopy image: {canopy_path.name}")
            continue

        ground_bgr = None
        if ground_paths:
            ground_bgr = cv2.imread(str(ground_paths[idx]))
            if ground_bgr is None:
                print(f"[WARN] Skipping unreadable ground image: {ground_paths[idx].name}")
                continue

        t_ns = start_ns + idx * dt_ns
        stamp = to_ros_time(t_ns)
        x = idx * step_m

        writer.write(
            "/camera/canopy/image_raw",
            serialize_message(build_image_msg(canopy_bgr, stamp, "canopy_camera_link")),
            t_ns,
        )
        if ground_bgr is not None:
            writer.write(
                "/camera/ground/image_raw",
                serialize_message(build_image_msg(ground_bgr, stamp, "ground_camera_link")),
                t_ns,
            )
        writer.write("/odom", serialize_message(build_odom_msg(x, args.speed, stamp)), t_ns)
        writer.write("/tf", serialize_message(build_tf_msg(x, stamp)), t_ns)
        written += 1

    del writer
    mode = "dual-camera (canopy + ground)" if ground_paths else "single-camera (canopy)"
    print(f"[DONE] Wrote {written} frames ({written * step_m:.1f} m trajectory, {mode}) to {args.output}")


if __name__ == "__main__":
    main()
