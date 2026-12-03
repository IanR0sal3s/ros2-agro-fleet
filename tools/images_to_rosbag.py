#!/usr/bin/env python3
"""Generate a synthetic ROS 2 rosbag2 from a folder of leaf images.

Publishes synchronized /camera/image_raw, /odom, and /tf (map -> base_link)
messages simulating a robot driving along a row of orchard trees.
"""

import argparse
import shutil
from pathlib import Path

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
        description="Convert a folder of leaf images into a ROS 2 rosbag2 with synthetic odometry and TF."
    )
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory containing test images.")
    parser.add_argument("--output", type=Path, default=Path("bags/orchard_demo"), help="Output rosbag2 directory.")
    parser.add_argument("--max-images", type=int, default=40, help="Maximum number of images to include (default: 40).")
    parser.add_argument("--fps", type=float, default=1.0, help="Playback frame rate in Hz (default: 1.0).")
    parser.add_argument("--speed", type=float, default=1.2, help="Simulated robot forward speed in m/s (default: 1.2).")
    parser.add_argument("--storage-id", type=str, default="mcap", choices=["mcap", "sqlite3"], help="rosbag2 storage backend.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output bag directory.")
    return parser.parse_args()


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

    if not args.images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {args.images_dir}")

    image_paths = sorted(
        p for p in args.images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )[: args.max_images]

    if not image_paths:
        raise RuntimeError(f"No images found in {args.images_dir}")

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

    register_topic(writer, 0, "/camera/image_raw", "sensor_msgs/msg/Image")
    register_topic(writer, 1, "/odom", "nav_msgs/msg/Odometry")
    register_topic(writer, 2, "/tf", "tf2_msgs/msg/TFMessage")

    dt_ns = int(1_000_000_000 / args.fps)
    step_m = args.speed / args.fps
    start_ns = 1_700_000_000_000_000_000

    written = 0
    for idx, img_path in enumerate(image_paths):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[WARN] Skipping unreadable image: {img_path.name}")
            continue

        t_ns = start_ns + idx * dt_ns
        stamp = to_ros_time(t_ns)
        x = idx * step_m

        writer.write("/camera/image_raw", serialize_message(build_image_msg(bgr, stamp, "camera_link")), t_ns)
        writer.write("/odom", serialize_message(build_odom_msg(x, args.speed, stamp)), t_ns)
        writer.write("/tf", serialize_message(build_tf_msg(x, stamp)), t_ns)
        written += 1

    del writer
    print(f"[DONE] Wrote {written} frames ({written * step_m:.1f} m trajectory) to {args.output}")


if __name__ == "__main__":
    main()
