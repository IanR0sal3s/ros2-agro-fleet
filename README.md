# ros2-agro-fleet — ROS 2 Dual-Perception & Heterogeneous Fleet Coordination

[![ROS 2 Build CI](https://github.com/IanR0sal3s/ros2-agro-fleet/actions/workflows/ci.yml/badge.svg)](https://github.com/IanR0sal3s/ros2-agro-fleet/actions/workflows/ci.yml)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/jazzy/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](https://isocpp.org/)
[![Python 3](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Docker / Podman](https://img.shields.io/badge/Container-Docker%20%7C%20Podman-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Modular agricultural robotics prototype built with **ROS 2 Jazzy**, combining **C++ Composable Nodes** running dual **YOLOv8s ONNX Runtime** inference (CPU) with **heterogeneous multi-robot task allocation** and real-time **RViz2** visualization — 100% reproducible via **Docker** and **Podman**.

![ros2-agro-fleet Demo](docs/demo.gif)

### Design Highlights

- **ROS 2 Jazzy** (`osrf/ros:jazzy-desktop`) with clean separation across 4 modular packages (`agro_interfaces`, `agro_perception`, `agro_coordinator`, `agro_bringup`).
- **C++ Composable Nodes (`rclcpp_components`):** a single reusable `YoloDetectorNode` loaded **twice** inside a multi-threaded `component_container_mt` with `use_intra_process_comms: true` (zero-copy ready) and topic remapping.
- **ONNX Runtime (C++ CPU) + OpenCV:** deterministic YOLOv8s inference via `ros-jazzy-onnxruntime-vendor` (no CUDA dependency), paired with OpenCV `cv_bridge`, letterbox preprocessing, NMS, and **on-demand debug rendering** (`get_subscription_count() > 0`).
- **Heterogeneous Fleet Coordination:** routes canopy/fruit disease alerts (`"pest"`) to **Sprayers (`S1`, `S2`)** and ground weed alerts (`"weed"`) to **Weeders (`W1`, `W2`)** with per-type spatial deduplication, tree-map association, conflict-free sector partitioning, and FSM task lifecycle.
- **Real-Image Replay Testing (`rosbag2` + URDF + RViz2):** validates perception on real field/plant imagery instead of synthetic 3D plastic foliage in Gazebo, keeping CPU footprint lightweight enough for integrated laptops.

---

## System Architecture

```mermaid
flowchart TD
    BAG["Scout Replay (rosbag2)\nDual Cameras · Odometry · TF"]

    subgraph PERC["agro_perception (C++ Composable Container)"]
        direction LR
        D1["Disease Detector\nYOLOv8s ONNX · 12 classes"]
        D2["Weed Detector\nYOLOv8s ONNX · 1 class"]
    end

    ALLOC["Fleet Coordinator (Python)\nSprayers (S1/S2) · Weeders (W1/W2)"]

    RVIZ["RViz2 Visualization\nScout URDF · Orchard · Debug Views"]

    BAG -->|"/camera/canopy/image_raw"| D1
    BAG -->|"/camera/ground/image_raw"| D2
    D1 -->|"/agro/pest_alert"| ALLOC
    D2 -->|"/agro/weed_alert"| ALLOC
    ALLOC -->|"/agro/task_markers"| RVIZ

    style D1 stroke:#268bd2,stroke-width:2px
    style D2 stroke:#ff8514,stroke-width:2px
    style ALLOC stroke:#2ecc71,stroke-width:2px
    style RVIZ stroke:#a29bfe,stroke-width:2px
```

*Both detectors run as reusable C++ `YoloDetectorNode` instances inside `component_container_mt`, publishing `FieldAlert` messages and on-demand debug images to RViz2.*

---

## Repository Structure

```text
ros2-agro-fleet/
├── Dockerfile                          # osrf/ros:jazzy-desktop + ONNX Runtime + OpenCV + rosbag2 mcap
├── docker-compose.yml                  # One-command demo (builds image, compiles workspace, launches RViz2 + bag)
├── config/
│   ├── classes_diseases.yaml           # 12 leaf/flower/fruit disease classes
│   ├── classes_weeds.yaml              # 1 ground weed class
│   └── classes_plantdoc.yaml           # Legacy v1 PlantDoc config (30 classes, 12 healthy)
├── tools/
│   └── images_to_rosbag.py             # Builds synchronized dual-camera rosbag2 (.mcap) with optional clean mixing
└── src/
    ├── agro_interfaces/                # CMake / rosidl: custom FieldAlert.msg
    ├── agro_perception/                # C++ Composable Node: generic YoloDetectorNode (ONNX Runtime + OpenCV)
    ├── agro_coordinator/               # Python node: heterogeneous fleet allocator, FSM & RViz2 markers
    └── agro_bringup/                   # URDF (scout_rover.urdf), multi-threaded launch file & agro_demo.rviz
```

---

## Key Packages & ROS 2 Concepts

| Package | Stack | Responsibility |
| :--- | :--- | :--- |
| **`agro_interfaces`** | `ament_cmake` / `rosidl` | Defines [`FieldAlert.msg`](src/agro_interfaces/msg/FieldAlert.msg) (`header`, `target_type`, `class_name`, `confidence`, `bbox[4]`, `estimated_position`) shared cleanly between C++ and Python nodes. |
| **`agro_perception`** | C++ / `rclcpp_components` / ONNX Runtime / OpenCV | Generic [`YoloDetectorNode`](src/agro_perception/src/yolo_detector_node.cpp) using relative topics for remapping, `SensorDataQoS()`, `std::mutex` on odometry, `std::unique_ptr` zero-copy alerts, and on-demand debug image publishing (`debug_pub_->get_subscription_count() > 0`). |
| **`agro_coordinator`** | Python / `ament_python` | [`task_allocator_node.py`](src/agro_coordinator/agro_coordinator/task_allocator_node.py) subscribes to `/agro/pest_alert` & `/agro/weed_alert`, snaps canopy detections to mapped orchard trees (`2.4 m` spacing), deduplicates per `target_type`, partitions Sector A (`0–24 m`) vs. Sector B (`24–50 m`), and simulates `S1`/`S2` (Sprayers) + `W1`/`W2` (Weeders) with static scenery published separately at `0.25 Hz` to reduce CPU load. |
| **`agro_bringup`** | `ament_cmake` / URDF / Launch | [`scout_rover.urdf`](src/agro_bringup/urdf/scout_rover.urdf) + `robot_state_publisher`, [`agro_pipeline.launch.py`](src/agro_bringup/launch/agro_pipeline.launch.py) (`component_container_mt` with conditional `LoadComposableNodes` via `enable_weed_detector`), and [`agro_demo.rviz`](src/agro_bringup/config/agro_demo.rviz). |

---

## Perception Models & Dataset Quality Audit

All models were trained offline with Ultralytics YOLOv8 (`imgsz=416`, exported to static ONNX `opset=12`, `simplify=True`) and evaluated on strictly leakage-free splits:

| Model | Dataset (Roboflow Universe) | Classes | Precision | Recall | **mAP@50** | **mAP@50-95** | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `plantdoc_yolov8n.onnx` *(v1 baseline)* | [PlantDoc (v1 `PlantDoc4YOLO`)](https://universe.roboflow.com/tesis-mdhtb/plantdoc-paute) | 30 | 44.2% | 50.5% | 47.2% | 34.0% | Severe class imbalance (some classes had 1–4 boxes) |
| **`diseases_yolov8s.onnx`** *(v2 active)* | [Detecting diseases (v6)](https://universe.roboflow.com/artificial-intelligence-82oex/detecting-diseases) | 12 | **90.7%** | **81.5%** | **85.5%** | **71.1%** | Deduplicated & re-split 80/10/10 (**0% train/val/test leakage**); covers bean, strawberry & tomato diseases |
| **`weeds_yolov8s.onnx`** *(v2 active)* | [Weeds (v3 `augmented_NotTrained`)](https://universe.roboflow.com/augmented-startups/weeds-nxe1w) | 1 | **95.0%** | **95.4%** | **97.3%** | **78.1%** | Downward ground camera perspective (`close_mosaic=15`, 0% prefix leakage) |

> [!NOTE]
> **Data hygiene:** In **Detecting diseases (v6)**, duplicate source prefixes across Roboflow's original splits were removed via stratified 80/10/10 re-splitting prior to training, and runtime false positives were validated using unseen healthy leaves (from PlantDoc) and weed-free ground frames mixed into the replay bag.

---

## Quick Start (Docker Compose, Docker & Podman)

### Option A: One-Command Demo with Docker / Podman Compose (Recommended)

1. Download the exported ONNX models and demo rosbag from [Release `v2.0.0`](https://github.com/IanR0sal3s/ros2-agro-fleet/releases/tag/v2.0.0):

```bash
mkdir -p models bags
curl -L -o models/diseases_yolov8s.onnx https://github.com/IanR0sal3s/ros2-agro-fleet/releases/download/v2.0.0/diseases_yolov8s.onnx
curl -L -o models/weeds_yolov8s.onnx https://github.com/IanR0sal3s/ros2-agro-fleet/releases/download/v2.0.0/weeds_yolov8s.onnx
curl -L https://github.com/IanR0sal3s/ros2-agro-fleet/releases/download/v2.0.0/orchard_dual_demo.tar.gz | tar -xz -C bags/
```

2. Allow local X11 connections and start the full demo (automatically builds the container image, compiles the ROS 2 workspace on first run, opens RViz2, and replays the rosbag):

```bash
xhost +local:

# Docker
docker compose up

# Podman (Fedora / SELinux — requires podman-compose)
podman compose up
```

Press `Ctrl+C` (or run `docker compose down`) to stop both containers cleanly.

---

### Option B: Manual Docker / Podman Workflow

#### 1. Build the Container Image

```bash
# Docker
docker build -t ros2-agro-fleet:jazzy .

# Podman
podman build -t ros2-agro-fleet:jazzy .
```

#### 2. Start the Container with GUI Support (RViz2)

Allow local X11 connections on the Linux host first (`xhost +local:` must be re-run after a host reboot):

```bash
xhost +local:

# Docker
docker run -it --rm --name agro_dev \
  --device /dev/dri \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "$(pwd)":/ros2_ws \
  ros2-agro-fleet:jazzy

# Podman (Fedora / SELinux)
podman run -it --rm --name agro_dev \
  --security-opt label=disable \
  --device /dev/dri \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "$(pwd)":/ros2_ws:Z \
  localhost/ros2-agro-fleet:jazzy
```

#### 3. Download Pre-trained Models & Demo Rosbag

Download the exported ONNX models and curated dual-camera rosbag from [Release `v2.0.0`](https://github.com/IanR0sal3s/ros2-agro-fleet/releases/tag/v2.0.0):

```bash
mkdir -p models bags
curl -L -o models/diseases_yolov8s.onnx https://github.com/IanR0sal3s/ros2-agro-fleet/releases/download/v2.0.0/diseases_yolov8s.onnx
curl -L -o models/weeds_yolov8s.onnx https://github.com/IanR0sal3s/ros2-agro-fleet/releases/download/v2.0.0/weeds_yolov8s.onnx
curl -L https://github.com/IanR0sal3s/ros2-agro-fleet/releases/download/v2.0.0/orchard_dual_demo.tar.gz | tar -xz -C bags/
```

#### 4. Build the ROS 2 Workspace & Run the Demo

Inside the container (**Terminal 1** — compile & launch the full pipeline):

```bash
colcon build
source install/setup.bash
ros2 launch agro_bringup agro_pipeline.launch.py
```

In a second shell inside the same container (`docker exec -it agro_dev bash` or `podman exec -it agro_dev bash`, **Terminal 2** — replay the dual-camera rosbag):

```bash
ros2 bag play /ros2_ws/bags/orchard_dual_demo --loop
```

> [!TIP]
> **Optional launch arguments:**
> - Run canopy detector only (e.g., if `weeds_yolov8s.onnx` is not present):
>   `ros2 launch agro_bringup agro_pipeline.launch.py enable_weed_detector:=false`
> - Headless mode (no RViz2):
>   `ros2 launch agro_bringup agro_pipeline.launch.py use_rviz:=false`

---

## Generating a Custom Dual-Camera Rosbag

Use [`tools/images_to_rosbag.py`](tools/images_to_rosbag.py) inside the container to build a synchronized `.mcap` bag mixing positive detections with healthy leaves and clean ground frames:

```bash
python3 tools/images_to_rosbag.py \
  --canopy-images-dir /path/to/disease_test_images \
  --canopy-clean-dir /path/to/healthy_leaf_images \
  --canopy-positive-ratio 0.35 \
  --ground-images-dir /path/to/weed_test_images \
  --ground-clean-dir /path/to/clean_ground_images \
  --ground-positive-ratio 0.30 \
  --output bags/orchard_dual_demo \
  --max-images 40 --fps 1.0 --speed 1.2 --shuffle --seed 42 --overwrite
```

---

## Future Extensions (Real-Robot Deployment)

- Replace the kinematic timer inside `task_allocator_node` with **Nav2** `NavigateToPose` action goals per robot (`robot_sprayer_*`, `robot_weeder_*`).
- Convert `YoloDetectorNode` to a **ROS 2 Lifecycle Node (`rclcpp_lifecycle`)** to pause ground-weed inference (`INACTIVE`) while the rover stops to inspect a canopy from multiple angles.
- Enable **TensorRT / CUDA Execution Provider** in ONNX Runtime (`use_gpu:=true`) when deploying on NVIDIA Jetson Orin hardware.

---

## License & Dataset Attribution

- **Source code:** Licensed under the [MIT License](LICENSE).
- **Datasets:** Models were trained (and demo replay imagery sourced) from the following Roboflow Universe datasets:
  - [Detecting diseases (v6)](https://universe.roboflow.com/artificial-intelligence-82oex/detecting-diseases) — licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) *(modified locally via source-prefix deduplication and stratified 80/10/10 re-splitting)*.
  - [Weeds (v3 `augmented_NotTrained`)](https://universe.roboflow.com/augmented-startups/weeds-nxe1w) by Augmented Startups — licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  - [PlantDoc (v1 `PlantDoc4YOLO`)](https://universe.roboflow.com/tesis-mdhtb/plantdoc-paute) — **Public Domain**.
