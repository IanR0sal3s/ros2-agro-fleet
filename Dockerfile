FROM docker.io/osrf/ros:jazzy-desktop

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_WS=/ros2_ws

RUN apt-get update && apt-get install -y --no-install-recommends \
    libopencv-dev \
    python3-numpy \
    python3-opencv \
    python3-yaml \
    ros-jazzy-cv-bridge \
    ros-jazzy-onnxruntime-vendor \
    ros-jazzy-rclcpp-components \
    ros-jazzy-rosbag2-py \
    ros-jazzy-rosbag2-storage-mcap \
    ros-jazzy-tf2-geometry-msgs \
    ros-jazzy-tf2-ros \
    ros-jazzy-visualization-msgs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR ${ROS_WS}

RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc && \
    echo "[ -f ${ROS_WS}/install/setup.bash ] && source ${ROS_WS}/install/setup.bash" >> /root/.bashrc

CMD ["/bin/bash"]
