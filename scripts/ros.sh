#!/bin/bash
# Run a command in the ROS 2 Jazzy container, e.g. scripts/ros.sh ros2 topic list
# ROS_CONTAINER names the container; ROS_GUI=1 lets it open windows.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
extra=(); [ -t 0 ] && [ -t 1 ] && extra=(-it)
[ -n "${ROS_CONTAINER:-}" ] && extra+=(--name "$ROS_CONTAINER")
if [ -n "${ROS_GUI:-}" ]; then
  extra+=(-e DISPLAY -e XAUTHORITY=/tmp/xauth -e QT_X11_NO_MITSHM=1 -v "${XAUTHORITY:?no X session}:/tmp/xauth:ro" -v /tmp/.X11-unix:/tmp/.X11-unix)
fi
exec docker run --rm --init "${extra[@]}" --net=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}" -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp -e PYTHONUNBUFFERED=1 \
  -e PYTHONDONTWRITEBYTECODE=1 -e FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/config/fastdds.xml \
  -e VLM_URL -e VLM_MODEL -e VLM_API_KEY -e VLM_PLACE -v "$repo:/workspace" spotdemo-ros "$@"
