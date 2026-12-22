# Source this before running any Isaac Sim script: `source scripts/env.sh`
# Works from bash and zsh, from any directory.
_repo="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
_ros_lib="$_repo/.venv/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy/lib"
if [ ! -d "$_ros_lib" ]; then
  echo "env.sh: ROS 2 libraries not found at $_ros_lib (run: uv sync --group sim --group dev)" >&2
  unset _repo _ros_lib
  return 1
fi
unset VIRTUAL_ENV
export OMNI_KIT_ACCEPT_EULA=YES   # the user accepted the NVIDIA Omniverse license on 2026-12-22
export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1
export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
export FASTRTPS_DEFAULT_PROFILES_FILE="$_repo/config/fastdds.xml"
case ":${LD_LIBRARY_PATH:-}:" in
  *":$_ros_lib:"*) ;;
  *) export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$_ros_lib" ;;
esac
# After logging in again, an old shell still points at the previous session's X credentials.
if [ -n "${DISPLAY:-}" ] && [ ! -e "${XAUTHORITY:-/nonexistent}" ]; then
  _xauth="$(find "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" -maxdepth 1 -name '.mutter-Xwaylandauth.*' 2>/dev/null | head -n 1)"
  if [ -n "$_xauth" ]; then export XAUTHORITY="$_xauth"; fi
  unset _xauth
fi
unset _repo _ros_lib
