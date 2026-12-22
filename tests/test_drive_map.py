import numpy as np

from spotdemo.building import FLOOR1, MAPPING_ROUTE, Pose2D, clearance
from stage1.drive_map import Operator


def test_operator_drives_the_whole_route_without_touching_anything():
    operator, x, y, yaw, dt = Operator(MAPPING_ROUTE), *MAPPING_ROUTE[0], 0.0, 0.05
    closest, visited = np.inf, set()
    for _ in range(round(400 / dt)):
        vx, vy, wz = operator.command(Pose2D(x, y, yaw))
        assert abs(vx) <= 0.4 and vy == 0.0 and abs(wz) <= 0.5
        x, y, yaw = x + vx * np.cos(yaw) * dt, y + vx * np.sin(yaw) * dt, yaw + wz * dt
        closest = min(closest, clearance(Pose2D(x, y, yaw), FLOOR1))
        visited |= {i for i, p in enumerate(MAPPING_ROUTE) if np.hypot(p[0] - x, p[1] - y) < 0.4}
        if operator.done:
            break
    assert operator.done and len(visited) == len(MAPPING_ROUTE) and closest > 0.15
    assert operator.command(Pose2D(x, y, yaw)) == (0.0, 0.0, 0.0)
