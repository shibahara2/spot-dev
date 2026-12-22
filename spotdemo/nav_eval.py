"""Judge a drive or a patrol from the simulator's record of the true motion. No simulator needed."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spotdemo.building import PATROL, POINTS, Box, Pose2D, clearance
from spotdemo.gait_eval import MAX_TILT_RAD, MIN_HEIGHT_M
from spotdemo.odometry import wrap

TOLERANCE_M = 0.20  # requirement R3


@dataclass(frozen=True)
class Arrival:
    """What the navigation claimed about one point, and the simulation time of the claim."""

    point: str
    ok: bool
    reason: str | None
    t: float


def load_truth(path: Path) -> dict:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def motion_faults(truth: dict, boxes) -> dict:
    """Whether the robot fell, and how close it came to anything, checked five times a second."""
    fell = bool((truth["height"] < MIN_HEIGHT_M).any() or (truth["tilt"] > MAX_TILT_RAD).any())
    late = [(row[0], Box("box", tuple(row[1:4]), tuple(row[4:7]), (0, 0, 0))) for row in truth["boxes"]]
    t, closest = truth["t"], (float("inf"), 0.0)
    step = max(1, round(0.2 / np.median(np.diff(t))))
    for i in range(0, len(t), step):
        present = [*boxes, *(box for since, box in late if t[i] >= since)]
        gap = clearance(Pose2D(truth["x"][i], truth["y"][i], truth["yaw"][i]), present)
        closest = min(closest, (gap, float(t[i])))
    return {"fell": fell, "min_clearance_m": closest[0], "min_clearance_at_s": closest[1]}


def evaluate_patrol(
    truth: dict, arrivals: list[Arrival], boxes, tolerance_m: float = TOLERANCE_M, route=PATROL, boxes_wanted: int = 0
) -> dict:
    """Passes only when every point of the route was reached for real, without touching anything or falling."""
    rows = []
    for a in arrivals:
        if a.point not in POINTS:
            rows.append({"point": a.point, "ok": a.ok, "reason": a.reason, "position_error_m": float("inf")})
            continue
        i = int(np.abs(truth["t"] - a.t).argmin())
        goal = POINTS[a.point]
        rows.append(
            {
                "point": a.point,
                "ok": a.ok,
                "reason": a.reason,
                "position_error_m": float(np.hypot(truth["x"][i] - goal.x, truth["y"][i] - goal.y)),
                "heading_error_rad": abs(wrap(truth["yaw"][i] - goal.yaw)),
            }
        )
    faults = motion_faults(truth, boxes)
    complete = tuple(a.point for a in arrivals) == tuple(route) and all(a.ok for a in arrivals)
    worst = max((r["position_error_m"] for r in rows), default=float("inf"))
    boxes_placed = len(truth["boxes"])
    as_asked = complete and boxes_placed == boxes_wanted
    passed = as_asked and worst <= tolerance_m and not faults["fell"] and faults["min_clearance_m"] > 0
    return {
        "passed": passed,
        "complete": complete,
        "worst_position_error_m": worst,
        "points": rows,
        "boxes": boxes_placed,
        "boxes_wanted": boxes_wanted,
    } | faults


def expected_failure(result: dict, arrivals: list[Arrival], route, reasons, standing: bool) -> bool:
    """Judge a run that should fail at the last point of its route, for one of these reasons, and unharmed."""
    if not arrivals or tuple(a.point for a in arrivals) != tuple(route) or arrivals[-1].reason not in reasons:
        return False
    if not standing or result["boxes"] != result["boxes_wanted"]:
        return False
    if any(p["position_error_m"] > TOLERANCE_M for p in result["points"] if p["ok"]):
        return False
    if "fell" in reasons:  # the shove itself may throw the robot against something
        return result["fell"]
    return not result["fell"] and result["min_clearance_m"] > 0
