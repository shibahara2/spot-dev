"""Judge rides in the elevator from the simulator's record of what really happened. No simulator needed."""

import numpy as np

from spotdemo.building import FLOORS, Box, Pose2D, clearance
from spotdemo.elevator import CAR_WALLS, door_box
from spotdemo.gait_eval import MAX_TILT_RAD, MIN_HEIGHT_M
from spotdemo.nav_eval import TOLERANCE_M

SLID_M = 0.01  # what a robot that stands may move in the car while it rides


def _around(truth: dict, i: int, late: list[tuple[float, float, Box]]) -> list[Box]:
    """What stood around the robot at sample i: its floor, the door as it was, the car when it was there."""
    level = int(truth["floor"][i])
    if level == 0:
        return [*CAR_WALLS, door_box(0.0)]
    boxes = [b for b in FLOORS[level].boxes if b.name != "elevator_door"]
    boxes.append(door_box(float(truth["doors"][i][level - 1])))
    if abs(truth["car_z"][i] - FLOORS[level].z) < 0.01:
        boxes += CAR_WALLS
    return boxes + [box for since, z, box in late if truth["t"][i] >= since and 0 <= z - FLOORS[level].z < 3]


def harm(truth: dict, begin: float = -np.inf, end: float = np.inf) -> dict:
    """Whether the robot fell, and how close it came to anything on its way, checked five times a second."""
    t = truth["t"]
    span = np.flatnonzero((t >= begin) & (t <= end))
    fell = bool((truth["height"][span] < MIN_HEIGHT_M).any() or (truth["tilt"][span] > MAX_TILT_RAD).any())
    late = [(row[0], row[3], Box("box", (row[1], row[2], row[6] / 2), tuple(row[4:7]), (0, 0, 0))) for row in truth["boxes"]]
    closest = (float("inf"), 0.0)
    for i in span[:: max(1, round(0.2 / np.median(np.diff(t))))]:
        gap = clearance(Pose2D(truth["x"][i], truth["y"][i], truth["yaw"][i]), _around(truth, i, late))
        closest = min(closest, (gap, float(t[i])))
    return {"fell": fell, "min_clearance_m": closest[0], "min_clearance_at_s": closest[1]}


def _pushes(truth: dict, name: str, claim: dict) -> int:
    during = (truth["pressed_t"] >= claim["begun"]) & (truth["pressed_t"] <= claim["t"])
    return int((truth["pressed"][during] == name).sum())


def _ride(truth: dict, claim: dict) -> dict:
    t, i = truth["t"], int(np.abs(truth["t"] - claim["t"]).argmin())
    during = (t >= claim["begun"]) & (t <= claim["t"])
    riding = during & (truth["car_vz"] != 0) & (truth["x"] > CAR_WALLS[1].centre[0] - CAR_WALLS[1].size[0] / 2)
    x, y = truth["x"][riding], truth["y"][riding]
    row = {
        "from": claim["from"],
        "to": claim["to"],
        "reason": claim["reason"],
        "seconds": claim["t"] - claim["begun"],
        "real_floor": int(truth["floor"][i]),
        "hall_pushes": _pushes(truth, f"hall_{claim['from']}", claim),
        "car_pushes": _pushes(truth, f"car_{claim['to']}", claim),
        "max_force_n": float(truth["force"][during].max()),
        "slid_m": float(np.hypot(x - x[0], y - y[0]).max()) if len(x) else None,
        "told_to_walk": bool(np.any(truth["wanted"][riding])),
        "place_error_m": float(np.hypot(truth["x"][i] - claim["x"], truth["y"][i] - claim["y"])) if claim["reason"] is None else None,
    } | harm(truth, claim["begun"], claim["t"])
    row["passed"] = bool(
        claim["reason"] is None and row["real_floor"] == claim["to"] and row["hall_pushes"] and row["car_pushes"]
        and row["slid_m"] is not None and row["slid_m"] <= SLID_M and not row["told_to_walk"]
        and row["place_error_m"] <= TOLERANCE_M and not row["fell"] and row["min_clearance_m"] > 0
    )  # fmt: skip
    return row


def evaluate_rides(truth: dict, claims: list[dict]) -> dict:
    """Requirement R7. A claim is what the robot said about one change of floors, with the place it believed to be at."""
    rides = [_ride(truth, claim) for claim in claims]
    return {"passed": bool(rides) and all(r["passed"] for r in rides), "rides": rides}


def evaluate_trip(truth: dict, claims: list[dict], arrivals: list[dict], route, rides: int) -> dict:
    """Passes when the whole route was walked, with so many rides, all of them good, and nothing was touched."""
    result, rows = evaluate_rides(truth, claims), []
    for a in arrivals:
        i, goal = int(np.abs(truth["t"] - a["t"]).argmin()), FLOORS[a["floor"]].points[a["point"]]
        error = float(np.hypot(truth["x"][i] - goal.x, truth["y"][i] - goal.y))
        rows.append(a | {"position_error_m": error, "right_floor": int(truth["floor"][i]) == a["floor"]})
    there = all(r["ok"] and r["right_floor"] and r["position_error_m"] <= TOLERANCE_M for r in rows)
    faults = harm(truth)
    passed = result["passed"] and len(claims) == rides and there and [a["point"] for a in arrivals] == list(route)
    passed = passed and not faults["fell"] and faults["min_clearance_m"] > 0
    return {"passed": bool(passed), "rides": result["rides"], "points": rows} | faults
