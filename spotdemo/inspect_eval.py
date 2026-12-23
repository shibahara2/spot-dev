"""Judge an inspection from the simulator's record of what was really there. No simulator needed."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from spotdemo.building import FLOOR1, POINTS
from spotdemo.lift_eval import harm
from spotdemo.meters import METERS, meters_on
from spotdemo.nav_eval import TOLERANCE_M, motion_faults
from spotdemo.thermal import equipment_on
from spotdemo.verdict import deciding

LIMIT_PCT = 5.0  # requirement R5
MAX_UNREADABLE = 1 / 8
STOOD_M = 0.05  # what a standing robot may drift


@dataclass(frozen=True)
class Shot:
    """One reading: the simulation time it began, and what it said."""

    t: float
    meter: str
    ok: bool
    value: float | None
    reason: str | None


def evaluate_meters(truth: dict, shots: list[Shot]) -> dict:
    """Passes when every value is within 5 % of the full scale and hardly any meter was given up."""
    names, rows = list(truth["meter_names"]), []
    for shot in shots:
        real = float(truth["meters"][int(np.abs(truth["t"] - shot.t).argmin()), names.index(shot.meter)])
        off = abs(shot.value - real) / METERS[shot.meter].span * 100 if shot.ok else None
        rows.append({"meter": shot.meter, "t": shot.t, "real": real, "read": shot.value, "error_pct": off,
                     "reason": shot.reason})  # fmt: skip
    errors = [r["error_pct"] for r in rows if r["error_pct"] is not None]
    unreadable = len(rows) - len(errors)
    good = sum(e <= LIMIT_PCT for e in errors)
    return {
        "passed": bool(errors) and good == len(errors) and unreadable <= MAX_UNREADABLE * len(rows),
        "readings": len(rows),
        "within_5pct": good,
        "unreadable": unreadable,
        "mean_pct": float(np.mean(errors)) if errors else None,
        "worst_pct": max(errors, default=None),
        "rows": rows,
    }


def evaluate_thermal(hot: set[str], scans: list[dict], floors: tuple[int, ...] = (1,)) -> dict:
    """Passes when all equipment was judged, and exactly the hot ones were called overheated."""
    judged, wanted = {s["equipment"] for s in scans if s["ok"]}, set(equipment_on(floors))
    found = {s["equipment"] for s in scans if s["ok"] and s["overheated"]}
    return {
        "passed": judged == wanted and found == hot,
        "hot": sorted(hot),
        "found": sorted(found),
        "not_judged": sorted(wanted - judged),
    }


def evaluate_mission(truth: dict, ended: str, records: list[dict], blocked: set[str] = frozenset(),
                     floors: tuple[int, ...] = (1,)) -> dict:  # fmt: skip
    """Passes when the VLM inspected everything, everything it recorded is right, and the robot is home and well.

    blocked names equipment that the robot could not reach: it must be recorded as failed, with a reason.
    """
    last = {key: vars(r) for key, r in deciding([SimpleNamespace(**r) for r in records]).items()}
    wanted = {("meter", m.name): m.point for m in meters_on(floors).values()}
    wanted |= {("thermal", e.name): e.point for e in equipment_on(floors).values()}
    open_ = [name for (kind, name), point in wanted.items() if point not in blocked
             and (last.get((kind, name)) or {}).get("value") is None]  # fmt: skip
    told = all((last.get(key) or {"ok": True})["ok"] is False and last[key]["reason"] for key, point in wanted.items()
               if point in blocked)  # fmt: skip
    shots = [Shot(r["t"], r["target"], True, r["value"], None) for r in last.values()
             if r["kind"] == "meter" and r["value"] is not None]  # fmt: skip
    readings = evaluate_meters(truth, shots)
    real = set(truth["hot_names"].tolist()) | {r["meter"] for r in readings["rows"] if r["real"] > METERS[r["meter"]].limit}
    real = {name for (_, name), point in wanted.items() if name in real and point not in blocked}
    found = {r["target"] for r in last.values() if r["abnormal"]}
    home = POINTS["home"]
    off = float(np.hypot(truth["x"][-1] - home.x, truth["y"][-1] - home.y))
    downstairs = len(floors) == 1 or bool(truth["floor"][-1] == 1)
    faults = motion_faults(truth, FLOOR1) if len(floors) == 1 else harm(truth)
    unhurt = not faults["fell"] and faults["min_clearance_m"] > 0
    right = readings["within_5pct"] == len(shots) and found == real
    return {
        "passed": ended == "reported" and not open_ and told and right and off <= TOLERANCE_M and downstairs and unhurt,
        "ended": ended,
        "not_judged": open_,
        "blocked_told": told,
        "abnormal": sorted(found),
        "really_abnormal": sorted(real),
        "home_error_m": off,
        "readings": readings["rows"],
    } | faults


def evaluate_silence(truth: dict, ended: str, reported: bool, cut: bool, stood_from: float | None) -> dict:
    """Judge a run whose VLM was cut off: the robot stands where it was, on its feet, and there is no report.

    stood_from is the simulation time of the last thing a tool did.
    """
    faults, standing, drift = motion_faults(truth, FLOOR1), bool((truth["wanted"][-1] == 0).all()), None
    if stood_from is not None:
        after = truth["t"] >= stood_from
        x, y = truth["x"][after], truth["y"][after]
        drift = float(np.hypot(x - x[0], y - y[0]).max()) if len(x) else None
    stayed = standing and drift is not None and drift <= STOOD_M
    passed = cut and ended == "vlm_down" and not reported and stayed and not faults["fell"] and faults["min_clearance_m"] > 0
    return {"passed": bool(passed), "ended": ended, "cut": cut, "standing": standing, "drift_m": drift, "reported": reported} | faults
