"""Judge an inspection from the simulator's record of what was really there. No simulator needed."""

from dataclasses import dataclass

import numpy as np

from spotdemo.meters import METERS
from spotdemo.thermal import EQUIPMENT

LIMIT_PCT = 5.0  # requirement R5
MAX_UNREADABLE = 1 / 8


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


def evaluate_thermal(hot: set[str], scans: list[dict]) -> dict:
    """Passes when all equipment was judged, and exactly the hot ones were called overheated."""
    judged = {s["equipment"] for s in scans if s["ok"]}
    found = {s["equipment"] for s in scans if s["ok"] and s["overheated"]}
    return {
        "passed": judged == set(EQUIPMENT) and found == hot,
        "hot": sorted(hot),
        "found": sorted(found),
        "not_judged": sorted(set(EQUIPMENT) - judged),
    }
