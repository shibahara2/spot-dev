"""Press a button at a known position: approach, push until contact, retract. No simulator needed."""

from dataclasses import dataclass

import numpy as np

RETRACT_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class PressConfig:
    standoff_m: float = 0.10
    push_speed: float = 0.015
    force_threshold_n: float = 3.5  # the lamp needs 3 N, and at 6 N the button is at its stop
    force_abort_n: float = 40.0
    max_travel_m: float = 0.14
    reach_tol_m: float = 0.015
    timeout_s: float = 20.0
    contact_tol_m: float = 0.02  # contact further than this in front of the button is something else


class PressController:
    """States: APPROACH, PUSH, RETRACT, then DONE or FAILED. reason says why a press failed:
    force_abort, timeout, not_reached, or early_contact (something is in front of the button).
    """

    def __init__(self, button_pos, outward_normal, cfg: PressConfig = PressConfig()) -> None:
        self._normal = np.asarray(outward_normal, dtype=float)
        self._normal = self._normal / np.linalg.norm(self._normal)
        self._button = np.asarray(button_pos, dtype=float)
        self._ready = self._button + cfg.standoff_m * self._normal
        self._retreat = self._ready  # where RETRACT goes
        self._cfg = cfg
        self._start = None
        self._since = 0.0  # when the current state began
        self.state = "APPROACH"
        self.reason: str | None = None

    def _enter(self, state: str, t: float, reason: str | None = None) -> None:
        self.state = state
        self._since = t
        self.reason = reason or self.reason

    def update(self, t: float, tip_pos: np.ndarray, force_n: float) -> np.ndarray:
        """Return the fingertip target for this control tick."""
        cfg = self._cfg
        tip_pos = np.asarray(tip_pos, dtype=float)
        if self._start is None:
            self._start = self._since = t
            self._first_tip = tip_pos.copy()

        def near(point) -> bool:
            return np.linalg.norm(tip_pos - point) <= cfg.reach_tol_m

        if self.state in ("APPROACH", "PUSH"):
            if self.state == "APPROACH":
                # Going on to the ready point would press harder on whatever stopped the arm on its way there.
                self._retreat = self._first_tip
            if force_n >= cfg.force_abort_n:
                self._enter("RETRACT", t, "force_abort")
            elif t - self._start > cfg.timeout_s:
                self._enter("RETRACT", t, "timeout")
            elif self.state == "APPROACH" and near(self._ready):
                self._retreat = self._ready
                self._enter("PUSH", t)
            elif self.state == "PUSH" and force_n >= cfg.force_threshold_n:
                if (tip_pos - self._button) @ self._normal <= cfg.contact_tol_m:
                    self._enter("RETRACT", t)
                else:
                    self._retreat = self._first_tip
                    self._enter("RETRACT", t, "early_contact")
            elif self.state == "PUSH" and cfg.push_speed * (t - self._since) >= cfg.max_travel_m:
                self._enter("RETRACT", t, "not_reached")
        elif self.state == "RETRACT":
            if near(self._retreat):
                self._enter("FAILED" if self.reason else "DONE", t)
            elif t - self._since > RETRACT_TIMEOUT_S:
                self._enter("FAILED", t, self.reason or "timeout")

        if self.state == "PUSH":
            return self._ready - cfg.push_speed * (t - self._since) * self._normal
        return (self._retreat if self.state in ("RETRACT", "DONE", "FAILED") else self._ready).copy()
