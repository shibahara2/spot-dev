"""Decides whether and how fast Spot's arm may move, and whether the robot may walk. No simulator needed."""

import json
from pathlib import Path

import numpy as np

from spotdemo.arm_kin import STOW

AWAY_RAD = 0.10  # further than this from the carrying pose, the robot must not walk
_JOINTS = json.loads((Path(__file__).parent / "arm_chain.json").read_text())["joints"]
LOWER, UPPER = (np.array([j[end] for j in _JOINTS]) for end in ("lower", "upper"))


class ArmGuard:
    def __init__(self, max_speed: float = 1.0) -> None:
        self._max_speed = max_speed
        self._goal, self._target, self._q = STOW.copy(), STOW.copy(), STOW.copy()

    def ask(self, goal) -> None:
        """Joint angles to move to. Ones that the arm cannot have are ignored."""
        goal = np.asarray(goal, dtype=float)
        if goal.shape == STOW.shape and np.all((goal >= LOWER - 1e-6) & (goal <= UPPER + 1e-6)):  # False for NaN
            self._goal = goal

    def update(self, q, planted: bool, fallen: bool, dt: float) -> np.ndarray:
        """The joint targets for now, given the present angles q. The arm moves only on four planted feet."""
        self._q = np.asarray(q, dtype=float)
        if planted and not fallen:
            most = self._max_speed * dt
            self._target = self._target + np.clip(self._goal - self._target, -most, most)
        return self._target

    @property
    def busy(self) -> bool:
        """The arm is out, or about to be: no walking."""
        return any(np.abs(angles - STOW).max() > AWAY_RAD for angles in (self._goal, self._target, self._q))
