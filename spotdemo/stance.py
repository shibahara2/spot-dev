"""Decide when Spot may freeze its legs to stand still. No simulator needed.

Frozen in the middle of a step, with a foot in the air, it falls over.
"""

QUIET_RAD_S = 0.5  # the fastest leg joint while the walking policy merely stands
QUIET_FOR_S = 0.4
MAX_LEAN_RAD = 0.10
RECOVERY_S = 1.0


class Stance:
    def __init__(self) -> None:
        self._quiet_s = 0.0
        self._planted = False

    def update(self, moving: bool, leg_speed: float, tilt: float, dt: float) -> bool:
        """Whether the feet should be planted now. leg_speed is that of the fastest leg joint."""
        if moving:
            self._quiet_s, self._planted = 0.0, False
        elif self._planted and tilt > MAX_LEAN_RAD:
            self._quiet_s, self._planted = -RECOVERY_S, False  # let the walking policy catch it
        elif not self._planted:
            quiet = leg_speed <= QUIET_RAD_S and tilt <= MAX_LEAN_RAD
            self._quiet_s = self._quiet_s + dt if quiet or self._quiet_s < 0 else 0.0
            self._planted = self._quiet_s >= QUIET_FOR_S
        return self._planted
