"""When to give up on a goal. No ROS needed."""

from dataclasses import dataclass

MAX_SPREAD_M = 0.5
LOST_AFTER_S = 5.0


@dataclass(frozen=True)
class GoResult:
    ok: bool
    # unknown_point, unreachable, timeout, fell, localization_lost, off_target, still_moving, navigation_down,
    # and from the robot: arm_failed, in_car
    reason: str | None
    seconds: float


class Watch:
    def __init__(self, start: float, timeout_s: float) -> None:
        self._end = start + timeout_s
        self._bad_since: float | None = None

    def problem(self, now: float, fallen: bool, spread_m: float) -> str | None:
        """spread_m is the standard deviation of the robot's own position estimate."""
        if fallen:
            return "fell"
        if spread_m <= MAX_SPREAD_M:
            self._bad_since = None
        elif self._bad_since is None:
            self._bad_since = now
        elif now - self._bad_since > LOST_AFTER_S:
            return "localization_lost"
        return "timeout" if now > self._end else None


GOOD_M = 0.13  # beyond Nav2's own 0.10, or it would stop again at once; one approach ends about 0.08 away
REQUIRED_M = 0.20  # requirement R3
MAX_ATTEMPTS = 4


def after_stop(error_m: float, attempt: int) -> str:
    """What to do once the robot stands: it slides on by some centimetres after the last command.

    error_m is the distance to the goal by the robot's own estimate.
    """
    if error_m <= GOOD_M:
        return "arrived"
    if attempt < MAX_ATTEMPTS:
        return "again"
    return "arrived" if error_m <= REQUIRED_M else "off_target"
