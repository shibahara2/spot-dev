"""When to give up on a goal. No ROS needed."""

MAX_SPREAD_M = 0.5
LOST_AFTER_S = 5.0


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
