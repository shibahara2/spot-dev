"""Keep commands out of the range in which the walking policy does not step. No simulator needed.

Measured in the simulator: below about 0.25 m/s forwards or backwards, 0.2 m/s sideways and 0.4 rad/s the feet stay
where they are. A correction that keeps growing against that tips the robot over.
"""

import numpy as np

SLOWEST = np.array([0.27, 0.20, 0.45])  # m/s, m/s, rad/s, each on its own
PATIENCE_S = 0.5  # a crawl that lasts longer is meant, not just the end of slowing down


def effort(v: np.ndarray) -> float:
    """1 at the slowest walk; combined motions count together."""
    return float(np.linalg.norm(np.asarray(v) / SLOWEST))


class MinSpeed:
    def __init__(self) -> None:
        self._crawling_s = 0.0
        self._walking = False

    def update(self, wanted: np.ndarray, dt: float) -> np.ndarray:
        """Return a command that the robot can walk, or zero."""
        size = effort(wanted)
        if size >= 1.0 or size == 0.0:
            self._crawling_s, self._walking = 0.0, size > 0
            return np.array(wanted, dtype=float)
        self._crawling_s += dt
        if self._crawling_s > PATIENCE_S:
            self._walking = True
        elif size < 0.5:
            self._walking = False
        return wanted / size if self._walking else np.zeros(3)
