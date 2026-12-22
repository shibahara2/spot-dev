"""Keep the walking policy stepping at slow speeds. No simulator needed.

Measured in the simulator, with and without the arm: asked for less than about 0.25 m/s forwards or backwards,
0.2 m/s sideways or 0.4 rad/s, the policy leaves its feet where they are. A correction that keeps growing against
that tips the robot over. A small quick sway of the turning command keeps the feet moving, and the robot then
follows slow commands as well.
"""

import numpy as np

SLOWEST = np.array([0.27, 0.20, 0.45])  # m/s, m/s, rad/s: walks without help from here on, each on its own
AMPLITUDE = 0.45  # rad/s; turns the body by about 2.5 degrees to either side
PERIOD_S = 0.6


def effort(v: np.ndarray) -> float:
    """1 at the slowest walk that needs no help; combined motions count together."""
    return float(np.linalg.norm(np.asarray(v) / SLOWEST))


class Sway:
    def __init__(self) -> None:
        self._phase = 0.0

    def update(self, command: np.ndarray, dt: float) -> float:
        """The turning rate to add to the command: full for a crawl, none for a normal walk or for standing."""
        if not np.any(command):
            self._phase = 0.0
            return 0.0
        self._phase += 2 * np.pi * dt / PERIOD_S
        share = np.clip((1.35 - effort(command)) / 0.35, 0.0, 1.0)
        return float(share * AMPLITUDE * np.sin(self._phase))
