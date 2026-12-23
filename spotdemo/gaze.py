"""Where the hand camera goes to look at a dial. No simulator needed. Everything is in the robot's base frame."""

import numpy as np

AHEAD_M, ASIDE_M = (0.30, 0.60), 0.20  # the camera positions that the arm reaches with an upright picture


def view(dial, normal, stand_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Camera position and direction, stand_m in front of the dial where the arm allows it, else at an angle."""
    dial = np.asarray(dial, dtype=float)
    position = dial + stand_m * np.asarray(normal, dtype=float)
    position = np.array([np.clip(position[0], *AHEAD_M), np.clip(position[1], -ASIDE_M, ASIDE_M), position[2]])
    direction = dial - position
    return position, direction / np.linalg.norm(direction)
