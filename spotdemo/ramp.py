"""Limit how fast a velocity command may change, as a navigation stack's velocity smoother does."""

import numpy as np


def ramp(current: np.ndarray, target: np.ndarray, max_rate: np.ndarray, dt: float) -> np.ndarray:
    limit = np.asarray(max_rate) * dt
    return current + np.clip(np.asarray(target) - current, -limit, limit)
