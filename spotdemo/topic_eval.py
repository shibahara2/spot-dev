"""Judge a sensor topic from its message stamps and how much of each message was usable."""

import numpy as np

MIN_VALID_FRACTION = 0.05
MIN_POINTS = 5000
MIN_PICTURE_SPREAD = 5.0  # standard deviation of the brightness, 0-255


def evaluate_topic(stamps: list[float], valid_fraction: list[float], min_hz: float, min_span_s: float) -> dict:
    """stamps are simulation times in seconds, so a slow simulator does not count against the sensor.

    valid_fraction is judged by its 10th percentile: at least nine messages in ten must be usable.
    """
    span = max(stamps) - min(stamps) if stamps else 0.0
    hz = (len(stamps) - 1) / span if span > 0 else 0.0
    valid = float(np.percentile(valid_fraction, 10)) if valid_fraction else 0.0
    passed = hz >= min_hz and valid >= MIN_VALID_FRACTION and span >= min_span_s
    return {"passed": passed, "hz": hz, "valid_fraction": valid, "span_s": span}


def cloud_quality(xyz: np.ndarray) -> float:
    """Share of finite points beyond 0.3 m; 0 when there are too few of them to be a scan of a room."""
    good = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 0.3)
    return float(good.mean()) if good.sum() >= MIN_POINTS else 0.0


def picture_quality(rgb: np.ndarray) -> float:
    """Share of pixels that are not black; 0 when the picture is featureless."""
    if rgb.size == 0 or rgb.mean(axis=2).std() < MIN_PICTURE_SPREAD:
        return 0.0
    return float((rgb.max(axis=2) > 10).mean())
