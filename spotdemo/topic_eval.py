"""Judge a sensor topic from its message stamps and how much of each message was usable."""

from statistics import median

MIN_VALID_FRACTION = 0.05


def evaluate_topic(stamps: list[float], valid_fraction: list[float], min_hz: float) -> dict:
    """stamps are simulation times in seconds, so a slow simulator does not count against the sensor."""
    span = max(stamps) - min(stamps) if stamps else 0.0
    hz = (len(stamps) - 1) / span if span > 0 else 0.0
    valid = float(median(valid_fraction)) if valid_fraction else 0.0
    return {"passed": hz >= min_hz and valid >= MIN_VALID_FRACTION, "hz": hz, "valid_fraction": valid}
