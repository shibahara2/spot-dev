import numpy as np

from spotdemo.ramp import ramp


def test_command_changes_no_faster_than_the_limit():
    out = ramp(np.zeros(3), np.array([0.5, 0.0, 0.5]), np.array([0.5, 0.5, 1.0]), dt=0.1)
    assert np.allclose(out, [0.05, 0.0, 0.1])


def test_command_lands_exactly_on_the_target():
    out = np.array([0.5, 0.0, 0.0])
    for _ in range(11):
        out = ramp(out, np.zeros(3), np.array([0.5, 0.5, 1.0]), dt=0.1)
    assert np.array_equal(out, np.zeros(3))
