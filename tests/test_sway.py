import numpy as np
import pytest

from spotdemo.sway import AMPLITUDE, PERIOD_S, Sway

DT = 0.02


def record(command, seconds=6.0):
    sway = Sway()
    return np.array([sway.update(np.array(command, float), DT) for _ in range(round(seconds / DT))])


def test_standing_still_has_no_sway():
    assert np.all(record((0, 0, 0)) == 0)


def test_a_crawl_gets_the_full_sway_that_cancels_out():
    out = record((-0.05, 0, 0))
    assert out.max() == pytest.approx(AMPLITUDE, rel=0.1) and out.min() == pytest.approx(-AMPLITUDE, rel=0.1)
    assert abs(out[: round(10 * PERIOD_S / DT)].mean()) < 0.01


def test_a_normal_walk_and_a_normal_turn_are_left_alone():
    assert np.all(record((0.4, 0, 0)) == 0)
    assert np.all(record((0, 0, 0.62)) == 0)


def test_it_fades_in_between():
    walk = [np.abs(record((v, 0, 0))).max() for v in (0.05, 0.3, 0.33, 0.4)]
    assert walk[0] > walk[1] > walk[2] > walk[3] == 0
