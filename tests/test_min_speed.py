import numpy as np

from spotdemo.min_speed import SLOWEST, MinSpeed, effort

DT = 0.02


def feed(gate, v, seconds):
    return [gate.update(np.array(v, float), DT) for _ in range(round(seconds / DT))]


def test_walkable_commands_pass_unchanged():
    assert np.allclose(feed(MinSpeed(), (0.4, 0, 0.1), 0.1)[-1], (0.4, 0, 0.1))


def test_a_lasting_crawl_becomes_the_slowest_walk_in_the_same_direction():
    out = feed(MinSpeed(), (-0.1, 0.05, 0.04), 2.0)[-1]
    assert effort(out) >= 1 - 1e-9
    assert np.allclose(np.cross(out, (-0.1, 0.05, 0.04)), 0)


def test_nothing_unwalkable_is_ever_passed_on():
    rng, gate = np.random.default_rng(0), MinSpeed()
    for v in rng.uniform(-0.4, 0.4, (3000, 3)) * rng.uniform(0, 1, (3000, 1)):
        out = gate.update(v, DT)
        assert not np.any(out) or effort(out) >= 1 - 1e-9


def test_slowing_down_to_a_stop_is_not_stretched():
    gate = MinSpeed()
    feed(gate, (0.4, 0, 0), 1.0)
    way = sum(gate.update(np.array([v, 0, 0]), DT)[0] * DT for v in np.arange(0.4, 0, -0.5 * DT))
    assert way < 0.4**2 / 2 / 0.5 + 0.03  # 3 cm further than a plain stop at most


def test_zero_is_zero_at_once():
    gate = MinSpeed()
    feed(gate, (-0.1, 0, 0), 2.0)
    assert np.all(gate.update(np.zeros(3), DT) == 0)


def test_slowest_speeds_are_the_measured_ones():
    assert np.allclose(SLOWEST, (0.27, 0.2, 0.45))
