from pathlib import Path

import numpy as np
import pytest

from spotdemo.arm_kin import ArmKinematics

Q = np.array([0.2, -1.8, 1.9, 0.1, 0.4, -0.2])


@pytest.fixture(scope="module")
def kin():
    return ArmKinematics.from_json(Path(__file__).parents[1] / "spotdemo" / "arm_chain.json")


def test_limits_match_the_usd(kin):
    assert np.allclose(np.degrees(kin.lower), [-150, -180, 0, -160, -105, -165], atol=0.05)
    assert np.allclose(np.degrees(kin.upper), [180, 30, 180, 160, 105, 165], atol=0.05)


def test_jacobian_matches_finite_difference(kin):
    eps = 1e-6
    for i in range(6):
        d = np.zeros(6)
        d[i] = eps
        numeric = (kin.fk(Q + d)[:3, 3] - kin.fk(Q - d)[:3, 3]) / (2 * eps)
        assert np.allclose(kin.jacobian(Q)[:3, i], numeric, atol=1e-5)


def test_ik_reaches_a_reachable_point_facing_forward(kin):
    goal = kin.fk(np.array([0.0, -1.6, 1.8, 0.0, -0.2, 0.0]))
    q = Q.copy()
    for _ in range(500):
        q = kin.ik_step(q, goal[:3, 3], goal[:3, 0])
    out = kin.fk(q)
    assert np.linalg.norm(out[:3, 3] - goal[:3, 3]) < 0.002
    assert out[:3, 0] @ goal[:3, 0] > 0.999


def test_ik_step_limits_speed_and_range_for_unreachable_target(kin):
    q = Q.copy()
    for _ in range(300):
        n = kin.ik_step(q, np.array([5.0, 0, 0]), np.array([1.0, 0, 0]))
        assert np.all(np.isfinite(n)) and np.max(np.abs(n - q)) <= 0.05 + 1e-9
        assert np.all(n >= kin.lower) and np.all(n <= kin.upper)
        q = n
