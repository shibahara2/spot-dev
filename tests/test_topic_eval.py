import pytest

from spotdemo.topic_eval import evaluate_topic


def test_steady_topic_passes():
    r = evaluate_topic([i * 0.1 for i in range(50)], [0.9] * 50, min_hz=8)
    assert r["passed"] and r["hz"] == pytest.approx(10, abs=0.1)


def test_no_messages_fails_without_crashing():
    assert evaluate_topic([], [], min_hz=8) == {"passed": False, "hz": 0.0, "valid_fraction": 0.0}


def test_empty_payload_fails():
    assert not evaluate_topic([i * 0.1 for i in range(50)], [0.0] * 50, min_hz=8)["passed"]


def test_stuck_clock_fails():
    assert not evaluate_topic([1.0] * 50, [0.9] * 50, min_hz=8)["passed"]


def test_slow_topic_fails():
    assert not evaluate_topic([i * 0.5 for i in range(50)], [0.9] * 50, min_hz=8)["passed"]
