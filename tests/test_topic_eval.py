import numpy as np
import pytest

from spotdemo.topic_eval import cloud_quality, evaluate_topic, picture_quality


def test_steady_topic_passes():
    r = evaluate_topic([i * 0.1 for i in range(50)], [0.9] * 50, min_hz=8, min_span_s=4)
    assert r["passed"] and r["hz"] == pytest.approx(10, abs=0.1)


def test_no_messages_fails_without_crashing():
    r = evaluate_topic([], [], min_hz=8, min_span_s=4)
    assert r == {"passed": False, "hz": 0.0, "valid_fraction": 0.0, "span_s": 0.0}


def test_empty_payload_fails():
    assert not evaluate_topic([i * 0.1 for i in range(50)], [0.0] * 50, min_hz=8, min_span_s=4)["passed"]


def test_stuck_clock_fails():
    assert not evaluate_topic([1.0] * 50, [0.9] * 50, min_hz=8, min_span_s=4)["passed"]


def test_slow_topic_fails():
    assert not evaluate_topic([i * 0.5 for i in range(50)], [0.9] * 50, min_hz=8, min_span_s=4)["passed"]


def test_topic_that_dies_early_fails():
    assert not evaluate_topic([0.0, 0.1], [1.0, 1.0], min_hz=8, min_span_s=4)["passed"]
    assert not evaluate_topic([i * 0.1 for i in range(20)], [1.0] * 20, min_hz=8, min_span_s=4)["passed"]


def test_topic_with_many_empty_messages_fails():
    assert not evaluate_topic([i * 0.1 for i in range(50)], [0.9, 0.9, 0.0] * 16 + [0.9] * 2, min_hz=8, min_span_s=4)[
        "passed"
    ]


def test_nearly_empty_cloud_is_worthless():
    assert cloud_quality(np.array([[1.0, 0.0, 0.0]])) == 0.0
    assert cloud_quality(np.zeros((0, 3))) == 0.0
    assert cloud_quality(np.ones((6000, 3))) == 1.0


def test_featureless_picture_is_worthless():
    assert picture_quality(np.full((48, 64, 3), 128, np.uint8)) == 0.0
    half = np.full((48, 64, 3), 200, np.uint8)
    half[:, :32] = 40
    assert picture_quality(half) == 1.0
