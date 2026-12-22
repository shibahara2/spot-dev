from nav.watch import Watch


def test_fall_is_reported_at_once():
    w = Watch(start=0.0, timeout_s=100)
    assert w.problem(1.0, fallen=False, spread_m=0.1) is None
    assert w.problem(1.1, fallen=True, spread_m=0.1) == "fell"


def test_timeout_counts_from_the_start():
    w = Watch(start=50.0, timeout_s=100)
    assert w.problem(149.0, False, 0.1) is None
    assert w.problem(150.5, False, 0.1) == "timeout"


def test_localization_must_be_bad_for_five_seconds():
    w = Watch(start=0.0, timeout_s=100)
    assert w.problem(1.0, False, 0.6) is None
    assert w.problem(4.0, False, 0.6) is None
    assert w.problem(5.0, False, 0.3) is None  # recovered, so the count starts again
    assert w.problem(6.0, False, 0.6) is None
    assert w.problem(11.1, False, 0.6) == "localization_lost"
