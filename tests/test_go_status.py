from nav.watch import MAX_ATTEMPTS, Watch, after_stop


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


def test_after_stopping_the_position_is_checked_again():
    assert after_stop(0.05, attempt=1) == "arrived"
    assert after_stop(0.11, attempt=1) == "arrived"  # another try would hardly end nearer than this
    assert after_stop(0.16, attempt=1) == "again"
    assert after_stop(0.16, attempt=MAX_ATTEMPTS) == "arrived"  # within the 20 cm that are required
    assert after_stop(0.25, attempt=MAX_ATTEMPTS) == "off_target"
