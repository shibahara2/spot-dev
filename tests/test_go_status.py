import itertools
import math

from nav.watch import APPROACH_M, MAX_ATTEMPTS, Watch, after_stop, controller
from spotdemo.building import AT_THE_ELEVATOR, FLOORS, SERVICE_POINTS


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


def test_the_last_half_metre_is_walked_without_turning_first():
    assert controller(2.0) == "FollowPath"
    assert controller(APPROACH_M - 0.01, "FollowPath") == "Approach"
    assert controller(APPROACH_M + 0.1, "Approach") == "Approach"  # sliding out again must not start another turn


def test_from_the_elevator_button_to_its_door_the_robot_sidesteps():
    button, door = AT_THE_ELEVATOR["elevator_call"], AT_THE_ELEVATOR["elevator"]
    assert controller(math.hypot(button.x - door.x, button.y - door.y)) == "Approach"


def test_between_inspection_points_the_robot_turns_first():
    for floor in FLOORS.values():
        points = [p for name, p in floor.points.items() if name not in SERVICE_POINTS]
        for a, b in itertools.combinations(points, 2):
            assert controller(math.hypot(a.x - b.x, a.y - b.y)) == "FollowPath"
