from stage0.load_test import judge

GOOD = {"answers": ["a room"] * 10, "wanted": 10, "simulator_alive": True, "free_gb": 70.0}


def test_good_run_passes():
    assert judge(**GOOD)


def test_one_empty_answer_fails():
    assert not judge(**GOOD | {"answers": ["a room"] * 9 + [" "]})


def test_missing_answers_fail():
    assert not judge(**GOOD | {"answers": ["a room"] * 9})


def test_run_without_the_simulator_fails():
    assert not judge(**GOOD | {"simulator_alive": False})


def test_too_little_memory_fails():
    assert not judge(**GOOD | {"free_gb": 9.0})
