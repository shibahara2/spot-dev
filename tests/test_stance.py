from spotdemo.stance import Stance

DT = 0.02


def run(stance, seconds, moving=False, leg_speed=0.0, tilt=0.03):
    out = None
    for _ in range(round(seconds / DT)):
        out = stance.update(moving, leg_speed, tilt, DT)
    return out


def test_plants_once_the_legs_are_quiet():
    s = Stance()
    assert not run(s, 0.2)
    assert run(s, 0.5)


def test_never_plants_in_the_middle_of_a_step():
    s = Stance()
    assert not run(s, 5.0, leg_speed=2.0)
    assert not run(s, 0.2)  # quiet for a moment is not enough
    assert not run(s, 0.1, leg_speed=2.0)
    assert not run(s, 0.2)


def test_a_command_ends_it():
    s = Stance()
    assert run(s, 1.0)
    assert not run(s, DT, moving=True)


def test_leaning_over_gives_the_legs_back_for_a_while():
    s = Stance()
    assert run(s, 1.0)
    assert not run(s, DT, tilt=0.14)
    assert not run(s, 0.8)
    assert run(s, 1.0)


def test_does_not_plant_while_leaning():
    assert not run(Stance(), 3.0, tilt=0.2)
