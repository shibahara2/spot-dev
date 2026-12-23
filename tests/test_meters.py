import numpy as np
import pytest

from spotdemo.building import FLOORS
from spotdemo.meters import METERS, draw_dial, draw_face, meters_on, needle_angle, sweep


def test_needle_ends():
    m = METERS["transformer_1_temp"]
    assert np.degrees(needle_angle(m, 0)) == pytest.approx(225)
    assert np.degrees(needle_angle(m, 50)) == pytest.approx(90)
    assert np.degrees(needle_angle(m, 100)) == pytest.approx(-45)


@pytest.mark.parametrize("meter", METERS.values(), ids=METERS)
def test_every_meter_is_on_its_equipment_and_in_front_of_its_point(meter):
    floor = FLOORS[meter.floor]
    box = next(b for b in floor.boxes if b.name == meter.point)
    point, normal = floor.points[meter.point], np.array([np.cos(meter.yaw), np.sin(meter.yaw)])
    surface = np.array(box.centre[:2]) + normal * box.size[1] / 2
    assert (np.array(meter.centre[:2]) - surface) @ normal == pytest.approx(0.03)
    assert abs(meter.centre[0] - point.x) <= 0.01
    assert np.cos(point.yaw - meter.yaw) == pytest.approx(-1)  # the robot faces the dial


def test_the_needle_points_where_the_value_is():
    m = METERS["transformer_1_temp"]
    dial, face = (np.asarray(p, dtype=int) for p in (draw_dial(m, 100, 400), draw_face(m, 400)))
    ys, xs = np.nonzero(np.abs(dial - face).sum(-1) > 200)
    far = np.hypot(xs - 200, ys - 200) > 100
    assert xs[far].min() > 250 and ys[far].min() > 250  # 100 is at the lower right


def test_a_sweep_covers_the_whole_range_once():
    m = METERS["switchboard_current"]
    values = sorted(v[m.name] for v in sweep(METERS, seed=3))
    assert len(values) == 8
    for i, value in enumerate(values):  # one in each eighth of 3-97 %
        assert 150 * (0.03 + 0.94 * i / 8) <= value <= 150 * (0.03 + 0.94 * (i + 1) / 8)
    orders = [[v[m.name] for v in sweep(METERS, seed=s)] for s in (3, 4)]
    assert orders[0] != sorted(orders[0]) and orders[0] != orders[1]


def test_every_floor_has_its_own_meters():
    assert set(meters_on((1,))) == {"transformer_1_temp", "switchboard_current"}
    assert set(meters_on((2,))) == {"switchgear_1_voltage", "switchgear_2_temp"}
    assert meters_on((1, 2)) == METERS
