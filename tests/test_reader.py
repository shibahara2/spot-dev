import json

import pytest

from spotdemo.meters import METERS
from vlm.reader import read_meter

TEMP = METERS["transformer_1_temp"]


class Oracle:
    """Answers each picture with the value the test put into it."""

    def __init__(self):
        self.pictures = []

    def chat(self, messages, purpose, schema=None, **_):
        picture = next(p for p in messages[0]["content"] if p["type"] == "image_url")["image_url"]["url"]
        self.pictures.append(picture)
        value, unit = json.loads(__import__("base64").b64decode(picture.split(",")[1]))
        return {"role": "assistant", "content": json.dumps({"readable": value is not None, "value": value, "unit": unit})}


def read(*answers, oracle=None):
    shots = iter(json.dumps(a if isinstance(a, tuple) else (a, "°C")).encode() for a in answers)
    return read_meter(oracle or Oracle(), TEMP, lambda: next(shots))


def test_two_that_agree():
    r = read(62, 63)
    assert r.ok and r.value == pytest.approx(62.5) and r.unit == "°C"


def test_a_wild_first_answer_is_outvoted():
    assert read(97, 62, 63).value == pytest.approx(62.5)


def test_three_that_differ():
    r = read(20, 50, 80)
    assert not r.ok and r.value is None and r.reason == "disagree"


def test_unreadable_twice():
    r = read(None, None, 62)
    assert not r.ok and r.value is None and r.reason == "unreadable"


def test_wrong_unit_or_out_of_range_does_not_count():
    assert read((62, "A"), (62, "A"), (62, "A")).reason == "unreadable"
    assert read(140, 140, 140).reason == "unreadable"
    assert read((62, "℃"), (62, "°C")).value == 62


def test_agreement_costs_two_calls_only():
    oracle = Oracle()
    read(62, 63, 64, oracle=oracle)
    assert len(oracle.pictures) == 2


def test_no_photo_is_unreadable_not_a_crash():
    r = read_meter(Oracle(), TEMP, lambda: None)
    assert not r.ok and r.reason == "unreadable"


def test_an_answer_that_is_not_the_asked_form_does_not_count():
    class Rambling:
        def chat(self, *_, **__):
            return {"role": "assistant", "content": "だいたい60度です"}

    assert read_meter(Rambling(), TEMP, lambda: b"x").reason == "unreadable"


def test_neighbouring_ticks_are_not_yet_agreement():
    assert read(10, 14, 11).value == pytest.approx(10.5)
