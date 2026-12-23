import io
import json

import pytest

from spotdemo.meters import METERS, draw_dial
from vlm.reader import read_meter

TEMP = METERS["transformer_1_temp"]


PHOTO = io.BytesIO()
draw_dial(TEMP, 62, 128).save(PHOTO, "PNG")


class Oracle:
    """Gives the test's answers in order, and keeps what it was asked."""

    def __init__(self, answers):
        self.answers, self.asked = list(answers), []

    def chat(self, messages, purpose, schema=None, **_):
        picture, text = messages[0]["content"]
        self.asked.append((picture["image_url"]["url"], text["text"]))
        value, unit = self.answers.pop(0)
        return {"role": "assistant", "content": json.dumps({"readable": value is not None, "value": value, "unit": unit})}


def ask(*answers):
    oracle = Oracle(a if isinstance(a, tuple) else (a, "°C") for a in answers)
    return read_meter(oracle, TEMP, PHOTO.getvalue), oracle


def read(*answers):
    return ask(*answers)[0]


def test_two_that_agree():
    r = read(62, 63)
    assert r.ok and r.value == pytest.approx(62.5) and r.unit == "°C"


def test_a_disagreement_is_not_settled_by_a_vote():
    """The VLM can give the same wrong value to two of three photos."""
    r = read(8, 15, 15)
    assert not r.ok and r.value is None and r.reason == "disagree"


def test_unreadable_twice():
    r = read(None, None)
    assert not r.ok and r.value is None and r.reason == "unreadable"


def test_one_that_cannot_read_it_is_enough_to_give_up():
    assert read(62, None).reason == read(None, 62).reason == "unreadable"


def test_wrong_unit_or_out_of_range_does_not_count():
    assert read((62, "A"), (62, "A")).reason == "unreadable"
    assert read(140, 140).reason == "unreadable"
    assert read((62, "℃"), (62, "°C")).value == 62


def test_the_same_photo_is_never_asked_about_in_the_same_way():
    """Asked twice alike, the VLM makes the same mistake twice, and it would pass for agreement."""
    _, oracle = ask(62, 62)
    assert len(set(oracle.asked)) == 2


def test_no_photo_is_unreadable_not_a_crash():
    r = read_meter(Oracle([]), TEMP, lambda: None)
    assert not r.ok and r.reason == "unreadable"


def test_an_answer_that_is_not_the_asked_form_does_not_count():
    class Rambling:
        def chat(self, *_, **__):
            return {"role": "assistant", "content": "だいたい60度です"}

    assert read_meter(Rambling(), TEMP, PHOTO.getvalue).reason == "unreadable"


def test_neighbouring_ticks_are_not_yet_agreement():
    assert read(10, 14).reason == "disagree"
