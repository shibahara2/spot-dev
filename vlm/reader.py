"""Read a dial with the VLM. It is sometimes wrong and sure of it, so two answers must give the same value.

Asked twice in the same way it repeats its mistakes, mostly near the start of the scale. So the second photo is put
to it differently: it must also name the numbers beside the needle. If the two differ there is no value; a third
answer would not settle it, because the mistakes are often the same ones.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass

from spotdemo.meters import Meter
from vlm.client import VlmClient, image_part

AGREE = 0.02  # of the full scale
MARGIN = 0.02  # a needle may rest a little outside the scale
_READ = "この計器の針が指す値を読んでください。"
_BETWEEN = "まず針の先端のすぐ両側にある数字を2つ見つけ、値がその2つの間に入ることを確かめてください。"
_HONEST = "針や目盛りがはっきり見えないときは、推測せずreadableをfalse、valueをnullにしてください。"
ANSWER = {
    "type": "object",
    "properties": {
        "readable": {"type": "boolean"},
        "value": {"type": ["number", "null"]},
        "unit": {"type": ["string", "null"]},
    },
    "required": ["readable", "value", "unit"],
    "additionalProperties": False,
}
_NUMBER = {"type": ["number", "null"]}
ANSWER_BETWEEN = ANSWER | {
    "properties": {"number_before": _NUMBER, "number_after": _NUMBER} | ANSWER["properties"],
    "required": ["number_before", "number_after", *ANSWER["required"]],
}
# How the first and the second photo are put to the VLM: question and form of the answer.
WAYS = ((_READ + _HONEST, ANSWER), (_READ + _BETWEEN + _HONEST, ANSWER_BETWEEN))


@dataclass(frozen=True)
class Reading:
    ok: bool
    value: float | None
    unit: str
    answers: list  # what the VLM said to each photo
    reason: str | None  # unreadable, disagree


def _ask(client: VlmClient, photo: bytes, question: str, form: dict) -> dict:
    content = [image_part(photo), {"type": "text", "text": question}]
    message = client.chat([{"role": "user", "content": content}], "read_meter", schema=form, max_tokens=200)
    try:
        answer = json.loads(message["content"])
        return answer if isinstance(answer, dict) else {}
    except (ValueError, LookupError, TypeError):
        return {}


def _value(answer: dict, meter: Meter) -> float | None:
    """The value, if the answer can be one of this meter."""
    value = answer.get("value")
    if answer.get("readable") is not True or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if str(answer.get("unit")).strip().replace("℃", "°C") != meter.unit:
        return None
    slack = MARGIN * meter.span
    return float(value) if meter.low - slack <= value <= meter.high + slack else None


def read_meter(client: VlmClient, meter: Meter, take: Callable[[], bytes | None]) -> Reading:
    """take() makes a new photo of the dial each time. The meter's range is not told to the VLM."""
    answers, values = [], []
    for question, form in WAYS:
        photo = take()
        answers.append(_ask(client, photo, question, form) if photo else {})
        value = _value(answers[-1], meter)
        if value is None:
            return Reading(False, None, meter.unit, answers, "unreadable")
        values.append(value)
    if abs(values[0] - values[1]) > AGREE * meter.span:
        return Reading(False, None, meter.unit, answers, "disagree")
    return Reading(True, sum(values) / 2, meter.unit, answers, None)
