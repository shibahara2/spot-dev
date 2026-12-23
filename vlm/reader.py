"""Read a dial with the VLM. It is sometimes wrong and sure of it, so two photos must give the same value."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

from spotdemo.meters import Meter
from vlm.client import VlmClient, image_part

AGREE = 0.02  # of the full scale
MARGIN = 0.02  # a needle may rest a little outside the scale
QUESTION = (
    "この計器の針が指す値を読んでください。"
    "針や目盛りがはっきり見えないときは、推測せずreadableをfalse、valueをnullにしてください。"
)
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


@dataclass(frozen=True)
class Reading:
    ok: bool
    value: float | None
    unit: str
    answers: list  # what the VLM said to each photo
    reason: str | None  # unreadable, disagree


def _ask(client: VlmClient, photo: bytes) -> dict:
    content = [image_part(photo), {"type": "text", "text": QUESTION}]
    message = client.chat([{"role": "user", "content": content}], "read_meter", schema=ANSWER, max_tokens=200)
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
    for _ in range(3):
        photo = take()
        answers.append(_ask(client, photo) if photo else {})
        value = _value(answers[-1], meter)
        if value is not None:
            values.append(value)
        for a, b in combinations(values, 2):
            if abs(a - b) <= AGREE * meter.span:
                return Reading(True, (a + b) / 2, meter.unit, answers, None)
        if len(answers) == 2 and not values:
            break  # nothing to agree with
    return Reading(False, None, meter.unit, answers, "disagree" if len(values) > 1 else "unreadable")
