"""A robot and a VLM for testing the mission without either."""

import json

import numpy as np

from nav.watch import GoResult
from spotdemo.thermal import Scan, equipment_on


class FakeRobot:
    def __init__(self, unreachable=(), hot=(), missing=()):
        self.at, self.did, self.stands, self.stowed = "home", [], [], True
        self.floor, self.pressed = 1, []
        self.unreachable, self.hot, self.missing, self.falls_at = unreachable, hot, missing, None
        self._t, self.hand = 0.0, self
        self.fallen = False

    def now(self):
        self._t += 1.0
        return self._t

    def go_to(self, point):
        self.did.append(("go_to", point))
        if point == self.falls_at:
            self.fallen = True
        reason = "fell" if self.fallen else "unreachable" if point in self.unreachable else None
        self.at = None if reason else point
        return GoResult(reason is None, reason, 1.0)

    def press(self, button):
        self.pressed.append(button)

    def aim(self, meter, stand_m):
        self.did.append(("aim", meter.name))
        self.stands.append(stand_m)
        self.stowed = False
        return "not_found" if meter.name in self.missing else None

    def dial_photo(self):
        return b"dial"

    def photograph(self, target, kind):
        self.did.append(("photograph", target, kind))
        return b"picture"

    def stow(self):
        self.stowed = True
        return True

    def scan_thermal(self, equipment):
        self.did.append(("scan", equipment.name))
        hottest = 92.0 if equipment.name in self.hot else equipment.surface_c
        return Scan(hottest, (1.0, 2.0, 1.5), 0.95, np.full((120, 160), hottest, np.float32))


class FakeLift:
    """Fails for these reasons one after the other (None: it works), and then works."""

    def __init__(self, robot, fails=(), stays_in_car=False):
        self.robot, self.fails, self.stays_in_car, self.asked, self.rides = robot, list(fails), stays_in_car, [], []

    def press(self, button):
        return self.robot.press(button)

    def change_floor(self, floor):
        if self.robot.floor is None:
            return "localization_lost"
        self.asked.append(floor)
        here, reason = self.robot.floor, self.fails.pop(0) if self.fails else None
        if reason is None:
            self.robot.floor, self.robot.at = floor, "elevator"
        elif self.stays_in_car:
            self.robot.at = "car"
        self.rides.append({"from": here, "to": floor, "reason": reason})
        return reason


class ScriptedVlm:
    """Reads every dial as told, and otherwise replies with the next line of its script."""

    place, model = "GPUサーバー", "fake"

    def __init__(self, script=(), dials=((62.0, "°C"),), able=True):
        self.script, self.dials, self.able, self.heard = list(script), list(dials), able, []

    def chat(self, messages, purpose, tools=None, schema=None, max_tokens=600):
        if purpose == "check":
            if tools:
                return says(("start_patrol", {}))
            return {"role": "assistant", "content": json.dumps({"number": 42 if self.able else 7})}
        if purpose == "read_meter":
            value, unit = self.dials[0] if len(self.dials) == 1 else self.dials.pop(0)
            answer = {"readable": value is not None, "value": value, "unit": unit}
            return {"role": "assistant", "content": json.dumps(answer)}
        self.heard = list(messages)
        reply = self.script[0] if len(self.script) == 1 else self.script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def says(*calls, text=None):
    """An assistant message that calls these tools."""
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [
            {"id": f"c{i}", "type": "function",
             "function": {"name": name, "arguments": a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)}}
            for i, (name, a) in enumerate(calls)
        ]  # fmt: skip
    return message


def tour(findings, skip=()):
    """The script of a VLM that inspects everything."""
    script = [says(("list_points", {}))]
    for name in equipment_on((1,)):
        if name in skip:
            continue
        script.append(says(("go_to", {"point": name})))
        meter = {"transformer_1": "transformer_1_temp", "switchboard": "switchboard_current"}.get(name)
        if meter:
            script.append(says(("read_meter", {"target": meter})))
        script.append(says(("check_thermal", {"target": name})))
    return [*script, says(("return_home", {})), says(("report", {"findings": findings})), says(text="終わりました")]
