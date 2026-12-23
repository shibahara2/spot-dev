"""The tools that the VLM works with. It passes registered names only; every number is measured or calculated here."""

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from mission.press import press_button
from mission.robot import inspect_meter
from spotdemo.building import FLOORS, SERVICE_POINTS
from spotdemo.meters import METERS, meters_on
from spotdemo.thermal import EQUIPMENT, equipment_on, overheated, thermal_png
from spotdemo.verdict import deciding

POINT_LABELS = {"home": "出発地点", "elevator": "エレベーター前"} | {e.point: e.label for e in EQUIPMENT.values()}
UNREAD = ("unreadable", "disagree")  # the meter was photographed, but there is no value to rely on
MAX_FINDINGS = 3
NEAR = 0.05  # of the range: how far a reading may be off, requirement R5


@dataclass(frozen=True)
class Record:
    t: float
    kind: str  # meter, thermal, photo
    target: str
    ok: bool  # False: the inspection itself failed, for this reason
    value: float | None
    unit: str
    limit: float | None
    abnormal: bool
    reason: str | None
    picture: bytes | None
    near: bool = False  # a meter below its limit, but by less than a reading may be off


def label(target: str) -> str:
    return (METERS.get(target) or EQUIPMENT[target]).label


def _with_labels(findings: str) -> str:
    """Registered names, which hold digits and mean nothing to a reader, become labels."""
    for name in sorted([*METERS, *EQUIPMENT], key=len)[::-1]:
        findings = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", label(name), findings)
    return findings


def _point(target: str) -> str:
    return (METERS.get(target) or EQUIPMENT[target]).point


def _tool(name: str, description: str, **choices) -> dict:
    """A tool whose arguments are each one of a list of names, or free text where the list is None."""
    properties = {k: {"type": "string"} | ({"enum": list(v)} if v else {}) for k, v in choices.items()}
    parameters = {"type": "object", "properties": properties, "required": list(choices), "additionalProperties": False}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


MAX_FAILED_RIDES = 3  # each may take five minutes
BUTTONS = {"hall_call": "hall", "car_1F": "car_1", "car_2F": "car_2"}


def stops(floor: int) -> list[str]:
    """The points of a floor that the VLM may send the robot to."""
    return [name for name in FLOORS[floor].points if name not in SERVICE_POINTS]


def schema(floors: tuple[int, ...]) -> list[dict]:
    points = list(dict.fromkeys(name for floor in floors for name in stops(floor)))
    meters, equipment = meters_on(floors), equipment_on(floors)
    tools = [
        _tool("list_points", "点検地点と、そこで点検できる計器と設備の一覧を返す"),
        _tool("go_to", "登録された地点へ歩いて移動する" + ("。今いる階の地点だけ" if len(floors) > 1 else ""), point=points),
        _tool("read_meter", "今いる地点の計器を撮影して値を読む", target=meters),
        _tool("check_thermal", "今いる地点の設備を熱画像で調べ、最高温度をしきい値と比べる", target=equipment),
        _tool("capture",
              "今いる地点の計器か設備を撮影して報告書に加える。read_meterとcheck_thermalの写真は自動で載るので、普段は使わない",
              target=[*meters, *equipment], kind=["photo", "thermal"]),
        _tool("return_home", "出発地点へ戻る" + ("。別の階にいればエレベーターで戻る" if len(floors) > 1 else "")),
        _tool("report", "報告書を作って巡視を終える。測定値は記録から自動で入るので、所見に数値を書かない", findings=None),
    ]  # fmt: skip
    if len(floors) > 1:
        tools[2:2] = [
            _tool("change_floor", "エレベーターで別の階へ移動する。ボタンを押し、乗り、降りるところまで行う",
                  floor=[f"{n}F" for n in floors]),
            _tool("press_button",
                  "目の前のエレベーターのボタンを1つだけ押す。階の移動にはchange_floorを使うので、普段は使わない", button=BUTTONS),
        ]  # fmt: skip
    return tools


class Toolbox:
    def __init__(self, robot, client, log: Callable[[dict], None], floors: tuple[int, ...] = (1,), lift=None,
                 press: Callable[[str], str | None] | None = None) -> None:  # fmt: skip
        """lift is a mission.lift.Lift, needed for more than one floor."""
        self.robot, self._client, self._log = robot, client, log
        self.floors, self.lift, self.schema = floors, lift, schema(floors)
        self._failed_rides = dict.fromkeys(floors, 0)  # in a row, by the floor asked for
        self._press = press or (lift.press if lift else lambda button: press_button(robot, button))
        self.records: list[Record] = []
        self.findings: str | None = None
        self.note: str | None = None  # why there are no findings
        self.reported = False
        self._refused = 0

    def call(self, name: str, arguments: str) -> dict:
        """Run one tool. The answer always has "ok", and a "reason" when that is False."""
        given = self._arguments(name, arguments)
        self._log({"event": "tool", "name": name, "arguments": given, "t": self.robot.now()})
        if given is None:
            result = {"ok": False, "reason": "bad_arguments"}
        elif self.robot.hand.fallen and name not in ("report", "list_points"):
            result = {"ok": False, "reason": "robot_down"}
        else:
            result = getattr(self, f"_{name}")(**given)
        self._log({"event": "result", "name": name, "result": result, "t": self.robot.now()})
        return result

    def _arguments(self, name: str, text: str) -> dict | None:
        tool = next((t["function"]["parameters"] for t in self.schema if t["function"]["name"] == name), None)
        try:
            given = json.loads(text or "{}")
        except (ValueError, TypeError):
            return None
        if tool is None or not isinstance(given, dict) or given.keys() != tool["properties"].keys():
            return None
        for key, rule in tool["properties"].items():
            if not isinstance(given[key], str) or given[key] not in rule.get("enum", [given[key]]):
                return None
        return given

    def _list_points(self) -> dict:
        points = []
        for floor, name in ((floor, name) for floor in self.floors for name in stops(floor)):
            here = [{"name": x.name, "label": x.label} for x in METERS.values() if x.point == name]
            equipment = [{"name": x.name, "label": x.label} for x in EQUIPMENT.values() if x.point == name]
            points.append({"point": name, "label": POINT_LABELS[name], "floor": floor, "read_meter": here,
                           "check_thermal": equipment})  # fmt: skip
        return {"ok": True, "points": points}

    def _go_to(self, point: str) -> dict:
        if len(self.floors) > 1:
            if self.robot.at == "car":
                return {"ok": False, "reason": "in_car", "hint": "エレベーターの中です。change_floorで降りてください"}
            if self.robot.floor is None:
                return {"ok": False, "reason": "localization_lost"}
            if point not in FLOORS[self.robot.floor].points:
                return {"ok": False, "reason": "other_floor", "hint": "先にchange_floorで階を移動してください"}
        result = self.robot.go_to(point)
        if result.ok:
            return {"ok": True}
        self._give_up(lambda x: x.point == point, result.reason)
        return {"ok": False, "reason": result.reason}

    def _give_up(self, concerns, reason: str) -> None:
        """Note why the targets that this concerns could not be inspected, unless something is known about them."""
        for kind, targets in (("meter", METERS), ("thermal", EQUIPMENT)):
            for x in targets.values():
                if concerns(x) and not any(r.target == x.name for r in self.records):
                    self._keep(kind, x.name, False, None, "", None, False, reason, None)

    def _change_floor(self, floor: str) -> dict:
        number, rides = int(floor[0]), len(self.lift.rides)
        if self._failed_rides[number] >= MAX_FAILED_RIDES:
            hint = f"{floor}へは続けて失敗したので、もう試しません。行ける階の点検が残っていれば終えて、reportで報告してください"
            return {"ok": False, "reason": "gave_up", "hint": hint}
        reason = self.lift.change_floor(number)
        for ride in self.lift.rides[rides:]:
            self._log({"event": "ride"} | ride)
        if reason:
            self._failed_rides[number] += 1
            self._give_up(lambda x: x.floor == number, reason)
            return {"ok": False, "reason": reason}
        self._failed_rides[number] = 0
        return {"ok": True, "floor": floor}

    def _press_button(self, button: str) -> dict:
        in_car = button.startswith("car")
        if self.robot.at != ("car" if in_car else "elevator_call"):
            return {"ok": False, "reason": "not_here"}
        reason = self._press(BUTTONS[button] if in_car else f"hall_{self.robot.floor}")
        return {"ok": False, "reason": reason} if reason else {"ok": True}

    def _return_home(self) -> dict:
        if self.lift and self.robot.floor is not None and (self.robot.floor != 1 or self.robot.at == "car"):
            result = self._change_floor("1F")
            if not result["ok"]:
                return result
        return self._go_to("home")

    def _keep(self, kind: str, target: str, ok: bool, value, unit: str, limit, abnormal: bool, reason, picture,
              near: bool = False) -> None:  # fmt: skip
        self.records.append(Record(self.robot.now(), kind, target, ok, value, unit, limit, abnormal, reason, picture, near))

    def _read_meter(self, target: str) -> dict:
        meter = METERS[target]
        if self.robot.at != meter.point:
            return {"ok": False, "reason": "not_here"}
        reading, photo = inspect_meter(self.robot, self._client, meter)
        self._log({"event": "reading", "target": target, "answers": reading.answers, "value": reading.value})
        done = reading.ok or reading.reason in UNREAD
        value = round(reading.value, 3) if reading.ok else None
        over = reading.ok and value > meter.limit
        near = reading.ok and not over and value >= meter.limit - NEAR * meter.span
        self._keep("meter", target, done, value, meter.unit, meter.limit, over, reading.reason, photo, near)
        if not done:
            return {"ok": False, "reason": reading.reason}
        if not reading.ok:
            return {"ok": True, "readable": False, "value": None}
        return {"ok": True, "readable": True, "value": value, "unit": meter.unit, "limit": meter.limit,
                "over_limit": over, "near_limit": near}  # fmt: skip

    def _check_thermal(self, target: str) -> dict:
        equipment = EQUIPMENT[target]
        if self.robot.at != equipment.point:
            return {"ok": False, "reason": "not_here"}
        scan = self.robot.scan_thermal(equipment)
        if isinstance(scan, str):
            self._keep("thermal", target, False, None, "°C", equipment.limit_c, False, scan, None)
            return {"ok": False, "reason": scan}
        hottest, hot = round(scan.max_c, 1), overheated(scan, equipment)
        self._keep("thermal", target, True, hottest, "°C", equipment.limit_c, hot, None, thermal_png(scan.image, hottest))
        return {"ok": True, "max_c": hottest, "limit_c": equipment.limit_c, "overheated": hot}

    def _capture(self, target: str, kind: str) -> dict:
        if self.robot.at != _point(target):
            return {"ok": False, "reason": "not_here"}
        picture = self.robot.photograph(target, kind)
        if isinstance(picture, str):
            return {"ok": False, "reason": picture}
        self._keep("photo", target, True, None, "", None, False, None, picture)
        return {"ok": True}

    def abnormal(self) -> list[Record]:
        """The records that make a target abnormal."""
        return [r for r in deciding(self.records).values() if r.abnormal]

    def _report(self, findings: str) -> dict:
        findings = _with_labels(findings)
        problem = self._objection(findings)
        if problem:
            self._refused += 1
            if self._refused < MAX_FINDINGS:
                return {"ok": False} | problem
            self.close("所見は条件を満たさなかったため省略")
        else:
            self.findings, self.reported = findings, True
        return {"ok": True}

    def close(self, note: str) -> None:
        """Make the report without the VLM's words."""
        self.findings, self.note, self.reported = None, note, True

    def _objection(self, findings: str) -> dict | None:
        text = unicodedata.normalize("NFKC", findings)
        rest = text
        for name in sorted([*(m.label for m in METERS.values()), *(e.label for e in EQUIPMENT.values())], key=len)[::-1]:
            rest = re.sub(re.escape(name) + r"(?!\d)", "", rest)
        if re.search(r"\d", re.sub(r"(?<!\d)[12](階|F)", "", rest)):
            return {"reason": "no_numbers", "hint": "所見に数値を書かないでください。測定値は表に自動で入ります"}
        # A meter is named by its equipment; which of the two is meant shows in the table.
        unnamed = {EQUIPMENT[_point(r.target)].label for r in self.abnormal()}
        unnamed = sorted(name for name in unnamed if not re.search(re.escape(name) + r"(?!\d)", text.replace(" ", "")))
        return {"reason": "abnormal_not_mentioned", "targets": unnamed} if unnamed else None
