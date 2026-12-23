import pytest

from mission.tools import Toolbox
from tests.fakes import FakeRobot, ScriptedVlm
from vlm.client import VlmDown


def box(robot=None, vlm=None):
    return Toolbox(robot or FakeRobot(), vlm or ScriptedVlm(), lambda event: None)


@pytest.mark.parametrize("name, arguments", [
    ("fly", "{}"), ("go_to", "{broken"), ("go_to", '{"point": "roof"}'), ("go_to", "{}"),
    ("go_to", '{"point": "home", "speed": 2}'), ("go_to", "[]"), ("go_to", '{"point": ["home"]}'),
])  # fmt: skip
def test_bad_calls_move_nothing(name, arguments):
    tools = box()
    result = tools.call(name, arguments)
    assert (result["ok"], result["reason"]) == (False, "bad_arguments") and tools.robot.did == []


def test_every_tool_offered_can_be_called():
    offered = {t["function"]["name"] for t in box().schema}
    assert offered == {"list_points", "go_to", "read_meter", "check_thermal", "capture", "report", "return_home"}


def test_a_meter_elsewhere_is_not_read():
    tools = box()
    for name, target in (("read_meter", "transformer_1_temp"), ("check_thermal", "switchboard")):
        assert tools.call(name, f'{{"target": "{target}"}}')["reason"] == "not_here"
    assert tools.robot.did == [] and tools.records == []


def at(tools, point):
    assert tools.call("go_to", f'{{"point": "{point}"}}')["ok"]
    return tools


def test_a_reading_is_judged_by_the_limit_of_the_meter():
    result = at(box(), "transformer_1").call("read_meter", '{"target": "transformer_1_temp"}')
    assert result == {"ok": True, "readable": True, "value": 62.0, "unit": "°C", "limit": 80, "over_limit": False,
                      "near_limit": False}
    tools = at(box(vlm=ScriptedVlm(dials=[(91.0, "°C")])), "transformer_1")
    assert tools.call("read_meter", '{"target": "transformer_1_temp"}')["over_limit"] is True
    assert tools.records[0].abnormal


def test_an_unreadable_meter_is_tried_once_more_from_closer():
    tools = at(box(vlm=ScriptedVlm(dials=[(None, None)])), "transformer_1")
    result = tools.call("read_meter", '{"target": "transformer_1_temp"}')
    assert result["ok"] and result["readable"] is False and result["value"] is None
    first, second = tools.robot.stands
    assert second < first


def test_a_hidden_meter_is_a_failure_with_a_reason():
    tools = at(box(FakeRobot(missing=["transformer_1_temp"])), "transformer_1")
    result = tools.call("read_meter", '{"target": "transformer_1_temp"}')
    assert (result["ok"], result["reason"]) == (False, "not_found")


def test_the_arm_is_stowed_even_when_the_vlm_goes_silent():
    class Silent(ScriptedVlm):
        def chat(self, *_, **__):
            raise VlmDown("no answer")

    tools = at(box(vlm=Silent()), "transformer_1")
    with pytest.raises(VlmDown):
        tools.call("read_meter", '{"target": "transformer_1_temp"}')
    assert tools.robot.stowed


def test_heat_is_judged_by_calculation():
    tools = at(box(FakeRobot(hot=["transformer_2"])), "transformer_2")
    result = tools.call("check_thermal", '{"target": "transformer_2"}')
    assert result == {"ok": True, "max_c": 92.0, "limit_c": 75.0, "overheated": True}


def report(tools, findings):
    import json

    return tools.call("report", json.dumps({"findings": findings}, ensure_ascii=False))


@pytest.mark.parametrize("findings", ["変圧器2が９２度です", "変圧器2で92°Cの過熱", "変圧器2は過熱、変圧器10は正常"])
def test_findings_with_numbers_are_sent_back(findings):
    tools = box()
    assert report(tools, findings)["reason"] == "no_numbers" and not tools.reported
    assert report(tools, "1階を点検し、変圧器2が過熱していました")["ok"] and tools.reported


def test_findings_must_name_what_is_abnormal():
    tools = at(box(FakeRobot(hot=["transformer_2"])), "transformer_2")
    tools.call("check_thermal", '{"target": "transformer_2"}')
    result = report(tools, "異常はありませんでした")
    assert result["reason"] == "abnormal_not_mentioned" and result["targets"] == ["変圧器2"]
    assert report(tools, "変圧器2が過熱しています")["ok"]


def test_after_three_bad_findings_the_report_is_made_without():
    tools = box()
    assert [report(tools, "92度")["ok"] for _ in range(3)] == [False, False, True]
    assert tools.reported and tools.findings is None


def test_a_fallen_robot_can_only_report():
    robot = FakeRobot()
    robot.falls_at = "transformer_1"
    tools = box(robot)
    assert tools.call("go_to", '{"point": "transformer_1"}')["reason"] == "fell"
    assert tools.call("return_home", "{}")["reason"] == "robot_down"
    assert report(tools, "転倒しました")["ok"]


def test_a_picture_goes_into_the_report():
    tools = at(box(), "switchboard")
    assert tools.call("capture", '{"target": "switchboard_current", "kind": "photo"}') == {"ok": True}
    assert tools.robot.did[-1] == ("photograph", "switchboard_current", "photo")
    assert tools.records[0].picture == b"picture"


def test_what_could_not_be_reached_is_recorded_with_the_reason():
    robot = FakeRobot(unreachable=["transformer_1"])
    tools = box(robot)
    tools.call("go_to", '{"point": "transformer_1"}')
    assert {(r.target, r.ok, r.reason) for r in tools.records} == {
        ("transformer_1_temp", False, "unreachable"), ("transformer_1", False, "unreachable")}  # fmt: skip


def test_a_failed_second_visit_does_not_hide_the_first():
    tools = at(box(), "transformer_2")
    tools.call("check_thermal", '{"target": "transformer_2"}')
    tools.robot.unreachable = ["transformer_2"]
    tools.call("go_to", '{"point": "transformer_2"}')
    assert [r.ok for r in tools.records] == [True]


def test_a_later_failure_or_normal_value_does_not_hide_the_abnormal():
    tools = at(box(FakeRobot(hot=["transformer_2"])), "transformer_2")
    tools.call("check_thermal", '{"target": "transformer_2"}')
    tools.robot.scan_thermal = lambda equipment: "timeout"
    tools.call("check_thermal", '{"target": "transformer_2"}')
    assert [r.target for r in tools.abnormal()] == ["transformer_2"]
    assert report(tools, "異常はありません")["reason"] == "abnormal_not_mentioned"
    del tools.robot.scan_thermal
    tools.robot.hot = ()
    tools.call("check_thermal", '{"target": "transformer_2"}')
    assert [r.target for r in tools.abnormal()] == ["transformer_2"]


@pytest.mark.parametrize("value, near, over", [(74.9, False, False), (75.0, True, False), (80.0, True, False), (80.5, False, True)])
def test_a_reading_just_below_the_limit_is_to_be_checked(value, near, over):
    """A reading may be off by 5 % of the range, so the limit may really be passed."""
    tools = at(box(vlm=ScriptedVlm(dials=[(value, "°C")])), "transformer_1")
    result = tools.call("read_meter", '{"target": "transformer_1_temp"}')
    assert (result["near_limit"], result["over_limit"]) == (near, over)
    assert (tools.records[0].near, tools.records[0].abnormal) == (near, over)


def test_stage_2_still_offers_floor_1_only():
    offered = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in box().schema}
    assert set(offered["go_to"]["point"]["enum"]) == {"home", "transformer_1", "transformer_2", "switchboard", "elevator"}
    assert set(offered["read_meter"]["target"]["enum"]) == {"transformer_1_temp", "switchboard_current"}
    assert set(offered["check_thermal"]["target"]["enum"]) == {"transformer_1", "transformer_2", "switchboard"}
    points = box().call("list_points", "{}")["points"]
    assert "elevator_call" not in str(points) and "switchgear" not in str(points)
