import pytest

from mission.tools import Toolbox
from tests.fakes import FakeLift, FakeRobot, ScriptedVlm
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


def test_registered_names_in_the_findings_become_labels():
    """The VLM wrote these in the first missions over two floors, and the report went out without its findings."""
    tools = at(box(FakeRobot(hot=["transformer_2"])), "transformer_2")
    tools.call("check_thermal", '{"target": "transformer_2"}')
    assert report(tools, "transformer_2が過熱しています。transformer_1_tempは92度です。")["reason"] == "no_numbers"
    assert report(tools, "transformer_20が過熱しています")["reason"] == "no_numbers"
    assert report(tools, "transformer_2が過熱しています。transformer_1_tempは読取不可でした。")["ok"]
    assert tools.findings == "変圧器2が過熱しています。変圧器1 温度計は読取不可でした。"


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


def two(robot=None, vlm=None, lift=None):
    robot = robot or FakeRobot()
    return Toolbox(robot, vlm or ScriptedVlm(), lambda event: None, floors=(1, 2), lift=lift or FakeLift(robot), press=robot.press)


def test_two_floors_offer_more():
    offered = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in two().schema}
    assert offered.keys() == {"list_points", "go_to", "read_meter", "check_thermal", "capture", "report", "return_home",
                              "change_floor", "press_button"}
    assert {"switchgear_1", "home", "elevator"} <= set(offered["go_to"]["point"]["enum"])
    assert "elevator_call" not in offered["go_to"]["point"]["enum"]
    assert set(offered["change_floor"]["floor"]["enum"]) == {"1F", "2F"}
    points = two().call("list_points", "{}")["points"]
    assert {(p["point"], p["floor"]) for p in points} >= {("home", 1), ("switchgear_1", 2), ("elevator", 1), ("elevator", 2)}


def test_one_floor_does_not_know_the_elevator():
    assert box().call("change_floor", '{"floor": "2F"}')["reason"] == "bad_arguments"


def test_a_point_on_the_other_floor_is_refused_without_moving():
    tools = two()
    result = tools.call("go_to", '{"point": "switchgear_1"}')
    assert (result["ok"], result["reason"]) == (False, "other_floor") and tools.robot.did == [] and tools.records == []
    assert tools.call("change_floor", '{"floor": "2F"}') == {"ok": True, "floor": "2F"}
    assert tools.call("go_to", '{"point": "switchgear_1"}')["ok"]
    assert tools.call("go_to", '{"point": "home"}')["reason"] == "other_floor"


def test_a_meter_upstairs_is_read_there():
    tools = two(vlm=ScriptedVlm(dials=[(6.6, "kV")]))
    tools.call("change_floor", '{"floor": "2F"}')
    result = at(tools, "switchgear_1").call("read_meter", '{"target": "switchgear_1_voltage"}')
    assert result["value"] == 6.6 and not result["over_limit"]


def test_nothing_but_the_elevator_moves_it_out_of_the_car():
    robot = FakeRobot()
    lift = FakeLift(robot, fails=["button_failed"], stays_in_car=True)
    tools = two(robot, lift=lift)
    assert tools.call("change_floor", '{"floor": "2F"}')["reason"] == "button_failed"
    assert tools.call("go_to", '{"point": "transformer_1"}')["reason"] == "in_car" and robot.did == []
    assert not any(r.target == "transformer_1" for r in tools.records)  # floor 1 was not given up
    assert tools.call("change_floor", '{"floor": "2F"}')["ok"]


def test_going_home_from_above_takes_the_elevator():
    robot = FakeRobot()
    tools = two(robot)
    tools.call("change_floor", '{"floor": "2F"}')
    assert tools.call("return_home", "{}")["ok"]
    assert (robot.floor, robot.at) == (1, "home") and tools.lift.asked == [2, 1]


def test_going_home_out_of_the_car_takes_the_elevator_too():
    robot = FakeRobot()
    tools = two(robot, lift=FakeLift(robot, fails=["button_failed"], stays_in_car=True))
    tools.call("change_floor", '{"floor": "2F"}')
    assert tools.call("return_home", "{}")["ok"] and robot.at == "home"


def test_a_way_home_that_fails_says_why():
    robot = FakeRobot()
    tools = two(robot, lift=FakeLift(robot, fails=[None, "door_missed"]))
    tools.call("change_floor", '{"floor": "2F"}')
    assert tools.call("return_home", "{}")["reason"] == "door_missed" and robot.floor == 2


def test_a_failed_ride_leaves_the_upper_floor_not_inspected_with_the_reason():
    robot = FakeRobot()
    tools = two(robot, lift=FakeLift(robot, fails=["door_missed"]))
    assert tools.call("change_floor", '{"floor": "2F"}') == {"ok": False, "reason": "door_missed"}
    assert {(r.kind, r.target, r.reason) for r in tools.records} == {
        ("meter", "switchgear_1_voltage", "door_missed"), ("meter", "switchgear_2_temp", "door_missed"),
        ("thermal", "switchgear_1", "door_missed"), ("thermal", "switchgear_2", "door_missed"),
        ("thermal", "battery_rack", "door_missed")}  # fmt: skip


def test_a_single_button_is_only_pressed_where_it_is():
    robot = FakeRobot()
    tools = two(robot)
    assert tools.call("press_button", '{"button": "hall_call"}')["reason"] == "not_here"
    assert tools.call("press_button", '{"button": "car_2F"}')["reason"] == "not_here"
    robot.at = "elevator_call"
    assert tools.call("press_button", '{"button": "hall_call"}')["ok"]
    robot.at = "car"
    assert tools.call("press_button", '{"button": "car_2F"}')["ok"]
    assert robot.pressed == ["hall_1", "car_2"]


def test_a_robot_that_lost_its_floor_does_not_walk():
    robot = FakeRobot()
    tools = two(robot)
    robot.floor = robot.at = None
    assert tools.call("go_to", '{"point": "home"}')["reason"] == "localization_lost"
    assert tools.call("return_home", "{}")["reason"] == "localization_lost" and robot.did == []


def test_floors_may_be_named_in_the_findings():
    assert report(two(), "1階と2Fを点検し、開閉装置1も正常でした")["ok"]


def test_after_three_failed_rides_in_a_row_it_is_told_to_stop_trying():
    robot = FakeRobot()
    tools = two(robot, lift=FakeLift(robot, fails=["car_blocked"] * 3))
    for _ in range(3):
        assert tools.call("change_floor", '{"floor": "2F"}')["reason"] == "car_blocked"
    result = tools.call("change_floor", '{"floor": "2F"}')
    assert (result["ok"], result["reason"]) == (False, "gave_up") and "report" in result["hint"]
    assert tools.lift.asked == [2, 2, 2]


def test_a_ride_that_works_clears_the_count_and_the_way_home_has_its_own():
    robot = FakeRobot()
    tools = two(robot, lift=FakeLift(robot, fails=["door_missed"] * 2 + [None] + ["door_missed"] * 2))
    for _ in range(3):
        last = tools.call("change_floor", '{"floor": "2F"}')
    assert last["ok"]
    assert [tools.call("return_home", "{}")["ok"] for _ in range(3)] == [False, False, True]
