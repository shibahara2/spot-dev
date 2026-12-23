import json

from mission.loop import run
from mission.tools import Toolbox
from tests.fakes import FakeLift, FakeRobot, ScriptedVlm, says, tour
from vlm.client import VlmDown


def mission(script, robot=None, **vlm):
    robot, client, log = robot or FakeRobot(), ScriptedVlm(script, **vlm), []
    tools = Toolbox(robot, client, log.append)
    return run("1階を点検して", client, tools, log.append), tools, client, log


def test_a_whole_round():
    ended, tools, _, log = mission(tour("変圧器2が過熱しています"), FakeRobot(hot=["transformer_2"]),
                                   dials=[(62, "°C"), (62, "°C"), (80, "A"), (80, "A")])  # fmt: skip
    assert ended == "reported" and tools.robot.at == "home"
    assert [(r.target, r.ok, r.abnormal) for r in tools.records] == [
        ("transformer_1_temp", True, False), ("transformer_1", True, False), ("transformer_2", True, True),
        ("switchboard_current", True, False), ("switchboard", True, False),
    ]  # fmt: skip
    json.dumps(log)  # every event can be written down


def test_two_calls_at_once_run_one():
    both = says(("go_to", {"point": "transformer_1"}), ("go_to", {"point": "transformer_2"}))
    _, tools, client, _ = mission([both, says(("report", {"findings": "なし"}))])
    assert tools.robot.did == [("go_to", "transformer_1")]
    answers = {m["tool_call_id"]: json.loads(m["content"]) for m in client.heard if m["role"] == "tool"}
    assert answers["c0"]["ok"] and answers["c1"] == {"ok": False, "reason": "one_at_a_time"}


def test_text_without_a_report_is_nudged_once():
    ended, tools, client, _ = mission([says(text="はい")])
    assert ended == "no_report" and len([m for m in client.heard if m["role"] == "user"]) == 2
    ended, *_ = mission([says(text="はい"), says(("report", {"findings": "なし"}))])
    assert ended == "reported"


def test_endless_calls_end_at_home():
    ended, tools, _, _ = mission([says(("go_to", {"point": "elevator"}))])
    assert ended == "tool_limit" and tools.robot.did.count(("go_to", "elevator")) == 40
    assert tools.robot.did[-1] == ("go_to", "home")


def test_silence_stops_where_it_stands():
    ended, tools, _, log = mission([says(("go_to", {"point": "transformer_1"})), VlmDown("no answer")])
    assert ended == "vlm_down" and tools.robot.did == [("go_to", "transformer_1")] and tools.robot.stowed
    assert "no answer" in json.dumps(log)


def test_no_vision_never_sets_off():
    ended, tools, _, _ = mission(tour("なし"), able=False)
    assert ended == "no_vision" and tools.robot.did == []


def test_what_the_server_adds_to_a_message_is_not_sent_back():
    odd = says(("list_points", {})) | {"reasoning_content": "...", "refusal": None}
    _, _, client, _ = mission([odd, says(("report", {"findings": "なし"}))])
    assert all(m.keys() <= {"role", "content", "tool_calls", "tool_call_id"} for m in client.heard)


def test_broken_calls_from_the_server_are_answered():
    no_id, no_function = says(("list_points", {})), {"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]}
    del no_id["tool_calls"][0]["id"]
    as_object = says(("go_to", {"point": "transformer_1"}))
    as_object["tool_calls"][0]["function"]["arguments"] = {"point": "transformer_1"}
    ended, tools, client, _ = mission([no_id, no_function, no_id, as_object, says(("report", {"findings": "なし"}))])
    assert ended == "reported" and tools.robot.did == [("go_to", "transformer_1")]
    asked = [c["id"] for m in client.heard for c in m.get("tool_calls", [])]
    answers = [m for m in client.heard if m["role"] == "tool"]
    assert asked == [m["tool_call_id"] for m in answers] and len(set(asked)) == 4
    assert json.loads(answers[1]["content"])["reason"] == "bad_arguments"


def test_arguments_that_are_not_json_are_not_sent_back():
    """A server that parses them again would refuse the whole conversation."""
    ended, _, client, _ = mission([says(("go_to", '{"point": "tra')), says(("report", {"findings": "なし"}))])
    assert ended == "reported"
    (call,) = [c for m in client.heard for c in m.get("tool_calls", [])]
    assert json.loads(call["function"]["arguments"]) == {}
    (answer,) = [m for m in client.heard if m["role"] == "tool"]
    assert json.loads(answer["content"])["reason"] == "bad_arguments"


def test_the_vlm_hears_of_the_elevator_only_when_there_are_two_floors():
    _, _, client, _ = mission([says(("report", {"findings": "なし"}))])
    assert "change_floor" not in client.heard[0]["content"]
    robot, client = FakeRobot(), ScriptedVlm([says(("report", {"findings": "なし"}))])
    tools = Toolbox(robot, client, lambda e: None, floors=(1, 2), lift=FakeLift(robot))
    run("1階と2階を点検して", client, tools, lambda e: None)
    assert "change_floor" in client.heard[0]["content"]
