"""What the screen says, told from the mission's own diary."""

import json
from pathlib import Path

import pytest

from mission.tools import schema
from screen.story import LIFT_STEPS, Story

START = {"event": "start", "instruction": "1階と2階の計器を確認して", "place": "同一PC", "model": "qwen"}
VLM = {"event": "vlm", "purpose": "mission", "place": "同一PC", "model": "qwen", "seconds": 1.5, "sent_bytes": 2048,
       "received_bytes": 1024, "prompt_tokens": 100, "completion_tokens": 10, "error": None}  # fmt: skip


def tool(name, **arguments):
    return {"event": "tool", "name": name, "arguments": arguments, "t": 1.0}


def result(name, **given):
    return {"event": "result", "name": name, "result": given, "t": 2.0}


def told(*events):
    story = Story()
    for event in events:
        story.feed(event)
    return story.state()


def test_a_tool_shows_its_label_while_it_runs_and_its_result_after():
    asked = tool("read_meter", target="switchgear_1_voltage")
    (row,) = told(START, asked)["tools"]
    assert "開閉装置1 電圧計" in row["text"] and "switchgear" not in row["text"] and row["result"] is None
    good = {"ok": True, "readable": True, "value": 6.6, "unit": "kV", "limit": 7.5, "over_limit": False, "near_limit": False}
    (row,) = told(START, asked, result("read_meter", **good))["tools"]
    assert row["result"] == "6.6 kV 正常" and row["style"] == "ok"


@pytest.mark.parametrize("name, given, words, style", [
    ("read_meter", {"ok": True, "readable": True, "value": 9.0, "unit": "kV", "over_limit": True, "near_limit": False}, "9.0 kV 異常", "bad"),
    ("read_meter", {"ok": True, "readable": True, "value": 7.4, "unit": "kV", "over_limit": False, "near_limit": True}, "7.4 kV 要確認", "check"),
    ("read_meter", {"ok": True, "readable": False, "value": None}, "読み取り不可", "unknown"),
    ("read_meter", {"ok": False, "reason": "not_found"}, "計器が見つからない", "unknown"),
])  # fmt: skip
def test_verdicts(name, given, words, style):
    (row,) = told(START, tool(name, target="switchgear_1_voltage"), result(name, **given))["tools"]
    assert (row["result"], row["style"]) == (words, style)


def test_heat():
    asked = tool("check_thermal", target="switchgear_2")
    (row,) = told(START, asked, result("check_thermal", ok=True, max_c=92.1, limit_c=70, overheated=True))["tools"]
    assert row["result"] == "最高 92.1 °C 異常" and row["style"] == "bad"


def test_between_two_tools_the_vlm_is_deciding():
    state = told(START, VLM, tool("list_points"), result("list_points", ok=True, points=[]))
    assert "判断" in state["doing"] and state["where"] == "VLM（同一PC）"
    state = told(START, VLM, tool("go_to", point="transformer_1"))
    assert "経路計画" in state["doing"] and state["where"] == "ロボット側"


def test_every_tool_and_every_step_of_a_ride_has_a_sentence():
    for name in (t["function"]["name"] for t in schema((1, 2))):
        state = told(START, tool(name))
        assert state["doing"] and "判断" not in state["doing"] and name not in state["tools"][0]["text"]
    said = [told(START, tool("change_floor", floor="2F"), {"event": "step", "step": s, "t": 1.0})["doing"] for s in LIFT_STEPS]
    assert len(set(said)) == len(said) == 5


def test_a_silent_vlm_is_shown_as_an_error_not_as_deciding():
    state = told(START, VLM | {"error": "no answer: timed out"}, {"event": "end", "ended": "vlm_down", "detail": "no answer"})
    assert "VLM" in state["error"] and "停止" in state["error"] and "判断" not in state["doing"] and state["ended"] == "vlm_down"
    assert told(START, VLM, {"event": "end", "ended": "reported", "detail": None})["error"] is None


def test_a_model_on_this_pc_is_never_called_offloaded():
    vlm = told(START, VLM)["vlm"]
    assert vlm["place"] == "同一PC" and vlm["offloaded"] is False
    assert told(START | {"place": "gpu-a"}, VLM | {"place": "gpu-a"})["vlm"]["offloaded"] is True


def test_the_costs_add_up_and_failed_calls_count_no_time():
    vlm = told(START, VLM, VLM | {"seconds": 0.5}, VLM | {"seconds": 60.0, "error": "x"})["vlm"]
    assert (vlm["calls"], vlm["last_s"], vlm["median_s"], vlm["sent_kb"], vlm["received_kb"], vlm["tokens"]) == (3, 0.5, 1.0, 6.0, 3.0, 330)


def test_a_new_start_forgets_the_mission_before():
    state = told(START, VLM, tool("list_points"), {"event": "end", "ended": "vlm_down", "detail": None}, START)
    assert state["tools"] == [] and state["error"] is state["ended"] is None and state["vlm"]["calls"] == 0 and state["floor"] == 1


def test_a_refused_call_of_the_vlm_does_not_break_the_screen():
    state = told(START, {"event": "tool", "name": "fly", "arguments": None, "t": 1.0}, result("fly", ok=False, reason="bad_arguments"))
    assert state["tools"][0]["style"] == "unknown"


def test_every_event_of_a_recorded_mission_can_be_told():
    story, floors = Story(), []
    assert story.state()["doing"]
    for line in (Path(__file__).parent / "data/mission.jsonl").read_text().splitlines():
        story.feed(json.loads(line))
        state = story.state()
        json.dumps(state)
        floors.append(state["floor"])
        assert state["doing"] and state["where"]
    assert state["ended"] == "reported" and 2 in floors and floors[-1] == 1
    assert all(row["result"] for row in state["tools"]) and [r["style"] for r in state["tools"]].count("bad") == 1


def test_the_way_to_the_elevator_is_a_walk():
    story = Story()
    story.feed({"event": "start", "instruction": "x", "place": "同一PC", "model": "m"})
    story.feed({"event": "tool", "name": "change_floor", "arguments": {"floor": "2F"}, "t": 1.0})
    assert "歩" in story.state()["doing"]


def reading(*more):
    story = Story()
    for event in ({"event": "start", "instruction": "x", "place": "同一PC", "model": "m"},
                  {"event": "tool", "name": "read_meter", "arguments": {"target": "transformer_1_temp"}, "t": 1.0}, *more):  # fmt: skip
        story.feed(event)
    return story.state()


LOST = {"event": "vlm", "purpose": "read_meter", "seconds": 60.0, "error": "no answer", "sent_bytes": 1, "received_bytes": 0,
        "prompt_tokens": None, "completion_tokens": None}  # fmt: skip


def test_a_vlm_that_falls_silent_during_a_reading_is_told_at_once():
    state = reading(LOST)
    assert "VLM" in state["error"] and "応答" in state["doing"] and state["where"] == "ロボット側"
    assert reading(LOST, LOST | {"error": None})["error"] is None  # it answers again


def test_nothing_is_running_any_more_after_the_end():
    state = reading(LOST, {"event": "end", "ended": "vlm_down", "detail": "x"})
    assert state["tools"][-1]["result"] == "中断" and "停止" in state["error"]


def test_a_demo_that_broke_says_so_instead_of_seeming_to_work():
    state = reading({"event": "end", "ended": "broken"})
    assert state["error"] and state["doing"] == state["error"] and state["tools"][-1]["result"] == "中断"
