"""The one command for the demo, without a simulator."""

import json
import signal
import socket
import subprocess
import sys
import time

import pytest

from stage1.run import SessionError
from stage2 import run as stage2
from stage4.run import REPO, Needs, arguments, demo, mission_arguments, problems, run_series
from tests.test_run import alive

GOOD = Needs(isaac=True, ros_image=True, chrome="/usr/bin/x", display=True, port_free=True, memory_gb=90, disk_gb=50, vlm=None)


def test_nothing_is_said_when_everything_is_there():
    assert problems(GOOD) == []


@pytest.mark.parametrize(
    ("wrong", "word"),
    [
        ({"isaac": False}, "Isaac Sim"),
        ({"ros_image": False}, "ROS"),
        ({"chrome": None}, "Chrome"),
        ({"display": False}, "画面"),
        ({"port_free": False}, "8765"),
        ({"memory_gb": 39.0}, "メモリ"),
        ({"disk_gb": 4.0}, "ディスク"),
        ({"vlm": "vlm_down: refused"}, "VLM"),
        ({"vlm": "no_vision"}, "画像"),
        ({"vlm": "no_tools"}, "tool"),
    ],
)
def test_each_thing_that_is_missing_is_told_in_one_line(wrong, word):
    (line,) = problems(GOOD._replace(**wrong))
    assert word in line and "\n" not in line


def test_a_run_without_a_browser_needs_neither_chrome_nor_a_display():
    assert problems(GOOD._replace(chrome=None, display=False), browser=False) == []


def test_the_port_that_was_asked_for_is_the_one_that_is_told():
    assert "9000" in problems(GOOD._replace(port_free=False), port=9000)[0]


def test_the_demo_is_the_mission_that_was_decided():
    m = mission_arguments(arguments(["demo", "--seed", "313"]))
    assert m.floors == [1, 2] and m.hot == ["switchgear_2=92"] and m.seed == 313 and m.view and not m.screen
    assert m.box == [["aisle", "6.5", "2.5", "0.8", "0.8", "0.8", "transformer_1"]]
    assert m.say == "1階と2階の計器を確認して、異常があれば報告して" and m.timeout >= 3600


def test_the_short_demo_stays_on_its_floor_and_one_may_say_something_else():
    m = mission_arguments(arguments(["demo", "--floors", "1", "--say", "変圧器だけ見て"]))
    assert m.floors == [1] and m.hot == ["transformer_2=92"] and m.say == "変圧器だけ見て"
    assert "2階" not in mission_arguments(arguments(["demo", "--floors", "1"])).say


def series(tmp_path, outcomes):
    """One entry for each run: True, False, or None for a run that leaves no result at all."""
    left, seen = list(outcomes), []

    def one(name, seed):
        seen.append(seed)
        if (passed := left.pop(0)) is not None:
            metrics = {"starts": 1, "reason": None} if passed else {"starts": 2, "error": "sim ended"}
            (tmp_path / f"{name}.json").write_text(json.dumps({"passed": passed, "metrics": metrics}))

    code = run_series([321, 322, 323, 324, 325], one, tmp_path)
    assert seen == [321, 322, 323, 324, 325]  # all five, whatever happens
    return code, json.loads((tmp_path / "series_321.json").read_text())


def test_four_of_five_pass_and_three_do_not(tmp_path):
    code, result = series(tmp_path, [False, True, True, True, True])
    assert code == 0 and result["passed"] and [r["passed"] for r in result["metrics"]["runs"]] == [False, True, True, True, True]
    assert result["metrics"]["runs"][0]["starts"] == 2 and result["metrics"]["runs"][0]["error"] == "sim ended"
    assert series(tmp_path, [True, False, True, True, False])[0] == 1


def test_a_run_that_leaves_nothing_counts_as_failed_even_if_an_old_result_lies_there(tmp_path):
    (tmp_path / "series_321_322.json").write_text('{"passed": true, "metrics": {}}')
    code, result = series(tmp_path, [True, None, True, None, True])
    assert code == 1 and [r["passed"] for r in result["metrics"]["runs"]] == [True, False, True, False, True]


def test_ctrl_c_during_a_series_ends_the_run_and_nothing_else(tmp_path):
    bystander = subprocess.Popen(["sleep", "60"])
    code = f"""
import sys; sys.path.insert(0, {str(REPO)!r})
from stage1.run import exit_cleanly_when_terminated
from stage4.run import run_to_the_end
exit_cleanly_when_terminated()
run_to_the_end(["bash", "-c", "trap 'sleep 1; echo cleaned; exit' TERM; echo $$; while :; do sleep 0.1; done"])
"""
    try:
        runner = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        pid = int(runner.stdout.readline())
        runner.send_signal(signal.SIGINT)
        assert runner.stdout.readline() == "cleaned\n"  # it was given the time to clean up
        runner.wait(30)
        time.sleep(0.1)
        assert not alive(pid) and bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


def test_a_port_in_use_is_seen():
    from stage4.run import port_free

    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        assert not port_free(port)
    assert port_free(port)


def test_a_demo_that_breaks_leaves_a_word_for_the_screen(tmp_path, monkeypatch):
    monkeypatch.setattr(stage2, "RESULTS", tmp_path)

    def breaks(args):
        raise SessionError("nav ended with exit code 1")

    monkeypatch.setitem(stage2.MODES, "mission", breaks)
    diary = tmp_path / "demo_mission.jsonl"
    assert stage2.execute(mission_arguments(arguments(["demo"]))) == 1
    assert json.loads(diary.read_text())["ended"] == "broken"  # it had not even begun
    diary.write_text('{"event": "start"}\n{"event": "to')
    stage2.execute(mission_arguments(arguments(["demo"])))
    assert json.loads(diary.read_text().splitlines()[-1])["ended"] == "broken"


class Shown:
    """Stands in for the screen and the window, and notes the order of things."""

    def __init__(self, monkeypatch, tmp_path, closed=False):
        self.told, self.closed = [], closed
        monkeypatch.setattr("stage4.run.RESULTS", tmp_path)
        monkeypatch.setattr("stage4.run.check", lambda args: 0)
        monkeypatch.setattr(stage2, "discard_results", lambda name: self.told.append("discard"))
        monkeypatch.setattr("stage4.run.start_screen", lambda *_: self.told.append("screen"))
        monkeypatch.setattr("stage4.run.open_browser", lambda *_: self)
        monkeypatch.setattr(stage2, "execute", lambda args: self.told.append("mission") or 0)
        monkeypatch.setattr("stage4.run.wait_for_ctrl_c", lambda: self.told.append("wait"))

    def poll(self):
        return 0 if self.closed else None


@pytest.mark.parametrize("closed", [False, True])
def test_the_report_stays_until_ctrl_c_even_if_the_window_was_closed(monkeypatch, tmp_path, capsys, closed):
    shown = Shown(monkeypatch, tmp_path, closed)
    (tmp_path / "demo_report.html").write_text("x")
    assert demo(arguments(["demo"])) == 0
    assert shown.told == ["discard", "screen", "mission", "wait"]  # old files are gone before the screen opens
    out = capsys.readouterr().out
    assert "http://127.0.0.1:8765" in out and "報告書" in out


def test_no_report_is_announced_when_there_is_none(monkeypatch, tmp_path, capsys):
    Shown(monkeypatch, tmp_path)
    demo(arguments(["demo"]))
    assert "報告書を表示" not in capsys.readouterr().out
