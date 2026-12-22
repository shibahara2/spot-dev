import argparse
import json
import os
import subprocess
import sys
import time

import pytest

from stage1.run import REPO, Session, SessionError, check_boxes, discard_results, run_mode


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def session_args(tmp_path):
    return {"name": "t", "domain": 99, "log_root": tmp_path}


def test_everything_started_is_stopped(session_args):
    with Session(**session_args) as s:
        pids = [s.start("a", ["sleep", "60"]).pid, s.start("b", ["bash", "-c", "sleep 60 & wait"]).pid]
        assert all(map(alive, pids))
    assert not any(map(alive, pids))


def test_a_crash_stops_the_rest_and_is_reported(session_args):
    with pytest.raises(SessionError, match="b.*3"):
        with Session(**session_args) as s:
            pid = s.start("a", ["sleep", "60"]).pid
            s.start("b", ["bash", "-c", "exit 3"])
            s.wait("a", timeout=30)
    assert not alive(pid)


def test_ctrl_c_stops_everything(session_args):
    with pytest.raises(KeyboardInterrupt):
        with Session(**session_args) as s:
            pid = s.start("a", ["sleep", "60"]).pid
            raise KeyboardInterrupt
    assert not alive(pid)


def test_waiting_for_a_line(session_args):
    with Session(**session_args) as s:
        s.start("a", ["bash", "-c", "sleep 0.3; echo ready; sleep 60"])
        s.wait_for_line("a", "ready", timeout=10)
        start = time.monotonic()
        with pytest.raises(SessionError, match="a.*never"):
            s.wait_for_line("a", "never", timeout=0.5)
        assert time.monotonic() - start < 3


def test_being_told_twice_to_stop_still_stops_everything(tmp_path):
    code = f"""
import sys; sys.path.insert(0, {str(REPO)!r})
from pathlib import Path
from stage1.run import Session, exit_cleanly_when_terminated
exit_cleanly_when_terminated()
with Session("t", 99, Path({str(tmp_path)!r})) as s:
    slow = "trap 'sleep 1; exit' TERM; echo up; while :; do sleep 0.1; done"
    print(s.start("stubborn", ["bash", "-c", slow]).pid, flush=True)
    s.wait_for_line("stubborn", "up", 5)
    print("ready", flush=True)
    s.wait("stubborn", 60)
"""
    runner = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    pid = int(runner.stdout.readline())
    assert runner.stdout.readline() == "ready\n"
    runner.terminate()
    time.sleep(0.3)
    runner.terminate()
    runner.wait(30)
    assert not alive(pid)


def test_a_run_that_breaks_leaves_a_failure_not_the_result_of_an_earlier_run(tmp_path):
    for name in ("a.json", "a_truth.npz", "a_arrivals.json", "a_map.pgm", "ab.json", "a_try.json"):
        (tmp_path / name).write_text("old")
    discard_results("a", tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a_try.json", "ab.json"]


def test_a_broken_run_is_recorded_as_failed(tmp_path):
    (tmp_path / "a.json").write_text('{"passed": true}')

    def broken(args):
        raise SessionError("sim ended with exit code 139")

    assert run_mode(broken, argparse.Namespace(name="a"), tmp_path) == 1
    assert json.loads((tmp_path / "a.json").read_text())["passed"] is False


def test_a_box_waiting_for_a_point_the_route_never_leaves_is_refused():
    box = ["crate", "6.5", "2.5", "0.8", "0.8", "0.8"]
    check_boxes([[*box, "home"]], ["home", "elevator"])
    for trigger in ("transfromer_1", "elevator"):  # misspelt; and the last point, which is never left
        with pytest.raises(SystemExit):
            check_boxes([[*box, trigger]], ["home", "elevator"])
