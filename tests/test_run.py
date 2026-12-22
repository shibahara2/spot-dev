import os
import subprocess
import sys
import time

import pytest

from stage1.run import REPO, Session, SessionError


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
