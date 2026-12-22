import os
import time

import pytest

from stage1.run import Session, SessionError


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
