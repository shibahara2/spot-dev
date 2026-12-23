import argparse
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from stage1.run import (
    ENDINGS,
    REPO,
    Session,
    SessionError,
    StartError,
    check_boxes,
    discard_results,
    exit_cleanly_when_terminated,
    held_signals,
    run_mode,
    start_simulator,
    with_fresh_starts,
)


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


def starting(failures, tried):
    def run(start):
        tried.append(start)
        if start <= failures:
            raise StartError("sim did not print 'sim: ready' within 120 s")
        return 0

    return run


def test_a_simulator_that_does_not_start_is_started_afresh_three_times_in_all():
    tried = []
    assert with_fresh_starts(starting(2, tried)) == 0 and tried == [1, 2, 3]
    tried.clear()
    with pytest.raises(StartError):
        with_fresh_starts(starting(9, tried))
    assert tried == [1, 2, 3]


def test_what_breaks_after_the_start_is_not_tried_again():
    tried = []

    def breaks(start):
        tried.append(start)
        raise SessionError("nav ended with exit code 1")

    with pytest.raises(SessionError):
        with_fresh_starts(breaks)
    assert tried == [1]


def test_only_a_failure_before_ready_is_a_failed_start(session_args, monkeypatch):
    monkeypatch.setattr("stage1.run.START_TIMEOUT_S", 0.3)
    with Session(**session_args) as s:
        monkeypatch.setattr(s, "start", lambda role, argv: (s.logs / "sim.log").write_text("loading"))
        with pytest.raises(StartError):
            start_simulator(s)


def test_closing_the_terminal_stops_everything_too(tmp_path):
    code = f"""
import sys; sys.path.insert(0, {str(REPO)!r})
from pathlib import Path
from stage1.run import Session, exit_cleanly_when_terminated
exit_cleanly_when_terminated()
with Session("t", 99, Path({str(tmp_path)!r})) as s:
    print(s.start("a", ["sleep", "60"]).pid, flush=True)
    s.wait("a", 60)
"""
    runner = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    pid = int(runner.stdout.readline())
    runner.send_signal(signal.SIGHUP)
    runner.wait(30)
    assert not alive(pid)


def test_ctrl_c_works_in_a_program_that_a_script_put_in_the_background(tmp_path):
    """A shell makes such a program ignore SIGINT; only nohup's SIGHUP is meant to stay ignored."""
    code = f"""
import signal, sys; sys.path.insert(0, {str(REPO)!r})
from stage1.run import exit_cleanly_when_terminated
signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGHUP, signal.SIG_IGN)
exit_cleanly_when_terminated()
print(callable(signal.getsignal(signal.SIGINT)), signal.getsignal(signal.SIGHUP) == signal.SIG_IGN)
"""
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout == "True True\n"


def test_a_signal_that_comes_while_a_program_is_being_started_waits_until_it_is_known():
    known = []
    with pytest.raises(SystemExit):
        old = {n: signal.getsignal(n) for n in ENDINGS}
        try:
            exit_cleanly_when_terminated()
            with held_signals():
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.05)
                known.append("child")
        finally:
            for number, handler in old.items():
                signal.signal(number, handler)
    assert known == ["child"]


def test_ctrl_c_during_the_cleaning_up_does_not_cut_it_short(tmp_path):
    """A simulator that hangs is being stopped, and the presenter loses patience."""
    code = f"""
import sys; sys.path.insert(0, {str(REPO)!r})
from pathlib import Path
from stage1.run import Session, StartError, exit_cleanly_when_terminated
exit_cleanly_when_terminated()
with Session("t", 99, Path({str(tmp_path)!r})) as s:
    nav = s.start("nav", ["sleep", "60"]).pid
    sim = s.start("sim", ["bash", "-c", "trap '' TERM; echo up; while :; do sleep 0.1; done"]).pid
    s.wait_for_line("sim", "up", 5)
    s.patience_s = 2.0
    print(nav, sim, flush=True)
    raise StartError("it hangs")
"""
    runner = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    pids = list(map(int, runner.stdout.readline().split()))
    time.sleep(0.7)
    runner.send_signal(signal.SIGINT)
    runner.wait(30)
    left = [pid for pid in pids if alive(pid)]
    for pid in left:
        os.killpg(pid, signal.SIGKILL)
    assert left == []
