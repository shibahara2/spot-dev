"""The screen's server and its reading of the diary, without ROS."""

import json
import socket
import urllib.error
import urllib.request

import numpy as np
import pytest

from screen.server import Board, Diary, Recording, map_picture, serve
from stage1.run import Session
from stage2.run import discard_results as discard_mission

START = {"event": "start", "instruction": "見て", "place": "同一PC", "model": "m"}
GO = {"event": "tool", "name": "go_to", "arguments": {"point": "home"}, "t": 1.0}


def write(path, *events, tail="", mode="a"):
    with open(path, mode) as f:
        f.write("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events) + tail)


@pytest.fixture
def board(tmp_path):
    return Board(tmp_path, "demo")


@pytest.fixture
def get(board):
    server = serve(board, 0)

    def ask(path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=5) as reply:
                return reply.status, reply.headers["Content-Type"], reply.read()
        except urllib.error.HTTPError as refused:
            return refused.code, None, b""

    ask.server = server
    yield ask
    server.shutdown()
    server.server_close()


def test_the_diary_is_read_as_it_grows(tmp_path):
    path = tmp_path / "d.jsonl"
    diary = Diary(path)
    assert diary.poll() == []
    write(path, START, tail='{"event": "to')
    assert diary.poll() == [START]  # the last line is not finished
    write(path, tail='ol"}\n')
    assert diary.poll() == [{"event": "tool"}] and diary.poll() == []


def test_a_new_diary_in_its_place_is_read_from_the_beginning(tmp_path, board):
    path = tmp_path / "demo_mission.jsonl"
    write(path, START, GO, {"event": "end", "ended": "vlm_down", "detail": None})
    board.refresh()
    assert board.state()["error"]
    write(path, START, mode="w")
    board.refresh()
    assert board.state()["tools"] == [] and board.state()["error"] is None
    path.unlink()
    board.refresh()
    assert board.state()["instruction"] is None


def test_a_screen_opened_in_the_middle_shows_the_present(tmp_path):
    write(tmp_path / "demo_mission.jsonl", START, GO)
    late = Board(tmp_path, "demo")
    late.refresh()
    assert late.state()["running"] == "go_to"


def test_what_is_left_of_an_earlier_run_is_discarded_with_its_recording(tmp_path, monkeypatch):
    monkeypatch.setattr("stage2.run.RESULTS", tmp_path)
    (tmp_path / "demo_screen/view").mkdir(parents=True)
    (tmp_path / "demo_screen/view/0.jpg").write_bytes(b"x")
    write(tmp_path / "demo_mission.jsonl", START)
    discard_mission("demo")
    assert list(tmp_path.iterdir()) == []


def test_only_the_known_paths_are_served(get, board, tmp_path):
    (tmp_path / "secret").write_text("no")
    assert get("/")[0] == 200 and "シミュレーション" in get("/")[2].decode()
    assert get("/state")[0] == 200
    for path in ("/secret", "/../secret", "/image/../secret", "/image/%2e%2e/secret", "/image/other", "/results"):
        assert get(path)[0] == 404, path
    assert get("/image/view")[0] == 404
    board.put_image("view", b"\xff\xd8\xff picture")
    assert get("/image/view?n=1") == (200, "image/jpeg", b"\xff\xd8\xff picture")
    assert json.loads(get("/state")[2])["images"] == {"view": 1}


def test_the_report_is_there_once_it_is_made(get, board, tmp_path):
    assert get("/report")[0] == 404
    (tmp_path / "demo_report.html").write_text("<html>報告書</html>")
    assert "報告書" in get("/report")[2].decode()
    assert not board.state()["report"]  # the page changes to it only when the mission is over
    write(tmp_path / "demo_mission.jsonl", START, {"event": "end", "ended": "reported", "detail": None})
    board.refresh()
    assert board.state()["report"]


def test_it_listens_on_this_computer_only(get):
    assert get.server.server_address[0] == "127.0.0.1"


def test_a_taken_port_is_told():
    with socket.create_server(("127.0.0.1", 0)) as taken, pytest.raises(OSError):
        serve(None, taken.getsockname()[1])


def test_a_recording_gives_back_what_was_shown(tmp_path):
    board = Board(tmp_path, "demo", record=True)
    write(tmp_path / "demo_mission.jsonl", START, GO)
    for i in range(3):
        board.refresh()
        board.put_image("view", b"\xff\xd8\xff" + bytes([i]))
        board.update(t=i / 10, pose=[i, 0, 0])
        board.record()
    board.close()
    film = Recording(tmp_path, "demo")
    assert [s["t"] for s in film.states] == [0.0, 0.1, 0.2] and film.states[1]["pose"] == [1, 0, 0]
    assert film.states[2]["running"] == "go_to"
    assert film.image("view", film.states[1]["images"]["view"]) == b"\xff\xd8\xff\x01"
    assert film.image("view", 99) is None


def test_the_map_is_cut_to_what_is_known():
    cells = np.full((100, 200), -1, np.int8)
    cells[40:60, 50:90], cells[40, 50:90] = 0, 100
    picture, origin, size = map_picture(cells, 0.05, (-1.0, -2.0))
    assert picture.startswith(b"\x89PNG") and origin == pytest.approx((1.0, -0.5)) and size == pytest.approx((3.0, 2.0))  # with 10 cells around


def test_a_screen_that_dies_does_not_stop_the_demo(tmp_path):
    with Session("t", 99, tmp_path) as s:
        s.start("screen", ["false"], vital=False)
        s.start("work", ["sleep", "0.5"])
        assert s.wait("work", timeout=10) == 0


def test_the_end_of_a_mission_is_in_the_recording_though_no_picture_comes_after_it(tmp_path):
    board = Board(tmp_path, "demo", record=True)
    write(tmp_path / "demo_mission.jsonl", START)
    board.update(t=1.0)
    board.refresh()
    board.record()
    write(tmp_path / "demo_mission.jsonl", {"event": "end", "ended": "reported", "detail": None})
    (tmp_path / "demo_report.html").write_text("x")
    board.close()
    assert Recording(tmp_path, "demo").states[-1]["report"]


def test_the_names_of_one_floor_are_never_drawn_on_the_map_of_the_other(board):
    board.update(points=[{"label": "変圧器1"}])
    board.put_map(b"\x89PNG one", {"corner": (0, 0)})
    assert board.state()["points"]  # the first map
    board.put_map(b"\x89PNG one", {"corner": (0, 0)})
    assert board.state()["points"]  # the same again
    board.put_map(b"\x89PNG two", {"corner": (1, 1)})
    assert board.state()["points"] == [] and board.state()["map"] == {"corner": (1, 1)}


def test_a_map_that_is_being_made_keeps_changing_without_harm(board):
    for i in range(3):
        board.put_map(b"\x89PNG" + bytes([i]), {"corner": (0, 0)})
    assert board.state()["images"]["map"] == 3


def test_a_broken_line_in_the_diary_does_not_stop_the_screen(tmp_path):
    write(tmp_path / "d.jsonl", START, tail='{"event": "to\n\n')
    write(tmp_path / "d.jsonl", GO)
    assert Diary(tmp_path / "d.jsonl").poll() == [START, GO]
